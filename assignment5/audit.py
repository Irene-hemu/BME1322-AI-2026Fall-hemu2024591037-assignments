"""Requirement-by-requirement evidence audit; never grants points for missing evidence."""
import json
import csv
import hashlib
import re

import numpy as np

from ablations import experiments
from artifacts import export_config, find_completed, expected_settings, main_experiments, read
from data import ROOT, RUNS, CLASSES, MEAN, STD, DEFAULT_DATA, load_arrays
from evaluation import metrics, reference_deltas, within_tolerance


def check_export(directory, exported):
    """Compare exported evidence against the local run, including compact sample indices."""
    with (directory/'log.csv').open(newline='') as stream:
        history = list(csv.DictReader(stream))
    matches = (read(exported/'config.json') == export_config(directory)
               and read(exported/'training_history.json') == history
               and read(exported/'metrics.json') == read(directory/'metrics.json')
               and read(exported/'memory.json') == read(directory/'memory.json')
               and (exported/'checkpoint_sha256.txt').read_text().strip()
               == hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest())
    return history, matches


def check_extensions(arrays):
    """Verify supplementary experiments separately from the original 100-point rubric."""
    import torch
    from extensions import BASE, NAME, OUTPUT, WEIGHTED, operating_point
    from infer import load_checkpoint, logits_for
    torch.set_num_threads(8)
    run = find_completed(BASE/NAME, expected_settings(**WEIGHTED))
    if run is None or not check_export(run, OUTPUT/NAME)[1]:
        raise ValueError('Missing or stale weighted CNN export')
    config = read(run/'config.json')
    counts = np.bincount(arrays['train_y'])
    weights = config['protocol']['class_weights']
    np.testing.assert_allclose(weights, counts.sum()/(len(counts)*counts), rtol=1e-7)
    from train import class_weights
    w = class_weights(arrays['train_y'], 'inverse_frequency').double()
    y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 5, 5])
    z = torch.randn(len(y), 7, generator=torch.Generator().manual_seed(5),
                    dtype=torch.double, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(z, y, weight=w, label_smoothing=.1)
    targets = (.9 * torch.nn.functional.one_hot(y, 7).double() + .1/7) * w
    expected = -(targets*z.log_softmax(1)).sum()/w[y].sum()
    grad = (targets.sum(1, keepdim=True)*z.softmax(1)-targets)/w[y].sum()
    torch.testing.assert_close(loss, expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], grad, rtol=0, atol=1e-12)
    verification = read(OUTPUT/NAME/'verification.json')
    assert verification['csv_repeat_identical'] and verification['batch_probability_max_error'] < 1e-6
    screen = read(OUTPUT/'screening.json')
    assert screen['fit_split'] == 'val' and screen['target'] == .90
    assert screen['validation_positives'] == int((arrays['val_y'] == 4).sum())
    assert screen['test_positives'] == int((arrays['test_y'] == 4).sum())
    assert screen['test_size'] == len(arrays['test_y'])
    paths = {e['name']: ROOT/'results/02_main'/e['name'] for e in main_experiments()}
    paths[NAME] = OUTPUT/NAME
    config_device = screen.get('inference_device', config['device'])
    for key, folder in paths.items():
        row = screen['runs'][key]
        assert row['checkpoint_sha256'] == (folder/'checkpoint_sha256.txt').read_text().strip()
        val = row['validation']
        assert val['sensitivity'] >= screen['target']
        directory = ROOT/read(folder/'config.json')['source_run']
        model, meta = load_checkpoint(directory/'best.pt', config_device)
        val_probs = logits_for(model, meta, arrays, 'val', config_device).softmax(1).numpy()
        positives = val_probs[arrays['val_y'] == 4, 4]
        # Independent check of the inclusive cutoff, including tied scores.
        cutoff = val['threshold']
        assert (positives > cutoff).mean() < screen['target'] <= (positives >= cutoff).mean()
        assert val == operating_point(val_probs, arrays['val_y'], cutoff)
        with np.load(directory/'test_predictions.npz') as saved:
            np.testing.assert_array_equal(saved['labels'], arrays['test_y'])
            probs = torch.from_numpy(saved['logits']).softmax(1).numpy()
        for setting, threshold in [('test', val['threshold']), ('fixed', .5)]:
            assert row[setting] == operating_point(probs, arrays['test_y'], threshold)
    delta = read(run/'metrics.json')['macro_f1'] - read(paths['cnn_s0']/'metrics.json')['macro_f1']
    np.testing.assert_allclose(delta, screen['weighted_minus_cnn_s0']['delta'], atol=1e-12)
    masks = read(OUTPUT/'occlusion.json')
    assert masks['split'] == 'val' and masks['count'] == len(arrays['val_y'])
    for name in ('cnn', 'vit'):
        model = masks['models'][name]
        assert model['checkpoint_sha256'] == screen['runs'][name+'_s0']['checkpoint_sha256']
        for method in ('blur', 'black'):
            row = model[method]
            for control in ('random', 'center', 'flipped'):
                pair = row['top_minus_'+control]
                np.testing.assert_allclose(pair['mean'], row['top'] - row[control], atol=1e-12)
                assert pair['ci95'][0] <= pair['ci95'][1]
    return dict(weighted_training_verified=True, loss_and_gradient_checked=True, thresholds_checked=len(paths),
                validation_images=masks['count'], occlusion_contrasts=12)


def audit():
    rows=[]
    def record(name,points,passed,evidence):
        rows.append(dict(requirement=name,possible=points,earned=points if passed else 0,
                         passed=bool(passed),evidence=evidence))
    arrays=load_arrays(DEFAULT_DATA)
    data_manifest=read(ROOT/'references'/'dataset_manifest.json')
    record('Fixed data splits and class labels',5,
           [len(arrays[f'{s}_y']) for s in ('train','val','test')]==[7007,1003,2005] and
           hashlib.md5(DEFAULT_DATA.read_bytes()).hexdigest()==data_manifest['md5'],
           'data.py; references/dataset_manifest.json; exact official file checksum')
    provenance=read(ROOT/'harness'/'SOURCE.json')
    standards_ok=all((ROOT/'harness'/r['path']).is_file() and
                     hashlib.sha256((ROOT/'harness'/r['path']).read_bytes()).hexdigest()==r['sha256']
                     for r in provenance['downloaded_files'])
    record('Downloaded project standards and maintained context',3,
           standards_ok and len(provenance['downloaded_files'])==6 and
           (ROOT/'harness'/'CONTEXT.md').exists(),'harness/SOURCE.json: fixed commit and six verified file hashes')
    model_sizes={'mlp':670983,'cnn':646807,'vit':543879}
    records, configs, histories = {}, {}, {}
    data_hash=hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest()
    exports_match=True
    for entry in main_experiments():
        name = entry['name']
        directory = find_completed(RUNS/name, expected_settings(entry['model_name'], entry['seed']))
        if directory is not None:
            records[name] = read(directory/'metrics.json')
            configs[name] = read(directory/'config.json')
            histories[name], matches = check_export(directory, ROOT/'results/02_main'/name)
            exports_match &= matches
    record('Nine complete 40-epoch runs, explicit checkpoint contract',12,
           len(records)==9 and exports_match and all(c['data_sha256']==data_hash and c['epochs']==40 and c['seed']==int(n[-1]) and c['classes']==CLASSES
                                   and np.allclose(c['mean'],MEAN) and np.allclose(c['std'],STD)
                                   for n,c in configs.items()),'runs/03_reference_environment/*/attempt_01')
    record('Architectures and parameter budgets',8,
           len(records)==9 and all(r['params']==model_sizes[r['model']] for r in records.values()),
           'models.py; config.json; verify.model_checks')
    protocol=dict(optimizer='AdamW',lr=.001,weight_decay=.05,batch_size=128,
                  warmup_epochs=3,scheduler='step cosine',label_smoothing=.1,selection='validation macro-F1')
    protocol_ok=len(configs)==9 and len({c['device'] for c in configs.values()})==1
    for name,config in configs.items():
        history = histories[name]
        if not history:
            protocol_ok=False
            continue
        best=max(history,key=lambda r:float(r['val_macro_f1']))
        protocol_ok &= (int(best['epoch'])==config['best_epoch'] and
                        abs(float(best['val_macro_f1'])-config['best_val_macro_f1'])<1e-12 and
                        config['workers']==4 and config['protocol']==dict(protocol,amp=config['device']=='cuda'))
    record('Identical protocol and validation-only epoch selection',8,protocol_ok,'config + all 40 history rows')
    reference=read(ROOT/'references'/'baseline_scores.json')
    failed=[]
    for name,r in records.items():
        if not within_tolerance(reference_deltas(r, reference)):
            failed.append(name)
    record('Published per-seed F1 and accuracy tolerance',8,len(records)==9 and not failed,
           f'Published baseline_scores.json; failed={failed}')
    metric_ok=len(records)==9
    inference_ok=len(records)==9
    calibration_ok=len(records)==9
    budget_ok=len(records)==9
    for name,r in records.items():
        destination=ROOT/'results'/'02_main'/name
        try:
            verification=read(destination/'verification.json')
            inference_ok &= (verification['batch_probability_max_error']<1e-6 and verification['csv_contract'] and
                             verification['csv_repeat_identical'] and verification['training_inference_probability_max_error']<1e-6)
            submitted=ROOT/'preds'/f'{name}.csv'
            inference_ok &= hashlib.md5(submitted.read_bytes()).hexdigest()==verification['csv_md5']
            probs=np.genfromtxt(submitted,delimiter=',',skip_header=1)[:,1:8]
            recomputed=metrics(probs,arrays['test_y'])
            inference = read(submitted.with_suffix('.metrics.json'))
            inference_ok &= (inference['split'] == 'test' and inference['images_per_second'] > 0
                             and inference['confusion'] == recomputed['confusion']
                             and all(abs(inference[k]-recomputed[k]) < 1e-6
                                     for k in ['acc','bacc','macro_f1','auc_ovr','auc_mel','ece']))
            cm=np.asarray(r['confusion'])
            metric_ok &= (np.array_equal(cm,recomputed['confusion']) and
                          np.allclose(np.diag(cm)/cm.sum(1),r['per_class_recall'],rtol=0,atol=1e-12) and
                          abs(recomputed['bacc']-np.mean(recomputed['per_class_recall']))<1e-12 and
                          all(abs(recomputed[k]-r[k])<1e-6 for k in ['acc','bacc','macro_f1','auc_ovr','auc_mel','ece']))
            calibration=read(destination/'calibration.json')
            cutoff=calibration['validation_cutoff']
            keep=probs.max(1)>=cutoff['threshold'] if cutoff['threshold'] is not None else np.zeros(len(probs),bool)
            wrong=probs.argmax(1)!=arrays['test_y']
            calibration_ok &= (cutoff['test_accepted']==int(keep.sum()) and cutoff['test_errors']==int(wrong[keep].sum())
                               and (not cutoff['val_accepted'] or cutoff['val_errors']*10<cutoff['val_accepted'])
                               and calibration['fit_split']=='val' and calibration['temperature']>0 and
                               calibration['val_nll_after']<=calibration['val_nll_before']+1e-10 and
                               calibration['raw']['acc']==calibration['scaled']['acc'])
            memory=read(destination/'memory.json')
            budget_ok &= (r['seconds']<=(180 if r['device']=='cuda' else 900) and memory['peak_rss_bytes']>0)
        except (FileNotFoundError,KeyError):
            metric_ok=inference_ok=calibration_ok=budget_ok=False
    record('Six metrics, true class recalls, and independent recomputation',8,metric_ok,'preds + evaluation.py')
    record('Independent inference CSV, batching and repeatability',10,inference_ok,'nine verification.json files')
    record('Validation temperature scaling and selective prediction',8,calibration_ok,
           'nine calibration.json + reliability and risk figures')
    record('Measured runtime and memory within CPU budget',4,budget_ok,'metrics.json and memory.json')
    attribution_ok=True
    for model in ('cnn','vit'):
        try:
            manifest=read(ROOT/'figures'/'08_attribution'/f'{model}_manifest.json')
            attribution_ok &= len(manifest)==6
            for group in ('correct_high','correct_low','wrong'):
                attribution_ok &= sum(r['group']==group for r in manifest)==2
            for r in manifest:
                image=ROOT/'figures'/'08_attribution'/r['figure']
                attribution_ok &= image.exists() and np.load(image.with_suffix('.npy')).shape==(7,7)
                attribution_ok &= ((r['true']!=r['pred']) if r['group']=='wrong' else (r['true']==r['pred']))
            if model=='cnn':
                attribution_ok &= all(r['linear_identity_max_error']<1e-6 for r in manifest)
        except FileNotFoundError:
            attribution_ok=False
    record('Twelve manual attribution triplets and hook identities',8,attribution_ok,'figures/08_attribution manifests + arrays')
    ablation_ok=True
    subsets={}
    for entry in experiments():
        config_args={k:v for k,v in entry.items() if k!='name'}
        directory=find_completed(RUNS/'02_ablations'/entry['name'],expected_settings(**config_args))
        if directory is None:
            ablation_ok=False
            continue
        _, matches = check_export(directory, ROOT/'results/03_ablations'/entry['name'])
        config=read(directory/'config.json')
        ablation_ok &= matches and config['data_sha256'] == data_hash
        if entry['name'].startswith('data_'):
            fraction=entry['fraction']
            indices=config['train_indices']
            ablation_ok &= len(indices)==int(7007*fraction)
            previous=subsets.setdefault(fraction,indices)
            ablation_ok &= previous==indices
    if len(subsets)==3:
        ablation_ok &= set(subsets[.1])<set(subsets[.25])<set(subsets[.5])
    position=read(ROOT/'results/03_ablations/position_equivariance.json')
    ablation_ok &= (position['rollout_count']==len(position['indices'])==32 and
                    position['no_position_logit_max_abs_diff']<1e-5 and
                    position['no_position_rollout_unpermuted_max_abs_diff']<1e-6)
    contrasts=read(ROOT/'results/03_ablations/f1_contrasts.json')
    if len(records)==9:
        means={m:np.mean([records[f'{m}_s{i}']['macro_f1'] for i in range(3)]) for m in model_sizes}
        for pair in ['cnn-mlp','vit-mlp','vit-cnn']:
            a,b=pair.split('-')
            row=contrasts['mean_over_seeds'][pair]
            ablation_ok &= bool(abs(row['delta']-(means[a]-means[b]))<1e-12 and row['ci95'][0]<=row['ci95'][1])
    record('All 13 extra trainings, matched nested subsets and controls',10,ablation_ok,'13 complete ablation runs + subset lists')
    documents=['report.md','analysis.md','attribution_notes.md','README.md']
    docs_ok=all((ROOT/p).exists() for p in documents)
    missing_links=[]
    for document in documents:
        if not (ROOT/document).exists():
            continue
        content=(ROOT/document).read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',content):
            if not target.startswith(('http:','https:','#')) and not (ROOT/target.split('#')[0]).exists():
                missing_links.append(target)
    if (ROOT/'report.md').exists():
        report=(ROOT/'report.md').read_text(encoding='utf-8')
        docs_ok &= 'AI使用声明' in report and report.count('**测试图 ')==12
    reviewed=set()
    review_hashes={}
    review_path=ROOT/'results'/'visual_review.json'
    if review_path.exists():
        review = read(review_path)
        reviewed = set(review['reviewed_images'])
        review_hashes = review.get('image_sha256', {})
    required_review={f'figures/{name}' for name in
                     ['01_data_distribution.png','02_class_examples.png','03_training_curves.png',
                      '04_confusion_matrices.png','05_reliability.png','06_risk_coverage.png','07_data_curve.png','10_occlusion.png']}
    for model in ('cnn','vit'):
        manifest=ROOT/'figures'/'08_attribution'/f'{model}_manifest.json'
        if manifest.exists():
            required_review.update('figures/08_attribution/'+r['figure'] for r in read(manifest))
        else:
            docs_ok=False
    paired_manifest=ROOT/'figures'/'08_attribution'/'paired_manifest.json'
    no_position_manifest=ROOT/'figures'/'09_no_position'/'vit_manifest.json'
    if paired_manifest.exists() and no_position_manifest.exists():
        required_review.update('figures/08_attribution/'+r['figure'] for r in read(paired_manifest))
        required_review.update('figures/09_no_position/'+r['figure'] for r in read(no_position_manifest))
        docs_ok &= len(read(paired_manifest))==6 and len(read(no_position_manifest))==6
    else:
        docs_ok=False
    if (ROOT/'analysis.md').exists():
        analysis=(ROOT/'analysis.md').read_text(encoding='utf-8')
        docs_ok &= all(f'## {n}.' in analysis for n in range(1,5))
    if (ROOT/'attribution_notes.md').exists():
        notes=(ROOT/'attribution_notes.md').read_text(encoding='utf-8')
        docs_ok &= all(phrase not in notes for phrase in ('待检查','仍在生成','仍在进行','完成后补充'))
    stale_review=[name for name in required_review if not (ROOT/name).is_file() or
                  review_hashes.get(name)!=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()]
    record('Complete discussions, per-image interpretation, AI declaration, valid links',8,
           docs_ok and not missing_links and required_review<=reviewed and not stale_review,
           f'documents={documents}; missing links={missing_links}; unreviewed={sorted(required_review-reviewed)}; stale hashes={stale_review}')
    result=dict(score=sum(r['earned'] for r in rows),possible=sum(r['possible'] for r in rows),
                all_requirements_pass=all(r['passed'] for r in rows),requirements=rows,
                rubric_note='Project self-audit for completeness and numerical contracts; not an instructor grading rubric.')
    result['supplementary_checks'] = check_extensions(arrays)
    destination=ROOT/'results'/'self_audit.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    audit()
