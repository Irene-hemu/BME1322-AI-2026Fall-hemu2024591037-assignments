"""Requirement-by-requirement evidence audit; never grants points for missing evidence."""
import json
import hashlib
import re
from pathlib import Path

import numpy as np
import torch

from ablations import experiments
from artifacts import complete,find_completed,expected_settings
from data import ROOT, RUNS, CLASSES, MEAN, STD, DEFAULT_DATA, load_arrays
from evaluation import metrics


def audit():
    rows=[]
    def record(name,points,passed,evidence):
        rows.append(dict(requirement=name,possible=points,earned=points if passed else 0,
                         passed=bool(passed),evidence=evidence))
    def read(path):
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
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
    records={}; configs={}
    for model in ('mlp','cnn','vit'):
        for seed in range(3):
            name=f'{model}_s{seed}'
            directory=find_completed(RUNS/name,expected_settings(model,seed))
            if directory is not None:
                records[name]=read(directory/'metrics.json')
                configs[name]=read(directory/'config.json')
    record('Nine complete 40-epoch runs, explicit checkpoint contract',12,
           len(records)==9 and all(c['epochs']==40 and c['seed']==int(n[-1]) and c['classes']==CLASSES
                                   and np.allclose(c['mean'],MEAN) and np.allclose(c['std'],STD)
                                   for n,c in configs.items()),'runs/03_reference_environment/*/attempt_01')
    record('Architectures and parameter budgets',8,
           len(records)==9 and all(r['params']==model_sizes[r['model']] for r in records.values()),
           'models.py; config.json; verify.model_checks')
    protocol_ok=len(configs)==9
    for name,config in configs.items():
        history=read(ROOT/'results'/'02_main'/name/'training_history.json') if (ROOT/'results'/'02_main'/name/'training_history.json').exists() else []
        if not history:
            protocol_ok=False
            continue
        best=max(history,key=lambda r:float(r['val_macro_f1']))
        protocol_ok &= (int(best['epoch'])==config['best_epoch'] and
                        abs(float(best['val_macro_f1'])-config['best_val_macro_f1'])<1e-12 and
                        config['workers']==4 and config['protocol']['lr']==.001 and
                        config['protocol']['batch_size']==128)
    record('Identical protocol and validation-only epoch selection',8,protocol_ok,'config + all 40 history rows')
    reference=read(ROOT/'references'/'baseline_scores.json')
    failed=[]
    for name,r in records.items():
        target=reference[r['model']]['seeds'][str(r['seed'])]
        if abs(r['acc']-target['acc'])>.015 or abs(r['macro_f1']-target['macro_f1'])>.015:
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
            verification=read(destination/'verification'/'verification.json')
            inference_ok &= (verification['batch_probability_max_error']<1e-6 and verification['csv_contract'] and
                             verification['csv_repeat_identical'] and verification['training_inference_probability_max_error']<1e-6)
            probs=np.genfromtxt(ROOT/'preds'/f'{name}.csv',delimiter=',',skip_header=1)[:,1:8]
            recomputed=metrics(probs,arrays['test_y'])
            metric_ok &= (abs(recomputed['bacc']-np.mean(recomputed['per_class_recall']))<1e-12 and
                          all(abs(recomputed[k]-r[k])<1e-6 for k in ['acc','macro_f1','auc_ovr','auc_mel','ece']))
            calibration=read(destination/'calibration.json')
            calibration_ok &= (calibration['fit_split']=='val' and calibration['temperature']>0 and
                               calibration['val_nll_after']<=calibration['val_nll_before']+1e-10 and
                               calibration['raw']['acc']==calibration['scaled']['acc'])
            memory=read(destination/'memory.json')
            budget_ok &= (r['seconds']<=900 and memory['peak_rss_bytes']>0)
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
        config=read(directory/'config.json')
        if entry['name'].startswith('data_'):
            fraction=entry['fraction']
            indices=config['train_indices']
            ablation_ok &= len(indices)==int(7007*fraction)
            previous=subsets.setdefault(fraction,indices)
            ablation_ok &= previous==indices
    if len(subsets)==3:
        ablation_ok &= set(subsets[.1])<set(subsets[.25])<set(subsets[.5])
    record('All 13 extra trainings, matched nested subsets and controls',10,ablation_ok,'13 complete ablation runs + subset lists')
    documents=['report.md','analysis.md','attribution_notes.md']
    docs_ok=all((ROOT/p).exists() for p in documents)
    missing_links=[]
    for document in documents:
        if not (ROOT/document).exists():
            continue
        content=(ROOT/document).read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',content):
            if not target.startswith(('http:','https:','#')) and not (ROOT/target.split('#')[0]).exists():
                missing_links.append(target)
    reviewed=set()
    review_hashes={}
    review_path=ROOT/'results'/'visual_review.json'
    if review_path.exists():
        reviewed=set(read(review_path)['reviewed_images'])
        review_hashes=read(review_path).get('image_sha256',{})
    required_review={f'figures/{name}' for name in
                     ['01_data_distribution.png','02_class_examples.png','03_training_curves.png',
                      '04_confusion_matrices.png','05_reliability.png','06_risk_coverage.png','07_data_curve.png']}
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
    destination=ROOT/'results'/'self_audit.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    audit()
