"""Execute the supplied course train/model functions in the current environment.

Process reuse and deterministic validation loading are adapted; the exact
augmentation/parent RNG equivalence is separately checked by verify_loading.py.
The thread limit is explicit (8 for comparison with the canonical run, or 0 to
retain the framework default used by the upstream command-line script).
The upstream file remains unchanged. Results never replace our own experiments.
"""
import argparse
import contextlib
import io
import hashlib
import importlib.metadata
import json
import re
import sys

import torch
from torch.utils.data import DataLoader

from artifacts import main_run, read
from data import DEFAULT_DATA, ROOT
from loading import ReferenceLoader


def course_source():
    for folder in (DEFAULT_DATA.parent, ROOT/'assignment5-data', ROOT.parent/'assignment5-data',
                   ROOT/'BME1322-Assignment-5-2026F/assignment5-data'):
        if (folder/'baselines.py').is_file():
            return folder/'baselines.py'
    raise FileNotFoundError('Place the original baselines.py beside dermamnist_28.npz')


def compare_first_epochs():
    """One upstream warmup epoch per seed. Only training and validation data enter the loaders."""
    source = course_source()
    sys.path.insert(0, str(source.parent))
    import baselines as ref
    torch.set_num_threads(8)
    data = ref.load_arrays(DEFAULT_DATA)
    rows = {}
    for name, constructor in [('mlp', ref.SmallMLP), ('cnn', ref.SmallCNN), ('vit', ref.SmallViT)]:
        for seed in range(3):
            key = f'{name}_s{seed}'
            history = ROOT/'results'/'02_main'/key/'training_history.json'
            first = read(history)[0]
            ref.set_seed(seed)
            train = DataLoader(ref.Derma(data['train_x'], data['train_y'], True),
                               batch_size=128, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
            val = DataLoader(ref.Derma(data['val_x'], data['val_y']), batch_size=256)
            log = io.StringIO()
            # Epoch 1 lies entirely in the 3-epoch warmup, independent of cosine duration.
            # Reuse validation for the final prediction pass to avoid any test evaluation.
            with contextlib.redirect_stdout(log):
                result, best, _ = ref.train(constructor(), (train, val, val), torch.device('cpu'), epochs=1)
            printed = re.search(r'loss\s+([\d.]+)', log.getvalue()).group(1)
            rows[key] = dict(loss_printed=printed, validation_f1=best, validation_acc=result['acc'],
                             match=(printed == f"{float(first['train_loss']):.4f}" and
                                    best == float(first['val_macro_f1']) and result['acc'] == float(first['val_acc'])))
            print(key, rows[key], flush=True)
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  torch=str(torch.__version__), device='cpu', threads=torch.get_num_threads(),
                  train_workers=4, validation_workers=0, epochs=1, rows=rows)
    path = ROOT/'results/01_pipeline/reference_first_epochs.json'
    path.write_text(json.dumps(report, indent=2))
    if not all(row['match'] for row in rows.values()):
        raise ValueError('First epoch differs from saved history. See ' + str(path))


def compare_unmodified():
    """Recheck saved, unchanged upstream CLI evidence without retraining."""
    pipeline=ROOT/'results'/'01_pipeline'
    stem=pipeline/'reference_unmodified_mlp_s2_cpu8'
    original=read(stem.with_suffix('.json'))
    command=read(stem.with_suffix('.command.json'))
    source=course_source()
    canonical=ROOT/'results/02_main/mlp_s2'
    own=read(canonical/'metrics.json')
    published=read(ROOT/'references/baseline_scores.json')['mlp']['seeds']['2']
    history=read(canonical/'training_history.json')
    printed=re.findall(r'epoch\s+(\d+)\s+loss\s+([\d.]+)\s+val_macro_f1\s+([\d.]+)',
                       stem.with_suffix('.stdout.txt').read_text(encoding='utf-8'))
    if [int(row[0]) for row in printed]!=list(range(1,41)) or len(history)!=40:
        raise ValueError('Original and canonical logs must each contain epochs 1 through 40')
    trace=[dict(epoch=int(epoch),original_printed_loss=loss,
                canonical_rounded_loss=f"{float(history[int(epoch)-1]['train_loss']):.4f}",
                original_printed_validation_f1=f1,
                canonical_rounded_validation_f1=f"{float(history[int(epoch)-1]['val_macro_f1']):.4f}")
           for epoch,loss,f1 in printed]
    keys=['acc','bacc','macro_f1','auc_ovr','auc_mel','ece','best_val_macro_f1']
    result=dict(exit_code=command['exit_code'],source_sha256=command['source_sha256'],
                source_hash_verified=hashlib.sha256(source.read_bytes()).hexdigest()==command['source_sha256'],
                original_macro_f1=original['macro_f1'],original_acc=original['acc'],
                published_macro_f1=published['macro_f1'],
                published_f1_delta=original['macro_f1']-published['macro_f1'],
                confusion_equal=original['confusion']==own['confusion'],
                metric_absolute_differences={k:abs(original[k]-own[k]) for k in keys},
                epochs_compared=len(trace),
                all_printed_validation_f1_equal=all(r['original_printed_validation_f1']==r['canonical_rounded_validation_f1'] for r in trace),
                all_printed_losses_equal=all(r['original_printed_loss']==r['canonical_rounded_loss'] for r in trace),
                trace=trace,
                note='Unmodified course CLI; original nonpersistent DataLoaders; CPU8 OMP/MKL threads. Per-class recall field in original is F1 and is excluded from recall comparison.')
    if not (result['exit_code']==0 and result['source_hash_verified'] and result['confusion_equal']
            and result['all_printed_validation_f1_equal'] and result['all_printed_losses_equal']
            and max(result['metric_absolute_differences'].values())==0):
        raise ValueError('Original CLI evidence differs from the canonical run or source')
    (pipeline/'reference_unmodified_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return {k:v for k,v in result.items() if k!='trace'}


class EpochLog(io.StringIO):
    def write(self, message):
        sys.__stdout__.write(message)
        sys.__stdout__.flush()
        return super().write(message)


def replay_comparison(name, seed, model, log, result):
    directory = main_run(name, seed)
    exported = ROOT/'results/02_main'/f'{name}_s{seed}'
    digest = hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest()
    if digest != (exported/'checkpoint_sha256.txt').read_text().strip():
        raise ValueError('Exported history and local checkpoint may refer to different runs')
    history = read(exported/'training_history.json')
    lines = re.findall(r'epoch\s+(\d+)\s+loss\s+([\d.]+)\s+val_macro_f1\s+([\d.]+)', log)
    if len(history) != 40 or [int(r[0]) for r in lines] != list(range(1, 41)):
        raise ValueError('Expected 40 epochs from both runs')
    mismatches = [int(epoch) for (epoch, loss, score), row in zip(lines, history)
                  if (int(epoch) != int(row['epoch']) or loss != f"{float(row['train_loss']):.4f}"
                      or score != f"{float(row['val_macro_f1']):.4f}")]
    state = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)['state_dict']
    current = model.state_dict()
    if state.keys() != current.keys():
        raise ValueError('Incompatible state dictionaries')
    changed = [k for k in state if not torch.equal(state[k], current[k].cpu())]
    own = read(exported/'metrics.json')
    published = read(ROOT/'references/baseline_scores.json')[name]['seeds'][str(seed)]
    return dict(checkpoint_sha256=digest, epochs_compared=len(lines), mismatched_epochs_4dp=mismatches,
                state_tensors=len(state), changed_state_tensors=changed,
                confusion_equal=own['confusion'] == result['confusion'],
                metric_absolute_differences={k: abs(result[k]-own[k]) for k in
                    ('best_val_macro_f1','acc','bacc','macro_f1','auc_ovr','auc_mel','ece')},
                published_f1_delta=result['macro_f1']-published['macro_f1'])


def run(model_name,seed=0,device_name='cuda',threads=8):
    source=course_source()
    sys.path.insert(0,str(source.parent.resolve()))
    import baselines as reference
    if threads:
        torch.set_num_threads(threads)
    reference.set_seed(seed)
    arrays=reference.load_arrays(DEFAULT_DATA)
    loaders=(ReferenceLoader(reference.Derma(arrays['train_x'],arrays['train_y'],True),
                             batch_size=128,shuffle=True,num_workers=4,drop_last=True,pin_memory=True),
             DataLoader(reference.Derma(arrays['val_x'],arrays['val_y']),batch_size=256,num_workers=0),
             DataLoader(reference.Derma(arrays['test_x'],arrays['test_y']),batch_size=256,num_workers=0))
    device=torch.device(device_name)
    model={'mlp':reference.SmallMLP,'cnn':reference.SmallCNN,'vit':reference.SmallViT}[model_name]().to(device)
    trace = EpochLog()
    try:
        with contextlib.redirect_stdout(trace):
            result,best,seconds=reference.train(model,loaders,device)
    finally:
        loaders[0].close()
    result.update(best_val_macro_f1=best,seconds=seconds,device=device_name,seed=seed,
                  torch=str(torch.__version__),threads=torch.get_num_threads(),python=sys.version,
                  packages={p:importlib.metadata.version(p) for p in ['torchvision','numpy','scikit-learn','Pillow']},
                  note='Upstream per_class_recall is F1; not used as recall.')
    result['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    result['adaptations'] = 'ReferenceLoader with 4 persistent workers, validation/test workers=0.'
    if seed in (0, 1, 2):
        try:
            result['comparison'] = replay_comparison(model_name, seed, model, trace.getvalue(), result)
        except FileNotFoundError as exc:
            print(f'Skipping comparison because local evidence is unavailable: {exc}')
    suffix=f'_threads{torch.get_num_threads()}' if threads!=8 else ''
    destination=ROOT/'results'/'01_pipeline'/f'reference_{model_name}_s{seed}_{device_name}{suffix}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2))
    return result


def thread_probe(ref, constructor, batch):
    """Hold one unaugmented training batch and initialization fixed for a single warmup step."""
    import copy

    torch.set_num_threads(8)
    ref.set_seed(2)
    initial = constructor()
    images, labels = batch

    def step(threads):
        torch.set_num_threads(threads)
        model = copy.deepcopy(initial).train()
        opt = torch.optim.AdamW(model.parameters(), lr=.001/(3*54), weight_decay=.05)
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=.1)
        loss.backward()
        opt.step()
        return dict(logits=logits.detach(), loss=loss.detach(),
                    gradients=torch.cat([p.grad.flatten() for p in model.parameters()]),
                    weights=torch.nn.utils.parameters_to_vector(model.parameters()).detach())

    original = step(8)
    repeat = step(8)
    alternative = step(24)
    torch.set_num_threads(8)
    return dict(repeat8_exact=all(torch.equal(v, repeat[k]) for k, v in original.items()),
                max_abs_8_vs_24={k: float((v-alternative[k]).abs().max()) for k,v in original.items()},
                changed_weights=int((original['weights'] != alternative['weights']).sum()))


def diagnose():
    """Cross-score every saved checkpoint with the course code. No fitting on test data."""
    import numpy as np
    from data import CLASSES, MEAN, STD, load_arrays
    from evaluation import metrics
    source = course_source()
    sys.path.insert(0, str(source.parent))
    import baselines as ref
    torch.set_num_threads(8)
    arrays = ref.load_arrays(DEFAULT_DATA)
    for key, values in load_arrays(DEFAULT_DATA).items():
        np.testing.assert_array_equal(values, arrays[key])
    if (CLASSES, MEAN, STD) != (ref.CLASSES, ref.MEAN, ref.STD):
        raise ValueError('Class order or normalization differs')
    published = read(ROOT/'references/baseline_scores.json')
    if published != read(source.with_name('baseline_scores.json')):
        raise ValueError('Reference scores differ from the release package')

    def loader(split, size=256):
        data = ref.Derma(arrays[split+'_x'], arrays[split+'_y'])
        return DataLoader(data, batch_size=size, shuffle=False, num_workers=0)

    batch = next(iter(loader('train', 128)))
    tests, probes, validation = {}, {}, {}
    keys = ['acc','bacc','macro_f1','auc_ovr','auc_mel','ece']
    for name, constructor in [('mlp',ref.SmallMLP), ('cnn',ref.SmallCNN), ('vit',ref.SmallViT)]:
        probes[name] = thread_probe(ref, constructor, batch)
        for seed in range(3):
            key = f'{name}_s{seed}'
            directory = main_run(name, seed)
            checkpoint = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
            model = constructor()
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            val, labels = ref.predict(model, loader('val'), torch.device('cpu'))
            score = metrics(val, labels)['macro_f1']
            if name in ('cnn','vit'):
                validation[key] = val
            probs, y = ref.predict(model, loader('test'), torch.device('cpu'))
            upstream = ref.metrics(probs, y)
            local = read(directory/'metrics.json')
            with np.load(directory/'test_predictions.npz') as archived:
                np.testing.assert_array_equal(y, archived['labels'])
                saved = torch.from_numpy(archived['logits']).softmax(1).numpy()
            tests[key] = dict(checkpoint_sha256=hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest(),
                              val_f1_delta=score-local['best_val_macro_f1'],
                              probability_max_abs_diff=float(np.abs(probs-saved).max()),
                              predicted_label_changes=int((probs.argmax(1) != saved.argmax(1)).sum()),
                              confusion_equal=upstream['confusion']==local['confusion'],
                              metric_max_abs_diff=max(abs(upstream[k]-local[k]) for k in keys),
                              upstream_f1=upstream['macro_f1'],
                              published_f1=published[name]['seeds'][str(seed)]['macro_f1'])
            print(key, tests[key], flush=True)

    def summary(probs):
        row = metrics(probs, arrays['val_y'])
        return dict(acc=row['acc'], macro_f1=row['macro_f1'], mel_recall=row['per_class_recall'][4])

    # One prespecified, unweighted combination of all six spatial models, validation only.
    individual = [summary(v) for v in validation.values()]
    ensemble = dict(split='val', count=len(arrays['val_y']), members=list(validation),
                    average_individual={k: float(np.mean([v[k] for v in individual])) for k in individual[0]},
                    mean_probability=summary(np.mean(list(validation.values()), axis=0)))
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  data_sha256=hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest(),
                  python=sys.version, torch=str(torch.__version__), device='cpu', threads=8,
                  arrays_classes_normalization_and_targets_match=True,
                  metrics_checked=keys, checkpoint_comparison=tests,
                  thread_control='Seed 2, same weights, first 128 training images without augmentation, one AdamW warmup step.',
                  thread_probe=probes, validation_ensemble=ensemble)
    (ROOT/'results/01_pipeline/reference_diagnosis.json').write_text(json.dumps(report, indent=2))
    print(probes, ensemble)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['mlp','cnn','vit'])
    parser.add_argument('--diagnose',action='store_true',help='Cross-check all weights and probe CPU arithmetic')
    parser.add_argument('--first-epochs',action='store_true',help='Compare all nine warmup traces')
    parser.add_argument('--compare-unmodified',action='store_true',help='Check existing original CLI evidence; no training')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--threads',type=int,default=8,help='0 keeps the upstream framework default')
    args=parser.parse_args()
    if args.diagnose:
        diagnose()
    elif args.first_epochs:
        compare_first_epochs()
    elif args.compare_unmodified:
        print(json.dumps(compare_unmodified(),indent=2))
    elif args.model is None:
        parser.error('Choose --model, --diagnose, --first-epochs or --compare-unmodified')
    else:
        print(run(args.model,args.seed,args.device,args.threads))
