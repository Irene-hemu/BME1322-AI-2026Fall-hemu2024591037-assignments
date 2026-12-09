"""Execute the supplied course train/model functions in the current environment.

Process reuse and deterministic validation loading are adapted; the exact
augmentation/parent RNG equivalence is separately checked by verify_loading.py.
The thread limit is explicit (8 for comparison with the canonical run, or 0 to
retain the framework default used by the upstream command-line script).
The upstream file remains unchanged. Results never replace our own experiments.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import DEFAULT_DATA
from loading import ReferenceLoader


def compare_unmodified():
    """Recheck saved, unchanged upstream CLI evidence without retraining."""
    root=Path(__file__).parent
    pipeline=root/'results'/'01_pipeline'
    stem=pipeline/'reference_unmodified_mlp_s2_cpu8'
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    original=read(stem.with_suffix('.json'))
    command=read(stem.with_suffix('.command.json'))
    source=root/'BME1322-Assignment-5-2026F/assignment5-data/baselines.py'
    canonical=root/'runs/03_reference_environment/mlp_s2/attempt_01'
    own=read(canonical/'metrics.json')
    published=read(root/'references/baseline_scores.json')['mlp']['seeds']['2']
    with (canonical/'log.csv').open(newline='',encoding='utf-8') as stream:
        history=list(csv.DictReader(stream))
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


def run(model_name,seed=0,device_name='cuda',threads=8):
    root=Path(__file__).parent
    source=root/'BME1322-Assignment-5-2026F/assignment5-data/baselines.py'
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
    result,best,seconds=reference.train(model,loaders,device)
    result.update(best_val_macro_f1=best,seconds=seconds,device=device_name,seed=seed,
                  torch=str(torch.__version__),threads=torch.get_num_threads(),python=sys.version,
                  packages={p:importlib.metadata.version(p) for p in ['torchvision','numpy','scikit-learn','Pillow']},
                  note='Upstream per_class_recall is F1; not used as recall.')
    suffix=f'_threads{torch.get_num_threads()}' if threads!=8 else ''
    destination=root/'results'/'01_pipeline'/f'reference_{model_name}_s{seed}_{device_name}{suffix}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2))
    loaders[0].close()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['mlp','cnn','vit'])
    parser.add_argument('--compare-unmodified',action='store_true',help='Check existing original CLI evidence; no training')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--threads',type=int,default=8,help='0 keeps the upstream framework default')
    args=parser.parse_args()
    if args.compare_unmodified:
        print(json.dumps(compare_unmodified(),indent=2))
    elif args.model is None:
        parser.error('--model is required unless --compare-unmodified is used')
    else:
        print(run(args.model,args.seed,args.device,args.threads))
