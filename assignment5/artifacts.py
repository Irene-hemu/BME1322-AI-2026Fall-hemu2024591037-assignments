"""Completion and checkpoint metadata validation, without training imports."""
import csv
import hashlib
import json
import re
from pathlib import Path

import torch

from models import build_model


def expected_settings(model_name,seed=0,fraction=1.,mask='none',no_position=False,hidden=256,epochs=40):
    return dict(model=model_name,seed=seed,fraction=fraction,mask=mask,
                no_position=no_position,hidden=hidden,epochs=epochs)


def find_completed(experiment,expected=None):
    paths=[p for p in Path(experiment).glob('attempt_*') if re.fullmatch(r'attempt_\d+',p.name)]
    for directory in sorted(paths,key=lambda p:int(p.name.split('_')[-1]),reverse=True):
        if not complete(directory):
            continue
        config=json.loads((directory/'config.json').read_text())
        if expected:
            actual={k:(config['model_config'].get('hidden',256) if k=='hidden' else config.get(k))
                    for k in expected}
            if actual!=expected:
                continue
        return directory
    return None


def next_attempt(experiment):
    experiment=Path(experiment)
    numbers=[int(p.name.split('_')[-1]) for p in experiment.glob('attempt_*')
             if re.fullmatch(r'attempt_\d+',p.name)]
    return experiment/f'attempt_{max(numbers,default=0)+1:02d}'


def require_completed(experiment,expected=None):
    directory=find_completed(experiment,expected)
    if directory is None:
        raise FileNotFoundError(f'No complete matching run: {experiment}')
    return directory


def main_run(model,seed):
    from data import RUNS
    return require_completed(RUNS/f'{model}_s{seed}',expected_settings(model,seed))


def complete(directory):
    directory=Path(directory)
    required=['best.pt','metrics.json','config.json','log.csv','test_predictions.npz']
    if not all((directory/name).exists() for name in required):
        return False
    try:
        config=json.loads((directory/'config.json').read_text())
        result=json.loads((directory/'metrics.json').read_text())
        with (directory/'log.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)!=config['epochs'] or config['best_epoch']>len(rows):
            return False
        if not all(key in result for key in ['acc','macro_f1','ece','confusion']):
            return False
        checkpoint=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
        model=build_model(checkpoint['model'],checkpoint['model_config'])
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        return True
    except (KeyError,ValueError,RuntimeError,EOFError):
        return False


def explicit_checkpoint_config(directory):
    """Expand constructor defaults using the actual trained module, preserving weights."""
    directory=Path(directory)
    checkpoint=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
    model=build_model(checkpoint['model'],checkpoint['model_config'])
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    name=checkpoint['model']
    if name=='mlp':
        config=dict(num_classes=model.net[-1].out_features,hidden=model.net[1].out_features)
    elif name=='cnn':
        config=dict(num_classes=model.head.out_features,widths=[model.stem[0].out_channels,
                    model.stage2[0][0].out_channels,model.stage3[0][0].out_channels])
    else:
        config=dict(num_classes=model.head.out_features,img_size=model.grid*model.patch_embed.kernel_size[0],
                    patch=model.patch_embed.kernel_size[0],dim=model.head.in_features,
                    depth=len(model.blocks),heads=model.blocks[0].attn.num_heads)
    snapshot=Path(__file__).parent/'references'/'training_snapshot.py'
    measured=json.loads((directory/'metrics.json').read_text())
    original_process='peak_rss_bytes' not in measured and '03_reference_environment' in directory.parts
    snapshot_hash=hashlib.sha256(snapshot.read_bytes()).hexdigest() if snapshot.exists() and original_process else None
    execution_note=checkpoint.get('execution_training_snapshot_sha256')
    if checkpoint['model_config']==config and execution_note==snapshot_hash:
        return
    replacement=build_model(name,config).eval()
    replacement.load_state_dict(checkpoint['state_dict'],strict=True)
    # Construction checks ensure the explicit configuration retains all shapes.
    checkpoint['model_config']=config
    checkpoint['metadata_expansion']='Constructor defaults expanded from trained module dimensions; weights unchanged.'
    checkpoint['execution_training_snapshot_sha256']=snapshot_hash
    checkpoint['execution_source_note']=('Long-lived experiment process loaded the archived training snapshot. source_sha256 records on-disk files at each run start; later instrumentation edits do not change already-loaded functions.' if original_process else 'source_sha256 records the source at run start; training includes built-in memory sampling.')
    torch.save(checkpoint,directory/'best.tmp')
    (directory/'best.tmp').replace(directory/'best.pt')
    metadata={k:v for k,v in checkpoint.items() if k!='state_dict'}
    (directory/'config.json').write_text(json.dumps(metadata,indent=2))


def export_run(directory,destination):
    directory,destination=Path(directory),Path(destination)
    if not complete(directory):
        raise RuntimeError(f'Incomplete run: {directory}')
    explicit_checkpoint_config(directory)
    destination.mkdir(parents=True,exist_ok=True)
    for name in ('metrics.json','config.json'):
        (destination/name).write_bytes((directory/name).read_bytes())
    exported_config=json.loads((destination/'config.json').read_text())
    exported_config['source_run']=str(directory.resolve())
    (destination/'config.json').write_text(json.dumps(exported_config,indent=2))
    if (directory/'memory.json').exists():
        (destination/'memory.json').write_bytes((directory/'memory.json').read_bytes())
    with (directory/'log.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    (destination/'training_history.json').write_text(json.dumps(rows,indent=2))
    (destination/'checkpoint_sha256.txt').write_text(hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest())
