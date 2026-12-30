"""Run selection, checkpoint validation and compact exports."""
import csv
import hashlib
import json
import re
import os
import time
import pickle
import zipfile

from pathlib import Path

import numpy as np
import torch

from data import ROOT, RUNS
from models import build_model, default_config


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main_experiments():
    for model in ('mlp', 'cnn', 'vit'):
        for seed in range(3):
            yield dict(name=f'{model}_s{seed}', model_name=model, seed=seed)


def run_missing(base, experiments):
    for entry in experiments:
        settings = entry.copy()
        directory = base / settings.pop('name')
        existing = find_completed(directory, expected_settings(**settings))
        if existing:
            print('Reuse', existing.relative_to(ROOT), flush=True)
        else:
            if os.getenv('ASSIGNMENT5_REUSE_ONLY') == '1':
                raise FileNotFoundError(f'Retraining disabled: {directory}')
            from train import run
            run(out=next_attempt(directory), **settings)


def expected_settings(model_name,seed=0,fraction=1.,mask='none',no_position=False,hidden=256,epochs=40,weighting=None):
    return dict(model=model_name,seed=seed,fraction=fraction,mask=mask,
                no_position=no_position,hidden=hidden,epochs=epochs,weighting=weighting)


def find_completed(experiment,expected=None):
    paths=[p for p in Path(experiment).glob('attempt_*') if re.fullmatch(r'attempt_\d+',p.name)]
    for directory in sorted(paths,key=lambda p:int(p.name.split('_')[-1]),reverse=True):
        if not complete(directory):
            continue
        config=read(directory/'config.json')
        if expected:
            actual={k:(config['model_config'].get('hidden',256) if k=='hidden' else config.get(k))
                    for k in expected}
            if (actual!=expected or config['model_config']!=default_config(config['model'], expected.get('hidden',256))
                    or config['workers']!=4):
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
    return require_completed(RUNS/f'{model}_s{seed}',expected_settings(model,seed))


def complete(directory):
    directory=Path(directory)
    required=['best.pt','metrics.json','config.json','log.csv','test_predictions.npz']
    if not all((directory/name).exists() for name in required):
        return False
    try:
        config=read(directory/'config.json')
        result=read(directory/'metrics.json')
        with (directory/'log.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        if not rows or [int(r['epoch']) for r in rows] != list(range(1, config['epochs']+1)):
            return False
        best = max(rows, key=lambda row: float(row['val_macro_f1']))
        if int(best['epoch']) != config['best_epoch'] or float(best['val_macro_f1']) != config['best_val_macro_f1']:
            return False
        if not all(key in result for key in ['acc','macro_f1','ece','confusion']):
            return False
        checkpoint=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
        if checkpoint.get('weighting') != config.get('weighting'):
            return False
        for field in ('model', 'seed', 'best_epoch', 'best_val_macro_f1'):
            if not checkpoint[field] == config[field] == result[field]:
                return False
        for field in ('classes','mean','std','model_config','mask','no_position','fraction','data_sha256','protocol'):
            if json.loads(json.dumps(checkpoint[field])) != config[field]:
                return False
        with np.load(directory/'test_predictions.npz') as predictions:
            logits, labels = predictions['logits'], predictions['labels']
            if logits.shape != (2005,7) or labels.shape != (2005,) or not np.isfinite(logits).all():
                return False
            matrix = np.bincount(7*labels + logits.argmax(1), minlength=49)
            if not np.array_equal(matrix, np.asarray(result['confusion']).ravel()):
                return False
        model=build_model(checkpoint['model'],checkpoint['model_config'])
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        return True
    except (KeyError,ValueError,RuntimeError,EOFError,TypeError,OSError,pickle.UnpicklingError,zipfile.BadZipFile):
        return False



RESULTS = ROOT / 'results'
# Unmodified baseline_scores.json from BME1322-Assignment-5-2026F/assignment5-data.
BASELINE = ROOT / 'helpers' / 'baseline_scores.json'


def write_result(name, payload):
    path = RESULTS / (name + '.json')
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if re.search(r'[A-Za-z]:\\\\|[A-Za-z]:/(?!/)|git_status|harness[/\\\\]', text):
        raise ValueError(f'Local machine metadata in {name}')
    RESULTS.mkdir(exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text + '\n', encoding='utf-8')
    try:
        # Windows readers can briefly hold a handle without delete sharing.
        for attempt in range(7):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def update_result(name, **entries):
    path = RESULTS / (name + '.json')
    previous = read(path) if path.exists() else {}
    write_result(name, {**previous, **entries})


def history(directory):
    with (directory / 'log.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def run_record(directory):
    config = read(directory / 'config.json')
    keys = ('model_config', 'epochs', 'workers', 'mask', 'no_position', 'fraction',
            'weighting', 'data_sha256', 'protocol', 'python', 'torch')
    indices = config['train_indices']
    return dict(metrics=read(directory / 'metrics.json'),
                config={k: config[k] for k in keys if k in config},
                sample_count=len(indices),
                indices_sha256=hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest(),
                checkpoint_sha256=hashlib.sha256((directory / 'best.pt').read_bytes()).hexdigest(),
                memory=read(directory / 'memory.json'))
