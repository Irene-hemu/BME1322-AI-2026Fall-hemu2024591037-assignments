"""Three-seed residual CNN comparison, separate from the nine reference runs."""
import os

import numpy as np
import torch

from data import CLASSES, DEFAULT_DATA, MEAN, ROOT, STD, check_data, load_arrays
from helpers.artifacts import complete, history, read, run_record
from helpers.evaluation import metrics
from helpers.summary import KEYS
from infer import load_checkpoint, logits_for
from models import default_config


def collect(directory, seed, arrays, digest):
    if not complete(directory):
        raise ValueError(f'Incomplete residual run: {directory}')
    config = read(directory / 'config.json')
    expected = dict(model='res_cnn', model_config=default_config('res_cnn'), seed=seed,
                    epochs=40, workers=4, threads=8, eval_workers=0, device='cpu',
                    fraction=1., mask='none', weighting=None, data_sha256=digest,
                    classes=CLASSES, mean=list(MEAN), std=list(STD))
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Residual run settings differ: {directory}')
    record = run_record(directory)
    if record['memory']['sampling_seconds'] != 0.5 or config['protocol']['amp']:
        raise ValueError(f'Expected CPU FP32 with 0.5 s memory sampling: {directory}')
    model, meta = load_checkpoint(directory / 'best.pt', 'cpu')
    with torch.no_grad():
        x = torch.zeros(1, 3, 28, 28)
        grid = list(model.stage3(model.stage2(model.stage1(x))).shape[1:])
    params = sum(p.numel() for p in model.parameters())
    if grid[1:] != [7, 7] or params != record['metrics']['params'] or not 400_000 <= params <= 900_000:
        raise ValueError(f'Unexpected feature map or parameter count: {grid}, {params}')

    # Verify the saved predictions against the checkpoint and official test labels.
    logits = logits_for(model, meta, arrays, 'test', 'cpu')
    with np.load(directory / 'test_predictions.npz') as saved:
        np.testing.assert_array_equal(saved['labels'], arrays['test_y'])
        np.testing.assert_allclose(logits.numpy(), saved['logits'], rtol=0, atol=1e-6)
    measured = metrics(logits.softmax(1).numpy(), arrays['test_y'])
    for key, value in measured.items():
        np.testing.assert_allclose(value, record['metrics'][key], rtol=0, atol=1e-10)
    trace = history(directory)
    record['config'].update(threads=config['threads'], eval_workers=config['eval_workers'])
    record['metrics'].update(mel_recall=measured['per_class_recall'][CLASSES.index('mel')],
                             feature_shape_chw=grid,
                             epoch_seconds=float(trace[-1]['seconds']) / len(trace),
                             peak_rss_mib=record['memory']['peak_rss_bytes'] / 2**20)
    return record


def run_three():
    torch.set_num_threads(8)
    arrays = load_arrays(DEFAULT_DATA)
    digest = check_data()['sha256']
    runs = {}
    for seed in range(3):
        name = f'res_cnn_s{seed}'
        directory = ROOT / 'runs' / name
        if not directory.exists():
            if os.getenv('ASSIGNMENT5_REUSE_ONLY') == '1':
                raise FileNotFoundError(f'Retraining disabled: {directory}')
            if torch.cuda.is_available():
                raise RuntimeError('Use the CPU environment for the residual CNN comparison.')
            from train import run
            run(model_name='res_cnn', seed=seed)
        runs[name] = collect(directory, seed, arrays, digest)

    fields = (*KEYS, 'mel_recall', 'params', 'epoch_seconds', 'seconds', 'peak_rss_mib')
    stats = {}
    for field in fields:
        values = [r['metrics'][field] for r in runs.values()]
        stats[field] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=0)))
    return dict(model='ResSmallCNN', ddof=0, runs=runs, summary=stats,
                feature_shape_chw=runs['res_cnn_s0']['metrics']['feature_shape_chw'])
