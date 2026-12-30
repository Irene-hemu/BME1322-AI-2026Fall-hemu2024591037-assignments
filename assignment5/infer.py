"""Rebuild exclusively from checkpoint metadata; no dependency on train.py."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import DEFAULT_DATA, ROOT, Derma, load_arrays
from models import MODEL_TYPES, build_model
from helpers.evaluation import metrics


def load_checkpoint(path, device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(checkpoint['model'], checkpoint['model_config'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def logits_for(model, checkpoint, arrays, split, device, batch_size=256):
    images = arrays[f'{split}_x']
    dataset = Derma(images, arrays[f'{split}_y'],mask=checkpoint.get('mask','none'))
    # All normalization and class interpretation come from the checkpoint.
    dataset.tf.transforms[-1].mean = checkpoint['mean']
    dataset.tf.transforms[-1].std = checkpoint['std']
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    outputs = []
    for x, _ in loader:
        outputs.append(model(x.to(device)).float().cpu())
    return torch.cat(outputs)


def run(ckpt, split='test', out=None, batch_size=256, data=DEFAULT_DATA, metrics_out=None,
        expected_model=None):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, metadata = load_checkpoint(ckpt, device)
    if expected_model is not None and metadata['model'] != expected_model:
        raise ValueError(f"Expected {expected_model}, checkpoint contains {metadata['model']}")
    arrays = load_arrays(data)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    logits = logits_for(model, metadata, arrays, split, device, batch_size)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    probs = logits.softmax(1).numpy()
    if not np.isfinite(probs).all() or np.max(abs(probs.sum(1)-1.)) >= 1e-5:
        raise ValueError('Invalid probability sums')
    suffix = '' if split == 'test' else f'_{split}'
    if metadata.get('weighting') and out is None:
        suffix = f"_{metadata['weighting']}{suffix}"
    path = Path(out or ROOT/'preds'/f"{metadata['model']}_s{metadata['seed']}{suffix}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index'] + ['prob_'+c for c in metadata['classes']] + ['pred','confidence'])
        for index, row in enumerate(probs):
            writer.writerow([index]+[format(float(p), '.10g') for p in row]+[int(row.argmax()),format(float(row.max()), '.10g')])
    result = metrics(probs, arrays[f'{split}_y'])
    result.update(device=str(device), images_per_second=len(probs)/elapsed, split=split)
    destination = Path(metrics_out) if metrics_out else path.with_suffix('.metrics.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--model', choices=MODEL_TYPES, help='Check the model type stored in --ckpt')
    parser.add_argument('--split', choices=['train','val','test'], default='test')
    parser.add_argument('--out')
    parser.add_argument('--metrics-out')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    checkpoint = Path(args.ckpt).resolve()
    # Resolve runs/<model>_s<seed>/best.pt only for the local short form.
    if (not checkpoint.exists() and checkpoint.parent.parent == ROOT/'runs'
            and checkpoint.name == 'best.pt'):
        from helpers.artifacts import main_run
        model, _, seed = checkpoint.parent.name.rpartition('_s')
        if model in ('mlp', 'cnn', 'vit') and seed.isdigit():
            checkpoint = main_run(model, int(seed)) / 'best.pt'
    result = run(checkpoint, args.split, args.out, args.batch_size, metrics_out=args.metrics_out,
                 expected_model=args.model)
    print(f"device={result['device']} images_per_second={result['images_per_second']:.2f}")
