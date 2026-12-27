"""Fingerprint the first real MLP update without reading validation or test data."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from data import DEFAULT_DATA, Derma
from loading import ReferenceLoader
from models import SmallMLP
from train import set_seed


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def probe(data, threads, seed):
    torch.set_num_threads(threads)
    set_seed(seed)
    with np.load(data, allow_pickle=False) as arrays:
        dataset = Derma(arrays['train_images'], arrays['train_labels'].ravel().astype(np.int64), True)
    loader = ReferenceLoader(dataset, batch_size=128, shuffle=True, num_workers=4, drop_last=True)
    model = SmallMLP().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001 / (3 * len(loader)), weight_decay=.05)
    try:
        x, y = next(iter(loader))
    finally:
        loader.close()
    hashes = dict(initial=digest(*model.state_dict().values()), images=digest(x), labels=digest(y))
    for i, layer in enumerate(model.net):
        x = layer(x)
        hashes[f'{i}_{type(layer).__name__}'] = digest(x)
    loss = torch.nn.functional.cross_entropy(x, y, label_smoothing=.1)
    loss.backward()
    hashes['gradients'] = digest(*(p.grad for p in model.parameters()))
    opt.step()
    hashes['updated'] = digest(*model.parameters())
    return dict(seed=seed, threads=torch.get_num_threads(), python=platform.python_version(),
                platform=platform.platform(), cpu=platform.processor(),
                capability=torch.backends.cpu.get_cpu_capability(),
                packages={k: version(k) for k in ('torch','torchvision','numpy','Pillow')},
                thread_env={k: os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                loss=loss.item(), hashes=hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--compare', type=Path, help='JSON from a previous run')
    args = parser.parse_args()
    result = probe(args.data, args.threads, args.seed)
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding='utf-8-sig'))
        if baseline['seed'] != args.seed:
            parser.error('Use the same seed for both probes')
        result['differences'] = [k for k, v in result['hashes'].items() if baseline['hashes'][k] != v]
    print(json.dumps(result, indent=2))
