"""Trace equivalence of reference and reused-worker augmentation streams."""
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import DEFAULT_DATA, Derma, load_arrays
from loading import ReferenceLoader


def trace(loader_class):
    torch.manual_seed(714)
    arrays = load_arrays(DEFAULT_DATA)
    loader = loader_class(Derma(arrays['train_x'][:1031],arrays['train_y'][:1031],True),
                          batch_size=128,shuffle=True,num_workers=4,drop_last=True)
    rows=[]
    started=time.perf_counter()
    for epoch in range(3):
        h=hashlib.sha256()
        for x,y in loader:
            h.update(x.numpy().tobytes())
            h.update(y.numpy().tobytes())
        # Emulate validation iterator's base seed and unrelated parent draws.
        torch.empty((),dtype=torch.int64).random_()
        rows.append(dict(epoch=epoch,sha256=h.hexdigest(),rng=torch.get_rng_state().tolist()))
    if isinstance(loader,ReferenceLoader):
        loader.close()
    return rows,time.perf_counter()-started


if __name__=='__main__':
    original,seconds_original=trace(DataLoader)
    reused,seconds_reused=trace(ReferenceLoader)
    assert original==reused,'Augmentation or parent RNG differs'
    result=dict(exact_match=True,epochs=3,samples=1031,workers=4,
                reference_seconds=seconds_original,reused_seconds=seconds_reused,
                hashes=[row['sha256'] for row in original])
    path=Path(__file__).parent/'results'/'01_pipeline'
    path.mkdir(parents=True,exist_ok=True)
    (path/'loader_equivalence.json').write_text(json.dumps(result,indent=2))
    print(result)
