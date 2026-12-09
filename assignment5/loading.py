"""Reuse Windows workers while reproducing fresh-worker RNG initialization.

Pinned to the installed PyTorch worker seeding contract. verify_loading.py checks
every augmented tensor, label and parent RNG state against ordinary DataLoader.
"""
import multiprocessing as mp
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torch.utils.data._utils.worker import _generate_state


class EpochDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.shared_seed = mp.Value('q', -1)
        self.local_seed = -1

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        base_seed = self.shared_seed.value
        if base_seed != self.local_seed:
            worker_id = get_worker_info().id
            random.seed(base_seed + worker_id)
            torch.manual_seed(base_seed + worker_id)
            np.random.seed(_generate_state(base_seed, worker_id))
            self.local_seed = base_seed
        return self.dataset[index]


class ReferenceLoader(DataLoader):
    def __init__(self, dataset, **kwargs):
        if kwargs.get('num_workers', 0) > 0:
            dataset = EpochDataset(dataset)
            kwargs['persistent_workers'] = True
        super().__init__(dataset, **kwargs)

    def __iter__(self):
        if self.persistent_workers and self._iterator is not None:
            # Fresh DataLoader iterators consume exactly this draw before sampling.
            self.dataset.shared_seed.value = torch.empty((), dtype=torch.int64).random_(generator=self.generator).item()
        return super().__iter__()

    def close(self):
        if self._iterator is not None:
            self._iterator._shutdown_workers()
            self._iterator = None
