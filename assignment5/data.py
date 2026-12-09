"""Fixed official splits and reference augmentation order."""
from pathlib import Path
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs' / '03_reference_environment'
_DATA_CANDIDATES = [ROOT/'assignment5-data/dermamnist_28.npz',
                    ROOT.parent/'assignment5-data/dermamnist_28.npz',
                    ROOT/'BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz']
DEFAULT_DATA = (Path(os.environ['ASSIGNMENT5_DATA']).expanduser().resolve()
                if os.environ.get('ASSIGNMENT5_DATA') else
                next((p for p in _DATA_CANDIDATES if p.is_file()),_DATA_CANDIDATES[0]))
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
# per-channel statistics of the 7007 training images (0-1 scale) -- training split only
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)


class Derma(Dataset):
    def __init__(self, images, labels, train=False, mask='none'):
        self.images, self.labels = images, labels
        if mask not in ('none','border','center'):
            raise ValueError(f'Unknown mask: {mask}')
        self.mask = mask
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = self.tf(Image.fromarray(self.images[i]))
        if self.mask != 'none':
            # Apply the probe after augmentation, preserving an exact fixed frame.
            # Raw black pixels correspond to -mean/std in standardized space.
            visible = torch.zeros(28,28,dtype=torch.bool)
            visible[4:-4,4:-4] = True
            if self.mask == 'border':
                visible = ~visible
            normalizer = self.tf.transforms[-1]
            black = -torch.tensor(normalizer.mean)/torch.tensor(normalizer.std)
            image[:,~visible] = black[:,None]
        return image, int(self.labels[i])


def load_arrays(path):
    d = np.load(path)
    out = {}
    for split in ("train", "val", "test"):
        out[f"{split}_x"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_y"] = d[f"{split}_labels"].ravel().astype(np.int64)
        if out[f'{split}_x'].shape[1:] != (28,28,3):
            raise ValueError(f'Unexpected image shape for {split}')
        if not np.isin(out[f'{split}_y'],np.arange(7)).all():
            raise ValueError(f'Invalid class labels in {split}')
    return out


