"""Fast in-memory loaders for the classifier, built on the fixed splits of hddl.data.

The whole split is kept as one tensor and the augmentation (pad-4 random crop + horizontal
flip, same as hddl.data.TRANSFORMS["cls_train"]) is done per batch: much faster than a
torchvision DataLoader on CPU (no per-image PIL work, no worker processes).

All indices are absolute indices into the official 50,000-image CIFAR-10 train set.
"""
from __future__ import annotations

import numpy as np
import torch

from hddl.data import CIFAR_MEAN, CIFAR_STD, get_cifar10, load_split


def load_pool_images(limit: int | None = None):
    """Pool images as raw pixels in [0, 1] (as TRANSFORMS["ae"]), for the encoders.

    Returns (x float32 tensor N x 3 x 32 x 32, idx int64 array of absolute train indices).
    No augmentation, no normalisation. `limit` keeps the first N pool images (smoke tests).
    """
    idx = load_split("pool")
    if limit is not None:
        idx = idx[:limit]
    x = torch.from_numpy(get_cifar10(True).data[idx]).permute(0, 3, 1, 2).float().div_(255)
    return x.contiguous(), idx


def random_subset(fraction: float, seed: int) -> np.ndarray:
    """Uniform random subset of the pool (lower baseline). fraction=1.0 -> the whole pool."""
    pool = load_split("pool")
    if fraction >= 1.0:
        return pool
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=int(round(fraction * len(pool))), replace=False))


class InMemoryLoader:
    def __init__(self, x_uint8, y, batch_size, train, device="cpu", seed=0):
        x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255)  # N,3,32,32 in [0,1]
        self.x = x.to(device)
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
        self.mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
        self.bs, self.train = batch_size, train
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs

    def _augment(self, x):
        b, dev = x.shape[0], x.device
        xp = torch.nn.functional.pad(x, (4, 4, 4, 4))  # zero padding, as RandomCrop(padding=4)
        ox = torch.randint(0, 9, (b,), generator=self.gen).to(dev)
        oy = torch.randint(0, 9, (b,), generator=self.gen).to(dev)
        ar = torch.arange(32, device=dev)
        rows = (oy[:, None] + ar)[:, None, :, None]
        cols = (ox[:, None] + ar)[:, None, None, :]
        x = xp[torch.arange(b, device=dev)[:, None, None, None],
               torch.arange(3, device=dev)[None, :, None, None], rows, cols]
        flip = (torch.rand(b, generator=self.gen) < 0.5).to(dev)
        x[flip] = x[flip].flip(3)
        return x

    def __iter__(self):
        n = len(self.y)
        order = (torch.randperm(n, generator=self.gen) if self.train else torch.arange(n)).to(self.x.device)
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            x = self.x[idx]
            if self.train:
                x = self._augment(x)
            yield (x - self.mean) / self.std, self.y[idx]


def get_loaders(train_indices, batch_size=256, device="cpu", seed=0):
    """(train, val, test) in-memory loaders. train_indices must lie in the pool."""
    train_ds, test_ds = get_cifar10(True), get_cifar10(False)
    x_tr, y_tr = train_ds.data, np.asarray(train_ds.targets)
    val_idx = load_split("val")
    train_indices = np.asarray(train_indices)
    assert not np.isin(train_indices, val_idx).any(), "training subset overlaps the validation split"
    train = InMemoryLoader(x_tr[train_indices], y_tr[train_indices], batch_size, True, device, seed)
    val = InMemoryLoader(x_tr[val_idx], y_tr[val_idx], 1000, False, device)
    test = InMemoryLoader(test_ds.data, test_ds.targets, 1000, False, device)
    return train, val, test
