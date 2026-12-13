"""CIFAR-10 : téléchargement, splits figés et chargement.

Préparer les données (une seule fois) :
    uv run python -m hddl.data

Ensuite, n'importe où (scripts, notebooks) :
    from hddl.data import get_cifar10, load_split
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms

# src/hddl/data.py -> racine du repo (le paquet est installé en mode éditable par `uv sync`)
REPO_ROOT = Path(__file__).resolve().parents[2]
# Dossier des images : data/ par défaut, modifiable avec la variable CIFAR10_DIR (ex. stockage partagé sur le serveur)
DATA_DIR = Path(os.environ.get("CIFAR10_DIR", REPO_ROOT / "data"))
# Indices des splits : petits fichiers COMMITÉS, identiques pour tout le groupe
SPLIT_DIR = REPO_ROOT / "splits"

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
# Écart-type réel par canal sur le train. Les valeurs (0.2023, 0.1994, 0.2010) qu'on voit souvent
# sont une moyenne d'écarts-types par image, pas l'écart-type du dataset.
CIFAR_STD = (0.2470, 0.2435, 0.2616)

TRANSFORMS = {
    # AE / VAE : pixels bruts dans [0, 1], pour une loss de reconstruction MSE ou BCE
    "ae": transforms.ToTensor(),
    # Classifieur, entraînement : augmentation + normalisation
    "cls_train": transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]),
    # Classifieur, évaluation (val / test) : normalisation seule
    "cls_eval": transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]),
}


# --------------------------------------------------------------------------- chargement

def get_cifar10(train: bool, transform: str = "cls_eval", root: Path = DATA_DIR) -> datasets.CIFAR10:
    """Charge CIFAR-10 depuis le disque. Ne télécharge jamais : voir `uv run python -m hddl.data`."""
    try:
        return datasets.CIFAR10(root=root, train=train, download=False,
                                transform=TRANSFORMS[transform])
    except RuntimeError as err:
        raise RuntimeError(
            f"CIFAR-10 introuvable dans {root}. Lancez d'abord : uv run python -m hddl.data"
        ) from err


def load_split(name: str) -> np.ndarray:
    """Indices ('pool' ou 'val') dans le train officiel de 50 000 images."""
    path = SPLIT_DIR / f"cifar10_{name}_idx.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} manquant. Lancez : uv run python -m hddl.data")
    return np.load(path)


def get_cifar10_datasets():
    """Compatibilité avec l'ancien code : (train_ae, train_cls, val_cls, test)."""
    pool, val = load_split("pool"), load_split("val")
    train_ae = Subset(get_cifar10(True, "ae"), pool)
    train_cls = Subset(get_cifar10(True, "cls_train"), pool)
    val_cls = Subset(get_cifar10(True, "cls_eval"), val)
    test = get_cifar10(False, "cls_eval")
    return train_ae, train_cls, val_cls, test


# --------------------------------------------------------------------------- préparation

def make_val_split(targets, val_per_class: int = 500, seed: int = 0):
    """Validation stratifiée tirée du train officiel. Pool = le reste."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    val = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(targets == c), size=val_per_class, replace=False)
        for c in range(len(CLASSES))
    ]))
    pool = np.setdiff1d(np.arange(len(targets)), val)
    return pool, val


def _sha1(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr, dtype=np.int64).tobytes()).hexdigest()


def prepare(root: Path = DATA_DIR, val_per_class: int = 500, seed: int = 0, force: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # torchvision télécharge l'archive (~170 Mo) seulement si elle manque et vérifie son MD5
    train = datasets.CIFAR10(root=root, train=True, download=True)
    test = datasets.CIFAR10(root=root, train=False, download=True)

    SPLIT_DIR.mkdir(exist_ok=True)
    pool_path = SPLIT_DIR / "cifar10_pool_idx.npy"
    val_path = SPLIT_DIR / "cifar10_val_idx.npy"
    if pool_path.exists() and val_path.exists() and not force:
        pool, val = np.load(pool_path), np.load(val_path)
        print("Splits existants réutilisés (fichiers commités dans splits/).")
    else:
        pool, val = make_val_split(train.targets, val_per_class, seed)
        np.save(pool_path, pool)
        np.save(val_path, val)
        print("Nouveaux splits écrits dans splits/ : pensez à les commiter.")

    targets = np.asarray(train.targets)
    info = {
        "seed": seed,
        "val_per_class": val_per_class,
        "sizes": {"pool": int(len(pool)), "val": int(len(val)), "test": len(test)},
        "pool_per_class": np.bincount(targets[pool], minlength=10).tolist(),
        "pool_idx_sha1": _sha1(pool),
        "val_idx_sha1": _sha1(val),
    }
    (SPLIT_DIR / "cifar10_split_info.json").write_text(json.dumps(info, indent=2))

    assert len(np.intersect1d(pool, val)) == 0 and len(pool) + len(val) == len(train)
    print(f"Données : {root}")
    print(f"pool : {len(pool)} | val : {len(val)} | test : {len(test)}")
    print(f"pool_idx_sha1 : {info['pool_idx_sha1'][:12]}  (doit être identique chez tout le monde)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Télécharge CIFAR-10 et prépare les splits.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--val-per-class", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="régénère les splits (déconseillé)")
    args = parser.parse_args()
    prepare(args.data_dir, args.val_per_class, args.seed, args.force)