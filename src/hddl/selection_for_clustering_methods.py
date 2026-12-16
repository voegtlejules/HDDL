"""Sélection de sous-ensembles à partir d'un clustering des embeddings du pool.

Conventions : ligne i des embeddings <-> indice absolu idx[i] (<emb>.idx.npy).
Les fonctions travaillent sur des POSITIONS (lignes) et ne voient jamais les labels.
to_absolute() convertit en indices du train de 50k, attendus par train_classifier.py --subset.
"""
from __future__ import annotations

import numpy as np

from hddl.clustering import ClusterFit

# For clustering, a standardisation is needed
def standardize(emb: np.ndarray, min_var: float = 0.0, robust: bool = False):
    emb = np.asarray(emb, dtype=np.float32)
    var = emb.var(axis=0)
    keep = var > min_var
    x = emb[:, keep]
    std = np.sqrt(var[keep])
    if robust:
        center = np.median(x, axis=0)
        q75, q25 = np.percentile(x, [75, 25], axis=0)
        scale = np.maximum((q75 - q25) / 1.349, 0.1 * std)
    else:
        center = x.mean(axis=0)
        scale = std
    return (x - center) / scale, keep

def budget_from_fraction(fraction: float, n: int) -> int:
    return int(round(fraction * n))

def allocate(sizes: np.ndarray, budget: int) -> np.ndarray:
    """Même nombre d'images par groupe ; un groupe trop petit est pris en entier
    et ce qui lui manque est réparti entre les groupes plus grands."""
    sizes = np.asarray(sizes, dtype=np.int64)
    if not 0 <= budget <= sizes.sum():
        raise ValueError(f"budget {budget} hors de [0, {sizes.sum()}]")
    n = np.zeros(len(sizes), dtype=np.int64)
    left = budget
    order = np.argsort(sizes, kind="stable")      # du plus petit groupe au plus grand
    for i, c in enumerate(order):
        share = left // (len(order) - i)          # part égale de ce qui reste, entre les groupes restants
        n[c] = min(sizes[c], share)               # un petit groupe donne tout ce qu'il a
        left -= n[c]
    assert n.sum() == budget and (n <= sizes).all()
    return n

def pick_per_cluster(labels: np.ndarray, n_per: np.ndarray, rng: np.random.Generator,
                     score: np.ndarray | None = None, take: str = "random") -> np.ndarray:
    """Prend n_per[c] images dans chaque groupe c.
    take = "random"  : tirage uniforme sans remise (score ignoré)
           "lowest"  : les n_per[c] plus petits scores (prototypes, zones denses)
           "highest" : les n_per[c] plus grands scores (bord, ambigus, atypiques)
    """
    if take != "random" and score is None:
        raise ValueError(f"take={take!r} demande un score")
    chosen = []
    for c, n_c in enumerate(n_per):
        if n_c == 0:
            continue
        members = np.flatnonzero(labels == c)
        if take == "random":
            chosen.append(rng.choice(members, size=n_c, replace=False))
        elif take in ("lowest", "highest"):
            order = members[np.argsort(score[members], kind="stable")]
            chosen.append(order[:n_c] if take == "lowest" else order[-n_c:])
        else:
            raise ValueError(f"take inconnu {take!r} (random | lowest | highest)")
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)

def cluster_sampling(fit: ClusterFit, budget: int, seed: int,
                     score: np.ndarray | None = None, take: str = "random"):
    """Même nombre d'images par groupe, puis choix dans chaque groupe. Renvoie (positions, info)."""
    n_per = allocate(fit.sizes, budget)
    rng = np.random.default_rng(seed)
    pos = pick_per_cluster(fit.labels, n_per, rng, score, take)
    info = {"allocation": "uniform", "take": take, "per_cluster": n_per.tolist()}
    return pos, info

def to_absolute(pos: np.ndarray, idx: np.ndarray, budget: int) -> np.ndarray:
    """Positions (lignes des embeddings) -> indices absolus triés du train de 50k, avec vérifications."""
    pos = np.asarray(pos)
    if len(pos) != budget or len(np.unique(pos)) != budget:
        raise ValueError(f"{budget} positions distinctes attendues, reçu {len(pos)} "
                         f"({len(np.unique(pos))} distinctes)")
    if budget > 0 and (pos.min() < 0 or pos.max() >= len(idx)):
        raise ValueError("positions hors de la matrice d'embeddings")
    return np.sort(np.asarray(idx)[pos])