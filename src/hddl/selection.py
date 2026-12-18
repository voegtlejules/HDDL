"""One entry point for every selection method: select_subset(method, ...) -> sub-dataset.

    method = "random"   uniform draw in the pool (same result as loaders.random_subset)
             "kcenter"  k-Center Greedy on the standardised embeddings (hddl.kcenter)
             "kmeans"   K-means, same number of images per cluster  } then, in each cluster:
             "gmm"      GMM (PCA 32, full covariance), same rule     } take = random | lowest | highest
                                                                       of a score (hddl.clustering.SCORES)

Returns ABSOLUTE indices into the 50k CIFAR-10 train set (sorted, inside the pool), i.e. what
train_classifier.py --subset and loaders.get_loaders expect, plus an info dict for the JSON.
as_dataset() turns them into a torch Subset if a Dataset is needed.

Example:
    from hddl.selection import load_embedding, select_subset
    emb, idx = load_embedding("vae_conv_d128_b1_s0")
    sel, info = select_subset("kcenter", emb, idx, fraction=0.2, seed=0, min_var=0.01)
    sel, info = select_subset("kmeans", emb, idx, fraction=0.2, seed=0,
                              score="centroid_distance", take="lowest")
    np.save("outputs/subsets/<name>.npy", sel)

Labels are never used here.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from hddl.clustering import FITS, SCORES, ClusterFit
from hddl.kcenter import k_center_greedy
from hddl.selection_for_clustering_methods import (budget_from_fraction, cluster_sampling,
                                                   standardize, to_absolute)

METHODS = ("random", "kcenter", "kmeans", "gmm")
TAKES = ("random", "lowest", "highest")
# Which clustering provides the arrays each score needs
SCORE_METHOD = {
    "centroid_distance": "kmeans",
    "distance_ratio": "kmeans",
    "posterior_entropy": "gmm",
    "posterior_margin": "gmm",
    "low_density": "gmm",
}
assert set(SCORE_METHOD) == set(SCORES), "add every new score of clustering.SCORES to SCORE_METHOD"

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_embedding(name: str, emb_dir: str | Path = REPO_ROOT / "outputs" / "embeddings"):
    """(emb (N, d) float32, idx (N,) int64) as written by compute_embeddings.py."""
    emb_dir = Path(emb_dir)
    emb = np.load(emb_dir / f"{name}.npy")
    idx = np.load(emb_dir / f"{name}.idx.npy")
    if len(emb) != len(idx):
        raise ValueError(f"{name}: {len(emb)} embeddings but {len(idx)} indices")
    if not np.isfinite(emb).all():
        raise ValueError(f"{name}: NaN / inf in the embeddings")
    return emb, idx


def check_args(method: str, score: str | None = None, take: str = "random") -> None:
    """Raises ValueError for an impossible combination, before any computation."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} ({' | '.join(METHODS)})")
    if take not in TAKES:
        raise ValueError(f"unknown take {take!r} ({' | '.join(TAKES)})")
    if method in ("random", "kcenter"):
        if score is not None or take != "random":
            raise ValueError(f"method {method!r} takes no score / take")
        return
    if take != "random" and score is None:
        raise ValueError(f"take={take!r} needs a score")
    if score is not None:
        if score not in SCORES:
            raise ValueError(f"unknown score {score!r} ({' | '.join(SCORES)})")
        if SCORE_METHOD[score] != method:
            raise ValueError(f"score {score!r} needs a {SCORE_METHOD[score]} fit, not {method}")


def select_subset(method: str, emb: np.ndarray | None, idx: np.ndarray, *,
                  fraction: float | None = None, budget: int | None = None, seed: int = 0,
                  k: int = 10, score: str | None = None, take: str = "random",
                  min_var: float = 0.0, robust: bool = False,
                  fit: ClusterFit | None = None, fit_kwargs: dict | None = None):
    """Selects a subset of the pool. Returns (indices, info).

    method     : "random" | "kcenter" | "kmeans" | "gmm"
    emb, idx   : embedding matrix (N, d) and the absolute index of each row (<emb>.idx.npy).
                 emb may be None for "random".
    fraction / budget : give exactly one (fraction of N, or number of images).
    seed       : first center (kcenter), clustering and draw (kmeans / gmm), draw (random).
    k          : number of clusters (kmeans / gmm).
    score, take: rule inside each cluster (kmeans / gmm only), see clustering.SCORES.
    min_var, robust : standardisation (kcenter / kmeans / gmm). min_var=0.01 for the VAE.
    fit        : an already computed ClusterFit (cache) to skip the clustering; it must have
                 been fitted on the same standardised embedding.
    fit_kwargs : extra arguments of fit_kmeans / fit_gmm (n_init, pca_dim, covariance_type).

    indices : sorted int64 array of absolute indices into the 50k train set.
    info    : method, budget, seed, timings and the method's own diagnostics
              (radius for kcenter; per_cluster, fit_info for kmeans / gmm).
    """
    check_args(method, score, take)
    idx = np.asarray(idx)
    n = len(idx)
    if (fraction is None) == (budget is None):
        raise ValueError("give exactly one of fraction / budget")
    if budget is None:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction {fraction} out of (0, 1]")
        budget = budget_from_fraction(fraction, n)
    if not 0 <= budget <= n:
        raise ValueError(f"budget {budget} out of [0, {n}]")
    if method != "random":
        if emb is None:
            raise ValueError(f"method {method!r} needs the embeddings")
        if len(emb) != n:
            raise ValueError(f"{len(emb)} embeddings but {n} indices")

    info = {"method": method, "budget": int(budget), "fraction": fraction, "seed": seed}
    t0 = time.time()

    if method == "random":
        # rng.choice(n) then idx[pos] = rng.choice(idx): identical to loaders.random_subset
        pos = np.random.default_rng(seed).choice(n, size=budget, replace=False)
    else:
        x, keep = standardize(emb, min_var, robust)
        info["standardize"] = {"min_var": min_var, "robust": robust,
                               "dims_kept": int(keep.sum()), "dims_in": int(emb.shape[1])}
        if method == "kcenter":
            pos, kc_info = k_center_greedy(x, budget, seed)
            info.update(radius=kc_info["radius"], radius_trace=kc_info["radius_trace"],
                        first=kc_info["first"])
        else:
            if fit is None:
                fit = FITS[method](x, k, seed, **(fit_kwargs or {}))
            elif fit.method != method or fit.k != k or len(fit.labels) != n:
                raise ValueError(f"given fit is {fit.method} K={fit.k} on {len(fit.labels)} rows, "
                                 f"expected {method} K={k} on {n}")
            s = SCORES[score](fit) if score is not None else None
            pos, cs_info = cluster_sampling(fit, budget, seed, s, take)
            info.update(k=k, score=score, take=take, per_cluster=cs_info["per_cluster"],
                        fit_info=fit.info)

    indices = to_absolute(pos, idx, budget)
    info["selection_time_s"] = time.time() - t0
    return indices, info


def as_dataset(indices: np.ndarray, transform: str = "cls_train"):
    """torch Subset of the CIFAR-10 train set (transform: see data.TRANSFORMS)."""
    from torch.utils.data import Subset

    from hddl.data import get_cifar10

    return Subset(get_cifar10(True, transform), np.asarray(indices).tolist())
