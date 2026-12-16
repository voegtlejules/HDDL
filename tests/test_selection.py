"""Tests of the clustering + selection code (src/hddl/clustering.py, src/hddl/selection_for_clustering_methods.py).

Run from the repository root:
    uv run python tests/test_selection.py
(also works with pytest if it is installed: every test is a test_* function).

Fake embeddings only, except test_end_to_end_real_pool, which needs CIFAR-10 in data/
(uv run python -m hddl.data) and is skipped otherwise.
"""
import numpy as np

from hddl.clustering import SCORES, ClusterFit, fit_gmm, fit_kmeans, purity
from hddl.selection_for_clustering_methods import (allocate, budget_from_fraction, cluster_sampling,
                                                   pick_per_cluster, standardize, to_absolute)


def _raises(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def _blobs(n=5000, d=128, classes=10, seed=0):
    """Fake embeddings: `classes` well separated Gaussian blobs, with their true labels."""
    r = np.random.default_rng(seed)
    y = r.integers(0, classes, n)
    x = r.normal(size=(classes, d))[y] * 2 + r.normal(size=(n, d))
    return x.astype(np.float32), y


# --------------------------------------------------------------------------- standardize

def test_standardize_classic_and_min_var():
    r = np.random.default_rng(0)
    emb = r.normal(size=(2000, 6)).astype(np.float32) * [10, 1, 0.05, 0.001, 0, 5] + 3
    x, keep = standardize(emb)
    assert keep.tolist() == [True, True, True, True, False, True]      # constant dim removed
    assert np.allclose(x.mean(0), 0, atol=1e-4) and np.allclose(x.std(0), 1, atol=1e-3)
    _, keep = standardize(emb, min_var=0.01)
    assert keep.tolist() == [True, True, False, False, False, True]    # near-constant dims removed


def test_standardize_robust():
    r = np.random.default_rng(0)
    g = r.normal(size=(20000, 3)) * [3, 0.5, 1]
    assert np.abs(standardize(g)[0] - standardize(g, robust=True)[0]).max() < 0.05   # ≈ classic if Gaussian
    spiky = np.where(r.random((20000, 1)) < 0.9, 0.0, r.normal(size=(20000, 1)))      # IQR = 0
    xr, _ = standardize(spiky, robust=True)
    assert np.isfinite(xr).all() and xr.std() <= 10 + 1e-3                            # floor: scale >= 0.1 std


# --------------------------------------------------------------------------- budget / allocate

def test_budget_from_fraction():
    assert [budget_from_fraction(f, 45000) for f in (0.05, 0.1, 0.2, 0.5, 1.0)] == [2250, 4500, 9000, 22500, 45000]


def test_allocate_edge_cases():
    assert allocate([100, 5, 50], 60).tolist() == [28, 5, 27]       # small cluster taken whole
    assert allocate([100, 100, 100], 10).tolist() == [3, 3, 4]
    assert allocate([100, 0, 50], 31).tolist() == [16, 0, 15]       # empty cluster
    assert allocate([100, 5, 50], 155).tolist() == [100, 5, 50]     # whole pool
    assert allocate([100, 5, 50], 0).tolist() == [0, 0, 0]
    assert allocate([4500] * 10, 9000).tolist() == [900] * 10
    assert _raises(allocate, [100, 5, 50], -1) and _raises(allocate, [100, 5, 50], 156)


def test_allocate_random_cases():
    r = np.random.default_rng(1)
    for _ in range(20000):
        sizes = r.integers(0, 60, r.integers(1, 40))
        if sizes.sum() == 0:
            continue
        n = allocate(sizes, int(r.integers(0, sizes.sum() + 1)))   # internal assert: sum == budget, n <= sizes
        full = n == sizes
        if (~full).any():   # equal shares: nobody gets more than 1 above a non-exhausted cluster
            assert n.max() - n[~full].min() <= 1


# --------------------------------------------------------------------------- pick_per_cluster

def test_pick_per_cluster():
    labels = np.array([0] * 100 + [1] * 5 + [2] * 50)
    score = np.arange(155, dtype=float)
    rng = np.random.default_rng(0)
    p = pick_per_cluster(labels, np.array([10, 5, 0]), rng)
    assert np.bincount(labels[p], minlength=3).tolist() == [10, 5, 0] and len(np.unique(p)) == 15
    assert sorted(pick_per_cluster(labels, np.array([3, 0, 2]), rng, score, "lowest")) == [0, 1, 2, 105, 106]
    assert sorted(pick_per_cluster(labels, np.array([3, 0, 2]), rng, score, "highest")) == [97, 98, 99, 153, 154]
    assert len(pick_per_cluster(labels, np.array([0, 0, 0]), rng)) == 0
    assert _raises(pick_per_cluster, labels, np.array([1, 1, 1]), rng, take="lowest")            # no score
    assert _raises(pick_per_cluster, labels, np.array([1, 1, 1]), rng, score, take="highes")     # typo


# --------------------------------------------------------------------------- clustering + cluster_sampling

def test_cluster_sampling_kmeans_and_gmm():
    x, y = _blobs()
    x, _ = standardize(x)
    b = budget_from_fraction(0.2, len(x))
    for fit in (fit_kmeans(x, 20, 0), fit_gmm(x, 10, 0)):
        if fit.method == "gmm":
            assert fit.info["covariance_type"] == "full"            # default chosen with the BIC
        pos, info = cluster_sampling(fit, b, 0)
        assert len(pos) == b == len(np.unique(pos))
        assert np.bincount(fit.labels[pos], minlength=fit.k).tolist() == info["per_cluster"]
        assert np.array_equal(np.sort(pos), np.sort(cluster_sampling(fit, b, 0)[0]))       # same seed
        assert not np.array_equal(np.sort(pos), np.sort(cluster_sampling(fit, b, 1)[0]))   # other seed
        assert info["allocation"] == "uniform" and info["take"] == "random"
        assert purity(fit, y) > 0.9                                  # blobs are well separated


def test_scores_lowest_highest_disjoint():
    x, _ = _blobs()
    x, _ = standardize(x)
    for fit in (fit_kmeans(x, 20, 0), fit_gmm(x, 10, 0)):
        for name, f in SCORES.items():
            try:
                s = f(fit)
            except ValueError:
                continue                                             # score of the other method
            assert s.shape == (len(x),) and np.isfinite(s).all(), name
            lo, _ = cluster_sampling(fit, 500, 0, s, "lowest")
            hi, _ = cluster_sampling(fit, 500, 0, s, "highest")
            assert len(np.intersect1d(lo, hi)) == 0 and s[lo].mean() <= s[hi].mean(), name


def test_clusterfit_save_load():
    import tempfile
    from pathlib import Path
    x, _ = _blobs(n=1000, d=16)
    with tempfile.TemporaryDirectory() as d:
        for fit in (fit_kmeans(x, 5, 0), fit_gmm(x, 5, 0, pca_dim=None)):
            stem = Path(d) / f"fake__{fit.method}5_f0.2_s0"          # a dot in the name must work
            fit.save(stem)
            back = ClusterFit.load(stem)
            assert np.array_equal(back.labels, fit.labels) and back.info == fit.info and back.k == fit.k


# --------------------------------------------------------------------------- to_absolute

def test_to_absolute():
    idx = np.arange(5000) * 10 + 3
    pos = np.random.default_rng(0).choice(5000, 900, replace=False)
    sel = to_absolute(pos, idx, 900)
    assert np.all(np.diff(sel) > 0) and np.isin(sel, idx).all()
    assert _raises(to_absolute, np.array([1, 1, 2]), idx, 3)        # duplicates
    assert _raises(to_absolute, np.array([1, 2]), idx, 3)           # wrong size
    assert _raises(to_absolute, np.array([0, 5000]), idx, 2)        # out of range
    assert _raises(to_absolute, np.array([-1, 2]), idx, 2)
    assert len(to_absolute(np.array([], dtype=int), idx, 0)) == 0


# --------------------------------------------------------------------------- end to end (needs CIFAR-10)

def test_end_to_end_real_pool():
    from hddl.data import load_split
    try:
        from hddl.loaders import get_loaders
        pool, val = load_split("pool"), load_split("val")
        get_loaders(pool[:10], 256, "cpu", 0)
    except (RuntimeError, FileNotFoundError) as err:
        print(f"   skipped (CIFAR-10 / splits missing): {err}")
        return
    x, _ = standardize(np.random.default_rng(1).normal(size=(len(pool), 32)).astype(np.float32))
    fit = fit_gmm(x, 10, 0)
    for frac in (0.05, 0.2, 0.5):
        b = budget_from_fraction(frac, len(pool))
        sel = to_absolute(cluster_sampling(fit, b, 0)[0], pool, b)
        assert len(sel) == b and np.isin(sel, pool).all() and not np.isin(sel, val).any()
    train, _, _ = get_loaders(sel, 256, "cpu", 0)   # same guard as train_classifier.py (no overlap with val)
    assert len(train.y) == b


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"[ok] {name}")
    print(f"{len(tests)} tests passed")
