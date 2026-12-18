"""Tests of k-Center Greedy (src/hddl/kcenter.py) and of select_subset (src/hddl/selection.py).

Run from the repository root:
    uv run python tests/test_select_subset.py
"""
import numpy as np

from hddl.clustering import fit_kmeans
from hddl.kcenter import k_center_greedy
from hddl.selection import METHODS, check_args, select_subset
from hddl.selection_for_clustering_methods import standardize


def _raises(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def _blobs(n=3000, d=32, classes=10, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, classes, n)
    x = r.normal(size=(classes, d))[y] * 2 + r.normal(size=(n, d))
    return x.astype(np.float32), y


def _naive_kcenter(x, budget, first):
    """Textbook version, full distance matrix: reference for the fast one."""
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    chosen = [first]
    for _ in range(budget - 1):
        dmin = d[:, chosen].min(1)
        dmin[chosen] = -1
        chosen.append(int(np.argmax(dmin)))
    return np.array(chosen), float(d[:, chosen].min(1).max())


# --------------------------------------------------------------------------- k-Center Greedy

def test_kcenter_matches_naive():
    x = np.random.default_rng(0).normal(size=(300, 5)).astype(np.float32)
    for budget in (1, 2, 10, 40):
        pos, info = k_center_greedy(x, budget, first=7)
        ref, radius = _naive_kcenter(x.astype(np.float64), budget, 7)
        assert np.array_equal(pos, ref), budget
        assert abs(info["radius"] - radius) < 1e-4, (info["radius"], radius)


def test_kcenter_is_greedy():
    """Each pick is the farthest point from the previous ones, up to float32 rounding
    (exact ties at 1e-8 may be broken differently from a float64 reference)."""
    x = np.random.default_rng(0).normal(size=(300, 5))
    pos, _ = k_center_greedy(x, 150, first=7)
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    for i in range(1, len(pos)):
        dmin = d[:, pos[:i]].min(1)
        assert dmin[pos[i]] >= dmin.max() - 1e-5, i


def test_kcenter_properties():
    x, _ = _blobs()
    pos, info = k_center_greedy(x, 500, seed=0)
    assert len(pos) == 500 == len(np.unique(pos))
    radii = [r for _, r in info["radius_trace"]]
    assert all(a >= b for a, b in zip(radii, radii[1:]))             # radius never increases
    assert np.array_equal(pos, k_center_greedy(x, 500, seed=0)[0])   # same seed, same selection
    assert pos[0] != k_center_greedy(x, 500, seed=1)[0][0]           # seed changes the start
    # covering radius: every point is within `radius` of a chosen one
    d = np.sqrt(((x[:, None, :] - x[pos][None, :, :]) ** 2).sum(-1)).min(1)
    assert abs(d.max() - info["radius"]) < 1e-3


def test_kcenter_edge_cases():
    x = np.repeat(np.eye(4, dtype=np.float32), 5, axis=0)            # 4 distinct points, 5 copies each
    pos, info = k_center_greedy(x, 20, seed=0)
    assert sorted(pos) == list(range(20)) and info["radius"] == 0.0  # whole set, no repeat
    assert len(np.unique(np.argmax(x[pos[:4]], 1))) == 4             # first 4 = the 4 distinct points
    assert len(k_center_greedy(x, 0)[0]) == 0
    assert _raises(k_center_greedy, x, 21) and _raises(k_center_greedy, x, -1)
    assert _raises(k_center_greedy, x, 3, first=20)


# --------------------------------------------------------------------------- select_subset

def test_check_args():
    check_args("kcenter")
    check_args("kmeans", "centroid_distance", "lowest")
    check_args("gmm", "low_density", "highest")
    check_args("gmm")
    assert _raises(check_args, "kcentre")                            # typo
    assert _raises(check_args, "kcenter", "low_density")             # no score for kcenter
    assert _raises(check_args, "random", take="lowest")
    assert _raises(check_args, "kmeans", None, "lowest")             # take without score
    assert _raises(check_args, "gmm", "centroid_distance", "lowest") # score of the other method
    assert _raises(check_args, "kmeans", "centroid_distance", "highes")


def test_select_subset_all_methods():
    emb, _ = _blobs()
    idx = np.arange(len(emb)) * 10 + 3                               # fake absolute indices
    for method in METHODS:
        kw = {"score": "centroid_distance", "take": "lowest"} if method == "kmeans" else {}
        sel, info = select_subset(method, emb, idx, fraction=0.2, seed=0, **kw)
        assert len(sel) == 600 == info["budget"] and np.all(np.diff(sel) > 0), method
        assert np.isin(sel, idx).all(), method
        again, _ = select_subset(method, emb, idx, budget=600, seed=0, **kw)
        assert np.array_equal(sel, again), method                    # reproducible
    _, info = select_subset("kcenter", emb, idx, fraction=0.2)
    assert info["radius"] > 0 and info["standardize"]["dims_kept"] == 32
    _, info = select_subset("gmm", emb, idx, fraction=0.2, fit_kwargs={"n_init": 1})
    assert sum(info["per_cluster"]) == 600 and info["fit_info"]["n_init"] == 1


def test_select_subset_reuses_fit_and_checks():
    emb, _ = _blobs()
    idx = np.arange(len(emb))
    fit = fit_kmeans(standardize(emb)[0], 10, 0)
    a, _ = select_subset("kmeans", emb, idx, fraction=0.1, fit=fit)
    b, _ = select_subset("kmeans", emb, idx, fraction=0.1)           # refit, same seed
    assert np.array_equal(a, b)
    assert _raises(select_subset, "gmm", emb, idx, fraction=0.1, fit=fit)        # wrong method
    assert _raises(select_subset, "kmeans", emb, idx, fraction=0.1, k=5, fit=fit)
    assert _raises(select_subset, "kcenter", emb, idx)                           # no budget
    assert _raises(select_subset, "kcenter", emb, idx, fraction=0.1, budget=10)  # both
    assert _raises(select_subset, "kcenter", None, idx, fraction=0.1)            # no embeddings
    assert _raises(select_subset, "kcenter", emb[:10], idx, fraction=0.1)        # size mismatch
    assert _raises(select_subset, "kcenter", emb, idx, fraction=1.5)


def test_random_matches_random_subset():
    try:
        from hddl.data import load_split
        from hddl.loaders import random_subset
        pool = load_split("pool")
    except FileNotFoundError as err:
        print(f"   skipped (splits missing): {err}")
        return
    for frac, seed in ((0.2, 0), (0.05, 3)):
        sel, _ = select_subset("random", None, pool, fraction=frac, seed=seed)
        assert np.array_equal(sel, random_subset(frac, seed))


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"[ok] {name}")
    print(f"{len(tests)} tests passed")
