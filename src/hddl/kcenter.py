"""k-Center Greedy (Sener & Savarese, 2018) on the pool embeddings.

Greedy minimisation of the covering radius: start from one point, then repeatedly add the
point that is FARTHEST from every point already chosen. After b steps, every pool image is at
distance <= radius of a chosen image (2-approximation of the optimal k-center radius).

No clustering, no labels. Works on POSITIONS (rows of the embedding matrix), like
cluster_sampling; convert with selection_for_clustering_methods.to_absolute.
Inputs are expected to be standardised already (standardize), as for K-means.

Cost: one matrix-vector product (N x d) per chosen image, i.e. O(budget * N * d).
On the pool (N = 45 000, d = 128) and budget = 9 000: a few tens of seconds on CPU.
"""
from __future__ import annotations

import time

import numpy as np


def k_center_greedy(x: np.ndarray, budget: int, seed: int = 0,
                    first: int | None = None) -> tuple[np.ndarray, dict]:
    """Returns (positions in the order they were chosen, info).

    seed  : only picks the first center at random (the rest is deterministic).
    first : position of the first center, to override the random start.
    info["radius"] : covering radius of the final selection (Euclidean, in the space of x).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x)
    if not 0 <= budget <= n:
        raise ValueError(f"budget {budget} out of [0, {n}]")
    t0 = time.time()
    chosen = np.empty(budget, dtype=np.int64)
    if budget == 0:
        return chosen, {"radius": None, "first": None, "time_s": 0.0}

    sq = np.einsum("ij,ij->i", x, x)                   # ||x_i||^2, computed once
    min_d = np.full(n, np.inf, dtype=np.float32)       # squared distance to the nearest chosen point
    c = int(np.random.default_rng(seed).integers(n)) if first is None else int(first)
    if not 0 <= c < n:
        raise ValueError(f"first={first} out of [0, {n})")
    radius_trace = []                                  # radius after 1, 2, 4, 8, ... centers
    for i in range(budget):
        chosen[i] = c
        d = sq - 2.0 * (x @ x[c]) + sq[c]              # ||x_i - x_c||^2 for every i
        np.minimum(min_d, d, out=min_d)
        min_d[c] = -np.inf                             # never pick a chosen point again (duplicates)
        c = int(np.argmax(min_d))                      # farthest point from the current selection
        if (i + 1) & i == 0 or i + 1 == budget:        # after 1, 2, 4, 8, ... centers, and at the end
            r = float(np.sqrt(max(min_d[c], 0.0))) if i + 1 < n else 0.0   # max(.., 0): rounding
            radius_trace.append((i + 1, r))

    radius = radius_trace[-1][1]
    return chosen, {"radius": radius, "radius_trace": radius_trace, "first": int(chosen[0]),
                    "time_s": time.time() - t0}
