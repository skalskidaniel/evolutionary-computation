# Lab 7 — Large Neighborhood Search (LNS)
# Selective TSP with node costs (n=200, k=100).
#
# Destroy operators: random nodes, single subpath, 3-5 subpaths, and a
# randomized cost-aware removal (probability grows with the removal gain).
# Repair operator: greedy weighted 2-regret cycle insertion (Lab 2).
# Local search: list-of-improving-moves steepest LS (Lab 5, reused via lab6.py).

import time

import numpy as np

from lab6 import (load_instance, compute_cost, check_solution, random_tour,
                  used_from, steepest_ls)

INSTANCES = ['TSPA', 'TSPB']
RNG_SEED = 0
NUM_RUNS = 20              # runs of each LNS version per instance
DESTROY_FRAC = 0.30        # fraction of the k tour nodes removed by every destroy operator
W_REGRET, W_COST = 1.0, 1.0  # weighted 2-regret repair (Lab 2 default weights)
HEUR_ALPHA = 2.0           # exponent of the removal gain in the cost-aware destroy

# Average running time of a single MSLS run measured in Lab 6 (20 runs, 400 LS each).
MSLS_TIME = {'TSPA': 21.705, 'TSPB': 24.078}

DESTROYS = ['random', 'subpath', 'multi_subpath', 'costaware']


# ---------------------------------------------------------------------------
# Destroy operators. Each returns the remaining partial cycle (relative order kept).
# ---------------------------------------------------------------------------

def destroy_random(tour, D, C, r, rng):
    """Remove r nodes at uniformly random positions."""
    k = len(tour)
    drop = set(rng.choice(k, size=r, replace=False).tolist())
    return [v for i, v in enumerate(tour) if i not in drop]


def destroy_subpath(tour, D, C, r, rng):
    """Remove one contiguous subpath of r nodes starting at a random position."""
    k = len(tour)
    s = int(rng.integers(k))
    return [tour[(s + r + i) % k] for i in range(k - r)]


def _random_composition(total, parts, rng):
    """Random split of `total` into `parts` positive integers."""
    cuts = np.sort(rng.choice(np.arange(1, total), size=parts - 1, replace=False))
    return np.diff(np.concatenate(([0], cuts, [total]))).tolist()


def destroy_multi_subpath(tour, D, C, r, rng):
    """Remove m ~ U{3,4,5} disjoint subpaths with random lengths summing to r.

    Removed lengths and kept gaps are random compositions of r and k - r, so the
    subpaths never overlap or touch; the pattern is rotated by a random offset.
    """
    k = len(tour)
    m = int(rng.integers(3, 6))
    lens = _random_composition(r, m, rng)
    gaps = _random_composition(k - r, m, rng)
    s = int(rng.integers(k))
    keep = []
    pos = s
    for L, g in zip(lens, gaps):
        pos += L
        keep.extend(tour[(pos + i) % k] for i in range(g))
        pos += g
    return keep


def destroy_costaware(tour, D, C, r, rng, alpha=HEUR_ALPHA):
    """Randomized removal of "bad" nodes.

    Removal gain of node v with tour neighbours p, q:
        g(v) = D[p,v] + D[v,q] - D[p,q] + C[v]  (objective decrease if v is dropped)
    r nodes are sampled without replacement with probability ~ g(v)^alpha, so
    costly nodes and nodes on long detours are removed more often, but every node
    can be removed.
    """
    t = np.asarray(tour, dtype=int)
    p, q = np.roll(t, 1), np.roll(t, -1)
    g = D[p, t] + D[t, q] - D[p, q] + C[t]
    w = np.maximum(g, 1).astype(float) ** alpha
    drop = set(rng.choice(len(t), size=r, replace=False, p=w / w.sum()).tolist())
    return [v for i, v in enumerate(tour) if i not in drop]


DESTROY_FN = {'random': destroy_random, 'subpath': destroy_subpath,
              'multi_subpath': destroy_multi_subpath, 'costaware': destroy_costaware}


# ---------------------------------------------------------------------------
# Repair: greedy weighted 2-regret cycle insertion (Lab 2) from a partial cycle
# ---------------------------------------------------------------------------

def repair_weighted_regret(partial, D, C, k, n, w_regret=W_REGRET, w_cost=W_COST):
    """Insert unselected nodes into the partial cycle until it has k nodes.

    Candidate c maximises w_regret * (2nd best - best insertion delta) - w_cost * best,
    and is inserted at its best edge. All unselected nodes (including the ones just
    removed) are candidates.
    """
    t = list(partial)
    used = np.zeros(n, bool)
    used[t] = True
    while len(t) < k:
        cand = np.flatnonzero(~used)
        ta = np.asarray(t, dtype=int)
        nxt = np.roll(ta, -1)
        d = D[np.ix_(cand, ta)] + D[np.ix_(cand, nxt)] - D[ta, nxt][None, :] + C[cand][:, None]
        part = np.partition(d, 1, axis=1)
        best, second = part[:, 0], part[:, 1]
        score = w_regret * (second - best) - w_cost * best
        i = int(np.argmax(score))
        j = int(np.argmin(d[i]))
        t.insert(j + 1, int(cand[i]))
        used[cand[i]] = True
    return t


# ---------------------------------------------------------------------------
# LNS
# ---------------------------------------------------------------------------

def lns_run(D, C, k, n, destroy, use_ls, time_budget, rng, frac=DESTROY_FRAC):
    """Single LNS run from a random solution (always locally searched first).

    Accepts y iff f(y) < f(x). The time budget covers the whole run, including the
    initial local search. Returns (best_tour, best_cost, n_iterations).
    """
    t0 = time.perf_counter()
    r = int(round(frac * k))
    destroy_fn = DESTROY_FN[destroy]
    init = random_tour(n, k, rng)
    x, fx = steepest_ls(init, used_from(init, n), D, C, k, n)
    iters = 0
    while time.perf_counter() - t0 < time_budget:
        y = repair_weighted_regret(destroy_fn(x, D, C, r, rng), D, C, k, n)
        if use_ls:
            y, fy = steepest_ls(y, used_from(y, n), D, C, k, n)
        else:
            fy = compute_cost(y, D, C)
        iters += 1
        if fy < fx:
            x, fx = y, fy
    return x, int(fx), iters


def run_task(args):
    """Worker entry point: (instance, destroy, use_ls, run_idx, seed) -> result dict."""
    name, destroy, use_ls, run_idx, seed = args
    pr = load_instance(name)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    tour, cost, iters = lns_run(pr['dist'], pr['costs'], pr['k'], pr['n'],
                                destroy, use_ls, MSLS_TIME[name], rng)
    return {'instance': name, 'destroy': destroy, 'ls': use_ls, 'run': run_idx,
            'cost': cost, 'iters': iters, 'time': time.perf_counter() - t0,
            'tour': [int(v) for v in tour]}


def method_key(destroy, use_ls):
    return f"lns_{destroy}_{'ls' if use_ls else 'nols'}"


def method_label(destroy, use_ls):
    names = {'random': 'random nodes', 'subpath': 'single subpath',
             'multi_subpath': '3-5 subpaths', 'costaware': 'cost-aware (heur.)'}
    return f"LNS {names[destroy]}, {'+LS' if use_ls else 'no LS'}"
