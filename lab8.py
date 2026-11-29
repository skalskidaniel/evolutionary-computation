# Lab 8 — Global convexity (fitness-distance correlation) tests
# Selective TSP with node costs (n=200, k=100).
#
# 1000 local optima per instance from random starts with greedy local search
# (2-opt intra-route + node exchange inter-route, as "Greedy 2-opt / random start"
# in Lab 3). Similarity of each optimum is measured by common edges and common
# selected nodes, either averaged over all other optima or to a single good
# solution (best of the 1000, or the best solution found by any earlier lab).

import time

import numpy as np

from lab6 import load_instance, compute_cost, check_solution, random_tour, SOL

INSTANCES = ['TSPA', 'TSPB']
RNG_SEED = 0
NUM_OPTIMA = 1000          # greedy LS local optima per instance

# Best solution found so far by any method (labs 1-7), saved as a node id list.
VERY_GOOD = {'TSPA': ('lab6_TSPA_ils_ids.csv', 'ILS (Lab 6)'),
             'TSPB': ('lab7_TSPB_lns_multi_subpath_ls_ids.csv', 'LNS 3-5 subpaths +LS (Lab 7)')}

MEASURES = ['edges', 'nodes']
VERSIONS = ['avg', 'best1000', 'verygood']


# ---------------------------------------------------------------------------
# Greedy local search: 2-opt (intra) + node exchange with an unselected node (inter)
# ---------------------------------------------------------------------------

def _twoopt_pairs(k):
    """Edge pairs (i, j), i < j, non-adjacent; edge i = (t[i], t[i+1])."""
    ii, jj = np.triu_indices(k, 2)
    keep = ~((ii == 0) & (jj == k - 1))
    return ii[keep], jj[keep]


def greedy_ls(init, D, C, k, n, rng):
    """Greedy (first-improvement) LS in a randomized browsing order.

    Every step applies an improving move chosen uniformly at random among all
    improving moves of the neighbourhood. This is the same distribution as browsing
    the neighbourhood in a uniformly random order and taking the first improving
    move; the deltas are evaluated vectorised instead of lazily.
    Returns (tour, cost, n_moves).
    """
    t = np.asarray(init, dtype=int).copy()
    used = np.zeros(n, bool)
    used[t] = True
    ii, jj = _twoopt_pairs(k)
    moves = 0
    while True:
        prev, nxt = np.roll(t, 1), np.roll(t, -1)
        U = np.flatnonzero(~used)
        inter = (D[prev[:, None], U[None, :]] + D[U[None, :], nxt[:, None]]
                 - (D[prev, t] + D[t, nxt] + C[t])[:, None] + C[U][None, :])
        a, b, c, d = t[ii], t[(ii + 1) % k], t[jj], t[(jj + 1) % k]
        twoopt = D[a, c] + D[b, d] - D[a, b] - D[c, d]
        imp_inter = np.flatnonzero(inter.ravel() < 0)
        imp_2opt = np.flatnonzero(twoopt < 0)
        total = len(imp_inter) + len(imp_2opt)
        if total == 0:
            break
        q = int(rng.integers(total))
        if q < len(imp_inter):
            p, ui = divmod(int(imp_inter[q]), n - k)
            used[t[p]] = False
            t[p] = U[ui]
            used[t[p]] = True
        else:
            m = int(imp_2opt[q - len(imp_inter)])
            i, j = ii[m], jj[m]
            t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
        moves += 1
    return t.tolist(), compute_cost(t, D, C), moves


def run_task(args):
    """Worker entry point: (instance, run_idx, seed) -> result dict."""
    name, run_idx, seed = args
    pr = load_instance(name)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    init = random_tour(pr['n'], pr['k'], rng)
    tour, cost, moves = greedy_ls(init, pr['dist'], pr['costs'], pr['k'], pr['n'], rng)
    return {'instance': name, 'run': run_idx, 'cost': int(cost), 'iters': moves,
            'time': time.perf_counter() - t0, 'tour': [int(v) for v in tour]}


# ---------------------------------------------------------------------------
# Similarity measures
# ---------------------------------------------------------------------------

def node_matrix(tours, n):
    """Binary (m, n) matrix: row r marks the nodes selected by tour r."""
    M = np.zeros((len(tours), n), np.float32)
    for r, t in enumerate(tours):
        M[r, t] = 1
    return M


def edge_matrix(tours, n):
    """Binary (m, n*n) matrix of undirected edges (min, max) of each tour."""
    M = np.zeros((len(tours), n * n), np.float32)
    for r, t in enumerate(tours):
        t = np.asarray(t)
        u = np.roll(t, -1)
        M[r, np.minimum(t, u) * n + np.maximum(t, u)] = 1
    return M


def similarity_matrix(tours, n, measure):
    """(m, m) matrix of common edges or common selected nodes (integers)."""
    M = edge_matrix(tours, n) if measure == 'edges' else node_matrix(tours, n)
    return np.rint(M @ M.T).astype(int)


def similarity_to(tours, ref, n, measure):
    """Similarity of every tour to a single reference tour."""
    f = edge_matrix if measure == 'edges' else node_matrix
    return np.rint(f(tours, n) @ f([ref], n)[0]).astype(int)


def load_very_good(name):
    fname, label = VERY_GOOD[name]
    tour = [int(l) for l in open(SOL / fname) if l.strip()]
    return tour, label


def fdc_data(tours, costs, ref_tour, n, measure, version):
    """x (objective) and y (similarity) for one chart.

    avg:      mean similarity to the other m-1 optima.
    best1000: similarity to the best of the m optima; that optimum itself is excluded.
    verygood: similarity to ref_tour (not one of the optima).
    """
    costs = np.asarray(costs)
    if version == 'avg':
        S = similarity_matrix(tours, n, measure)
        y = (S.sum(axis=1) - np.diag(S)) / (len(tours) - 1)
        return costs, y
    if version == 'best1000':
        b = int(np.argmin(costs))
        y = similarity_to(tours, tours[b], n, measure)
        keep = np.arange(len(tours)) != b
        return costs[keep], y[keep]
    return costs, similarity_to(tours, ref_tour, n, measure)


MEASURE_LABEL = {'edges': 'common edges', 'nodes': 'common selected nodes'}
VERSION_LABEL = {'avg': 'average similarity to the other 999 optima',
                 'best1000': 'similarity to the best of 1000 optima',
                 'verygood': 'similarity to the very good solution'}
