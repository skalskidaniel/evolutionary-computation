# Lab 9 — Hybrid evolutionary algorithm (HEA)
# Selective TSP with node costs (n=200, k=100).
#
# Steady-state elite population of 20 distinct local optima, parents drawn
# uniformly, offspring replaces the worst member if it is better and its
# objective value is not already in the population.
# Recombination: Op1 (common nodes/edges kept, the rest random) and Op2 (one
# parent minus the nodes missing from the other, repaired with the Lab 7 LNS
# repair). Local search: LM steepest LS (Lab 5, via lab6.py).
# Op2 converges prematurely, so it is also run with a restart of the population
# (best member kept) after RESTART_AFTER offspring without a population change.

import time

import numpy as np

from lab6 import (load_instance, compute_cost, check_solution, random_tour,
                  used_from, steepest_ls)
from lab7 import repair_weighted_regret, MSLS_TIME

INSTANCES = ['TSPA', 'TSPB']
RNG_SEED = 0
NUM_RUNS = 20              # runs of each HEA version per instance
POP_SIZE = 20              # elite population size
RESTART_AFTER = 300        # offspring without a population change before a restart

# (operator, local search after recombination, restart on stagnation)
VERSIONS = [('op1', True, False), ('op2', True, False), ('op2', False, False),
            ('op2', True, True), ('op2', False, True)]


# ---------------------------------------------------------------------------
# Recombination operators
# ---------------------------------------------------------------------------

def _edges(tour):
    t = np.asarray(tour)
    u = np.roll(t, -1)
    return set(zip(np.minimum(t, u).tolist(), np.maximum(t, u).tolist()))


def recombine_op1(a, b, D, C, k, n, rng):
    """Op1: keep common nodes and edges, fill up with random nodes, join at random.

    Common edges split the common nodes into subpaths (a common node without a
    common edge is a single-node subpath). Random nodes outside the common set are
    added as single-node subpaths until there are k nodes. The subpaths are joined
    in a random order, each in a random direction.
    """
    common = set(a) & set(b)
    adj = {v: [] for v in common}
    for u, v in _edges(a) & _edges(b):
        adj[u].append(v)
        adj[v].append(u)
    paths, seen = [], set()
    for s in common:
        if s in seen or len(adj[s]) == 2:
            continue
        path, prev, cur = [s], None, s          # walk from a path end
        seen.add(s)
        while True:
            nxt = [w for w in adj[cur] if w != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            seen.add(cur)
        paths.append(path)
    if len(seen) < len(common):                 # all edges common: identical parents
        return list(a)
    rest = np.array(sorted(set(range(n)) - common))
    paths += [[int(v)] for v in rng.choice(rest, size=k - len(common), replace=False)]
    child = []
    for i in rng.permutation(len(paths)):
        child.extend(paths[i][::-1] if rng.random() < 0.5 else paths[i])
    return child


def recombine_op2(a, b, D, C, k, n, rng):
    """Op2: a random parent without the nodes absent from the other, then LNS repair."""
    if rng.random() < 0.5:
        a, b = b, a
    in_b = set(b)
    return repair_weighted_regret([v for v in a if v in in_b], D, C, k, n)


RECOMBINE = {'op1': recombine_op1, 'op2': recombine_op2}


# ---------------------------------------------------------------------------
# Hybrid evolutionary algorithm
# ---------------------------------------------------------------------------

def _fill_population(pop, fit, D, C, k, n, rng, pop_size, deadline=float('inf')):
    """Add random starts + LS until pop_size members with distinct costs (or the deadline)."""
    while len(pop) < pop_size and time.perf_counter() < deadline:
        init = random_tour(n, k, rng)
        x, fx = steepest_ls(init, used_from(init, n), D, C, k, n)
        if fx not in fit:
            pop.append(x)
            fit.append(fx)


def hea_run(D, C, k, n, op, use_ls, time_budget, rng, restart=False,
            pop_size=POP_SIZE, restart_after=RESTART_AFTER):
    """Single steady-state HEA run. The time budget covers the whole run, including
    building the initial population.

    With restart=True, after restart_after consecutive offspring that did not change
    the population, all members except the best are replaced by new random starts + LS.
    Returns (best_tour, best_cost, n_offspring, last_change, n_restarts), where
    last_change is the index of the last offspring that entered the population.
    """
    t0 = time.perf_counter()
    pop, fit = [], []
    _fill_population(pop, fit, D, C, k, n, rng, pop_size)
    recombine = RECOMBINE[op]
    iters = last_change = restarts = stall = 0
    while time.perf_counter() - t0 < time_budget:
        i, j = rng.choice(pop_size, size=2, replace=False)
        y = recombine(pop[i], pop[j], D, C, k, n, rng)
        if use_ls:
            y, fy = steepest_ls(y, used_from(y, n), D, C, k, n)
        else:
            fy = compute_cost(y, D, C)
        iters += 1
        w = int(np.argmax(fit))
        if fy < fit[w] and fy not in fit:
            pop[w], fit[w] = y, fy
            last_change, stall = iters, 0
        else:
            stall += 1
        if restart and stall >= restart_after:
            b = int(np.argmin(fit))
            pop, fit = [pop[b]], [fit[b]]
            _fill_population(pop, fit, D, C, k, n, rng, pop_size, t0 + time_budget)
            restarts += 1
            stall = 0
    b = int(np.argmin(fit))
    return pop[b], int(fit[b]), iters, last_change, restarts


def run_task(args):
    """Worker entry point: (instance, op, use_ls, restart, run_idx, seed) -> result dict."""
    name, op, use_ls, restart, run_idx, seed = args
    pr = load_instance(name)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    tour, cost, iters, last_change, restarts = hea_run(
        pr['dist'], pr['costs'], pr['k'], pr['n'], op, use_ls, MSLS_TIME[name], rng, restart)
    return {'instance': name, 'op': op, 'ls': use_ls, 'restart': restart, 'run': run_idx,
            'cost': cost, 'iters': iters, 'last_change': last_change, 'restarts': restarts,
            'time': time.perf_counter() - t0, 'tour': [int(v) for v in tour]}


def method_key(op, use_ls, restart):
    return f"hea_{op}_{'ls' if use_ls else 'nols'}{'_restart' if restart else ''}"


def method_label(op, use_ls, restart):
    names = {'op1': 'Op1 (common + random)', 'op2': 'Op2 (parent + repair)'}
    return f"HEA {names[op]}, {'+LS' if use_ls else 'no LS'}{', restarts' if restart else ''}"
