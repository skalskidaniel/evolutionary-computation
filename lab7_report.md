# Lab 7 — Large Neighborhood Search (LNS)

Authors: Wiktor Talarek 160225, Daniel Skalski 160261

This report covers the Lab 7 assignment: **large neighborhood search** for the **selective TSP with node costs**. Each iteration removes 30% of the tour (destroy) and rebuilds it with the weighted 2-regret heuristic from Lab 2 (repair). Four destroy operators — the three required ones and one randomized cost-aware heuristic of our own — are used separately, each with and without the LM steepest local search (Lab 5) after repair: **8 LNS versions** (6 required + 2 for the heuristic operator).

## 1. Description of the problem

We are given a set of `n = 200` nodes (instances `TSPA`, `TSPB` in `data/TSPA.csv`, `data/TSPB.csv`).

- `(x, y)` — position in the plane,
- `cost[i] >= 0` — price paid if node `i` is visited.

Goal: **select exactly `k = ceil(n / 2) = 100` nodes and find a Hamiltonian cycle** through them minimizing:

```
f(tour) = sum_i dist[tour[i], tour[(i+1) mod k]] + sum_i cost[tour[i]]
```

where `dist` is the Euclidean distance rounded to the nearest integer:

```
dist[i,j] = round(sqrt((x_i-x_j)^2 + (y_i-y_j)^2))
```

Methodological constraints (same as in Labs 1-6):

- The distance matrix is precomputed once after loading the instance.
- Optimization methods access only `dist` and `costs`, never `(x, y)`. Coordinates are used only for visualization.

## 2. Implemented algorithms — pseudocode

Common notation: `n` nodes, select `k`, `D` distance matrix, `C` node costs, `x` current cyclic tour, `r = round(0.3 * k) = 30` nodes removed by every destroy operator.

### 2.1 LNS main loop

```text
LNS(D, C, k, n, destroy, use_ls, time_budget, rng):
    x <- STEEPEST_LM(random solution)      # LS is always applied to the start solution
    while elapsed < time_budget:           # budget covers the whole run, incl. the initial LS
        y <- REPAIR(DESTROY(x, r))
        if use_ls: y <- STEEPEST_LM(y)
        if f(y) < f(x): x <- y             # strict improvement (minimisation; the task's f(y) > f(x) is for maximisation)
        iterations += 1
    return x, iterations
```

### 2.2 Destroy operators

Every operator removes `r = 30` of the `k = 100` tour nodes. The remaining 70 nodes keep their cyclic order, i.e. the result is a partial cycle in which each removed segment is bridged by a direct edge. Removed nodes become unselected and may be re-inserted by the repair.

- **Random nodes** — `r` tour positions drawn uniformly without replacement.
- **Single subpath** — a uniformly random start position `s`; nodes `x[s], ..., x[s+r-1]` (cyclically) are removed.
- **3-5 subpaths** — `m ~ U{3,4,5}`. Removed lengths `L_1..L_m` are a uniform random composition of `r` into `m` positive parts and kept gaps `G_1..G_m` a uniform random composition of `k - r`. The pattern `L_1 G_1 L_2 G_2 ... L_m G_m` is laid around the cycle from a random offset, so the subpaths are disjoint and never adjacent (every gap has at least one kept node).
- **Cost-aware removal (own heuristic)** — for each tour node `v` with tour neighbours `p, q`:

  ```text
  g(v) = D[p,v] + D[v,q] - D[p,q] + C[v]        # objective decrease if v alone is dropped
  P(v is removed) ∝ max(g(v), 1)^α,  α = 2       # r nodes drawn without replacement
  ```

  `g(v)` is the node's cost plus the detour it causes, so expensive nodes and nodes incident to long edges are removed much more often. The floor `max(·, 1)` keeps every node's probability non-zero, so the operator is randomized, not deterministic. `α = 2` was chosen a priori and is not tuned.

### 2.3 Repair operator — greedy weighted 2-regret (Lab 2, `greedy_weighted_cycle`)

```text
REPAIR(partial):
    while |partial| < k:
        for each unselected node c (including the nodes just removed):
            delta(c, e) = D[a,c] + D[c,b] - D[a,b] + C[c]   for every edge e = (a,b) of the partial cycle
            score(c)    = w_r * (2nd_best(delta) - best(delta)) - w_c * best(delta)    # w_r = w_c = 1
        insert c* = argmax score at its best edge
    return partial
```

This is the best Lab 2 construction heuristic on TSPA. On TSPB the NN-based weighted variant was better as a constructor (mean 55698.9 vs 57863.3). We still use the cycle-based variant on both instances: it extends the partial cycle directly and needs no cycle breaking, and the repair always starts from a 70-node partial cycle, not from a single node, so the constructor ranking does not carry over directly.

### 2.4 Local search

`STEEPEST_LM` — steepest local search with a list of improving moves (Lab 5); neighbourhood: 2-opt intra-route edge exchange + inter-route node exchange. It is the same implementation as in Lab 6.

## 3. Computational experiment

Each of the 8 LNS versions is run 20 times per instance, every run from its own random solution with its own seed (`np.random.SeedSequence(0)`). The stopping condition is the average running time of one MSLS run measured in Lab 6: **TSPA 21.705 s, TSPB 24.078 s**. Runs are executed in 4 parallel worker processes (one run per process; Apple M5 with 4 performance cores); the run order is shuffled so machine load affects all LNS versions equally. Lab 6 MSLS/ILS ran serially, so parallel execution (memory bandwidth, thermals) may give LNS slightly less compute within the same wall-clock budget; the comparison with Lab 6 is therefore, if anything, conservative for LNS. Differences between LNS versions are tested with the two-sided Mann-Whitney U test on the 20 final costs (α = 0.05). Lab 6 stored only summary values, so no test against MSLS/ILS is possible.

## 4. Results

### 4.1 Objective function: mean (min-max), 20 runs per instance

Best LNS value per instance and column in bold. Reference methods are in 4.4.

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | LNS random nodes, no LS | 72345.2 | 71695 | 73443 |
| TSPA | LNS single subpath, no LS | 72500.6 | 71928 | 73173 |
| TSPA | LNS 3-5 subpaths, no LS | 71787.5 | 71661 | 72274 |
| TSPA | LNS cost-aware (heur.), no LS | 72426.9 | 71791 | 73146 |
| TSPA | LNS random nodes, +LS | 72310.6 | 71697 | 73044 |
| TSPA | LNS single subpath, +LS | 72141.6 | 71870 | 73052 |
| TSPA | LNS 3-5 subpaths, +LS | **71699.9** | **71649** | **71766** |
| TSPA | LNS cost-aware (heur.), +LS | 72308.2 | 71664 | 72900 |
| TSPB | LNS random nodes, no LS | 49082.7 | 48256 | 49848 |
| TSPB | LNS single subpath, no LS | 49895.9 | 49042 | 51135 |
| TSPB | LNS 3-5 subpaths, no LS | 49062.7 | 48271 | 49865 |
| TSPB | LNS cost-aware (heur.), no LS | 49382.8 | 48359 | 50393 |
| TSPB | LNS random nodes, +LS | 49008.2 | 48248 | **49688** |
| TSPB | LNS single subpath, +LS | 49503.9 | 48379 | 51067 |
| TSPB | LNS 3-5 subpaths, +LS | **48630.9** | **48215** | 49849 |
| TSPB | LNS cost-aware (heur.), +LS | 49128.3 | 48379 | 50042 |

### 4.2 Running time, 20 runs per instance

The time per run equals the budget by construction (it includes the initial local search); the table is kept for consistency with previous reports.

| Instance | Method | total [s] | per run [s] |
|:---|:---|---:|---:|
| TSPA | LNS random nodes, no LS | 434.13 | 21.707 |
| TSPA | LNS single subpath, no LS | 434.13 | 21.707 |
| TSPA | LNS 3-5 subpaths, no LS | 434.13 | 21.706 |
| TSPA | LNS cost-aware (heur.), no LS | 434.13 | 21.706 |
| TSPA | LNS random nodes, +LS | 434.14 | 21.707 |
| TSPA | LNS single subpath, +LS | 434.14 | 21.707 |
| TSPA | LNS 3-5 subpaths, +LS | 434.13 | 21.707 |
| TSPA | LNS cost-aware (heur.), +LS | 434.14 | 21.707 |
| TSPB | LNS random nodes, no LS | 481.58 | 24.079 |
| TSPB | LNS single subpath, no LS | 481.60 | 24.080 |
| TSPB | LNS 3-5 subpaths, no LS | 481.59 | 24.080 |
| TSPB | LNS cost-aware (heur.), no LS | 481.59 | 24.079 |
| TSPB | LNS random nodes, +LS | 481.60 | 24.080 |
| TSPB | LNS single subpath, +LS | 481.60 | 24.080 |
| TSPB | LNS 3-5 subpaths, +LS | 481.59 | 24.079 |
| TSPB | LNS cost-aware (heur.), +LS | 481.60 | 24.080 |
| TSPA | MSLS / ILS (Lab 6) | 434.10 / 434.93 | 21.705 / 21.747 |
| TSPB | MSLS / ILS (Lab 6) | 481.57 / 482.80 | 24.078 / 24.140 |

### 4.3 Number of iterations of the LNS main loop per run

One iteration = destroy + repair (+ LS). Iterations are not comparable work units with ILS steps (Lab 6: 7879.2 / 10090.2 LS runs per run): an LNS iteration rebuilds 30 nodes with the regret heuristic, an ILS step is a 5-node kick + LS.

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | LNS random nodes, no LS | 7179.8 | 6616 | 7631 |
| TSPA | LNS single subpath, no LS | 7231.3 | 6525 | 7594 |
| TSPA | LNS 3-5 subpaths, no LS | 7313.6 | 6831 | 7543 |
| TSPA | LNS cost-aware (heur.), no LS | 7150.1 | 6838 | 7527 |
| TSPA | LNS random nodes, +LS | 6176.1 | 5787 | 6486 |
| TSPA | LNS single subpath, +LS | 5979.7 | 5704 | 6332 |
| TSPA | LNS 3-5 subpaths, +LS | 6126.9 | 5765 | 6422 |
| TSPA | LNS cost-aware (heur.), +LS | 6147.9 | 5796 | 6479 |
| TSPB | LNS random nodes, no LS | 8001.5 | 7330 | 8374 |
| TSPB | LNS single subpath, no LS | 8038.9 | 7394 | 8448 |
| TSPB | LNS 3-5 subpaths, no LS | 8027.8 | 7398 | 8363 |
| TSPB | LNS cost-aware (heur.), no LS | 8031.7 | 7564 | 8281 |
| TSPB | LNS random nodes, +LS | 6705.9 | 6231 | 7013 |
| TSPB | LNS single subpath, +LS | 6418.1 | 5991 | 6920 |
| TSPB | LNS 3-5 subpaths, +LS | 6660.1 | 6199 | 7037 |
| TSPB | LNS cost-aware (heur.), +LS | 6681.6 | 6287 | 7011 |

### 4.4 Reference values from previous labs (not part of this experiment)

MSLS and ILS: Lab 6, 20 runs, same time budget. Local search and greedy: 200 runs. Rows marked † are the components used inside LNS (local search and repair).

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | MSLS (Lab 6, 20 runs) | 73810.6 | 73199 | 74143 |
| TSPA | ILS (Lab 6, 20 runs) | 71788.6 | 71559 | 72213 |
| TSPA | Best LS overall: greedy 2-opt, greedy start (Lab 3) | 72977.8 | 71955 | 74711 |
| TSPA | LM steepest LS, random start (Lab 5) † | 76679.1 | 73284 | 80508 |
| TSPA | Greedy weighted 2-regret cycle (Lab 2) † | 73353.5 | 72011 | 75532 |
| TSPA | Greedy weighted 2-regret NN (Lab 2) | 75549.4 | 72419 | 78504 |
| TSPB | MSLS (Lab 6, 20 runs) | 50284.1 | 49688 | 50714 |
| TSPB | ILS (Lab 6, 20 runs) | 48446.8 | 48225 | 48966 |
| TSPB | Best LS overall: greedy 2-opt, random start (Lab 3) | 52507.0 | 50178 | 55159 |
| TSPB | LM steepest LS, random start (Lab 5) † | 52708.5 | 50202 | 55616 |
| TSPB | Greedy weighted 2-regret cycle (Lab 2) † | 57863.3 | 52731 | 63370 |
| TSPB | Greedy weighted 2-regret NN (Lab 2) | 55698.9 | 50485 | 61406 |

## 5. Visualization of the best solutions

Node colour encodes the node cost. **The colour scale is identical in every figure** (`viridis`, global minimum and maximum node cost over both instances); every figure has its own colorbar. Background dots are all 200 nodes; the selected 100 nodes are coloured points with a black edge, connected by a closed black polyline.

**The figures are shown separately, one below another.**

### TSPA

#### LNS random nodes, no LS — best = 71695

![TSPA LNS random nodes, no LS](figures/lab7_TSPA_lns_random_nols.png)

#### LNS single subpath, no LS — best = 71928

![TSPA LNS single subpath, no LS](figures/lab7_TSPA_lns_subpath_nols.png)

#### LNS 3-5 subpaths, no LS — best = 71661

![TSPA LNS 3-5 subpaths, no LS](figures/lab7_TSPA_lns_multi_subpath_nols.png)

#### LNS cost-aware (heur.), no LS — best = 71791

![TSPA LNS cost-aware (heur.), no LS](figures/lab7_TSPA_lns_costaware_nols.png)

#### LNS random nodes, +LS — best = 71697

![TSPA LNS random nodes, +LS](figures/lab7_TSPA_lns_random_ls.png)

#### LNS single subpath, +LS — best = 71870

![TSPA LNS single subpath, +LS](figures/lab7_TSPA_lns_subpath_ls.png)

#### LNS 3-5 subpaths, +LS — best = 71649

![TSPA LNS 3-5 subpaths, +LS](figures/lab7_TSPA_lns_multi_subpath_ls.png)

#### LNS cost-aware (heur.), +LS — best = 71664

![TSPA LNS cost-aware (heur.), +LS](figures/lab7_TSPA_lns_costaware_ls.png)

### TSPB

#### LNS random nodes, no LS — best = 48256

![TSPB LNS random nodes, no LS](figures/lab7_TSPB_lns_random_nols.png)

#### LNS single subpath, no LS — best = 49042

![TSPB LNS single subpath, no LS](figures/lab7_TSPB_lns_subpath_nols.png)

#### LNS 3-5 subpaths, no LS — best = 48271

![TSPB LNS 3-5 subpaths, no LS](figures/lab7_TSPB_lns_multi_subpath_nols.png)

#### LNS cost-aware (heur.), no LS — best = 48359

![TSPB LNS cost-aware (heur.), no LS](figures/lab7_TSPB_lns_costaware_nols.png)

#### LNS random nodes, +LS — best = 48248

![TSPB LNS random nodes, +LS](figures/lab7_TSPB_lns_random_ls.png)

#### LNS single subpath, +LS — best = 48379

![TSPB LNS single subpath, +LS](figures/lab7_TSPB_lns_subpath_ls.png)

#### LNS 3-5 subpaths, +LS — best = 48215

![TSPB LNS 3-5 subpaths, +LS](figures/lab7_TSPB_lns_multi_subpath_ls.png)

#### LNS cost-aware (heur.), +LS — best = 48379

![TSPB LNS cost-aware (heur.), +LS](figures/lab7_TSPB_lns_costaware_ls.png)

## 6. Best solutions as node index lists

For each instance and method, the cost and the ordered list of the 100 selected node indices (0-based). The lists are also saved to `solutions/lab7_{instance}_{method}_ids.csv` (one node id per line).

### TSPA

**LNS random nodes, no LS:** cost=71695

```
[144, 67, 16, 51, 35, 185, 102, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 60, 108, 152, 100, 123, 160, 49, 11, 63, 149, 116, 168, 97, 127, 69, 129, 104, 92, 171, 2, 189, 187, 30, 141, 87, 45, 73, 135, 114, 181, 192, 158, 58, 84, 134, 72, 176, 174, 150, 106, 113, 89, 42, 151, 138, 182, 57, 64, 107, 88, 78, 193, 153, 170, 146, 159, 130, 47, 93, 50, 3, 169, 1, 101, 29, 178, 184, 136, 186, 164, 142, 8, 54, 9, 33, 131, 36, 177, 52, 179, 53, 140]
```

**LNS single subpath, no LS:** cost=71928

```
[156, 35, 185, 102, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 60, 116, 149, 63, 168, 11, 49, 108, 152, 100, 123, 83, 160, 97, 127, 161, 30, 187, 171, 2, 189, 141, 87, 45, 73, 135, 114, 181, 192, 158, 58, 84, 134, 72, 176, 174, 150, 106, 113, 89, 42, 151, 138, 182, 57, 64, 107, 88, 78, 193, 153, 75, 170, 146, 159, 130, 47, 93, 50, 3, 169, 1, 178, 101, 29, 163, 136, 186, 164, 142, 8, 9, 54, 33, 131, 36, 177, 52, 179, 53, 140, 144, 67, 16, 51]
```

**LNS 3-5 subpaths, no LS:** cost=71661

```
[107, 64, 57, 182, 138, 151, 42, 89, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 87, 141, 30, 187, 189, 2, 171, 92, 104, 129, 69, 127, 97, 160, 83, 123, 100, 152, 108, 49, 11, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 142, 164, 186, 136, 184, 178, 29, 101, 1, 169, 3, 50, 93, 47, 130, 159, 146, 170, 153, 193, 78, 88]
```

**LNS cost-aware (heur.), no LS:** cost=71791

```
[141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 160, 83, 123, 100, 152, 108, 49, 11, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 142, 164, 186, 136, 184, 178, 29, 101, 59, 1, 169, 3, 50, 93, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 87]
```

**LNS random nodes, +LS:** cost=71697

```
[3, 50, 93, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 87, 141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 168, 116, 149, 63, 11, 49, 160, 83, 123, 100, 152, 108, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 142, 164, 186, 136, 184, 178, 29, 101, 147, 47, 1, 169]
```

**LNS single subpath, +LS:** cost=71870

```
[54, 8, 142, 164, 186, 136, 163, 29, 101, 178, 1, 169, 3, 50, 93, 47, 130, 159, 146, 170, 75, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 87, 141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 168, 116, 149, 63, 11, 49, 160, 83, 123, 100, 152, 108, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9]
```

**LNS 3-5 subpaths, +LS:** cost=71649

```
[4, 76, 132, 180, 28, 156, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 142, 164, 186, 136, 184, 178, 29, 101, 147, 47, 1, 169, 3, 50, 93, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 185, 102, 87, 141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 168, 116, 149, 63, 11, 49, 160, 83, 123, 100, 152, 108, 60, 31, 48, 80, 91, 157, 71]
```

**LNS cost-aware (heur.), +LS:** cost=71664

```
[97, 168, 116, 149, 63, 11, 49, 160, 83, 123, 100, 152, 108, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 174, 85, 93, 50, 3, 169, 1, 164, 186, 136, 184, 178, 29, 101, 147, 37, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 87, 141, 30, 187, 189, 2, 171, 69, 127]
```

### TSPB

**LNS random nodes, no LS:** cost=48256

```
[21, 30, 183, 189, 69, 160, 172, 136, 133, 120, 8, 117, 72, 46, 184, 3, 151, 98, 167, 73, 59, 85, 51, 82, 87, 179, 181, 152, 34, 24, 67, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 127, 80, 192, 162, 54, 78, 10, 114, 196, 61, 105, 94, 81, 70, 190, 104, 76, 185, 57, 89, 156, 48, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149, 28, 145, 65, 178, 103, 132, 29, 6, 197, 36, 62, 175, 134, 45, 157, 60, 40, 71, 155, 115, 170, 125, 26, 154, 140, 47, 38]
```

**LNS single subpath, no LS:** cost=49042

```
[184, 46, 72, 117, 8, 120, 133, 136, 172, 160, 69, 21, 183, 30, 38, 140, 154, 97, 47, 64, 33, 40, 155, 71, 60, 157, 45, 134, 175, 62, 36, 197, 132, 29, 6, 115, 170, 125, 158, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 77, 190, 70, 187, 81, 94, 105, 61, 114, 196, 10, 78, 54, 162, 192, 80, 127, 90, 129, 153, 14, 2, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181, 152, 34, 24, 67, 66, 76, 135, 3]
```

**LNS 3-5 subpaths, no LS:** cost=48271

```
[132, 103, 178, 65, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 185, 76, 104, 190, 70, 81, 94, 105, 61, 196, 114, 10, 78, 54, 162, 192, 80, 127, 129, 90, 153, 14, 2, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181, 152, 34, 24, 67, 66, 27, 151, 3, 184, 46, 72, 120, 133, 136, 172, 160, 69, 189, 183, 30, 21, 38, 47, 140, 154, 26, 125, 170, 115, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 6, 29]
```

**LNS cost-aware (heur.), no LS:** cost=48359

```
[59, 73, 167, 98, 151, 3, 184, 46, 72, 117, 8, 120, 133, 136, 172, 160, 69, 189, 183, 30, 21, 38, 47, 140, 154, 26, 125, 177, 170, 115, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 6, 29, 132, 103, 178, 65, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 185, 76, 162, 192, 54, 187, 70, 81, 94, 105, 61, 196, 114, 10, 78, 127, 80, 129, 90, 153, 74, 20, 14, 2, 17, 171, 99, 67, 24, 34, 152, 181, 179, 87, 82, 51, 85]
```

**LNS random nodes, +LS:** cost=48248

```
[70, 81, 94, 105, 61, 196, 114, 10, 78, 54, 162, 192, 80, 127, 129, 90, 153, 14, 2, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181, 152, 34, 24, 67, 66, 27, 151, 3, 184, 46, 72, 117, 120, 133, 136, 172, 160, 69, 183, 30, 21, 38, 47, 140, 154, 97, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 132, 29, 6, 180, 115, 170, 125, 177, 158, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 185, 76, 104, 190]
```

**LNS single subpath, +LS:** cost=48379

```
[152, 67, 24, 34, 98, 151, 3, 184, 46, 72, 120, 133, 136, 172, 160, 69, 189, 183, 30, 21, 38, 47, 140, 154, 97, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 132, 29, 6, 180, 115, 170, 125, 158, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 185, 76, 104, 190, 70, 187, 169, 81, 94, 105, 61, 196, 114, 10, 78, 54, 162, 192, 80, 127, 129, 90, 153, 14, 2, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181]
```

**LNS 3-5 subpaths, +LS:** cost=48215

```
[125, 177, 170, 115, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 6, 29, 132, 103, 178, 65, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 89, 57, 185, 76, 104, 190, 70, 81, 94, 105, 61, 196, 114, 10, 78, 54, 162, 192, 80, 127, 129, 90, 153, 14, 2, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181, 152, 34, 24, 67, 66, 27, 151, 3, 184, 46, 72, 120, 133, 136, 172, 160, 69, 189, 183, 30, 21, 38, 47, 140, 154, 26]
```

**LNS cost-aware (heur.), +LS:** cost=48379

```
[28, 145, 158, 177, 125, 170, 115, 180, 6, 29, 132, 197, 36, 62, 175, 134, 45, 157, 60, 40, 71, 155, 97, 154, 140, 47, 38, 21, 30, 183, 189, 69, 160, 151, 184, 3, 27, 66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 127, 80, 192, 162, 54, 78, 10, 114, 196, 61, 105, 94, 81, 70, 190, 104, 76, 185, 57, 89, 72, 46, 117, 8, 172, 136, 133, 120, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149]
```

## 7. Solution checking

All best tours are verified for correctness (length `k = 100`, distinct nodes, indices in range) and the cost is recomputed from the tour.

Checker output from the notebook:

```text
TSPA/lns_random_nols: ok=True (ok) recomputed_cost=71695 stored=71695 match=True
TSPA/lns_subpath_nols: ok=True (ok) recomputed_cost=71928 stored=71928 match=True
TSPA/lns_multi_subpath_nols: ok=True (ok) recomputed_cost=71661 stored=71661 match=True
TSPA/lns_costaware_nols: ok=True (ok) recomputed_cost=71791 stored=71791 match=True
TSPA/lns_random_ls: ok=True (ok) recomputed_cost=71697 stored=71697 match=True
TSPA/lns_subpath_ls: ok=True (ok) recomputed_cost=71870 stored=71870 match=True
TSPA/lns_multi_subpath_ls: ok=True (ok) recomputed_cost=71649 stored=71649 match=True
TSPA/lns_costaware_ls: ok=True (ok) recomputed_cost=71664 stored=71664 match=True
TSPB/lns_random_nols: ok=True (ok) recomputed_cost=48256 stored=48256 match=True
TSPB/lns_subpath_nols: ok=True (ok) recomputed_cost=49042 stored=49042 match=True
TSPB/lns_multi_subpath_nols: ok=True (ok) recomputed_cost=48271 stored=48271 match=True
TSPB/lns_costaware_nols: ok=True (ok) recomputed_cost=48359 stored=48359 match=True
TSPB/lns_random_ls: ok=True (ok) recomputed_cost=48248 stored=48248 match=True
TSPB/lns_subpath_ls: ok=True (ok) recomputed_cost=48379 stored=48379 match=True
TSPB/lns_multi_subpath_ls: ok=True (ok) recomputed_cost=48215 stored=48215 match=True
TSPB/lns_costaware_ls: ok=True (ok) recomputed_cost=48379 stored=48379 match=True
```

## 8. Source code

The implementation is in `lab7.py` (destroy and repair operators, LNS loop) and is executed by `lab7.ipynb`; the LM steepest local search and instance helpers are imported from `lab6.py`.

## 9. Conclusions

`p` = two-sided Mann-Whitney U test, 20 vs 20 runs.

1. **LNS vs MSLS and ILS.** Every LNS version has a better mean than MSLS (Lab 6) on both instances (worst LNS mean: TSPA 72500.6 vs 73810.6; TSPB 49895.9 vs 50284.1). LNS is **not better than ILS**:
   - TSPA: only the two 3-5 subpaths versions match the ILS mean. With LS the mean is 71699.9 vs 71788.6 and the range is narrower (71649-71766 vs 71559-72213); without LS the mean is 71787.5.
   - TSPB: ILS has a better mean than all 8 LNS versions (48446.8 vs 48630.9 for the best one) and a tighter max (48966 vs 49849).

   No significance test is possible here, because Lab 6 kept only summary values.

2. **Destroy operators.** 3-5 subpaths is the best operator in 3 of 4 settings (all `p < 0.01` vs every other operator). The exception is TSPB without LS, where it ties with random nodes (49062.7 vs 49082.7, `p = 0.95`). Single subpath is significantly the worst on TSPB, in both variants (`p < 0.02` vs random nodes and vs cost-aware). On TSPA, random nodes, single subpath and cost-aware are statistically indistinguishable (`p ≥ 0.17`). Hypothesis (not measured): several medium-length holes let the repair re-route and re-select nodes in several regions at once. One long hole changes only one region, and isolated one-node holes leave little room for change.

3. **Local search after repair.** LS lowers the mean for every operator. The gain is significant only for the two subpath operators (single subpath: TSPA `p = 0.005`, TSPB `p = 0.006`; 3-5 subpaths: TSPA `p < 0.001`, TSPB `p = 0.006`). It is not significant for random nodes or cost-aware (`p ≥ 0.17`). LS costs 14-20% of the iterations (e.g. TSPA 3-5 subpaths: 6126.9 vs 7313.6 per run).

4. **Cost-aware heuristic destroy.** Biasing removal towards costly / long-detour nodes (`∝ g(v)^2`) gives no improvement over uniform random removal. The differences are not significant in any of the 4 settings (`p ≥ 0.09`; e.g. TSPA +LS 72308.2 vs 72310.6, TSPB no LS 49382.8 vs 49082.7). Hypothesis (not measured): in a local optimum, nodes with a high removal gain are usually in the tour because no cheaper node fits there. The repair then re-inserts them, so the bias mostly reduces diversification.

5. **Comparison with earlier methods.** All 8 LNS versions are better in mean, min and max than the best greedy heuristic (Lab 2: weighted 2-regret cycle on TSPA, weighted 2-regret NN on TSPB) and than the best local search overall (Lab 3: greedy 2-opt, TSPA 72977.8, TSPB 52507.0) on both instances.
