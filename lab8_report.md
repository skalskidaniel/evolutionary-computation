# Lab 8 — Global convexity tests

Authors: Wiktor Talarek 160225, Daniel Skalski 160261

This report covers the Lab 8 assignment: a **global convexity (fitness-distance correlation) test** for the **selective TSP with node costs**. For each instance we generate **1000 local optima** with **greedy local search** from random solutions. For every optimum we measure its similarity — **common edges** or **common selected nodes** — in three versions: the average similarity to all other optima, the similarity to the best of the 1000 optima, and the similarity to a very good solution found by the best method so far. Similarity is plotted against the objective value and the correlation coefficient is computed: **12 charts** (2 instances × 3 versions × 2 measures).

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

Methodological constraints (same as in Labs 1-7):

- The distance matrix is precomputed once after loading the instance.
- Optimization methods access only `dist` and `costs`, never `(x, y)`. Coordinates are used only for visualization.

## 2. Implemented algorithms — pseudocode

Common notation: `n` nodes, select `k`, `D` distance matrix, `C` node costs, `x` cyclic tour, `E(x)` the set of its `k` undirected edges, `V(x)` the set of its `k` selected nodes.

### 2.1 Greedy local search

The neighbourhood is the one of the Lab 3 "greedy 2-opt" variant: two-edges exchange (2-opt, intra-route) and exchange of a selected node with an unselected one (inter-route).

```text
GREEDY_LS(x, D, C, rng):
    repeat:
        N <- all 2-opt moves and all node-exchange moves tour[p] <-> u (u unselected)
        I <- {m in N : delta(m) < 0}
        if I is empty: return x                 # local optimum
        apply a move m drawn uniformly from I
```

Drawing an improving move uniformly at random has the same distribution as browsing the whole neighbourhood in a uniformly random order and applying the first improving move. Lab 3 browsed lazily in a randomized order (random move kind first, then random positions); here all deltas are evaluated at once with numpy and one improving move is drawn. The randomized order is therefore slightly different from Lab 3, but the result is still a greedy (first-improvement) local optimum in the same neighbourhood. On 20 pilot optima per instance a brute-force check found no improving move.

### 2.2 Similarity measures

```text
sim_edges(x, y) = |E(x) ∩ E(y)|      # undirected edges: (a,b) and (b,a) are the same edge; 0..100
sim_nodes(x, y) = |V(x) ∩ V(y)|      # 0..100
```

Both are computed for all pairs at once as `M @ M.T`, where `M` is the binary tour × edge (or tour × node) incidence matrix.

### 2.3 Global convexity test

```text
X <- 1000 local optima: GREEDY_LS(random solution), each with its own seed
for sim in {sim_edges, sim_nodes}:
    avg:      y(x) = mean_{z in X, z != x} sim(x, z)                   # 1000 points
    best1000: b = argmin_{z in X} f(z);  y(x) = sim(x, b) for x != b   # 999 points, b excluded
    verygood: g = best solution of any earlier lab;  y(x) = sim(x, g)  # 1000 points
    chart: x-axis f(x), y-axis y(x); Pearson correlation coefficient r
```

The **very good solution** is the best tour found by any method in Labs 1-7:

- TSPA: ILS (Lab 6), cost 71559.
- TSPB: LNS with 3-5 subpaths destroy and LS (Lab 7), cost 48215.

The objective is minimised, so global convexity shows up as a **negative** correlation: better (lower) objective goes with higher similarity.

## 3. Computational experiment

1000 greedy LS runs per instance, each from its own random solution with its own seed from `np.random.SeedSequence(0)`. The runs are executed in 4 parallel worker processes (Apple M5, 4 performance cores) in a shuffled order; the previous labs ran serially, so per-run times are not strictly comparable with them. Per-run raw results (cost, time, number of applied moves, tour) are saved to `solutions/lab8_raw_results.json`.

## 4. Results

### 4.1 Objective function of the local optima: mean (min-max), 1000 runs per instance

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | Greedy LS, random start (this lab, 1000 runs) | 76255.0 | 73032 | 79097 |
| TSPB | Greedy LS, random start (this lab, 1000 runs) | 53012.3 | 50335 | 56331 |

### 4.2 Running time and number of applied moves per greedy LS run, 1000 runs per instance

| Instance | total [s] | per run [s] | moves mean | moves min | moves max |
|:---|---:|---:|---:|---:|---:|
| TSPA | 82.11 | 0.082 | 416.8 | 337 | 504 |
| TSPB | 83.12 | 0.083 | 419.8 | 360 | 482 |

The time of one run includes the random start, the local search and the final cost evaluation; similarity computations are not included.

### 4.3 Reference values from previous labs (not part of this experiment)

Copied from the previous reports. The rows marked ★ are the sources of the very good solutions.

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | Greedy 2-opt, random start (Lab 3, 200 runs) | 75944.0 | 74165 | 78097 |
| TSPA | ILS (Lab 6, 20 runs) ★ | 71788.6 | 71559 | 72213 |
| TSPA | LNS 3-5 subpaths, +LS (Lab 7, 20 runs) | 71699.9 | 71649 | 71766 |
| TSPB | Greedy 2-opt, random start (Lab 3, 200 runs) | 52507.0 | 50178 | 55159 |
| TSPB | ILS (Lab 6, 20 runs) | 48446.8 | 48225 | 48966 |
| TSPB | LNS 3-5 subpaths, +LS (Lab 7, 20 runs) ★ | 48630.9 | 48215 | 49849 |

### 4.4 Correlation between the objective value and similarity (one row per chart)

`avg`: 1000 points; `to the best of 1000`: 999 points (the best optimum itself excluded); `to the very good solution`: 1000 points. Negative `r` means that better (lower) objective goes with higher similarity.

| Instance | Similarity | Version | mean sim. | Pearson r |
|:---|:---|:---|---:|---:|
| TSPA | common edges | average to the other optima | 42.76 | -0.644 |
| TSPA | common edges | to the best of 1000 | 46.07 | -0.533 |
| TSPA | common edges | to the very good solution | 49.67 | -0.573 |
| TSPA | common selected nodes | average to the other optima | 86.41 | -0.453 |
| TSPA | common selected nodes | to the best of 1000 | 87.29 | -0.576 |
| TSPA | common selected nodes | to the very good solution | 87.06 | -0.679 |
| TSPB | common edges | average to the other optima | 41.23 | -0.703 |
| TSPB | common edges | to the best of 1000 | 45.80 | -0.549 |
| TSPB | common edges | to the very good solution | 45.37 | -0.602 |
| TSPB | common selected nodes | average to the other optima | 81.87 | -0.535 |
| TSPB | common selected nodes | to the best of 1000 | 82.81 | -0.576 |
| TSPB | common selected nodes | to the very good solution | 79.89 | -0.663 |

### 4.5 Similarity between the best of 1000 and the very good solution

| Instance | common edges | common selected nodes |
|:---|---:|---:|
| TSPA | 66 | 93 |
| TSPB | 55 | 86 |

## 5. Charts

x-axis: objective value of the local optimum; y-axis: (average) similarity. Each dot is one local optimum, the line is the least-squares fit, and the title gives Pearson `r`. **The charts are shown separately, one below another.**

### TSPA

#### common edges, average to the other optima — r = -0.644

![TSPA edges avg](figures/lab8_TSPA_edges_avg.png)

#### common edges, to the best of 1000 — r = -0.533

![TSPA edges best1000](figures/lab8_TSPA_edges_best1000.png)

#### common edges, to the very good solution — r = -0.573

![TSPA edges verygood](figures/lab8_TSPA_edges_verygood.png)

#### common selected nodes, average to the other optima — r = -0.453

![TSPA nodes avg](figures/lab8_TSPA_nodes_avg.png)

#### common selected nodes, to the best of 1000 — r = -0.576

![TSPA nodes best1000](figures/lab8_TSPA_nodes_best1000.png)

#### common selected nodes, to the very good solution — r = -0.679

![TSPA nodes verygood](figures/lab8_TSPA_nodes_verygood.png)

### TSPB

#### common edges, average to the other optima — r = -0.703

![TSPB edges avg](figures/lab8_TSPB_edges_avg.png)

#### common edges, to the best of 1000 — r = -0.549

![TSPB edges best1000](figures/lab8_TSPB_edges_best1000.png)

#### common edges, to the very good solution — r = -0.602

![TSPB edges verygood](figures/lab8_TSPB_edges_verygood.png)

#### common selected nodes, average to the other optima — r = -0.535

![TSPB nodes avg](figures/lab8_TSPB_nodes_avg.png)

#### common selected nodes, to the best of 1000 — r = -0.576

![TSPB nodes best1000](figures/lab8_TSPB_nodes_best1000.png)

#### common selected nodes, to the very good solution — r = -0.663

![TSPB nodes verygood](figures/lab8_TSPB_nodes_verygood.png)

### Best of the 1000 local optima

Node colour encodes the node cost with the same `viridis` scale as in previous labs.

#### TSPA — best = 73032

![TSPA best greedy LS optimum](figures/lab8_TSPA_best_greedy_ls.png)

#### TSPB — best = 50335

![TSPB best greedy LS optimum](figures/lab8_TSPB_best_greedy_ls.png)

## 6. Best solutions as node index lists

Best of the 1000 local optima per instance (0-based node indices), also saved to `solutions/lab8_{instance}_best_greedy_ls_ids.csv`. The very good reference solutions are `solutions/lab6_TSPA_ils_ids.csv` and `solutions/lab7_TSPB_lns_multi_subpath_ls_ids.csv` (listed in the Lab 6 and Lab 7 reports).

**TSPA, best of 1000 greedy LS optima:** cost=73032

```
[64, 107, 88, 78, 193, 153, 170, 146, 159, 130, 93, 3, 1, 50, 47, 147, 101, 29, 178, 136, 186, 164, 142, 85, 174, 8, 54, 9, 33, 131, 36, 177, 179, 52, 67, 144, 53, 140, 45, 185, 102, 28, 180, 156, 35, 16, 51, 139, 112, 4, 76, 132, 90, 123, 100, 71, 157, 91, 80, 48, 31, 108, 152, 49, 11, 60, 116, 149, 63, 168, 97, 127, 69, 129, 104, 171, 2, 189, 187, 30, 141, 87, 98, 73, 135, 114, 181, 192, 158, 58, 84, 134, 176, 151, 150, 106, 113, 89, 42, 57]
```

**TSPB, best of 1000 greedy LS optima:** cost=50335

```
[38, 30, 183, 21, 69, 160, 172, 136, 133, 120, 117, 72, 46, 184, 3, 122, 151, 98, 167, 51, 73, 59, 85, 82, 87, 179, 181, 152, 34, 24, 66, 67, 31, 99, 171, 74, 20, 14, 2, 110, 118, 90, 129, 127, 80, 52, 153, 182, 150, 192, 54, 10, 114, 196, 105, 94, 81, 70, 190, 104, 162, 76, 185, 57, 89, 156, 43, 48, 96, 198, 121, 116, 149, 28, 145, 65, 178, 132, 29, 36, 197, 6, 180, 115, 170, 177, 125, 26, 154, 140, 71, 175, 134, 45, 157, 60, 40, 33, 64, 47]
```

## 7. Solution checking

All 1000 local optima per instance, the best one and the very good reference solution are verified (length `k = 100`, distinct nodes, indices in range) and the cost is recomputed from the tour.

Checker output from the notebook:

```text
TSPA: 1000/1000 local optima valid with matching cost
TSPA/best_greedy_ls: ok=True (ok) recomputed_cost=73032 stored=73032 match=True
TSPA/very_good [ILS (Lab 6)]: ok=True (ok) recomputed_cost=71559
TSPB: 1000/1000 local optima valid with matching cost
TSPB/best_greedy_ls: ok=True (ok) recomputed_cost=50335 stored=50335 match=True
TSPB/very_good [LNS 3-5 subpaths +LS (Lab 7)]: ok=True (ok) recomputed_cost=48215
```

## 8. Conclusions

1. **Both instances show global convexity in both similarity measures.** All 12 correlation coefficients are negative, from -0.453 (TSPA, common selected nodes, average) to -0.703 (TSPB, common edges, average). Better local optima are more similar to each other and to the very good solutions. Hypothesis (not measured): this is why ILS and LNS, which keep most of the current good solution, beat MSLS, which restarts from random solutions (Labs 6-7).

2. **Common edges vs common selected nodes.**
   - Average similarity: edges correlate more strongly (TSPA -0.644 vs -0.453, TSPB -0.703 vs -0.535).
   - Similarity to the best of 1000: the two measures are close (TSPA -0.533 vs -0.576, TSPB -0.549 vs -0.576).
   - Similarity to the very good solution: nodes correlate more strongly (TSPA -0.573 vs -0.679, TSPB -0.602 vs -0.663).

   Node similarity is high everywhere (mean 79.89-87.29 of 100 nodes) and edge similarity much lower (mean 41.23-49.67 of 100 edges). Hypothesis (not measured): random-start greedy optima mostly agree on which nodes to select and differ more in how the nodes are connected.

3. **Best of 1000 vs very good solution as the reference.** With common selected nodes the very good solution gives the stronger correlation on both instances (TSPA -0.679 vs -0.576, TSPB -0.663 vs -0.576). With common edges the values are close (TSPA -0.573 vs -0.533, TSPB -0.602 vs -0.549). The two references are only partly alike: they share 66 (TSPA) and 55 (TSPB) edges and 93 and 86 nodes. On TSPB the optima share fewer nodes on average with the very good solution than with the best of 1000 (79.89 vs 82.81). Hypothesis (not measured): the very good solution selects some nodes that random-start greedy optima rarely pick.

4. **Greedy LS objective values.** The mean is 76255.0 on TSPA and 53012.3 on TSPB (1000 runs), compared with 75944.0 and 52507.0 for Lab 3 greedy 2-opt from random starts (200 runs). Hypothesis (not measured): the difference comes from the different move-selection order (Section 2.1). The running time (0.082 s per run on TSPA, 0.083 s on TSPB) is not comparable with Lab 3: here the deltas are evaluated vectorised and 4 runs ran in parallel.

5. **Deviations and choices.**
   - The greedy LS draws an improving move uniformly at random, instead of browsing lazily in the Lab 3 order (Section 2.1).
   - The "very good solution" is the best tour of Labs 1-7, from different methods: ILS on TSPA, LNS on TSPB.
   - The best of 1000 is excluded only from its own version (999 points); it stays in the other two.
   - The problem is a minimisation, so global convexity gives negative `r`.
