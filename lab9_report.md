# Lab 9 — Hybrid evolutionary algorithm (HEA)

Authors: Wiktor Talarek 160225, Daniel Skalski 160261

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

Methodological constraints (same as in Labs 1-8):

- The distance matrix is precomputed once after loading the instance.
- Optimization methods access only `dist` and `costs`, never `(x, y)`. Coordinates are used only for visualization.

## 2. Implemented algorithms — pseudocode

Common notation: `n` nodes, select `k`, `D` distance matrix, `C` node costs, `P` population of `μ = 20` tours with fitness `f`, `V(x)` the node set of tour `x`, `E(x)` its set of `k` undirected edges.

### 2.1 HEA main loop (steady state)

```text
HEA(D, C, k, n, recombine, use_ls, restart, time_budget, rng):
    P <- FILL(empty)                                  # budget covers the whole run, incl. FILL
    stall <- 0
    while elapsed < time_budget:
        a, b <- two different members of P, uniformly at random
        y <- recombine(a, b)
        if use_ls: y <- STEEPEST_LM(y)
        offspring += 1
        w <- worst member of P
        if f(y) < f(w) and f(y) not in {f(z) : z in P}:   # no copies: compared by objective value
            replace w with y;  stall <- 0
        else:
            stall += 1
        if restart and stall >= 300:                  # diversification, Section 2.4
            P <- FILL({best member of P});  stall <- 0
    return best member of P

FILL(P):                                              # random starts + LS, distinct objective values
    while |P| < 20:
        x <- STEEPEST_LM(random solution)
        if f(x) not in {f(z) : z in P}: add x to P
    return P
```

The initial population is always locally searched, also in the version without LS after recombination. The objective is minimised, so "better" means a lower `f`.

### 2.2 Operator 1 — common nodes and edges, the rest random

```text
OP1(a, b):
    N <- V(a) ∩ V(b)                       # common nodes
    E <- E(a) ∩ E(b)                       # common undirected edges (both ends are in N)
    S <- connected components of the graph (N, E)   # common subpaths; a common node with no common edge is a 1-node subpath
    R <- k - |N| nodes drawn uniformly from the nodes not in N;  add each as a 1-node subpath to S
    child <- concatenate the subpaths of S in a uniformly random order, each reversed with probability 1/2
    return child                           # the closing edge joins the last subpath to the first
```

The components of `(N, E)` are always paths, because `E` is a proper subset of the edges of a single cycle. The only exception is identical parents (`E = E(a)`). This cannot happen in practice, because the population has no two members with the same objective value; the operator then returns `a`.

### 2.3 Operator 2 — one parent, repaired

```text
OP2(a, b):
    swap a and b with probability 1/2      # random choice of the starting parent
    partial <- a without the nodes not in V(b)      # keeps the order and direction of a
    return REPAIR(partial)                 # Lab 7 repair, below
```

`REPAIR` is the Lab 7 LNS repair, greedy weighted 2-regret cycle insertion (Lab 2): while the partial cycle has fewer than `k` nodes, insert the unselected node with the largest `(2nd best - best insertion delta) - best insertion delta` at its best edge. All unselected nodes are candidates.

### 2.4 Diversification: population restart

In a pilot (one run per version and instance, seed 7) both required Op2 versions stopped changing the population after 169-838 offspring, out of about 19 000-42 000 per run. Later offspring were almost all copies (by objective value) of population members: 66-100% of all offspring. Op1 kept changing the population for most of the run (in the experiment the last change came on average after about 74% of the offspring, Section 4.3). Therefore Op2 is also run with a restart. After 300 consecutive offspring that do not enter the population, all members except the best are replaced by new random starts + LS (`FILL`). The best is kept, so the result never gets worse. A restart stops filling when the time budget runs out, so it cannot overrun the budget.

The threshold was chosen on 2 pilot seeds (7, 8), separate from the experiment seeds: 300 gave a better best cost than 1000 in 7 of the 8 instance × version × seed comparisons and tied in 1. We also tried perturbing duplicate offspring with the Lab 6 ILS kick (5 nodes exchanged) followed by LS. With Op2 + LS it was better than the restart on TSPA and worse on TSPB in the pilot. It is not applicable to the version without LS (the kicked offspring would have to be locally searched), so we used the restart for both Op2 versions.

### 2.5 Local search

`STEEPEST_LM` is the steepest local search with a list of improving moves (Lab 5). The neighbourhood is 2-opt intra-route edge exchange plus inter-route node exchange. It is the same implementation as in Labs 6-7 (imported from `lab6.py`).

## 3. Computational experiment

Each of the 5 HEA versions is run 20 times per instance, each run with its own seed from `np.random.SeedSequence(0)`. As in ILS/LNS, the stopping condition is the average running time of one MSLS run measured in Lab 6: **TSPA 21.705 s, TSPB 24.078 s**. The budget covers the whole run, including the initial population. Runs are executed in 4 parallel worker processes (one run per process; Apple M5 with 4 performance cores), in a shuffled order so that machine load affects all versions equally. The previous labs ran serially (Lab 6) or in the same 4-process setup (Lab 7), so the per-run compute is comparable with Lab 7; compared with Lab 6, parallel execution (memory bandwidth, thermals) may give slightly less compute within the same wall-clock budget (not measured). Per-run raw results (cost, time, number of offspring, index of the last offspring that entered the population, number of restarts, tour) are saved to `solutions/lab9_raw_results.json`.

## 4. Results

### 4.1 Objective function: mean (min-max), 20 runs per instance

Best HEA value per instance and column in bold. Reference methods are in 4.4. All means in Section 4 are computed exactly from `solutions/lab9_raw_results.json` and rounded half-up; the notebook prints float-rounded values, which can differ in the last digit when the exact mean ends in 5.

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | HEA Op1 (common + random), +LS | **71484.7** | **71484** | **71497** |
| TSPA | HEA Op2 (parent + repair), +LS | 72759.8 | 72037 | 73273 |
| TSPA | HEA Op2 (parent + repair), no LS | 72919.6 | 72346 | 73782 |
| TSPA | HEA Op2 (parent + repair), +LS, restarts | 72065.0 | 71830 | 72357 |
| TSPA | HEA Op2 (parent + repair), no LS, restarts | 72177.1 | 71908 | 72447 |
| TSPB | HEA Op1 (common + random), +LS | **48290.0** | **48149** | **48460** |
| TSPB | HEA Op2 (parent + repair), +LS | 49103.7 | 48543 | 49642 |
| TSPB | HEA Op2 (parent + repair), no LS | 49394.8 | 49009 | 49800 |
| TSPB | HEA Op2 (parent + repair), +LS, restarts | 48351.1 | 48229 | 48717 |
| TSPB | HEA Op2 (parent + repair), no LS, restarts | 48554.4 | 48326 | 48983 |

### 4.2 Running time, 20 runs per instance

The time per run equals the budget by construction (it includes building the initial population). Reference rows are copied from Lab 6 and Lab 7.

| Instance | Method | total [s] | per run [s] |
|:---|:---|---:|---:|
| TSPA | HEA Op1 (common + random), +LS | 434.12 | 21.706 |
| TSPA | HEA Op2 (parent + repair), +LS | 434.11 | 21.706 |
| TSPA | HEA Op2 (parent + repair), no LS | 434.11 | 21.705 |
| TSPA | HEA Op2 (parent + repair), +LS, restarts | 434.14 | 21.707 |
| TSPA | HEA Op2 (parent + repair), no LS, restarts | 434.17 | 21.709 |
| TSPB | HEA Op1 (common + random), +LS | 481.58 | 24.079 |
| TSPB | HEA Op2 (parent + repair), +LS | 481.57 | 24.079 |
| TSPB | HEA Op2 (parent + repair), no LS | 481.57 | 24.078 |
| TSPB | HEA Op2 (parent + repair), +LS, restarts | 481.59 | 24.079 |
| TSPB | HEA Op2 (parent + repair), no LS, restarts | 481.59 | 24.079 |
| TSPA | MSLS / ILS (Lab 6) | 434.10 / 434.93 | 21.705 / 21.747 |
| TSPA | LNS 3-5 subpaths, no LS / +LS (Lab 7) | 434.13 / 434.13 | 21.706 / 21.707 |
| TSPB | MSLS / ILS (Lab 6) | 481.57 / 482.80 | 24.078 / 24.140 |
| TSPB | LNS 3-5 subpaths, no LS / +LS (Lab 7) | 481.59 / 481.59 | 24.080 / 24.079 |

### 4.3 Number of offspring per run

One offspring = recombination (+ LS). "Last change" is the index of the last offspring that entered the population (mean over runs); after it the population did not change until the end of the run. Restarts: population restarts per run (Section 2.4). Members added by a restart are not offspring and do not count as a change; in the restart versions the last change is close to the end of the run because every restart is followed by a new phase of accepted offspring.

| Instance | Method | offspring mean | offspring min | offspring max | last change mean | restarts mean |
|:---|:---|---:|---:|---:|---:|---:|
| TSPA | HEA Op1 (common + random), +LS | 13616.9 | 12644 | 15406 | 10126.2 | 0.0 |
| TSPA | HEA Op2 (parent + repair), +LS | 22100.8 | 18164 | 30675 | 670.9 | 0.0 |
| TSPA | HEA Op2 (parent + repair), no LS | 42658.7 | 29976 | 78472 | 470.4 | 0.0 |
| TSPA | HEA Op2 (parent + repair), +LS, restarts | 15560.4 | 13878 | 16794 | 15383.0 | 22.2 |
| TSPA | HEA Op2 (parent + repair), no LS, restarts | 23403.5 | 21984 | 25060 | 23240.6 | 34.3 |
| TSPB | HEA Op1 (common + random), +LS | 15415.8 | 13883 | 17379 | 11375.8 | 0.0 |
| TSPB | HEA Op2 (parent + repair), +LS | 23553.9 | 14309 | 35538 | 536.8 | 0.0 |
| TSPB | HEA Op2 (parent + repair), no LS | 43691.2 | 22721 | 112793 | 754.5 | 0.0 |
| TSPB | HEA Op2 (parent + repair), +LS, restarts | 16242.6 | 13945 | 17603 | 16130.0 | 22.7 |
| TSPB | HEA Op2 (parent + repair), no LS, restarts | 22649.5 | 20954 | 24750 | 22529.5 | 32.8 |

### 4.4 Reference values from previous labs (not part of this experiment)

Copied from the Lab 6 and Lab 7 reports; 20 runs each, same time budget. For LNS the best version by mean with and without LS is listed (3-5 subpaths destroy in both cases).

| Instance | Method | mean | min | max |
|:---|:---|---:|---:|---:|
| TSPA | MSLS (Lab 6, 20 runs) | 73810.6 | 73199 | 74143 |
| TSPA | ILS (Lab 6, 20 runs) | 71788.6 | 71559 | 72213 |
| TSPA | LNS 3-5 subpaths, no LS (Lab 7, 20 runs) | 71787.5 | 71661 | 72274 |
| TSPA | LNS 3-5 subpaths, +LS (Lab 7, 20 runs) | 71699.9 | 71649 | 71766 |
| TSPB | MSLS (Lab 6, 20 runs) | 50284.1 | 49688 | 50714 |
| TSPB | ILS (Lab 6, 20 runs) | 48446.8 | 48225 | 48966 |
| TSPB | LNS 3-5 subpaths, no LS (Lab 7, 20 runs) | 49062.7 | 48271 | 49865 |
| TSPB | LNS 3-5 subpaths, +LS (Lab 7, 20 runs) | 48630.9 | 48215 | 49849 |

## 5. Visualization of the best solutions

Node colour encodes the node cost. **The colour scale is identical in every figure** (`viridis`, global minimum and maximum node cost over both instances); every figure has its own colorbar. Background dots are all 200 nodes; the selected 100 nodes are coloured points with a black edge, connected by a closed black polyline.

**The figures are shown separately, one below another.**

### TSPA

#### HEA Op1 (common + random), +LS — best = 71484

![TSPA HEA Op1 (common + random), +LS](figures/lab9_TSPA_hea_op1_ls.png)

#### HEA Op2 (parent + repair), +LS — best = 72037

![TSPA HEA Op2 (parent + repair), +LS](figures/lab9_TSPA_hea_op2_ls.png)

#### HEA Op2 (parent + repair), no LS — best = 72346

![TSPA HEA Op2 (parent + repair), no LS](figures/lab9_TSPA_hea_op2_nols.png)

#### HEA Op2 (parent + repair), +LS, restarts — best = 71830

![TSPA HEA Op2 (parent + repair), +LS, restarts](figures/lab9_TSPA_hea_op2_ls_restart.png)

#### HEA Op2 (parent + repair), no LS, restarts — best = 71908

![TSPA HEA Op2 (parent + repair), no LS, restarts](figures/lab9_TSPA_hea_op2_nols_restart.png)

### TSPB

#### HEA Op1 (common + random), +LS — best = 48149

![TSPB HEA Op1 (common + random), +LS](figures/lab9_TSPB_hea_op1_ls.png)

#### HEA Op2 (parent + repair), +LS — best = 48543

![TSPB HEA Op2 (parent + repair), +LS](figures/lab9_TSPB_hea_op2_ls.png)

#### HEA Op2 (parent + repair), no LS — best = 49009

![TSPB HEA Op2 (parent + repair), no LS](figures/lab9_TSPB_hea_op2_nols.png)

#### HEA Op2 (parent + repair), +LS, restarts — best = 48229

![TSPB HEA Op2 (parent + repair), +LS, restarts](figures/lab9_TSPB_hea_op2_ls_restart.png)

#### HEA Op2 (parent + repair), no LS, restarts — best = 48326

![TSPB HEA Op2 (parent + repair), no LS, restarts](figures/lab9_TSPB_hea_op2_nols_restart.png)

## 6. Best solutions as node index lists

For each instance and method, the cost and the ordered list of the 100 selected node indices (0-based). The lists are also saved to `solutions/lab9_{instance}_{method}_ids.csv` (one node id per line).

### TSPA

**HEA Op1 (common + random), +LS:** cost=71484

```
[49, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 156, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 174, 85, 93, 50, 3, 169, 1, 164, 186, 136, 184, 178, 29, 101, 147, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 151, 42, 89, 113, 106, 150, 176, 72, 134, 84, 58, 158, 192, 181, 114, 135, 73, 45, 185, 102, 87, 141, 30, 187, 189, 2, 171, 104, 129, 69, 127, 97, 160, 83, 123, 100, 152, 108]
```

**HEA Op2 (parent + repair), +LS:** cost=72037

```
[45, 87, 141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 160, 83, 123, 100, 152, 108, 49, 11, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 102, 185, 35, 51, 16, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 9, 54, 8, 174, 176, 151, 150, 106, 42, 89, 113, 93, 85, 142, 164, 186, 136, 163, 29, 101, 178, 1, 169, 3, 50, 147, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 111, 192, 158, 134, 84, 58, 181, 114, 135, 73]
```

**HEA Op2 (parent + repair), no LS:** cost=72346

```
[135, 73, 45, 87, 189, 187, 141, 30, 161, 2, 171, 69, 127, 97, 160, 83, 123, 100, 152, 108, 49, 11, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 156, 51, 16, 35, 185, 67, 144, 140, 53, 179, 52, 177, 36, 131, 33, 54, 9, 8, 142, 164, 186, 136, 184, 178, 29, 101, 59, 1, 169, 3, 50, 93, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114]
```

**HEA Op2 (parent + repair), +LS, restarts:** cost=71830

```
[51, 35, 185, 102, 28, 180, 132, 76, 4, 71, 157, 91, 80, 48, 31, 108, 152, 100, 123, 83, 160, 49, 60, 116, 149, 63, 168, 97, 127, 69, 92, 171, 2, 189, 187, 30, 141, 87, 45, 73, 135, 114, 181, 192, 158, 58, 84, 134, 72, 176, 150, 106, 113, 89, 42, 151, 138, 182, 57, 64, 107, 88, 78, 193, 153, 170, 146, 159, 130, 47, 37, 147, 101, 29, 178, 184, 136, 186, 164, 1, 169, 3, 50, 93, 85, 174, 8, 54, 9, 33, 131, 36, 177, 52, 179, 53, 140, 144, 67, 16]
```

**HEA Op2 (parent + repair), no LS, restarts:** cost=71908

```
[135, 73, 140, 53, 45, 185, 87, 141, 30, 187, 189, 2, 171, 92, 69, 127, 97, 160, 123, 100, 152, 108, 49, 11, 168, 63, 149, 116, 60, 31, 48, 80, 91, 157, 71, 4, 76, 132, 180, 28, 156, 35, 51, 16, 67, 144, 52, 179, 177, 36, 131, 33, 9, 54, 8, 142, 85, 93, 50, 3, 169, 1, 164, 186, 136, 184, 178, 29, 101, 147, 47, 130, 159, 146, 170, 153, 193, 78, 88, 107, 64, 57, 182, 138, 151, 42, 89, 113, 106, 150, 174, 176, 72, 134, 84, 58, 158, 192, 181, 114]
```

### TSPB

**HEA Op1 (common + random), +LS:** cost=48149

```
[80, 127, 129, 90, 10, 114, 196, 61, 105, 94, 81, 190, 70, 187, 54, 192, 162, 76, 185, 57, 89, 48, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149, 28, 145, 65, 178, 103, 132, 29, 6, 197, 36, 175, 134, 45, 157, 60, 40, 71, 155, 115, 170, 177, 125, 26, 154, 140, 47, 38, 21, 30, 183, 69, 160, 172, 136, 133, 120, 8, 117, 72, 46, 184, 3, 151, 27, 66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 182]
```

**HEA Op2 (parent + repair), +LS:** cost=48543

```
[6, 29, 132, 103, 178, 65, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 72, 46, 86, 76, 162, 192, 54, 187, 70, 190, 81, 94, 105, 61, 196, 114, 10, 127, 80, 129, 90, 153, 14, 2, 20, 74, 17, 171, 99, 67, 24, 34, 152, 181, 179, 87, 82, 51, 85, 59, 73, 167, 98, 151, 3, 184, 117, 8, 120, 133, 136, 172, 160, 69, 189, 183, 30, 21, 38, 47, 140, 154, 26, 125, 177, 170, 115, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197]
```

**HEA Op2 (parent + repair), no LS:** cost=49009

```
[20, 2, 14, 153, 90, 129, 127, 80, 192, 162, 54, 78, 10, 114, 196, 187, 61, 105, 94, 81, 70, 190, 57, 185, 76, 135, 86, 46, 72, 89, 156, 48, 96, 198, 121, 50, 147, 116, 37, 146, 13, 149, 28, 145, 158, 125, 170, 115, 180, 6, 29, 132, 197, 36, 62, 175, 134, 45, 157, 60, 40, 71, 155, 97, 154, 140, 47, 38, 30, 21, 168, 69, 160, 172, 136, 133, 120, 8, 117, 184, 3, 151, 98, 167, 51, 73, 59, 85, 82, 87, 179, 181, 152, 34, 24, 67, 99, 171, 17, 74]
```

**HEA Op2 (parent + repair), +LS, restarts:** cost=48229

```
[134, 45, 157, 60, 40, 71, 155, 115, 170, 177, 125, 26, 154, 140, 47, 38, 21, 30, 183, 189, 69, 160, 172, 136, 133, 120, 72, 46, 184, 3, 151, 27, 66, 67, 24, 34, 152, 181, 167, 73, 59, 85, 51, 82, 87, 179, 88, 99, 171, 17, 74, 20, 2, 14, 153, 90, 129, 80, 127, 10, 114, 196, 61, 105, 94, 81, 190, 70, 187, 54, 192, 162, 76, 185, 57, 89, 156, 48, 96, 198, 121, 42, 147, 116, 37, 146, 13, 149, 28, 145, 65, 178, 103, 132, 29, 6, 197, 36, 62, 175]
```

**HEA Op2 (parent + repair), no LS, restarts:** cost=48326

```
[196, 114, 10, 127, 80, 129, 90, 153, 2, 14, 20, 74, 17, 171, 99, 88, 179, 87, 82, 51, 85, 59, 73, 167, 181, 152, 34, 24, 67, 66, 27, 151, 184, 3, 46, 72, 120, 133, 136, 172, 160, 69, 168, 183, 30, 21, 38, 47, 140, 154, 26, 125, 177, 170, 115, 155, 71, 40, 60, 157, 45, 134, 175, 62, 36, 197, 6, 29, 132, 103, 178, 65, 145, 28, 149, 13, 146, 37, 116, 147, 42, 121, 198, 96, 48, 156, 89, 57, 185, 76, 162, 192, 54, 187, 70, 190, 81, 94, 105, 61]
```

## 7. Solution checking

The final tours of all 100 runs per instance and the best tours are verified for correctness (length `k = 100`, distinct nodes, indices in range) and the cost is recomputed from the tour.

Checker output from the notebook:

```text
TSPA: 100/100 runs valid with matching cost
TSPB: 100/100 runs valid with matching cost
TSPA/hea_op1_ls: ok=True (ok) recomputed_cost=71484 stored=71484 match=True
TSPA/hea_op2_ls: ok=True (ok) recomputed_cost=72037 stored=72037 match=True
TSPA/hea_op2_nols: ok=True (ok) recomputed_cost=72346 stored=72346 match=True
TSPA/hea_op2_ls_restart: ok=True (ok) recomputed_cost=71830 stored=71830 match=True
TSPA/hea_op2_nols_restart: ok=True (ok) recomputed_cost=71908 stored=71908 match=True
TSPB/hea_op1_ls: ok=True (ok) recomputed_cost=48149 stored=48149 match=True
TSPB/hea_op2_ls: ok=True (ok) recomputed_cost=48543 stored=48543 match=True
TSPB/hea_op2_nols: ok=True (ok) recomputed_cost=49009 stored=49009 match=True
TSPB/hea_op2_ls_restart: ok=True (ok) recomputed_cost=48229 stored=48229 match=True
TSPB/hea_op2_nols_restart: ok=True (ok) recomputed_cost=48326 stored=48326 match=True
```

## 8. Conclusions

1. **HEA with Op1 + LS is the best method so far on both instances, by mean and by best solution.**
   - TSPA: mean 71484.7 (71484-71497) vs LNS 3-5 subpaths +LS 71699.9 and ILS 71788.6. Its worst run (71497) is better than the best run of every earlier method (ILS 71559, LNS 71649).
   - TSPB: mean 48290.0 (48149-48460) vs ILS 48446.8 and LNS 48630.9. The best tour 48149 improves the previous best (48215, LNS) and the max (48460) is lower than ILS (48966) and LNS (49849).
   - The population kept changing for most of the run (last change at 10126.2 of 13616.9 offspring on TSPA, 11375.8 of 15415.8 on TSPB).

   Hypothesis (not measured): Lab 8 showed that good local optima share many edges and nodes with each other and with the very good solution. Op1 keeps exactly this common part; the random joins and random nodes give the LS a limited region to fix, so each offspring is a local optimum close to the good common structure.

2. **The required Op2 versions converge prematurely.** Without restarts the population stops changing after 470.4-754.5 offspring on average, out of 22100.8-43691.2 per run, and does not change for the rest of the budget (in the pilot, Section 2.4, 66-100% of the offspring were copies of members). Their means are better than MSLS (TSPA 72759.8 and 72919.6 vs 73810.6; TSPB 49103.7 and 49394.8 vs 50284.1) but worse than ILS and than the best LNS versions (3-5 subpaths, Section 4.4) on both instances. Hypothesis (not measured): once the members select almost the same nodes, Op2 removes few nodes and the repair (and LS) returns the starting parent or another member.

3. **Restarts improve Op2 in all 4 cases**, but only on TSPB does Op2 + LS with restarts beat ILS and the best LNS versions (3-5 subpaths, Section 4.4): TSPA +LS 72759.8 → 72065.0, no LS 72919.6 → 72177.1; TSPB +LS 49103.7 → 48351.1, no LS 49394.8 → 48554.4. On TSPB, Op2 + LS with restarts (48351.1) has a better mean than ILS (48446.8) and LNS (48630.9) and is close to Op1 (48290.0). On TSPA it remains worse than ILS and LNS (72065.0 vs 71788.6 and 71699.9).

4. **LS after recombination helps Op2.** The +LS version has the better mean in both pairs on both instances (TSPA 72759.8 vs 72919.6 and 72065.0 vs 72177.1; TSPB 49103.7 vs 49394.8 and 48351.1 vs 48554.4), although it produces fewer offspring (e.g. TSPA with restarts 15560.4 vs 23403.5 per run).

5. **Deviations and choices.**
   - Duplicates are detected by the objective value (allowed by the task); the initial population is built the same way.
   - The two parents are two different members, drawn uniformly without replacement.
   - Op1 draws the random nodes uniformly from all nodes outside the common set, including nodes selected by only one parent.
   - Op2 starts from a uniformly chosen parent; the repair is the Lab 7 LNS repair (greedy weighted 2-regret cycle insertion).
   - The restart versions of Op2 are an addition to the required versions (Section 2.4); the threshold 300 was chosen on 2 pilot seeds. Op1 is run without restarts, because its population kept changing for most of the run (Section 4.3); restarts were not tested with Op1.
   - No custom recombination operator was proposed (optional in the task).
   - The problem is a minimisation; the offspring replaces the worst member only if it is strictly better.
   - The runs used 4 parallel processes, like Lab 7; Lab 6 MSLS/ILS ran serially (Section 3).
