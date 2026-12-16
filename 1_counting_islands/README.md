## Intro
This is a classical problem asked on a technical interviews (LeetCode 200). I actually solved similar problem (LeetCode 547) several month before (wihout AI, yes) using BFS.

# How to run
1. Install dependencies `pip install -r ../requirements.txt`
2. Count islands for your own input (format `M N`, then the matrix): `python solution.py < input.txt` (example file included, expected output `2`), or paste it and press Ctrl+Z (Windows) / Ctrl+D
3. Run the benchmark `python benchmark.py` (you can change configuration in constants)
4. Optionally, run unit tests `pytest .`

## Short Description

There are several common approaches to solve this problem, each of them came from Graph Theory. Honestly, I prefer BFS: easy to implement and it will fit into limitations on every coding platform (I mean, almost every time). The idea is simple: step on a cell, if it is unvisited land, expand in four directions and add to the current island. Repeat until there is no unvisited land cell.

It is easy to write (generate) a solution for this problem (like 5 minutes). But it thought I will be interesting to compare different solutions on different grids, because the task says to calculate number of islands "in the most effective way". And the only way to tell which algorithm is the best is to collect results and compare them.

## Prerequisites
There is a script called `benchmark.py` that generates grids of different sizes and percentage of islands.
Tables below shows the comparison between each algorithm of different configurations.
```python
SIZES = [100, 500, 1000, 2000]
COVERAGES = [0, 10, 50, 90, 100]
FIXED_SIZE = 1000
FIXED_COVERAGE = 50
RUNS = 5
```


### Algorithms

| Algorithm | Time complexity | Space complexity* | Notes |
|---|---|---|---|
| Recursive DFS | O(N × M) | O(N × M) | Simple implementation, limited by recursion depth |
| Iterative DFS | O(N × M) | O(N × M) | Explicit stack, no recursion |
| BFS | O(N × M) | O(N × M) | Uses `deque` |
| Union-Find (DSU) | O(N × M × α(N × M)) | O(N × M) | Path compression, union by size |
| Connected Component Labeling | O(N × M) | O(N × M) | Two-pass labeling with an equivalence table |

\*Additional memory, excluding the input matrix.

These complexity and space estimations are theoretical, let's compare them in practice.

## Benchmark results

### Median time (ms), 50% land

| algorithm | 100x100 | 500x500 | 1000x1000 | 2000x2000 |
|---|---:|---:|---:|---:|
| recursive_dfs | 4.14 | 54.14 | 214.58 | 885.37 |
| iterative_dfs | 3.02 | 80.15 | 333.02 | 1392.05 |
| bfs | 3.15 | 83.77 | 345.88 | 1431.51 |
| union_find | 2.46 | 67.27 | 288.94 | 1140.98 |
| ccl | 1.11 | 30.08 | 127.91 | 510.90 |

### Peak memory (MB), 50% land

| algorithm | 100x100 | 500x500 | 1000x1000 | 2000x2000 |
|---|---:|---:|---:|---:|
| recursive_dfs | 0.02 | 0.27 | 1.03 | 3.95 |
| iterative_dfs | 0.02 | 0.27 | 1.02 | 3.94 |
| bfs | 0.02 | 0.27 | 1.02 | 3.94 |
| union_find | 0.45 | 11.43 | 45.77 | 183.09 |
| ccl | 0.13 | 3.56 | 14.10 | 56.34 |

### Median time (ms), 1000x1000

| algorithm | 0% land | 10% land | 50% land | 90% land | 100% land |
|---|---:|---:|---:|---:|---:|
| recursive_dfs | 25.93 | 59.56 | 221.20 | NaN | NaN |
| iterative_dfs | 21.84 | 79.92 | 338.65 | 592.96 | 638.78 |
| bfs | 21.58 | 100.02 | 346.02 | 580.58 | 625.61 |
| union_find | 37.99 | 70.27 | 275.27 | 563.76 | 610.34 |
| ccl | 24.19 | 45.55 | 133.07 | 237.54 | 289.87 |

### Peak memory (MB), 1000x1000

| algorithm | 0% land | 10% land | 50% land | 90% land | 100% land |
|---|---:|---:|---:|---:|---:|
| recursive_dfs | 1.02 | 1.02 | 1.03 | NaN | NaN |
| iterative_dfs | 1.02 | 1.02 | 1.02 | 29.47 | 58.02 |
| bfs | 1.02 | 1.02 | 1.02 | 1.07 | 1.07 |
| union_find | 45.77 | 45.77 | 45.77 | 45.77 | 45.77 |
| ccl | 7.69 | 13.27 | 14.10 | 8.03 | 7.69 |

`NaN`: recursive DFS overflows the C stack on very large connected islands (90% and 100% land at 1000x1000).


## Results
We have a clear winner here: **CCL**.  It is the fastest on every non-trivial configuration, and its memory use is moderate.

CCL wins because it does less work per cell in pure Python, but it pays for its speed with a full labels matrix, which costs 8–14 MB at 1000x1000.

### Another findings

- Connected Component Labeling (CCL) achieves the lowest execution time across all tested non-trivial configurations.
- For a 2000 × 2000 grid with 50% land coverage, CCL is approximately 2.8 times faster than BFS. However, it costs additional memory
- BFS demonstrates strong memory efficiency on dense grids. For a fully occupied 1000 × 1000 grid, BFS requires approximately 1.07 MB of additional memory, compared to 58.02 MB for iterative DFS.
- Union-Find shows nearly constant memory consumption across different land coverage ratios because its auxiliary data structures are allocated according to the grid dimensions.
- Recursive DFS performs good on sparse and moderately connected grids but fails on large islands due to recursion limitations.

## Conclusions
Use CCL for production becase it is better optimized.

If it is a live-coding interview, I would choose BFS: it is simple and effective.

Never choose recursive DFS for grid-based Graph problems (only for tree-based maybe).
