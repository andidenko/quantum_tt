import ctypes
import multiprocessing as mp
import statistics
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd

from solution import ALGORITHMS

SIZES = [100, 500, 1000, 2000]
COVERAGES = [0, 10, 50, 90, 100]
FIXED_SIZE = 1000
FIXED_COVERAGE = 50
RUNS = 5


def generate_matrix(size: int, land_percent: float, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return (rng.random((size, size)) * 100 < land_percent).astype(int).tolist()


def benchmark(algorithm, grid, runs: int = 5) -> dict:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        algorithm(grid)
        times.append((time.perf_counter() - start) * 1000)

    tracemalloc.start()
    tracemalloc.reset_peak()
    baseline = tracemalloc.get_traced_memory()[0]
    algorithm(grid)
    peak = tracemalloc.get_traced_memory()[1] - baseline
    tracemalloc.stop()

    return {"time_ms": statistics.median(times), "memory_mb": peak / 1024 ** 2}


def _worker(queue, name, size, coverage, runs):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    queue.put(benchmark(ALGORITHMS[name], generate_matrix(size, coverage), runs))


def benchmark_isolated(name: str, size: int, coverage: float, runs: int, timeout: float = 120) -> dict:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_worker, args=(queue, name, size, coverage, runs))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join()
    if process.exitcode != 0:
        return {"time_ms": float("nan"), "memory_mb": float("nan")}
    return queue.get()


def aggregate(configs: list[tuple[int, float]], runs: int = 5) -> pd.DataFrame:
    rows = []
    for size, coverage in configs:
        for name in ALGORITHMS:
            result = benchmark_isolated(name, size, coverage, runs)
            print(
                f"{name:<14} {size}x{size} {coverage}% land: "
                f"{result['time_ms']:.2f} ms, {result['memory_mb']:.2f} MB",
                flush=True,
            )
            rows.append({"algorithm": name, "size": size, "coverage": coverage, **result})
    return pd.DataFrame(rows)


def build_table(df: pd.DataFrame, label, value: str) -> pd.DataFrame:
    df = df.assign(config=[label(r) for r in df.itertuples()])
    table = df.pivot(index="algorithm", columns="config", values=value)
    table = table[list(dict.fromkeys(df["config"]))].reindex(list(ALGORITHMS)).round(2)
    table.columns.name = None
    return table.reset_index()


def run(runs: int) -> dict[str, pd.DataFrame]:
    by_size = aggregate([(s, FIXED_COVERAGE) for s in SIZES], runs)
    by_coverage = aggregate([(FIXED_SIZE, c) for c in COVERAGES], runs)

    def size_label(r):
        return f"{r.size}x{r.size}"

    def coverage_label(r):
        return f"{r.coverage}% land"

    return {
        f"Median time (ms), {FIXED_COVERAGE}% land": build_table(by_size, size_label, "time_ms"),
        f"Peak memory (MB), {FIXED_COVERAGE}% land": build_table(by_size, size_label, "memory_mb"),
        f"Median time (ms), {FIXED_SIZE}x{FIXED_SIZE}": build_table(by_coverage, coverage_label, "time_ms"),
        f"Peak memory (MB), {FIXED_SIZE}x{FIXED_SIZE}": build_table(by_coverage, coverage_label, "memory_mb"),
    }


if __name__ == "__main__":
    for title, df in run(RUNS).items():
        print(f"\n{title}\n{df.to_string(index=False)}")
