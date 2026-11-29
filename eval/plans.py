"""Experiment plans for eval/bench.py.

A plan is a function (W, H) -> list of commands.  Each command is a list:
    [program, arg, arg, ...]      program = name of an executable in bin/ (without .exe)
Add your own plan here (one function + one entry in PLANS) instead of writing new scripts,
so every result in results/ is produced the same way.
"""

THREADS = [1, 2, 4, 6, 8, 12, 16]


def baseline_cpu(W, H):
    """B1 vs the original author's OpenMP version (Orig-OMP) at every thread count."""
    cmds = [["seq"]]
    for t in THREADS:
        cmds.append(["omp", "--threads", str(t), "--unit", "row", "--sched", "dynamic", "--chunk", "10",
                     "--label", "orig-omp"])
    return cmds


def omp_sweep(W, H):
    """Work unit x schedule x chunk x threads (CPU-scheduling member, starting point)."""
    units = [("row", "static", 0), ("row", "static", 1), ("row", "static", 2), ("row", "static", 4), ("row", "static", 8),
             ("row", "dynamic", 0),("row", "dynamic", 1), ("row", "dynamic", 2), ("row", "dynamic", 4), ("row", "dynamic", 8),
             ("row", "guided", 1), ("row", "guided", 4), 
             ("pixel", "dynamic", 1), ("pixel", "dynamic", 2), ("pixel", "dynamic", 4), ("pixel", "dynamic", 16), ("pixel", "dynamic", 64),
             ("tile", "dynamic", 1), ("tile", "dynamic", 2)]
    return [["omp", "--threads", str(t), "--unit", u, "--sched", s, "--chunk", str(c)]
            for t in THREADS for (u, s, c) in units]


def gpu_naive(W, H):
    """Naive one-thread-per-pixel kernel: precision x block shape (GPU member, starting point)."""
    rows = "32"  # bands of 32 rows per launch: keeps every launch well below the ~2 s TDR limit
    return [["cuda_naive", "--precision", p, "--block", b, "--rows-per-launch", rows]
            for p in ("fp64", "fp32") for b in ("32x1", "8x8")]


def algo_accuracy(W, H):
    """Original vs reference integrators (algorithm member, starting point).  Use --save-bin."""
    return [["omp", "--threads", "16", "--unit", "pixel", "--sched", "dynamic", "--chunk", "1", "--algo", a]
            for a in ("original", "ref2", "ref4", "ref8")]


PLANS = {
    "baseline_cpu": baseline_cpu,
    "omp_sweep": omp_sweep,
    "gpu_naive": gpu_naive,
    "algo_accuracy": algo_accuracy,
}
