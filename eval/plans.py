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
    units = [("row", "static", 0), ("row", "static", 1), ("row", "dynamic", 10), ("row", "dynamic", 1),
             ("row", "guided", 1), ("pixel", "dynamic", 1), ("pixel", "dynamic", 16), ("pixel", "dynamic", 64),
             ("tile", "dynamic", 1)]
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


GPU_VARIANTS = [("fp64", "original"), ("fp32", "original"), ("fp32", "mix_pos"), ("fp32", "mix_all"),
                ("fp32", "kahan")]


def gpu_precision(W, H):
    """Precision study: FP64, FP32, FP32 + FP64 accumulation (mix_pos, mix_all), FP32 + Kahan."""
    return [["cuda_naive", "--precision", p, "--algo", al, "--block", "8x8", "--rows-per-launch", "32"]
            for p, al in GPU_VARIANTS]


def band_rows(W):
    """Rows per launch that keep about 38,400 pixels per launch (= 32 rows at W = 1200)."""
    return str(max(1, round(38400 / W)))


def gpu_sizes(W, H):
    """Image-size study: best CPU so far (Orig-OMP 16 threads) vs GPU, with and without bands.
    Pure FP32 is left out (stuck rays); --rows-per-launch 0 needs the TDR delay raised."""
    cmds = [["omp", "--threads", "16", "--unit", "row", "--sched", "dynamic", "--chunk", "10", "--label", "orig-omp"]]
    for p, al in (("fp64", "original"), ("fp32", "mix_all"), ("fp32", "kahan")):
        for rows in (band_rows(W), "0"):
            cmds.append(["cuda_naive", "--precision", p, "--algo", al, "--block", "8x8", "--rows-per-launch", rows])
    return cmds


def gpu_sched(W, H, precision="fp32", algo="kahan"):
    """Load balancing: naive bands / one launch vs time-sized bands (A) and persistent threads (B)."""
    base = ["--precision", precision, "--algo", algo, "--block", "8x8"]
    cmds = [["cuda_naive"] + base + ["--rows-per-launch", band_rows(W)],          # current practice
            ["cuda_naive"] + base + ["--rows-per-launch", "0"],                    # one launch (TDR raised)
            ["cuda_sched"] + base + ["--mode", "bands", "--launch-ms", "1000"]]    # A
    for fetch, work in (("warp", "8x4"), ("warp", "8x8"), ("warp", "16x8"), ("block", "8x8"), ("block", "16x16")):
        cmds.append(["cuda_sched"] + base + ["--mode", "persistent", "--fetch", fetch, "--work", work,
                                             "--launch-ms", "1000"])
    for ms in ("250", "500", "0"):                                                 # 0 = one launch
        cmds.append(["cuda_sched"] + base + ["--mode", "persistent", "--fetch", "warp", "--work", "8x4",
                                             "--launch-ms", ms])
    return cmds


def gpu_sched_fp64(W, H):
    """gpu_sched with FP64 and the original integrator."""
    return gpu_sched(W, H, "fp64", "original")


PLANS = {
    "baseline_cpu": baseline_cpu,
    "omp_sweep": omp_sweep,
    "gpu_naive": gpu_naive,
    "algo_accuracy": algo_accuracy,
    "gpu_precision": gpu_precision,
    "gpu_sizes": gpu_sizes,
    "gpu_sched": gpu_sched,
    "gpu_sched_fp64": gpu_sched_fp64,
}
