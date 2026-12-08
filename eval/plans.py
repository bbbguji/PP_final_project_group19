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
    """Work unit x schedule x chunk x tile size x threads."""

    row = {
        "static":  [0, 1, 2, 4, 8, 16],
        "dynamic": [0, 1, 2, 4, 8, 16],
        "guided":  [1, 2, 4],
    }

    pixel = {
        "static":  [1, 2, 4, 8, 16, 64],
        "dynamic": [1, 2, 4, 8, 16, 64],
        "guided":  [1, 4, 16, 64],
    }

    tile = {
        "static":  [1, 2, 4, 8],
        "dynamic": [1, 2, 4, 8],
        "guided":  [1, 2, 4, 8],
    }


    cmds = []

    # threads
    for t in THREADS:
        cmds.append(["omp","--threads", str(t),"--unit", "row","--sched", "dynamic", "--chunk", "4"])

    # Row and pixel
    for u, schedules in [("row", row), ("pixel", pixel)]:
        for s, chunks in schedules.items():
            for c in chunks:
                cmds.append(["omp", "--threads", "16", "--unit", u, "--sched", s,"--chunk", str(c)])

    # Tile
    for u, schedules in [("tile", tile)]:
        for s, chunks in schedules.items():
            for c in chunks:
                cmds.append(["omp", "--threads", "16", "--unit", "tile", "--sched", s, "--tile", str(c)])

    return cmds

def homogeneous_sweep(W, H):
    """Work granularity analysis on homogeneous cores."""

    cmds = []

    base = [
        "omp",
        "--algo", "original",
        "--threads", "12",
        "--p-cores", "12",
        "--e-cores", "0",
        "--pin-threads",
    ]

    for sched in ["static", "dynamic"]:

        # Row
        for c in [1, 2, 4, 8, 16]:
            cmds.append(base + [
                "--unit", "row",
                "--sched", sched,
                "--chunk", str(c),
            ])

    return cmds

def core_speed(W, H):
    """P-core x E-core."""
    cores = [
        (6, 0),  # all p-core
        (12, 0), # all p-core hyperthreading
        (6, 4),  # all core 
        (10, 0), # hyperthreading comparison
        (0, 4),  # all e-core
        (12, 4)  # all core hyperthreading
    ]

    return [["omp", "--threads", str(p+e), "--p-cores", str(p), "--e-cores", str(e), "--pin-threads", "--unit", "tile", "--sched", "dynamic", "--tile", "2", "--chunk", "1"]
        for (p, e) in cores]

def weighted_dynamic(W, H):
    """Heterogeneity-aware scheduling with fine-grained tiles."""

    cmds = []

    cores = [(12, 4)]

    native_chunks = [1, 4, 16, 64, 256]

    weighted_chunks = [
        (1, 1),

        (4, 4),
        (4, 2),
        (4, 1),

        (16, 16),
        (16, 8),
        (16, 4),

        (64, 64),
        (64, 32),
        (64, 16),

        (256, 256),
        (256, 128),
        (256, 64),
    ]

    for p, e in cores:
        base = [
            "omp",
            "--threads", str(p + e),
            "--p-cores", str(p),
            "--e-cores", str(e),
            "--pin-threads",
            "--unit", "tile",
            "--tile", "4",
        ]

        # OpenMP native dynamic baseline
        for c in native_chunks:
            cmds.append(base + [
                "--sched", "dynamic",
                "--chunk", str(c),
            ])

        # Custom dynamic / weighted dynamic
        for pc, ec in weighted_chunks:
            cmds.append(base + [
                "--sched", "weighted_dynamic",
                "--p-chunk", str(pc),
                "--e-chunk", str(ec),
            ])

    return cmds

def weighted_dynamic_pixel(W, H):
    """Heterogeneity-aware dynamic scheduling with pixels."""

    cmds = []

    cores = [(12, 4)]

    native_chunks = [1, 4, 16, 64, 256, 1024, 4096]

    weighted_chunks = [
        (1, 1),

        (4, 4),
        (4, 2),
        (4, 1),

        (16, 16),
        (16, 8),
        (16, 4),

        (64, 64),
        (64, 32),
        (64, 16),

        (256, 256),
        (256, 128),
        (256, 64),

        (1024, 1024),
        (1024, 512),
        (1024, 256),

        (4096, 4096),
        (4096, 2048),
        (4096, 1024),
    ]

    for p, e in cores:
        base = [
            "omp",
            "--threads", str(p + e),
            "--p-cores", str(p),
            "--e-cores", str(e),
            "--pin-threads",
            "--unit", "pixel",
        ]

        # OpenMP native dynamic baseline
        for c in native_chunks:
            cmds.append(base + [
                "--sched", "dynamic",
                "--chunk", str(c),
            ])

        # Custom dynamic / weighted dynamic
        for pc, ec in weighted_chunks:
            cmds.append(base + [
                "--sched", "weighted_dynamic",
                "--p-chunk", str(pc),
                "--e-chunk", str(ec),
            ])

    return cmds

def rk45_scaling(W, H):
    """Thread scalability of the RK45 algorithm."""

    cmds = []

    for t in THREADS:
        cmds.append([
            "omp",
            "--algo", "rk45",
            "--threads", str(t),
            "--unit", "row",
            "--sched", "dynamic",
            "--chunk", "4",
        ])

    return cmds

def cpu_final_speedup(W, H):
    """Final performance comparison of CPU optimizations."""

    cmds = []

    for algo in ["original", "rk45"]:
        base = [
            "omp",
            "--algo", algo,
            "--threads", "16",
            "--unit", "row",
        ]

        # Original OpenMP scheduling
        cmds.append(base + [
            "--sched", "dynamic",
            "--chunk", "10",
        ])

        # Chunk size optimization
        cmds.append(base + [
            "--sched", "dynamic",
            "--chunk", "4",
        ])

        # Weighted dynamic scheduling
        cmds.append(base + [
            "--p-cores", "12",
            "--e-cores", "4",
            "--pin-threads",
            "--sched", "weighted_dynamic",
            "--p-chunk", "8",
            "--e-chunk", "3",
        ])

    return cmds
        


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
    "homogeneous_sweep": homogeneous_sweep,
    "core_speed": core_speed, 
    "weighted_dynamic": weighted_dynamic,
    "weighted_dynamic_pixel": weighted_dynamic_pixel,
    "rk45_scaling": rk45_scaling,
    "cpu_final_speedup": cpu_final_speedup,
    "gpu_naive": gpu_naive,
    "algo_accuracy": algo_accuracy,
}
