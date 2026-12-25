"""Experiment plans for eval/bench.py.

A plan is a function (W, H) -> list of commands.  Each command is a list:
    [program, arg, arg, ...]      program = name of an executable in bin/ (without .exe)
Add your own plan here (one function + one entry in PLANS) instead of writing new scripts,
so every result in results/ is produced the same way.
"""

THREADS = [1, 2, 4, 6, 8, 10, 12, 14, 16]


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

    for t in THREADS:
        cmds.append([
            "omp",
            "--algo", "original",
            "--threads", str(t),
            "--unit", "pixel",
            "--sched", "dynamic",
            "--chunk", "1",
        ])

    for t in THREADS:
        cmds.append([
            "omp",
            "--algo", "rk45",
            "--threads", str(t),
            "--unit", "pixel",
            "--sched", "dynamic",
            "--chunk", "1",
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


def gpu_rk45(W, H):
    """GPU on the team's final integrator (rk45): FP64/FP32, Kahan, FP32 tolerances, scheduling."""
    nb = ["cuda_naive", "--algo", "rk45", "--block", "8x8"]
    band = ["--rows-per-launch", band_rows(W)]
    one = ["--rows-per-launch", "0"]
    t7 = ["--atol", "1e-7"]
    t6 = ["--atol", "1e-6"]
    pers = ["cuda_sched", "--algo", "rk45", "--block", "8x8", "--mode", "persistent",
            "--fetch", "warp", "--work", "8x4", "--launch-ms", "1000"]
    return [
        nb + ["--precision", "fp64"] + band,                       # 1. first results
        nb + ["--precision", "fp64"] + one,
        nb + ["--precision", "fp32"] + band,
        nb + ["--precision", "fp32"] + one,
        ["cuda_naive", "--algo", "rk45_kahan", "--block", "8x8", "--precision", "fp32"] + one,   # 2. Kahan
        nb + ["--precision", "fp32"] + one + t7,                   # 3. tolerance matched to FP32
        nb + ["--precision", "fp32"] + one + t6,
        nb + ["--precision", "fp64"] + one + t7,                   #    same tolerance in FP64 (fair)
        nb + ["--precision", "fp32"] + band + t7,
        pers + ["--precision", "fp64"],                            # 4. scheduling
        pers + ["--precision", "fp32"],
        pers + ["--precision", "fp32"] + t7,
        pers + ["--precision", "fp64"] + t7,
    ]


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
    "gpu_precision": gpu_precision,
    "gpu_sizes": gpu_sizes,
    "gpu_sched": gpu_sched,
    "gpu_sched_fp64": gpu_sched_fp64,
    "gpu_rk45": gpu_rk45,
}
