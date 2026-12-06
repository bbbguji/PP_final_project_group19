"""Run an experiment plan and store the results with full metadata.

  python eval/bench.py --plan baseline_cpu --w 1200 --h 675 --reps 5
  python eval/bench.py --plan gpu_naive --w 1200 --h 675 --reps 5 --save-bin
  python eval/bench.py --list

What it does
  1. measures B1 (bin/seq, same size and --algo original) -> t_seq, the speedup denominator:
     pinned to one logical CPU (--seq-cpu, default 0 = a P-core on the i5-12600K), 1 warm-up run
     + --seq-reps timed runs (default = --reps), median.  Unpinned, Windows sometimes puts this
     single thread on an E-core and B1 becomes ~2.4x slower, which inflates every speedup.
     (skip with --no-seq; then speedup is left empty)
  2. runs every command of the plan: 1 warm-up run (not recorded) + --reps timed runs
  3. checks correctness of every command's last run (with --save-bin or --check):
       CPU programs with --algo original -> must be bit-identical to B1 (abort otherwise)
       everything else                   -> tolerance report printed (eval/validate.py --tol)
  4. writes results/<plan>/<YYYYmmdd-HHMM>_<label>/
       runs.csv     one row per timed run (all RESULT fields)
       summary.csv  one row per command: median/min/max time, speedup vs B1
       meta.json    git commit, dirty flag, CPU, GPU, power plan, compiler, size, reps, date,
                    B1 pinning and every B1 time
       *.bin        per-command outputs (only with --save-bin; not committed to git)
     The three files are rewritten after every command, so a run that is interrupted or aborted
     keeps every finished command; meta.json then has "complete": false and "cmds_done" < "cmds_total".

Every program prints one line  "RESULT key=value ..."  which is what we parse.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plans import PLANS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""


def decode(b):
    for enc in ("utf-8", "cp950", "latin-1"):  # Windows tools print in the console code page
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return ""


def sh(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, cwd=ROOT, shell=isinstance(cmd, str))
        return decode(p.stdout).strip()
    except OSError:
        return ""


def machine_meta():
    meta = {"os": platform.platform(), "python": platform.python_version()}
    if os.name == "nt":
        meta["cpu"] = sh(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        meta["power_plan"] = sh(["powercfg", "/getactivescheme"])
        # GPU watchdog: empty = Windows default (2 s); the lab machine uses 600 for the no-band runs
        tdr = sh(["reg", "query", r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "/v", "TdrDelay"])
        meta["tdr_delay_s"] = int(tdr.split()[-1], 16) if "0x" in tdr else None
    else:
        meta["cpu"] = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
    meta["gpu"] = sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    meta["gxx"] = sh(["g++", "--version"]).splitlines()[0] if sh(["g++", "--version"]) else ""
    meta["nvcc"] = (sh(["nvcc", "--version"]).splitlines() or [""])[-1]
    meta["git_commit"] = sh(["git", "rev-parse", "HEAD"])
    meta["git_dirty"] = bool(sh(["git", "status", "--porcelain", "--untracked-files=no"]))
    return meta

def config_name(prog, args):
    parts = [prog]

    fields = [
        ("--threads", "t"),
        ("--unit", ""),
        ("--sched", ""),
        ("--chunk", "c"),
        ("--p-chunk", "pc"),
        ("--e-chunk", "ec"),
        ("--tile", "tile"),
        ("--p-cores", "p"),
        ("--e-cores", "e"),
        ("--algo", ""),
    ]

    for flag, prefix in fields:
        if flag in args:
            value = args[args.index(flag) + 1]
            parts.append(prefix + value)

    return "_".join(parts)


def pin_to_cpu(proc, cpu):
    """Restrict a just-started process to one logical CPU (it may run elsewhere for its first
    few milliseconds, which is negligible for runs of seconds or more)."""
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not k32.SetProcessAffinityMask(ctypes.c_void_p(int(proc._handle)), 1 << cpu):
            proc.kill()
            sys.exit(f"cannot pin to CPU {cpu} (error {ctypes.get_last_error()})")
    else:
        os.sched_setaffinity(proc.pid, {cpu})


def run(cmd, cpu=None):
    """Run one program and return its RESULT fields; cpu = logical CPU to pin it to (None: free)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    if cpu is not None:
        pin_to_cpu(proc, cpu)
    out, err = proc.communicate()
    p = subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    if p.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    for line in p.stdout.splitlines():
        if line.startswith("RESULT"):
            return dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    sys.exit(f"no RESULT line from: {' '.join(cmd)}")


def write_outputs(outdir, runs, summary, meta):
    """(Re)write runs.csv, summary.csv and meta.json with everything measured so far."""
    for name, rows in (("runs.csv", runs), ("summary.csv", summary)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(ROOT, outdir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(ROOT, outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def exe(prog):
    path = os.path.join("bin", prog + EXE)
    if not os.path.exists(os.path.join(ROOT, path)):
        sys.exit(f"{path} not found: build first (mingw32-make / scripts\\build_cuda.bat)")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan")
    ap.add_argument("--list", action="store_true", help="list plans")
    ap.add_argument("--w", type=int, default=400)
    ap.add_argument("--h", type=int, default=225)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--label", default="run", help="suffix of the output directory")
    ap.add_argument("--save-bin", action="store_true", help="keep each command's output .bin")
    ap.add_argument("--check", action="store_true", help="correctness check (implies writing .bin)")
    ap.add_argument("--no-seq", action="store_true", help="do not measure B1")
    ap.add_argument("--seq-cpu", type=int, default=0,
                    help="logical CPU that B1 is pinned to (default 0, a P-core on the i5-12600K; -1 = not pinned)")
    ap.add_argument("--seq-reps", type=int, default=None, help="timed B1 runs (default: same as --reps)")
    ap.add_argument("--seq-warmup", type=int, default=1,
                    help="untimed B1 warm-up runs (default 1; 0 for very long runs such as 3840x2160)")
    ap.add_argument("--thread-csv", action="store_true", help="save per-thread statistics for OpenMP runs")
    a = ap.parse_args()

    if a.list or not a.plan:
        for k, f in PLANS.items():
            print(f"{k:15s} {f.__doc__.strip().splitlines()[0]}")
        return
    if a.plan not in PLANS:
        sys.exit(f"unknown plan {a.plan}; see --list")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    outdir = os.path.join("results", a.plan, f"{stamp}_{a.label}")
    k = 2
    while os.path.exists(os.path.join(ROOT, outdir)):   # two runs started in the same minute
        outdir = os.path.join("results", a.plan, f"{stamp}_{a.label}_{k}")
        k += 1
    os.makedirs(os.path.join(ROOT, outdir))
    size = ["--w", str(a.w), "--h", str(a.h)]
    keep_bin = a.save_bin or a.check

    meta = machine_meta()
    meta.update(plan=a.plan, W=a.w, H=a.h, reps=a.reps, date=stamp)
    if meta["git_dirty"]:
        print("WARNING: uncommitted changes; results will not be reproducible from git_commit")

    ref_bin = os.path.join(outdir, "B1.bin")
    t_seq = None
    if not a.no_seq:
        cpu = a.seq_cpu if a.seq_cpu >= 0 else None
        if cpu is not None and cpu >= (os.cpu_count() or 1):
            sys.exit(f"--seq-cpu {cpu}: this machine has only {os.cpu_count()} logical CPUs")
        n = a.seq_reps if a.seq_reps is not None else a.reps
        seq = [exe("seq")] + size
        for _ in range(a.seq_warmup):
            run(seq, cpu)  # warm-up
        seq_times = []
        for rep in range(n):
            r = run(seq + (["--out", ref_bin] if rep == n - 1 else []), cpu)
            seq_times.append(float(r["time"]))
        t_seq = statistics.median(seq_times)
        where = f"pinned to CPU {cpu}" if cpu is not None else "NOT pinned"
        print(f"B1 (seq, original, {where}): median {t_seq:.3f} s of {n} "
              f"(min {min(seq_times):.3f}, max {max(seq_times):.3f}), steps {r['steps']}")
        if max(seq_times) > 1.1 * min(seq_times):
            print("WARNING: B1 times differ by more than 10 %; check that nothing else is running")
        meta.update(t_seq=t_seq, t_seq_runs=seq_times, seq_cpu=cpu, seq_warmup=a.seq_warmup)

    runs, summary = [], []
    meta.update(complete=False, cmds_total=len(PLANS[a.plan](a.w, a.h)), cmds_done=0)
    write_outputs(outdir, runs, summary, meta)
    for i, cmd in enumerate(PLANS[a.plan](a.w, a.h)):
        prog, args = cmd[0], cmd[1:]
        name = config_name(prog, args)
        base = [exe(prog)] + size + args
        run(base)  # warm-up
        times, last = [], None
        for rep in range(a.reps):
            extra = ["--out", os.path.join(outdir, f"cmd{i:02d}.bin")] if (keep_bin and rep == a.reps - 1) else []
            if a.thread_csv and prog == "omp": extra += ["--thread-csv", os.path.join(outdir, f"{name}_rep{rep}_threads.csv")]
            last = run(base + extra)
            last.update(cmd_id=i, rep=rep, cmd=" ".join([prog] + args))
            runs.append(dict(last))
            times.append(float(last["time"]))
        med = statistics.median(times)
        if a.thread_csv and prog == "omp":
                median_rep = min(range(a.reps),
                     key=lambda r: abs(times[r] - med))

                for rep in range(a.reps):
                    path = os.path.join(
                        ROOT, outdir, f"{name}_rep{rep}_threads.csv"
                    )

                    if rep == median_rep:
                        os.replace(
                            path,
                            os.path.join(ROOT, outdir, f"{name}_threads.csv")
                        )
                    else:
                        os.remove(path)
        row = dict(last)
        row.pop("rep", None)
        row.update(time_median=f"{med:.6f}", time_min=f"{min(times):.6f}", time_max=f"{max(times):.6f}",
                   reps=a.reps, speedup=(f"{t_seq / med:.3f}" if t_seq else ""))
        summary.append(row)
        print(f"[{i:02d}] {' '.join([prog] + args):70s} median {med:8.3f} s"
              + (f"  speedup {t_seq / med:6.2f}" if t_seq else ""))

        if keep_bin and t_seq is not None:
            test_bin = os.path.join(outdir, f"cmd{i:02d}.bin")
            strict = prog in ("seq", "omp") and row.get("algo", "original") == "original"
            v = subprocess.run([sys.executable, "eval/validate.py", ref_bin, test_bin] + ([] if strict else ["--tol"]),
                               cwd=ROOT, capture_output=True, text=True)
            print("     " + v.stdout.strip().replace("\n", "\n     "))
            if strict and v.returncode != 0:
                sys.exit("ABORT: a CPU program with --algo original is not bit-identical to B1")

        meta["cmds_done"] = i + 1
        write_outputs(outdir, runs, summary, meta)   # after every command: an interrupted run keeps its results

    meta["complete"] = True
    write_outputs(outdir, runs, summary, meta)
    if not a.save_bin:
        for fn in os.listdir(os.path.join(ROOT, outdir)):
            if fn.endswith(".bin"):
                os.remove(os.path.join(ROOT, outdir, fn))
    print(f"wrote {outdir}/ (runs.csv, summary.csv, meta.json)")


if __name__ == "__main__":
    main()
