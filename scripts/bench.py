"""Run an experiment matrix, repeat each config, append parsed RESULT lines to a CSV.

Each program prints one line:  RESULT key=value key=value ...
Edit CONFIGS (or write a new matrix function) for your own experiments.

usage: python scripts/bench.py --w 400 --h 225 --reps 5 --csv results/omp_400.csv [--check]
  --check : also verify every run is bit-identical to bin/seq output (slow: writes .bin files)
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

EXE = ".exe" if os.name == "nt" else ""
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def omp_matrix():
    threads = [1, 2, 4, 6, 8, 12, 16]
    units = [
        ("row", "static", 0), ("row", "static", 1), ("row", "dynamic", 10), ("row", "dynamic", 1),
        ("row", "guided", 1), ("pixel", "dynamic", 1), ("pixel", "dynamic", 16), ("pixel", "dynamic", 64),
        ("tile", "dynamic", 1),
    ]
    for t in threads:
        for unit, sched, chunk in units:
            yield ["omp", "--threads", str(t), "--unit", unit, "--sched", sched, "--chunk", str(chunk)]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{p.stderr}")
    for line in p.stdout.splitlines():
        if line.startswith("RESULT"):
            return dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    sys.exit(f"no RESULT line from {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=400)
    ap.add_argument("--h", type=int, default=225)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--csv", default="results/bench.csv")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    size = ["--w", str(a.w), "--h", str(a.h)]
    ref = os.path.join("results", f"ref_{a.w}x{a.h}.bin")
    base = run([os.path.join("bin", "seq" + EXE)] + size + (["--out", ref] if a.check else []))
    t_seq = float(base["time"])
    print(f"B1 seq: {t_seq:.3f} s")

    rows = []
    for cfg in omp_matrix():
        prog, args = cfg[0], cfg[1:]
        times, last = [], None
        for _ in range(a.reps):
            extra = ["--out", "results/_check.bin"] if a.check else []
            last = run([os.path.join("bin", prog + EXE)] + size + args + extra)
            times.append(float(last["time"]))
            if a.check:
                v = subprocess.run([sys.executable, "tools/validate.py", ref, "results/_check.bin"], cwd=ROOT)
                if v.returncode != 0:
                    sys.exit(f"NOT bit-identical: {cfg}")
        med = statistics.median(times)
        last.update(time_median=f"{med:.6f}", time_min=f"{min(times):.6f}", time_max=f"{max(times):.6f}",
                    reps=a.reps, t_seq=f"{t_seq:.6f}", speedup=f"{t_seq / med:.3f}")
        rows.append(last)
        print(f"{' '.join(args):55s} median {med:7.3f} s  speedup {t_seq / med:5.2f}  imbalance {last.get('imbalance')}")

    os.makedirs(os.path.dirname(os.path.join(ROOT, a.csv)), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(ROOT, a.csv), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
