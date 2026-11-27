"""Local correctness test for the CUDA programs (GitHub CI has no GPU, so run this before
every push that touches GPU code):

    python eval/test_gpu.py            (or: mingw32-make gpu-test)

Small image (160x90, a few seconds).  W is even, so the column x = W/2 has alpha = 0 exactly:
those rays fly straight at the pole and are the ones that get stuck in FP32.

  * FP64 MUST pass: same shadow/sky decision as B1 on every pixel and brightness RMSE <= 1e-9,
    for several block shapes and band sizes (including a band size that does not divide H).
  * FP32 is REPORTED only (known issue: rays stuck at max_steps near the pole).
  * invalid arguments must be rejected (exit code 2).

To test a new kernel, add its executable name to KERNELS.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kbh import load                    # noqa: E402
from validate import tol_metrics        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""
TMP = os.path.join("results", "_gpu_test")

KERNELS = ["cuda_naive"]                                  # executables in bin/ to test
BLOCKS = ["32x1", "8x8", "16x2"]
BANDS = ["0", "32", "7"]                                  # rows per launch; 0 = whole image
FP64_MAX_MISMATCH, FP64_MAX_RMSE = 0, 1e-9
MAX_STEPS = 2000000


def run(cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True)
    return p.returncode, p.stdout.decode("utf-8", "replace") + p.stderr.decode("utf-8", "replace")


def binpath(prog):
    path = os.path.join("bin", prog + EXE)
    if not os.path.exists(os.path.join(ROOT, path)):
        sys.exit(f"{path} not found: build first (mingw32-make, scripts\\build_cuda.bat)")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w", type=int, default=160)
    ap.add_argument("--h", type=int, default=90)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, TMP), exist_ok=True)
    size = ["--w", str(a.w), "--h", str(a.h)]
    failures = []

    ref_path = os.path.join(TMP, "b1.bin")
    rc, out = run([binpath("seq")] + size + ["--out", ref_path])
    if rc != 0:
        sys.exit(f"B1 failed:\n{out}")
    ref = load(os.path.join(ROOT, ref_path))
    print(f"reference: B1 {a.w}x{a.h}, max steps {int(ref['steps'].max())}")

    for k in KERNELS:
        prog = binpath(k)
        print(f"\n== {k}: FP64 (must match B1) ==")
        for b in BLOCKS:
            for band in BANDS:
                name = f"{k} fp64 block={b} rows-per-launch={band}"
                out_path = os.path.join(TMP, f"{k}_fp64_{b}_{band}.bin")
                rc, out = run([prog] + size + ["--precision", "fp64", "--block", b,
                                               "--rows-per-launch", band, "--out", out_path])
                if rc != 0:
                    failures.append(f"{name}: exit {rc}\n{out.strip()}")
                    print(f"  FAIL {name}: exit {rc}")
                    continue
                m = tol_metrics(ref, load(os.path.join(ROOT, out_path)))
                ok = m["mismatch"] <= FP64_MAX_MISMATCH and m["rmse"] <= FP64_MAX_RMSE
                print(f"  {'PASS' if ok else 'FAIL'} {name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.1e}")
                if not ok:
                    failures.append(f"{name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.3e}")

        print(f"\n== {k}: FP32 (report only) ==")
        out_path = os.path.join(TMP, f"{k}_fp32.bin")
        rc, out = run([prog] + size + ["--precision", "fp32", "--block", "8x8",
                                       "--rows-per-launch", "32", "--out", out_path])
        if rc != 0:
            failures.append(f"{k} fp32: exit {rc}\n{out.strip()}")
            print(f"  FAIL {k} fp32: exit {rc}")
        else:
            t = load(os.path.join(ROOT, out_path))
            m = tol_metrics(ref, t)
            stuck = int((t["steps"] >= MAX_STEPS).sum())
            print(f"  INFO {k} fp32: mismatch {m['mismatch']} px, RMSE {m['rmse']:.1e}, "
                  f"rays at max_steps {stuck}, steps {m['steps']} vs B1 {int(ref['steps'].sum())}")

        print(f"\n== {k}: invalid arguments (must exit 2) ==")
        for bad in (["--block", "7x7"], ["--block", "64x32"], ["--precision", "fp16"]):
            rc, out = run([prog, "--w", "32", "--h", "32"] + bad)
            ok = rc == 2
            print(f"  {'PASS' if ok else 'FAIL'} {' '.join(bad)}: exit {rc}")
            if not ok:
                failures.append(f"{k} {' '.join(bad)}: expected exit 2, got {rc}")

    print()
    if failures:
        print(f"GPU TESTS FAILED ({len(failures)}):")
        for f in failures:
            print("  - " + f)
        sys.exit(1)
    print("GPU TESTS PASSED")


if __name__ == "__main__":
    main()
