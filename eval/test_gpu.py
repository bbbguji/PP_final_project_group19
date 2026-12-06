"""Local correctness test for the CUDA programs (GitHub CI has no GPU, so run this before
every push that touches GPU code):

    python eval/test_gpu.py            (or: mingw32-make gpu-test)

Small image (160x90, a few seconds).  W is even, so the column x = W/2 has alpha = 0 exactly:
those rays fly straight at the pole and are the ones that get stuck in FP32.

  * FP64 MUST pass: same shadow/sky decision as B1 on every pixel and brightness RMSE <= 1e-9,
    for several block shapes and band sizes (including a band size that does not divide H).
  * FP64 with the mixed-precision integrators (mix_pos, mix_all) must also match B1: with
    Real = double they are the original algorithm.
  * FP32 with the original integrator is REPORTED only (known issue: rays stuck at max_steps).
  * FP32 with the fixed integrators (FIXED_FP32) MUST have no ray at max_steps; their
    mismatch / RMSE against B1 are reported (FP32 differs from FP64 near the shadow edge).
  * invalid arguments must be rejected (exit code 2).

To test a new kernel, add it to KERNELS: (executable, extra arguments).  cuda_sched is tested
in several scheduling modes, including ones that force many small launches.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kbh import load                    # noqa: E402
from validate import tol_metrics        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""
TMP = os.path.join("results", "_gpu_test")

KERNELS = [                                               # (executable in bin/, extra arguments)
    ("cuda_naive", []),
    ("cuda_sched", ["--mode", "persistent", "--launch-ms", "0"]),
    ("cuda_sched", ["--mode", "persistent", "--launch-ms", "0", "--items", "7"]),
    ("cuda_sched", ["--mode", "persistent", "--fetch", "block", "--work", "16x8", "--launch-ms", "0", "--items", "5"]),
    ("cuda_sched", ["--mode", "persistent", "--work", "32x1", "--launch-ms", "1"]),
    ("cuda_sched", ["--mode", "bands", "--launch-ms", "1"]),
]
EXTRA_INVALID = {"cuda_sched": [["--mode", "rows"], ["--fetch", "grid"], ["--work", "7x3"]]}
BLOCKS = ["32x1", "8x8", "16x2"]
BANDS = ["0", "32", "7"]                                  # rows per launch; 0 = whole image
FP64_EXACT_ALGOS = ["mix_pos", "mix_all"]                 # identical to original when Real = double
FIXED_FP32 = ["mix_pos", "mix_all", "kahan"]              # must not leave rays at max_steps
FP64_MAX_MISMATCH, FP64_MAX_RMSE = 0, 1e-9
MAX_STEPS = 2000000
RK45_FP64_MAX_MISMATCH, RK45_FP64_MAX_RMSE = 0, 1e-6   # GPU rk45 FP64 vs CPU rk45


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

    for k, extra in KERNELS:
        prog = [binpath(k)] + extra
        tag = "_".join([k] + [x.lstrip("-") for x in extra])
        k = " ".join([k] + extra)
        print(f"\n== {k}: FP64 (must match B1) ==")
        for b in BLOCKS:
            for band in BANDS:
                name = f"{k} fp64 block={b} rows-per-launch={band}"
                out_path = os.path.join(TMP, f"{tag}_fp64_{b}_{band}.bin")
                rc, out = run(prog + size + ["--precision", "fp64", "--block", b,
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

        print(f"\n== {k}: FP64 mixed-precision integrators (must match B1) ==")
        for al in FP64_EXACT_ALGOS:
            name = f"{k} fp64 --algo {al}"
            out_path = os.path.join(TMP, f"{tag}_fp64_{al}.bin")
            rc, out = run(prog + size + ["--precision", "fp64", "--algo", al, "--block", "8x8",
                                           "--rows-per-launch", "32", "--out", out_path])
            if rc != 0:
                failures.append(f"{name}: exit {rc}\n{out.strip()}")
                print(f"  FAIL {name}: exit {rc}")
                continue
            m = tol_metrics(ref, load(os.path.join(ROOT, out_path)))
            ok = m["mismatch"] <= FP64_MAX_MISMATCH and m["rmse"] <= FP64_MAX_RMSE
            print(f"  {'PASS' if ok else 'FAIL'} {name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.1e}")
            if not ok:
                failures.append(f"{name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.3e}")

        print(f"\n== {k}: FP32 (original: report only; fixed integrators: no ray at max_steps) ==")
        for al in ["original"] + FIXED_FP32:
            name = f"{k} fp32 --algo {al}"
            out_path = os.path.join(TMP, f"{tag}_fp32_{al}.bin")
            rc, out = run(prog + size + ["--precision", "fp32", "--algo", al, "--block", "8x8",
                                           "--rows-per-launch", "32", "--out", out_path])
            if rc != 0:
                failures.append(f"{name}: exit {rc}\n{out.strip()}")
                print(f"  FAIL {name}: exit {rc}")
                continue
            t = load(os.path.join(ROOT, out_path))
            m = tol_metrics(ref, t)
            stuck = int((t["steps"] >= MAX_STEPS).sum())
            ok = al == "original" or stuck == 0
            tag = "INFO" if al == "original" else ("PASS" if ok else "FAIL")
            print(f"  {tag} {name}: rays at max_steps {stuck}, mismatch {m['mismatch']} px, "
                  f"RMSE {m['rmse']:.1e}, steps {m['steps']} vs B1 {int(ref['steps'].sum())}")
            if not ok:
                failures.append(f"{name}: {stuck} rays at max_steps")

        print(f"\n== {k}: invalid arguments (must exit 2) ==")
        for bad in [["--block", "7x7"], ["--block", "64x32"], ["--precision", "fp16"]] + EXTRA_INVALID.get(k.split()[0], []):
            rc, out = run(prog + ["--w", "32", "--h", "32"] + bad)
            ok = rc == 2
            print(f"  {'PASS' if ok else 'FAIL'} {' '.join(bad)}: exit {rc}")
            if not ok:
                failures.append(f"{k} {' '.join(bad)}: expected exit 2, got {rc}")

    # ---- RK45 (the team's final CPU integrator) ported to the GPU: include/integrators/rk45_gpu.h ----
    print("\n== rk45: CPU build of rk45_gpu.h must be bit-identical to the CPU rk45 ==")
    rk_ref_path = os.path.join(TMP, "rk45_cpu.bin")
    rc, out = run([binpath("seq")] + size + ["--algo", "rk45", "--out", rk_ref_path])
    if rc != 0:
        sys.exit(f"seq --algo rk45 failed:\n{out}")
    rk_ref = load(os.path.join(ROOT, rk_ref_path))
    for al, strict in (("rk45g", True), ("rk45g_kahan", False)):
        out_path = os.path.join(TMP, f"seq_{al}.bin")
        rc, out = run([binpath("seq")] + size + ["--algo", al, "--out", out_path])
        if rc != 0:
            failures.append(f"seq --algo {al}: exit {rc}\n{out.strip()}")
            print(f"  FAIL seq --algo {al}: exit {rc}")
            continue
        t = load(os.path.join(ROOT, out_path))
        same = all((rk_ref[f] == t[f]).all() for f in ("status", "brightness", "steps", "evals"))
        m = tol_metrics(rk_ref, t)
        tag = ("PASS" if same else "FAIL") if strict else "INFO"
        print(f"  {tag} seq --algo {al}: bit-identical {same}, mismatch {m['mismatch']} px, RMSE {m['rmse']:.1e}")
        if strict and not same:
            failures.append(f"seq --algo {al} is not bit-identical to seq --algo rk45")

    print("\n== rk45 on the GPU: FP64 must classify every pixel like the CPU rk45 ==")
    print("   (not bit-identical: FMA contraction and CUDA math functions; FP32 is reported)")
    for k, extra in [("cuda_naive", ["--rows-per-launch", "32"]),
                     ("cuda_sched", ["--mode", "persistent", "--launch-ms", "0", "--items", "7"])]:
        for prec, al in (("fp64", "rk45"), ("fp32", "rk45"), ("fp32", "rk45_kahan")):
            name = f"{k} {prec} --algo {al}"
            out_path = os.path.join(TMP, f"{k}_{prec}_{al}.bin")
            rc, out = run([binpath(k)] + size + ["--precision", prec, "--algo", al, "--block", "8x8",
                                                 "--out", out_path] + extra)
            if rc != 0:
                failures.append(f"{name}: exit {rc}\n{out.strip()}")
                print(f"  FAIL {name}: exit {rc}")
                continue
            t = load(os.path.join(ROOT, out_path))
            m = tol_metrics(rk_ref, t)
            failed = int(np.isnan(t["h_rel"]).sum())
            ok = prec != "fp64" or (m["mismatch"] <= RK45_FP64_MAX_MISMATCH and m["rmse"] <= RK45_FP64_MAX_RMSE)
            tag = ("PASS" if ok else "FAIL") if prec == "fp64" else "INFO"
            print(f"  {tag} {name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.1e}, max err {m['max_err']:.1e}, "
                  f"failed rays {failed}, steps {m['steps']} vs CPU {int(rk_ref['steps'].sum())}")
            if not ok:
                failures.append(f"{name}: mismatch {m['mismatch']} px, RMSE {m['rmse']:.3e}")

    print()
    if failures:
        print(f"GPU TESTS FAILED ({len(failures)}):")
        for f in failures:
            print("  - " + f)
        sys.exit(1)
    print("GPU TESTS PASSED")


if __name__ == "__main__":
    main()
