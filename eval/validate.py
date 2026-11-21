"""Correctness check: compare a test output with a reference output.

  python eval/validate.py REF.bin TEST.bin          bit-identical check (CPU versions).
                                                     Exit code 0 = PASS, 1 = FAIL.
  python eval/validate.py REF.bin TEST.bin --tol    tolerance report (GPU, FP32, new algorithms).
                                                     Always exit 0; read the numbers.

Typical references:
  * B0 (bin/b0_ref)                 -> must match bit for bit for every CPU program with --algo original
  * high-accuracy reference (--algo ref8) -> accuracy of a new algorithm or of FP32
"""
import argparse
import sys

import numpy as np

from kbh import load


def boundary_mask(status):
    """Pixels whose 4-neighbourhood contains both shadow and sky (the shadow edge)."""
    s = status.astype(np.int8)
    edge = np.zeros_like(s, dtype=bool)
    edge[:-1, :] |= s[:-1, :] != s[1:, :]
    edge[1:, :] |= s[1:, :] != s[:-1, :]
    edge[:, :-1] |= s[:, :-1] != s[:, 1:]
    edge[:, 1:] |= s[:, 1:] != s[:, :-1]
    return edge


def bit_identical(ref, test):
    n = ref["W"] * ref["H"]
    st = int(np.count_nonzero(ref["status"] != test["status"]))
    br = int(np.count_nonzero(ref["brightness"].view("<u8") != test["brightness"].view("<u8")))
    ok = st == 0 and br == 0
    print(f"{'PASS' if ok else 'FAIL'} bit-identical: status diff={st}, brightness bit diff={br} (of {n} px)"
          f"  [{ref['path']} vs {test['path']}]")
    if not ok:
        ys, xs = np.nonzero((ref["status"] != test["status"]) |
                            (ref["brightness"].view("<u8") != test["brightness"].view("<u8")))
        print("  first differing pixels (x, y):", list(zip(xs[:5].tolist(), ys[:5].tolist())))
    return ok


def tolerance(ref, test):
    n = ref["W"] * ref["H"]
    mism = ref["status"] != test["status"]
    edge = boundary_mask(ref["status"])
    # a mismatch "near the edge" = within 1 px of the reference shadow boundary
    near = edge.copy()
    near[1:, :] |= edge[:-1, :]; near[:-1, :] |= edge[1:, :]
    near[:, 1:] |= edge[:, :-1]; near[:, :-1] |= edge[:, 1:]
    both_sky = (ref["status"] == 1) & (test["status"] == 1)
    err = np.abs(ref["brightness"] - test["brightness"])[both_sky]
    print(f"[{test['path']}] vs reference [{ref['path']}]")
    print(f"  shadow/sky mismatch : {int(mism.sum())} px = {100.0 * mism.sum() / n:.4f} %"
          f"  (of which within 1 px of the shadow edge: {int((mism & near).sum())})")
    if err.size:
        print(f"  brightness error    : RMSE {np.sqrt(np.mean(err ** 2)):.3e}, max {err.max():.3e},"
              f" >1e-2 in {int((err > 1e-2).sum())} px")
    for d, name in ((ref, "reference"), (test, "test")):
        if d["version"] >= 2:
            m = d["steps"] > 0
            h = d["h_rel"][m]
            print(f"  {name:9s}: steps total {int(d['steps'].sum()):>12d}, evals total {int(d['evals'].sum()):>12d},"
                  f" |H|rel median {np.median(h):.1e} p99 {np.percentile(h, 99):.1e}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--tol", action="store_true", help="tolerance report instead of bit-identity")
    a = ap.parse_args()
    ref, test = load(a.ref), load(a.test)
    if (ref["W"], ref["H"]) != (test["W"], test["H"]):
        print(f"FAIL size mismatch {ref['W']}x{ref['H']} vs {test['W']}x{test['H']}")
        sys.exit(1)
    ok = tolerance(ref, test) if a.tol else bit_identical(ref, test)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
