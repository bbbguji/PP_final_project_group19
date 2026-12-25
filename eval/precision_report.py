"""Accuracy of several results against a reference, split by distance to the shadow edge.

  python eval/precision_report.py REF.bin LABEL=TEST.bin [LABEL=TEST.bin ...] [--edge 3] [--csv out.csv]

Near the shadow edge (the photon ring) a ray circles the black hole many times before it
leaves, and its final direction depends extremely strongly on its starting direction: any
tiny difference (step size, precision) is amplified.  A single RMSE mixes this thin ring
with the rest of the image, so the brightness error is reported separately for

  ring : sky pixels within --edge pixels (Chebyshev distance) of a shadow/sky boundary of REF
  rest : all other sky pixels

Columns: shadow/sky mismatch, rays at max_steps, brightness RMSE (all / rest / ring),
pixels with error > 1 % (all / of which in the ring), |H|rel median, total steps.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kbh import load  # noqa: E402

MAX_STEPS = 2000000


def edge_band(status, k):
    """Pixels within k pixels (Chebyshev) of a shadow/sky boundary."""
    s = status.astype(np.int8)
    b = np.zeros(s.shape, bool)
    b[:, 1:] |= s[:, 1:] != s[:, :-1]
    b[:, :-1] |= s[:, 1:] != s[:, :-1]
    b[1:, :] |= s[1:, :] != s[:-1, :]
    b[:-1, :] |= s[1:, :] != s[:-1, :]
    for _ in range(k):                      # grow by one pixel in all 8 directions
        g = b.copy()
        g[1:, :] |= b[:-1, :]; g[:-1, :] |= b[1:, :]
        g[:, 1:] |= b[:, :-1]; g[:, :-1] |= b[:, 1:]
        g[1:, 1:] |= b[:-1, :-1]; g[:-1, :-1] |= b[1:, 1:]
        g[1:, :-1] |= b[:-1, 1:]; g[:-1, 1:] |= b[1:, :-1]
        b = g
    return b


def rmse(e, m):
    return float(np.sqrt((e[m] ** 2).mean())) if m.any() else 0.0


def report(ref, test, ring):
    sky = (ref["status"] == 1) & (test["status"] == 1)
    e = np.abs(test["brightness"] - ref["brightness"])
    big = sky & (e > 1e-2)
    out = dict(mismatch=int((ref["status"] != test["status"]).sum()),
               at_max_steps=int((test["steps"] >= MAX_STEPS).sum()),
               rmse_all=rmse(e, sky), rmse_rest=rmse(e, sky & ~ring), rmse_ring=rmse(e, sky & ring),
               px_over_1pct=int(big.sum()), px_over_1pct_in_ring=int((big & ring).sum()),
               steps=int(test["steps"].sum()))
    if "h_rel" in test:
        out["h_rel_median"] = float(np.median(test["h_rel"][test["status"] == 1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("tests", nargs="+", help="LABEL=path.bin")
    ap.add_argument("--edge", type=int, default=3, help="width of the ring around the shadow edge, pixels")
    ap.add_argument("--csv", help="also write the table as CSV")
    a = ap.parse_args()
    ref = load(a.ref)
    ring = edge_band(ref["status"], a.edge)
    sky = ref["status"] == 1
    print(f"reference {a.ref}: {ref['W']}x{ref['H']}, sky {int(sky.sum())} px, "
          f"of which within {a.edge} px of the shadow edge (ring) {int((sky & ring).sum())} px "
          f"({100 * (sky & ring).sum() / sky.sum():.2f} %)")
    rows = []
    hdr = f"{'label':22s} {'mismatch':>8s} {'maxstep':>7s} {'RMSE all':>9s} {'RMSE rest':>9s} {'RMSE ring':>9s} {'>1% px':>7s} {'(ring)':>6s} {'|H| med':>8s} {'steps':>12s}"
    print(hdr)
    for t in a.tests:
        label, path = t.split("=", 1)
        r = report(ref, load(path), ring)
        r = dict(label=label, **r)
        rows.append(r)
        print(f"{label:22s} {r['mismatch']:8d} {r['at_max_steps']:7d} {r['rmse_all']:9.2e} {r['rmse_rest']:9.2e} "
              f"{r['rmse_ring']:9.2e} {r['px_over_1pct']:7d} {r['px_over_1pct_in_ring']:6d} "
              f"{r.get('h_rel_median', float('nan')):8.1e} {r['steps']:12d}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
