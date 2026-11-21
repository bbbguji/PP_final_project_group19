"""Compare two KBH1 outputs and (optionally) draw the per-pixel cost map.

usage:
  python tools/validate.py REF.bin TEST.bin            # exit 0 iff bit-identical
  python tools/validate.py REF.bin TEST.bin --tol      # tolerance report (GPU / FP32)
  python tools/validate.py TEST.bin --costmap out.png  # step-count heat map + stats
"""
import argparse
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"KBH1":
            sys.exit(f"{path}: not a KBH1 file")
        W, H, has_stats = np.frombuffer(f.read(12), dtype="<i4")
        n = int(W) * int(H)
        d = {"W": int(W), "H": int(H)}
        d["status"] = np.frombuffer(f.read(n), dtype="i1").reshape(H, W)
        d["brightness"] = np.frombuffer(f.read(8 * n), dtype="<f8").reshape(H, W)
        if has_stats:
            d["steps"] = np.frombuffer(f.read(4 * n), dtype="<i4").reshape(H, W)
            d["h_rel"] = np.frombuffer(f.read(8 * n), dtype="<f8").reshape(H, W)
    return d


def compare(ref, test, tol):
    if (ref["W"], ref["H"]) != (test["W"], test["H"]):
        print(f"FAIL size mismatch {ref['W']}x{ref['H']} vs {test['W']}x{test['H']}")
        return False
    n = ref["W"] * ref["H"]
    st_diff = int(np.count_nonzero(ref["status"] != test["status"]))
    br_bits = int(np.count_nonzero(ref["brightness"].view("<u8") != test["brightness"].view("<u8")))
    if not tol:
        ok = st_diff == 0 and br_bits == 0
        print(f"{'PASS' if ok else 'FAIL'} bit-identical: status diff={st_diff}, brightness bit diff={br_bits} (of {n})")
        return ok
    err = np.abs(ref["brightness"] - test["brightness"])
    both_sky = (ref["status"] == 1) & (test["status"] == 1)
    rmse = float(np.sqrt(np.mean(err[both_sky] ** 2))) if both_sky.any() else 0.0
    print(f"shadow/sky mismatch : {st_diff} px ({100.0 * st_diff / n:.4f} %)")
    print(f"brightness RMSE     : {rmse:.3e} (sky pixels in both)")
    print(f"brightness max err  : {float(err[both_sky].max()) if both_sky.any() else 0.0:.3e}")
    if "h_rel" in test:
        h = test["h_rel"][test["steps"] > 0]
        print(f"|H| rel (test)      : median {np.median(h):.2e}, p99 {np.percentile(h, 99):.2e}, max {h.max():.2e}")
    return True


def costmap(d, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    s = d["steps"]
    print(f"steps: mean {s.mean():.1f}, max {s.max()}, max/mean {s.max() / s.mean():.1f}, total {s.sum()}")
    row = s.sum(axis=1)
    print(f"row cost: max/mean {row.max() / row.mean():.2f}")
    fig, ax = plt.subplots(figsize=(8, 8 * d["H"] / d["W"] + 0.6))
    im = ax.imshow(np.maximum(s, 1), norm=LogNorm(), cmap="inferno", origin="lower")
    fig.colorbar(im, ax=ax, label="RK4 steps per pixel (log)")
    ax.set_title(f"Per-pixel cost, {d['W']}x{d['H']}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tol", action="store_true", help="tolerance report instead of bit-identity")
    ap.add_argument("--costmap", metavar="PNG", help="draw step-count heat map of the last file")
    a = ap.parse_args()
    ok = True
    if len(a.files) >= 2:
        ok = compare(load(a.files[0]), load(a.files[1]), a.tol)
    if a.costmap:
        d = load(a.files[-1])
        if "steps" not in d:
            sys.exit("file has no per-pixel stats")
        costmap(d, a.costmap)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
