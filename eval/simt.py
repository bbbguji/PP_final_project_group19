"""Estimate GPU SIMT efficiency from a per-pixel step map, for a given thread mapping.

A warp of 32 lanes runs until its slowest lane finishes, so
    SIMT efficiency = sum(steps of the 32 lanes) / (32 * max steps in the warp).
This is the "useful work / issued work" ratio for the integration loop (it ignores
divergence inside one step, which is small here).

  python eval/simt.py OUT.bin                     # 32x1, 16x2, 8x4, 4x8 warp shapes
  python eval/simt.py OUT.bin --block 8x8         # warps of an 8x8 CUDA block

Use the steps of the SAME algorithm/precision as the kernel you want to model.
Cross-check against Nsight Compute: smsp__thread_inst_executed_per_inst_executed.ratio / 32.
"""
import argparse

import numpy as np

from kbh import load


def warp_efficiency(steps, bx, by):
    """steps: (H, W).  CUDA numbers threads x-fastest inside a (bx, by) block and cuts every
    32 consecutive threads into a warp.  Out-of-image threads count as 0-step lanes that exit."""
    H, W = steps.shape
    gx, gy = -(-W // bx), -(-H // by)
    pad = np.zeros((gy * by, gx * bx), dtype=np.int64)
    pad[:H, :W] = steps
    # (gy, by, gx, bx) -> blocks, threads in x-fastest order
    blocks = pad.reshape(gy, by, gx, bx).transpose(0, 2, 1, 3).reshape(gy * gx, by * bx)
    nthr = by * bx
    assert nthr % 32 == 0, "threads per block must be a multiple of 32"
    warps = blocks.reshape(-1, 32)
    useful = warps.sum()
    issued = (32 * warps.max(axis=1)).sum()
    return useful / issued, warps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--block", help="CUDA block shape BXxBY, e.g. 8x8 (default: compare warp shapes)")
    a = ap.parse_args()
    d = load(a.file)
    s = d["steps"]
    shapes = [tuple(int(v) for v in a.block.split("x"))] if a.block else [(32, 1), (16, 2), (8, 4), (4, 8)]
    print(f"{a.file}: {d['W']}x{d['H']}, steps mean {s.mean():.1f}, max {s.max()}")
    for bx, by in shapes:
        eff, warps = warp_efficiency(s, bx, by)
        worst = warps.max(axis=1)
        print(f"  block {bx:>2d}x{by:<2d}: SIMT efficiency {100 * eff:5.1f} %   "
              f"(warps {len(warps)}, slowest warp {worst.max()} steps)")


if __name__ == "__main__":
    main()
