"""Figures for the report / slides.  All figures share one style (eval/plots.py STYLE).

  python eval/plots.py costmap  OUT.bin   fig.png      per-pixel cost heat map (log scale)
  python eval/plots.py regions  OUT.bin   fig.png      where the steps go + steps-per-pixel histogram
  python eval/plots.py scaling  summary.csv fig.png    speedup vs threads (from eval/bench.py)
  python eval/plots.py threads  threads.csv fig.png    per-thread busy time (from omp --thread-csv)
       [--e-cores 12-15]   logical CPUs that are E-cores (i5-12600K: 12-15)
"""
import argparse
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from kbh import load  # noqa: E402

# ---- style: validated reference palette (light mode) --------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def costmap(binfile, out):
    d = load(binfile)
    s = d["steps"]
    fig, ax = plt.subplots(figsize=(8, 8 * d["H"] / d["W"] + 0.8))
    ax.grid(False)
    im = ax.imshow(np.maximum(s, 1), norm=LogNorm(vmin=max(1, s[s > 0].min()), vmax=s.max()),
                   cmap=SEQ, origin="lower", interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("integration steps per pixel (log)")
    cb.outline.set_visible(False)
    ax.set_title(f"Per-pixel cost: photon ring and polar column dominate (max/mean = {s.max() / s.mean():.0f}x)",
                 fontsize=10)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def regions(binfile, out):
    d = load(binfile)
    s, far, mid = d["steps"], d["steps_far"], d["steps_mid"]
    tot = s.sum()
    parts = [("r - r+ > 100 M (almost flat)", far.sum()), ("10-100 M", mid.sum()),
             ("< 10 M (strong field)", tot - far.sum() - mid.sum())]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), gridspec_kw={"height_ratios": [1, 3]})
    left = 0
    for i, (name, v) in enumerate(parts):
        a1.barh(0, v / tot * 100, left=left, color=SERIES[i], height=0.6, edgecolor=SURFACE, linewidth=2)
        a1.text(left + v / tot * 50, 0, f"{name}\n{100 * v / tot:.0f} %", ha="center", va="center",
                color="#ffffff" if i != 3 else INK, fontsize=9)
        left += v / tot * 100
    a1.set_xlim(0, 100); a1.set_yticks([]); a1.grid(False); a1.set_xlabel("share of all steps [%]")
    a1.set_title("Where the integration steps go (by distance from the horizon)")
    bins = np.logspace(np.log10(max(1, s[s > 0].min())), np.log10(s.max() + 1), 60)
    a2.hist(s[s > 0].ravel(), bins=bins, color=SERIES[0])
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.axvline(s.mean(), color=INK2, lw=1, ls="--")
    a2.text(s.mean() * 1.1, a2.get_ylim()[1] * 0.3, f"mean {s.mean():.0f}", color=INK2, fontsize=9)
    a2.set_xlabel("steps per pixel"); a2.set_ylabel("pixels")
    a2.set_title(f"Steps per pixel: mean {s.mean():.0f}, max {s.max()}")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def scaling(summary_csv, out):
    rows = list(csv.DictReader(open(summary_csv)))
    groups = {}
    for r in rows:
        if r.get("prog") != "omp" or not r.get("speedup"):
            continue
        key = r.get("label") or f"{r['unit']} {r['sched']},{r['chunk']}"
        groups.setdefault(key, []).append((int(r["threads"]), float(r["speedup"])))
    if not groups:
        sys.exit("no OpenMP rows with a speedup in this summary.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    tmax = max(t for g in groups.values() for t, _ in g)
    ax.plot([1, tmax], [1, tmax], color=MUTED, lw=1, ls="--")
    ax.text(tmax * 0.98, tmax * 0.98, "ideal (1 per thread)", color=MUTED, ha="right", va="bottom", fontsize=9)
    for i, (k, pts) in enumerate(groups.items()):
        pts.sort()
        t, sp = zip(*pts)
        ax.plot(t, sp, marker="o", ms=5, color=SERIES[i % len(SERIES)], label=k)
        ax.annotate(f"{sp[-1]:.1f}x", (t[-1], sp[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=9)
    ax.axvspan(12, tmax + 0.5, color=GRID, alpha=0.5, lw=0)
    ax.text(12.2, 0.6, "E-cores", color=INK2, fontsize=9)
    ax.set_xlabel("OpenMP threads"); ax.set_ylabel("speedup vs B1 (sequential)")
    ax.set_xlim(0.5, tmax + 0.5); ax.set_ylim(0, tmax + 0.5)
    ax.set_title("Speedup vs threads")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def threads(thread_csv, out, e_cores):
    rows = list(csv.DictReader(open(thread_csv)))
    lo, hi = (int(v) for v in e_cores.split("-"))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(rows) + 1.4))
    span = max(float(r["last"]) for r in rows)
    for r in rows:
        i = int(r["thread"])
        is_e = lo <= int(r["cpu_first"]) <= hi
        ax.barh(i, float(r["busy"]), color=SERIES[1] if is_e else SERIES[0], height=0.7)
    ax.axvline(span, color=INK2, lw=1, ls="--")
    ax.text(span, -0.9, "makespan ", color=INK2, fontsize=9, ha="right", va="bottom")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"T{int(r['thread'])}" for r in rows], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("busy time [s]")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="started on a P-core"),
                       Patch(color=SERIES[1], label="started on an E-core")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12 - 2.0 / (len(rows) + 6)), ncol=2)
    ax.set_title("Per-thread busy time (gap to the dashed line = idle)")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["costmap", "regions", "scaling", "threads"])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--e-cores", default="12-15")
    a = ap.parse_args()
    if a.kind == "costmap":
        costmap(a.input, a.output)
    elif a.kind == "regions":
        regions(a.input, a.output)
    elif a.kind == "scaling":
        scaling(a.input, a.output)
    else:
        threads(a.input, a.output, a.e_cores)


if __name__ == "__main__":
    main()
