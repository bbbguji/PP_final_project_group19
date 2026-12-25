"""Figures for the report / slides.  All figures share one style (eval/plots.py STYLE).

  python eval/plots.py costmap  OUT.bin   fig.png      per-pixel cost heat map (log scale)
  python eval/plots.py regions  OUT.bin   fig.png      where the steps go + steps-per-pixel histogram
  python eval/plots.py scaling  summary.csv fig.png    speedup vs threads (from eval/bench.py)
  python eval/plots.py threads  threads.csv fig.png    per-thread busy time (from omp --thread-csv)
       [--e-cores 12-15]   logical CPUs that are E-cores (i5-12600K: 12-15)
  python eval/plots.py peak     DATA_DIR    fig.png    peak GFLOPS, CPU vs GPU, FP64 vs FP32
                                                       (RESULT lines of bin/flops_gpu, bin/flops_cpu)
  python eval/plots.py pipes    ncu_summary.csv fig.png  Nsight pipe utilization, FP64 vs FP32 kernel
  python eval/plots.py precision RESULT_DIR fig.png --acc accuracy.csv
                                                       time and error vs ref8 of each GPU precision
                                                       (RESULT_DIR = results/gpu_precision/<run>/)
  python eval/plots.py sizes    results/gpu_sizes fig.png   speedup vs image size (latest run per size)
"""
import argparse
import csv
import glob
import os
import re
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


def _results(data_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        for line in open(f, encoding="utf-8"):
            if line.startswith("RESULT"):
                rows.append(dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv))
    return rows


def peak(data_dir, out):
    """Measured peak GFLOPS (log scale): GPU, CPU with AVX2 FMA, CPU scalar like our code."""
    r = _results(data_dir)
    def g(prog, prec, **kw):
        for x in r:
            if x["prog"] == prog and x.get("precision") == prec and all(x.get(k) == v for k, v in kw.items()):
                return float(x["gflops"])
        sys.exit(f"missing {prog} {prec} {kw} in {data_dir}")
    groups = [("GPU  RTX 4060", g("flops_gpu", "fp64"), g("flops_gpu", "fp32")),
              ("CPU  16 threads, AVX2 FMA\n(hardware peak)",
               g("flops_cpu", "fp64", mode="avx2_fma", threads="16"), g("flops_cpu", "fp32", mode="avx2_fma", threads="16")),
              ("CPU  16 threads, scalar\n(what our code can use)",
               g("flops_cpu", "fp64", mode="scalar", threads="16"), g("flops_cpu", "fp32", mode="scalar", threads="16"))]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    hgt = 0.36
    for i, (name, f64, f32) in enumerate(groups):
        for off, val, col, lab in ((-hgt / 2 - 0.01, f64, SERIES[0], "FP64"), (hgt / 2 + 0.01, f32, SERIES[1], "FP32")):
            ax.barh(i + off, val, height=hgt, color=col, label=lab if i == 0 else None)
            ax.text(val * 1.08, i + off, f"{val:,.0f}", va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([n for n, _, _ in groups])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(30, 60000)
    ax.set_xlabel("measured GFLOPS (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=2)
    ratio = groups[0][2] / groups[0][1]
    ax.set_axisbelow(True)
    ax.set_title(f"RTX 4060: FP64 is {ratio:.0f}x slower than FP32,\nand lower than the CPU's own FP64 peak")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def pipes(summary_csv, out):
    """Pipe utilization of the naive kernel (same rows, FP64 vs FP32) from ncu_summary.csv."""
    rows = {(r["precision"], r["rows"]): r for r in csv.DictReader(open(summary_csv))}
    sel = [("FP64 kernel", rows[("fp64", "320-351")]), ("FP32 kernel", rows[("fp32", "320-351")])]
    units = [("FP64 unit", "fp64_pipe_pct"), ("FP32 unit (FMA)", "fma_pipe_pct"), ("sin/cos/sqrt unit (XU)", "xu_pipe_pct")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, (name, r) in zip(axes, sel):
        vals = [float(r[k] or 0) for _, k in units]
        top = int(np.argmax(vals))
        ax.set_axisbelow(True)
        for j, v in enumerate(vals):
            ax.barh(j, v, height=0.55, color=SERIES[0] if j == top else GRID)
            ax.text(v + 2, j, f"{v:.1f} %", va="center", color=INK if j == top else INK2, fontsize=9)
        ax.set_xlim(0, 110)
        ax.set_xlabel("utilization (% of peak)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{name}: {float(r['kernel_time_s']) * 1000:.0f} ms")
    axes[0].set_yticks(range(len(units)))
    axes[0].set_yticklabels([u for u, _ in units])
    axes[0].invert_yaxis()
    fig.suptitle("Same 32 rows (320-351), Nsight Compute: the FP64 kernel is limited by the FP64 unit",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def _summary(result_dir):
    return list(csv.DictReader(open(os.path.join(result_dir, "summary.csv"))))


def _variant(row):
    """Short name of a bench.py command, e.g. 'FP32 + kahan' or 'Orig-OMP 16'."""
    if row["prog"] == "omp":
        return f"Orig-OMP {row['threads']}"
    if row["prog"] == "seq":
        return "B1"
    name = row["precision"].upper()
    if row.get("algo", "original") != "original":
        name += " + " + row["algo"]
    return name


def precision(result_dir, out, acc_csv):
    """Two panels: GPU time per precision variant, and brightness error vs ref8 (rest / ring)."""
    rows = _summary(result_dir)
    acc = list(csv.DictReader(open(acc_csv)))
    if len(acc) != len(rows):
        sys.exit("accuracy CSV and summary.csv have a different number of variants")
    names = [_variant(r) for r in rows]
    t = [float(r["time_median"]) for r in rows]
    sp = [float(r["speedup"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    y = np.arange(len(rows))
    a1.barh(y, t, height=0.6, color=SERIES[0])
    for i, (v, x) in enumerate(zip(t, sp)):
        a1.text(v * 1.08, i, f"{v:.2f} s  ({x:.0f}x B1)", va="center", color=INK2, fontsize=9)
    a1.set_xscale("log"); a1.set_xlim(0.5, 200)
    a1.set_xlabel("GPU time, 1200x675 (s, log scale)")
    a1.set_yticks(y); a1.set_yticklabels(names); a1.invert_yaxis()
    a1.grid(axis="y", visible=False); a1.set_axisbelow(True)
    a1.set_title("Time")
    hgt = 0.36
    rest = [float(r["rmse_rest"]) for r in acc]
    ring = [float(r["rmse_ring"]) for r in acc]
    a2.barh(y - hgt / 2 - 0.01, rest, height=hgt, color=SERIES[0], label="rest of the image")
    a2.barh(y + hgt / 2 + 0.01, ring, height=hgt, color=SERIES[1], label="ring (<= 3 px from the shadow edge)")
    for i, r in enumerate(acc):
        if int(r["mismatch"]):
            a2.text(ring[i] * 1.3, i + hgt / 2, f"+ {r['mismatch']} px wrong shadow", va="center", color=INK,
                    fontsize=8)
    a2.set_xscale("log"); a2.set_xlim(1e-6, 0.3)
    a2.set_xlabel("brightness RMSE vs ref8 (log scale)")
    a2.grid(axis="y", visible=False); a2.set_axisbelow(True)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    a2.set_title("Error")
    fig.tight_layout(); fig.savefig(out, dpi=160); print(f"wrote {out}")


def sizes(root, out):
    """Speedup vs B1 and GPU-vs-best-CPU ratio against image size (latest run per size)."""
    runs = {}
    found = []
    for d in glob.glob(os.path.join(root, "*_*x*")):
        # <date>_<W>x<H>, or <date>_<W>x<H>_<n> when bench.py started two runs in the same minute
        m = re.search(r"^(.*)_(\d+x\d+)(?:_(\d+))?$", os.path.basename(d))
        if m:
            found.append(((m.group(1), int(m.group(3) or 1)), m.group(2), d))
    for _, size, d in sorted(found):
        runs[size] = d                           # sorted by date and counter, so the latest wins
    sizes_ = sorted(runs, key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1]))
    mpix = [int(s.split("x")[0]) * int(s.split("x")[1]) / 1e6 for s in sizes_]
    series = {}
    for s in sizes_:
        for r in _summary(runs[s]):
            name = _variant(r)
            if r["prog"] == "cuda_naive":
                name += ", one launch" if r["launches"] == "1" else ", bands"
            series.setdefault(name, {})[s] = (float(r["time_median"]), float(r["speedup"]))
    keep = [n for n in series if "mix_all" not in n]           # mix_all ~ kahan; kept in the CSVs
    cpu = next(n for n in series if n.startswith("Orig-OMP"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.4))
    styles = {cpu: (MUTED, "-")}
    k = 0
    for n in keep:
        if n == cpu:
            continue
        styles[n] = (SERIES[k // 2], "-" if n.endswith("bands") else "--")
        k += 1
    for n in keep:
        col, ls = styles[n]
        xs = [m for m, s in zip(mpix, sizes_) if s in series[n]]
        a1.plot(xs, [series[n][s][1] for s in sizes_ if s in series[n]], ls, color=col, marker="o", ms=4, label=n)
        if n != cpu:
            a2.plot(xs, [series[cpu][s][0] / series[n][s][0] for s in sizes_ if s in series[n]], ls, color=col,
                    marker="o", ms=4, label=n)
    for ax in (a1, a2):
        ax.set_xscale("log"); ax.set_xlabel("image size (megapixels, log scale)")
        ax.set_xticks(mpix); ax.set_xticklabels([s.replace("x", "\u00d7") for s in sizes_], rotation=30, fontsize=8)
        ax.minorticks_off()
    a1.set_yscale("log"); a1.set_ylabel("speedup vs B1 (log)")
    a1.set_title("Speedup over the sequential B1")
    a2.set_yscale("log"); a2.set_ylabel("x faster than Orig-OMP 16 threads (log)")
    a2.axhline(1, color=AXIS, lw=1)
    a2.set_title("GPU vs the best CPU version")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out, dpi=160); print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["costmap", "regions", "scaling", "threads", "peak", "pipes", "precision",
                                     "sizes"])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--e-cores", default="12-15")
    ap.add_argument("--acc", help="precision: accuracy CSV from eval/precision_report.py")
    a = ap.parse_args()
    if a.kind == "costmap":
        costmap(a.input, a.output)
    elif a.kind == "regions":
        regions(a.input, a.output)
    elif a.kind == "scaling":
        scaling(a.input, a.output)
    elif a.kind == "peak":
        peak(a.input, a.output)
    elif a.kind == "pipes":
        pipes(a.input, a.output)
    elif a.kind == "precision":
        precision(a.input, a.output, a.acc)
    elif a.kind == "sizes":
        sizes(a.input, a.output)
    else:
        threads(a.input, a.output, a.e_cores)


if __name__ == "__main__":
    main()
