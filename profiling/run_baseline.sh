#!/usr/bin/env bash
# Reproduce every number and figure in profiling/baseline/REPORT.md.
# Run from the repo root in Git Bash:   bash profiling/run_baseline.sh
# Needs: CPU build (mingw32-make), CUDA build (scripts\build_cuda.bat), Python with numpy+matplotlib.
# Time on the i5-12600K + RTX 4060: about 70 minutes (REPS=3).
set -euo pipefail
W=${W:-1200}; H=${H:-675}; REPS=${REPS:-3}
OUT=profiling/baseline
DATA=$OUT/data            # small text outputs (committed)
TMP=results/_baseline     # large .bin files (not committed)
mkdir -p "$OUT/fig" "$DATA" "$TMP"
PY=${PY:-python}
log() { echo; echo "=== $* ==="; }

log "1. B0 reference and B1 (${W}x${H}), bit-identity"
OMP_NUM_THREADS=16 ./bin/b0_ref.exe $W $H $TMP/b0.bin > /dev/null
./bin/seq.exe --w $W --h $H --out $TMP/b1.bin | tee $DATA/b1_result.txt
$PY eval/validate.py $TMP/b0.bin $TMP/b1.bin | tee $DATA/b0_vs_b1.txt
sha256sum $TMP/b0.bin | tee $DATA/b0_sha256.txt

log "2. Per-pixel cost: heat map, regions, histogram"
$PY eval/plots.py costmap $TMP/b1.bin $OUT/fig/costmap.png
$PY eval/plots.py regions $TMP/b1.bin $OUT/fig/regions.png
$PY - "$TMP/b1.bin" <<'EOF' | tee $DATA/cost_stats.txt
import sys; sys.path.insert(0, "eval")
import numpy as np
from kbh import load
d = load(sys.argv[1]); s = d["steps"].astype(np.int64)
tot = s.sum(); far = d["steps_far"].sum(); mid = d["steps_mid"].sum()
print(f"pixels {s.size}, total steps {tot}, mean {s.mean():.1f}, median {np.median(s):.0f}, max {s.max()}, max/mean {s.max()/s.mean():.1f}")
print(f"step share by region: >100M {100*far/tot:.1f} %, 10-100M {100*mid/tot:.1f} %, <10M {100*(tot-far-mid)/tot:.1f} %")
print(f"shadow pixels {100*(d['status']==0).mean():.1f} %")
top = np.sort(s.ravel())[::-1]
for f in (0.001, 0.01, 0.1):
    k = int(f * s.size); print(f"top {100*f:g} % of pixels carry {100*top[:k].sum()/tot:.1f} % of the steps")
row = s.sum(axis=1); print(f"row cost max/mean {row.max()/row.mean():.2f}")
EOF

log "3. Analytic shadow boundary (Bardeen)"
$PY eval/shadow_curve.py $TMP/b1.bin --plot $OUT/fig/shadow_vs_analytic.png | tee $DATA/shadow_curve.txt

log "4. Estimated SIMT efficiency of warp shapes (from the B1 step map)"
$PY eval/simt.py $TMP/b1.bin | tee $DATA/simt_estimate.txt

log "5. Function-level hotspots (gprof, 160x90, no inlining)"
mingw32-make gprof 2>&1 | tail -n +3 | tee $DATA/gprof_flat.txt

log "6. CPU scaling: B1 and Orig-OMP, ${REPS} reps"
$PY eval/bench.py --plan baseline_cpu --w $W --h $H --reps $REPS --label baseline | tee $DATA/bench_cpu.txt
CPU_DIR=$(ls -d results/baseline_cpu/*_baseline | tail -1)
cp "$CPU_DIR/summary.csv" $DATA/cpu_summary.csv; cp "$CPU_DIR/meta.json" $DATA/cpu_meta.json
$PY eval/plots.py scaling $DATA/cpu_summary.csv $OUT/fig/scaling_orig_omp.png
./bin/omp.exe --w $W --h $H --threads 16 --unit row --sched dynamic --chunk 10 --thread-csv $DATA/threads_orig_omp16.csv | tee $DATA/orig_omp16.txt
$PY eval/plots.py threads $DATA/threads_orig_omp16.csv $OUT/fig/threads_orig_omp16.png
./bin/omp.exe --w $W --h $H --threads 16 --unit row --sched static --chunk 0 --thread-csv $DATA/threads_static16.csv | tee $DATA/static16.txt
$PY eval/plots.py threads $DATA/threads_static16.csv $OUT/fig/threads_static16.png

log "7. GPU naive kernel, ${REPS} reps"
$PY eval/bench.py --plan gpu_naive --w $W --h $H --reps $REPS --label baseline --check | tee $DATA/bench_gpu.txt
GPU_DIR=$(ls -d results/gpu_naive/*_baseline | tail -1)
cp "$GPU_DIR/summary.csv" $DATA/gpu_summary.csv
./bin/cuda_naive.exe --w $W --h $H --precision fp32 --block 8x8 --rows-per-launch 32 --out $TMP/g32.bin > /dev/null
$PY - "$TMP/b1.bin" "$TMP/g32.bin" <<'EOF' | tee $DATA/fp32_stuck_rays.txt
import sys; sys.path.insert(0, "eval")
import numpy as np
from kbh import load
a, b = load(sys.argv[1]), load(sys.argv[2])
stuck = b["steps"] >= 2000000
print(f"FP32 rays that hit max_steps (2e6): {int(stuck.sum())}; FP64 max steps {a['steps'].max()}")
ys, xs = np.nonzero(stuck); print("their (x, y):", list(zip(xs.tolist(), ys.tolist()))[:20])
print(f"FP32 total steps {b['steps'].sum()} vs FP64 {a['steps'].sum()} (+{100*(b['steps'].sum()/a['steps'].sum()-1):.1f} %)")
EOF
$PY eval/simt.py $TMP/g32.bin --block 8x8 | tee -a $DATA/fp32_stuck_rays.txt

log "8. Accuracy of the original integrator vs reference (400x225)"
for algo in original ref2 ref4 ref8; do
  ./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --sched dynamic --chunk 1 --algo $algo --out $TMP/acc_$algo.bin
done | tee $DATA/accuracy_runs.txt
{ echo "--- ref4 vs ref8 (convergence of the reference)"; $PY eval/validate.py $TMP/acc_ref8.bin $TMP/acc_ref4.bin --tol
  echo "--- original vs ref8 (error of the original algorithm)"; $PY eval/validate.py $TMP/acc_ref8.bin $TMP/acc_original.bin --tol
  echo "--- ref8 vs analytic boundary"; $PY eval/shadow_curve.py $TMP/acc_ref8.bin
  echo "--- original vs analytic boundary"; $PY eval/shadow_curve.py $TMP/acc_original.bin; } | tee $DATA/accuracy.txt

log "done: see $OUT/ (figures in fig/, raw numbers in data/)"
