#!/usr/bin/env bash
# Reproduce every number and figure in profiling/baseline/.
# Run from the repo root in Git Bash:   bash scripts/run_baseline.sh
# Needs: CPU build (mingw32-make), CUDA build (scripts\build_cuda.bat), Python with numpy+matplotlib.
# Optional: Nsight Compute (set NCU=path/to/ncu.bat); the GPU counter step is skipped without it.
# Time on the i5-12600K + RTX 4060: about 70 minutes (REPS=3). Use the High performance power plan.
set -euo pipefail
W=${W:-1200}; H=${H:-675}; REPS=${REPS:-3}
OUT=profiling/baseline
D=$OUT/data                 # small text outputs (committed), one sub-folder per topic
TMP=results/_baseline       # large .bin files (not committed)
mkdir -p "$OUT/fig" "$D"/{correctness,cost,cpu,gpu/raw,accuracy} "$TMP"
PY=${PY:-python}
log() { echo; echo "=== $* ==="; }

log "1. Correctness: B0 (original) vs B1 (our sequential), ${W}x${H}"
OMP_NUM_THREADS=16 ./bin/b0_ref.exe $W $H $TMP/b0.bin > /dev/null
./bin/seq.exe --w $W --h $H --out $TMP/b1.bin | tee $D/cpu/b1_seq_run.txt
$PY eval/validate.py $TMP/b0.bin $TMP/b1.bin | tee $D/correctness/b0_vs_b1_bitcheck.txt
sha256sum $TMP/b0.bin | tee $D/correctness/b0_sha256.txt

log "2. Cost: per-pixel cost and function hotspots"
$PY eval/plots.py costmap $TMP/b1.bin $OUT/fig/costmap.png
$PY eval/plots.py regions $TMP/b1.bin $OUT/fig/regions.png
$PY - "$TMP/b1.bin" <<'EOF' | tee $D/cost/pixel_cost_summary.txt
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
mingw32-make gprof 2>&1 | tail -n +3 | tee $D/cost/gprof_hotspots.txt

log "3. CPU: B1 and Orig-OMP scaling (${REPS} reps) -> results/baseline_cpu/"
$PY eval/bench.py --plan baseline_cpu --w $W --h $H --reps $REPS --label baseline
CPU_DIR=$(ls -d results/baseline_cpu/*_baseline | tail -1)
$PY eval/plots.py scaling "$CPU_DIR/summary.csv" $OUT/fig/scaling_orig_omp.png
./bin/omp.exe --w $W --h $H --threads 16 --unit row --sched dynamic --chunk 10 --thread-csv $D/cpu/per_thread_orig_omp_16t.csv | tee $D/cpu/orig_omp_16t_run.txt
$PY eval/plots.py threads $D/cpu/per_thread_orig_omp_16t.csv $OUT/fig/threads_orig_omp16.png
./bin/omp.exe --w $W --h $H --threads 16 --unit row --sched static --chunk 0 --thread-csv $D/cpu/per_thread_static_16t.csv | tee $D/cpu/static_16t_run.txt
$PY eval/plots.py threads $D/cpu/per_thread_static_16t.csv $OUT/fig/threads_static16.png

log "4. GPU: naive kernel (${REPS} reps, validated against B1) -> results/gpu_naive/"
$PY eval/bench.py --plan gpu_naive --w $W --h $H --reps $REPS --label baseline --check | tee $D/gpu/naive_timing_and_validation.txt
$PY eval/simt.py $TMP/b1.bin | tee $D/gpu/simt_estimate_fp64.txt
./bin/cuda_naive.exe --w $W --h $H --precision fp32 --block 8x8 --rows-per-launch 32 --out $TMP/g32.bin > /dev/null
$PY - "$TMP/b1.bin" "$TMP/g32.bin" <<'EOF' | tee $D/gpu/fp32_stuck_rays.txt
import sys; sys.path.insert(0, "eval")
import numpy as np
from kbh import load
a, b = load(sys.argv[1]), load(sys.argv[2])
stuck = b["steps"] >= 2000000
print(f"FP32 rays that hit max_steps (2e6): {int(stuck.sum())}; FP64 max steps {a['steps'].max()}")
ys, xs = np.nonzero(stuck); print("their (x, y):", list(zip(xs.tolist(), ys.tolist())))
print(f"FP32 total steps {b['steps'].sum()} vs FP64 {a['steps'].sum()} (+{100*(b['steps'].sum()/a['steps'].sum()-1):.1f} %)")
EOF
$PY eval/simt.py $TMP/g32.bin --block 8x8 | tee -a $D/gpu/fp32_stuck_rays.txt

if [ -n "${NCU:-}" ]; then
  log "4b. GPU hardware counters (Nsight Compute): launch 1 = rows 0-31, launch 11 = rows 320-351"
  METRICS=smsp__thread_inst_executed_per_inst_executed.ratio,sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_fp64.sum,smsp__inst_executed.sum
  for p in fp64 fp32; do
    for pair in "1 rows000-031" "11 rows320-351"; do set -- $pair
      "$NCU" --launch-skip $1 --launch-count 1 --kernel-name regex:trace_kernel \
        --section SpeedOfLight --section Occupancy --section LaunchStats --metrics $METRICS \
        ./bin/cuda_naive.exe --w $W --h $H --precision $p --block 8x8 --rows-per-launch 32 > $D/gpu/raw/ncu_${p}_$2.txt 2>&1
    done
  done
  echo "Nsight outputs in $D/gpu/raw/ -- update $D/gpu/ncu_summary.csv by hand"
fi

log "5. Accuracy: original RK4 vs reference (RK4 with 1/8 step), 400x225"
for algo in original ref2 ref4 ref8; do
  ./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --sched dynamic --chunk 1 --algo $algo --out $TMP/acc_$algo.bin
done | tee $D/accuracy/runs.txt
{ echo "--- ref4 vs ref8 (convergence of the reference)"; $PY eval/validate.py $TMP/acc_ref8.bin $TMP/acc_ref4.bin --tol
  echo "--- original vs ref8 (error of the original algorithm)"; $PY eval/validate.py $TMP/acc_ref8.bin $TMP/acc_original.bin --tol
  echo "--- ref8 vs analytic boundary"; $PY eval/shadow_curve.py $TMP/acc_ref8.bin
  echo "--- original vs analytic boundary"; $PY eval/shadow_curve.py $TMP/acc_original.bin; } | tee $D/accuracy/original_vs_ref8.txt
$PY eval/shadow_curve.py $TMP/b1.bin --plot $OUT/fig/shadow_vs_analytic.png | tee $D/accuracy/shadow_vs_analytic_1200.txt

log "done: figures in $OUT/fig/, numbers in $D/, timing tables in results/"
