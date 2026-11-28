#!/usr/bin/env bash
# GPU study: precision (FP64 / FP32 / mixed) and image size.  Reproduces profiling/gpu_precision/.
# Run from the repo root in Git Bash:   bash scripts/run_gpu_study.sh
# Needs: CPU build (mingw32-make), CUDA build (scripts\build_cuda.bat), Python with numpy+matplotlib,
#        High performance power plan, committed code (git_dirty = false),
#        and the TDR delay raised to 600 s for the --rows-per-launch 0 runs (docs/roles/gpu.md).
# Time on the i5-12600K + RTX 4060: about 4 hours, mostly B1 at the large sizes.
#   STEPS="1 2 3" selects steps (default all).
set -euo pipefail
PY=${PY:-python}
OUT=profiling/gpu_precision
D=$OUT/data
REF=results/_ref                      # ref8 reference images (large, not committed)
SIZES=${SIZES:-"400x225 800x450 1200x675 1920x1080 3840x2160"}
STEPS=${STEPS:-"0 1 2 3"}
mkdir -p "$D" "$OUT/fig" "$REF"
log() { echo; echo "=== $(date +%H:%M:%S) $* ==="; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
latest() { ls -d results/$1/*_$2 | tail -1; }

if want 0; then
  log "0. correctness of every GPU variant (mingw32-make gpu-test)"
  $PY eval/test_gpu.py | tee $D/gpu_test.txt
fi

if want 1; then
  log "1. ref8 reference images (GPU FP64, RK4 with 1/8 step)"
  for s in $SIZES; do W=${s%x*}; H=${s#*x}
    f=$REF/ref8_${s}.bin
    if [ -f "$f" ]; then echo "$f exists"; continue; fi
    rows=$(( 4800 / W )); [ $rows -lt 1 ] && rows=1     # ref8 is 8x slower per step: 1/8 of the usual band
    ./bin/cuda_naive.exe --w $W --h $H --precision fp64 --algo ref8 --block 8x8 --rows-per-launch $rows --out $f
  done | tee -a $D/ref8_runs.txt
fi

if want 2; then
  log "2. precision study at 1200x675: time (bench.py, 5 reps) and accuracy vs ref8"
  $PY eval/bench.py --plan gpu_precision --w 1200 --h 675 --reps 5 --seq-reps 3 --label study --check --save-bin \
    | tee $D/precision_bench.txt
  P=$(latest gpu_precision study)
  $PY eval/precision_report.py $REF/ref8_1200x675.bin \
    "FP64=$P/cmd00.bin" "FP32=$P/cmd01.bin" "FP32+mix_pos=$P/cmd02.bin" "FP32+mix_all=$P/cmd03.bin" \
    "FP32+kahan=$P/cmd04.bin" --csv $D/precision_accuracy_1200x675.csv | tee $D/precision_accuracy_1200x675.txt
fi

if want 3; then
  log "3. image sizes: B1, Orig-OMP 16 threads, GPU FP64 / FP32+mix_all / FP32+kahan, bands vs one launch"
  for s in $SIZES; do W=${s%x*}; H=${s#*x}
    if [ $W -ge 3840 ]; then extra="--reps 3 --seq-reps 1 --seq-warmup 0"     # B1 alone takes ~35 min here
    elif [ $W -ge 1920 ]; then extra="--reps 3 --seq-reps 3"
    else extra="--reps 5 --seq-reps 3"; fi
    $PY eval/bench.py --plan gpu_sizes --w $W --h $H $extra --label $s --check --save-bin | tee $D/sizes_bench_$s.txt
    P=$(latest gpu_sizes $s)
    $PY eval/precision_report.py $REF/ref8_${s}.bin "OMP16=$P/cmd00.bin" \
      "FP64_bands=$P/cmd01.bin" "FP64_one=$P/cmd02.bin" "mix_all_bands=$P/cmd03.bin" "mix_all_one=$P/cmd04.bin" \
      "kahan_bands=$P/cmd05.bin" "kahan_one=$P/cmd06.bin" --csv $D/sizes_accuracy_$s.csv | tee $D/sizes_accuracy_$s.txt
    rm -f $P/*.bin                     # ~2 GB at 3840x2160; the numbers are kept in the CSVs
  done
fi

log "done: numbers in $D/, timing tables in results/gpu_precision/ and results/gpu_sizes/"
