# Kerr 黑洞光線追蹤平行化（PP-f26 第 19 組）

以 [andrealatella/Kerr-BH-RayTracing](https://github.com/andrealatella/Kerr-BH-RayTracing) 為起點，研究 CPU（OpenMP）與 GPU（CUDA）上的負載平衡、SIMT 分歧與浮點精度。

## 目錄

| 路徑 | 內容 |
| --- | --- |
| `baseline/RTKerrBH.cpp` | 原始程式（不修改） |
| `baseline/RTKerrBH_ref.cpp` | B0：原始程式，只改成 W/H 由參數給、輸出二進位檔 |
| `include/kerr.h` | 共用積分器（`template<typename Real>`，CPU/GPU 共用）。Original 路徑**不可改動運算式**，否則會失去和 B0 的 bit-identity |
| `include/common.h` | 參數解析、計時、KBH1 輸出格式 |
| `src/seq.cpp` | B1：循序 baseline（所有平行加速比的分母） |
| `src/omp.cpp` | OpenMP：`--unit row/pixel/tile` × `--sched static/dynamic/guided` × `--chunk`，輸出每執行緒統計 |
| `tools/validate.py` | 比對兩個輸出（bit-identical 或 `--tol`）、畫成本熱圖 |
| `scripts/bench.py` | 跑實驗矩陣、重複 N 次取中位數、輸出 CSV |

## 建置與驗證（Windows：MSYS2 g++）

```sh
mingw32-make                       # 產生 bin/b0_ref.exe bin/seq.exe bin/omp.exe
OMP_NUM_THREADS=16 ./bin/b0_ref.exe 400 225 results/b0_400.bin
./bin/seq.exe --w 400 --h 225 --out results/b1_400.bin
python tools/validate.py results/b0_400.bin results/b1_400.bin   # 必須 PASS
python tools/validate.py results/b1_400.bin --costmap results/costmap_400.png
```

所有 CPU 版本都用同一組旗標 `-O3 -march=native -ffp-contract=off`。`-ffp-contract=off` 禁止編譯器把 `a*b+c` 合併成 FMA，這是 bit-identity 的前提。

## OpenMP 範例

```sh
./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --sched dynamic --chunk 1 \
              --out results/t.bin --thread-csv results/threads.csv
python scripts/bench.py --w 400 --h 225 --reps 5 --csv results/omp_400.csv
```

每次執行印出一行 `RESULT key=value ...`：`time`（makespan，不含 I/O）、`max_busy`、`imbalance`（最大 / 平均 busy）、`overhead`（makespan − 最大 busy）。

## 輸出格式 KBH1

`"KBH1"`、int32 `W, H, has_stats`，接著 `int8 status[W*H]`、`double brightness[W*H]`；若 `has_stats`：`int32 steps[W*H]`、`double h_rel[W*H]`（|H| / Σ|各項|，守恆量檢查）。

## 待辦（依角色）

- A：B2（`StepPolicy::RadiusScaled`）、VTune 熱點、Bardeen 解析曲線 `tools/shadow_curve.py`
- B：P/E-core 綁核（`SetThreadAffinityMask`）、LPT 成本感知排程、Gantt 圖
- C：`src/cuda.cu`（FP64/FP32、block mapping、persistent threads）、TDR 處理
