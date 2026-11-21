# 怎麼做 profiling

**Profiling = 找出時間花在哪裡、為什麼慢。** 我們用的方法分兩類：

- **所有人都能做**：工具都已經內建在我們的程式和 `eval/`，或是 MinGW 本身附的 gprof。任何電腦都能跑，Intel 或 AMD 都可以。
- **只有實驗機能做**：Nsight Compute，需要 NVIDIA GPU 和額外權限，由 GPU 組負責。

| 想知道 | 方法 | 誰能做 | 見 |
| --- | --- | --- | --- |
| 哪些像素貴？貴在哪個區域？ | 結果檔裡的逐像素統計 + 畫圖 | 所有人 | [§1](#1-哪些像素貴) |
| 時間花在哪個函式？ | gprof | 所有人 | [§2](#2-時間花在哪個函式gprof) |
| 執行緒有沒有在閒置？ | `omp.exe --thread-csv` + 畫圖 | 所有人 | [§3](#3-執行緒有沒有在閒置) |
| GPU 的 warp 會浪費多少？ | `simt.py`（估計） | 所有人 | [§4](#4-gpu-的-warp-會浪費多少估計) |
| GPU 實際上被什麼卡住？ | Nsight Compute | 實驗機 | [§5](#5-gpu-實際上被什麼卡住nsight-compute) |

**一鍵重現 baseline 的全部 profiling：** `bash scripts/run_baseline.sh`（約 70 分鐘）。結果在 [`profiling/baseline/`](../profiling/baseline/)。

## 1. 哪些像素貴？

每個程式用 `--out` 存的結果檔，本身就帶有每個像素的步數。

```sh
./bin/omp.exe --w 400 --h 225 --threads 16 --out results/_p/a.bin
python eval/plots.py costmap results/_p/a.bin results/_p/cost.png      # 成本熱圖
python eval/plots.py regions results/_p/a.bin results/_p/regions.png   # 步數花在離黑洞多遠的地方
```

## 2. 時間花在哪個函式？（gprof）

```sh
mingw32-make gprof                    # 預設 160×90；改大小：mingw32-make gprof PW=400 PH=225
```

輸出是一張表，第一欄是時間百分比。

- 為了讓 gprof 看得到每個函式，這裡關掉了 inline，程式會變慢。**只看百分比，不要用它的時間。**
- `_mcount_private`、`__fentry__` 是 gprof 自己的開銷，計算比例時要扣掉。
- `__sinl_internal`、`__cosl_internal` 是 MinGW 的 `sin`、`cos`。
- Makefile 已經加了 `-no-pie`。少了它，Windows 的位址隨機化會讓 gprof 一筆取樣都收不到。

## 3. 執行緒有沒有在閒置？

```sh
./bin/omp.exe --w 1200 --h 675 --threads 16 --unit row --sched static --chunk 0 --thread-csv results/_p/th.csv
python eval/plots.py threads results/_p/th.csv results/_p/threads.png --e-cores 12-15
```

`th.csv` 每個執行緒一列：

| 欄位 | 意思 |
| --- | --- |
| `busy` | 真正在計算的時間 |
| `first` / `last` | 開始第一個 / 結束最後一個工作的時間點 |
| `items` / `steps` | 做了幾個工作單位 / 幾步 |
| `cpu_first` / `cpu_last` | 開始和結束時在哪個邏輯 CPU（實驗機：0–11 = P-core，12–15 = E-core） |

`cpu_first ≠ cpu_last` 表示 Windows 中途把執行緒換到別的核心。要分析 P/E 的影響，必須先綁核。在別的電腦上，E-core 的編號不同，畫圖時用 `--e-cores` 改。

## 4. GPU 的 warp 會浪費多少？（估計）

```sh
python eval/simt.py results/_p/a.bin                # 比較 32x1、16x2、8x4、4x8 四種 warp 形狀
python eval/simt.py results/_p/a.bin --block 8x8    # 指定 block 形狀
```

原理：一個 warp 的 32 條光線要一起跑，直到最慢的那條做完。所以效率 = 32 條的步數總和 ÷（32 × 最多的步數）。

- 這個估計和 Nsight 實測只差不到 1 %（94.5 % 對 94.5 %），可以放心用。
- 要用和 kernel **同精度**的結果檔：FP32 的步數和 FP64 不同。

## 5. GPU 實際上被什麼卡住？（Nsight Compute）

### 第一次使用：開權限

1. 開啟「NVIDIA 控制面板」（不是 NVIDIA App）。
2. 上方選單「桌面」→ 勾選「啟用開發者設定」。
3. 左側「開發者」→「管理 GPU 效能計數器」→「允許所有使用者存取 GPU 效能計數器」→ 套用。

沒開的話，ncu 會出現 `ERR_NVGPUCTRPERM`。

### 量一次 launch

```sh
NCU="/c/Program Files/NVIDIA Corporation/Nsight Compute 2026.4.0/ncu.bat"
"$NCU" --launch-skip 11 --launch-count 1 --kernel-name regex:trace_kernel \
  --section SpeedOfLight --section Occupancy --section LaunchStats \
  --metrics smsp__thread_inst_executed_per_inst_executed.ratio,sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active \
  ./bin/cuda_naive.exe --w 1200 --h 675 --precision fp64 --block 8x8 --rows-per-launch 32 > results/_p/ncu.txt
```

- ncu 會讓 kernel 慢很多，所以只量一次 launch。
- `--launch-skip 11`：第 0 次是暖機，第 1 次是第 0–31 列，第 11 次是第 320–351 列（影像中央）。不同區段的結果可能差很多，例如 FP32 卡住的光線只在頂端和底端。

### 要看哪些數字

| 輸出裡的名稱 | 意思 | 怎麼判斷 |
| --- | --- | --- |
| `smsp__thread_inst_executed_per_inst_executed.ratio` | 每條指令平均有幾個執行緒在做事 | ÷ 32 = 實測 SIMT 效率 |
| `sm__inst_executed_pipe_fp64...` | FP64 運算單元有多忙 | 接近 90 % = 被雙精度運算卡住 |
| `sm__inst_executed_pipe_fma...` | FP32 運算單元有多忙 | |
| `sm__inst_executed_pipe_xu...` | sin/cos/sqrt 單元有多忙 | |
| `Registers Per Thread`、`Achieved Occupancy` | 每個執行緒用幾個暫存器、實際 occupancy | 實際遠低於理論 = 有 warp 拖太久 |

ncu 的原始輸出很長。把重要數字整理成 CSV，原始檔放在 `data/gpu/raw/`。範例見 [`profiling/baseline/data/gpu/ncu_summary.csv`](../profiling/baseline/data/gpu/ncu_summary.csv)。不要 commit `.ncu-rep` 檔，它很大。

### FP32 kernel 有沒有混進雙精度指令

```sh
cuobjdump -sass bin/cuda_naive_nodiag.exe | grep -cE "DFMA|DADD|DMUL"
```

## 6. 寫成報告

每個主題一個資料夾，照 [`profiling/baseline/`](../profiling/baseline/) 的格式：

```
profiling/<主題>/
  README.md     一頁摘要：結論 + 圖 + 機器與 commit + 重現指令
  <細節>.md      需要的話，每個子題一頁
  fig/          圖
  data/         數字（依主題分子資料夾）+ data/README.md 說明每個檔案
```

重現指令最好寫成一個腳本，放在 `scripts/`。
