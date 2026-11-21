# 怎麼做 profiling

我們把 profiling 分成兩類：

- **每個人都能做**：工具都已經內建在程式和 `eval/` 裡，或是 MinGW 本身就附的 gprof。任何 Windows 電腦都能跑，不論 CPU 是 Intel 還是 AMD。**報告的主要證據都來自這一類。**
- **只在實驗機做**：Nsight Compute 這類硬體計數器工具，需要 NVIDIA GPU 和額外權限。由 GPU 組在實驗機上做。

| 層級 | 回答的問題 | 工具 | 誰能做 |
| --- | --- | --- | --- |
| 1. 逐像素成本 | 哪些像素貴？貴在哪個區域？ | 內建（每個程式的 `--out`）+ `eval/plots.py` | 所有人 |
| 2. 函式熱點 | 時間花在哪個函式？ | gprof（`mingw32-make gprof`） | 所有人 |
| 3. 執行緒行為 | 負載平不平衡？誰在閒置？ | 內建（`omp --thread-csv`）+ `eval/plots.py threads` | 所有人（正式數據在實驗機量） |
| 4. GPU warp 行為（估計） | 不同 thread 對應方式的 SIMT 效率 | `eval/simt.py` | 所有人 |
| 5. GPU 硬體計數器 | 實測 SIMT 效率、occupancy、FP64 pipe 使用率 | Nsight Compute（`ncu`） | 實驗機 |
| 6. GPU 指令 | FP32 kernel 有沒有混進 FP64 指令 | `cuobjdump -sass` | 有 CUDA 的人 |

一鍵重現 baseline 的全部 profiling：`bash profiling/run_baseline.sh`，約 70 分鐘。結果在 `profiling/baseline/`。

---

## 1. 逐像素成本

每個程式用 `--out` 輸出的檔案都帶有逐像素統計：步數、導數評估次數、各區域步數、守恆量。

```sh
./bin/omp.exe --w 400 --h 225 --threads 16 --out results/_p/a.bin
python eval/plots.py costmap results/_p/a.bin results/_p/cost.png     # 成本熱圖
python eval/plots.py regions results/_p/a.bin results/_p/regions.png  # 步數花在哪個半徑區段 + 步數分布
```

## 2. 函式熱點（gprof）

```sh
mingw32-make gprof            # 預設 160x90；可改：mingw32-make gprof PW=400 PH=225
```

注意：

- 為了讓 gprof 看得到 `get_derivatives` 等函式，這裡用 `-fno-inline` 編譯，程式會變慢。**只看比例，不要拿它的時間當效能數據。**
- 必須加 `-no-pie`，否則 Windows 的位址隨機化會讓 gprof 收不到任何取樣（Makefile 已經處理）。
- `__sinl_internal` / `__cosl_internal` 是 MinGW 數學函式庫的 `sin`/`cos`，算在「三角函數」。

## 3. 執行緒行為（OpenMP）

```sh
./bin/omp.exe --w 1200 --h 675 --threads 16 --unit row --sched static --chunk 0 --thread-csv results/_p/th.csv
python eval/plots.py threads results/_p/th.csv results/_p/threads.png --e-cores 12-15
```

- `th.csv` 每個執行緒一列：busy time、第一個 / 最後一個工作項目的時間、處理幾個項目、幾步，以及開始時和結束時所在的邏輯 CPU 編號。
- i5-12600K 的邏輯 CPU 0–11 是 P-core（6 核 × 2 超執行緒），12–15 是 E-core。其他電腦的編號不同，畫圖時用 `--e-cores` 指定。
- `cpu_first ≠ cpu_last` 代表 Windows 中途把執行緒換到別的核心。要做 P/E 實驗，必須先綁核。

## 4. GPU SIMT 效率（估計，不需要 GPU）

```sh
python eval/simt.py results/_p/a.bin                 # 比較 32x1 / 16x2 / 8x4 / 4x8 的 warp 形狀
python eval/simt.py results/_p/a.bin --block 8x8     # 某個 block 形狀
```

這是「迴圈次數分歧」的上限估計：假設每一步的成本相同，忽略一步之內 if/else 造成的分歧。估計時要用**和 kernel 相同精度**的步數圖，因為 FP32 的步數和 FP64 不同。

## 5. Nsight Compute（實驗機）

先依 `docs/GPU_NOTES.md` 開啟效能計數器權限。

```bat
set NCU="C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\ncu.bat"
REM 只抓第 1 次 launch，避免 profiling 太久（ncu 會讓 kernel 變慢很多）
%NCU% --launch-count 1 --section SpeedOfLight --section Occupancy --section LaunchStats ^
      --metrics smsp__thread_inst_executed_per_inst_executed.ratio ^
      -o results\_p\naive_fp64 bin\cuda_naive.exe --w 400 --h 225 --precision fp64 --block 8x8 --rows-per-launch 32
%NCU% --import results\_p\naive_fp64.ncu-rep --page details
```

要看的數字：

| 指標 | 意義 |
| --- | --- |
| `smsp__thread_inst_executed_per_inst_executed.ratio` | 每個 warp 指令平均有幾個 lane 在做事；÷ 32 = 實測 SIMT 效率 |
| SpeedOfLight：Compute (SM) Throughput | 運算單元忙碌程度 |
| `sm__inst_executed_pipe_fp64` 相關 | FP64 pipe 是否滿載（RTX 4060 的 FP64 只有 FP32 的 1/64） |
| Occupancy、Registers Per Thread | 一個 SM 能同時放幾個 warp |

`.ncu-rep` 檔很大，不要 commit。把重要數字抄進 `REPORT.md`，或附截圖。

## 6. FP32 kernel 裡有沒有 FP64 指令

```sh
cuobjdump -sass bin/cuda_naive_nodiag.exe | grep -cE "DFMA|DADD|DMUL"
```

`cuda_naive_nodiag.exe` 移除了雙精度的守恆量診斷（`-DKERR_NO_DIAG`），所以剩下的 FP64 指令都是 kernel 本身產生的。

---

## 寫 profiling 報告的格式

每個主題一個資料夾：`profiling/<主題>/REPORT.md` + `fig/` + `data/`。報告開頭寫明：

1. commit hash 與機器（`meta.json`）
2. 重現指令（最好是一個腳本，像 `run_baseline.sh`）
3. 每個結論旁邊附上支持它的數字或圖
