# GPU 組：讓 RTX 4060 發揮作用

## 你的目標

用 CUDA 平行化光線追蹤，研究兩件事：

1. **SIMT 分歧**：步數差很多的光線放在同一個 warp 會互相等待。
2. **浮點精度**：RTX 4060 的 FP64 只有 FP32 速度的 1/64（實測 1/67，而且低於 CPU 自己的 FP64 峰值，見 [峰值測試](../../profiling/peak_flops/README.md)）。

## 現在的狀況（baseline 數字，1200×675）

| 項目 | 值 | 出處 |
| --- | --- | --- |
| naive kernel FP64（block 8×8） | **17.5 s = 11.7×**，只比 16 執行緒 CPU 快 17 % | [baseline gpu.md](../../profiling/baseline/gpu.md) |
| naive kernel FP32（block 8×8） | **19.0 s，比 FP64 還慢** | 同上 |
| FP64 的瓶頸 | ① 分段的負載不平衡佔 31 %（GPU 平均只有 59 % 是滿的）；② 一次 launch 時 FP64 單元約 94 % 在工作；③ 其中一半是除法（GPU 用軟體做 FP64 除法）。SIMT 效率 94.5 %、occupancy 都不是問題 | [GPU FP64 為什麼只比 CPU 快一點](../../profiling/gpu_fp64_bottleneck/README.md) |
| 硬體上限 | GPU FP64 219 GFLOPS、FP32 14,648；CPU 純量（我們的程式）16 執行緒 99。所以只用 FP64，GPU 最多比 CPU 快約 2.2 倍 | [峰值測試](../../profiling/peak_flops/README.md) |
| FP32 在一般區段 | **比 FP64 快 19 倍**（46.5 ms 對 890 ms） | 同上 |
| FP32 為什麼整體反而慢 | 33 條朝極軸的光線卡到 200 萬步上限（原因：θ 在極軸附近凍結，見 [診斷](../../profiling/gpu_fp32_stuck/README.md)），同一段的 GPU 實際使用率只剩 6 % | [baseline gpu.md](../../profiling/baseline/gpu.md#fp32-為什麼反而比較慢) |
| FP32 準確度 | 33 px 陰影判定錯（數量和卡住的光線相同）；276 px 亮度誤差 > 1 % | 同上 |

## 研究計畫（依序做）

| # | 工作 | 產出 |
| --- | --- | --- |
| 0 | ✅ **硬體上限**：CPU / GPU 的 FP32、FP64 峰值微測試 | [峰值測試](../../profiling/peak_flops/README.md) |
| 1 | ✅ **混合精度**：導數用 FP32，位置的累加用 FP64，寫成新的積分器，修好 FP32 卡住的光線（[修法比較](../../profiling/gpu_fp32_stuck/README.md#4-修法的方向下一步要比較的)） | `mix_pos`、`mix_all`、`kahan`，`gpu-test` 通過（[GPU 精度與大小研究](../../profiling/gpu_precision/README.md) §1） |
| 2 | ✅ **精度比較**：純 FP64、純 FP32、混合精度，比較時間和對 ref8 的誤差（陰影判定、亮度 RMSE） | [GPU 精度與大小研究](../../profiling/gpu_precision/README.md) §2–3。FP32+kahan 最好；FP32 在光環的亮度誤差比 FP64 大，**要組內決定是否接受** |
| 3 | ✅ **大圖**：400×225、800×450、1200×675、1920×1080、3840×2160，每種都跑 B1、CPU 最強版本、GPU 各精度，以及 ref8；另外比較分段 / 不分段 launch | [GPU 精度與大小研究](../../profiling/gpu_precision/README.md) §4–5 |
| 4 | **GPU 排程優化**：persistent threads + 工作佇列，套用在第 2 步最好的精度上 | 和 naive 比的時間、SIMT 效率 |

### 報告裡必須說明的三件事

1. **跟哪個 CPU 比、GPU 有沒有做排程優化。** 目前最強的 CPU 是 Orig-OMP 16 執行緒（20.5 s）；最後要換成 CPU 組最好的版本。naive kernel 完全沒有排程優化（一個執行緒固定一個像素），但一次 launch 時 GPU 硬體會動態分配 block，比分段快 1.3–3.1 倍（[§5](../../profiling/gpu_precision/README.md#5-gpu-本身的排程)）。CPU 全部是 FP64，所以 GPU 的 FP32 數字一定要附上對 ref8 的誤差（[§3](../../profiling/gpu_precision/README.md#3-誤差對-ref8)）。
2. **圖更大時 GPU 的優勢會不會出來。** [§4](../../profiling/gpu_precision/README.md#4-影像大小gpu-的優勢要在大圖才出來嗎)：FP32 對 OMP 16 從 22× 增加到 66×，1920×1080 後持平；FP64 一直是 1.3–1.8×。
3. **FP64 為什麼慢。** 用 [峰值測試](../../profiling/peak_flops/README.md) 的兩張圖：硬體比例（實測 1/67）和 Nsight 的 FP64 單元使用率（89 %）；另外 `mix_all` 每步只多 6 個 FP64 加法就用掉 26 % 的 FP64 單元（[§5](../../profiling/gpu_precision/README.md#5-gpu-本身的排程)）。完整的拆解在 [GPU FP64 為什麼只比 CPU 快一點](../../profiling/gpu_fp64_bottleneck/README.md)：分段的負載不平衡（31 %）、FP64 單元滿載、除法佔一半的 FP64 指令；把除法改成乘倒數，GPU 快 2.0 倍、CPU 只快 1.1–1.2 倍。

## 要改哪些檔案

| 動作 | 檔案 |
| --- | --- |
| 新的 kernel | `src/cuda/你的名字.cu`（從 `naive.cu` 複製），並在 `scripts/build_cuda.bat` 加一行 nvcc |
| 混合精度的積分器 | `include/integrators/` 新增，在 `include/algos.h` 登記（寫法見 [algo.md](algo.md#怎麼寫一個新方法)） |
| 新的實驗組合 | `eval/plans.py`（照 `gpu_naive` 改） |
| **不要改** | `get_derivatives()`、`OriginalRK4`、`trace.h` 的相機和終止條件 |

`naive.cu` 已經支援的參數：

| 參數 | 意思 |
| --- | --- |
| `--precision fp64\|fp32` | 精度 |
| `--block 8x8` | block 形狀（執行緒數要是 32 的倍數、≤ 1024） |
| `--rows-per-launch 32` | 每次 launch 算幾列（見下面的 TDR） |
| `--algo` | 積分方法 |

## 驗收

**每次改了 GPU 程式碼，push 前先跑**（GitHub 的 CI 沒有 GPU，測不到 GPU 程式）：

```sh
scripts/build_cuda.bat
mingw32-make gpu-test        # 約 30 秒，要印出 GPU TESTS PASSED
```

`gpu-test` 在 160×90 的小圖上做三件事：
- FP64 用 3 種 block 形狀 × 3 種 `--rows-per-launch`，每種都必須和 B1 的陰影判定 0 px 不同、亮度 RMSE ≤ 1e-9；
- FP32 只回報（目前有已知的卡住光線問題）；
- 錯誤的參數必須被拒絕。

新的 kernel 只要把執行檔名加進 `eval/test_gpu.py` 的 `KERNELS` 就能套用。

正式量測與準確度：

```sh
python eval/bench.py --plan gpu_naive --w 1200 --h 675 --reps 5 --check   # 時間 + 自動和 B1 比對
mkdir -p results/_g
./bin/cuda_naive.exe --w 1200 --h 675 --precision fp32 --block 8x8 --rows-per-launch 32 --out results/_g/a.bin
python eval/simt.py results/_g/a.bin --block 8x8                          # SIMT 效率估計
```

- FP64：陰影判定 0 px 不同，亮度誤差約 1e-12（GPU 和 CPU 數學函式庫的差異，正常）。
- FP32 / 混合精度：和 **ref8** 比，標準和演算法組一樣（陰影判定 0 px 不同）。
- 硬體計數器：見 [profiling.md §5](../profiling.md#5-gpu-實際上被什麼卡住nsight-compute)。

## TDR：為什麼要分段 launch

**TDR（Timeout Detection and Recovery）** 是 Windows 的保護機制：如果顯示卡超過 **2 秒**沒回應，Windows 會認為它當機並**重置驅動程式**。這時畫面閃一下，正在跑的 CUDA 程式收到 `launch timed out` 錯誤而中止。

這跟我們有關，因為：

- RTX 4060 同時負責顯示畫面。
- 我們的 kernel 很長，1200×675 一次算完要 17 秒以上。
- 卡住的 FP32 光線，一個 warp 就要跑幾秒。

我們的做法：

- **用 `--rows-per-launch 32` 把影像切成多次 launch**（1200×675 = 22 次）。每次都遠低於 2 秒。
- 每次 launch 之間不搬資料，額外成本只有每次幾微秒，可以忽略。
- **預設不依賴登錄檔的 `TdrDelay`**：組員在自己的電腦上跑，不用改系統設定也能用。

**例外：實驗機為了「不分段」的對照實驗，把 TDR 的時限延長到 600 秒。** 這樣可以一次 launch 跑完整張圖，量出分段造成的結尾等待有多少。`bench.py` 會把當時的 `TdrDelay` 記在 `meta.json`，所以看得出每份結果是在哪種設定下量的。

設定方法（系統管理員權限的 PowerShell，改完要重開機）：

```powershell
reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDelay /t REG_DWORD /d 600 /f
reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDdiDelay /t REG_DWORD /d 600 /f
# 改回預設：把兩個值刪掉
reg delete "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDelay /f
reg delete "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDdiDelay /f
```

用 600 秒而不是完全關閉（`TdrLevel = 0`）：真的當掉時，10 分鐘後還是會自動恢復，不必強制關機。

補充：RTX 40 系列支援 compute preemption（Windows 可以先暫停 kernel 去畫畫面），實測跑好幾秒的 launch 也沒被中止。但這不保證，而且會干擾計時，所以還是分段。

**做 persistent threads 時要注意**：一次 launch 包辦整張圖很容易超過 2 秒，同樣需要分段，或每次只處理一部分工作佇列。

遇到 TDR（畫面閃一下、程式印出 `launch timed out`）→ 把 `--rows-per-launch` 調小。
