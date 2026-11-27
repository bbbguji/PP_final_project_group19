# GPU 組：讓 RTX 4060 發揮作用

## 你的目標

用 CUDA 平行化光線追蹤，研究兩件事：

1. **SIMT 分歧**：步數差很多的光線放在同一個 warp 會互相等待。
2. **浮點精度**：RTX 4060 的 FP64 只有 FP32 速度的 1/64。

## 現在的狀況（baseline 數字，1200×675）

| 項目 | 值 | 出處 |
| --- | --- | --- |
| naive kernel FP64（block 8×8） | **17.5 s = 11.7×**，只比 16 執行緒 CPU 快 17 % | [baseline gpu.md](../../profiling/baseline/gpu.md) |
| naive kernel FP32（block 8×8） | **19.0 s，比 FP64 還慢** | 同上 |
| FP64 的瓶頸 | FP64 運算單元使用率 89 %；SIMT 效率 94.5 % 不是問題 | [baseline gpu.md](../../profiling/baseline/gpu.md#nsight-compute瓶頸在哪) |
| FP32 在一般區段 | **比 FP64 快 19 倍**（46.5 ms 對 890 ms） | 同上 |
| FP32 為什麼整體反而慢 | 33 條朝極軸的光線卡到 200 萬步上限（原因：θ 在極軸附近凍結，見 [診斷](../../profiling/gpu_fp32_stuck/README.md)），同一段的 GPU 實際使用率只剩 6 % | [baseline gpu.md](../../profiling/baseline/gpu.md#fp32-為什麼反而比較慢) |
| FP32 準確度 | 33 px 陰影判定錯（數量和卡住的光線相同）；276 px 亮度誤差 > 1 % | 同上 |

## 優先順序

| # | 工作 | 預期 |
| --- | --- | --- |
| 1 | **修好 FP32 卡住的光線**：讓 θ 的累加不被四捨五入吃掉。候選：位置用 FP64 累加、Kahan 補償累加、θ 改存離極軸的距離（[比較表](../../profiling/gpu_fp32_stuck/README.md#4-修法的方向下一步要比較的)） | FP32 速度可以完全發揮，粗估 **100× 以上** |
| 2 | **確認 FP32 / 混合精度的準確度**：和 ref8 比（見 [measuring.md](../measuring.md)）。排除卡住的光線後，FP32 的亮度 RMSE 仍是 FP64 的 40 倍 | 決定能不能用 |
| 3 | **persistent threads + 工作佇列**：每個執行緒做完一條光線就去領下一條 | 處理剩下的長尾；FP64 下最多省約 5 % |
| 4 | 比較 block 形狀、每個執行緒的暫存器數 | 次要 |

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
- **不改登錄檔的 `TdrDelay`**：改了要重開機，換一台電腦就不同，結果難以重現。

補充：RTX 40 系列支援 compute preemption（Windows 可以先暫停 kernel 去畫畫面），實測跑好幾秒的 launch 也沒被中止。但這不保證，而且會干擾計時，所以還是分段。

**做 persistent threads 時要注意**：一次 launch 包辦整張圖很容易超過 2 秒，同樣需要分段，或每次只處理一部分工作佇列。

遇到 TDR（畫面閃一下、程式印出 `launch timed out`）→ 把 `--rows-per-launch` 調小。
