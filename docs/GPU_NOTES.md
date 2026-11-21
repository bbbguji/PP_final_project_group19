# GPU（CUDA）開發注意事項

## 編譯

```bat
scripts\build_cuda.bat
```

腳本做三件事：

1. 用 `vswhere` 找到 Visual Studio 2022，載入 `vcvars64.bat`。Windows 上的 nvcc 需要 MSVC 當主機編譯器。
2. **用 `subst` 把 repo 對應到暫時的磁碟代號再編譯。** nvcc 遇到含中文的路徑會出錯：部分 Big5 中文字的第二個位元組是 `0x5C`（也就是 `\`），會被當成跳脫字元。
3. `-arch=sm_89`（RTX 4060，Ada 架構），`-Xcompiler "/utf-8 /wd4819"` 關掉中文 Windows 的字碼頁警告，`-lineinfo` 讓 Nsight Compute 能對應原始碼行。

新增 `.cu` 檔時，在腳本裡照 `naive.cu` 的寫法加一行 nvcc。

## TDR（Timeout Detection and Recovery）是什麼

Windows 會監控顯示卡。如果 GPU 超過一段時間（預設 **2 秒**，登錄檔 `TdrDelay`）沒有回應，Windows 會認為它當機，**重置驅動程式**：畫面閃一下，正在跑的 CUDA 程式收到錯誤（`cudaErrorLaunchTimeout` 或 `unspecified launch failure`）而結束。

為什麼跟我們有關：

- RTX 4060 同時負責顯示畫面。我們的 kernel 很長：400×225 的 FP64 kernel 約 2 秒，1200×675 約 9 倍。
- 最貴的光線要 46614 步；FP32 版還有光線卡到 200 萬步的上限（見 baseline 報告）。單一 warp 就可能跑好幾秒。

RTX 40 系列支援 compute preemption（Windows 可以中途暫停 kernel 去畫畫面），所以長 kernel 不一定會被殺掉。我們實測單次 launch 跑好幾秒（FP32 卡住的光線）也沒被殺。但這取決於驅動版本和當時的負載，**不保證**。而且畫面卡頓、搶占都會干擾計時。

我們的做法：

- **把影像切成多段 launch**：`cuda_naive --rows-per-launch 32` 每次只算 32 列，讓每次 launch 都遠低於 2 秒。`bench.py` 的 `gpu_naive` 計畫預設就這樣跑。
- **不修改登錄檔的 `TdrDelay`**：改了要重開機，換一台機器就不同，結果難以重現。
- 每次 launch 之間沒有資料傳輸，所以切段的額外成本只有 launch 本身（每次約數微秒），比 kernel 時間小好幾個數量級。報告中會量化這點。

如果遇到 TDR：畫面閃一下，程式印出 `CUDA error ... launch timed out` → 把 `--rows-per-launch` 調小。

## FP32 的已知問題（baseline 就有）

- **有光線卡住**：FP32 版有少數經過極點附近的光線跑到 `max_steps = 2,000,000` 才停（FP64 最多 46614 步）。可能原因是步長被壓到下限 `1e-5`，在 r ≈ 數百 M 時，`r + h·dr` 小於 float 的最小可分辨差（ulp），位置不再改變。這讓 FP32 kernel 整體反而比 FP64 慢，是 GPU 精度研究的第一個題目。
- 在沒有卡住光線的區段，FP32 比 FP64 快 19 倍（Nsight 實測，見 baseline 報告第 7 節）。RTX 4060 的 FP64 只有 FP32 的 1/64，FP64 kernel 的 FP64 pipe 使用率約 89 %。
- FP32 kernel 裡的 FP64 指令只佔 0.008 %，可以忽略。檢查方式見 `profiling/HOWTO.md`。

## Nsight Compute 權限

第一次執行 `ncu` 若出現 `ERR_NVGPUCTRPERM`：

1. 開啟「NVIDIA 控制面板」（不是 NVIDIA App）。
2. 上方選單「桌面」→ 勾選「啟用開發者設定」。
3. 左側「開發者」→「管理 GPU 效能計數器」→ 選「允許所有使用者存取 GPU 效能計數器」→ 套用。

或者用「以系統管理員身分執行」的終端機跑 `ncu`。
