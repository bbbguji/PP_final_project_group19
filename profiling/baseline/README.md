# Baseline profiling：一頁摘要

> 這頁回答：**原始程式的時間花在哪裡、現有的平行版本為什麼不夠快、三組各自該從哪裡下手。**
> 細節在 [cost.md](cost.md)、[cpu.md](cpu.md)、[gpu.md](gpu.md)、[accuracy.md](accuracy.md)；看不懂的詞查 [術語表](../../docs/glossary.md)。

## 五個發現

### 1. 原始程式很慢，而且時間大多花在 sin/cos

循序版 B1 畫一張 1200×675 的圖要 **204 秒**，這是所有加速比的分母。用 gprof 看，約 **60 %** 的時間在 `sin`/`cos`，約 29 % 在導數公式的其他算術。→ [cost.md](cost.md)

### 2. 每個像素的成本差 39 倍，但「貴的像素」很少

![每個像素的成本](fig/costmap.png)

平均一條光線 1193 步，最多 46614 步。貴的像素在陰影邊緣（光子環）和中央那一行（朝極軸的光線）。但最貴的 1 % 像素只佔總步數的 3 %：CPU 只要切得夠細就能平衡，GPU 則會因為 warp 而受影響。→ [cost.md](cost.md)

### 3. CPU：16 執行緒只有 10 倍，問題在 E-core 而不是工作量

![原作者 OpenMP 的加速比](fig/scaling_orig_omp.png)

原作者的 OpenMP（Orig-OMP）在 16 執行緒是 **10.0×**。static 排程時各區塊的工作量只差 1.06 倍，**但落在 4 顆 E-core 上的執行緒慢了 35 %**。→ [cpu.md](cpu.md)

### 4. GPU：FP64 版被雙精度運算卡住，FP32 版被 33 條光線拖垮

| GPU naive kernel | 時間 | 對 B1 | 瓶頸 |
| --- | --- | --- | --- |
| FP64 | 17.5 s | 11.7× | FP64 運算單元使用率 89 % |
| FP32 | 19.0 s | 10.8× | 33 條光線卡到 200 萬步上限 |
| FP32，只看沒有卡住光線的區段 | — | — | **比 FP64 快 19 倍** |

修好卡住的光線，GPU 粗估可以超過 100×。→ [gpu.md](gpu.md)

### 5. 原始演算法夠準，而且還有餘裕

和 8 倍細步長的參考解比，陰影判定**沒有任何像素不同**，亮度誤差 1.5e-4，但步數只有參考解的 1/8。新方法可以用更少的步數，換取一點精度。→ [accuracy.md](accuracy.md)

## 三組各自從哪裡下手

| 組 | 第一步 | 說明 |
| --- | --- | --- |
| 演算法 | 用 `sincos`、減少除法；遠處用大步長或自適應步長 | [docs/roles/algo.md](../../docs/roles/algo.md) |
| CPU 排程 | 更細的工作單位、先做貴的工作、依 P/E 核心分配 | [docs/roles/cpu.md](../../docs/roles/cpu.md) |
| GPU | 修好 FP32 卡住的光線（混合精度），再做 persistent threads | [docs/roles/gpu.md](../../docs/roles/gpu.md) |

## 量測條件

| 項目 | 內容 |
| --- | --- |
| 機器 | i5-12600K（6P + 4E，16 執行緒）、RTX 4060（驅動 610.88）、Windows 11、電源計畫「高效能」 |
| 編譯器 | g++ 13.1.0 `-O3 -march=native -ffp-contract=off`；nvcc 12.6 `-O3 -arch=sm_89` |
| 程式版本 | 程式碼和 tag `v0-baseline` 相同（量測時還沒 commit，所以 `meta.json` 的 `git_dirty` 是 true） |
| 解析度 | 1200×675（準確度實驗用 400×225） |
| 次數 | 每個設定暖機 1 次 + 3 次取中位數 |
| 重現 | `bash scripts/run_baseline.sh`（約 70 分鐘） |
| 原始數字 | [`data/`](data/)（每個檔案的說明見 [data/README.md](data/README.md)）；計時表在 [`results/baseline_cpu/`](../../results/baseline_cpu/)、[`results/gpu_naive/`](../../results/gpu_naive/) |
