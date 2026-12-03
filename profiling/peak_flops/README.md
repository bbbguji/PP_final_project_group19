# CPU 和 GPU 的 FP32 / FP64 峰值

> **結論：** RTX 4060 的 FP64 實測只有 FP32 的 **1/67**（規格 1/64），也只有 i5-12600K 自己 FP64 峰值的 43 %。我們的 Kerr 程式是純量運算，CPU 只能用到約 99 GFLOPS，所以 GPU FP64 的上限大約只比 CPU 多 2.2 倍。這解釋了為什麼 GPU FP64 版只比 16 執行緒的 CPU 快 1.17 倍，也說明 GPU 要發揮就必須用 FP32。

[← GPU 組](../../docs/roles/gpu.md) · [baseline 的 GPU 結果](../baseline/gpu.md)

| 項目 | 內容 |
| --- | --- |
| 程式 | [`src/micro/flops_gpu.cu`](../../src/micro/flops_gpu.cu)、[`src/micro/flops_cpu.cpp`](../../src/micro/flops_cpu.cpp) |
| 建置 | GPU：`scripts\build_cuda.bat`（產生 `bin/flops_gpu.exe`）；CPU：`mingw32-make bin/flops_cpu.exe` |
| 執行 | `./bin/flops_gpu.exe --reps 5`；`./bin/flops_cpu.exe --threads 16 --reps 5`（另外跑 `--threads 1`） |
| 圖 | `python eval/plots.py peak profiling/peak_flops/data profiling/peak_flops/fig/peak_flops.png`<br>`python eval/plots.py pipes profiling/baseline/data/gpu/ncu_summary.csv profiling/peak_flops/fig/nsight_pipes.png` |
| 原始輸出 | [`data/`](data/) |

## 1. 怎麼量

兩個程式都只做一件事：大量的 `x = x * a + b`。

- **很多條互相獨立的計算鏈**：每一條都不用等前一個結果，所以運算單元可以一直滿載，量到的是吞吐量的上限。
- **每個 FMA 算 2 個浮點運算**（一個乘、一個加），GFLOPS = 2 × FMA 數 ÷ 時間。
- 暖機 1 次，再跑 5 次取中位數。

| 程式 | 模式 | 意思 |
| --- | --- | --- |
| `flops_gpu` | FP32、FP64 | 每個執行緒 8 條鏈，每個 SM 64 個 block（很多 wave，沒有結尾等待），只計 kernel 的時間（CUDA event） |
| `flops_cpu` | `avx2_fma` | AVX2 向量 FMA，一個指令 4 個 double 或 8 個 float：**CPU 的硬體峰值** |
| `flops_cpu` | `scalar` | 一次一個數字，乘和加分開（不用 FMA）：**和我們的 Kerr 程式一樣**（見第 4 節） |

## 2. 結果

![峰值比較](fig/peak_flops.png)

| 裝置 | FP64 (GFLOPS) | FP32 (GFLOPS) | FP32 ÷ FP64 |
| --- | --- | --- | --- |
| GPU RTX 4060 | **219** | **14,648** | **67** |
| CPU 16 執行緒，AVX2 FMA（硬體峰值） | 505 | 1,010 | 2 |
| CPU 16 執行緒，純量（我們的程式能用到的） | 99 | 98 | 1 |
| CPU 1 執行緒，AVX2 FMA | 77 | 152 | 2 |
| CPU 1 執行緒，純量 | 9.8 | 9.9 | 1 |

（[`data/flops_gpu.txt`](data/flops_gpu.txt)、[`data/flops_cpu_16t.txt`](data/flops_cpu_16t.txt)、[`data/flops_cpu_1t.txt`](data/flops_cpu_1t.txt)）

### 和規格比對

- **GPU。** NVIDIA *CUDA C++ Programming Guide* 的「Arithmetic Instructions」吞吐量表裡，compute capability 8.9（RTX 4060 屬於這一代）每個 SM 每個時脈的數字是：
  - 32-bit 浮點乘加：128 個；
  - 64-bit 浮點乘加：2 個；
  - 所以 FP64 是 FP32 的 **1/64**。
- **GPU 實測。** 以驅動回報的 2505 MHz 換算，每個 SM 每個時脈：
  - FP32 是 122 個（規格的 95 %）；
  - FP64 是 1.82 個（規格的 91 %）；
  - 實測比例 67 倍，和規格的 64 倍吻合。
  - 實際時脈會隨溫度和功耗浮動，所以絕對值只是參考，**比例**才是重點：同一張卡、同一個時脈，兩者的比值和時脈無關。
- **CPU。** 1 執行緒 AVX2 FP64 = 77.4 GFLOPS。
  - 換算是每個時脈 16 個浮點運算（2 個 FMA 埠 × 4 個 double × 2）× 約 4.8 GHz 的單核加速時脈，和 P-core 的規格一致。
  - 純量模式每個時脈約 2 個運算，同樣符合 2 個浮點埠。

**一個量 FP32 時要注意的細節：** 第一版的 GPU 程式只量到規格的 82 %。原因是迴圈本身的整數指令（計數、比較）會佔用發指令的機會；Ada 架構有一半的 FP32 單元和 INT32 共用。把外層迴圈展開 16 次（`#pragma unroll 16`）之後提高到 95 %。

## 3. 我們的 kernel 真的被 FP64 單元卡住嗎

同一段影像（第 320–351 列），用 Nsight Compute 讀運算單元的使用率（數據來自 [baseline](../baseline/gpu.md#nsight-compute瓶頸在哪)，[`ncu_summary.csv`](../baseline/data/gpu/ncu_summary.csv)）：

![Nsight 運算單元使用率](fig/nsight_pipes.png)

- **FP64 kernel：** FP64 單元使用率 **88.8 %**，其他單元幾乎閒置。瓶頸就是 FP64 單元。
- **FP32 kernel：** 時間從 890 ms 降到 46 ms（快 19 倍）。瓶頸換成 sin/cos/sqrt 單元（XU，51.8 %），FP32 單元只用了 30.5 %。

**為什麼只快 19 倍，不是 64 倍？** 程式裡不是只有乘加：

- FP64 版裡，sin、cos、sqrt、除法也全部是 FP64，都在很慢的 FP64 單元上算（或由很多個 FP64 指令組成）。
- 換成 FP32 之後，除法和 sqrt 會先在 XU 單元算出近似值（倒數、倒數平方根），再用 FMA 修正。XU 每個時脈能做的量比 FP32 單元少很多（約 1/8），所以變成新的瓶頸。

所以 19 倍是**這個程式的**實際收益，不是硬體比例算錯。

## 4. 我們的 Kerr 程式在 CPU 上是純量運算

反組譯 `bin/seq.exe`（`objdump -d`），數浮點指令：

| 指令 | 種類 | 數量 |
| --- | --- | --- |
| `mulsd` | 純量 double 乘法 | 1254 |
| `addsd` / `subsd` | 純量 double 加減 | 811 |
| `divsd` | 純量 double 除法 | 448 |
| `vfmadd*` | FMA | **0**（`-ffp-contract=off` 禁止，為了和 B0 逐位元相同） |
| `mulpd` / `addpd` | 向量 double | 14 |

每條光線的計算前後相依，編譯器沒辦法自動向量化。所以 CPU 版能用的上限是**純量峰值**：16 執行緒約 99 GFLOPS，不是 AVX2 的 505。

## 5. 這對 GPU 組代表什麼

| 比較 | 理論上限的比例 | 實測（1200×675） |
| --- | --- | --- |
| GPU FP64 ÷ CPU 純量 FP64（16 執行緒） | 219 ÷ 99 ≈ **2.2 倍** | GPU FP64 naive 17.5 s ÷ Orig-OMP 16 執行緒 20.5 s：**1.17 倍** |
| GPU FP32 ÷ CPU 純量（16 執行緒） | 14,648 ÷ 98 ≈ **150 倍** | 待精度研究完成後量測 |

1. **只用 FP64，GPU 最多只能比這顆 CPU 快約 2 倍**，不管排程做得多好。實測 1.17 倍。剩下的差距已經逐項量過，見 [GPU FP64 為什麼只比 CPU 快一點](../gpu_fp64_bottleneck/README.md)：
   - 分段 launch 的結尾等待佔 31 % 的時間（一次 launch 是 1.66 倍）；
   - occupancy 28 % **不是**原因，一次 launch 時 FP64 單元約 94 % 的時間在工作；
   - 兩邊的指令組成不同：每次導數計算有 27 個除法，GPU 每個要用約 8 條 FP64 指令，佔 FP64 工作量的一半；CPU 用專門的除法單元。把除法改成乘倒數，GPU 快 2.0 倍、CPU 只快 1.1–1.2 倍。
   - 另外，2.2 倍是用 FLOPS 算的（GPU 的 FMA 算 2 個）。換成每秒的指令數，GPU 約 110 G、CPU 約 99 G，只差 1.1 倍。
2. **GPU 的優勢只有在 FP32 才會出現**，上限高了約 70 倍。但前提是 FP32 的結果夠準，這是接下來精度比較要回答的問題。
3. 公平起見也要說明：如果 CPU 版改寫成向量化（例如一次算 4 條光線），CPU 的上限也會提高到約 5 倍。這不在本專案的範圍內，但報告裡要提。
