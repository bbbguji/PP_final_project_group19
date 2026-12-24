# CPU Performance Analysis

本報告針對 Kerr Black Hole Ray Tracing 的 CPU 平行化進行效能分析，探討光線積分的工作量分布、OpenMP scheduling policy、工作分配粒度（work granularity）、異質核心與 SMT 的效能差異，以及 heterogeneity-aware weighted dynamic scheduling 的最佳化空間。

## 1. Experimental Setup

| Parameter | Setting |
| :--- | :--- |
| Processor | Intel Core i5-12600K |
| CPU topology | 6 physical P-cores (12 logical processors with SMT) + 4 E-cores |
| Resolution | 1200 × 675 (810,000 pixels) |
| Numerical method | Original RK4 |
| Parallelization | OpenMP |
| Scheduling policies | Static, Dynamic, Guided, Custom Weighted Dynamic |
| Work units | Row, Pixel, Tile |

OpenMP sweep 與 Weighted Dynamic 實驗各 configuration 執行五次，以 median execution time 作為主要效能比較指標。Speedup 以各次實驗所使用的 sequential baseline（B1）計算。核心效能與 Weighted Dynamic 的比較使用 thread pinning，以控制 CPU placement；原始 OpenMP sweep 則不限制核心配置。

本文部分 imbalance、distribution count 與 inter-item gap 資料來自保留的單次 per-thread CSV，而非五次量測的中位數。解讀這些統計值時需與 median execution time 區分。

## 2. Workload Characterization

![Per-pixel integration cost](./figure/costmap.png)

*Figure 1. Per-pixel computational cost measured by integration steps.*

每條 ray 的積分步數取決於其在 Kerr spacetime 中的運動路徑，因此即使各 pixel 的運算彼此獨立，其計算成本仍不一致。

| Metric | Value |
| :--- | ---: |
| Total pixels | 810,000 |
| Total integration steps | 966,511,161 |
| Mean steps per pixel | 1,193.2 |
| Median steps per pixel | 1,164 |
| Maximum steps per pixel | 46,614 |
| Maximum / mean pixel cost | 39.1× |
| Shadow pixels | 28.1% |
| Maximum / mean row cost | 1.08× |

依 ray 與事件視界的距離，可將積分步數分為下列區域：

| Distance from the horizon | Share of total steps |
| :--- | ---: |
| $r-r_+ > 100M$ | 38.1% |
| $10M < r-r_+ \leq 100M$ | 26.7% |
| $r-r_+ \leq 10M$ | 35.2% |

計算成本最高的 0.1%、1% 與 10% pixels 分別占總積分步數的 0.7%、3.1% 與 15.8%。最高成本 pixel 的積分步數約為平均值的 39 倍，顯示 pixel-level workload 具有高度不規則性。然而，整列 pixels 的計算成本經過聚合後，最大 row cost 僅為平均值的 1.08 倍，因此 row-level workload 的變異相對較小。

這表示 row-based scheduling 已能在一定程度上緩和 pixel-level workload variation，但每次分配過多 rows 時，仍可能因核心速度差異及剩餘工作的分配而產生 tail imbalance。

## 3. Baseline Profiling

以原始作者的 OpenMP 設定作為平行化基準（Orig-OMP）：

```text
--unit row --sched dynamic --chunk 10
```

![Original OpenMP thread scaling](./figure/scaling_orig_omp.png)

*Figure 2. Thread scalability of the original OpenMP implementation.*

| Threads | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Execution time (s) | 205.9 | 107.0 | 55.3 | 39.2 | 33.2 | 24.9 | **20.5** |
| Speedup over B1 | 0.99× | 1.91× | 3.70× | 5.22× | 6.17× | 8.23× | **9.99×** |
| Imbalance ratio | 1.00 | 1.01 | 1.01 | 1.06 | 1.05 | 1.06 | 1.07 |

Orig-OMP 在 16 threads 下達到約 10 倍加速。其 imbalance ratio 為 1.07，表示原始 Dynamic Scheduling 已具備相當程度的負載平衡能力。

後續最佳化主要探討三個方向：調整 work granularity 與 chunk size、控制異質核心與 SMT 的使用，以及降低 dynamic work distribution 的成本。

## 4. OpenMP Scheduling and Work Granularity

固定 12 OpenMP threads，針對 Row、Tile 與 Pixel 三種 work units 測試 Static、Dynamic 與 Guided Scheduling。

### 4.1 Row-based Scheduling

![Row-based scheduling sweep](./figure/omp_row_sweep.png)

*Figure 3. Execution time of row-based scheduling across chunk sizes.*

Row-based scheduling 將一整列 pixels 視為一個 work item。當 chunk size 較小時，三種 scheduling policies 的執行時間差異有限；但當 chunk size 增加至 16，Static 與 Dynamic 的執行時間皆明顯上升。

Dynamic chunk=2 的 median execution time 為 24.301 s，優於 chunk=16 的 26.049 s，執行時間減少約 6.7%。這顯示過大的 row chunk 可能造成較嚴重的 tail imbalance。

### 4.2 Tile-based Scheduling

![Tile-based scheduling sweep](./figure/omp_tile_sweep.png)

*Figure 4. Execution time across tile sizes with OpenMP chunk size fixed at one.*

Tile-based scheduling 將影像劃分為方形區塊。本實驗固定 OpenMP chunk size 為 1，調整 tile 邊長為 1、2、4 與 8。

Dynamic 在所有測試的 tile sizes 下皆取得最低 median execution time。其中 2×2 tiles 最快（23.906 s），4×4 tiles 次之（23.957 s）。兩者僅相差約 0.21%，因此不宜認定 2×2 一定優於 4×4。

### 4.3 Pixel-based Scheduling

![Pixel-based scheduling sweep](./figure/omp_pixel_sweep.png)

*Figure 5. Execution time of pixel-based scheduling across chunk sizes.*

Pixel-based scheduling 具有更細緻的工作分配粒度。在測試的 chunk sizes 下，Dynamic Scheduling 的執行時間相對穩定，最佳設定為 chunk=1（23.977 s）。即使每次分配增加至 64 pixels，其效能仍沒有明顯下降。

### 4.4 Work Granularity Comparison

![Dynamic scheduling across work granularities](./figure/omp_dynamic_comparison.png)

*Figure 6. Dynamic scheduling performance as a function of nominal pixels per chunk.*

由於不同 work units 的 chunk size 並不代表相同數量的 pixels，因此統一使用每次分配的名義像素數（pixels per chunk）作為比較尺度。令影像寬度為 $W_{\mathrm{img}}$、chunk size 為 $C$、tile 邊長為 $L$：

| Work unit | Pixels per chunk |
| :--- | :--- |
| Row | $W_{\mathrm{img}}C$ |
| Pixel | $C$ |
| Tile | $L^2C$ |

邊界 tile 的實際像素數可能較少。三種 work units 的空間存取模式也不同，因此相同的 pixels per chunk 不代表完全相同的計算成本。

| Work unit | Best dynamic configuration | Median time (s) |
| :--- | :--- | ---: |
| Row | Chunk = 2 | 24.301 |
| Pixel | Chunk = 1 | 23.977 |
| Tile | 2×2 tile, chunk = 1 | **23.906** |

最佳 Tile configuration 相較於最佳 Row configuration 僅減少約 1.62% 的執行時間。整體而言，避免過大的工作分配粒度，比持續縮小 work unit 更重要。

### 4.5 Load Imbalance Analysis

![Load imbalance under dynamic scheduling](./figure/omp_dynamic_imbalance.png)

*Figure 7. Load imbalance excess as a function of nominal pixels per chunk.*

令 $B_i$ 為第 $i$ 個 thread 的 busy time，$N$ 為 thread count。Load imbalance ratio 定義為最大 busy time 與平均 busy time 的比值：

$$
I = \frac{\max_i B_i}{\frac{1}{N}\sum_{i=1}^{N}B_i}
$$

為方便呈現，將其轉換為 imbalance excess：

$$
I_{\mathrm{excess}} = (I-1)\times 100\%
$$

| Work Unit | Pixels per Chunk | Imbalance Excess |
| :--- | ---: | ---: |
| Row | 1,200–19,200 | 0.81–10.92% |
| Pixel | 1–64 | 0.00–0.02% |
| Tile | 1–64 | 0.00–0.01% |

在已測試的範圍內，Pixel-based 與 Tile-based Dynamic Scheduling 的 busy-time imbalance 幾乎為零。相反地，Row-based Scheduling 的 imbalance 隨 chunk size 增大而上升。

此結果說明 **fine-grained dynamic scheduling 已能有效緩解 workload imbalance**。由於較快的 threads 可以更頻繁地取得新工作，即使使用相同的 chunk size，也能自然適應不同核心的 computational throughput。

此處的 imbalance 衡量各 thread 的 busy time 是否接近，而非要求各 thread 完成相同數量的 pixels 或 integration steps；在異質核心上，後者本來就不一定是理想的分配方式。

### 4.6 Thread Scalability with Row Chunk = 4

![Thread scaling with row dynamic chunk four](./figure/dynamic_row4_threadscaling.png)

*Figure 8. Thread scalability with row-based dynamic scheduling and chunk size four.*

將原始設定的 chunk size 從 10 縮小至 4 後，重新測試 1、2、4、6、8、12 與 16 threads 的 scalability。16 threads 的 median execution time 約為 19.598 s。

在 thread count 較低時，效能接近線性成長；隨著 thread count 增加，parallel efficiency 逐漸下降。由於本組實驗沒有 thread pinning，無法僅由 speedup 判定各 thread 實際使用 P-core、E-core 或 SMT logical processor 的情況，因此下一節以固定 CPU placement 的方式進一步分析核心效能。

## 5. Heterogeneous Core Performance

### 5.1 Core Configurations

以下僅保留啟用 `--pin-threads` 的實驗結果，以避免未固定 thread placement 所造成的額外干擾。P-core threads 指使用的 P-core logical processors 數量，而非實體核心數量。

| P-core threads | E-core threads | Execution Time (s) |
| ---: | ---: | ---: |
| 6 | 0 | 37.77 |
| 10 | 0 | 26.04 |
| 12 | 0 | 22.54 |
| 6 | 4 | 29.47 |
| 12 | 4 | 19.31 |

### 5.2 Impact of SMT

固定使用六個實體 P-cores，比較不同數量的 SMT logical processors。由於各組完成相同的計算工作，throughput ratio 可由 execution time 的倒數比值估算：

$$
\frac{R_{12P}}{R_{6P}} = \frac{37.77}{22.54} \approx 1.676
$$

使用全部 12 個 P-core logical processors 時，整體 throughput 相較於每個實體 P-core 僅執行一個 thread 的設定提高約 67.6%。正規化後，SMT 模式下單一 logical thread 的平均 throughput 為：

$$
\frac{R_{12P}/12}{R_{6P}/6} \approx 0.838
$$

SMT 並不等同於增加實體核心；同一 P-core 上的 threads 共享硬體資源，因此 per-thread throughput 低於未使用 SMT 的 P-core，但整體 throughput 仍明顯提升。

### 5.3 P-core and E-core Throughput

假設 P-core 與 E-core 的 throughput 可以近似線性相加，利用 6P 與 6P+4E 的量測結果估計 E-core 的相對效能：

$$
\frac{R_E}{R_P} \approx \frac{6}{4}\left(\frac{37.77}{29.47}-1\right) \approx 0.422
$$

| Core Type | Relative Throughput per Thread |
| :--- | ---: |
| P-core (without SMT) | 1.000 |
| P-core (with SMT) | 0.838 |
| E-core | 0.422 |

在使用所有 16 個 logical processors 的 configuration 下，P-core SMT thread 與 E-core thread 的平均 throughput ratio 約為 1.99:1。因此，2:1 可作為 Weighted Dynamic Scheduling 的初始 chunk ratio。

需注意，E-core throughput 是由混合核心結果及 additive throughput model 推估，而非本表中的 E-core-only 直接量測值。此 ratio 也可能受到 SMT contention、CPU frequency 與工作負載特性的影響。

## 6. Heterogeneity-aware Weighted Dynamic Scheduling

### 6.1 Motivation and Implementation

前述實驗顯示，足夠細粒度的 Dynamic Scheduling 已能達到良好的負載平衡。因此，Weighted Dynamic Scheduling 的主要目標不是強制改變各核心的 workload share，而是在維持負載平衡的前提下，調整 P-core 與 E-core 的 chunk size，以降低工作分配成本。

Custom scheduler 使用 shared atomic counter 分配下一段工作範圍。每個 thread 完成當前 chunk 後，根據其核心類型以 `fetch_add()` 取得下一個 chunk。較快的 P-core 可使用較大的 chunk，而較慢的 E-core 保留較小的 chunk，降低最後階段因大型工作區塊而產生的 tail imbalance。

本組實驗固定 16 threads、12P logical processors + 4E、thread pinning 與 4×4 tiles，比較 OpenMP Native Dynamic、Custom Dynamic (1:1) 以及 Weighted Dynamic (2:1、4:1)。Equal-chunk Custom Dynamic 作為控制組，用於區分 custom scheduler implementation 與 explicit weighting 的效益。

### 6.2 Execution Time

![Weighted dynamic scheduling performance](./figure/weighted_dynamic_tile2.png)

*Figure 9. Execution time under native, custom and weighted dynamic scheduling.*

| P-chunk | Native Dynamic (s) | Custom 1:1 (s) | Weighted 2:1 (s) | Weighted 4:1 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **19.107** | 19.167 | — | — |
| 4 | 19.188 | 19.160 | 19.159 | 19.162 |
| 16 | 19.239 | 19.264 | 19.251 | 19.214 |
| 64 | 19.488 | 19.553 | 19.289 | 19.318 |
| 256 | 20.529 | 20.519 | 19.564 | 19.547 |

當 chunk size 較小時，Native Dynamic 已能有效平衡異質核心的工作負載，因此 Weighted Dynamic 並未帶來明顯的額外加速。最佳整體設定仍為 Native Dynamic chunk=1（19.107 s）。

然而，隨著 chunk size 增加，Weighted Dynamic 的優勢逐漸顯現。在 P-chunk=256 時，Weighted 4:1 相較於 Custom 1:1 將執行時間從 20.519 s 降至 19.547 s，減少約 4.73%。

### 6.3 Impact of Weight Ratio

![Execution time versus P/E chunk ratio](./figure/weighted_dynamic_ratio.png)

*Figure 10. Execution time across P/E chunk ratios at fixed P-core chunk sizes.*

小 chunk 下，1:1、2:1 與 4:1 的效能差異有限；較大 chunk 下，從 1:1 增至 2:1 帶來主要的改善，而 2:1 與 4:1 的效能相近。實驗結果支持將 2:1 作為合理的初始比例，但尚不足以證明其為唯一或全域最佳權重。

### 6.4 Tail Imbalance

![Per-thread busy time for native dynamic chunk 256](./figure/dynamic_tile4_c256_thread.png)

*Figure 11. Per-thread busy time under native dynamic scheduling with 4×4 tiles and chunk size 256.*

當 chunk size 過大時，即使使用 Dynamic Scheduling，threads 在執行最後一個 chunk 時也無法再將其中的工作分配給其他已完成的 threads。如果大型 chunk 由速度較慢的 E-core 取得，便可能延長整體 makespan。

| P/E chunk | Imbalance excess |
| :---: | ---: |
| 256/256 | 6.746% |
| 256/128 | 1.774% |
| 256/64 | 1.828% |

相較於 Equal Chunk，縮小 E-core chunk 可顯著改善 busy-time imbalance。以 256/128 為例，imbalance excess 下降約 73.7%。這與執行時間的改善一致，但 per-thread busy time 並非完整的 chunk execution trace，不能單獨證明最後一個 chunk 一定由 E-core 處理。

### 6.5 Distribution Count

Distribution counter 記錄成功取得非空 chunk 的次數。對固定 chunk size 的 Native Dynamic，可由各 thread 完成的 items 推算；對 Custom Weighted Dynamic，則在成功取得工作時直接累計。

| P-chunk | OpenMP Dynamic | Custom 1:1 | Weighted 2:1 | Weighted 4:1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50,700 | 50,700 | — | — |
| 4 | 12,675 | 12,675 | 14,603 | 18,477 |
| 16 | 3,169 | 3,169 | 3,648 | 4,556 |
| 64 | 793 | 793 | 910 | 1,142 |
| 256 | 199 | 199 | 229 | 286 |

固定 P-chunk 時，縮小 E-chunk 會增加成功分配次數，而非減少。因此，Weighted Dynamic 的效益來自 distribution frequency 與 load balance 之間的折衷，不能只比較相同 P-chunk 下的 distribution count。

若固定 E-chunk=64，將 P-chunk 由 64 提升至 256，成功分配次數從 793 降至 286（減少約 63.93%），而 median execution time 維持在約 19.55 s。這顯示 Weighted Dynamic 能以較少的分配次數維持相近的效能，但不代表已直接量得 scheduling time 的等比例下降。

### 6.6 Inter-item Overhead

![Inter-item overhead ratio](./figure/weighted_dynamic_overhead.png)

*Figure 12. Inter-item gap ratio under different dynamic scheduling configurations.*

為比較 Native 與 Custom Scheduler 的非 work-item 時間，令 $F_i$、$L_i$ 分別為 thread 的第一個 work item 開始時間與最後一個 work item 結束時間，$B_i$ 為累計 busy time。Inter-item gap 定義為：

$$
G_i = L_i-F_i-B_i
$$

以 $T=\max_i L_i$ 近似 execution span，則 inter-item gap ratio 為：

$$
P_{\mathrm{gap}} = \frac{\sum_{i=1}^{N}G_i}{NT}\times 100\%
$$

此定義排除第一項工作開始前及最後一項工作完成後的時間，但仍包含 scheduler、loop control 與統計更新等非 work-item 成本，並非純粹的 distribution overhead。它也無法捕捉所有可能影響 busy time 的間接 scheduling 成本。

在 chunk=1 時，Native Dynamic 的 inter-item gap ratio 約為 0.00650%，Custom Dynamic 則為 0.00203%。雖然 Custom Dynamic 將平均 inter-item gap 降低約 68.7%，其絕對時間差僅約 0.853 ms per thread。

### 6.7 Why Lower Overhead Does Not Necessarily Improve Performance

![Execution time decomposition of custom versus native dynamic scheduling](./figure/custom_native_time_difference.png)

*Figure 13. Difference in mean per-thread time components (Custom − Native), chunk size one.*

| Metric | Native Dynamic (1:1) | Custom Dynamic (1:1) |
| :--- | ---: | ---: |
| Median execution time (s) | 19.106906 | 19.166828 |
| Average busy time (s) | 19.102747 | 19.156052 |
| Average inter-item gap (ms) | 1.243 | 0.389 |
| Inter-item gap ratio | 0.00650% | 0.00203% |
| Successful distributions | 50,700 | 50,700 |

Custom Scheduler 的 inter-item gap 雖較小，但平均 busy time 增加約 53.3 ms，遠大於其節省的 gap time。因此，減少 distribution-related overhead 並不一定會帶來整體加速。

此結果顯示，在目前 Original RK4 與 4×4 tiles 的計算密集型 workload 中，量測到的 inter-item gap 並非主要的效能瓶頸。Busy time 的差異可能來自 CPU frequency、cache locality、SMT resource contention 或其他執行環境因素；目前沒有足夠的 hardware performance counters 確認其具體原因。

## 7. Analytical Model

### 7.1 Workload Share

令 $R_i$ 為第 $i$ 個 thread 的 computational throughput，$N$ 為 thread count。假設 throughput 相對穩定、work items 的平均計算成本可比較，且 chunk size 足夠小，使 tail imbalance 可忽略，則 Dynamic Scheduling 的 workload share 可近似表示為：

$$
S_i \approx \frac{R_i}{\sum_{j=1}^{N}R_j}
$$

較快的 thread 會更頻繁地取得工作，因而自然承擔較多的 workload。因此，在維持良好 load balance 的條件下，調整 chunk size 不一定會顯著改變 workload share。

### 7.2 Number of Distributions

令 $W$ 為總 work items 數量，$C_i$ 為第 $i$ 個 thread 的 chunk size，則 thread 的成功分配次數可近似表示為：

$$
D_i \approx \frac{WS_i}{C_i}
= \frac{WR_i}{C_i\sum_{j=1}^{N}R_j}
$$

總分配次數為：

$$
D_{\mathrm{total}}
= \sum_{i=1}^{N}D_i
\approx W\frac{\sum_{i=1}^{N}\frac{R_i}{C_i}}{\sum_{j=1}^{N}R_j}
$$

在 workload share 近似不變的前提下，增加較快核心的 chunk size 可以降低其 distribution frequency，同時保留較慢核心較細緻的工作分配粒度。

然而，當 chunk size 過大時，tail imbalance 不可忽略，此時 workload share 可能偏離上述近似模型。此外，distribution count 並不等同於實際 scheduling overhead；後者亦取決於 scheduler implementation、同步成本與 cache coherence 等因素。

## 8. Conclusion and Future Work

本研究的主要結論如下：

- **Fine-grained Dynamic Scheduling：** 當工作分配粒度足夠小時，Native Dynamic 已能有效緩解不規則 ray-tracing workload 所造成的 busy-time imbalance。
- **Heterogeneous Core Performance：** Thread pinning 有助於控制核心配置。六個 P-cores 使用完整 SMT 後，整體 throughput 提升約 67.6%；P-core SMT thread 與 E-core thread 的推估 throughput ratio 約為 2:1。
- **Weighted Dynamic Scheduling：** Explicit weighting 的主要效益在於較大 chunk 下改善 tail imbalance。它可以減少某些設定的工作分配次數並維持相近效能，但在小 chunk 下並未超越最佳 Native Dynamic。
- **Limited Overhead Impact：** 4×4 tile 實驗中，量測到的 inter-item gap 只占總 thread execution span 的極小部分，因此進一步降低此成本的效益有限。

後續可使用更細緻的 Pixel-based Weighted Dynamic Scheduling，增加小 chunk 時的分配頻率，以觀察 distribution overhead 是否變得更顯著；亦可在保持數值驗證條件的前提下，對計算成本較低的 Adaptive RK45 重複實驗。這些屬於後續驗證方向，並非本報告已完成的實驗結果。
