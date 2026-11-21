# CPU：原作者的 OpenMP 版為什麼只有 10 倍

[← 回摘要](README.md)

## 加速比對執行緒數

![加速比](fig/scaling_orig_omp.png)

Orig-OMP = 原作者的寫法：每次分 10 列給一個執行緒（dynamic）。1200×675，每點 3 次取中位數（[`results/baseline_cpu/20261121-2201_baseline/summary.csv`](../../results/baseline_cpu/20261121-2201_baseline/summary.csv)）：

| 執行緒 | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 時間 (s) | 205.9 | 107.0 | 55.3 | 39.2 | 33.2 | 24.9 | **20.5** |
| 加速比（B1 ÷ 時間） | 0.99 | 1.91 | 3.70 | 5.22 | 6.17 | 8.23 | **9.99** |
| imbalance | 1.00 | 1.01 | 1.01 | 1.06 | 1.05 | 1.06 | 1.07 |

**解讀：**

- 到 6 執行緒（剛好 6 顆 P-core）效率還有 87 %。
- 之後再加的執行緒，只能用 **E-core**，或和別人共用一顆 P-core（**超執行緒**），每個都比獨佔一顆 P-core 慢很多。所以從 6 加到 16 執行緒只多了 1.9 倍。
- 16 個執行緒的速度本來就不一樣，「16 倍」的理想線達不到。CPU 組應該用**容量正規化效率**評估（見 [docs/roles/cpu.md](../../docs/roles/cpu.md#驗收)）。
- imbalance 只有 1.07，表示 dynamic 已經大致平衡。剩下的改善空間在核心異質性、超執行緒和工作單位的大小。

## static 為什麼不平衡

| 排程（16 執行緒） | 時間 | imbalance |
| --- | --- | --- |
| static：每個執行緒一大塊連續的列 | 24.0 s | 1.28 |
| Orig-OMP：dynamic，每次 10 列 | 20.2 s | 1.07 |

![static 排程每個執行緒的忙碌時間](fig/threads_static16.png)

每條代表一個執行緒的計算時間，虛線是總時間。和虛線的距離就是那個執行緒閒置的時間。

- static 的 16 個區塊，**步數最多只差 1.06 倍**，但有 4 個執行緒花了約 23 s，其他只要約 17 s。
- 慢的剛好 4 個 = E-core 的數量。**所以不平衡來自 E-core 比較慢，不是工作量不平均。**
- 顏色是「執行緒**開始時**在哪種核心」。Windows 會中途把執行緒換到別的核心（[`data/cpu/per_thread_static_16t.csv`](data/cpu/per_thread_static_16t.csv) 的 `cpu_first` ≠ `cpu_last`），所以顏色和快慢不完全對應。要嚴謹分析 P/E，必須先綁核。

## dynamic 怎麼吸收差距

![Orig-OMP 每個執行緒的忙碌時間](fig/threads_orig_omp16.png)

dynamic 讓快的執行緒多領工作：快的做了 50 列，慢的只做 30 列（[`data/cpu/per_thread_orig_omp_16t.csv`](data/cpu/per_thread_orig_omp_16t.csv)）。

剩下 7 % 的不平衡來自工作單位太大：最後領到的那一塊有 10 列 × 1200 像素，在 E-core 上要跑好幾秒，其他執行緒只能等。
