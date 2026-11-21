# data/：每個檔案是什麼

全部由 `bash scripts/run_baseline.sh` 產生。標示「第 N 步」的對應腳本裡的段落。計時表（每個設定的中位數時間）不在這裡，在 [`results/baseline_cpu/`](../../../results/baseline_cpu/) 和 [`results/gpu_naive/`](../../../results/gpu_naive/)。

| 檔案 | 內容 | 產生方式 | 用在 |
| --- | --- | --- | --- |
| **correctness/** | | | |
| `b0_vs_b1_bitcheck.txt` | B0 和 B1 每個位元都一樣（PASS） | 第 1 步，`validate.py` | [cost.md](../cost.md) |
| `b0_sha256.txt` | B0 結果檔的雜湊值。任何 CPU 版本 + `--algo original` 都要得到同一個值 | 第 1 步 | — |
| **cost/** | | | |
| `pixel_cost_summary.txt` | 步數的平均、最大、分布、各區域佔比 | 第 2 步 | [cost.md](../cost.md) |
| `gprof_hotspots.txt` | gprof 的函式熱點表（160×90） | 第 2 步，`mingw32-make gprof` | [cost.md](../cost.md#時間花在哪個函式) |
| **cpu/** | | | |
| `b1_seq_run.txt` | B1 單次執行的 RESULT 行（時間、步數） | 第 1 步 | [cost.md](../cost.md) |
| `orig_omp_16t_run.txt` | Orig-OMP 16 執行緒單次執行的 RESULT 行 | 第 3 步 | [cpu.md](../cpu.md) |
| `static_16t_run.txt` | static 分列 16 執行緒單次執行的 RESULT 行 | 第 3 步 | [cpu.md](../cpu.md) |
| `per_thread_orig_omp_16t.csv` | Orig-OMP 每個執行緒的忙碌時間、工作量、所在核心 | 第 3 步，`--thread-csv` | [cpu.md](../cpu.md) |
| `per_thread_static_16t.csv` | static 每個執行緒的同上資料 | 第 3 步，`--thread-csv` | [cpu.md](../cpu.md) |
| **gpu/** | | | |
| `naive_timing_and_validation.txt` | 4 種 GPU 設定的時間，以及每個和 B1 的比對結果 | 第 4 步，`bench.py --check` | [gpu.md](../gpu.md) |
| `simt_estimate_fp64.txt` | 4 種 warp 形狀的 SIMT 效率估計 | 第 4 步，`simt.py` | [gpu.md](../gpu.md) |
| `fp32_stuck_rays.txt` | FP32 卡住的光線位置、多出的步數、SIMT 效率 | 第 4 步 | [gpu.md](../gpu.md#fp32-為什麼反而比較慢) |
| `ncu_summary.csv` | Nsight Compute 重點數字（4 種組合各一列） | 第 4b 步，從 `raw/` 手動整理 | [gpu.md](../gpu.md#nsight-compute瓶頸在哪) |
| `raw/ncu_<精度>_rows<起>-<迄>.txt` | Nsight Compute 原始輸出 | 第 4b 步（需設定 `NCU`） | — |
| **accuracy/** | | | |
| `runs.txt` | original、ref2、ref4、ref8 的 RESULT 行（400×225） | 第 5 步 | [accuracy.md](../accuracy.md) |
| `original_vs_ref8.txt` | 和參考答案、解析解的比對結果 | 第 5 步，`validate.py --tol`、`shadow_curve.py` | [accuracy.md](../accuracy.md) |
| `shadow_vs_analytic_1200.txt` | 1200×675 陰影邊界和解析解的距離 | 第 5 步 | [accuracy.md](../accuracy.md) |
