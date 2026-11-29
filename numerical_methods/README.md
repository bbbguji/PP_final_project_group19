# Numerical Methods — 數值積分方法實驗

Kerr Black Hole Ray Tracing：比較 V0～V4 的數值積分成本、執行效能與輸出一致性。

本資料夾為獨立實驗環境，以 `FinalNumericalMethods.md` 的研究規劃為基礎，採用本版調整後的實驗範圍（V0～V4，V4 為 Reduced State），不依賴團隊的 `src/`、`include/`、`eval/`、`profiling/` 或根目錄 Makefile。尚未整合至團隊 CPU/GPU 介面。

研究目標是在維持與 V0 原始 RK4 相近的輸出下加速單條 Ray 的 ODE 積分，不研究 OpenMP 排程或 Ray 之間的負載平衡。V0 是工程上的比較基準，不是已驗證的精確物理解。

若從舊版更新，請先移除舊的 `v5.cpp` 與 `README_zh-TW.md`（若存在且無自行修改），再執行 `make clean`。本版 `README.md` 即為中文版。舊版 `results/v4*` 資料請另外封存或使用新輸出路徑，避免與本版 V4 的資料混淆。研究報告中的版本編號亦需同步更新。

## 1. 檔案結構

| 檔案 | 用途 |
|---|---|
| `original.cpp` | 從團隊 `baseline/RTKerrBH.cpp` 原樣複製的原始程式，不修改。 |
| `v0.cpp` | 原始 RK4 與手動步長規則，增加計時與統計。 |
| `v1.cpp` | 固定步長 RK4。 |
| `v2.cpp` | RK4 Step Doubling，自適應步長，接受兩次半步的結果。 |
| `v3.cpp` | Dormand–Prince RK45（5(4)），自適應步長與 FSAL。 |
| `v4.cpp` | 精簡五維動態 State，可選擇 V0～V3 的積分策略。 |
| `experiment.hpp` | 共用命令列參數、計時、Ray 狀態、統計與 CSV/DAT 輸出。 |
| `integrators.hpp` | 共用自適應積分器與步長控制。 |
| `rk_coefficients.hpp` | RK45 的係數表。 |
| `Makefile` | 編譯各版本及測試程式。 |
| `scripts/benchmark.py` | 重複執行正式測速、收集 Profiling 資料並輸出統計。 |
| `scripts/compare.py` | 逐 Pixel 比較分類與亮度，並計算 Speedup。 |
| `tests/test_integrators.cpp` | 解析 ODE、拒絕步驟、RHS 次數與 FSAL 基本測試。 |
| `RTKerrPlot.py` | 將完整 DAT 資料繪製為黑洞影像。 |
| `LICENSE`、`LICENSE_SCIPY.txt` | 原始程式與係數相關的授權文件。 |
| `bin/`、`results/` | 編譯及執行時產生，不提交 Git（見本資料夾 `.gitignore`）。 |

## 2. 開發環境與編譯

在 WSL Ubuntu 中準備 GCC/G++、GNU Make、Python 3（Benchmark 與 Comparison 僅使用 Python 標準函式庫）：

```bash
sudo apt update
sudo apt install -y build-essential python3
```

GCC 透過 `-fopenmp` 啟用 OpenMP，不需要另外安裝 OpenMP SDK。確認環境：

```bash
g++ --version
make --version
python3 --version
g++ -fopenmp -dM -E -x c++ /dev/null | grep _OPENMP
g++ -print-file-name=libgomp.so
```

以下所有操作均在 `numerical_methods/` 下執行：

```bash
cd ~/PP/PP_final_project_group19/numerical_methods
make -j4           # 編譯 original、v0～v4
make -j4 profile   # 編譯 v0_profile～v4_profile
make test          # 執行積分器基本測試
```

預設編譯參數為 `-O3 -std=c++17 -fopenmp`。Profiling Build 額外使用 `-DPROFILE` 啟用逐 Ray 計數。若調整編譯參數，請先 `make clean` 再重新編譯所有版本。不要使用 `-ffast-math`，以免影響有限數值檢查。不需要 CMake、Boost 或 SciPy。

| 功能 | Performance Build | Profiling Build |
|---|---|---|
| Compute Time、分類、亮度、失敗數量 | 有 | 有 |
| Accepted/Rejected Steps、RHS、Mean/P99/Max | 無（CSV 欄位留空） | 有 |
| 正式 Speedup 計算 | 使用此版本 | 不使用此版本的時間 |

## 3. 快速測試（先確認能正常執行）

```bash
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE

./bin/v0_profile --stride 60 --out results/v0_smoke
./bin/v1_profile --stride 60 --h 0.5 --out results/v1_smoke
./bin/v2_profile --stride 60 --rtol 1e-6 --atol 1e-9 --out results/v2_smoke
./bin/v3_profile --stride 60 --rtol 1e-6 --atol 1e-9 --out results/v3_smoke
./bin/v4_profile --stride 60 --method rk45 --rtol 1e-6 --atol 1e-9 --out results/v4_smoke

python3 scripts/compare.py results/v0_smoke results/v3_smoke
python3 scripts/compare.py results/v3_smoke results/v4_smoke
```

`--stride 60` 從原始 1200 × 675 影像中取樣 240 個 Pixel，保留原始解析度參數、相機與 Pixel 座標公式；不是降低解析度後重新建立光線。`--stride 1`（預設）才是完整 810,000 條 Ray。抽樣 DAT 不能直接拿來繪製完整影像。

`--out` 必須指定尚未建立或為空的資料夾，避免覆蓋先前結果。若省略，程式會在 `results/vX/` 下自動建立帶時間戳記的資料夾。重跑時請更換輸出路徑。

## 4. 參數設定

| 參數 | 預設／用途 |
|---|---|
| `--stride N` | 預設 1；固定座標抽樣間隔。 |
| `--out DIR` | 指定輸出資料夾。 |
| `--max-steps N` | 預設 2,000,000；每條 Ray 的接受步數上限。正式比較不可任意改變。 |
| `--no-ray-output` | 不輸出逐 Pixel CSV 及 DAT，仍保留 `run_stats.csv`。 |
| `--h H` | V1 或 V4 的固定步長。 |
| `--rtol R` | 自適應方法的相對容許誤差，預設 `1e-6`。 |
| `--atol A` | 自適應方法的絕對容許誤差，預設 `1e-9`。 |
| `--h-initial H` | 自適應初始步長，預設 5。 |
| `--h-min H` | 自適應最小步長，預設 `1e-8`。 |
| `--h-max H` | 自適應最大步長，預設 100。 |
| `--method NAME` | V4 選用的 Integrator，預設 `rk45`。 |
| `--help` | 查看程式支援的參數。 |

自適應步長需符合 `h_min <= h_initial <= h_max`。若要測試較保守的最大步長，可指定 `--h-initial 5 --h-max 5`。上述預設值只是實驗起點，並非最佳參數。

V4 支援 `rk4-heuristic`、`rk4-fixed`、`rk4-doubling`、`rk45`。例如：

```bash
./bin/v4_profile --stride 60 --method rk4-heuristic
./bin/v4_profile --stride 60 --method rk4-fixed --h 0.5
./bin/v4_profile --stride 60 --method rk45 --rtol 1e-6 --atol 1e-9
```

V4 應選擇實測後表現適合的 Integrator，並使用完全相同的步長／容許誤差設定與未精簡版本進行配對比較。預設 RK45 只是方便測試，並不表示 RK45 已經勝出。

## 5. 正式 Benchmark

`benchmark.py` 預設執行五次 Performance Build，另外執行一次 Profiling Build。每次結果即時輸出到 stdout 並保留 CSV；最後計算時間的中位數、平均數與樣本標準差。預設關閉 `OMP_DYNAMIC`，使用 `OMP_PROC_BIND=true`、`OMP_PLACES=cores`（若環境已有 affinity 設定則沿用）。

```bash
python3 scripts/benchmark.py --version v0 --threads 1 --runs 5 --out results/v0
python3 scripts/benchmark.py --version v1 --threads 1 --runs 5 --out results/v1_h0.5 -- --h 0.5
python3 scripts/benchmark.py --version v2 --threads 1 --runs 5 --out results/v2_tol6 -- --rtol 1e-6 --atol 1e-9
python3 scripts/benchmark.py --version v3 --threads 1 --runs 5 --out results/v3_tol6 -- --rtol 1e-6 --atol 1e-9
# 範例：假設最後選擇 RK45 作為 V4 的對照積分器
python3 scripts/benchmark.py --version v4 --threads 1 --runs 5 --out results/v4_rk45_tol6 -- --method rk45 --rtol 1e-6 --atol 1e-9
```

`--` 後方是傳給 C++ 程式的參數；前方為 Python Benchmark Script 自己的參數。`--skip-profile` 可只執行測速，但將不產生該批實驗所需的逐 Ray 比較資料。

建議先使用 `--stride 20` 或 `--stride 60` 掃描 V1 的 `h`（如 0.1、0.5、1、2、5），以及 V2～V3 的 `rtol`、`atol`（V4 依選定的對照方法使用相同參數），再對有潛力的設定進行完整影像測試。不同參數使用不同輸出資料夾，失敗的參數也應保留紀錄。

正式比較需固定硬體、編譯器、Flags、FP64、相機、Ray 集合、終止條件、Thread Count 及 affinity。先做單執行緒的數值演算法比較，再視需要另外做固定多執行緒的比較。記錄 CPU 型號、Git Commit、編譯器與環境，例如：

```bash
lscpu
g++ --version
git rev-parse HEAD
```

## 6. 輸出檔案與 stdout

直接執行 V0～V4 會將整體統計輸出至 stdout，並寫入 `run_stats.csv`、`ray_stats.csv` 與 `RToutput.dat`（使用 `--no-ray-output` 時省略後兩者）。正式 Benchmark 為每次 Performance Run 保留統計，逐 Ray 資料則由 Profiling Run 產生。

```text
results/v3_tol6/
├── benchmark.csv          # 每次正式測速資料
├── benchmark_summary.csv  # Median、Mean、Std、affinity
├── run_01/run_stats.csv
├── ...
├── profile/
│   ├── run_stats.csv      # 完整步數／RHS／狀態統計
│   ├── ray_stats.csv      # x,y,status,brightness,accepted,rejected,rhs
│   └── RToutput.dat       # 原始繪圖格式
└── comparison.csv        # 由 compare.py 產生
```

如果想額外保存 stdout，可使用 `tee`（請放在輸出資料夾之外，避免觸發非空資料夾檢查）：

```bash
mkdir -p results
set -o pipefail
python3 scripts/benchmark.py --version v0 --threads 1 --runs 5 --out results/v0_trial2 | tee results/v0_trial2.txt
```

不需要另外建立 `summary/` 資料夾。CSV/DAT 留在本機供重現與後續比較，最終整理數據填回 `FinalNumericalMethods.md`。

## 7. 跨版本比較

```bash
# 與 V0 比較
python3 scripts/compare.py results/v0 results/v3_tol6
# 單獨評估 V4 精簡 State 的效益
python3 scripts/compare.py results/v3_tol6 results/v4_rk45_tol6
# V4 相對於 V0 的整體效益（另存，避免覆蓋前一次比較）
python3 scripts/compare.py results/v0 results/v4_rk45_tol6 --out results/v4_rk45_tol6/comparison_vs_v0.csv
```

比較結果即時顯示在 stdout，預設寫入目標實驗根目錄的 `comparison.csv`。不同基準的比較請用 `--out` 指定不同檔案，避免覆蓋。腳本會檢查解析度、stride、最大步數、逐 Pixel 座標、筆數、狀態及亮度。只有兩組有效的 Performance Benchmark 且 Thread Count 相同時，才計算 Speedup；硬體、編譯器與 affinity 仍須自行確認。

## 8. 統計指標定義

| 指標 | 說明 |
|---|---|
| Compute Time | OpenMP Ray Tracing Loop 的時間，包含 Ray 初始化、積分、Shader，不含配置輸出緩衝區、事後統計、stdout 或寫檔。 |
| Median / Std | Performance Build 重複執行的時間中位數及樣本標準差；不可混入 Profiling 時間。 |
| Speedup | 基準 Performance Median 除以目標 Performance Median。主要基準為 V0，而非 `original.cpp`。 |
| Rays/s | Ray 數量除以 Compute Time。 |
| Total RHS Evaluations | 實際 RHS 呼叫總數，包含被拒絕的嘗試。 |
| Accepted Steps | 真正更新積分 State 的區間數。V2 的兩個半步合計為一次 Accepted Step。 |
| Rejected Steps | 因局部誤差過大等原因重新嘗試的次數；V0/V1 不適用。 |
| Steps/Ray Mean / P99 / Max | 所有測試 Ray 的接受步數統計（含失敗 Ray）；P99 使用 nearest rank `ceil(0.99*N)`。 |
| Captured / Escaped | 正常捕獲與正常逃逸的 Ray 數量。 |
| Numerical Failures | `MaxSteps`、`InvalidInit`、`NaNInf`、`StepFailure` 的總數。 |
| Classification Mismatch (%) | 詳細 Ray Status 不同的 Pixel 數量除以全部受測 Pixel 數，再乘以 100%。包含失敗狀態差異。 |
| Rendered Mask Mismatch (%) | 原始二元渲染 Mask 差異，無法區分捕獲與失敗。 |
| Brightness MAE | 全部受測 Pixel 的亮度平均絕對差異，包含失敗 Ray 的黑色替代值。須搭配失敗數量判讀。 |
| Both-valid / Both-escaped MAE | 僅比較兩版本都正常完成／都正常逃逸的 Ray，避免大片黑色區域掩蓋差異。 |

V0/V1 每步 4 次 RHS；V2 每次嘗試 12 次。RK45 使用 FSAL（重用終點 RHS），重試時也可重用起點 RHS；若候選結果提前出現非有限值，可能略過終點 RHS。計數以實際呼叫為準，未使用全域 Atomic Counter。

`MaxSteps` 指接受步數達上限；自適應積分每區間最多重試 100 次，在最小步長仍不能接受或重試耗盡時為 `StepFailure`。非有限的已接受 State 輸出為 `NaNInf`，初始條件無法合法建立為 `InvalidInit`。這些皆不能視為 Captured。

逐 Ray CSV 的亮度保存 17 位有效數字，DAT 則保留原始繪圖精度。

## 9. 繪製完整影像

繪圖需要 NumPy、pandas、Matplotlib；可使用 Python 虛擬環境：

```bash
sudo apt install -y python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../requirements.txt
python RTKerrPlot.py --input results/v3_tol6/profile/RToutput.dat --output results/v3_tol6/BH.png --method RK45
```

也可用 `python -m pip install numpy pandas matplotlib` 安裝所需套件。無圖形介面的環境可在繪圖命令前設定 `MPLBACKEND=Agg`。繪圖程式預設讀取 `RToutput.dat`（原始 Python 腳本讀 `shadow_fixed.dat`，已修正）。必須使用完整影像 `--stride 1` 的 DAT，抽樣資料不可繪製為完整影像。

