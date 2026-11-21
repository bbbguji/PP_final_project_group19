# CPU 排程組：在 P-core + E-core 上把工作分好

## 你的目標

用 OpenMP 讓 16 個執行緒的加速比超過原作者的寫法（Orig-OMP），並解釋**為什麼**。實驗機是異質 CPU（6 顆快的 P-core + 4 顆慢的 E-core），這是研究的主軸。

## 現在的狀況（baseline 數字，1200×675）

| 項目 | 值 | 出處 |
| --- | --- | --- |
| B1 循序時間 | 204 s | [baseline cpu.md](../../profiling/baseline/cpu.md) |
| Orig-OMP，6 執行緒 | 39.2 s（5.2×，效率 87 %） | 同上 |
| Orig-OMP，16 執行緒 | **20.5 s（10.0×）**，imbalance 1.07 | 同上 |
| static 分列，16 執行緒 | 24.0 s，imbalance 1.28 | [baseline cpu.md](../../profiling/baseline/cpu.md#static-為什麼不平衡) |
| 像素成本差距 | 最大是平均的 39 倍 | [baseline cost.md](../../profiling/baseline/cost.md) |
| 初步：pixel 為單位 dynamic（400×225） | 比 Orig-OMP 快約 20 % | Phase 0 測試，尚未正式量測 |

**解讀：**

- static 不平衡的原因**不是工作量不平均**（各區塊的步數只差 1.06 倍），而是**落在 E-core 上的 4 個執行緒比較慢**。
- Orig-OMP 的 dynamic 已經吸收了大部分差距。剩下的浪費來自：工作單位太大（最後一塊 10 列，在 E-core 上要好幾秒）、超執行緒、E-core。
- 「÷ 16」的理想線本來就達不到，因為 16 個執行緒的速度不一樣。要用**容量正規化效率**評估（見下面）。

## 可以研究的方向

| 方向 | 想法 | 現有的參數 |
| --- | --- | --- |
| 工作單位 | row / pixel / tile，大小和 chunk | `--unit row\|pixel\|tile --tile 8 --chunk N` |
| 排程方式 | static / dynamic / guided | `--sched` |
| 先做貴的 | 依預測成本排序，先做最貴的（LPT），減少最後的長尾 | 要新增 |
| P/E 感知 | 綁核；P-core 和 E-core 分配不同大小的工作 | 要新增 |
| 超執行緒 | 只用 6 個 P-core 對 12 個執行緒對 16 個 | `--threads` |

## 要改哪些檔案

| 動作 | 檔案 |
| --- | --- |
| 加新的排程選項 | `src/omp.cpp`；改動太大就新增 `src/omp_你的名字.cpp`，並在 `Makefile` 加目標 |
| 新的實驗組合 | `eval/plans.py`（照 `omp_sweep` 改） |
| **不要改** | `include/` 底下的數值部分（會破壞逐位元相同） |

新程式要：用 `parse_args` 讀共用參數、印一行 `RESULT`、能用 `--out` 存結果檔、支援 `--thread-csv`。

## 驗收

1. **正確**：所有版本都必須和 B0 **每個位元都一樣**。
   ```sh
   mingw32-make test                                               # 80×45 小圖
   mkdir -p results/_c
   ./bin/b0_ref.exe 400 225 results/_c/b0.bin                      # 標準答案（第一次跑就好）
   ./bin/omp.exe --w 400 --h 225 --threads 16 <你的參數> --out results/_c/a.bin
   python eval/validate.py results/_c/b0.bin results/_c/a.bin      # 要印出 PASS
   ```
2. **時間**：16 執行緒的加速比（B1 ÷ 你的時間），和 Orig-OMP 的 10.0× 比較。
3. **解釋**：用每個執行緒的忙碌時間圖說明為什麼變快。
   ```sh
   ./bin/omp.exe --w 1200 --h 675 --threads 16 <你的參數> --thread-csv results/_c/th.csv
   python eval/plots.py threads results/_c/th.csv results/_c/threads.png
   ```
4. **容量正規化效率**：先量每種核心的單執行緒速度（綁核後跑 1 執行緒）。理想時間 = 總工作量 ÷ 各執行緒速度的總和；效率 = 理想時間 ÷ 實測時間。

正式數據由實驗機用 `eval/bench.py` 量，規則見 [measuring.md](../measuring.md#正式量測的規則)。
