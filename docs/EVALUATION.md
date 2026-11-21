# 評估方法：指標、正確性、檔案格式

報告裡每一個數字都要能回答兩件事：**跟誰比**、**怎麼量的**。這份文件定義我們共用的指標。

## 1. 速度指標

| 指標 | 定義 | 從哪裡來 |
| --- | --- | --- |
| 時間 `time` | 純計算時間（秒），不含配置記憶體、寫檔、暖機 | 每個程式的 `RESULT` 行 |
| 中位數時間 | 暖機 1 次後跑 N 次（正式 N = 5）的中位數 | `bench.py` 的 `summary.csv` |
| 平行加速比 | B1 時間 ÷ 平行版時間（同解析度、同 `--algo`） | `summary.csv` 的 `speedup` |
| 演算法加速比 | B1 時間 ÷ 新演算法的**循序**時間 | `seq --algo ...` |
| 吞吐量 | 總步數 ÷ 時間（steps/s），或像素數 ÷ 時間（rays/s） | `steps` 與 `time` |

## 2. 負載平衡指標（CPU）

`omp.exe` 會量每個執行緒在工作項目內的時間（busy time），`--thread-csv` 可輸出每個執行緒的資料。

| 指標 | 定義 | 理想值 |
| --- | --- | --- |
| `imbalance` | 最大 busy ÷ 平均 busy | 1.00 |
| `overhead` | makespan − 最大 busy（排程、同步、啟動的成本） | 0 |
| 容量正規化效率 | 理想時間 ÷ 實測時間；理想時間 = 總工作量 ÷ Σ(各執行緒所在核心的單核速度)。P-core 與 E-core 速度不同，所以不能直接用「÷ 執行緒數」 | 100 % |

## 3. SIMT 指標（GPU）

| 指標 | 定義 | 從哪裡來 |
| --- | --- | --- |
| SIMT 效率（估計） | Σ(warp 內 32 條光線的步數) ÷ (32 × warp 內最大步數) | `eval/simt.py OUT.bin --block BXxBY` |
| SIMT 效率（實測） | `smsp__thread_inst_executed_per_inst_executed.ratio` ÷ 32 | Nsight Compute（見 `profiling/HOWTO.md`） |
| Occupancy、registers/thread、FP64/FP32 pipe 使用率 | | Nsight Compute |

## 4. 正確性：三個層級

| 層級 | 適用 | 工具 | 通過標準 |
| --- | --- | --- | --- |
| **逐位元相同** | 所有 CPU 程式 + `--algo original` | `eval/validate.py B0.bin TEST.bin` | PASS（每個像素 64 位元都一樣） |
| **容許誤差** | GPU（FP64/FP32）、新演算法 | `eval/validate.py REF.bin TEST.bin --tol` | 看報告：陰影判定不一致像素數、亮度 RMSE、\|H\| |
| **物理正確** | 任何版本 | `eval/shadow_curve.py OUT.bin` | 陰影邊界與解析解平均距離 < 1 像素 |

為什麼 CPU 版本可以要求逐位元相同：像素互相獨立，平行化只改變「誰算、何時算」，不改變「怎麼算」。只要有一個像素不同，就一定是 bug（例如 race condition）。前提是用 `-ffp-contract=off` 編譯，禁止編譯器把 `a*b+c` 合成 FMA。

GPU FP64 為什麼不是逐位元相同：GPU 的 `sin/cos/pow` 實作與 CPU 的數學函式庫不同，最後幾位會差（實測亮度 RMSE 約 1e-12），屬於正常。

**參考解**：要比較準確度時，標準答案用 `--algo ref8`（RK4 步長縮小 8 倍），不是 B0。用 `ref4` 與 `ref8` 的差距確認參考解已收斂。

## 5. 輸出檔格式 KBH1

所有程式用 `--out file.bin` 寫出同一種格式（little endian），`eval/kbh.py` 負責讀：

| 欄位 | 型別 | 說明 |
| --- | --- | --- |
| magic | `char[4]` | `"KBH1"` |
| W, H, version | `int32` ×3 | version 0 = 只有影像（B0）；2 = 含統計 |
| status | `int8[W*H]` | 0 = 陰影，1 = 天空 |
| brightness | `double[W*H]` | 天空亮度 |
| steps | `int32[W*H]` | 被接受的積分步數（= 這個像素的成本） |
| evals | `int32[W*H]` | 導數評估次數（RK4 = 4 × steps；自適應方法含被拒絕的步） |
| steps_far / steps_mid | `int32[W*H]` | 離視界 > 100M / 10–100M 時走的步數 |
| h_rel | `double[W*H]` | 光線終點的 \|H\| ÷ Σ\|各項\|（守恆量誤差，0 = 完美） |

陣列都是 `y` 為列、`x` 為行（row-major），第 0 列是影像的第一列。

## 6. 實驗結果的存放

`eval/bench.py` 會建立 `results/<plan>/<YYYYmmdd-HHMM>_<label>/`：

- `runs.csv`：每一次執行一列（含所有 `RESULT` 欄位與 `rep` 編號）
- `summary.csv`：每個設定一列（中位數 / 最小 / 最大時間、加速比）
- `meta.json`：commit、是否有未 commit 的修改、CPU、GPU、電源計畫、編譯器、解析度、重複次數

要放進報告的數字，一律從 `summary.csv` 來，並在報告裡寫出資料夾路徑。
