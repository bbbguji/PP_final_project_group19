# 怎麼驗證正確、怎麼量速度

報告裡每一個數字都要說得出兩件事：**跟誰比**、**怎麼量的**。這份文件是三組共用的規則。

## 1. 驗證正確：三種標準

先看你的版本屬於哪一種，再用對應的指令：

| 你的版本 | 標準 | 指令 | 通過條件 |
| --- | --- | --- | --- |
| CPU 程式 + `--algo original`（CPU 組的所有版本） | **每個位元都和 B0 一樣** | `python eval/validate.py B0.bin 你的.bin` | 印出 `PASS` |
| GPU 程式、FP32、新的積分方法 | **誤差在容許範圍內** | `python eval/validate.py 參考.bin 你的.bin --tol` | 見下表 |
| 任何版本 | **物理上正確** | `python eval/shadow_curve.py 你的.bin` | 陰影邊界和解析解平均差 < 1 像素 |

**為什麼 CPU 版本要求每個位元都一樣？** 像素彼此獨立，平行化只改變「誰算、什麼時候算」，不改變「怎麼算」。只要有一個像素不同，就一定是 bug（例如 race condition）。

**為什麼 GPU 不行？** GPU 的 `sin`/`cos` 實作和 CPU 不同，最後幾位會差（亮度誤差約 1e-12），這是正常的。

`--tol` 模式的報告怎麼看：

| 報告的欄位 | 意思 | 原始 RK4 對 ref8 的值（目標：不能更差） |
| --- | --- | --- |
| `shadow/sky mismatch` | 有幾個像素「是不是黑洞」判斷不同。**最重要** | 0 px |
| `brightness error RMSE` | 背景亮度的平均誤差 | 1.5e-4 |
| `>1e-2 in N px` | 亮度誤差超過 1 % 的像素數 | 2 px（400×225） |
| `|H|rel median` | 守恆量誤差的中位數 | 3.3e-9 |
| `steps total` | 總步數（成本） | 107 M（400×225） |

**要評估準確度，參考答案用 `--algo ref8`，不是 B0。** B0 本身也有數值誤差。ref8 和 ref4 的差距只有 1e-5，表示 ref8 已經夠準。

## 2. 量速度

| 指標 | 定義 |
| --- | --- |
| 時間 | 每個程式的 `RESULT` 行的 `time=`：只包含計算，不含配置記憶體、存檔、暖機 |
| **平行加速比** | B1 時間 ÷ 你的時間（同解析度、同 `--algo`）。**報告裡的「快幾倍」一律是這個** |
| 演算法加速比 | B1 時間 ÷ 新演算法的**循序**時間（`seq.exe --algo 新方法`） |
| 吞吐量 | 總步數 ÷ 時間（steps/s） |

### 正式量測的規則

1. **正式數據只在實驗機量。** 組員在自己的電腦開發、驗證，push 之後由實驗機跑。
2. 量之前：電源計畫設為「高效能」、插電、關掉其他程式。
3. 每個設定先暖機 1 次，再跑 5 次取**中位數**，同時記錄最小值和最大值。
4. 解析度：主實驗 **1200×675**（原作者的設定）；開發時用 400×225；GPU 另外加 1920×1080。
5. **先 commit 再量**，結果才能對應到程式版本（`meta.json` 的 `git_dirty` 要是 `false`）。
6. **B1（加速比的分母）固定在 P-core 上跑**。`bench.py` 會自動處理，見下面的說明。

### 為什麼 B1 要綁在 P-core

i5-12600K 有兩種核心：P-core（邏輯 CPU 0–11）和比較慢的 E-core（12–15）。單執行緒的程式如果不指定，Windows 每次排的位置不一定一樣。實測 400×225 的 B1：

| B1 跑在哪 | 時間 |
| --- | --- |
| 綁 P-core（CPU 0） | 23.2 s |
| 綁 E-core（CPU 12） | 55.2 s |
| 不指定（這次被排到 E-core） | 53.4 s |

分母慢了 2.4 倍，所有加速比就會被灌水 2.4 倍（曾經在 1200×675 量到 B1 = 511 s，正常是約 204 s）。所以 `bench.py` 把 B1 固定在 CPU 0，也像其他指令一樣暖機 1 次、重複多次取中位數。`meta.json` 會記下綁在哪個 CPU（`seq_cpu`）和每一次的時間（`t_seq_runs`）。

**plan 裡的指令不會被綁核**，包括 `omp --threads 1`。多執行緒程式被 Windows 排到哪種核心、怎麼移動，本身就是 CPU 組要研究的現象。如果要比較單執行緒的數字，要注意這一點。

### 用 bench.py 跑一組實驗

```sh
python eval/bench.py --list                                        # 列出所有實驗組合（plan）
python eval/bench.py --plan baseline_cpu --w 1200 --h 675 --reps 5 --label 說明文字
```

| 參數 | 意思 |
| --- | --- |
| `--plan` | 要跑哪一組（定義在 `eval/plans.py`，可以自己加） |
| `--reps` | 每個設定跑幾次（正式 = 5） |
| `--label` | 結果資料夾名稱的後綴 |
| `--check` | 順便用 `validate.py` 檢查每個結果 |
| `--no-seq` | 不重跑 B1（只想快速比較時用；加速比會變成空的） |
| `--seq-cpu` | B1 綁在哪個邏輯 CPU（預設 0，是 P-core；`-1` = 不綁） |
| `--seq-reps` | B1 跑幾次（預設和 `--reps` 一樣）。1200×675 的 B1 每次約 3.5 分鐘，嫌久可以用 3 |

`bench.py` 會先跑 B1 當分母（綁 P-core、暖機 1 次、取中位數），再跑 plan 裡每個指令，最後建立：

```
results/<plan>/<日期時間>_<label>/
  summary.csv   每個設定一列：中位數 / 最小 / 最大時間、加速比   ← 報告用的數字從這裡來
  runs.csv      每一次執行一列（所有 RESULT 欄位）
  meta.json     commit、有沒有未 commit 的修改、CPU、GPU、電源計畫、編譯器
```

這三個檔要 commit。`.bin` 檔很大，不會被 commit。

### 新增實驗組合

在 `eval/plans.py` 寫一個函式，回傳要跑的指令列表，再加進 `PLANS`。照現有的 `omp_sweep` 改最快。

## 3. 評估工具一覽

全部在 `eval/`，加 `-h` 看完整參數。

| 指令 | 做什麼 |
| --- | --- |
| `validate.py REF.bin TEST.bin [--tol]` | 驗證正確（見第 1 節） |
| `shadow_curve.py OUT.bin [--plot 圖.png]` | 陰影邊界和解析解的距離 |
| `bench.py --plan 名稱 ...` | 跑一組正式實驗（見第 2 節） |
| `simt.py OUT.bin [--block 8x8]` | 用步數圖估計 GPU 的 SIMT 效率（不需要 GPU） |
| `plots.py costmap OUT.bin 圖.png` | 每個像素的成本熱圖 |
| `plots.py regions OUT.bin 圖.png` | 步數花在離黑洞多遠的地方 + 步數分布 |
| `plots.py scaling summary.csv 圖.png` | 加速比對執行緒數 |
| `plots.py threads 執行緒.csv 圖.png` | 每個執行緒的忙碌時間（P-core / E-core 不同顏色） |
| `kbh.py` | 讀結果檔的函式庫：`from kbh import load` |

## 4. 結果檔（KBH1）

每個程式用 `--out 檔名.bin` 存成同一種格式，用 `eval/kbh.py` 讀：

```python
import sys; sys.path.insert(0, "eval")
from kbh import load
d = load("a.bin")          # d["steps"] 是 H×W 的 numpy 陣列
```

| 欄位 | 型別 | 意思 |
| --- | --- | --- |
| `W`, `H` | int | 解析度 |
| `status` | int8 | 0 = 陰影（掉進黑洞），1 = 天空 |
| `brightness` | double | 背景亮度 |
| `steps` | int32 | 積分步數 = **這個像素的成本** |
| `evals` | int32 | 導數評估次數（RK4 = 4 × steps；自適應方法包含被拒絕的嘗試） |
| `steps_far` / `steps_mid` | int32 | 離黑洞 > 100M / 10–100M 時走的步數 |
| `h_rel` | double | 守恆量誤差 \|H\|（0 = 完美） |

檔案結構（給要用 C++ 讀的人）：`"KBH1"` + int32 `W, H, version`，接著依序是上面每個陣列（`W*H` 個，row-major）。version 0（B0）只有 `status` 和 `brightness`。
