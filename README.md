# Kerr 黑洞光線追蹤的平行化（PP-f26 第 19 組）

我們把一個 Kerr（旋轉）黑洞的光線追蹤程式平行化，並研究三件事：
**CPU 的負載平衡**、**GPU 的 SIMT 分歧**、**浮點精度與數值方法**。
起點是 [andrealatella/Kerr-BH-RayTracing](https://github.com/andrealatella/Kerr-BH-RayTracing)（`baseline/`）。

> 第一次來？照著「[十分鐘上手](#十分鐘上手)」做一次，再讀「[分工與你該改哪些檔案](#分工與你該改哪些檔案)」。

---

## 這個程式在算什麼（一分鐘版）

- 影像每個像素對應一條光線。程式從相機出發，**反向**沿著彎曲時空積分這條光線（解 8 個常微分方程，用 RK4）。
- 光線掉進黑洞 → 黑色（陰影）；飛到很遠 → 依方向畫上背景格紋。
- **每個像素互相獨立**，所以很好平行化；但**每個像素的成本差非常多**：平均 1194 步，最貴的 46614 步（39 倍）。貴的像素集中在「光子環」（陰影邊緣）與影像中央那條垂直線（經過極點的光線）。這就是負載不平衡與 GPU 分歧的來源。

成本熱圖（越深越貴）：

![cost map](profiling/baseline/fig/costmap.png)

---

## 十分鐘上手

### 0. 需要的工具（Windows）

| 工具 | 用途 | 怎麼裝 |
| --- | --- | --- |
| Git + Git Bash | 版本控制、跑 `.sh` 腳本 | <https://git-scm.com> |
| MSYS2 的 g++（含 OpenMP） | 編譯 CPU 程式 | 安裝 [MSYS2](https://www.msys2.org) 後在 UCRT64 終端機執行 `pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make`，並把 `C:\msys64\ucrt64\bin` 加入 PATH |
| Python 3 + numpy + matplotlib | 驗證、畫圖、跑實驗 | `pip install -r requirements.txt` |
| （只有 GPU 組）CUDA 12.x + Visual Studio 2022「使用 C++ 的桌面開發」 | 編譯 CUDA 程式 | NVIDIA / Microsoft 官網 |

### 1. 編譯

```sh
mingw32-make            # 產生 bin/b0_ref.exe  bin/seq.exe  bin/omp.exe
scripts\build_cuda.bat  # (GPU 組) 產生 bin/cuda_naive.exe
```

### 2. 跑一次、驗證正確

```sh
mingw32-make test       # 80x45 小圖：B1 與 3 種 OpenMP 版本必須和原始程式逐位元相同 → ALL TESTS PASSED
```

### 3. 跑一張圖、看結果

```sh
./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --sched dynamic --chunk 1 --out results/_my/a.bin
python eval/plots.py costmap results/_my/a.bin results/_my/cost.png
```

每個程式都會印出一行 `RESULT key=value ...`，例如：

```
RESULT prog=omp algo=original W=400 H=225 threads=16 sched=dynamic chunk=1 unit=pixel ... time=2.14 steps=107433620 imbalance=1.0002
```

`time` 是純計算時間（不含寫檔），單位秒。

---

## 分工與你該改哪些檔案

| 角色 | 研究問題 | 主要改的檔案 | 不要動的檔案 |
| --- | --- | --- | --- |
| **演算法組**（解 ODE 的方法） | 用更少步數 / 更便宜的步，得到一樣準的結果 | 新增 `include/integrators/<你的方法>.h`，在 `include/algos.h` 登記一行 | `OriginalRK4`、`get_derivatives()`（要改就另寫新函式） |
| **CPU 排程組**（OpenMP） | 工作怎麼分配，才能在 P-core + E-core 上接近理想擴展 | `src/omp.cpp`（或新增 `src/omp_*.cpp`）、`eval/plans.py` | `include/` 的數值部分 |
| **GPU 組**（CUDA） | 光線怎麼對應到執行緒、FP32/FP64、persistent threads | `src/cuda/*.cu`、`scripts/build_cuda.bat`、`eval/plans.py` | `include/` 的數值部分 |

**演算法怎麼流到 CPU / GPU：** 演算法組把新方法登記成 `--algo <名字>` 之後，CPU 和 GPU 的程式**不用改任何一行**，加上 `--algo <名字>` 就會用新方法。目前 CPU / GPU 先用 `--algo original`（原始演算法）做實驗；演算法組確認新方法更好之後，再一起重跑。

---

## 四個 baseline 版本（所有「快幾倍」都要說清楚是跟誰比）

| 版本 | 是什麼 | 怎麼跑 | 用途 |
| --- | --- | --- | --- |
| **B0** | 原始程式，只改成可指定解析度、輸出二進位檔 | `bin/b0_ref.exe W H out.bin` | 標準答案影像 |
| **B1** | 我們的循序版，數值和 B0 逐位元相同，計時不含 I/O | `bin/seq.exe` | **所有加速比的分母** |
| **Orig-OMP** | 原作者的平行寫法（每 10 列一塊 dynamic） | `bin/omp.exe --unit row --sched dynamic --chunk 10` | 「比現成做法好多少」的比較對象 |
| **B2…** | 演算法組的新方法（循序） | `bin/seq.exe --algo <名字>` | 「只改演算法能快多少」，另外報告 |

- 平行加速比 = B1 時間 ÷ 平行版時間（同解析度、同 `--algo`）。
- CPU 版本加 `--algo original` 時必須和 B0 **逐位元相同**；GPU、FP32、新演算法則改用容許誤差比對（見 [docs/EVALUATION.md](docs/EVALUATION.md)）。

---

## 目錄導覽

```
baseline/            原始程式（不修改）與 B0 參考版
include/
  kerr.h             物理：狀態、參數、Hamilton 方程式（get_derivatives，凍結）
  trace.h            追一條光線：相機、終止條件、天空著色（呼叫可替換的積分器）
  integrators/       積分器。original_rk4.h = 原始 RK4（凍結）+ 參考解 ref2/ref4/ref8
  algos.h            --algo 名稱 → 積分器 的登記表
  common.h           命令列參數、計時、輸出檔格式
src/
  seq.cpp            B1 循序版
  omp.cpp            OpenMP 各種排程（CPU 組）
  cuda/naive.cu      GPU baseline：一個 thread 一個像素（GPU 組）
eval/                評估工具（見下表）
profiling/
  HOWTO.md           怎麼做 profiling（每個人都能做的 + 只有實驗機能做的）
  run_baseline.sh    一鍵重現 baseline profiling
  baseline/REPORT.md baseline profiling 結果與結論  ← 開工前必讀
results/             正式實驗結果（CSV + meta.json + 圖，要 commit）
docs/                EVALUATION.md（指標與格式）、INTEGRATORS.md（怎麼加演算法）、GPU_NOTES.md
scripts/build_cuda.bat
```

### 評估工具 `eval/`

| 指令 | 做什麼 |
| --- | --- |
| `python eval/validate.py REF.bin TEST.bin` | 逐位元比對（CPU 版本），PASS / FAIL |
| `python eval/validate.py REF.bin TEST.bin --tol` | 容許誤差報告：陰影判定不一致像素、亮度誤差、步數、守恆量 |
| `python eval/shadow_curve.py OUT.bin [--plot f.png]` | 陰影邊界和解析解（Bardeen 1973）的距離 |
| `python eval/simt.py OUT.bin [--block 8x8]` | 由步數圖估計 GPU 的 SIMT 效率 |
| `python eval/plots.py costmap/regions/scaling/threads ...` | 報告用的圖 |
| `python eval/bench.py --plan <名字> --w 1200 --h 675 --reps 5` | 跑一組正式實驗，結果寫到 `results/<plan>/<日期>_<label>/` |

---

## 正式量測的規則

1. **正式數據只在實驗機上量**（i5-12600K + RTX 4060）。組員在自己電腦開發、驗證，push 之後由實驗機執行 `eval/bench.py`。
2. 量測前：電源計畫設為「高效能」、插電、關掉其他程式。`bench.py` 會自動記錄電源計畫、CPU、GPU、commit。
3. 每個設定先暖機 1 次，再跑 `--reps 5` 次取中位數，並記錄最小值和最大值。
4. 主實驗用 **1200×675**（原作者設定）；開發和大範圍掃描用 400×225；GPU 另加 1920×1080。
5. commit 之後再量（`meta.json` 裡的 `git_dirty` 必須是 `false`），這樣每個數字都能追溯到程式版本。

---

## 協作規則（摘要，詳見 [CONTRIBUTING.md](CONTRIBUTING.md)）

- 每人一條分支：`algo/...`、`cpu/...`、`gpu/...`；透過 Pull Request 合併到 `main`。
- `main` 必須通過 CI（GitHub Actions 會自動跑 `make test`）。
- **不要修改** `OriginalRK4`、`get_derivatives()`、`trace.h` 的數值部分、`baseline/`。
- 實驗結果放 `results/`，profiling 結論寫進 `profiling/<主題>/REPORT.md`。
