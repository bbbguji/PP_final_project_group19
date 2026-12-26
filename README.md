# Kerr 黑洞光線追蹤的平行化（PP-f26 第 19 組）

把一個旋轉黑洞（Kerr）的光線追蹤程式，用 **OpenMP（CPU）** 和 **CUDA（GPU）** 平行化，並研究三個問題：**CPU 負載平衡**、**GPU SIMT 分歧**、**浮點精度與數值方法**。原始程式來自 [andrealatella/Kerr-BH-RayTracing](https://github.com/andrealatella/Kerr-BH-RayTracing)。

![每個像素的計算成本](profiling/baseline/fig/costmap.png)

*每個像素是一條光線，顏色越深代表計算越久。成本最多差 39 倍，這就是平行化的難處。*

## 最終成果

1200×675，實驗機 i5-12600K + RTX 4060。加速比 = B1 時間 ÷ 該版本時間。完整分析見**期末報告**：[report/](report/)（PDF 由 GitHub Actions 的 `report` 自動產生，在 Actions 頁面下載 `report-pdf`）。

| 版本 | 時間 | 加速比 | 說明 |
| --- | --- | --- | --- |
| 循序版（B1） | 207.4 s | 1× | 原始程式，綁在一個 P-core |
| OpenMP RK4，16 執行緒 | 19.1 s | 10.9× | pixel、dynamic、chunk 1 |
| **CPU final**：OpenMP RK45，16 執行緒 | 4.57 s | 45× | 數值方法 × 平行化 |
| GPU RK45，FP64 | 1.16 s | 179× | 被雙精度運算單元限制 |
| **GPU final**：RK45，FP32 | 0.033 s | 6,210× | atol 1e-7、persistent threads、公式改寫；比 CPU final 快 137× |

所有版本的陰影判定都和 B1 完全相同（0 px 不同）。

重現最終版本（先照 [docs/setup.md](docs/setup.md) 編譯；GPU 計時前先跑一兩次暖機）：

```sh
mkdir -p results/_rk
# B1（正確性的參考答案，約 3.5 分鐘）
bin/seq --w 1200 --h 675 --out results/_rk/b1.bin
# CPU final
bin/omp --w 1200 --h 675 --algo rk45 --threads 16 --unit pixel --sched dynamic --chunk 1 --out results/_rk/cpu.bin
# GPU final（FP32；FP64 改成 --precision fp64 並拿掉 --atol）
bin/cuda_sched --w 1200 --h 675 --algo rk45_opt --precision fp32 --atol 1e-7 --out results/_rk/gpu.bin
# 和 B1 比較正確性：陰影判定有任何像素不同就失敗（exit 1）
python eval/validate.py --tol results/_rk/b1.bin results/_rk/cpu.bin --max-mismatch 0
python eval/validate.py --tol results/_rk/b1.bin results/_rk/gpu.bin --max-mismatch 0
```

期中的 baseline 數字和原因 → [baseline profiling 摘要](profiling/baseline/README.md)

## 開始使用

```sh
git clone https://github.com/bbbguji/PP_final_project_group19.git
cd PP_final_project_group19
mingw32-make            # 編譯 CPU 程式
mingw32-make test       # 印出 ALL TESTS PASSED 就對了
```

要先裝哪些工具、GPU 怎麼編譯 → [docs/setup.md](docs/setup.md)

## 你是哪一組？

| 組 | 先讀 | 你的工作 |
| --- | --- | --- |
| 演算法組 | [docs/roles/algo.md](docs/roles/algo.md) | 新的 ODE 解法：更少的步數、更便宜的每一步 |
| CPU 排程組 | [docs/roles/cpu.md](docs/roles/cpu.md) | OpenMP 排程：在 P-core + E-core 上把工作分好 |
| GPU 組 | [docs/roles/gpu.md](docs/roles/gpu.md) | CUDA：SIMT 分歧、FP32 / FP64 精度 |

每一組的頁面都包含：目前的數字、目標、要改哪些檔案、驗收標準，以及可以直接複製的指令。

## 所有文件

| 文件 | 內容 |
| --- | --- |
| [docs/setup.md](docs/setup.md) | 安裝、編譯、常見問題 |
| [docs/measuring.md](docs/measuring.md) | 怎麼驗證正確、怎麼量速度、評估工具一覽、結果檔格式 |
| [docs/profiling.md](docs/profiling.md) | 怎麼找出時間花在哪裡（gprof、Nsight Compute ⋯⋯） |
| [docs/glossary.md](docs/glossary.md) | 術語表：B0、B1、SIMT、occupancy ⋯⋯ |
| [CONTRIBUTING.md](CONTRIBUTING.md) | git 分支、PR、不能改的檔案 |
| [profiling/baseline/](profiling/baseline/README.md) | baseline profiling 的結果 |

## 目錄

```
baseline/        原始程式（不要改）
include/         光線追蹤的核心：物理公式、積分方法、命令列參數（CPU 和 GPU 共用）
src/             各版本的主程式：seq.cpp（循序）、omp.cpp（OpenMP）、cuda/（GPU）
eval/            評估工具：驗證、跑實驗、畫圖
scripts/         編譯 CUDA、重現 baseline 的腳本
profiling/       profiling 的結論（每個主題一個資料夾）
results/         正式實驗的計時表（bench.py 產生）
docs/            文件
```
