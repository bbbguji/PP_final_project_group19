# Kerr 黑洞光線追蹤的平行化（PP-f26 第 19 組）

把一個旋轉黑洞（Kerr）的光線追蹤程式，用 **OpenMP（CPU）** 和 **CUDA（GPU）** 平行化，並研究三個問題：**CPU 負載平衡**、**GPU SIMT 分歧**、**浮點精度與數值方法**。原始程式來自 [andrealatella/Kerr-BH-RayTracing](https://github.com/andrealatella/Kerr-BH-RayTracing)。

![每個像素的計算成本](profiling/baseline/fig/costmap.png)

*每個像素是一條光線，顏色越深代表計算越久。成本最多差 39 倍，這就是平行化的難處。*

## 目前成果

1200×675，實驗機 i5-12600K + RTX 4060。加速比 = 循序版時間 ÷ 該版本時間。

| 版本 | 時間 | 加速比 | 說明 |
| --- | --- | --- | --- |
| 循序版（B1） | 204 s | 1× | 所有比較的基準 |
| 原作者的 OpenMP，16 執行緒 | 20.5 s | 10.0× | 被 E-core 拖慢 |
| GPU naive，FP64 | 17.5 s | 11.7× | 被雙精度運算卡住 |
| GPU naive，FP32 | 19.0 s | 10.8× | 被 33 條卡住的光線拖垮 |

為什麼是這些數字 → [baseline profiling 摘要](profiling/baseline/README.md)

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
