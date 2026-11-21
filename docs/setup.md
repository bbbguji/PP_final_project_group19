# 安裝與編譯

## 1. 安裝工具（Windows）

| 工具 | 誰需要 | 怎麼裝 |
| --- | --- | --- |
| Git（含 Git Bash） | 所有人 | <https://git-scm.com>，安裝時選預設 |
| g++ 與 make（含 OpenMP） | 所有人 | 裝 [MSYS2](https://www.msys2.org)，開「MSYS2 UCRT64」視窗執行：<br>`pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make`<br>再把 `C:\msys64\ucrt64\bin` 加到系統 PATH |
| Python 3 + numpy + matplotlib | 所有人 | 裝 Python 後，在 repo 資料夾執行 `pip install -r requirements.txt` |
| CUDA Toolkit 12.x | GPU 組 | NVIDIA 官網 |
| Visual Studio 2022（勾「使用 C++ 的桌面開發」） | GPU 組 | Windows 上的 nvcc 要用它當主機編譯器 |
| Nsight Compute | GPU 組（實驗機） | CUDA 附的，或 NVIDIA 官網單獨下載 |

裝好後在 Git Bash 檢查：

```sh
g++ --version          # 13.x 以上
mingw32-make --version
python -c "import numpy, matplotlib; print('ok')"
```

## 2. 下載

```sh
git clone https://github.com/bbbguji/PP_final_project_group19.git
cd PP_final_project_group19
```

## 3. 編譯 CPU 程式

```sh
mingw32-make
```

產生三個執行檔（名稱見 [glossary.md](glossary.md)）：

| 執行檔 | 是什麼 |
| --- | --- |
| `bin/b0_ref.exe` | B0：原始程式（標準答案） |
| `bin/seq.exe` | B1：循序版 |
| `bin/omp.exe` | OpenMP 平行版 |

## 4. 確認正確

```sh
mingw32-make test
```

會在 80×45 的小圖上檢查：B1 和三種 OpenMP 版本的輸出必須和 B0 每個位元都一樣。最後印出 `ALL TESTS PASSED` 就對了，約 10 秒。**每次 push 前都要跑**。GitHub 也會自動跑一次（CI）。

## 5. 編譯 GPU 程式（GPU 組）

在一般的命令提示字元或 PowerShell 執行：

```bat
scripts\build_cuda.bat
```

產生 `bin\cuda_naive.exe`，和移除雙精度診斷的 `bin\cuda_naive_nodiag.exe`。

這個腳本處理了兩個 Windows 的坑：

- nvcc 需要 Visual Studio 的環境，腳本會自動找到並載入。
- **nvcc 遇到中文路徑會失敗**：有些 Big5 中文字的第二個位元組是 `\`，會被當成跳脫字元。腳本用 `subst` 把 repo 暫時對應到一個磁碟代號（例如 `K:`）再編譯。

新增 `.cu` 檔時，照 `naive.cu` 那一行，在腳本裡加一行 nvcc。

## 6. 跑一次看看

```sh
./bin/omp.exe --w 400 --h 225 --threads 16 --out results/_try/a.bin
python eval/plots.py costmap results/_try/a.bin results/_try/cost.png
```

每個程式最後都會印一行 `RESULT`，`time=` 是計算時間（秒）：

```
RESULT prog=omp algo=original W=400 H=225 threads=16 ... time=2.14 steps=107433620 imbalance=1.0002
```

`results/_` 開頭的資料夾不會被 commit，可以放心當草稿區。

## 常見問題

| 症狀 | 解法 |
| --- | --- |
| `mingw32-make: command not found` | PATH 沒加 `C:\msys64\ucrt64\bin`，加完要重開終端機 |
| Python 印中文出現亂碼或 `UnicodeDecodeError` | 終端機執行 `chcp 65001`；我們的腳本已處理大部分情況 |
| `nvcc fatal : Cannot find compiler 'cl.exe'` | 沒裝 Visual Studio 的「使用 C++ 的桌面開發」 |
| GPU 程式印出 `launch timed out`、畫面閃一下 | Windows TDR，見 [roles/gpu.md](roles/gpu.md#tdr為什麼要分段-launch) |
