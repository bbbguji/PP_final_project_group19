# 協作規則

## 工作流程

```sh
git switch main && git pull                  # 1. 從最新的 main 開始
git switch -c gpu/persistent-threads         # 2. 開自己的分支：algo/…、cpu/…、gpu/…
# ...修改...
mingw32-make test                            # 3. 必須印出 ALL TESTS PASSED
git add -A && git commit -m "gpu: persistent threads with a work queue"
git push -u origin gpu/persistent-threads    # 4. 到 GitHub 開 Pull Request 到 main
```

- PR 說明寫三件事：**改了什麼、怎麼驗證、量到什麼數字**（附 `results/` 的路徑）。
- 至少一位組員看過、GitHub 上的 CI 檢查通過（綠勾），才能合併。
- 合併之後，其他人 `git switch main && git pull`，再把自己的分支 `git rebase main`。
- commit 訊息：`<組>: <做了什麼>`，例如 `algo: add RK45 with error control`、`cpu: pin threads to P-cores`。

## 不能改的東西

這些是所有比較的基準，改了之後新舊結果就不能比。真的需要改，先在群組討論。

| 檔案 / 函式 | 為什麼 |
| --- | --- |
| `baseline/` | 原始程式，標準答案的來源 |
| `include/kerr.h` 的 `get_derivatives()` | 所有方法共用的物理公式。要更快的寫法請另寫新函式 |
| `include/integrators/original_rk4.h` 的 `OriginalRK4` | B1 和原始程式每個位元都一樣，靠的就是它 |
| `include/trace.h` 的相機、終止條件、天空顏色 | 改了，影像就和原始程式不同 |
| `Makefile` 的 `-ffp-contract=off` | 拿掉的話，CPU 版本的最後一位會不同 |

## 東西放哪裡

| 要新增 | 放哪裡 | 說明 |
| --- | --- | --- |
| 新的積分方法 | `include/integrators/` | [docs/roles/algo.md](docs/roles/algo.md) |
| 新的 OpenMP 策略 | `src/omp.cpp` 或 `src/omp_*.cpp` | [docs/roles/cpu.md](docs/roles/cpu.md) |
| 新的 CUDA kernel | `src/cuda/` | [docs/roles/gpu.md](docs/roles/gpu.md) |
| 新的實驗組合 | `eval/plans.py` | [docs/measuring.md](docs/measuring.md#新增實驗組合) |
| 正式實驗結果 | `results/`（`bench.py` 自動產生） | commit CSV 和 meta.json，不要 commit `.bin` |
| profiling 結論 | `profiling/<主題>/` | [docs/profiling.md](docs/profiling.md#6-寫成報告) |
| 草稿、暫存檔 | `results/_任何名字/` | 不會被 commit |

## 寫程式的規則

- 程式碼和註解用英文，文件用中文。
- 每個新程式都要：用 `include/common.h` 的 `parse_args` 讀共用參數、印一行 `RESULT key=value ...`、能用 `--out` 存結果檔（`write_kbh`）。
- 計時只包住計算本身，不含配置記憶體、存檔、印進度。
- `include/` 底下的程式碼也會在 GPU 上跑，所以不能用：`std::vector`、`new`/`malloc`、遞迴、例外、虛擬函式、`std::sin` 等（改用 `kerr::k_sin` 等）。
