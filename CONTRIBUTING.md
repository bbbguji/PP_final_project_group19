# 協作規則

## 分支與合併

1. `main` 永遠可以編譯、而且通過 `mingw32-make test`。
2. 每個人從 `main` 開自己的分支，名稱用角色開頭：
   - `algo/rk45-adaptive`、`cpu/lpt-schedule`、`gpu/persistent-threads`
3. 做完一個段落就開 Pull Request（PR）到 `main`。PR 說明寫三件事：**改了什麼、怎麼驗證、量到什麼數字**（附 `results/` 路徑）。
4. 至少一位組員看過再合併。CI（GitHub Actions）必須是綠的。
5. 合併後其他人 `git pull`（或 `git rebase main`）同步。

```sh
git switch main && git pull
git switch -c gpu/persistent-threads
# ... 修改、測試 ...
git add -A && git commit -m "gpu: persistent threads with warp-level work queue"
git push -u origin gpu/persistent-threads   # 然後到 GitHub 開 PR
```

## 不能改的東西（改了會破壞比較的基準）

| 檔案 / 函式 | 原因 |
| --- | --- |
| `baseline/` | 原始程式與 B0，標準答案的來源 |
| `include/kerr.h` 的 `get_derivatives()` | 所有積分器共用；要更快的寫法請另寫新函式 |
| `include/integrators/original_rk4.h` 的 `OriginalRK4`、`rk4_step`、`step_size_original` | B1 與 B0 的逐位元相同靠它 |
| `include/trace.h` 的相機、終止條件、天空著色 | 改了影像就不能和 B0 比 |
| `Makefile` 的 `CXXFLAGS`（`-ffp-contract=off`） | 去掉會讓 CPU 版本最後一位不同 |

需要改這些時，先在群組討論。

## 新增東西的固定位置

| 要新增 | 放哪裡 | 還要做什麼 |
| --- | --- | --- |
| 新的積分方法 | `include/integrators/<名字>.h` | 在 `include/algos.h` 的 `KERR_FOR_EACH_ALGO` 加一行；見 [docs/INTEGRATORS.md](docs/INTEGRATORS.md) |
| 新的 OpenMP 策略 | `src/omp.cpp` 加選項，或新檔 `src/omp_<名字>.cpp` | 新檔要在 `Makefile` 加目標 |
| 新的 CUDA kernel | `src/cuda/<名字>.cu` | 在 `scripts/build_cuda.bat` 加一行 nvcc |
| 新的實驗組合 | `eval/plans.py` 加一個函式 | 加進 `PLANS` |
| 實驗結果 | `results/<plan>/<日期>_<label>/`（`bench.py` 自動產生） | commit CSV、meta.json、圖；不要 commit `.bin` |
| profiling 結論 | `profiling/<主題>/REPORT.md` + `fig/` | 寫清楚用哪個 commit、什麼指令 |

## 程式規範

- 程式碼與註解用英文，文件用中文。
- 每個新程式都要：接受共用參數（`--w --h --algo --out --label`）、印出一行 `RESULT key=value ...`、能用 `--out` 寫出 KBH1 檔。
  直接用 `include/common.h` 的 `parse_args` 與 `write_kbh` 即可。
- 計時只包住計算本身，不含配置記憶體、寫檔、印進度。
- 會在 GPU 上跑的程式碼（`include/` 底下全部）不能用：`std::vector`、`new/malloc`、遞迴、例外、虛擬函式、`std::` 數學函式（用 `kerr::k_sin` 等包裝）。

## Commit 訊息

`<角色>: <做了什麼>`，例如 `algo: add RK45 with Dormand–Prince error control`、`cpu: pin threads to P-cores`。
