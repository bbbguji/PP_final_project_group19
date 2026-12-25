# 期末報告（ACM sigconf，英文，4–8 頁）

## 怎麼改

1. 在 GitHub 網頁上切到 `report/final` 分支，打開 `report/sections/` 裡你負責的檔案，按鉛筆圖示直接修改，再按 **Commit changes**。
2. 約 1–2 分鐘後，到 repo 的 **Actions** 分頁，點最新一次的 `report`，在頁面最下面的 **Artifacts** 下載 `report-pdf`，裡面就是編好的 PDF。
3. 如果編譯失敗（紅色叉叉），點進去看 `build PDF` 那一步的錯誤訊息。頁數超過 8 頁也會失敗。

想在自己電腦上編譯：裝 [Tectonic](https://tectonic-typesetting.github.io/)（單一執行檔，不用裝 TeX Live），在 `report/` 執行 `tectonic main.tex`。也可以用一般的 TeX Live：`latexmk -pdf main.tex`。

## 檔案分工

| 檔案 | 內容 | 主要負責 |
| --- | --- | --- |
| `main.tex` | 標題、作者、各節的順序 | 全部 |
| `sections/00-abstract.tex` | 摘要（100 字以內） | 全部 |
| `sections/01-introduction.tex` | 簡介、貢獻 | 全部 |
| `sections/02-solution.tex` | 問題、baseline、**數值方法**、和 proposal 的差異 | 數值方法 |
| `sections/03-parallelization.tex` | 平行化設計：CPU（3.1）、GPU（3.2） | CPU、GPU |
| `sections/04-methodology.tex` | 實驗環境、計時、正確性 | 全部 |
| `sections/05-results.tex` | 結果：CPU（5.1）、GPU（5.2）、總結（5.3） | CPU、GPU |
| `sections/06-related.tex` | 相關研究 | 全部 |
| `sections/07-contributions.tex` | 分工 | 每人改自己那行 |
| `sections/08-conclusion.tex` | 結論、未來方向 | 全部 |
| `references.bib` | 參考文獻 | 全部 |
| `fig/` | 圖（從期末簡報取出） | |

## 規則

- 紅色的 `[TODO: ...]` 是需要隊友確認或補的地方，寫法是 `\todo{...}`。**繳交前全部要刪掉。**
- `\todo{}` 和正文都只能用英文（字型沒有中文字）。
- 數字要和簡報、`results/` 裡的資料一致；改數字時請一起改所有出現的地方（摘要、結論常常也有）。
- 一個句子一行，這樣兩個人改同一個檔案比較不會衝突。
