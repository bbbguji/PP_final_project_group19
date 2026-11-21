# results/：正式實驗的計時表

每個資料夾由 `eval/bench.py` 自動產生：`results/<實驗組合>/<日期時間>_<label>/`，裡面有 `summary.csv`（報告用的數字）、`runs.csv`（每次執行）、`meta.json`（機器與 commit）。說明見 [docs/measuring.md](../docs/measuring.md#用-benchpy-跑一組實驗)。

`_` 開頭的資料夾是草稿區，不會被 commit。
