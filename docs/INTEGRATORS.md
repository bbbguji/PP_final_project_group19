# 怎麼加入新的積分方法（給演算法組）

## 你要寫的東西

一個「每條光線用一次」的類別模板，只要兩個函式：

```cpp
// include/integrators/my_method.h
#pragma once
#include "original_rk4.h"   // 拿到 kerr.h、rk4_step、step_size_original

namespace kerr {

template <typename Real>
struct MyMethod {
    Real h;  // 可以放每條光線自己的狀態，例如目前的步長

    // 光線開始積分前呼叫一次
    KERR_HD void init(const State<Real>& s, const Ctx<Real>& c) { h = Real(1.0); }

    // 前進「一個被接受的步」，回傳這一步用了幾次 get_derivatives（含被拒絕的嘗試）
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        // c.M, c.a, c.r_horizon 可以用
        // ... 你的方法 ...
        return 4;
    }
};

}  // namespace kerr
```

然後在 `include/algos.h`：

```cpp
#include "integrators/my_method.h"
...
#define KERR_FOR_EACH_ALGO(X)       \
    X("original", OriginalRK4)      \
    ...                             \
    X("my_method", MyMethod)
```

重新編譯後，`seq`、`omp`、`cuda_naive` 全部都能用 `--algo my_method`。

## 規則

- **不要改** `OriginalRK4`、`get_derivatives()`。想要更快的導數（例如共用 `1/Delta`、用 `sincos`），請寫新函式，例如 `get_derivatives_fast()`，在你的積分器裡呼叫。
- 終止條件（掉進視界、飛出 r = 2000）在 `trace.h`，每一步之後檢查，你不用處理。
- 程式碼要能在 GPU 上跑：不能用 `std::vector`、`new`、遞迴、例外、`std::sin`（用 `k_sin`、`k_cos`、`k_sqrt`、`k_abs`、`k_pow`）。
- `Real` 可能是 `double` 或 `float`；常數寫成 `Real(0.5)`，不要寫 `0.5`（會讓 FP32 版本偷偷變成雙精度）。
- `trace.h` 依 `s.r` 統計 `steps_far`（離視界 > 100M）、`steps_mid`（10–100M）；你不用處理，但可以拿來看你的方法省在哪裡。

## 怎麼評估你的方法

標準答案不是 B0（它本身就有數值誤差），而是 **參考解 `--algo ref8`**：同樣的 RK4，步長縮小 8 倍（誤差約小 8⁴ ≈ 4000 倍）。我們用 `ref4` 和 `ref8` 的差距確認參考解已經收斂。

```sh
# 1. 參考解與你的方法（400x225，用 16 執行緒加速；--algo original 以外不保證逐位元相同，這沒關係）
./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --chunk 1 --algo ref8      --out results/_a/ref8.bin
./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --chunk 1 --algo original  --out results/_a/orig.bin
./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --chunk 1 --algo my_method --out results/_a/mine.bin

# 2. 準確度：和參考解比（陰影判定不一致像素、亮度誤差、步數、守恆量）
python eval/validate.py results/_a/ref8.bin results/_a/orig.bin --tol
python eval/validate.py results/_a/ref8.bin results/_a/mine.bin --tol
python eval/shadow_curve.py results/_a/mine.bin      # 陰影邊界和解析解差幾個像素

# 3. 速度：循序時間（演算法加速 = B1 時間 / 你的循序時間）
./bin/seq.exe --w 400 --h 225 --algo original
./bin/seq.exe --w 400 --h 225 --algo my_method
```

一個方法「比較好」的判斷標準（報告就照這個表呈現）：

| 指標 | 原始 RK4 | 你的方法 | 要求 |
| --- | --- | --- | --- |
| 循序時間（1200×675） | B1 | ? | 越小越好 |
| 總步數 / 總導數評估次數 | 見 baseline 報告 | ? | 越小越好 |
| 與 ref8 的陰影判定不一致像素 | 見 baseline 報告 | ? | **不能比原始 RK4 差** |
| 陰影邊界與解析解的距離 | 見 baseline 報告 | ? | 不能比原始 RK4 差 |
| \|H\| 守恆量中位數 | 見 baseline 報告 | ? | 同數量級或更好 |

另外請一起回報「最大步數 / 平均步數」：它決定負載不平衡的程度，CPU 和 GPU 組會用到。
