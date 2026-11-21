# 演算法組：用更少的計算得到一樣準的影像

## 你的目標

設計新的 ODE 解法（或更快的導數計算），讓**循序版**變快，影像的準確度不能變差。新方法登記之後，CPU 組和 GPU 組加上 `--algo 你的方法` 就能直接使用。

## 現在的狀況（baseline 數字）

| 項目 | 值 | 出處 |
| --- | --- | --- |
| B1 循序時間（1200×675） | **204 s** | [baseline cpu.md](../../profiling/baseline/cpu.md) |
| 總步數 / 導數評估次數（1200×675） | 9.67 億 / 38.7 億 | 同上 |
| 時間花在 `sin`/`cos` | **約 60 %** | [baseline cost.md](../../profiling/baseline/cost.md#時間花在哪個函式) |
| 時間花在 `get_derivatives` 其餘的算術（約 30 個除法） | 約 29 % | 同上 |
| 離黑洞 > 100M 時走的步數（時空幾乎平坦） | **38 %** | [baseline cost.md](../../profiling/baseline/cost.md#步數花在離黑洞多遠的地方) |
| 原始 RK4 對 ref8：陰影判定不同的像素 | 0 | [baseline accuracy.md](../../profiling/baseline/accuracy.md) |
| 原始 RK4 對 ref8：亮度 RMSE | 1.5e-4 | 同上 |

**解讀：** 原始方法的準確度還有餘裕，所以可以犧牲一點精度換速度。可以從兩方面下手：

1. **每一步更便宜**：用 `sincos` 一次算出兩個值，或由 sin²θ 推出 cos²θ；共用重複的除法。
2. **步數更少**：自適應步長（例如 RK45 Dormand–Prince 的誤差控制），或在遠處用更大的步長。

## 要改哪些檔案

| 動作 | 檔案 |
| --- | --- |
| 新增 | `include/integrators/你的方法.h` |
| 登記一行 | `include/algos.h` 的 `KERR_FOR_EACH_ALGO` |
| **不要改** | `get_derivatives()`、`OriginalRK4`。想要更快的導數就另寫一個 `get_derivatives_fast()` |

## 怎麼寫一個新方法

一條光線用一個物件，只要寫兩個函式：

```cpp
// include/integrators/my_method.h
#pragma once
#include "original_rk4.h"   // 拿到 kerr.h、rk4_step、step_size_original

namespace kerr {

template <typename Real>
struct MyMethod {
    Real h;  // 每條光線自己的狀態，例如目前的步長

    // 光線開始前呼叫一次
    KERR_HD void init(const State<Real>& s, const Ctx<Real>& c) { h = Real(1.0); }

    // 前進一個「被接受的」步。回傳這一步呼叫了幾次導數（含被拒絕的嘗試）
    KERR_HD int step(State<Real>& s, const Ctx<Real>& c) {
        // 可用：c.M（質量）、c.a（自旋）、c.r_horizon（視界半徑）
        // ...
        return 4;
    }
};

}  // namespace kerr
```

在 `include/algos.h` 登記：

```cpp
#include "integrators/my_method.h"
#define KERR_FOR_EACH_ALGO(X)       \
    X("original", OriginalRK4)      \
    ...                             \
    X("my_method", MyMethod)
```

重新 `mingw32-make` 後，`seq`、`omp`、`cuda_naive` 都能用 `--algo my_method`。

規則：

- 判斷光線結束（掉進黑洞、飛到遠方）是 `trace.h` 負責，你不用處理。
- **程式碼要能在 GPU 上跑**：不能用 `std::vector`、`new`、遞迴、例外、`std::sin`。數學函式用 `k_sin`、`k_cos`、`k_sqrt`、`k_abs`、`k_pow`。
- `Real` 可能是 `double` 或 `float`。常數要寫成 `Real(0.5)`，不能寫 `0.5`，否則 FP32 版本會偷偷變成雙精度。

## 驗收：一個方法「比較好」的標準

```sh
mkdir -p results/_a
# 1. 參考答案與兩個方法（400×225，用 16 執行緒加速）
for m in ref8 original my_method; do
  ./bin/omp.exe --w 400 --h 225 --threads 16 --unit pixel --chunk 1 --algo $m --out results/_a/$m.bin
done
# 2. 準確度
python eval/validate.py results/_a/ref8.bin results/_a/original.bin  --tol
python eval/validate.py results/_a/ref8.bin results/_a/my_method.bin --tol
python eval/shadow_curve.py results/_a/my_method.bin
# 3. 速度（循序）
./bin/seq.exe --w 400 --h 225 --algo original
./bin/seq.exe --w 400 --h 225 --algo my_method
```

報告就照這張表：

| 指標 | 原始 RK4 | 你的方法 | 要求 |
| --- | --- | --- | --- |
| 循序時間 | B1 | ? | 越小越好 |
| 總步數 / 導數評估次數 | 107 M / 430 M（400×225） | ? | 越小越好 |
| 對 ref8：陰影判定不同的像素 | 0 | ? | **必須是 0** |
| 對 ref8：亮度 RMSE | 1.5e-4 | ? | 不能明顯變大 |
| 陰影邊界與解析解的平均距離 | 0.305 px | ? | 不能變大 |
| 最大步數 ÷ 平均步數 | 39 | ? | 回報即可。CPU、GPU 組要用 |

驗證的詳細規則見 [measuring.md](../measuring.md)。
