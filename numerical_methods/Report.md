---
title: <center> Accelerating Kerr Black Hole Ray Tracing through Numerical Integration Optimization </center>

---

# <center> Accelerating Kerr Black Hole Ray Tracing through Numerical Integration Optimization </center>


## 研究背景與目標

本研究探討 Kerr Black Hole Ray Tracing 中的數值積分成本，目標是在維持與原始程式相近的輸出結果下，縮短光線追蹤的執行時間。研究重點是單條光線的微分方程求解，包括積分器選擇、步長控制，以及狀態與方程式的簡化；CPU 執行緒排程、GPU 工作分配和 Ray 之間的負載平衡不在本研究範圍內。

原始程式將每個 Pixel 對應的光線表示為一個初始值問題：

$$
\frac{dS}{d\lambda}=F(S;M,a),\qquad S(0)=S_0(x,y)
$$

其中 $(S=(r,\theta,\phi,t,p_r,p_\theta,p_\phi,p_t))$為光子的位置與動量狀態，\(F\) 為由 Kerr Hamiltonian 推導的微分方程右側（Right-Hand Side, RHS）。原始程式以 `get_derivatives()` 計算 \(F\)，並使用 Classical Runge–Kutta 四階方法（RK4）反覆更新光子狀態，直到光線接近事件視界、到達遠方邊界，或碰到最大迭代次數。

由於本研究聚焦於**計算加速**，而非嚴格的數值方法誤差分析，因此採用原始 RK4（V0）作為**執行效能及輸出一致性**的比較基準。這項比較僅表示新方法與原始實作的結果是否接近，**不將 V0 視為已經驗證的精確物理解**。各版本皆以相同的輸入與執行環境進行測試，並在符合輸出一致性要求後比較速度。

## 實驗設定與評估方式

### 固定測試條件

| 項目 | 設定 | 說明 |
|---|---|---|
| 黑洞參數 | `M = 1.0`、`a = 0.999` | 所有版本使用相同 Kerr 時空 |
| 影像解析度 | `1200 × 675` | 共 **810,000 Rays** |
| 相機參數 | `R_CAM = 1000`、`THETA_CAM ≈ π/2`、`FOV = 22` | 沿用原始程式初始化方式 |
| 捕獲終止條件 | `r < R_HORIZON + 0.005` | 接近事件視界即停止追蹤 |
| 逃逸終止條件 | `r > 2000` | 以有限遠方邊界代表背景 |
| 最大步數 | `MAX_STEPS = 2,000,000` | 每條 Ray 的積分上限 |
| 浮點精度 | FP64 | 避免同時改變數值方法與精度型別 |
| 測試環境 | 待記錄 | 同一主機、編譯選項及執行緒設定 |
| 重複測量 | 每版本至少 5 次 | 以 Compute Time 中位數作為代表值 |

本研究以 **Compute Time** 作為主要效能指標，量測固定一組 Rays 的追蹤與積分計算時間，不將輸出資料檔、Python 繪圖及檔案轉換的時間納入。各版本使用相同的編譯環境、測試資料與平行設定，避免其他因素干擾積分方法的比較。正式測速與詳細統計可分開執行，以降低計數與資料寫入對計時的影響。

除了執行時間，亦記錄 **Total RHS Evaluations** 與 **Steps per Ray**，用以判斷加速是否來自減少積分步數或降低每步成本。對自適應積分器，另記錄 Accepted Steps 與 Rejected Steps；被拒絕的步驟雖不更新最終狀態，仍須計入 RHS 求值成本。

### 輸出一致性

本研究以原始 V0 的 Ray 分類與背景亮度作為工程上的輸出對照，使用下列指標檢查新版本是否在加速過程中產生明顯偏差。

| 指標 | 定義 | 比較意義 |
|---|---|---|
| **Classification Mismatch (%)** | 分類不同的 Pixels 數量 ÷ 總 Pixels 數量 × 100% | 黑洞陰影及逃逸範圍是否相近 |
| **Brightness MAE** | $(\frac{1}{N}\sum_i\lvert B_i^{\mathrm{new}}-B_i^{\mathrm{V0}}\rvert)$ | 背景亮度是否有明顯差異，亮度範圍為 0～1 |
| **Numerical Failures** | `Max-Steps`、`NaN/Inf`、`Invalid Initialization` 的數量 | 新方法是否引入額外數值失敗 |
| **Visual Comparison** | 原始圖片、新版本圖片及必要的差異圖 | 檢查陰影輪廓及背景是否出現可見異常 |



---

## Baseline RK4 (V0)

V0 完整保留原始程式的 Classical RK4 積分流程，作為後續版本的效能與輸出一致性基準。RK4 在每個積分步驟中執行四次 `get_derivatives()`，以四組導數的加權平均更新光子的狀態：

$$
\begin{aligned}
 k_1 &= F(S_n),\\
 k_2 &= F\!\left(S_n+\frac{h}{2}k_1\right),\\
 k_3 &= F\!\left(S_n+\frac{h}{2}k_2\right),\\
 k_4 &= F(S_n+hk_3),\\
 S_{n+1} &= S_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

V0 的步長並非固定，而是根據光子距離事件視界的徑向距離與靠近極點的程度，以原始程式中的手動規則選擇。這種設計能在特定區域縮小步長，卻不會直接根據數值誤差決定步長大小，因此仍有調整空間。

基準量測涵蓋固定影像中所有 Rays 的總執行時間、總 RK4 步數、RHS 求值次數與步數分布，並保存原始光線分類、背景亮度及渲染圖片，供後續版本比較。為避免把數值計算失敗誤判為黑洞捕獲，Ray 結束原因會在統計中個別列出。V0 本身相對於 V0 的分類差異與亮度誤差皆定義為零。

## RK4 with Fixed Step Size (V1)

V1 保留 Classical RK4 與相同的 Kerr 微分方程，只將原始的手動變步長規則改為固定步長 \(h\)。此版本的目的是觀察 V0 的步長選擇是否過度保守，以及單純調整步長能否降低總積分步數與執行時間。

固定步長會直接影響成本與輸出結果。較大的 \(h\) 通常能減少積分步數，但也可能使光線越過重要的軌道變化區域，造成不穩定或分類偏差；較小的 \(h\) 則可能提高一致性，卻增加運算量。因此 V1 嘗試固定步長比較 Compute Time、RHS Evaluations、Classification Mismatch 與 Brightness MAE。

V1 能建立「步長、計算量與輸出一致性」之間的基本關係，也提供後續自適應步長方法的對照。

## RK4 with Step Doubling (V2)

V2 在保留 RK4 主體的前提下，引入局部誤差估計與自適應步長控制。同一個積分區間分別使用一次完整步長 $h$ 及兩次半步長 $h/2$ 計算，透過兩組近似結果的差異判斷當前步長是否適合。對 Classical RK4 而言，兩次半步的各分量局部誤差可用下式近似估計：

$$
\delta_i\approx\frac{S_{h/2,h/2,i}-S_{h,i}}{15}
$$

### Error Normalization

由於 State 中各分量的物理意義及數值尺度不同，例如徑向座標 $r$、角度 $\theta$ 與動量 $p_r$，因此不能直接以絕對誤差的大小判斷當前步長是否適合。

為此，本實作引入 Relative Tolerance (`rtol`) 與 Absolute Tolerance (`atol`)，根據積分前後的狀態大小，定義各分量的容許誤差尺度：

$$
\mathrm{scale}_i=
\mathrm{atol}+
\mathrm{rtol}\cdot
\max\left(
|S_{n,i}|,\,
|S_{h/2,h/2,i}|
\right)
$$

其中 `rtol` 使容許誤差能夠隨狀態分量的大小調整，而 `atol` 則避免分量接近零時，容許誤差也趨近於零。

接著，針對與影像輸出相關的五個狀態分量 $(r,\theta,\phi,p_r,p_\theta)$，計算正規化後的均方根誤差（Weighted RMS Error）：

$$
E=\sqrt{
\frac{1}{5}
\sum_{i=1}^{5}
\left(\frac{\delta_i}{\mathrm{scale}_i}\right)^2
}
$$

透過正規化，可將不同尺度的局部誤差整合為單一無因次指標 $E$。當 $E\leq1$ 時，表示當前步驟符合整體局部誤差控制條件；當 $E>1$ 時，則表示目前步長過大，需要縮小步長並重新計算。

### Adaptive Step Size Control

取得正規化誤差 $E$ 後，除了判斷是否接受當前步驟，積分器還需要決定下一次積分應使用多大的步長。

由於 Classical RK4 的局部截斷誤差為 $O(h^5)$，在相同起始狀態及局部誤差係數近似不變的情況下，可將正規化誤差與步長的關係近似表示為：

$$
E(h)\approx Ch^5
$$

其中 $C$ 為與當前狀態及微分方程相關的局部誤差係數。因此，若將步長由 $h$ 調整為 $h_{\mathrm{new}}$，則新的誤差可近似表示為：

$$
E_{\mathrm{new}}\approx
E\left(\frac{h_{\mathrm{new}}}{h}\right)^5
$$

為了在滿足局部誤差控制條件的同時，盡可能使用較大的步長，令目標正規化誤差為 $E_{\mathrm{new}}=1$，可得：

$$
h_{\mathrm{new}}=hE^{-1/5}
$$

然而，由於上述誤差關係僅為近似估計，實際誤差可能隨光子狀態及軌跡變化而改變，因此加入 Safety Factor $0.9$，保留一定的誤差裕度：

$$
h_{\mathrm{new}}=h\cdot0.9E^{-1/5}
$$

此公式使積分器能夠在誤差較小時適當放大步長，在誤差較大時縮小步長。實際更新時，再根據當前步驟是否被接受，對步長調整比例施加不同的限制。

實際更新時，根據當前步驟是否被接受，分為以下兩種情況。

#### Accepted Step

當 $E\leq 1$ 且為有限數值時，接受兩次半步長所得的近似解，更新光子狀態，並計算下一次積分的步長調整比例：

$$
q=
\begin{cases}
5, & E=0,\\
\operatorname{clamp}(0.9E^{-1/5},0.2,5), & E>0.
\end{cases}
$$

若當前積分區間曾發生 Rejected Step，則額外限制 $q=\min(q,1)$，避免步長在縮小後立即重新放大。

下一次積分的步長為：

$$
h_{\mathrm{next}}=\operatorname{clamp}(hq,h_{\min},h_{\max})
$$

#### Rejected Step

當 $E>1$ 或誤差估計值為非有限數值時，拒絕當前步驟，保留原本的光子狀態，並縮小步長重新進行積分：

$$
q=
\begin{cases}
\operatorname{clamp}(0.9E^{-1/5},0.1,0.5),
& E\text{ is finite},\\
0.1, & \text{otherwise}.
\end{cases}
$$

$$
h_{\mathrm{retry}}=\max(h_{\min},hq)
$$

本實作設定初始步長 $h_{\mathrm{initial}}=5$、最小步長 $h_{\min}=10^{-8}$、最大步長 $h_{\max}=100$。若在最小步長下仍無法接受該步驟，或同一積分區間經過 100 次嘗試仍未成功，則終止積分並記錄為 `StepFailure`。

透過上述機制，積分器能夠在局部誤差較小的區域放大步長，並在誤差較大的區域縮小步長，在控制局部誤差的同時減少不必要的積分計算。

此方法可能在平滑區域減少不必要的小步，但每次步長嘗試所需的 RHS 求值次數也明顯增加。V2 因此以 Compute Time、Total RHS Evaluations、Accepted/Rejected Steps，以及與 V0 的輸出一致性評估自適應控制是否值得其額外成本。`rtol` 與 `atol` 在此作為控制器參數，而非不同方法共同的最終誤差指標。


## Dormand–Prince RK45 (V3)

V3 使用 Dormand–Prince RK45 取代 Classical RK4。此方法以 Embedded 5(4) Runge–Kutta 公式在同一組 Stage 計算中得到五階近似解與四階誤差估計，藉此控制積分步長。相較於 V2 需要以完整步與半步重複進行 RK4，Embedded 方法可共用較多導數求值，因而可能降低誤差控制的額外成本。

RK45 的每個步驟通常比原始 RK4 需要更多 RHS 計算，但若能根據局部誤差採取更大的有效步長，整條 Ray 的總求值次數仍可能下降。V3 採用與 V2 相同的誤差控制參數及步長更新策略，透過比較接受步數、拒絕步數、總 RHS 求值次數、執行時間及輸出一致性，分析 Embedded Runge–Kutta 公式相較於 Step Doubling 的計算效益。實作採用 FSAL（First Same As Last）導數重用，實際 RHS 次數需反映此最佳化效果。

V3 的主要比較對象為 V0 與 V2，藉此區分「使用自適應步長」與「採用更有效率的 Embedded RK 公式」兩種可能的加速來源。

### Adaptive Step Size Control

Dormand–Prince RK45 雖然採用五階近似解更新光子狀態，但其局部誤差估計是透過五階與四階近似解之間的差異取得，因此誤差估計值的主要階數仍為 $O(h^5)$：

$$
S_{n+1}^{(5)}-S_{n+1}^{(4)}=O(h^5)
$$

因此，V3 可以沿用 V2 的步長更新公式：

$$
h_{\mathrm{new}}=h\cdot 0.9E^{-1/5}
$$

V3 與 V2 共用相同的 Adaptive Step Size Controller，包括誤差正規化方式、Accepted / Rejected Step 判斷條件、Safety Factor、步長調整比例限制及重新嘗試機制。

兩者的主要差異在於局部誤差估計值 $E$ 的取得方式。V2 需要執行一次完整步長與兩次半步長的 RK4 積分，每次嘗試共需 12 次 RHS Evaluations；V3 則透過 Embedded Runge–Kutta 公式共用 Stage Derivatives，並搭配 FSAL 導數重用，使首次求值後的正常步長嘗試僅需 6 次新的 RHS Evaluations。

藉由維持相同的步長控制策略與誤差容許參數，可進一步觀察 Embedded Runge–Kutta 及 FSAL 對整體積分計算成本的改善效果。


## Reduced State and Equation Cost (V4)

V4 不再以替換積分公式或調整步長為主要手段，而是透過分析原始程式中 `get_derivatives()` 的輸入、輸出及狀態變數之間的依賴關係，減少不必要的計算與資料儲存。

### State Reduction

原始 `get_derivatives()` 接收目前的八維 State，並計算各分量對仿射參數的導數：

$$
S=(r,\theta,\phi,t,p_r,p_\theta,p_\phi,p_t)
$$

$$
F(S)=\frac{dS}{d\lambda}
=(\dot r,\dot\theta,\dot\phi,\dot t,
\dot p_r,\dot p_\theta,\dot p_\phi,\dot p_t)
$$

透過觀察原始方程式及程式碼，可發現以下三個特性：

- **$p_t$ 與 $p_\phi$：兩者皆為守恆量，其導數恆為零。原始 RK4 實際上也沒有更新這兩個分量，但仍將其儲存在每個 State 中。由於其他微分方程仍需要使用這兩個量，因此將其移出 State，作為每條 Ray 的固定參數。
- **$t$：** 雖然時間座標會隨積分改變，但 `get_derivatives()` 並不需要目前的 $t$ 來計算其他分量的導數，且步長控制、捕獲與逃逸條件及背景亮度皆不依賴 $t$，因此可直接移除其導數計算及積分過程。
- **$\phi$：** 與 $t$ 相同，其目前數值不影響其他分量的導數，但背景亮度需要透過 $\theta$ 與 $\phi$ 計算，因此仍須保留。

精簡後，`get_derivatives()` 的輸入改為五維動態 State 與兩個固定參數：

$$
Y=(r,\theta,\phi,p_r,p_\theta),
\qquad C=(p_t,p_\phi)
$$

輸出則為五個動態分量的導數：

$$
F(Y;C)=\frac{dY}{d\lambda}
=(\dot r,\dot\theta,\dot\phi,\dot p_r,\dot p_\theta)
$$

此項修改並未改變保留的微分方程，而是移除對目前影像輸出而言不必要的積分工作。

### Computational Cost Reduction

相較於原始版本，V4 主要減少以下運算與儲存成本：

- **RHS Evaluation：** 移除 $\dot t$ 及僅供其使用的中間運算，並省略 $\dot p_t$、$\dot p_\phi$ 的零值寫入。
- **State Update：** 不再進行時間座標 $t$ 在各個 Runge–Kutta Stage 及最終狀態更新中的乘法、加法與加權運算。
- **State Storage：** 將守恆量獨立儲存，避免在各個 Stage State 中重複保存與複製固定參數。

*** 
本次實驗以 V3 的 Dormand–Prince RK45 作為 V4 的基礎積分器，並保持相同的局部誤差估計、誤差權重、步長控制策略及容許誤差參數。藉此避免同時改變積分器與狀態表示方式，使 V3 與 V4 的效能差異主要反映狀態及方程式精簡所帶來的影響。


---

## Statistic

本節統整各版本在相同輸入、相同執行環境下的實測結果。各版本皆使用固定的實驗參數進行五次效能測量及一次詳細 Profiling，並以 Compute Time 中位數作為主要效能指標。下表所列參數為本次實驗實際採用的設定，而非經過完整參數搜尋所得的最佳設定。「—」表示該項目不適用。
| Metric | V0 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|
| Method | RK4 heuristic | RK4 fixed | RK4 doubling | RK45 | Reduced state (RK45) |
| Selected `h` / `rtol` / `atol` | 原始規則 | h=5 | 1e-6 / 1e-9 | 1e-6 / 1e-9 | 1e-6 / 1e-9 |
| **Compute Time Median (s)** | 44.519 | 20.103 | 15.175 | 10.676 | **9.472** |
| Compute Time Std (s) | 0.265 | 0.059 | 0.116 | 0.198 | 0.091 |
| **Speedup vs. V0** | **1.00×** | 2.21× | 2.93× | 4.17× | **4.70×** |
| **Total RHS Evaluations** | 3,866,044,644 | 1,814,885,440 | 1,255,242,348 | 618,921,378 | 618,921,378 |
| Total Accepted Steps | 966,511,161 | 453,721,360 | 82,478,758 | 81,827,453 | 81,827,453 |
| Total Rejected Steps | — | — | 22,124,771 | 21,191,110 | 21,191,110 |
| Steps / Ray — Mean | 1193.22 | 560.15 | 101.83 | 101.02 | 101.02 |
| Steps / Ray — P99 | 2392 | 715 | 166 | 169 | 169 |
| Captured Rays | 227,572 | 248,370 | 227,572 | 227,572 | 227,572 |
| Escaped Rays | 582,428 | 561,592 | 582,428 | 582,428 | 582,428 |
| **Classification Mismatch (%)** | **0%** | 6.193333% | 0% | 0% | 0% |
| **Brightness MAE** | **0** | 0.09478508 | 0.00041942 | 0.00039549 | 0.00039549 |
| **Numerical Failures** | 0 | 38 | 0 | 0 | 0 |

### 方法與參數設定（Method / Selected Parameters）

**Method** 表示各版本使用的數值積分策略。V0 是原始 RK4 搭配手動步長規則；V1 使用固定步長 RK4；V2 透過 Step Doubling 估計局部誤差並調整步長；V3 採用 Dormand–Prince RK45；V4 則在 V3 的基礎上精簡動態狀態及微分方程的計算成本，並保留相同的積分公式及步長控制策略。

**h / rtol / atol** 記錄各版本在本次實驗中實際採用的步長或誤差控制設定。h 是沿仿射參數進行積分的步長；rtol（Relative Tolerance）與 atol（Absolute Tolerance）是自適應積分器判斷局部誤差是否可接受的參數。這些數值用來說明實驗設定，不能直接視為最終軌跡的真實誤差。

#### 執行效能（Compute Time / Speedup）

**Compute Time Median (s)** 是最主要的效能指標，代表相同 Ray 集合在多次執行中的計算時間中位數，單位為秒。量測範圍包含光線追蹤與 ODE 積分，不包含結果寫檔及繪圖。使用中位數是為了降低單次執行時系統波動造成的影響；**Compute Time Std (s)** 則記錄重複執行時間的標準差，用來觀察測量結果是否穩定。

**Speedup vs. V0** 表示新版本相對於原始 RK4 的加速倍數，使用各版本的 Compute Time 中位數計算：

$$
\mathrm{Speedup}(V_x)=\frac{T_{V0}}{T_{Vx}}.
$$

其中 \(T_{V0}\) 與 \(T_{Vx}\) 分別為 V0 和新版本的計算時間中位數。Speedup 大於 \(1\) 表示加速，小於 \(1\) 表示反而變慢。例如 \(1.5\times\) 表示原本需要 1.5 單位時間的計算，現在只需要 1 單位時間。V0 與自身比較，因此固定為 \(1.00\times\)。

#### 積分計算成本（RHS Evaluations / Steps）

**Total RHS Evaluations** 是整批 Rays 在積分過程中，微分方程右側函式（Right-Hand Side, RHS）被實際求值的總次數。對原始程式而言，RHS 主要對應 `get_derivatives()`；Classical RK4 每接受一個正常積分步驟需計算四次 RHS，因此 V0 預期有 `Total RHS Evaluations = 4 × Total Accepted Steps`。自適應方法可能因誤差過大而重算，這些被拒絕步驟已消耗的 RHS 計算也必須計入。RHS 次數有助於解釋運算量的變化，但當不同方法的單次 RHS 成本不同時，仍應以實際 Compute Time 判斷加速成果。

**Total Accepted Steps** 表示所有 Rays 真正完成狀態更新的積分步驟數；**Total Rejected Steps** 則表示自適應方法因局部誤差未達要求而捨棄的步驟嘗試次數。被拒絕的步驟不推進光子的最終狀態，卻會增加計算成本。為了讓不同方法可以比較，V2 的兩次半步視為同一次「被接受的積分區間」，而不是將內部兩個半步各計為一個 Accepted Step。對不具有誤差拒絕機制的 V0 與 V1，Rejected Steps 不適用。

**Steps / Ray — Mean** 表示每條 Ray 的平均接受步數，可用來觀察整體積分步數是否下降；**Steps / Ray — P99** 則代表約 99% 的 Rays 所需步數不超過此值。平均值反映整體工作量，P99 則有助於了解是否存在少數需要大量積分步驟的光線，以及新方法能否減少這類長軌跡的計算成本。這些統計以固定的全部測試 Rays 為母體，並應與 Numerical Failures 一起解讀，避免因光線提早失敗而誤判步數下降為加速成果。

#### 光線追蹤結果（Captured Rays / Escaped Rays）

**Captured Rays** 是達到黑洞捕獲終止條件、被判定進入黑洞陰影區域的光線數量；**Escaped Rays** 則是到達遠方邊界、可對應到背景亮度的光線數量。這兩項數據可以快速檢查新版本是否大幅改變影像的整體分類。然而，即使兩個版本的 Captured 與 Escaped 總數相同，也不代表每個 Pixel 的分類完全一致，因此還需要逐 Pixel 的 Classification Mismatch。

#### 輸出一致性（Classification Mismatch / Brightness MAE）

**Classification Mismatch (%)** 衡量新版本與 V0 在相同 Pixel 上的捕獲／逃逸分類差異，計算方式為：

$$
\mathrm{Mismatch}(\%)=
\frac{N_{\mathrm{different}}}{N_{\mathrm{pixels}}}\times100\%.
$$

其中 $(N_{\mathrm{different}})$ 為分類不同的 Pixel 數量，$(N_{\mathrm{pixels}})$ 為固定測試影像的總 Pixel 數。此指標越低，代表新舊版本產生的黑洞陰影分類越接近；V0 與自身比較，差異定義為 \(0\%\)。這項數值衡量的是**相對於原始實作的一致性**，不代表已證明 V0 是精確物理解。

**Brightness MAE**（Mean Absolute Error）衡量新版本與 V0 在相同 Pixel 的背景亮度平均絕對差異：

$$
\mathrm{Brightness\ MAE}
=\frac{1}{N}\sum_{i=1}^{N}
\left|B_i^{Vx}-B_i^{V0}\right|.
$$

其中 $(B_i)$ 為第 $(i)$ 個 Pixel 的輸出亮度，數值範圍為 \(0\) 至 \(1\)，本報告預設 \(N\) 為整張影像的 Pixel 數。MAE 越接近 \(0\)，表示整體亮度越接近 V0；但大面積黑色陰影可能降低整圖平均誤差，因此最終比較仍會搭配渲染影像觀察。若某條 Ray 發生數值失敗，不應直接把其黑色輸出視為正常亮度結果，而須先在 Numerical Failures 中呈現。

#### 數值穩定性與可接受性（Numerical Failures / Acceptable）

**Numerical Failures** 統計因達到最大步數、出現 `NaN`／`Inf`，或初始條件無法合法建立而未正常完成的 Rays。這些情況與真正被黑洞捕獲不同，必須獨立記錄，以免未完成的 Rays 被誤認為黑洞陰影。數值失敗數量應先與 V0 比較，再解讀分類差異與影像亮度差異；所有異常都應明確揭露，不應因排除失敗樣本而讓效能或一致性指標看起來更好。


## 實驗環境

| 項目 | 記錄 |
|---|---|
| CPU / GPU 型號 | 待填 |
| Compiler / Version | 待填 |
| Compile Flags | 待填 |
| Thread Count / 執行方式 | 待填 |
| Git Commit | 待填 |
| 影像解析度 | `1200 × 675` |
| 執行重複次數 | 預設至少 5 次 |

## 研究限制

本研究以 V0 原始程式為效能及輸出一致性的基準，而非獨立驗證其物理模型或計算結果為精確解。因此，Classification Mismatch 與 Brightness MAE 只能衡量新舊實作的相近程度，不能直接解讀為真實測地線誤差。
## 參考資料

[原始程式 RTKerrBH.cpp](https://github.com/andrealatella/Kerr-BH-RayTracing/blob/main/RTKerrBH.cpp)；[SciPy RK45（Dormand–Prince 5(4)）](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html)；[SciPy DOP853](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)；[Boost.Numeric.Odeint](https://www.boost.org/doc/libs/release/libs/numeric/odeint/doc/html/index.html)。
