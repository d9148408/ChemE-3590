# Unit 13: XGBoost 模型 (Extreme Gradient Boosting)

**課程名稱**：AI 在化工上之應用  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：XGBoost 模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解 XGBoost 的核心原理與優化機制
2. 掌握 XGBoost 相較於傳統 GBDT 的改進之處
3. 安裝並使用 XGBoost 套件進行回歸與分類任務
4. 理解 XGBoost 的關鍵超參數及其調整策略
5. 應用正則化技術避免過擬合
6. 分析特徵重要性與模型可解釋性
7. 使用早停機制優化訓練效率
8. 應用 XGBoost 於化工製程預測問題
9. 比較 XGBoost 與 sklearn GradientBoosting 的性能差異

---

## 1. XGBoost 簡介

### 1.1 什麼是 XGBoost？

**XGBoost (Extreme Gradient Boosting)** 是由陳天奇博士於 2014 年開發的梯度提升樹演算法優化版本，是目前機器學習競賽與工業應用中最受歡迎的模型之一。

**核心特色**：
- **極致優化的 GBDT**：在傳統 Gradient Boosting 基礎上大幅改進
- **高效能**：使用並行化、快取優化、分佈式計算
- **高準確度**：加入二階導數資訊與正則化
- **靈活性**：支援自訂損失函數、缺失值處理、不平衡資料

**XGBoost 的歷史與影響**：
- 2014 年發表論文並開源
- 2015-2016 年在 Kaggle 競賽中大放異彩
- 成為機器學習競賽的標配工具
- 廣泛應用於工業界（推薦系統、廣告點擊預測、風險評估等）
- 啟發了後續的 LightGBM、CatBoost 等模型

### 1.2 為什麼需要 XGBoost？

**傳統 GBDT (sklearn GradientBoosting) 的侷限**：
- **訓練速度慢**：必須序列訓練，無法充分利用多核 CPU
- **記憶體消耗大**：沒有最佳化資料結構
- **缺乏正則化**：容易過擬合
- **功能有限**：不支援缺失值、類別特徵處理較弱

**XGBoost 的改進**：
- **系統層面優化**：
  - 並行化特徵搜尋（Column Block、Cache-aware Access）
  - 分佈式計算支援
  - Out-of-core 計算（處理超大資料集）
  
- **演算法層面優化**：
  - 二階泰勒展開（使用二階導數）
  - 正則化項（L1、L2）
  - Shrinkage 與 Column Subsampling
  
- **實用功能**：
  - 內建缺失值處理
  - 支援多種損失函數
  - 早停機制
  - 交叉驗證

### 1.3 XGBoost vs 傳統 GBDT

| 特性 | sklearn GBDT | XGBoost |
|------|-------------|---------|
| **訓練速度** | 慢 | 快（並行化） |
| **記憶體使用** | 高 | 優化（Column Block） |
| **正則化** | 無 | L1 + L2 |
| **二階導數** | 否 | 是 |
| **缺失值處理** | 需預處理 | 內建支援 |
| **分佈式計算** | 否 | 支援 |
| **早停機制** | 基本 | 完整 |
| **交叉驗證** | 手動 | 內建 cv() |
| **特徵重要性** | 基本 | 多種方法 |
| **準確度** | 高 | 非常高 |

### 1.4 XGBoost 的應用場景

**最適合的情境**：
- 結構化表格資料（非圖像、非文字）
- 特徵數量適中（10-1000 個）
- 需要高準確度與可解釋性
- 資料量中到大（1000-10M 筆）

**化工領域應用案例**：

| 應用領域 | 預測目標 | 優勢 |
|---------|---------|------|
| **製程優化** | 產率、品質 | 精準捕捉非線性關係 |
| **故障診斷** | 設備狀態分類 | 處理不平衡資料能力強 |
| **品質預測** | 產品規格 | 特徵重要性分析清晰 |
| **能耗預測** | 能源消耗 | 處理大量感測器資料 |
| **剩餘壽命** | RUL 預測 | 時間序列特徵工程佳 |
| **反應動力學** | 反應速率 | 自動學習交互作用 |

---

## 2. XGBoost 的數學原理

> 💡 **學習建議**：本節公式較多，建議先閱讀每個小節的「直覺說明」，掌握概念後再研讀數學推導。完整流程詳見 2.9 節總結。

---

### 2.0 整體概念：XGBoost 如何學習？

在進入公式之前，先用一個化工廠的比喻理解 XGBoost 的核心思想：

> **比喻**：想像你在預測化學反應器的產率，找了一組工程師依序協作：第一位工程師給出初步估計；第二位專門**糾正第一位的誤差**；第三位再修正前兩位的殘餘誤差……每位工程師只需聚焦於修正前人累積的誤差。K 位工程師的結果加總，就是最終預測值。

這就是 **XGBoost（加法訓練）** 的核心思想——每輪訓練一棵樹，專門修正當前預測的誤差。

**XGBoost 訓練流程（大局觀）**：

```
初始預測 ŷ⁽⁰⁾（如訓練集均值）
    ↓
計算每個樣本的誤差資訊（梯度 gᵢ 和 Hessian hᵢ）
    ↓
訓練第 1 棵樹 f₁，修正當前誤差
    ↓
更新預測：ŷ⁽¹⁾ = ŷ⁽⁰⁾ + η ⋅ f₁
    ↓
再計算殘餘誤差，訓練第 2 棵樹 f₂
    ↓
⋮（重複 K 次）
    ↓
最終預測：ŷ = ŷ⁽⁰⁾ + η⋅f₁ + η⋅f₂ + ⋯ + η⋅fₖ
```

其中 $\eta$ 是學習率（`learning_rate`），控制每棵樹對最終預測的貢獻比例。 $\eta$ 越小，每棵樹修正幅度越保守，需要更多棵樹才能收斂，但通常泛化性能更好。

**與 Unit 11 決策樹的連結**：

XGBoost 的每一棵 $f_k$ 本質上就是 Unit 11 學過的**回歸決策樹（CART）**，只是被賦予了新的訓練目標——擬合當前的預測誤差：

| 第幾棵樹 | 訓練目標 | 效果 |
|---------|---------|------|
| $f_1$ （第 1 棵） | 直接預測 $y_i$ | 粗估，誤差大 |
| $f_2$ （第 2 棵） | 擬合殘差 $y_i - \hat{y}_i^{(1)}$ | 修正第 1 棵的誤差 |
| $f_3$ （第 3 棵） | 擬合殘差 $y_i - \hat{y}_i^{(2)}$ | 再修正殘餘誤差 |
| $\vdots$ | $\vdots$ | 逐步收斂 |
| $f_K$ （第 $K$ 棵） | 擬合殘差 $y_i - \hat{y}_i^{(K-1)}$ | 精細修正 |

最終預測為所有樹的加總（從第 1 棵粗估開始，後續各棵逐步修正殘差，共累加 $K$ 棵）：

$$
\hat{y}_i = \eta \cdot f_1(x_i) + \eta \cdot f_2(x_i) + \cdots + \eta \cdot f_K(x_i)
$$

**XGBoost vs. Random Forest：同為決策樹集成，差異在哪？**

兩者都是多棵決策樹的集成，關鍵差異在於樹與樹之間的**相依性**：

| 比較維度 | Random Forest | XGBoost（GBDT） |
|---------|--------------|----------------|
| 樹的訓練方式 | **並行**（每棵樹互相獨立） | **串行**（每棵樹依賴前一棵的誤差） |
| 修正誤差？ | 否（平均 / 投票降低方差） | ✅ 是（逐步降低偏差） |
| 偏差（Bias） | 較高 | 低（逐步修正至收斂） |
| 方差（Variance） | 低（大量樹平均後穩定） | 需靠正則化控制 |
| 訓練順序 | 可平行加速 | 串行，但 XGBoost 在節點分裂層面有並行優化 |

> 💡 **一句話總結**：XGBoost = **K 棵小決策樹的串行加法集成**，每棵樹只做「當前誤差的一小步修正」，K 步累加後獲得強大預測力。Random Forest 則是 K 棵樹的**並行平均**，各自獨立訓練。

> ⚠️ **精確補充**：嚴格來說，XGBoost 並非直接擬合原始殘差 $y_i - \hat{y}_i$ ，而是擬合**損失函數對預測值的負梯度**（以二階泰勒展開近似，產生梯度 $g_i$ 與 Hessian $h_i$ ，詳見 2.3 節）。這讓它能統一處理 MSE、Log loss 等任意可微損失函數，是 XGBoost 相比傳統 GBDT 的核心創新。

---

### 2.1 目標函數

**直覺說明**：XGBoost 希望預測準確（損失小），同時避免模型過複雜（正則化），兩者需要取得平衡。

XGBoost 的目標是最小化由「訓練損失項（衡量預測準確度）」與「正則化項（懲罰模型複雜度）」組成的目標函數：

$$
\mathcal{L}(\phi) = \sum_{i=1}^{n} l(y_i, \hat{y}_i) + \sum_{k=1}^{K} \Omega(f_k)
$$

其中：
- $l(y_i, \hat{y}_i)$ ：損失函數，衡量第 $i$ 個樣本的預測誤差
- $\Omega(f_k)$ ：第 $k$ 棵樹的複雜度懲罰（詳見 2.5 節）
- $K$ ：樹的總數量； $n$ ：訓練樣本數

**最終預測值**為所有樹輸出（乘以學習率 $\eta$ ）的加總：

$$
\hat{y}_i = \sum_{k=1}^{K} \eta \cdot f_k(x_i)
$$

> 💡 **兩項的平衡**：損失項太大 → 預測不準（欠擬合）；正則化項太大 → 模型太簡單；兩者同時最小化，在準確度與泛化能力之間取得最佳平衡。

**常見損失函數對照**：

| 任務 | 損失函數 $l(y_i, \hat{y}_i)$ | `objective` 參數 |
|------|-----------------------------|----------------|
| 回歸（MSE） | $\dfrac{1}{2}(y_i - \hat{y}_i)^2$ | `reg:squarederror` |
| 二元分類 | $-[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$ | `binary:logistic` |
| 多元分類 | $-\sum_c y_{ic} \log \hat{p}_{ic}$ | `multi:softprob` |

#### 補充：樹函數 $f_k(x_i)$ 的結構

$f_k(x_i)$ 是一棵**回歸決策樹**，接受 $d$ 維特徵向量 $x_i \in \mathbb{R}^d$ 並輸出一個純量。其正式定義為：

$$
f_k(x_i) = w_{q(x_i)}
$$

其中：
- $q: \mathbb{R}^d \to \{1, 2, \ldots, T\}$ ：**樹結構函數**，根據 $x_i$ 的特徵值沿分支路由到某葉節點編號
- $w \in \mathbb{R}^T$ ：**葉節點權重向量**，每個葉節點對應一個純量輸出值
- $T$ ：葉節點總數

等價地，可展開為**分段常數函數**：

$$
f_k(x_i) = \sum_{t=1}^{T} w_t \cdot \mathbf{1}\bigl[x_i \in R_t\bigr]
$$

每個 $R_t$ 是 $\mathbb{R}^d$ 中的**軸對齊超矩形（axis-aligned hyper-rectangle）**，由一連串二元分割條件的交集定義。

**高維情況下的分割路徑**：對深度為 $D$ 的樹，根節點到某葉節點的路徑由 $D$ 個分割條件串接，每次分割只針對**單一特徵** $x_{(j)}$ ：

$$
\bigl(x_{(j_1)} \leq \theta_1\bigr) \;\cap\; \bigl(x_{(j_2)} > \theta_2\bigr) \;\cap\; \cdots \;\cap\; \bigl(x_{(j_D)} \leq \theta_D\bigr) \;\Rightarrow\; x_i \in R_t,\quad f_k(x_i) = w_t
$$

例如 $d=3$ （溫度 $T$ 、壓力 $P$ 、流量 $F$ ）、深度 $D=3$ 的一條路徑可能是：

$$
(T \leq 320) \;\cap\; (P > 2.5) \;\cap\; (F \leq 150) \;\Rightarrow\; w_t = -3.2
$$

**幾何直觀**：

| 輸入維度 | $f_k(x_i)$ 的幾何形狀 |
|---------|----------------------|
| $d=1$ （1 個特徵） | 數線上的分段常數階梯函數 |
| $d=2$ （2 個特徵） | 平面上的矩形格子，每格一個常數 |
| $d \geq 3$ （多特徵） | $d$ 維超空間中的超矩形分割，每個超矩形輸出常數 $w_t$ |

> 💡 **高維度的關鍵洞察**：雖然輸入空間是 $d$ 維，但每次分割**只看一個維度**（軸對齊）。深度 $D$ 的樹最多涉及 $D$ 個特徵（可重複）。多棵樹累加後，複雜的特徵交互效應便由眾多簡單軸對齊分割彼此疊加而湧現，這正是 GBDT 系列方法強大的根源。

---

### 2.2 加法訓練策略

**直覺說明**：不要一次學好所有東西，而是每輪只訓練一棵「專門糾正當前誤差」的新樹。

XGBoost 採用 **加法訓練 (Additive Training)**，第 $t$ 輪在前一輪預測基礎上疊加新樹：

$$
\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta \cdot f_t(x_i)
$$

在第 $t$ 輪，固定前 $t-1$ 棵樹的預測結果 $\hat{y}_i^{(t-1)}$ ，只優化新加入的第 $t$ 棵樹 $f_t$ ：

$$
\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\!\left(y_i,\; \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t) + \text{常數}
$$

> 💡 **每輪只需優化一棵樹，問題大幅簡化！** 但損失函數 $l(\cdot)$ 中的 $f_t$ 仍難以直接求解，因為 $f_t$ 是一個樹狀函數。XGBoost 的解法是用**泰勒展開近似**將其轉化為簡單的二次問題（下一節）。

---

### 2.3 二階泰勒展開（XGBoost 核心創新）

**直覺說明**：
- 損失函數 $l(\cdot)$ 形狀複雜，難以直接對樹結構優化
- 用泰勒展開把複雜函數「局部近似」成簡單的二次多項式
- 二次多項式有**解析解**，計算快速且精確

#### 2.3.1 泰勒展開回顧

對函數 $f(x + \Delta)$ 在 $x$ 處進行泰勒展開：

$$
f(x + \Delta) \approx f(x) + f'(x) \cdot \Delta + \frac{1}{2} f''(x) \cdot \Delta^2
$$

- **一階近似**（只取 $\Delta$ 項）：直線近似（切線），較粗糙
- **二階近似**（取到 $\Delta^2$ 項）：拋物線近似，精度更高

直覺示意（沿預測值 $\hat{y}$ 方向展開）：

```
損失曲線 l(ŷ)
  │            ● 真實損失曲線（複雜）
  │         /     \
  │      /   ─────── 二階近似（拋物線，較精確）
  │   /    ─ ─ ─ ─── 一階近似（直線，較粗糙）
  │ /
  └────────────────────── ŷ
       ŷ⁽ᵗ⁻¹⁾（展開點）
```

#### 2.3.2 應用到損失函數

令 $\Delta = f_t(x_i)$ （第 $t$ 棵樹的輸出），在當前預測值 $\hat{y}_i^{(t-1)}$ 處展開：

**傳統 GBDT**（一階近似）：

$$
l(y_i,\, \hat{y}_i^{(t-1)} + f_t(x_i)) \approx l(y_i,\, \hat{y}_i^{(t-1)}) + g_i \cdot f_t(x_i)
$$

**XGBoost**（二階近似）：

$$
l(y_i,\, \hat{y}_i^{(t-1)} + f_t(x_i)) \approx l(y_i,\, \hat{y}_i^{(t-1)}) + g_i \cdot f_t(x_i) + \frac{1}{2} h_i \cdot [f_t(x_i)]^2
$$

其中一階導數（梯度） $g_i$ 與二階導數（Hessian） $h_i$ 定義為：

$$
g_i = \frac{\partial\, l(y_i,\, \hat{y})}{\partial \hat{y}} \Bigg|_{\hat{y} = \hat{y}_i^{(t-1)}}
\qquad
h_i = \frac{\partial^2 l(y_i,\, \hat{y})}{\partial \hat{y}^2} \Bigg|_{\hat{y} = \hat{y}_i^{(t-1)}}
$$

#### 2.3.3 以 MSE 損失為例計算 $g_i$ 和 $h_i$

XGBoost 回歸預設使用 $l(y_i, \hat{y}_i) = \dfrac{1}{2}(y_i - \hat{y}_i)^2$ ，因此：

$$
g_i = \frac{\partial}{\partial \hat{y}_i}\frac{1}{2}(y_i - \hat{y}_i)^2 = -(y_i - \hat{y}_i) = \hat{y}_i^{(t-1)} - y_i
$$

$$
h_i = \frac{\partial^2}{\partial \hat{y}_i^2}\frac{1}{2}(y_i - \hat{y}_i)^2 = 1
$$

> 💡 **直覺解釋**：
> - $g_i = \hat{y}_i^{(t-1)} - y_i$ 就是當前的**預測殘差**（預測值 $-$ 真實值）
> - $h_i = 1$ 代表 MSE 損失是一個標準拋物線（曲率均勻）
> - XGBoost 讓每棵新樹去**修正這些殘差** $g_i$ ——這與傳統 GBDT 的負梯度擬合本質相同，但推導更一般化

**常見損失函數的 $g_i$ 和 $h_i$**：

| 損失函數 | $g_i$ | $h_i$ | 備註 |
|---------|-------|-------|------|
| MSE（回歸） | $\hat{y}_i - y_i$ | $1$ | 最簡單 |
| Log Loss（二元分類） | $\hat{p}_i - y_i$ | $\hat{p}_i (1 - \hat{p}_i)$ | $\hat{p}_i = \sigma(\hat{y}_i)$ |
| Huber Loss | 分段線性 | 分段常數 | 對異常值穩健 |

> 💡 **為什麼二階導數如此重要？**
> 1. **更精確的近似**：拋物線比直線更貼近真實損失曲線，尤其在非線性損失函數中
> 2. **支援任意損失函數**：只要能計算 $g_i$ 和 $h_i$ ，XGBoost 即可優化任何可微損失函數（包括自訂損失）
> 3. **加快收斂**：二階資訊提供「下降方向的曲率」，以更少迭代次數達到更好效果

---

### 2.4 簡化目標函數（逐步推導）

將二階泰勒近似代入第 $t$ 輪目標函數，移除與 $f_t$ 無關的常數項 $l(y_i, \hat{y}_i^{(t-1)})$ ：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[ g_i f_t(x_i) + \frac{1}{2} h_i \cdot [f_t(x_i)]^2 \right] + \Omega(f_t)
$$

**關鍵觀察**：每個樣本 $x_i$ 被樹的結構 $q$ 分配到某個**葉節點** $j$ ，同一葉節點內所有樣本輸出相同的值 $w_j$ ，即 $f_t(x_i) = w_j$ 。

因此，可以將「**按樣本加總**」改為「**按葉節點加總**」（下一節展開推導）。

---

### 2.5 正則化項（懲罰過複雜的樹）

**直覺說明**：葉節點數量過多或葉節點權重過大的樹，容易記住訓練資料但泛化能力差（過擬合）。正則化項就是對這類樹額外扣分。

XGBoost 定義樹的複雜度由「葉節點數量懲罰 $\gamma T$ 」與「葉節點權重 L2 懲罰 $\frac{1}{2}\lambda\sum w_j^2$ 」兩部分構成：

$$
\Omega(f_t) = \gamma T + \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2
$$

| 符號 | 意義 | 對應超參數 | 效果 |
|------|------|----------|------|
| $T$ | 葉節點數量 | `gamma`（ $\gamma$ ） | $\gamma$ 越大，越不願意分裂，樹越淺 |
| $w_j$ | 葉節點輸出值 | `reg_lambda`（ $\lambda$ ） | $\lambda$ 越大，葉節點值越趨近 0（預測更保守） |

> 💡 **類比**：
> - $\gamma$ （葉節點懲罰）≈ 每多一個葉節點就要多付 $\gamma$ 元的「開店成本」，只有帶來足夠利潤（損失減少量 $>$ $\gamma$ ）的分裂才值得做
> - $\lambda$ （L2 懲罰）≈ Ridge Regression 中的正則化效果，讓每個葉節點的預測值不要太極端

---

### 2.6 樹結構學習（求最優葉節點輸出值）

#### 2.6.1 改寫目標函數（按葉節點分組）

定義第 $j$ 個葉節點上的樣本集合與梯度統計量：

$$
I_j = \{i \mid q(x_i) = j\}, \qquad G_j = \sum_{i \in I_j} g_i, \qquad H_j = \sum_{i \in I_j} h_i
$$

其中 $q(x_i)$ 是樣本 $x_i$ 所在的葉節點編號。將「按樣本加總」改為「按葉節點加總」，並代入正則化項：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2} (H_j + \lambda) w_j^2 \right] + \gamma T
$$

> 💡 **這是一個關於 $w_j$ 的二次函數（拋物線），且各葉節點相互獨立！** 對每個葉節點 $j$ ，可以分別求其最優值。

#### 2.6.2 求最優葉節點輸出值（解析解推導）

對每個葉節點 $j$ ，對 $w_j$ 求偏導並令其為零：

$$
\frac{\partial \tilde{\mathcal{L}}^{(t)}}{\partial w_j} = G_j + (H_j + \lambda)\, w_j = 0
$$

解得**最優葉節點輸出值**：

$$
\boxed{w_j^* = -\frac{G_j}{H_j + \lambda}}
$$

**直覺解釋**：
- 分子 $G_j = \sum_{i \in I_j} g_i$ ：該節點上所有樣本的梯度之和，代表「應該往哪個方向修正」
- 分母 $H_j + \lambda$ ：Hessian 之和加上正則化，代表「修正的力度應被縮放多少」
- 負號：梯度指向損失增加的方向，輸出值應往**相反方向**走

> 💡 **MSE 損失的直覺**：當 $h_i = 1$ 時， $H_j = |I_j|$ （節點樣本數）， $G_j = \sum_{i \in I_j}(\hat{y}_i^{(t-1)} - y_i)$ （殘差和），因此：
>
> $$w_j^* \approx -\frac{\text{殘差和}}{\text{樣本數}} = \text{平均殘差的反方向}$$
>
> 即葉節點輸出的就是「把平均殘差補回來的修正量」（類似在殘差上再做一次均值回歸）。

#### 2.6.3 評估樹結構好壞的分數

將最優 $w_j^*$ 代回目標函數，化簡得**樹結構評分**：

$$
\tilde{\mathcal{L}}^{(t)}(q) = -\frac{1}{2} \sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T
$$

- $\tilde{\mathcal{L}}^{(t)}(q)$ 越小（越負）→ 這棵樹的結構越好
- XGBoost 透過搜尋不同分裂方式，找到讓 $\tilde{\mathcal{L}}^{(t)}$ 最小的樹結構 $q^*$

---

### 2.7 分裂增益（決定是否分裂一個節點）

**直覺說明**：把一個節點（Parent）分裂成左右兩個子節點後，目標函數值能降低多少？降低越多，這個分裂越值得。

#### 2.7.1 增益公式推導

設 Parent 節點（未分裂）的梯度統計量為 $G_P = G_L + G_R$ ， $H_P = H_L + H_R$ ：

| 狀態 | 目標函數貢獻 |
|------|------------|
| **分裂前**（Parent） | $-\dfrac{1}{2} \cdot \dfrac{G_P^2}{H_P + \lambda}$ |
| **分裂後**（Left + Right） | $-\dfrac{1}{2} \cdot \dfrac{G_L^2}{H_L + \lambda} - \dfrac{1}{2} \cdot \dfrac{G_R^2}{H_R + \lambda}$ |

損失的實際減少量（分裂前 $-$ 分裂後），再扣除新增葉節點的懲罰 $\gamma$ ，即得**分裂增益**：

$$
\boxed{
\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
}
$$

> 💡 **公式中每一項的意義**：
> - $\dfrac{G_L^2}{H_L + \lambda}$ ：左子樹的「純度分數」，梯度越集中（同向），分數越高
> - $\dfrac{G_R^2}{H_R + \lambda}$ ：右子樹的「純度分數」
> - $\dfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}$ ：分裂前（Parent）的分數
> - $\gamma$ ：新增一個葉節點的懲罰成本（門檻值）

#### 2.7.2 分裂決策規則

| 條件 | 決策 | 原因 |
|------|------|------|
| $\text{Gain} > 0$ | ✅ 執行分裂 | 損失減少量 $>$ 葉節點懲罰，值得分裂 |
| $\text{Gain} \leq 0$ | ❌ 停止分裂（剪枝） | 損失減少不足以抵消額外的模型複雜度 |

> 💡 **$\gamma$ 的作用**： $\gamma$ 越大，「門檻越高」，只有帶來顯著改善的分裂才被執行 → 樹越淺 → 正則化效果越強。這就是 `gamma` 超參數防止過擬合的機制。

#### 2.7.3 如何找到最佳分裂點

XGBoost 對每個特徵的每個可能分裂值，計算 Gain，選擇 **Gain 最大的特徵與分裂閾值**：

```
對每個特徵 f：
    對每個候選分裂值 v（將樣本分為 L: x_f < v，R: x_f ≥ v）：
        計算 G_L, H_L, G_R, H_R
        計算 Gain(f, v)
選擇最大 Gain 對應的 (f*, v*) 作為此節點的分裂點
若最大 Gain ≤ 0，此節點成為葉節點，停止生長
```

XGBoost 使用 **Histogram-based 演算法**（`tree_method='hist'`）將連續特徵離散化分箱，大幅加速分裂點搜尋，這也是 XGBoost 速度遠超傳統 GBDT 的關鍵之一。

---

### 2.8 具體數值計算範例

**情境**：MSE 回歸，當前節點有 6 個樣本，考慮某特徵的一個分裂點（設 $\lambda = 1$ ， $\gamma = 0$ ）。

**樣本資料（第 $t$ 輪， $\hat{y}_i^{(t-1)}$ 為當前預測值）**：

| 樣本 $i$ | 真實值 $y_i$ | 當前預測 $\hat{y}_i^{(t-1)}$ | $g_i = \hat{y}_i^{(t-1)} - y_i$ | $h_i$ |
|---------|------------|--------------------------|--------------------------------|-------|
| 1 | 5.0 | 3.0 | −2.0 | 1 |
| 2 | 4.0 | 3.5 | −0.5 | 1 |
| 3 | 6.0 | 4.0 | −2.0 | 1 |
| 4 | 8.0 | 7.5 | −0.5 | 1 |
| 5 | 9.0 | 8.5 | −0.5 | 1 |
| 6 | 7.0 | 7.8 | +0.8 | 1 |

**某特徵的分裂點**：樣本 1–3 分到左子節點，樣本 4–6 分到右子節點。

**Step 1：計算梯度統計量**：

$$
G_L = (-2.0) + (-0.5) + (-2.0) = -4.5, \quad H_L = 3
$$

$$
G_R = (-0.5) + (-0.5) + 0.8 = -0.2, \quad H_R = 3
$$

**Step 2：計算最優葉節點輸出值**：

$$
w_L^* = -\frac{G_L}{H_L + \lambda} = -\frac{-4.5}{3 + 1} = +1.125 \quad \text{（往上修正 1.125）}
$$

$$
w_R^* = -\frac{G_R}{H_R + \lambda} = -\frac{-0.2}{3 + 1} = +0.05 \quad \text{（往上微幅修正 0.05）}
$$

**Step 3：計算分裂增益**：

$$
\text{Gain} = \frac{1}{2}\left[\frac{(-4.5)^2}{3+1} + \frac{(-0.2)^2}{3+1} - \frac{(-4.7)^2}{6+1}\right] - 0 = \frac{1}{2}\left[5.0625 + 0.01 - 3.1557\right] \approx 0.958
$$

∵ Gain $= 0.958 > 0$ ，∴ **執行分裂**，左子節點預測值修正 $+1.125$ ，右子節點修正 $+0.05$ 。

---

### 2.9 完整訓練演算法流程

```
╔══════════════════════════════════════════════════════╗
║          XGBoost 完整訓練流程（Boosting Loop）          ║
╠══════════════════════════════════════════════════════╣
║ 初始化：ŷᵢ⁽⁰⁾ = 常數（如訓練集的 y 均值）               ║
║                                                      ║
║ For t = 1, 2, ..., K（重複 K 次，K = n_estimators）：  ║
║                                                      ║
║   Step 1 計算梯度資訊                                  ║
║     對每個樣本 i：                                     ║
║       gᵢ = ∂l(yᵢ, ŷᵢ⁽ᵗ⁻¹⁾)/∂ŷᵢ   ← 誤差方向（一階）  ║
║       hᵢ = ∂²l(yᵢ, ŷᵢ⁽ᵗ⁻¹⁾)/∂ŷᵢ²  ← 誤差曲率（二階）  ║
║                                                      ║
║   Step 2 建立最優決策樹 fₜ（貪婪地逐節點分裂）           ║
║     For 每個候選節點：                                 ║
║       For 每個特徵，每個分裂值：                        ║
║         Gain = ½[G_L²/(H_L+λ) + G_R²/(H_R+λ)        ║
║                 - G_P²/(H_P+λ)] - γ                  ║
║       選擇最大 Gain 的分裂                             ║
║       若最大 Gain ≤ 0，停止分裂（成為葉節點）           ║
║                                                      ║
║   Step 3 計算葉節點輸出值（解析解）                     ║
║       wⱼ* = -Gⱼ / (Hⱼ + λ)                           ║
║                                                      ║
║   Step 4 更新預測值                                    ║
║       ŷᵢ⁽ᵗ⁾ = ŷᵢ⁽ᵗ⁻¹⁾ + η ⋅ fₜ(xᵢ)                   ║
║                                                      ║
║ 輸出：最終模型 F(x) = Σₜ η ⋅ fₜ(x)                    ║
╚══════════════════════════════════════════════════════╝
```

**XGBoost 與傳統 GBDT 的關鍵差異對比**：

| 步驟 | 傳統 GBDT | XGBoost |
|------|---------|---------|
| 損失近似 | 一階泰勒（只用 $g_i$ ） | 二階泰勒（同時用 $g_i$ 和 $h_i$ ） |
| 葉節點值 | 殘差平均值估計 | 解析解 $w_j^* = -G_j/(H_j+\lambda)$ |
| 分裂準則 | 殘差 MSE 最小化 | 通用增益公式（支援任意損失函數） |
| 正則化 | 無（或外部限制樹深） | 內建 $\gamma T + \frac{1}{2}\lambda\|w\|^2$ |
| 特徵搜尋 | 逐特徵逐值遍歷（串行） | 並行 Histogram 演算法 |

---

### 2.10 數學原理小結

| 概念 | 核心公式 | 物理意義 |
|------|---------|---------|
| **目標函數** | $\mathcal{L} = \sum l(y_i, \hat{y}_i) + \sum \Omega(f_k)$ | 準確度 + 複雜度的平衡 |
| **加法訓練** | $\hat{y}^{(t)} = \hat{y}^{(t-1)} + \eta \cdot f_t$ | 每輪修正當前誤差 |
| **梯度（一階）** | $g_i = \partial l / \partial \hat{y}_i$ | 當前誤差的方向 |
| **Hessian（二階）** | $h_i = \partial^2 l / \partial \hat{y}_i^2$ | 當前誤差的曲率 |
| **最優葉節點值** | $w_j^* = -G_j/(H_j + \lambda)$ | 修正殘差的最佳幅度 |
| **分裂增益** | $\text{Gain} = \frac{1}{2}[\cdots] - \gamma$ | 分裂帶來的損失減少量 |

> 💡 **最重要的理解**：XGBoost 的核心創新不在於使用多複雜的樹，而在於用**二階泰勒展開推導出一套統一的優化框架**，使得任何可微損失函數都能高效優化，並配合正則化項和 Histogram 演算法，同時達到高精度與高速度。

---

## 3. XGBoost 套件安裝

### 3.1 安裝指令

```bash
# 使用 pip 安裝
pip install xgboost

# 使用 conda 安裝
conda install -c conda-forge xgboost

# 安裝 GPU 版本（需要 CUDA）
pip install xgboost[gpu]
```

### 3.2 驗證安裝

```python
import xgboost as xgb
print(f"XGBoost version: {xgb.__version__}")

# 檢查 XGBoost 建構資訊（含 GPU 支援）
print(xgb.build_info())
```

### 3.3 主要 API 介面

XGBoost 提供三種 API：

1. **原生 API**（Learning API）：
   ```python
   dtrain = xgb.DMatrix(X_train, label=y_train)
   params = {'max_depth': 3, 'eta': 0.1}
   model = xgb.train(params, dtrain, num_boost_round=100)
   ```

2. **Scikit-learn API**（推薦初學者）：
   ```python
   from xgboost import XGBRegressor, XGBClassifier
   model = XGBRegressor(max_depth=3, learning_rate=0.1)
   model.fit(X_train, y_train)
   ```

3. **Dask API**（分佈式）：
   ```python
   import xgboost as xgb
   dtrain = xgb.dask.DaskDMatrix(client, X_train, y_train)
   ```

**本課程使用 Scikit-learn API**，因其與 sklearn 一致，易於學習。

---

## 4. XGBoost 的超參數

### 4.1 樹結構參數

| 參數 | 說明 | 預設值 | 推薦範圍 |
|------|------|-------|---------|
| **max_depth** | 樹的最大深度 | 6 | 3-10 |
| **min_child_weight** | 子節點最小權重和 | 1 | 1-10 |
| **gamma** | 分裂最小損失減少 | 0 | 0-5 |
| **max_leaves** | 最大葉節點數 | 0（無限制） | 2^depth |

**參數說明**：

- **max_depth**：
  - 控制樹的深度，防止過擬合
  - 化工應用建議：3-6（淺樹通常已足夠）
  
- **min_child_weight**：
  - 子節點樣本的 Hessian 和的最小值
  - 越大越保守（防止過擬合）
  - 不平衡資料建議調高（3-10）

- **gamma**（又稱 min_split_loss）：
  - 分裂節點的最小損失減少
  - 越大越保守
  - 範圍：0-5

### 4.2 Boosting 參數

| 參數 | 說明 | 預設值 | 推薦範圍 |
|------|------|-------|---------|
| **n_estimators** | 樹的數量 | 100 | 50-1000 |
| **learning_rate** (eta) | 學習率 | 0.3 | 0.01-0.3 |
| **subsample** | 樣本採樣比例 | 1.0 | 0.5-1.0 |
| **colsample_bytree** | 特徵採樣比例（每棵樹） | 1.0 | 0.5-1.0 |
| **colsample_bylevel** | 特徵採樣比例（每層） | 1.0 | 0.5-1.0 |
| **colsample_bynode** | 特徵採樣比例（每節點） | 1.0 | 0.5-1.0 |

**參數調整策略**：

```python
# 策略 1：快速測試
params = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5
}

# 策略 2：高準確度（推薦）
params = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8
}

# 策略 3：極致性能（慢）
params = {
    'n_estimators': 1000,
    'learning_rate': 0.01,
    'max_depth': 7,
    'subsample': 0.8,
    'colsample_bytree': 0.8
}
```

### 4.3 正則化參數

| 參數 | 說明 | 預設值 | 推薦範圍 |
|------|------|-------|---------|
| **reg_alpha** | L1 正則化係數 | 0 | 0-1 |
| **reg_lambda** | L2 正則化係數 | 1 | 0-10 |

**正則化作用**：
- **reg_alpha (L1)**：鼓勵稀疏解，特徵選擇
- **reg_lambda (L2)**：平滑權重，防止過擬合

```python
# 過擬合嚴重時加強正則化
params = {
    'reg_alpha': 0.5,   # L1
    'reg_lambda': 2.0   # L2
}
```

### 4.4 學習目標參數

| 參數 | 說明 | 可選值 |
|------|------|-------|
| **objective** | 損失函數 | 'reg:squarederror', 'reg:logistic', 'binary:logistic', 'multi:softmax' 等 |
| **eval_metric** | 評估指標 | 'rmse', 'mae', 'logloss', 'auc', 'error' 等 |

**回歸常用**：
```python
objective='reg:squarederror'  # MSE
eval_metric='rmse'
```

**二元分類常用**：
```python
objective='binary:logistic'  # Log Loss
eval_metric='auc'
```

**多元分類常用**：
```python
objective='multi:softmax'    # 輸出類別
objective='multi:softprob'   # 輸出機率
eval_metric='mlogloss'
```

### 4.5 其他重要參數

| 參數 | 說明 | 預設值 | 建議 |
|------|------|-------|------|
| **random_state** | 隨機種子 | 0 | 設定固定值確保可重現 |
| **n_jobs** | 並行執行緒數 | 1 | -1（使用所有核心） |
| **early_stopping_rounds** | 早停輪數 | None | 10-50 |
| **verbosity** | 日誌級別 | 1 | 0（靜默）、1（警告）、2（資訊）、3（調試） |
| **tree_method** | 樹構建演算法 | 'auto' | 'hist'（快）、'exact'（準確） |

---

## 5. XGBoost 回歸模型實作

### 5.1 基本回歸範例

```python
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 載入資料（假設已準備好）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 建立 XGBoost 回歸模型
model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

# 訓練模型
model.fit(X_train, y_train)

# 預測
y_pred = model.predict(X_test)

# 評估
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")
```

### 5.2 使用驗證集與早停

```python
# 建立驗證集
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

# 訓練時監控驗證集
model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    early_stopping_rounds=50  # 50 輪無改善則停止
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=10  # 每 10 輪顯示一次
)

print(f"最佳迭代次數: {model.best_iteration}")
print(f"最佳分數: {model.best_score:.4f}")
```

### 5.3 特徵重要性分析

XGBoost 訓練完成後，每棵決策樹的每次**節點分裂**都會記錄是哪個特徵、分裂帶來多少收益、影響多少樣本。將所有樹的資訊彙總，就能計算出三種特徵重要性指標。

#### 5.3.1 三種重要性計算方式

**① Weight（使用次數）**

$$\text{Weight}(f) = \sum_{k=1}^{K} \sum_{t \in \mathcal{T}_k} \mathbf{1}[f_t = f]$$

統計特徵 $f$ 在所有 $K$ 棵樹中，被選為**分裂條件的總次數**。

- 計算最簡單，直覺易懂
- **缺點**：連續型特徵的可能分裂點多，容易使次數虛高；對稀疏特徵有偏

---

**② Gain（平均增益）**

$$\text{Gain}(f) = \frac{\sum_{\text{使用 } f \text{ 分裂的節點}} \text{Gain}_\text{split}}{\text{使用 } f \text{ 的分裂次數}}$$

其中每次分裂的增益（來自 Section 2.7）為：

$$\text{Gain}_\text{split} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G_P^2}{H_P+\lambda}\right] - \gamma$$

統計特徵 $f$ 每次分裂帶來的**目標函數平均改善量**。

- 直接反映特徵對模型預測的貢獻
- **推薦使用**：能真實反映特徵的預測能力，不受分裂次數影響

---

**③ Cover（覆蓋樣本數）**

$$\text{Cover}(f) = \frac{\sum_{\text{使用 } f \text{ 分裂的節點}} \sum_{i \in \text{節點}} h_i}{\text{使用 } f \text{ 的分裂次數}}$$

統計特徵 $f$ 每次分裂平均影響多少樣本（以 Hessian $h_i$ 加權計算）。

- 對於 MSE 回歸： $h_i = 1$ ，等同於樣本數
- 對於 Logistic 分類： $h_i = \hat{p}_i(1-\hat{p}_i)$ ，反映預測不確定性
- **用途**：了解特徵在資料分佈上的「覆蓋廣度」

---

#### 5.3.2 三種指標比較

| 指標 | 計算基礎 | 優點 | 缺點 | 適用場景 |
|------|---------|------|------|---------|
| **Weight** | 分裂次數 | 計算快、直觀 | 偏向高基數特徵 | 快速初步篩選 |
| **Gain** | 目標函數改善 | 最能反映預測貢獻 | 稀疏特徵可能被高估 | **一般首選** |
| **Cover** | 影響樣本數 | 反映資料覆蓋廣度 | 直覺較弱 | 分析特徵影響範圍 |

> **建議**：使用 `importance_type='gain'` 作為主要分析依據，同時參考 `weight` 交叉驗證。

---

#### 5.3.3 程式碼實作

```python
import matplotlib.pyplot as plt

# 方法 1：使用 feature_importances_
importances = model.feature_importances_
feature_names = X.columns

# 排序並繪圖
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), feature_names[indices], rotation=45)
plt.title("Feature Importances (Gain)")
plt.tight_layout()
plt.show()

# 方法 2：使用 plot_importance
from xgboost import plot_importance
fig, ax = plt.subplots(figsize=(10, 8))
plot_importance(model, ax=ax, max_num_features=20, importance_type='gain')
plt.tight_layout()
plt.show()
```

**importance_type 選項**：
- **'weight'**：特徵在所有樹中被使用的次數
- **'gain'**：特徵帶來的平均增益
- **'cover'**：特徵影響的樣本平均數量

### 5.4 超參數調整

```python
from sklearn.model_selection import GridSearchCV

# 定義參數網格
param_grid = {
    'n_estimators': [100, 300, 500],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# 建立基礎模型
base_model = XGBRegressor(random_state=42, n_jobs=-1)

# 網格搜尋
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    verbose=1,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print(f"最佳參數: {grid_search.best_params_}")
print(f"最佳分數: {-grid_search.best_score_:.4f}")

# 使用最佳模型
best_model = grid_search.best_estimator_
```

### 5.5 模型保存與載入

```python
import pickle
import joblib

# 方法 1：使用 pickle
with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('xgb_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# 方法 2：使用 joblib（推薦，更快）
joblib.dump(model, 'xgb_model.joblib')
loaded_model = joblib.load('xgb_model.joblib')

# 方法 3：XGBoost 原生格式
model.save_model('xgb_model.json')
loaded_model = XGBRegressor()
loaded_model.load_model('xgb_model.json')
```

---

## 6. XGBoost 分類模型實作

### 6.1 二元分類範例

```python
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

# 建立分類模型
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    eval_metric='auc'
)

# 訓練模型
model.fit(X_train, y_train)

# 預測類別
y_pred = model.predict(X_test)

# 預測機率
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 評估
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"AUC: {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

### 6.2 處理不平衡資料

```python
# 方法 1：使用 scale_pos_weight
pos_ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])

model = XGBClassifier(
    scale_pos_weight=pos_ratio,  # 自動平衡
    max_depth=5,
    n_estimators=200
)

# 方法 2：調整分類閾值
threshold = 0.3  # 降低閾值提高召回率
y_pred_adjusted = (y_pred_proba > threshold).astype(int)
```

### 6.3 多元分類

```python
# 多元分類（3 類以上）
model = XGBClassifier(
    objective='multi:softprob',  # 輸出機率
    num_class=3,  # 類別數量
    n_estimators=200,
    learning_rate=0.05
)

model.fit(X_train, y_train)

# 預測
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# 評估
from sklearn.metrics import accuracy_score
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
```

---

## 7. XGBoost 進階技巧

### 7.1 處理缺失值

XGBoost 可以自動處理缺失值（NaN），會學習最佳的缺失值分配方向。

```python
# XGBoost 自動處理 NaN
# 不需要預先填補缺失值
model = XGBRegressor()
model.fit(X_train, y_train)  # X_train 可包含 NaN
```

### 7.2 自訂損失函數

```python
import numpy as np

def custom_objective(y_true, y_pred):
    """
    自訂損失函數範例：Huber Loss
    返回一階和二階導數
    """
    delta = 1.0
    residual = y_true - y_pred
    
    # 一階導數
    grad = np.where(
        np.abs(residual) <= delta,
        -residual,
        -delta * np.sign(residual)
    )
    
    # 二階導數
    hess = np.where(
        np.abs(residual) <= delta,
        np.ones_like(residual),
        np.zeros_like(residual)
    )
    
    return grad, hess

# 使用自訂損失函數（原生 API）
dtrain = xgb.DMatrix(X_train, label=y_train)
params = {'max_depth': 5, 'eta': 0.1}
model = xgb.train(
    params,
    dtrain,
    num_boost_round=100,
    obj=custom_objective
)
```

### 7.3 交叉驗證

```python
# 使用原生 API 的 cv 函數
dtrain = xgb.DMatrix(X_train, label=y_train)

params = {
    'max_depth': 5,
    'eta': 0.1,
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse'
}

cv_results = xgb.cv(
    params,
    dtrain,
    num_boost_round=100,
    nfold=5,
    metrics='rmse',
    early_stopping_rounds=10,
    verbose_eval=10
)

print(f"最佳輪數: {cv_results.shape[0]}")
print(f"最佳 RMSE: {cv_results['test-rmse-mean'].iloc[-1]:.4f}")
```

### 7.4 學習曲線分析

```python
# 訓練時記錄每輪的分數（XGBoost 1.7+/2.x 推薦於建構子設定 eval_metric）
eval_set = [(X_train, y_train), (X_test, y_test)]

model = XGBRegressor(n_estimators=200, learning_rate=0.05, eval_metric='rmse')
model.fit(
    X_train, y_train,
    eval_set=eval_set,
    verbose=False
)

# 繪製學習曲線
results = model.evals_result()
epochs = len(results['validation_0']['rmse'])
x_axis = range(0, epochs)

plt.figure(figsize=(10, 6))
plt.plot(x_axis, results['validation_0']['rmse'], label='Train')
plt.plot(x_axis, results['validation_1']['rmse'], label='Test')
plt.xlabel('Boosting Round')
plt.ylabel('RMSE')
plt.title('XGBoost Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

### 7.5 SHAP 值解釋性分析

```python
import shap

# 建立 SHAP explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 繪製 SHAP summary plot
shap.summary_plot(shap_values, X_test, plot_type="bar")

# 繪製單一樣本的 SHAP waterfall
shap.waterfall_plot(shap.Explanation(
    values=shap_values[0], 
    base_values=explainer.expected_value, 
    data=X_test.iloc[0]
))
```

---

## 8. XGBoost vs sklearn GradientBoosting 比較

### 8.1 性能比較

```python
import time
from sklearn.ensemble import GradientBoostingRegressor

# sklearn GBDT
start = time.time()
sklearn_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
sklearn_model.fit(X_train, y_train)
sklearn_time = time.time() - start
sklearn_rmse = np.sqrt(mean_squared_error(y_test, sklearn_model.predict(X_test)))

# XGBoost
start = time.time()
xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X_train, y_train)
xgb_time = time.time() - start
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_model.predict(X_test)))

print("性能比較：")
print(f"sklearn GBDT - 訓練時間: {sklearn_time:.2f}s, RMSE: {sklearn_rmse:.4f}")
print(f"XGBoost      - 訓練時間: {xgb_time:.2f}s, RMSE: {xgb_rmse:.4f}")
print(f"速度提升: {sklearn_time/xgb_time:.2f}x")
```

### 8.2 特性對比表

| 特性 | sklearn GBDT | XGBoost |
|------|-------------|---------|
| **訓練速度** | 慢 | 快（2-10x） |
| **記憶體使用** | 高 | 低（優化） |
| **準確度** | 高 | 更高 |
| **正則化** | 無 | L1 + L2 |
| **缺失值處理** | 需預處理 | 自動處理 |
| **並行化** | 無 | 完整支援 |
| **早停** | 基本 | 完整 |
| **API 靈活性** | 中 | 高 |
| **GPU 支援** | 無 | 有 |
| **分佈式計算** | 無 | 有 |

### 8.3 使用建議

**選擇 sklearn GradientBoosting**：
- 資料量小（< 10K 筆）
- 不在意訓練速度
- 不需要特殊功能
- 希望程式碼簡單

**選擇 XGBoost**：
- 追求最高準確度
- 資料量大（> 10K 筆）
- 有缺失值需處理
- 需要快速訓練
- 需要進階功能（自訂損失、GPU 加速等）

---

## 9. 化工領域應用案例

### 9.1 案例一：反應器產率預測

**背景**：預測化學反應器的產物產率

**特徵**：
- 溫度 (Temperature)
- 壓力 (Pressure)
- 催化劑用量 (Catalyst Amount)
- 反應時間 (Reaction Time)
- 原料配比 (Feed Ratio)

```python
# 建立模型
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# 訓練
model.fit(X_train, y_train)

# 特徵重要性
plot_importance(model, importance_type='gain', max_num_features=10)

# 結果：發現溫度和催化劑用量最重要
```

### 9.2 案例二：設備故障分類

**背景**：預測設備是否會在未來 7 天內故障

**類別**：
- 0: 正常
- 1: 故障

```python
# 處理不平衡資料
pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    scale_pos_weight=pos_ratio,
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    eval_metric='auc',
    early_stopping_rounds=50
)

# 使用驗證集與早停
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=10
)

# 評估
y_pred_proba = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_pred_proba)
print(f"AUC: {auc:.4f}")
```

### 9.3 案例三：蒸餾塔溫度控制

**背景**：預測蒸餾塔頂溫度

**挑戰**：
- 時間序列資料
- 需要滯後特徵

```python
# 建立滯後特徵
def create_lag_features(df, target_col, lags=[1, 2, 3, 5, 10]):
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    return df.dropna()

# 特徵工程
df = create_lag_features(df, 'temperature')

# 訓練模型
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9
)

model.fit(X_train, y_train)

# 時間序列預測
y_pred = model.predict(X_test)
```

---

## 10. 實戰案例分析

本章節基於兩個完整的 Notebook 實戰演練，展示 XGBoost 在回歸與分類任務中的應用。

---

### 10.1 案例一：化工設備故障診斷（分類任務）

#### 10.1.1 案例背景

**問題描述**：化工設備故障多分類診斷系統（對應 `Unit13_XGBoost_Classification.ipynb`）  
**數據規模**：150,000 個時間序列數據點（60% 訓練 / 20% 驗證 / 20% 測試）  
**特徵數量**：30 個（15 感測器 + 8 設備參數 + 7 衍生特徵）  
**預測目標**：7 種設備狀態（極度不平衡，正常與緊急停機比例約 70：1）

**類別分佈（實測抽樣統計）**：
- 0：正常運行 (`Normal`) — 104,965 筆 (69.98%)
- 1：輕微磨損 (`Minor Wear`) — 22,545 筆 (15.03%)
- 2：溫度異常 (`Temp Abnormal`) — 7,648 筆 (5.10%)
- 3：壓力波動 (`Pressure Fluct`) — 5,958 筆 (3.97%)
- 4：洩漏警告 (`Leak Warning`) — 4,444 筆 (2.96%)
- 5：嚴重故障 (`Severe Fault`) — 2,961 筆 (1.97%)
- 6：緊急停機 (`Emergency Stop`) — 1,479 筆 (0.99%) ⚠️

![類別分佈視覺化](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/class_distribution.png)

**數據特徵類型**：

1. **感測器數據（15 個）**：
   - 溫度：入口 / 出口 / 壁面 / 環境
   - 壓力：進料 / 出料 / 差壓
   - 流量：進料 / 產品 / 循環
   - 振動：X / Y / Z 軸
   - 聲音 (`Noise_Level`)、電流消耗 (`Current`)

2. **設備參數（8 個）**：
   - 運行時間、啟停次數、維護間隔 (`Days_Since_Maintenance`)
   - 設備年齡、型號 (`Equipment_Model`)、操作員、班次
   - 負載率 (`Load_Factor`)

3. **衍生特徵（7 個）**：
   - 入出口溫差 (`Temp_Diff_IO`)、壁面環境溫差 (`Temp_Diff_Ambient`)、壓降比 (`Pressure_Drop_Ratio`)、振動幅度 (`Vibration_Magnitude`)
   - 時間特徵 (`Hour_of_Day`)
   - 設備健康指數 (`Health_Index`)、異常計數 (`Abnormal_Count`)

![關鍵特徵類別密度分佈](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/feature_distribution_by_class.png)

> 💡 **EDA 觀察**：以機率密度正規化直方圖檢視 4 項核心指標，可見 `Temp_Inlet` 對溫度異常具明顯右移區分度，`Pressure_Diff` 在壓力波動時變異大幅拓寬，`Vibration_Magnitude` 與 `Health_Index` 則呈現漸進式劣化偏移。

#### 10.1.2 防洩漏數據前處理與不平衡處理策略

本實戰特別落實「**嚴格防資料洩漏**」與「**XGBoost 原生缺失值處理**」雙軌設計：
- **XGBoost 模型**：直接輸入含 5% 隨機缺失值（前 10 個核心感測器欄位共約 74,565 個 `NaN`）之特徵，由演算法自動學習最佳預設分支方向。
- **sklearn 基線模型（LR / RF / SVM / GBDT）**：在 60% / 20% / 20% 分層抽樣分割**之後**，僅於訓練集擬合 `SimpleImputer(strategy='median')` 與 `StandardScaler()`，再轉換驗證與測試集，徹底杜絕資料洩漏。

**處理極度不平衡多分類的方法**：
```python
from sklearn.utils.class_weight import compute_sample_weight

# 1. 計算多分類平衡樣本權重（依各類別頻率反比加權）
sample_weights = compute_sample_weight('balanced', y_train)

# 2. 在 XGBoost 中使用（XGBoost 1.x 用 gpu_hist；2.x 改用 tree_method='hist', device='cuda'）
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method='gpu_hist',
    gpu_id=0,
    eval_metric='mlogloss',
    early_stopping_rounds=30,
    random_state=42
)

xgb_model.fit(
    X_train, y_train,              # 直接接收含 NaN 缺失值之特徵
    eval_set=[(X_val, y_val)],
    sample_weight=sample_weights,  # 關鍵：處理 70:1 極度不平衡
    verbose=False
)
```

**數據分割策略**：
- 訓練集：60% (90,000 筆)
- 驗證集：20% (30,000 筆)
- 測試集：20% (30,000 筆)
- 使用分層抽樣（`stratify=y`）確保 7 個類別在三份資料集中比例完全一致。

#### 10.1.3 模型性能比較

在相同的 30,000 筆獨立測試集上對比 6 個模型（實測結果已同步匯出至 `model_comparison.csv`）：

| 模型 | Accuracy | F1 (Macro) | F1 (Weighted) | 訓練時間 (秒) | 相較 sklearn GBDT 加速 |
|------|----------|------------|---------------|--------------|----------------------|
| **XGBoost (GPU, `gpu_hist`)** | **0.8414** | 0.7554 | **0.8471** | **9.53** ⚡ | **66.3x** |
| **XGBoost (CPU, `hist`)** | 0.8408 | 0.7555 | 0.8466 | 15.68 | **40.3x** |
| Random Forest | 0.8380 | 0.7441 | 0.8427 | **4.43** | 142.5x |
| sklearn GBDT (50 棵樹) | 0.8273 | **0.7560** | 0.8364 | 631.53 🐢 | 1.0x (基準) |
| Logistic Regression | 0.8052 | 0.7196 | 0.8160 | 14.87 | 42.5x |
| SVM (RBF, 20K 子集) | 0.7938 | 0.7295 | 0.8090 | 159.39 | 4.0x |

![模型性能比較](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/model_comparison.png)

#### 10.1.4 關鍵發現與分析

**1️⃣ XGBoost 綜合表現居冠，與 Random Forest 差距收斂的原因**

- **XGBoost (GPU)** 在 Accuracy (`0.8414`) 與 F1 (Weighted) (`0.8471`) 均居第一，且於含 5% 原始缺失值的情況下無需填補即超越所有經過中位數填補的基線模型。
- XGBoost (GPU) 的 F1 (Weighted) 比 Random Forest (`0.8427`) 高 **+0.43%**（Accuracy 高 **+0.34%**），差距看似不大，背後有明確的工程原因：

| 原因 | 說明 |
|------|------|
| **特徵工程充分** | `Abnormal_Count`、`Temp_Diff_Ambient`、`Vibration_Magnitude` 等衍生特徵已清晰表徵主要故障模式 |
| **多數類別分離度高** | 溫度異常、壓力波動、洩漏警告的物理特徵邊界明確，樹模型皆易識別 |
| **Random Forest 配置得當** | `max_depth=15, n_estimators=100, class_weight='balanced'` 已具強大表達力 |
| **極少數類別樣本重疊** | Severe Fault 與 Emergency Stop 共用高噪音與高壁溫特徵，形成 Bayes 誤差瓶頸 |

**2️⃣ 訓練速度對比（XGBoost 的系統層面優勢）**

```
sklearn GBDT (50 trees):  631.53 秒（單核心序列構樹，耗時超過 10 分鐘）
SVM (僅用 20K 子集):      159.39 秒（核矩陣隨樣本數超線性膨脹）
XGBoost (CPU, 300 trees):  15.68 秒（較 sklearn GBDT 快 40.3x，樹數多 6 倍！）
XGBoost (GPU, 300 trees):   9.53 秒（較 sklearn GBDT 快 66.3x，較 CPU 快 1.65x）
Random Forest (100 trees):  4.43 秒（多核心平行最快，但 F1 Macro 落後 1.13%）
```

- **GPU 加速效果**：在 90K 訓練樣本（150K 總樣本）下，GPU 相較 CPU 加速 **1.65x**；當資料量超過 500K 或特徵維度破百時，GPU 的平行直方圖加速將更為顯著。

**3️⃣ 類別不平衡與各類別詳細表現（Classification Report）**

以下為最佳模型 **XGBoost (GPU)** 於 30,000 筆測試集上之各類別詳細指標（同步自 `classification_report.csv`）：

| 類別 | Precision | Recall | F1-Score | Support | 診斷解讀 |
|------|-----------|--------|----------|---------|----------|
| **Normal** | 0.9286 | 0.8599 | 0.8930 | 20,993 | 主體類別高精確率；部分樣本被保守判為 Minor Wear |
| **Minor Wear** | 0.5223 | 0.7013 | 0.5987 | 4,509 | 與正常運行的振動分佈重疊，誤報較多 |
| **Temp Abnormal** | 0.9656 | 0.9725 | 0.9691 | 1,530 | 入口/出口溫度特徵顯著，診斷極精準 |
| **Pressure Fluct** | 0.9442 | 0.9513 | 0.9477 | 1,191 | 壓差波動特徵清晰，F1 近 0.95 |
| **Leak Warning** | 0.9772 | 0.9651 | 0.9711 | 889 | 產品流量驟降訊號明確，F1 居七類之冠 |
| **Severe Fault** | 0.6616 | 0.8750 | 0.7535 | 592 | 高召回率 (87.5%)，吸收大量鄰近緊急停機樣本 |
| **Emergency Stop** | 0.2952 | 0.1047 | 0.1546 | 296 | 僅佔 1%，與 Severe Fault 特徵高度重疊 |
| **Macro Avg** | 0.7564 | 0.7757 | 0.7554 | 30,000 | 反映少數類別整體辨識瓶頸 |
| **Weighted Avg** | 0.8600 | 0.8414 | 0.8471 | 30,000 | 整體加權綜合表現優異 |

#### 10.1.5 混淆矩陣與 ROC / PR 曲線深度診斷

![Confusion Matrix](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/confusion_matrix_xgboost.png)

**混淆矩陣關鍵觀察**：
- **高純度故障類別**：`Temp Abnormal`（1,488 / 1,530）、`Pressure Fluct`（1,133 / 1,191）與 `Leak Warning`（858 / 889）幾乎全部落在對角線上，展現極高診斷可靠度。
- **邊界混淆區一（Normal ↔ Minor Wear）**：2,880 筆 Normal 被預測為 Minor Wear、1,335 筆 Minor Wear 被預測為 Normal，反映初期磨損與正常背景振動存在漸進重疊區。
- **邊界混淆區二（Severe Fault ↔ Emergency Stop）**：296 筆真實 `Emergency Stop` 中有 **265 筆（89.5%）被判為 Severe Fault、0 筆漏判為 Normal**！換言之，模型 100% 攔截了所有重度危險狀態（Severe + Emergency 合併召回率為 100%），只是在最後一哩路（Class 5 vs Class 6）難以僅靠相同感測器區分。

![ROC 與 PR 曲線](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/roc_pr_curves.png)

**ROC-AUC vs PR-AUC 經典教學洞見**：
- 觀察右圖與左圖的劇烈反差：`Emergency Stop` 的 **ROC-AUC 高達 0.990**，看似幾近完美，但其 **PR-AUC 卻僅為 0.322**（`Severe Fault` 亦為 ROC-AUC `0.995` vs PR-AUC `0.680`）。
- **物理與數學原因**：在 70：1 極度不平衡資料下，絕大多數負樣本（29,704 筆）都輕易被排除，使得 False Positive Rate 極低，從而撐高 ROC-AUC；相對地，Precision-Recall 曲線直接衡量正類檢出純度，能誠實揭露極少數類別的真實挑戰。因此**化工安全診斷務必同時審查 PR-AUC 與混淆矩陣**。

#### 10.1.6 特徵重要性分析（Gain 實測排名）

![Feature Importance](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/feature_importance.png)

**XGBoost (GPU) Top 10 最重要特徵（同步自 `feature_importance.csv`）**：

| 排名 | 特徵名稱 | Gain 重要性分數 | 特徵類型 | 物理與故障機制意義 |
|------|---------|----------------|---------|------------------|
| 1 | **`Noise_Level`** | **0.2048** | 感測器 | 嚴重故障與緊急停機（Class 5–6）最顯著的聲學異常訊號 |
| 2 | **`Abnormal_Count`** | **0.1459** | 衍生特徵 | 整合多感測器越界次數，精準分離中重度故障（Class 2–6） |
| 3 | **`Temp_Inlet`** | **0.0808** | 感測器 | 溫度異常（Class 2）之核心觸發變數 |
| 4 | **`Days_Since_Maintenance`** | **0.0743** | 設備參數 | 維護間隔越長，中重度故障（Class 3–6）機率顯著上升 |
| 5 | **`Temp_Diff_Ambient`** | **0.0619** | 衍生特徵 | 壁面與環境溫差，有效捕捉嚴重過熱與散熱失效 |
| 6 | **`Flow_Product`** | **0.0559** | 感測器 | 洩漏警告（Class 4）造成產品流量驟降的直接證據 |
| 7 | **`Current`** | **0.0553** | 感測器 | Class 4–6 發生時驅動馬達電流顯著飆升 |
| 8 | **`Vibration_Magnitude`** | **0.0420** | 衍生特徵 | 三軸合成振動幅度，主導輕微磨損（Class 1）與重度故障偵測 |
| 9 | **`Temp_Outlet`** | **0.0308** | 感測器 | 出口溫度異常，與 `Temp_Inlet` 共同鎖定熱異常 |
| 10 | **`Start_Stop_Count`** | **0.0272** | 設備參數 | 頻繁啟停累積機械熱應力，關聯重度故障風險 |

> 💡 **關鍵洞察**：
> - 前 10 名特徵累計貢獻超過 **77.9%** 的總分裂增益，涵蓋了所有 7 種故障的核心物理誘因（聲學、溫度、流量、電流、振動與維護歷史）。
> - 值得注意的是，複合指標 `Health_Index` 排名第 13 位 (`0.0158`)，因為 XGBoost 能直接由 `Vibration_Magnitude`、`Days_Since_Maintenance` 與 `Start_Stop_Count` 自行切出更精細的非線性條件，而不必完全依賴人工線性加權公式。

#### 10.1.7 數據規模影響分析

![Data Scaling Analysis](outputs/P3_Unit13_XGBoost_Classification_Advanced/figs/data_scaling_analysis.png)

以固定輕量配置（`n_estimators=50, max_depth=6, learning_rate=0.1`, CPU `hist`）於不同訓練樣本數下實測（同步自 `data_scaling.csv`）：

| 訓練樣本數 | Accuracy | F1 (Macro) | F1 (Weighted) | 訓練時間 (秒) |
|-----------|----------|------------|---------------|--------------|
| 5,000 | 0.8084 | 0.7414 | 0.8212 | 0.71 |
| 10,000 | 0.8072 | 0.7468 | 0.8208 | 0.86 |
| 30,000 | 0.8009 | 0.7346 | 0.8154 | 1.18 |
| 50,000 | 0.8068 | 0.7482 | 0.8204 | 1.47 |
| 85,000 | **0.8164** | **0.7569** | **0.8284** | 1.96 |

**觀察與解讀**：
- 當訓練樣本數從 5K 成長 17 倍至 85K，XGBoost (`hist`) 訓練時間僅由 `0.71s` 溫和增至 `1.96s`（僅 2.76 倍，展現極佳的直方圖分箱擴展性）。
- 在 50 棵樹的淺配置下，樣本數增至 85K 時 F1 (Macro) 提升至 `0.7569`；進一步增加樹數量至 300 棵與深度至 8（10.1.3 節完整模型），F1 (Weighted) 再躍升至 `0.8471`。

#### 10.1.8 實務部署建議

**1. 模型選擇**：
- **追求最高綜合 F1 與缺失值穩健性**：XGBoost GPU / CPU（F1 Weighted `0.8471`，無需線上缺失值填補管線）。
- **追求極致訓練效率與低維護成本**：Random Forest（`4.43s`，F1 Weighted `0.8427`，但需維護填補器）。
- **超低延遲線性基準**：Logistic Regression（`14.87s`，F1 Weighted `0.8160`）。

**2. 安全關鍵告警策略（針對 Emergency Stop）**：
- 混淆矩陣顯示模型已 100% 攔截 `Severe Fault + Emergency Stop`；部署時應將 `P(Class 5) + P(Class 6)` 合併設為「紅色高危告警」，並調降 Class 6 的觸發機率閾值（如由 argmax 改為 `> 0.20`），以最大化緊急停機召回率。
- 即時監控核心 Top 5 感測與衍生指標：
```python
monitor_features = [
    'Noise_Level',
    'Abnormal_Count',
    'Temp_Inlet',
    'Days_Since_Maintenance',
    'Temp_Diff_Ambient'
]
```

**3. 持續改進方向**：
- 導入針對極少數故障（Class 6）的專屬感測器（如急停閥狀態、軸承高頻加速度計）以打破與 Class 5 的特徵重疊。
- 搭配時間窗滾動斜率（如過去 1 小時溫升速率 $\Delta T / \Delta t$ ）捕捉故障惡化趨勢。

---

### 10.2 案例二：化工廠能源消耗預測（回歸任務）

#### 10.2.1 案例背景

**問題描述**：預測化工廠每小時能源消耗（對應 `Unit13_XGBoost_Regression.ipynb`）  
**數據規模**：100,000 筆每小時歷史生產模擬數據  
**特徵數量**：27 個（10 基礎 + 15 衍生 + 2 類別）  
**預測目標**：每小時能源消耗 (`Energy_Consumption`, kWh) — 連續值回歸  
**挑戰**：5 個核心感測器含 5% 缺失值（共 25,000 個 `NaN`）、3 個核心變數含 10% 異常值（正常值的 2–5 倍）、日內週期與季節性波動。

**特徵分類**：

1. **基礎特徵（10 個）**：
   - `Feed_Flow` (進料流量, kg/h)、`Feed_Temp` (進料溫度, °C)、`Pressure` (反應壓力, bar)、`Composition` (進料組成, mol fraction)
   - `Steam_Flow` (蒸汽流量, kg/h)、`Cooling_Water` (冷卻水流量, m³/h)
   - `Ambient_Temp` (環境溫度, °C)、`Humidity` (濕度, %)
   - `Operating_Hours` (累計運行時間, h)、`Load_Factor` (負載率, 0–1)

2. **類別特徵（2 個）**：
   - `Equipment_Status` (設備狀態：A / B / C)
   - `Operation_Mode` (操作模式：1 / 2 / 3)

3. **衍生特徵（15 個）**：
   - 時間特徵（4 個）：`Hour`, `Day_of_Week`, `Month`, `Season`
   - 10 小時滾動統計（4 個）：`Feed_Flow_Mean`, `Feed_Flow_Std`, `Feed_Temp_Max`, `Feed_Temp_Min`
   - 交互特徵（2 個）：`Temp_Flow_Interaction`, `Pressure_Composition_Interaction`
   - 多項式特徵（2 個）：`Temp_Squared`, `Flow_Cubed`（捕捉三次方非線性輸送能耗）
   - 滯後特徵（2 個）：`Feed_Flow_Lag1`, `Feed_Temp_Lag2`
   - 溫差特徵（1 個）：`Temp_Diff_Ambient`（進料溫度 − 環境溫度）

#### 10.2.2 數據分佈與挑戰摘要

**數據分佈特徵**：
- 能源消耗主要落在約 240–770 kWh（受流量三次方、溫度與設備老化綜合影響），並含標準差 $\sigma = 8\text{ kWh}$ 的量測隨機雜訊（決定了任何無過擬合模型的理論 RMSE 下界約為 8 kWh）。
- 存在顯著的日內週期性效應（正弦變化）與季節性效應（夏季耗能較高、冬季較低）。
- 5% 隨機缺失值注入於 `Feed_Flow`、`Feed_Temp`、`Pressure`、`Steam_Flow`、`Cooling_Water`（各 5,000 筆）；10% 異常值（2–5 倍尖峰）注入於 `Feed_Flow`、`Feed_Temp`、`Pressure`。

#### 10.2.3 XGBoost 模型訓練策略

**數據切分**：
- 訓練集：60,000 筆 (60%)
- 驗證集：20,000 筆 (20%) — 用於早停監控（`early_stopping_rounds=50`）
- 測試集：20,000 筆 (20%) — 最終獨立性能評估

**處理缺失值與類別變數**：
- **XGBoost**：直接接收含 5% `NaN` 缺失值之原始特徵，搭配 `LabelEncoder` 轉換 `Equipment_Status` 與 `Operation_Mode`。
- **基線模型（Linear Regression / Random Forest / sklearn GBDT）**：在資料切分後僅對訓練集擬合 `SimpleImputer(strategy='mean')` 填補缺失值，避免資料洩漏。

```python
from xgboost import XGBRegressor

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method='hist',        # GPU 加速可改為 gpu_hist (1.x) 或 device='cuda' (2.x)
    eval_metric='rmse',
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(
    X_train, y_train,          # 直接使用含缺失值的數據
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False
)
```

#### 10.2.4 模型性能比較

在相同的 20,000 筆測試集上對比 5 個回歸模型（實測結果已同步匯出至 `model_comparison.csv`）：

| 模型 | 訓練時間 | Test RMSE (kWh) | Test MAE (kWh) | Test $R^2$ | 相對基準時間 | RMSE 改善 (vs LR) |
|------|---------|-----------------|----------------|------------|-------------|------------------|
| **Linear Regression** | **0.10s** | 11.44 | 9.06 | 0.9819 | 1.0x (基準) | 0.0% |
| **Random Forest** | 16.59s | 16.46 | 13.00 | 0.9625 | 161.4x | **-43.9%** ⬇️ |
| **sklearn GBDT** | 119.03s | 10.84 | 8.56 | 0.9837 | 1158.3x ⚠️ | +5.2% |
| **XGBoost (CPU)** | **6.59s** | **9.69** | 7.65 | **0.9870** | 64.1x | **+15.3%** ⭐ |
| **XGBoost (GPU)** | **4.13s** | **9.70** | **7.64** | **0.9870** | 40.2x 🚀 | **+15.2%** ⭐ |

**關鍵發現**：

1. **XGBoost 速度與精度雙冠**：
   - 比 sklearn GBDT 快 **18.1 倍**（CPU）與 **28.8 倍**（GPU），且 RMSE 顯著再降 **10.6%**（10.84 → 9.69 kWh）。
   - 比 Random Forest 快 **2.52 倍**（CPU）/ **4.02 倍**（GPU），且 $R^2$ 提升 **+2.45%**。
2. **GPU 加速效果**：
   - 在 60K 訓練樣本下，GPU (`4.13s`) 相較 CPU (`6.59s`) 加速 **1.59x**，且測試集 $R^2$ 完全一致 (`0.9870`)。
3. **極度逼近理論雜訊下界**：
   - 本資料注入了 $\sigma = 8\text{ kWh}$ 的不可約隨機雜訊加上 5% 缺失值與 10% 感測器尖峰異常值，XGBoost 仍達成 `RMSE = 9.69 kWh` 與 `R² = 0.9870`（相較 Linear Regression RMSE 改善 **15.3%**）。
4. **為什麼 Random Forest 表現不如 Linear Regression？**
   - 因特徵工程已顯式展開 `Flow_Cubed` 與 `Temp_Squared`，使 Linear Regression 得以直接利用這些非線性基底（達到 $R^2 = 0.9819$ ）；反觀 Random Forest 受限於 `max_depth=15` 與每節點隨機抽樣策略，且面對 10% 異常尖峰放大效應時易產生切點偏移，導致 `RMSE = 16.46 kWh`。

#### 10.2.5 特徵重要性分析

**XGBoost (CPU) 特徵重要性 (Gain) — Top 10（同步自 `feature_importance.csv`）**：

| 排名 | 特徵名稱 | Gain 重要性 | 物理與製程解釋 |
|------|---------|------------|--------------|
| 1 | **`Flow_Cubed`** | **0.6019** | 流量三次方（泵浦／壓縮機輸送能耗之強非線性主導項）⭐ |
| 2 | **`Operating_Hours`** | **0.1158** | 設備累計運行時間（熱交換器結垢與機組老化造成能耗緩升） |
| 3 | **`Pressure_Composition_Interaction`** | **0.0590** | 壓力 × 組成交互作用 |
| 4 | **`Feed_Flow`** | **0.0509** | 基礎進料流量 |
| 5 | **`Equipment_Status_Encoded`** | **0.0482** | 設備狀態等級（A / B / C 基礎耗能階躍） |
| 6 | **`Operation_Mode_Encoded`** | **0.0308** | 操作模式（1 / 2 / 3 產能檔位） |
| 7 | **`Temp_Flow_Interaction`** | **0.0202** | 溫度 × 流量熱負荷交互項 |
| 8 | **`Steam_Flow`** | **0.0135** | 公用工程蒸汽流量 |
| 9 | **`Season`** | **0.0127** | 季節環境效應 |
| 10 | **`Pressure`** | **0.0075** | 反應系統壓力 |

**關鍵洞察**：
- `Flow_Cubed` 單項即貢獻 **60.19%** 的總分裂增益，Top 5 特徵累計貢獻高達 **87.59%**，Top 10 累計達 **96.05%**。
- 即使 `Feed_Flow` 本身含有 5% 缺失值與 10% 異常值，XGBoost 仍能藉由未受汙染的衍生交互項（`Flow_Cubed`、`Temp_Flow_Interaction`）與自動缺失路由維持極高精度。

#### 10.2.6 視覺化分析與數據規模擴展性

**1. 模型性能對比圖（三合一）**：

![Model Comparison](outputs/P3_Unit13_XGBoost_Regression_Advanced/figs/model_comparison.png)

- **左圖（訓練時間）**：sklearn GBDT `119.03s` 遠高於 XGBoost CPU `6.59s` 與 GPU `4.13s`。
- **中圖（預測誤差）**：XGBoost 達成最低測試 RMSE (`9.69` / `9.70 kWh`)，大幅領先 Random Forest (`16.46 kWh`)。
- **右圖（模型擬合，聚焦 0.94–1.00）**：XGBoost 雙雙以 `R² = 0.9870` 領先全場。

**2. 特徵重要性圖（Top 15）**：

![Feature Importance](outputs/P3_Unit13_XGBoost_Regression_Advanced/figs/feature_importance.png)

**3. 數據規模影響分析（1,000 → 60,000 實際訓練樣本）**：

![Data Scaling](outputs/P3_Unit13_XGBoost_Regression_Advanced/figs/data_scaling_analysis.png)

實測數據（同步自 `data_scaling.csv`，XGBoost 200 棵樹 GPU vs sklearn GBDT 100 棵樹）：

| 訓練樣本數 | XGBoost 訓練時間 | XGBoost Test RMSE | XGBoost Test $R^2$ | sklearn GBDT 訓練時間 | sklearn GBDT Test RMSE | 加速倍率 |
|-----------|----------------|-------------------|--------------------|----------------------|----------------------|---------|
| 1,000 | 1.09s | 19.19 | 0.9491 | 1.46s | 19.51 | 1.3x |
| 5,000 | 1.16s | 13.21 | 0.9758 | 7.54s | 13.33 | 6.5x |
| 10,000 | 1.26s | 11.84 | 0.9806 | 15.63s | 12.28 | 12.4x |
| 20,000 | 1.32s | 11.07 | 0.9830 | 33.25s | 11.60 | 25.2x |
| 40,000 | 1.46s | 10.47 | 0.9848 | 73.36s | 11.11 | **50.4x** |
| 60,000 | 1.47s | **10.26** | **0.9854** | — | — | — |

- **訓練時間**：隨著訓練樣本數從 1K 增至 40K，sklearn GBDT 訓練時間暴增 **50.2 倍**（1.46s → 73.36s），而 XGBoost GPU 幾乎維持常數級成長（1.09s → 1.46s），在 40K 樣本時已達 **50.4 倍加速**！
- **誤差收斂**：樣本數達 20K 以上後 RMSE 進入平緩收斂區（`11.07` → `10.26 kWh`），若進一步提升至 500 棵樹搭配早停（10.2.4 節完整模型），可再下探至 `9.69 kWh`。

#### 10.2.7 模型診斷與驗證（學習曲線、Parity Plot 與殘差分佈）

![XGBoost 回歸三合一診斷圖](outputs/P3_Unit13_XGBoost_Regression_Advanced/figs/xgb_diagnostics.png)

**實測診斷結果解讀（XGBoost GPU，測試集 20,000 筆）**：
- **左圖（學習曲線）**：前 100 輪內 Train 與 Validation RMSE 同步急速下降並貼合收斂，無明顯過擬合裂口；驗證集 RMSE 於第 **487 輪**達到最優（CPU 模型於第 **499 輪**達到最優）。
- **中圖（Parity Plot）**：預測值與實際能耗在 240–770 kWh 全操作域緊密分佈於理想對角線 $y = x$ 兩側（ $R^2 = 0.9870$ ），高低負載區皆無系統性偏折。
- **右圖（殘差分佈）**：殘差均值 `-0.1512 kWh`（幾近零偏差）、標準差 `9.6969 kWh`、偏度 (Skewness) `-0.0030`、峰度 (Kurtosis) `0.4088`，高度貼合零均值常態分佈曲線，證實模型已充分榨取製程規律，殘餘誤差主要來自物理隨機量測雜訊。

#### 10.2.8 實務部署建議

**1. 模型選擇**：
- **生產環境監控與節能排程**：XGBoost (GPU / CPU) — 精度最高（RMSE `9.69 kWh`, $R^2 = 0.9870$ ）且原生容忍感測器缺值。
- **極低資源邊緣節點**：Linear Regression（`0.10s`, $R^2 = 0.9819$ ），前提是前端已計算完整非線性特徵且具穩定缺失值填補機制。

**2. 監控與即時歸因告警**：
```python
# 即時預測能源消耗並以 pred_contribs 進行特徵貢獻歸因
def predict_with_monitoring(model, X_new, threshold=600.0):
    y_pred = model.predict(X_new)
    if y_pred[0] > threshold:
        print(f"⚠️ 警告：預測能耗 {y_pred[0]:.2f} kWh > {threshold}")
        # 透過 TreeSHAP 內建 pred_contribs 拆解單筆樣本各特徵貢獻
        contrib = model.get_booster().predict(
            xgb.DMatrix(X_new), pred_contribs=True
        )[0][:-1]  # 最後一欄為 bias term
        top_idx = np.argsort(contrib)[::-1][:5]
        for idx in top_idx:
            print(f"  + {X_new.columns[idx]}: {contrib[idx]:+.2f} kWh")
    return y_pred
```

**3. 持續優化與經濟效益估算（情境推估）**：
- 若原工廠人工經驗預測誤差約 `MAE = 12.5 kWh`，導入 XGBoost（實測 `MAE = 7.64 kWh`）可降低誤差約 **38.9%**（節省誤差幅度 `4.86 kWh`）。
- 建議定期（每月／每季）重訓以追蹤設備老化曲線（`Operating_Hours` 漂移），並納入能耗本身的歷史滯後項進一步提升短期預測力。

#### 10.2.9 雙實戰案例對比總結

| 維度 | 回歸任務（能耗預測） | 分類任務（故障診斷） |
|------|---------------------|---------------------|
| **對應 Notebook** | `Unit13_XGBoost_Regression.ipynb` | `Unit13_XGBoost_Classification.ipynb` |
| **數據規模** | 100,000 筆（60K / 20K / 20K） | 150,000 筆（90K / 30K / 30K） |
| **特徵數量** | 27 個（10 基礎 + 15 衍生 + 2 類別） | 30 個（15 感測器 + 8 參數 + 7 衍生） |
| **目標變數** | 連續值（每小時能耗 kWh） | 7 類別（70：1 極度不平衡） |
| **最佳模型表現** | XGBoost CPU/GPU ($R^2=0.9870$, RMSE `9.69`) | XGBoost GPU (F1-W `0.8471`, Acc `0.8414`) |
| **訓練時間 (GPU / CPU)** | `4.13s` / `6.59s` | `9.53s` / `15.68s` |
| **GPU 加速比 (vs CPU)** | **1.59x** | **1.65x** |
| **vs sklearn GBDT** | 快 **28.8x**，RMSE 改善 **10.6%** | 快 **66.3x**，F1 (Weighted) 高 **+1.06%** |
| **vs Random Forest** | 快 **4.02x**， $R^2$ 高 **+2.45%** | F1 (Weighted) 高 **+0.43%**（RF 訓練較快） |
| **Top 3 關鍵特徵 (Gain)** | `Flow_Cubed` (60.2%)、`Operating_Hours` (11.6%)、`Pressure_Composition` (5.9%) | `Noise_Level` (20.5%)、`Abnormal_Count` (14.6%)、`Temp_Inlet` (8.1%) |
| **缺失值處理** | XGBoost 原生處理（5% `NaN`） | XGBoost 原生處理（5% `NaN`） |
| **類別不平衡處理** | 不適用 | `compute_sample_weight('balanced')` |
| **核心超參數與最佳輪次** | `n_estimators=500, max_depth=7`（GPU 第 **487** 輪） | `n_estimators=300, max_depth=8`（第 **299** 輪） |

**共同結論**：
1. **XGBoost 綜合表現全面領先傳統演算法**（大幅超越 sklearn GBDT 之速度，並於兩大任務皆達成最高預測表現）。
2. **GPU 加速在 100K–150K 級距提供 1.59–1.65x 穩定加速**，超過 500K 筆時效益將進一步放大。
3. **防洩漏與原生缺失值路由兼具便利與精度**：無需為線上推論維護額外填補器即可穩定處理 5% 感測器缺值。
4. **可解釋性與化工物理高度一致**：兩案例之 Gain 特徵重要性與診斷圖表皆清楚對應製程熱力、流體輸送與設備劣化機制。

---

## 11. 最佳實踐與調參策略

### 11.1 超參數調整流程

**步驟 1：固定樹數量，調整樹結構**

```python
# 先用較多樹，調整 max_depth 和 min_child_weight
param_grid = {
    'max_depth': [3, 5, 7, 9],
    'min_child_weight': [1, 3, 5, 7]
}

model = XGBRegressor(n_estimators=500, learning_rate=0.1)
```

**步驟 2：調整學習率與樹數量**

```python
# 找到最佳樹結構後，調整 learning_rate 和 n_estimators
param_grid = {
    'n_estimators': [100, 300, 500, 1000],
    'learning_rate': [0.01, 0.03, 0.05, 0.1]
}
```

**步驟 3：加入採樣與正則化**

```python
param_grid = {
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha': [0, 0.1, 0.5, 1],
    'reg_lambda': [0.5, 1, 2, 5]
}
```

### 11.2 常見問題與解決方案

| 問題 | 可能原因 | 解決方案 |
|------|---------|---------|
| **過擬合** | 樹太深、太多樹 | 降低 max_depth，增加 min_child_weight，加強正則化 |
| **欠擬合** | 樹太淺、學習率太小 | 增加 max_depth，提高 learning_rate |
| **訓練太慢** | 資料量大、樹太多 | 使用 tree_method='hist'，降低 n_estimators，增加 learning_rate |
| **記憶體不足** | 資料量太大 | 使用 tree_method='hist'，降低 max_depth |
| **不平衡資料** | 類別比例懸殊 | 使用 scale_pos_weight，調整閾值 |

### 11.3 性能優化技巧

**1. 使用 Histogram-based 演算法**：

```python
model = XGBRegressor(tree_method='hist')  # 比 'exact' 快 2-5x
```

**2. 並行化**：

```python
model = XGBRegressor(n_jobs=-1)  # 使用所有 CPU 核心
```

**3. 早停**：

```python
model = XGBRegressor(early_stopping_rounds=50)  # XGBoost 1.7+ 支援早停置於建構子
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)]
)
```

**4. 降低資料精度**（適用於大資料）：

```python
X_train = X_train.astype('float32')  # 從 float64 降為 float32
```

### 11.4 模型診斷 Checklist

訓練完成後，檢查以下項目：

- [ ] **學習曲線**：訓練與驗證曲線是否收斂？
- [ ] **過擬合**：訓練誤差遠小於驗證誤差？
- [ ] **特徵重要性**：是否符合領域知識？
- [ ] **預測分佈**：預測值範圍是否合理？
- [ ] **殘差分析**：殘差是否隨機分佈？
- [ ] **交叉驗證**：5-fold CV 結果是否穩定？

---

## 12. 與 LightGBM、CatBoost 的簡要對比

| 特性 | XGBoost | LightGBM | CatBoost |
|------|---------|----------|----------|
| **推出年份** | 2014 | 2017 | 2017 |
| **開發者** | 陳天奇 | Microsoft | Yandex |
| **訓練速度** | 快 | 非常快 | 中等 |
| **準確度** | 非常高 | 非常高 | 非常高 |
| **類別特徵** | 需編碼 | 需編碼 | 原生支援 |
| **記憶體使用** | 中 | 低 | 中 |
| **GPU 支援** | 有 | 有 | 有 |
| **過擬合風險** | 中 | 較高 | 較低 |
| **成熟度** | 非常成熟 | 成熟 | 成熟 |
| **社群支持** | 最強 | 強 | 中等 |

**選擇建議**：
- **XGBoost**：通用首選，成熟穩定，社群支持最好
- **LightGBM**：大資料集、追求速度
- **CatBoost**：類別特徵多、追求穩定性

---

## 13. 實作指引

### 13.1 完整工作流程

```python
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ========== 1. 資料準備 ==========
# 載入資料
df = pd.read_csv('data.csv')

# 分離特徵與目標
X = df.drop('target', axis=1)
y = df['target']

# 切分資料集
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# ========== 2. 基準模型 ==========
baseline_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(X_train, y_train)
baseline_pred = baseline_model.predict(X_test)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
print(f"Baseline RMSE: {baseline_rmse:.4f}")

# ========== 3. 超參數調整 ==========
param_grid = {
    'n_estimators': [200, 500],
    'learning_rate': [0.05, 0.1],
    'max_depth': [4, 6, 8],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid_search = GridSearchCV(
    XGBRegressor(random_state=42, n_jobs=-1),
    param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    verbose=1
)

grid_search.fit(X_train, y_train)
print(f"\n最佳參數: {grid_search.best_params_}")

# ========== 4. 最終模型 ==========
final_model = grid_search.best_estimator_

# 使用早停訓練
final_model.set_params(n_estimators=1000, early_stopping_rounds=50)
final_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# ========== 5. 評估 ==========
y_pred = final_model.predict(X_test)
final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
final_r2 = r2_score(y_test, y_pred)

print(f"\n最終模型性能:")
print(f"RMSE: {final_rmse:.4f}")
print(f"R²: {final_r2:.4f}")
print(f"改善: {(1 - final_rmse/baseline_rmse)*100:.2f}%")

# ========== 6. 特徵重要性 ==========
from xgboost import plot_importance
fig, ax = plt.subplots(figsize=(10, 8))
plot_importance(final_model, ax=ax, max_num_features=15)
plt.tight_layout()
plt.show()

# ========== 7. 保存模型 ==========
import joblib
joblib.dump(final_model, 'xgboost_final_model.joblib')
print("\n模型已保存")
```

### 13.2 回歸任務 Checklist

- [ ] 資料已正確切分（train/val/test）
- [ ] 選擇適當的 objective（如 reg:squarederror）
- [ ] 選擇適當的 eval_metric（如 rmse、mae）
- [ ] 設定 random_state 確保可重現
- [ ] 使用驗證集與早停
- [ ] 調整關鍵超參數（max_depth, learning_rate, n_estimators）
- [ ] 分析特徵重要性
- [ ] 繪製學習曲線
- [ ] 殘差分析
- [ ] 保存最終模型

### 13.3 分類任務 Checklist

- [ ] 確認類別是否平衡，不平衡則使用 scale_pos_weight
- [ ] 選擇適當的 objective（binary:logistic 或 multi:softprob）
- [ ] 選擇適當的 eval_metric（auc、logloss、error）
- [ ] 使用 predict_proba 獲取機率
- [ ] 繪製 ROC 曲線、PR 曲線
- [ ] 分析混淆矩陣
- [ ] 考慮調整分類閾值

---

## 14. 總結

### 14.1 核心要點

**XGBoost 的優勢**：
1. **高準確度**：加入二階導數與正則化，性能優於傳統 GBDT
2. **高效能**：並行化、快取優化，訓練速度快
3. **功能完整**：內建缺失值處理、早停、交叉驗證
4. **靈活性高**：支援自訂損失函數、多種 API
5. **可解釋性**：特徵重要性、SHAP 值分析

**使用時機**：
- 結構化表格資料（非圖像、非文字）
- 追求高準確度
- 需要模型可解釋性
- 特徵工程已完成

**注意事項**：
- 需要仔細調整超參數
- 可能過擬合，需使用驗證集與正則化
- 訓練時間隨樹數量線性增長
- 不適合極大資料集（考慮 LightGBM）

### 14.2 學習路徑

**初學者**：
1. 掌握基本使用（XGBRegressor, XGBClassifier）
2. 理解關鍵參數（max_depth, learning_rate, n_estimators）
3. 學會使用早停與驗證集
4. 分析特徵重要性

**進階**：
1. 超參數系統調整（GridSearch）
2. 處理不平衡資料
3. 自訂損失函數
4. SHAP 值解釋性分析
5. 與其他模型比較（LightGBM, CatBoost）

### 14.3 延伸閱讀

**官方資源**：
- XGBoost 官方文件：https://xgboost.readthedocs.io/
- 原始論文：Chen & Guestrin (2016), "XGBoost: A Scalable Tree Boosting System"
- GitHub：https://github.com/dmlc/xgboost

**推薦教學**：
- Kaggle Learn: Intro to Machine Learning
- Hands-On Machine Learning (Chapter 7: Ensemble Learning)

**化工應用參考**：
- "Machine Learning in Chemical Engineering"
- "Data-Driven Process Monitoring and Fault Diagnosis"

---

## 15. 課程資源

### 15.1 配套程式碼

本單元提供以下程式範例：
- `Unit13_XGBoost_Regression.ipynb` - 回歸任務完整演練（化工廠能源消耗預測）
- `Unit13_XGBoost_Classification.ipynb` - 分類任務完整演練（設備故障診斷，150K 樣本）

**實戰案例執行結果摘要**：

#### 分類任務 — 設備故障診斷 (`Unit13_XGBoost_Classification.ipynb`)
- **數據規模**：150,000 筆，30 特徵，7 類別（極度不平衡：69.98% 正常 vs 0.99% 緊急停機）
- **最佳模型**：XGBoost (GPU, `gpu_hist`) — F1 (Weighted) `0.8471`, Accuracy `0.8414`, F1 (Macro) `0.7554`
- **GPU 加速**：**1.65x** (`9.53s` GPU vs `15.68s` CPU)
- **速度優勢**：比 sklearn GBDT 快 **66.3 倍** (`9.53s` vs `631.53s`)
- **關鍵特徵 (Gain Top 3)**：`Noise_Level` (`20.48%`)、`Abnormal_Count` (`14.59%`)、`Temp_Inlet` (`8.08%`)
- **防洩漏與不平衡處理**：XGBoost 原生接收 5% 缺失值特徵，並搭配 `compute_sample_weight('balanced')` 處理 70：1 類別失衡；混淆矩陣顯示對重度危險狀態（Class 5+6）總體攔截率達 100%。

#### 回歸任務 — 化工廠能源消耗預測 (`Unit13_XGBoost_Regression.ipynb`)
- **數據規模**：100,000 筆，27 特徵（60K 訓練 / 20K 驗證 / 20K 測試）
- **最佳模型**：XGBoost (CPU / GPU) — $R^2 = 0.9870$ , RMSE `9.69` / `9.70 kWh`, MAE `7.65` / `7.64 kWh`
- **性能提升**：
  - 相較 Linear Regression RMSE 改善 **15.3%** (`11.44` → `9.69 kWh`)
  - 相較 Random Forest $R^2$ 提升 **+2.45%** (`0.9625` → `0.9870`) 且速度快 **4.02 倍** (GPU)
  - 相較 sklearn GBDT 快 **28.8 倍** (`4.13s` vs `119.03s`) 且 RMSE 改善 **10.6%**
- **關鍵特徵 (Gain Top 3)**：`Flow_Cubed` (`60.19%`)、`Operating_Hours` (`11.58%`)、`Pressure_Composition_Interaction` (`5.90%`)
- **診斷與早停**：GPU 模型於第 `487` 輪達最佳驗證分數（CPU 第 `499` 輪），測試集殘差均值 `-0.1512 kWh`、標準差 `9.6969 kWh`、偏度 `-0.0030`。

**生成的視覺化圖表與輸出產物總覽**（共 11 張高解析圖表、7 份 CSV 報表與完整保存模型）：

分類任務產物（`outputs/P3_Unit13_XGBoost_Classification_Advanced/`）：
- 圖表（`figs/`，7 張）：`class_distribution.png`、`feature_distribution_by_class.png`、`model_comparison.png`、`confusion_matrix_xgboost.png`、`roc_pr_curves.png`、`feature_importance.png`、`data_scaling_analysis.png`
- 報表（4 份 CSV）：`model_comparison.csv`、`classification_report.csv`、`feature_importance.csv`、`data_scaling.csv`
- 模型與預處理器（`models/`）：`xgboost_classification_best.json`、`scaler_classification.pkl`、`imputer_classification.pkl`、`label_encoders_classification.pkl`、`feature_names_classification.pkl`

回歸任務產物（`outputs/P3_Unit13_XGBoost_Regression_Advanced/`）：
- 圖表（`figs/`，4 張）：`model_comparison.png`、`feature_importance.png`、`data_scaling_analysis.png`、`xgb_diagnostics.png`
- 報表（3 份 CSV）：`model_comparison.csv`、`feature_importance.csv`、`data_scaling.csv`
- 模型與編碼器（`models/`）：`xgboost_cpu_best.joblib`、`xgboost_cpu_best.json`、`label_encoders.joblib`

### 15.2 練習作業

見 `Unit13_Ensemble_Learning_Homework.ipynb`，包含：
- XGBoost 回歸與分類任務
- 與 sklearn GBDT、Random Forest 的比較
- 超參數調整練習
- 化工案例分析

### 15.3 常見問題 FAQ

**Q1: XGBoost 和 sklearn 的 GradientBoostingRegressor 有什麼區別？**  
A: XGBoost 更快（本單元實測快 18–66 倍）、更準確（使用二階導數與 L1/L2 正則化），支援更多功能（內建缺失值處理、GPU 加速、分佈式計算、早停機制）。實戰案例顯示 XGBoost (GPU) 比 sklearn GBDT 快 **66.3 倍**（分類任務：`9.53s` vs `631.53s`）與 **28.8 倍**（回歸任務：`4.13s` vs `119.03s`）。

**Q2: 如何處理缺失值？**  
A: XGBoost 會自動學習缺失值的最佳分配方向（向左或向右子樹），無需預先填補。訓練時會嘗試兩種方向並選擇分裂增益較大的方向。

**Q3: 如何防止過擬合？**  
A: 多層次防止策略：
   - **正則化**：使用 `reg_alpha` (L1) 和 `reg_lambda` (L2)
   - **早停**：設定 `early_stopping_rounds=50`，監控獨立驗證集
   - **樹結構控制**：降低 `max_depth`，增加 `min_child_weight` 與 `gamma`
   - **隨機採樣**：設定 `subsample=0.8`, `colsample_bytree=0.8`
   - **降低學習率**：`learning_rate=0.05` 並搭配足夠的 `n_estimators`

**Q4: 為什麼我的 XGBoost 在分類案例中沒有大幅領先 Random Forest？**  
A: 根據實戰案例分析（XGBoost F1-W `0.8471` vs RF `0.8427`，差距 `+0.43%`），主因包括：
   - **特徵工程已很成功**：關鍵異常特徵（`Noise_Level`, `Abnormal_Count`, `Temp_Inlet`）已清晰區隔多數故障類別
   - **數據規模適中**：90K 訓練樣本下 RF 已能充分學習
   - **極少數類別存在固有重疊**：Severe Fault 與 Emergency Stop 共用多數感測異常，形成 Bayes 誤差下界
   - **RF 配置優良**：`max_depth=15, n_estimators=100, class_weight='balanced'` 表現已具水準

**Q5: GPU 加速效果如何？什麼時候該用 GPU？**  
A: 根據本單元雙案例實測數據：
   - **100K–150K 樣本**：GPU 相較 CPU `hist` 加速 **1.59x**（回歸：`4.13s` vs `6.59s`）與 **1.65x**（分類：`9.53s` vs `15.68s`）
   - **建議閾值**：資料量 $> 500\text{K}$ 或特徵數 $> 100$ 時 GPU 加速效益最顯著
   - **設定方法（XGBoost 1.x）**：`tree_method='gpu_hist', gpu_id=0`
   - **設定方法（XGBoost 2.x 推薦）**：`tree_method='hist', device='cuda'`
   - **注意事項**：需要 CUDA 環境，極小數據集 GPU 初始化開銷反而可能較慢

**Q6: 如何處理極度不平衡的多分類問題（如 70:1）？**  
A: 實戰驗證的有效策略：
   ```python
   from sklearn.utils.class_weight import compute_sample_weight

   # 1. 計算樣本權重（最有效）
   sample_weights = compute_sample_weight('balanced', y_train)
   
   # 2. 訓練時使用權重
   model.fit(X_train, y_train, sample_weight=sample_weights)
   
   # 3. 選擇適當評估指標
   # 同時檢視 F1 (Macro)、PR-AUC 與混淆矩陣（不可只看 Accuracy 或 ROC-AUC）
   
   # 4. 分層抽樣
   train_test_split(X, y, stratify=y)  # 保持類別比例
   
   # 5. 安全關鍵類別調降機率決策閾值
   ```

**Q7: XGBoost、LightGBM、CatBoost 哪個最好？**  
A: 沒有絕對最好，根據場景選擇：
   - **XGBoost**：通用首選，最成熟穩定，社群支持最好（Kaggle 主流）
   - **LightGBM**：大數據集（ $> 10\text{M}$ ）、追求極致訓練速度
   - **CatBoost**：高基數類別特徵多、追求開箱即用穩定性

**Q8: 為什麼我的模型訓練很慢？**  
A: 加速策略（按重要性排序）：
   1. **使用 hist 演算法**：`tree_method='hist'`（比 `'exact'` 快 2–5x）
   2. **並行化**：`n_jobs=-1`（使用所有 CPU 核心）
   3. **早停**：`early_stopping_rounds=50`（避免無效迭代）
   4. **降低樹數量與深度**：先以 `n_estimators=100, max_depth=5` 驗證流程
   5. **降低資料精度**：`X = X.astype('float32')`（從 float64 降為 float32）

   實戰數據：sklearn GBDT `631.53s` → XGBoost CPU `15.68s` → XGBoost GPU `9.53s`

**Q9: 如何解釋 XGBoost 的預測結果？**  
A: 多層次可解釋性工具：
   ```python
   # 1. 特徵重要性（全局）
   plot_importance(model, importance_type='gain')
   
   # 2. SHAP 值分析（局部與全局）
   import shap
   explainer = shap.TreeExplainer(model)
   shap_values = explainer.shap_values(X_test)
   
   # 全局重要性
   shap.summary_plot(shap_values, X_test, plot_type="bar")
   
   # 單一樣本解釋
   shap.waterfall_plot(shap.Explanation(
       values=shap_values[0], 
       base_values=explainer.expected_value,
       data=X_test.iloc[0]
   ))
   
   # 3. Partial Dependence Plot (scikit-learn 1.2+ 推薦寫法)
   from sklearn.inspection import PartialDependenceDisplay
   PartialDependenceDisplay.from_estimator(model, X_train, features=[0, 1, 2])
   ```

**Q10: 模型部署後性能下降怎麼辦？**  
A: 持續監控與更新策略：
   ```python
   def monitor_model_performance(y_true_new, y_pred_new, 
                                  baseline_rmse=9.70):
       rmse_new = np.sqrt(mean_squared_error(y_true_new, y_pred_new))
       
       if rmse_new > baseline_rmse * 1.2:
           print("⚠️ 警告：性能顯著惡化，建議重新訓練")
           # 觸發自動再訓練流程
       
       return rmse_new
   ```
   
   原因與解決：
   - **數據漂移**：定期（每月/季）重新訓練
   - **概念漂移**：特徵工程需更新
   - **新類別出現**：重新標記並訓練
   - **缺失值模式變化**：檢查缺失值處理邏輯

---

## 16. 實戰經驗總結

### 16.1 成功關鍵因素

根據兩個完整實戰案例，XGBoost 成功應用的關鍵：

#### ✅ 技術層面
1. **充分的特徵工程**：衍生特徵（回歸：`Flow_Cubed`、`Pressure_Composition_Interaction`；分類：`Abnormal_Count`、`Temp_Diff_Ambient`）皆名列前茅
2. **適當的數據規模**：1K–1M 樣本最適合（實戰：100K 回歸，150K 分類）
3. **正確處理不平衡**：`sample_weight` 有效處理 70：1 極度不平衡
4. **早停機制應用**：搭配獨立驗證集節省訓練時間，避免過擬合
5. **超參數系統調整**：透過 `max_depth`、`learning_rate`、`subsample` 與正則化協同優化
6. **多模型對比**：與 LR / RF / SVM / sklearn GBDT 同場基準對比

#### ✅ 流程層面
1. **完整的數據切分**：60% 訓練 / 20% 驗證 / 20% 測試
2. **嚴格防資料洩漏**：基線模型填補器與標準化器僅於訓練集擬合，XGBoost 直接接收含 `NaN` 原生特徵
3. **多維度評估**：Accuracy + F1 (Macro/Weighted) + Confusion Matrix + ROC / PR 曲線
4. **完整視覺化分析**：雙案例共產出 11 張高解析診斷圖表與 7 份量化 CSV 報表
5. **殘差與學習曲線診斷**：確認回歸殘差呈零均值常態分佈（mean `-0.15 kWh`, skewness `-0.003`）
6. **特徵重要性驗證**：與化工流體輸送、熱負荷與設備故障物理機制一致

### 16.2 常見陷阱與避免

| 陷阱 | 表現 | 解決方案 | 實戰案例驗證 |
|------|------|---------|-------------|
| **過度期望 XGBoost** | 認為一定大幅碾壓 RF | 特徵工程成功時差距收斂，評估速度與精度權衡 | 分類案例 F1-W 差距 `+0.43%` |
| **切分前填補缺失值** | 造成資料洩漏並浪費原生功能 | XGBoost 直接輸入 `NaN`；基線模型於分割後 fit | 雙案例皆妥善處理 5% `NaN` |
| **只看 Accuracy / ROC-AUC** | 極度不平衡下嚴重誤判 | 併用 F1 (Macro)、PR-AUC 與混淆矩陣 | Class 6：ROC `0.990` vs PR `0.322` |
| **忽略訓練時間成本** | sklearn GBDT 訓練過久 | 採用 XGBoost `hist` / `gpu_hist` | 分類加速 **66.3x**、回歸 **28.8x** |
| **盲目依賴 GPU** | 小數據集初始化反增開銷 | $> 500\text{K}$ 樣本加速最明顯 | 100K–150K 實測 **1.59–1.65x** |
| **不監控驗證集** | 無效迭代或過擬合 | 設定 `early_stopping_rounds` | 回歸 GPU 第 **487** 輪達最優 |
| **忽略可解釋性** | 黑盒模型難獲現場信任 | Gain 重要性 + SHAP (`pred_contribs`) | `Flow_Cubed` (60.2%)、`Noise_Level` (20.5%) |

### 16.3 化工領域特殊考量

#### 實務整合建議

**安全關鍵系統**（如緊急停機預測）：
- 要求：**召回率 > 95%**（不能漏掉故障）
- 策略：降低分類閾值（從 0.5 → 0.3）
- 權衡：接受更高誤報率以確保安全

**生產環境部署**：
```python
# 即時預測 API（< 10ms 響應）
class ProductionModel:
    def __init__(self):
        self.model = joblib.load('xgb_model.joblib')
        self.scaler = joblib.load('scaler.joblib')
        
    def predict_with_monitoring(self, X_new):
        # 1. 預處理
        X_processed = self.scaler.transform(X_new)
        
        # 2. 預測
        start_time = time.time()
        pred = self.model.predict(X_processed)
        latency = time.time() - start_time
        
        # 3. 監控
        if latency > 0.01:  # 10ms 閾值
            log_warning(f"Slow prediction: {latency:.4f}s")
        
        return pred, latency
```

**領域知識驗證**：
- 特徵重要性需符合化工原理（✅ 回歸案例 `Flow_Cubed` 最重要、分類案例 `Noise_Level` 與 `Abnormal_Count` 最重要）
- 預測範圍需在物理限制內（能耗 240–770 kWh）
- 異常值檢測與處理（SHAP 值輔助）

### 16.4 後續學習路徑

**已掌握（本單元）**：
- ✅ XGBoost 基本使用（回歸與分類）
- ✅ 超參數調整（GridSearch）
- ✅ 處理不平衡數據（sample_weight）
- ✅ 特徵重要性分析
- ✅ 早停與驗證集應用
- ✅ 多模型對比

**進階主題（後續學習）**：
1. **自訂損失函數**：特殊業務需求（如不對稱損失）
2. **超參數優化進階**：Optuna/Hyperopt（貝葉斯優化）
3. **模型集成**：Stacking/Blending 多個 XGBoost 模型
4. **大規模數據**：Dask-XGBoost 分佈式訓練
5. **在線學習**：增量更新模型（incremental learning）
6. **模型壓縮**：量化、蒸餾部署到邊緣設備
7. **AutoML 整合**：TPOT、Auto-sklearn 自動化流程
8. **深度學習結合**：XGBoost + 神經網絡混合模型

**推薦競賽練習**：
- Kaggle: Titanic, House Prices（入門）
- Kaggle: Porto Seguro, Home Credit（中階）
- Kaggle: LANL Earthquake, Microsoft Malware（高階）

### 16.5 最後的話

XGBoost 是**表格數據的瑞士軍刀**，但不是萬能藥：

**適用場景**（本單元驗證）：
- ✅ 結構化表格數據
- ✅ 中等規模（1K-1M 樣本）
- ✅ 需要高準確度與可解釋性
- ✅ 有充分的特徵工程

**不適用場景**：
- ❌ 圖像、視頻、音頻（用 CNN）
- ❌ 自然語言文本（用 Transformer）
- ❌ 極大規模數據（用 LightGBM）
- ❌ 在線學習需求（用增量算法）

**成功的關鍵**：理解業務問題 → 充分特徵工程 → 選對模型 → 持續監控優化

---

**本單元完**

下一主題：`Unit13_LightGBM`（更快速的葉優先梯度提升框架）

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 - XGBoost 模型 (Extreme Gradient Boosting)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---

