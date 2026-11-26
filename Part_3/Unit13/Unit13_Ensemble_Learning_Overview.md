# Unit13 集成學習方法總覽 | Ensemble Learning Methods Overview

**逢甲大學 化學工程學系 AI 課程**  
**課程名稱：AI在化工上之應用**  
**授課教師：莊曜禎 助理教授**

---

## 📚 課程目標

本單元將深入探討集成學習 (Ensemble Learning) 方法，這是機器學習中最強大且廣泛應用的技術之一。透過結合多個基礎模型的預測結果，集成學習能夠顯著提升模型的準確性與穩定性。

**學習目標：**
- 理解集成學習的核心概念與理論基礎
- 掌握三大類集成學習方法：Bagging、Boosting、Stacking
- 學習使用 Random Forest、XGBoost、LightGBM、CatBoost 等主流集成模型
- 了解集成學習在化工領域的實際應用
- 能夠根據問題特性選擇合適的集成學習方法

---

## 1️⃣ 集成學習概述

### 1.1 什麼是集成學習？

**集成學習 (Ensemble Learning)** 是一種機器學習範式，透過組合多個基礎學習器 (Base Learner) 的預測結果來獲得更好的預測性能。其核心思想是「三個臭皮匠，勝過一個諸葛亮」，即使個別模型的性能一般，但透過適當的組合方式，可以產生更強大且穩定的預測模型。

**核心優勢：**
- **提高準確性**：組合多個模型可以降低單一模型的預測誤差
- **降低過擬合風險**：透過平均或投票機制減少模型變異數
- **增強穩健性**：對異常值與雜訊資料更加穩健（亦稱魯棒性）
- **捕捉多樣性**：不同模型可以從不同角度學習資料特徵

### 1.2 集成學習的理論基礎

#### 1.2.1 偏差-變異數分解 (Bias-Variance Decomposition)

在回歸問題中，以均方誤差 (MSE) 衡量時，模型於任意輸入點 $x$ 的期望平方預測誤差可以分解為三個部分：

$$
\mathbb{E}\left[(y - \hat{f}(x))^2\right] = \mathrm{Bias}[\hat{f}(x)]^2 + \mathrm{Var}[\hat{f}(x)] + \sigma^2
$$

其中 $\sigma^2$ 代表不可約誤差 (Irreducible Error) 的變異數：

- **偏差 (Bias)**：模型期望預測值與真實函數值之間的差異（ $\mathrm{Bias}[\hat{f}(x)] = \mathbb{E}[\hat{f}(x)] - f(x)$ ），反映模型的擬合能力
- **變異數 (Variance)**：模型在不同訓練集上預測值的變異程度（ $\mathrm{Var}[\hat{f}(x)] = \mathbb{E}\left[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\right]$ ），反映模型的穩定性
- **不可約誤差 (Irreducible Error)**：資料本身的隨機雜訊 $\sigma^2$ ，無法透過改進模型消除

**集成學習的作用機制：**
- **Bagging 方法**：主要降低變異數，透過在不同資料子集上並行訓練多個高變異數模型並平均預測結果
- **Boosting 方法**：主要降低偏差，透過序列訓練多個弱學習器，每個模型專注於修正前一個模型的殘差或錯誤
- **Stacking 方法**：同時平衡並降低偏差與變異數，透過元學習器學習如何最佳組合多個異質基礎模型

#### 1.2.2 多樣性原則

集成學習的成功關鍵在於基礎學習器的**多樣性 (Diversity)**。如果所有基礎模型都做出相同的錯誤，集成並不會改善性能。多樣性來源包括：

1. **資料多樣性**：使用不同的訓練資料子集
2. **特徵多樣性**：使用不同的特徵子集
3. **演算法多樣性**：使用不同類型的學習演算法
4. **參數多樣性**：使用不同的超參數設定

### 1.3 集成學習的分類

根據基礎學習器的生成方式與組合策略，集成學習可分為三大類：

| 方法類別 | 代表演算法 | 訓練方式 | 主要優勢 | 適用場景 |
|---------|---------|---------|---------|---------|
| **Bagging** | Random Forest | 並行訓練 | 降低變異數 | 高變異數模型（如深度決策樹） |
| **Boosting** | XGBoost, LightGBM, CatBoost | 序列訓練 | 降低偏差 | 需要高準確度的結構化任務 |
| **Stacking** | Stacking Regressor / Classifier | 多層訓練 | 全面提升 | 複雜預測任務與異質模型融合 |

---

## 2️⃣ Bagging 方法：Bootstrap Aggregating

### 2.1 Bagging 核心概念

**Bagging (Bootstrap Aggregating)** 是由 Leo Breiman 在 1996 年提出的集成學習方法。其核心思想是透過 Bootstrap 抽樣產生多個訓練子集，在每個子集上並行訓練一個基礎學習器，最後將所有學習器的預測結果進行聚合。

### 2.2 Bagging 工作流程

**步驟 1：Bootstrap 抽樣**
- 從原始訓練集 $D$ （包含 $n$ 個樣本）中**有放回抽樣** $n$ 次，生成 $M$ 個訓練子集 $D_1, D_2, \ldots, D_M$
- 單一樣本在 $n$ 次有放回抽樣中完全未被抽中的機率為 $(1 - 1/n)^n$ ；當 $n \to \infty$ 時，該機率趨近於 $e^{-1} \approx 36.8\%$ ，因此每個子集與原始資料集大小相同，但平均包含約 $1 - e^{-1} \approx 63.2\%$ 的不重複樣本

**步驟 2：並行訓練基礎學習器**
- 在每個 Bootstrap 樣本子集上獨立訓練一個基礎學習器 $h_1, h_2, \ldots, h_M$
- 基礎學習器通常選擇高變異數、低偏差的模型（如未剪枝或深度較深的決策樹）

**步驟 3：預測聚合**
- **回歸任務**：對所有基礎學習器的預測結果取平均

$$
H(x) = \frac{1}{M} \sum_{i=1}^{M} h_i(x)
$$

- **分類任務**：採用多數投票機制，選擇得票最多的類別

$$
H(x) = \arg\max_{c} \sum_{i=1}^{M} \mathbb{I}(h_i(x) = c)
$$

### 2.3 Random Forest：Bagging 的代表演算法

**Random Forest (隨機森林)** 是 Bagging 方法的經典改進版本，由 Leo Breiman 在 2001 年提出。它在 Bagging 的基礎上進一步引入了**特徵隨機選擇 (Random Feature Subspace)** 機制，以降低決策樹之間的相關性。

#### 2.3.1 Random Forest 改進之處

1. **資料隨機性**：與 Bagging 相同，每棵樹皆使用 Bootstrap 抽樣資料訓練
2. **特徵隨機性**：在每次分裂節點時，隨機選擇 $m$ 個特徵的子集進行最佳分裂搜尋（設總特徵數為 $p$ ；分類任務通常取 $m = \lfloor \sqrt{p} \rfloor$ ，回歸任務原始論文建議 $m = \lfloor p / 3 \rfloor$ ，而在 scikit-learn `RandomForestRegressor` 中預設為全部特徵 `max_features=1.0`）
3. **降低樹間相關性**：結合資料與特徵雙重隨機性，大幅提高基礎學習器之間的多樣性，使平均後的整體變異數顯著下降

#### 2.3.2 Random Forest 數學表示

對於包含 $M$ 棵決策樹的隨機森林：

**回歸預測：**

$$
\hat{y} = \frac{1}{M} \sum_{m=1}^{M} T_m(x)
$$

其中 $T_m(x)$ 表示第 $m$ 棵決策樹對輸入 $x$ 的回歸預測值。

**分類預測（軟投票，scikit-learn 預設方式）：**

$$
\hat{p}_c(x) = \frac{1}{M} \sum_{m=1}^{M} p_{m, c}(x), \quad \hat{y} = \arg\max_{c} \hat{p}_c(x)
$$

其中 $p_{m, c}(x)$ 表示第 $m$ 棵決策樹預測樣本 $x$ 屬於類別 $c$ 的機率估計值。若採用傳統硬投票 (Hard Voting)，則改為對各樹預測類別取多數決： $\hat{y} = \arg\max_{c} \sum_{m=1}^{M} \mathbb{I}(T_m(x) = c)$ 。

#### 2.3.3 Random Forest 關鍵參數

| 參數 | 說明 | 典型值 | 影響 |
|------|------|--------|------|
| `n_estimators` | 決策樹數量 | `100` – `500` | 數量越多，模型越穩定但計算成本增加 |
| `max_depth` | 樹的最大深度 | `None` 或 `10` – `50` | 控制模型複雜度，防止過擬合 |
| `max_features` | 分裂時考慮的特徵數 | `'sqrt'` （分類預設）、`1.0` 或 `0.33` （回歸） | 控制樹之間的相關性與偏差-變異數權衡 |
| `min_samples_split` | 分裂節點所需最小樣本數 | `2` – `10` | 控制樹的生長，防止過擬合 |
| `min_samples_leaf` | 葉節點最小樣本數 | `1` – `5` | 平滑葉節點預測，提高泛化能力 |

#### 2.3.4 Random Forest 優缺點

**優點：**
- ✅ 訓練過程高度可並行化（`n_jobs=-1`）
- ✅ 對異常值與雜訊具有良好的穩健性
- ✅ 可處理高維資料，無需事先特徵標準化
- ✅ 可提供特徵重要性評估與預測不確定性估計
- ✅ 較單棵決策樹大幅降低過擬合風險

**缺點：**
- ❌ 對於部分複雜結構化資料集，預測準確度可能略遜於調優後的 Boosting 方法
- ❌ 相較單棵決策樹，整體模型可解釋性較差
- ❌ 推論時間與記憶體佔用隨樹數量線性增長，且樹模型對訓練區間外的外推能力有限

### 2.4 Out-of-Bag (OOB) 評估

Bagging 的一個重要優勢是可以使用 **Out-of-Bag (OOB，袋外)** 樣本進行無偏泛化評估，無需額外切分驗證集。

- 對於每個樣本，平均約有 36.8%（約三分之一強）的基礎學習器沒有使用該樣本進行訓練
- 可以使用這些未見過該樣本的「袋外」決策樹對其進行預測，作為交叉驗證的快速替代方案（在 scikit-learn 中設定 `oob_score=True` 即可啟用）

**OOB 誤差估計：**

$$
\mathrm{OOB\ Error} = \frac{1}{n} \sum_{i=1}^{n} L\left(y_i, \hat{y}_i^{\mathrm{OOB}}\right)
$$

其中 $\hat{y}_i^{\mathrm{OOB}}$ 是僅使用訓練集未包含樣本 $i$ 的所有樹所產生的聚合預測值（回歸為平均預測值，分類為多數投票或平均機率對應類別）。

---

## 3️⃣ Boosting 方法：迭代式提升方法

### 3.1 Boosting 核心概念

**Boosting（提升法）** 是一種序列化的集成學習方法，透過**迭代訓練弱學習器**，每次訓練都專注於修正前一次迭代中被錯誤分類或預測殘差較大的樣本，從而逐步降低整體模型的偏差並提升預測性能。

**核心特點：**
- **序列訓練**：基礎學習器按順序訓練，後一個學習器依賴前一個學習器的結果
- **自適應聚焦**：依據樣本權重或損失函數負梯度，動態聚焦於難以預測的樣本
- **加權組合**：最終預測結果是所有基礎學習器的加權總和

### 3.2 Boosting 的演進

Boosting 方法經歷了多個重要階段的發展：

| 演算法 | 提出年份 | 核心改進 | 適用場景 |
|------|---------|---------|---------|
| **AdaBoost** | 1995 / 1997 | 樣本權重自適應調整 | 分類（以二元分類為主）與回歸 |
| **Gradient Boosting** | 2001 | 在函數空間使用梯度下降最佳化任意可微損失函數 | 回歸與分類 |
| **XGBoost** | 2016 | 二階泰勒展開、正則化目標、並行計算與原生缺失值處理 | 高維表格資料、工業建模與競賽 |
| **LightGBM** | 2017 | 基於直方圖的決策樹、葉子生長策略、GOSS 與 EFB | 大規模與高維資料 |
| **CatBoost** | 2018 | 原生處理類別特徵 (OTS)、對稱樹與有序 Boosting | 包含多類別特徵的資料 |

### 3.3 Gradient Boosting 基礎理論

Gradient Boosting 將 Boosting 問題轉化為函數空間中的**梯度下降最佳化問題**。

#### 3.3.1 基本思想

給定可微損失函數 $L(y, F(x))$ ，目標是找到一個預測函數 $F(x)$ 使期望損失最小：

$$
F^* = \arg\min_{F} \mathbb{E}_{x, y}[L(y, F(x))]
$$

Gradient Boosting 透過**加法模型 (Additive Model)** 逐步逼近最優解：

$$
F_m(x) = F_{m-1}(x) + \nu \gamma_m h_m(x)
$$

其中：
- $F_m(x)$ 是第 $m$ 輪迭代後的集成模型
- $h_m(x)$ 是第 $m$ 個基礎學習器（例如回歸決策樹）
- $\gamma_m$ 是第 $m$ 輪的最佳步長（在 GBDT 中可針對每個葉節點分別求取最佳輸出值 $\gamma_{jm}$ ）
- $\nu \in (0, 1]$ 是學習率 (learning rate / shrinkage)，用於控制每輪更新幅度以防止過擬合

#### 3.3.2 負梯度擬合

在每次迭代中，新的基礎學習器 $h_m(x)$ 擬合損失函數對當前模型預測值的**負梯度**：

$$
r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}
$$

這個負梯度可視為**偽殘差 (pseudo-residual)**，表示當前模型需要修正的方向（當採用平方誤差損失 $L(y, F) = \frac{1}{2}(y - F)^2$ 時，偽殘差恰好等於一般殘差 $y_i - F_{m-1}(x_i)$ ）。

#### 3.3.3 Gradient Boosting 演算法流程

**初始化：**

$$
F_0(x) = \arg\min_{\gamma} \sum_{i=1}^{n} L(y_i, \gamma)
$$

**迭代（對於 $m = 1, 2, \ldots, M$ ）：**

1. 計算負梯度（偽殘差）：

$$
r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}, \quad i = 1, 2, \ldots, n
$$

2. 訓練基礎學習器 $h_m(x)$ 擬合資料集 $\{(x_i, r_{im})\}_{i=1}^{n}$

3. 計算最佳步長：

$$
\gamma_m = \arg\min_{\gamma} \sum_{i=1}^{n} L\left(y_i, F_{m-1}(x_i) + \gamma h_m(x_i)\right)
$$

4. 更新模型：

$$
F_m(x) = F_{m-1}(x) + \nu \gamma_m h_m(x)
$$

**最終模型：**

$$
F(x) = F_0(x) + \nu \sum_{m=1}^{M} \gamma_m h_m(x)
$$

### 3.4 XGBoost：極致梯度提升

**XGBoost (eXtreme Gradient Boosting)** 是由陳天奇等人於 2016 年提出的高效梯度提升演算法，在工業界應用與資料科學競賽中皆取得巨大成功。

#### 3.4.1 XGBoost 核心改進

**1. 正則化目標函數**

XGBoost 的目標函數同時包含經驗損失項與樹結構正則化項：

$$
\mathrm{Obj}^{(t)} = \sum_{i=1}^{n} L\left(y_i, \hat{y}_i^{(t)}\right) + \sum_{k=1}^{t} \Omega(f_k)
$$

其中正則化項為：

$$
\Omega(f) = \gamma T + \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2
$$

- $T$ 是該決策樹的葉節點數量
- $w_j$ 是第 $j$ 個葉節點的輸出權重
- $\gamma$ 與 $\lambda$ 分別為葉節點數量懲罰係數與葉權重 L2 正則化係數

**2. 二階泰勒展開**

由於 $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)$ ，XGBoost 對損失函數在 $\hat{y}_i^{(t-1)}$ 處進行二階泰勒展開，同時利用一階與二階梯度資訊。移除與第 $t$ 棵樹 $f_t$ 無關的常數項後，簡化目標函數為：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i)\right] + \Omega(f_t)
$$

其中：
- $g_i = \frac{\partial L\left(y_i, \hat{y}_i^{(t-1)}\right)}{\partial \hat{y}_i^{(t-1)}}$ （一階梯度）
- $h_i = \frac{\partial^2 L\left(y_i, \hat{y}_i^{(t-1)}\right)}{\partial \left(\hat{y}_i^{(t-1)}\right)^2}$ （二階梯度）

**3. 分裂增益計算**

對於某個節點的候選分裂，其目標函數減少量（分裂增益）計算為：

$$
\mathrm{Gain} = \frac{1}{2} \left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

其中 $G_L, G_R$ 與 $H_L, H_R$ 分別是左右子節點樣本的一階梯度總和與二階梯度總和（Hessian 總和）。唯有當 $\mathrm{Gain} > 0$ 時才值得進行分裂。

#### 3.4.2 XGBoost 關鍵特性

- **稀疏感知與原生缺失值處理**：自動在每個分裂節點學習缺失值的預設分裂方向
- **特徵層面並行計算**：預先對特徵排序或建立直方圖 (`tree_method='hist'`)，以多執行緒並行尋找最佳分裂點，大幅加速訓練
- **深度限制與後剪枝策略**：以 `max_depth` 限制樹深，並結合分裂增益閾值 `gamma` 自底向上執行後剪枝 (Post-pruning)，有效避免過擬合
- **特徵抽樣（欄抽樣，Column Subsampling）**：類似 Random Forest，可於每棵樹、每層或每個節點隨機抽取特徵子集

#### 3.4.3 XGBoost 關鍵參數

| 參數 | 說明 | 典型值 | 影響 |
|------|------|--------|------|
| `n_estimators` | 樹的數量 | `100` – `1000` | 數量越多擬合能力越強，搭配早停 (Early Stopping) 避免過擬合 |
| `learning_rate` (`eta`) | 學習率 | `0.01` – `0.3` | 控制每棵樹的權重縮放，較小值通常需搭配更多樹 |
| `max_depth` | 樹的最大深度 | `3` – `10` | 控制單棵樹的交互深度與複雜度，防止過擬合 |
| `min_child_weight` | 子節點最小二階梯度 (Hessian) 權重和 | `1` – `10` | 控制葉節點分裂門檻，較大值使模型更保守 |
| `gamma` (`min_split_loss`) | 分裂所需最小損失減少量 | `0` – `0.5` | 控制剪枝強度，較大值更保守 |
| `subsample` | 訓練樣本抽樣比例 | `0.5` – `1.0` | 降低變異數、防止過擬合並加快訓練 |
| `colsample_bytree` | 每棵樹的特徵抽樣比例 | `0.5` – `1.0` | 增加樹間多樣性，防止過擬合 |
| `reg_lambda` (`lambda`) | L2 正則化係數 | `0` – `10` （預設 `1`） | 平滑葉節點權重，控制模型複雜度 |
| `reg_alpha` (`alpha`) | L1 正則化係數 | `0` – `10` （預設 `0`） | 促進葉權重稀疏性，適合高維特徵 |

### 3.5 LightGBM：輕量級梯度提升機

**LightGBM (Light Gradient Boosting Machine)** 是由微軟於 2017 年提出的高效 Boosting 框架，專為大規模與高維資料設計。

#### 3.5.1 LightGBM 核心技術

**1. 基於直方圖的決策樹 (Histogram-based Decision Tree)**
- 將連續特徵離散化為 $k$ 個區間（預設 $k = 255$ 個 bin），以直方圖累積梯度統計量
- 雖然建立直方圖仍需掃描樣本 $O(n \times p)$ ，但**尋找最佳分裂點**的時間複雜度從預排序掃描全部樣本的 $O(n \times p)$ 降低到僅需掃描分箱的 $O(k \times p)$ （其中 $k \ll n$ ），並可利用「父節點直方圖減去一子節點直方圖」快速求得兄弟節點直方圖
- 記憶體佔用大幅減少

**2. 葉子生長策略 (Leaf-wise Growth)**
- 傳統 XGBoost 採層級生長 (Level-wise)，每次同步分裂同一層的所有節點
- LightGBM 採葉子生長 (Leaf-wise / Best-first)，每次僅選擇分裂增益最大的葉節點展開
- 在相同分裂次數下能更快降低訓練誤差，但在小資料集上較容易過擬合，實務上建議搭配 `max_depth` 與 `min_child_samples` 進行約束

**3. 單邊梯度抽樣 (GOSS, Gradient-based One-Side Sampling)**
- 保留絕對梯度較大的樣本（對資訊增益貢獻大）
- 對絕對梯度較小的樣本進行隨機抽樣，並於計算增益時乘上補償權重以維持資料分佈無偏
- 在幾乎不損失準確度的前提下大幅減少計算量

**4. 互斥特徵捆綁 (EFB, Exclusive Feature Bundling)**
- 將高維稀疏資料中互斥的特徵（幾乎不會同時取非零值，例如 One-Hot 編碼後的特徵）捆綁為單一複合特徵
- 有效降低特徵維度，加速直方圖建構

#### 3.5.2 LightGBM 關鍵參數

以下同時列出 scikit-learn API (`LGBMRegressor` / `LGBMClassifier`) 與原生別名：

| 參數 (sklearn API / 原生別名) | 說明 | 典型值 | 影響 |
|------|------|--------|------|
| `n_estimators` (`num_iterations`) | 迭代次數（樹的數量） | `100` – `1000` | 等同於 XGBoost 的 `n_estimators` |
| `learning_rate` | 學習率 | `0.01` – `0.3` | 控制每次迭代的步長 |
| `num_leaves` | 單棵樹最大葉節點數 | `31` – `255` | LightGBM 核心參數，建議小於 $2^{\mathrm{max\_depth}}$ 以防過擬合 |
| `max_depth` | 樹的最大深度 | `-1`（無限制）或 `3` – `12` | 限制樹深，避免 Leaf-wise 過度生長 |
| `min_child_samples` (`min_data_in_leaf`) | 葉節點最小樣本數 | `20` – `100` | 防止葉節點樣本過少導致過擬合 |
| `subsample` (`bagging_fraction`) | 資料抽樣比例 | `0.5` – `1.0` | 搭配 `subsample_freq` 啟用，類似 XGBoost 的 `subsample` |
| `colsample_bytree` (`feature_fraction`) | 特徵抽樣比例 | `0.5` – `1.0` | 類似 XGBoost 的 `colsample_bytree` |
| `reg_alpha` (`lambda_l1`) | L1 正則化係數 | `0` – `10` | 增加稀疏性 |
| `reg_lambda` (`lambda_l2`) | L2 正則化係數 | `0` – `10` | 控制葉權重大小與模型複雜度 |

#### 3.5.3 LightGBM vs. XGBoost

| 特性 | XGBoost | LightGBM |
|------|---------|----------|
| **樹生長策略** | Level-wise（層級生長） | Leaf-wise（葉子生長） |
| **分裂方法** | 精確預排序 (`exact`) 或直方圖 (`hist`，v2.0+ 預設) | 基於直方圖 (Histogram-based) |
| **訓練速度** | 較快（`hist` 模式下顯著提速，但大規模仍略慢於 LightGBM） | 極快 |
| **記憶體佔用** | 中等 | 極低 |
| **小資料集** | 表現穩健優秀 | 需謹慎調參以避免過擬合 |
| **大資料集** | 良好（建議啟用 `hist` 或 GPU） | 表現極為優秀 |
| **類別特徵** | 傳統需編碼（v1.6+ 搭配 `hist` 支援原生類別特徵） | 原生支援（基於最優分割排序） |

### 3.6 CatBoost：類別特徵增強的 Boosting

**CatBoost (Categorical Boosting)** 是由 Yandex 於 2018 年提出的 Boosting 演算法，專門針對類別特徵處理與預測偏移 (Prediction Shift) 問題進行理論與工程最佳化。

#### 3.6.1 CatBoost 核心技術

**1. 原生處理類別特徵 (Native Categorical Feature Handling)**
- 使用 **Ordered Target Statistics (OTS)** 方法線上編碼類別特徵，並能自動建立高階類別特徵組合
- 避免傳統 One-Hot 編碼造成的維度爆炸與一般目標編碼的目標洩漏 (Target Leakage) 風險

**Ordered Target Statistics 編碼公式：**

給定一個隨機排列 $\sigma$ ，第 $i$ 筆樣本的第 $k$ 個類別特徵僅利用排列順序在它之前的樣本進行編碼：

$$
\hat{x}_{i, k} = \frac{\sum_{j:\, \sigma(j) < \sigma(i)} \mathbb{I}(x_{j, k} = x_{i, k}) \cdot y_j + a \cdot p}{\sum_{j:\, \sigma(j) < \sigma(i)} \mathbb{I}(x_{j, k} = x_{i, k}) + a}
$$

其中：
- $\sigma$ 是訓練樣本的隨機排列順序，確保編碼時不會使用當前樣本自身的目標值 $y_i$
- $x_{i, k}$ 是第 $i$ 筆樣本在第 $k$ 個類別特徵的值， $y_j$ 是前序樣本 $j$ 的目標值
- $a > 0$ 為平滑權重參數（通常 $a = 1$ ）， $p$ 為先驗值（回歸任務通常取目標平均值）

**2. 對稱樹 (Oblivious / Symmetric Trees)**
- 在同一層級的所有節點強制共用相同的分裂特徵與閾值條件
- 結構平衡、具天然正則化效果以減少過擬合風險，且推論時可直接透過位元索引快速查表，推論速度極快

**3. 有序 Boosting (Ordered Boosting)**
- 解決傳統 Gradient Boosting 因使用相同樣本計算梯度與建樹而產生的**預測偏移 (Prediction Shift)** 問題
- 透過隨機排列確保每筆樣本的殘差估計皆由未看過該樣本的模型計算而得

#### 3.6.2 CatBoost 關鍵參數

| 參數 | 說明 | 典型值 | 影響 |
|------|------|--------|------|
| `iterations` | 迭代次數（樹的數量） | `100` – `1000` | 等同於 `n_estimators` |
| `learning_rate` | 學習率 | `0.01` – `0.3` | 控制訓練步長（未指定時會依資料量自動估計） |
| `depth` | 對稱樹的深度 | `4` – `10` （預設 `6`） | 控制每棵樹葉節點數（ $2^{\mathrm{depth}}$ ） |
| `l2_leaf_reg` | L2 正則化係數 | `1` – `10` （預設 `3`） | 控制葉節點權重與平滑度 |
| `cat_features` | 類別特徵索引或名稱 | `None` 或列表 | 指定哪些特徵交由 CatBoost 原生處理 |
| `one_hot_max_size` | One-Hot 編碼閾值 | `2` – `255` | 類別基數小於等於此值時直接採用 One-Hot 編碼 |
| `bagging_temperature` | 貝氏 Bootstrap 溫度 | `0` – `1` （可大於 `1`，預設 `1`） | `0` 表示不啟用隨機抽樣，越大抽樣隨機性越強 |
| `random_strength` | 分裂評分隨機擾動強度 | `0` – `10` （預設 `1`） | 增加模型多樣性，防止過擬合 |

#### 3.6.3 CatBoost 優勢

- ✅ **無需手動編碼類別特徵**：自動以 OTS 與特徵組合處理，大幅減少特徵工程成本
- ✅ **抗過擬合能力強**：對稱樹結構與有序 Boosting 機制提供天然正則化
- ✅ **極高推論速度**：對稱樹結構使線上部署與批次預測速度極快
- ✅ **穩健性強**：對超參數設定不敏感，預設參數通常即有優異表現
- ✅ **GPU 加速**：原生支援 GPU 訓練

### 3.7 三大 Boosting 演算法比較

| 特性 | XGBoost | LightGBM | CatBoost |
|------|---------|----------|----------|
| **推出年份** | 2016 | 2017 | 2018 |
| **樹生長策略** | Level-wise | Leaf-wise | Oblivious（對稱樹） |
| **訓練速度** | 中等偏快（`hist` 模式更快） | 最快 | 較慢（CPU）；GPU 加速顯著 |
| **記憶體佔用** | 中等 | 最少 | 較多 |
| **小資料集** | ✅ 優秀 | ⚠️ 易過擬合需謹慎調參 | ✅ 優秀 |
| **大資料集** | ✅ 良好（`hist` / GPU） | ✅ 最佳 | ✅ 良好 |
| **類別特徵** | ⚠️ 傳統需編碼（v1.6+ `hist` 支援原生） | ✅ 原生支援（最優分割） | ✅ 原生支援最強（OTS + 自動組合） |
| **過擬合風險** | 中等 | 較高（須控管 `num_leaves`） | 較低 |
| **參數敏感度** | 較高 | 較高 | 較低（預設表現佳） |
| **適用場景** | 通用表格建模與競賽 | 大規模與高維資料 | 含多個關鍵類別特徵的資料 |

---

## 4️⃣ Stacking 方法：模型堆疊

### 4.1 Stacking 核心概念

**Stacking (Stacked Generalization，堆疊泛化)** 是由 David Wolpert 在 1992 年提出的集成學習方法。其核心思想是使用**多層模型結構**，將多個基礎學習器的預測結果作為新的輸入特徵（元特徵），再訓練一個**元學習器 (Meta-Learner)** 來學習如何最佳組合並產生最終預測。

**與 Bagging / Boosting 的區別：**
- **Bagging / Boosting**：通常使用相同類型的基礎學習器（同質集成，如皆為決策樹），並以平均、投票或加權和方式組合
- **Stacking**：常使用不同家族的基礎學習器（異質集成，如線性模型、樹狀模型與核方法），並由第二層元學習器從資料中自動學習最佳組合規則

### 4.2 Stacking 工作流程

#### 4.2.1 兩層 Stacking 架構

**第一層（Level-0 基礎層，訓練階段透過 OOF 防止資料洩漏）：**
1. 將訓練資料分為 $K$ 折（分類任務採用分層 $K$ 折 `StratifiedKFold`）
2. 針對每個基礎學習器（如 Random Forest、XGBoost、Ridge、SVR 等），輪流以 $K - 1$ 折訓練並預測留出的第 $k$ 折，拼湊出完整的**折外預測 (Out-of-Fold, OOF)** 作為訓練集的元特徵（避免直接用訓練集內預測值造成嚴重的資料洩漏與過擬合）
3. 最後在完整訓練集上重新訓練各基礎學習器，供後續測試集推論使用（或在推論時取 $K$ 折模型對測試集預測的平均值）

**第二層（Level-1 元學習層）：**
1. 以所有基礎學習器的 OOF 預測結果（分類任務通常採用預測類別機率 `predict_proba`）組成新特徵矩陣
2. 在此元特徵矩陣上訓練元學習器（通常選擇具正則化的簡單模型，如 `Ridge` 或 `LogisticRegression`，以避免在第二層過度擬合）
3. 測試階段：先由第一層已訓練好的基礎學習器產生測試集的元特徵，再送入元學習器輸出最終預測

#### 4.2.2 Stacking 數學表示

假設有 $M$ 個基礎學習器 $h_1, h_2, \ldots, h_M$ ，元學習器為 $g$ 。

**訓練階段之折外 (OOF) 基礎層預測：**

$$
z_i^{(m)} = h_m^{(-k(i))}(x_i), \quad m = 1, 2, \ldots, M
$$

其中 $h_m^{(-k(i))}$ 表示不包含樣本 $i$ 所在折數 $k(i)$ 所訓練出的第 $m$ 個基礎學習器。

**元特徵向量構造：**

$$
\mathbf{z}_i = \left[z_i^{(1)}, z_i^{(2)}, \ldots, z_i^{(M)}\right]
$$

元學習器 $g$ 即在 $\{(\mathbf{z}_i, y_i)\}_{i=1}^{n}$ 上進行訓練。

**推論階段之最終預測（對新樣本 $x$ ）：**

$$
\hat{y} = g(\mathbf{z}) = g\left(h_1(x), h_2(x), \ldots, h_M(x)\right)
$$

其中 $h_1, h_2, \ldots, h_M$ 為於完整訓練集重新訓練後之各基礎學習器（或 $K$ 折模型之平均預測器）。

### 4.3 Stacking 優缺點

**優點：**
- ✅ 可以結合不同家族模型的互補優勢，理論預測性能上限高於單一模型
- ✅ 靈活性極高，可依任務特性自由設計基礎模型與元學習器組合
- ✅ 透過 OOF 交叉驗證機制，有效防止元學習器對基礎模型訓練誤差產生資料洩漏
- ✅ 可視需求擴展為多層堆疊，或搭配 `passthrough=True` 保留原始特徵

**缺點：**
- ❌ 訓練與推論計算時間顯著增加（需執行 $K$ 折交叉驗證並維護多個模型）
- ❌ 系統架構複雜，超參數調整與維運成本高
- ❌ 模型整體可解釋性較差
- ❌ 在樣本數極少時，元學習器仍可能發生過擬合

---

## 5️⃣ 集成學習在化工領域的應用

集成學習方法在化工領域具有廣泛的應用前景，能夠有效處理高度非線性交互作用、多感測器耦合與高維製程資料，以下是五個典型應用場景。

### 5.1 程序控制與最佳化

**應用場景：**
- 反應器溫度控制與軟感測器 (Soft Sensor) 建模
- 蒸餾塔操作條件最佳化
- 化學反應轉換率與選擇率最佳化

**適用方法：**
- **Random Forest**：處理多變數製程建模問題，並提供特徵重要性分析與預測不確定性估計
- **XGBoost / LightGBM**：高精度預測關鍵製程狀態與最佳操作條件
- **Stacking**：結合線性與非線性模型優勢，進一步提升預測控制精度

**實際案例：**
- 使用 XGBoost 預測反應器出口溫度，根據進料流量、催化劑用量等操作變數進行即時監控與操作調整
- 透過 Random Forest 分析影響產品純度的關鍵操作變數，指導蒸餾塔回流比與再沸器熱負荷最佳化

### 5.2 產品品質預測

**應用場景：**
- 聚合物性質預測（分子量分佈、熔融指數、黏度等）
- 產品純度與關鍵品質屬性 (CQA) 軟測量預測
- 最終產品品質等級分類

**適用方法：**
- **CatBoost**：適合處理包含類別型操作條件（如催化劑種類、反應器編號、原料批次）的混合型資料
- **Stacking Regressor**：結合多種異質模型預測連續型品質指標
- **Stacking Classifier**：分類產品品質等級（優良、合格、不合格）

**實際案例：**
- 使用 CatBoost 預測不同原料批次與配方條件下的聚合物分子量分佈
- 透過 Stacking 方法預測精細化工產品的多項品質指標

### 5.3 故障診斷與預測性維護

**應用場景：**
- 旋轉機械與製程設備故障檢測
- 異常操作模式識別
- 設備剩餘使用壽命 (RUL) 預測

**適用方法：**
- **Random Forest Classifier**：多類別故障分類，對感測器雜訊具高穩健性
- **XGBoost**：處理極度不平衡資料集的故障預測（正常運行樣本遠多於嚴重故障樣本）
- **LightGBM**：十萬筆以上大規模歷史運行資料的快速訓練與即時監控

**實際案例：**
- 使用 Random Forest 分析泵浦振動頻譜與製程感測器資料，識別軸承磨損、對中不良等故障類型
- 透過 XGBoost 預測熱交換器結垢程度與傳熱係數衰減，提前安排清洗維護

### 5.4 製程安全與風險評估

**應用場景：**
- 危險化學品洩漏與熱失控風險評估
- 安全操作邊界 (Safe Operating Envelope) 預測
- 緊急應變決策支援

**適用方法：**
- **XGBoost Classifier**：結合類別權重與閾值調整，高召回率預測高風險操作狀態
- **Random Forest**：評估多重製程因子對安全風險的相對影響
- **Stacking**：綜合多個感測器與安全指標進行風險分級評估

**實際案例：**
- 使用 XGBoost 預測放熱反應器超溫超壓風險，根據進料組成與冷卻條件提前預警
- 採用 Random Forest 分析歷史異常與事故紀錄，識別關鍵安全風險因子

### 5.5 配方與實驗設計

**應用場景：**
- 新產品與高熵催化劑配方最佳化
- 虛擬篩選與高通量實驗設計
- 原料替代方案評估

**適用方法：**
- **CatBoost**：處理類別型原料（如添加劑種類、溶劑類型）與連續型配比的混合資料
- **Stacking**：結合多種模型提升小樣本配方性能預測準確度
- **Bayesian Optimization + Ensemble Models**：以集成模型作為代理模型 (Surrogate Model) 高效搜尋最佳配方

**實際案例：**
- 使用 CatBoost 預測不同溶劑與樹脂組合對塗料耐候性與附著力的影響
- 透過 XGBoost 搭配特徵工程與 SHAP 可解釋性分析，引導五元高熵催化劑組成設計以降低電化學過電位

---

## 6️⃣ 資料前處理與模型評估

### 6.1 資料前處理

集成學習模型對資料前處理的要求相對寬鬆，但正確且無資料洩漏 (Data Leakage) 的前處理流程仍是確保泛化性能的關鍵（實務上建議搭配 scikit-learn 的 `Pipeline` 與 `ColumnTransformer` 封裝）。

#### 6.1.1 數值特徵處理

**標準化 (Standardization)：**
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**適用模型：**
- **需要標準化**：Stacking 中的線性或距離型模型（如 `Ridge`、`LogisticRegression`、`SVR`、`KNN` 等基礎學習器或元學習器）
- **不需要標準化**：Random Forest、XGBoost、LightGBM、CatBoost（基於決策樹的分裂只取決於特徵排序，對單調尺度縮放不敏感）

#### 6.1.2 類別特徵處理

**One-Hot 編碼（無序名目類別特徵）：**
```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_cat_encoded = encoder.fit_transform(X_train_cat)
X_test_cat_encoded = encoder.transform(X_test_cat)
```

**序數編碼（有序類別特徵或樹模型整數編碼）：**
```python
from sklearn.preprocessing import OrdinalEncoder

oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X_train_cat_encoded = oe.fit_transform(X_train_cat)
X_test_cat_encoded = oe.transform(X_test_cat)
```

> **注意**：在 scikit-learn 中，`LabelEncoder` 設計上僅用於編碼 1D 目標標籤 `y`，多欄位特徵矩陣 `X` 請使用 `OrdinalEncoder` 或 `OneHotEncoder`，並務必僅在訓練集呼叫 `fit_transform()`，再對測試集呼叫 `transform()` 以杜絕資料洩漏。

**模型選擇建議：**
- **Random Forest、傳統 XGBoost**：建議使用 `OneHotEncoder`（低基數類別）或 `OrdinalEncoder`（高基數類別）；XGBoost 1.6+ 亦可透過 `enable_categorical=True` 搭配 `tree_method='hist'` 支援 pandas `category` 欄位
- **LightGBM**：原生支援類別特徵，將欄位轉為 pandas `category` 型別或設定 `categorical_feature` 參數
- **CatBoost**：原生支援類別特徵，設定 `cat_features` 參數即可自動執行 Ordered Target Statistics，無需手動編碼

#### 6.1.3 缺失值處理

**簡單填補（務必於切分訓練/測試集後進行）：**
```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median')  # 亦可選擇 'mean' 或 'most_frequent'
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)
```

**模型選擇建議：**
- **XGBoost、LightGBM、CatBoost**：可直接原生處理缺失值（`NaN`），無需強制填補
- **Random Forest（scikit-learn 版本）、Stacking 含線性/核方法模型**：建議先以 `SimpleImputer` 包裝於 `Pipeline` 中進行缺失值填補（註：scikit-learn 1.4+ 的 `RandomForestRegressor`/`RandomForestClassifier` 已開始支援 `NaN`，但顯式填補或與其他模型併用時仍較穩健一致）

### 6.2 模型評估指標

#### 6.2.1 回歸任務

**常用指標：**
```python
from sklearn.metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

# 均方誤差 (MSE)
mse = mean_squared_error(y_true, y_pred)

# 均方根誤差 (RMSE)（scikit-learn 1.4+ 標準寫法，等價於 mse ** 0.5）
rmse = root_mean_squared_error(y_true, y_pred)

# 平均絕對誤差 (MAE)
mae = mean_absolute_error(y_true, y_pred)

# R^2 決定係數
r2 = r2_score(y_true, y_pred)
```

#### 6.2.2 分類任務

**常用指標：**
```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 準確率
accuracy = accuracy_score(y_true, y_pred)

# 精確率（若關注少數類別故障，另應檢視 average='macro'）
precision = precision_score(y_true, y_pred, average='weighted')

# 召回率
recall = recall_score(y_true, y_pred, average='weighted')

# F1 分數
f1 = f1_score(y_true, y_pred, average='weighted')

# ROC-AUC（二元分類：y_pred_proba 為正類機率，即 model.predict_proba(X_test)[:, 1]）
auc = roc_auc_score(y_true, y_pred_proba)
```

### 6.3 交叉驗證 (Cross-Validation)

**回歸任務（ $K$ 折交叉驗證）：**
```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
rmse_scores = -scores
print(f'Cross-validation RMSE: {rmse_scores.mean():.4f} (+/- {rmse_scores.std():.4f})')
```

**分類任務（分層 $K$ 折交叉驗證）：**
```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1_macro')
print(f'Cross-validation Macro F1: {scores.mean():.4f} (+/- {scores.std():.4f})')
```

### 6.4 超參數調整 (Hyperparameter Tuning)

#### 6.4.1 網格搜尋 (Grid Search)

```python
from sklearn.model_selection import GridSearchCV

# 以 XGBoost / LightGBM 等梯度提升回歸模型為例
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
```

#### 6.4.2 隨機搜尋 (Random Search)

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, loguniform

# 以 XGBoost / LightGBM 等梯度提升回歸模型為例
# 注意：若使用 scipy.stats.uniform(loc, scale)，其區間為 [loc, loc + scale]；
# 對於橫跨數量級的超參數（如學習率），使用 loguniform(a, b) 抽樣更為合適
param_distributions = {
    'n_estimators': randint(100, 500),
    'max_depth': randint(3, 10),
    'learning_rate': loguniform(0.01, 0.3)
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_distributions,
    n_iter=50,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)
best_model = random_search.best_estimator_
```

---

## 7️⃣ 集成學習方法選擇指南

### 7.1 根據資料特性選擇

| 資料特性 | 推薦方法 | 理由 |
|---------|---------|------|
| **小資料集（< 10,000 樣本）** | Random Forest、XGBoost、CatBoost | 不易過擬合，預設表現穩定 |
| **中型資料集（10,000 – 100,000 樣本）** | XGBoost、LightGBM、CatBoost | 兼具高精度與合理訓練時間，適合交叉驗證調優 |
| **大資料集（> 100,000 樣本）** | LightGBM、XGBoost (`hist`) | 訓練速度快，記憶體佔用低 |
| **包含大量類別特徵** | CatBoost、LightGBM | 原生處理類別特徵，無需大量 One-Hot 編碼 |
| **高維資料（特徵數 > 100）** | LightGBM、XGBoost、Random Forest | 特徵抽樣與稀疏處理最佳化能力強 |
| **不平衡資料集** | XGBoost、LightGBM、CatBoost | 支援類別權重、樣本權重與自定義損失函數 |
| **缺失值較多** | XGBoost、LightGBM、CatBoost | 可直接原生處理缺失值 |

### 7.2 根據任務需求選擇

| 任務需求 | 推薦方法 | 理由 |
|---------|---------|------|
| **追求最高準確度** | Stacking（結合 XGBoost + LightGBM + CatBoost 或異質模型） | 融合多家族模型互補優勢 |
| **需要快速訓練** | LightGBM | 基於直方圖與 Leaf-wise，訓練速度最快 |
| **需要極速線上推論** | CatBoost、LightGBM | 對稱樹與輕量樹結構推論延遲極低 |
| **需要模型可解釋性** | Random Forest、XGBoost、LightGBM、CatBoost（搭配 SHAP） | 樹狀集成皆提供特徵重要性，搭配 TreeSHAP 可做全域與局部解釋 |
| **需要處理類別特徵** | CatBoost | 自動執行 OTS 與特徵組合，減少前處理負擔 |
| **參數調整經驗有限** | CatBoost、Random Forest | 對超參數不敏感，預設設定表現穩健 |

### 7.3 實戰建議

**初學者建議流程：**
1. **快速基線模型**：先使用 Random Forest 建立穩健的基準線 (Baseline)
2. **嘗試 Boosting**：依資料規模使用 XGBoost 或 LightGBM 提升預測性能
3. **處理類別特徵**：若含多個重要類別特徵，優先嘗試 CatBoost
4. **集成最佳化**：使用 Stacking 結合具多樣性的異質基礎模型進一步突破上限

**進階最佳化建議：**
1. 系統性超參數調整（Grid Search、Randomized Search 或 Bayesian Optimization / Optuna）
2. 結合化工領域知識進行特徵工程（無因次群、物理比值、滯後與滾動統計特徵、多項式交互項）
3. 多層 Stacking 或 Blending 融合
4. 結合 SHAP (SHapley Additive exPlanations) 檢驗模型是否符合化工物理直覺

---

## 8️⃣ 單元總結

### 8.1 核心要點回顧

**集成學習三大方法：**
1. **Bagging**：並行訓練，主要降低變異數
   - 代表：Random Forest
   - 特點：穩定、穩健、易於並行化且內建 OOB 評估

2. **Boosting**：序列訓練，主要降低偏差
   - 代表：XGBoost、LightGBM、CatBoost
   - 特點：表格資料預測精度極高、可捕捉複雜非線性交互作用

3. **Stacking**：多層異質結構，同時平衡偏差與變異數
   - 特點：靈活度高、透過 OOF 交叉驗證安全整合不同家族模型優勢

**關鍵概念：**
- 集成學習透過組合多個基礎學習器來提升準確性與穩健性
- 基礎學習器的**多樣性**是集成成功的關鍵前提
- 沒有單一模型適用於所有問題，須依資料規模、特徵型態與工程約束選型

### 8.2 學習檢核表

完成本單元後，您應該能夠：
- ✅ 理解集成學習的基本原理與偏差-變異數分解
- ✅ 掌握 Bagging、Boosting、Stacking 三大方法的差異與適用情境
- ✅ 使用 Random Forest 進行回歸與分類任務並解讀 OOB 分數
- ✅ 使用 XGBoost、LightGBM、CatBoost 建立高性能模型
- ✅ 理解防資料洩漏的前處理流程、交叉驗證與超參數調整
- ✅ 了解集成學習在化工程序控制、品質預測、故障診斷與配方設計的應用
- ✅ 能夠根據資料特性與工程需求選擇合適的集成學習方法

### 8.3 本單元學習路徑與進階方向

**Unit13 完整學習路徑：**
1. **總覽實作**：`Unit13_Ensemble_Learning_Overview.ipynb`（10,000 筆模擬化工反應器資料橫向對決）
2. **Random Forest**：`Unit13_Random_Forest.md`、`Unit13_Random_Forest_Regression.ipynb`、`Unit13_Random_Forest_Classifier.ipynb`
3. **XGBoost**：`Unit13_XGBoost.md`、`Unit13_XGBoost_Regression.ipynb`、`Unit13_XGBoost_Classification.ipynb`
4. **LightGBM**：`Unit13_LightGBM.md`、`Unit13_LightGBM_Regression.ipynb`、`Unit13_LightGBM_Classification.ipynb`
5. **CatBoost**：`Unit13_CatBoost.md`、`Unit13_CatBoost_Regression.ipynb`、`Unit13_CatBoost_Classification.ipynb`
6. **Stacking**：`Unit13_Stacking.md`、`Unit13_Stacking_Regression.ipynb`、`Unit13_Stacking_Classification.ipynb`
7. **延伸頂尖期刊論文重現**：`paper1/paper1_ML_OER.ipynb`（XGBoost + SHAP 引導高熵 LDH 催化劑設計）

**進階延伸主題：**
- Bayesian Optimization (如 Optuna) 用於高效超參數最佳化
- 結合化工物理機理的特徵工程技術
- 模型可解釋性工具（SHAP、LIME、Partial Dependence Plot）
- AutoML 自動機器學習框架（如 AutoGluon、FLAML）

---

## 9️⃣ 參考資源

### 9.1 學術論文

1. **Wolpert, D. H. (1992).** "Stacked Generalization." *Neural Networks*, 5(2), 241-259.
2. **Breiman, L. (1996).** "Bagging Predictors." *Machine Learning*, 24(2), 123-140.
3. **Freund, Y., & Schapire, R. E. (1997).** "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting." *Journal of Computer and System Sciences*, 55(1), 119-139.
4. **Breiman, L. (2001).** "Random Forests." *Machine Learning*, 45(1), 5-32.
5. **Friedman, J. H. (2001).** "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5), 1189-1232.
6. **Chen, T., & Guestrin, C. (2016).** "XGBoost: A Scalable Tree Boosting System." *Proceedings of KDD 2016*, 785-794.
7. **Ke, G., et al. (2017).** "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Proceedings of NeurIPS 2017*, 3146-3154.
8. **Prokhorenkova, L., et al. (2018).** "CatBoost: Unbiased Boosting with Categorical Features." *Proceedings of NeurIPS 2018*, 6638-6648.

### 9.2 線上資源

**官方文件：**
- [scikit-learn Ensemble Methods 官方文件](https://scikit-learn.org/stable/modules/ensemble.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/docs/)

**教學資源：**
- Kaggle Learn: Intermediate Machine Learning
- Towards Data Science: Ensemble Learning 系列文章
- Machine Learning Mastery: Ensemble Learning Tutorials

### 9.3 推薦書籍

1. **《統計學習精要》（The Elements of Statistical Learning）** - Trevor Hastie, Robert Tibshirani, Jerome Friedman
2. **《精通機器學習：使用 Scikit-Learn, Keras 與 TensorFlow》（Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow）** - Aurélien Géron
3. **《集成方法：基礎與演算法》（Ensemble Methods: Foundations and Algorithms）** - Zhi-Hua Zhou

---

## 📝 課後作業

請依序完成以下練習以鞏固您的學習：

1. **總覽與基礎練習**：
   - 執行並理解 `Unit13_Ensemble_Learning_Overview.ipynb`，比較五大集成模型在模擬化工反應器資料上的表現
   - 完成 `Unit13_Random_Forest_Regression.ipynb` 與 `Unit13_Random_Forest_Classifier.ipynb`
   - 完成 `Unit13_XGBoost_Regression.ipynb` 與 `Unit13_XGBoost_Classification.ipynb`

2. **單元指定作業（GBDT 三巨頭大規模對決）**：
   - 完成 `Unit13_Ensemble_Learning_Homework.ipynb`，在 100,000+ 筆模擬化工製程資料上全面比較 XGBoost、LightGBM 與 CatBoost 的預測精度、訓練時間與超參數敏感度

3. **進階實戰挑戰**：
   - 完成 `Unit13_Stacking_Regression.ipynb` 與 `Unit13_Stacking_Classification.ipynb`，練習結合至少 3 種異質基礎模型
   - 選讀並執行 `paper1/paper1_ML_OER.ipynb`，體會集成學習搭配特徵工程與 SHAP 在實際化工材料逆向設計中的應用價值

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit13 Ensemble Learning Overview 集成學習方法總覽
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-25

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
