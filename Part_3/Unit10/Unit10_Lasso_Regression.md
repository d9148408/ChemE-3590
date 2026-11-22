# Unit10 Lasso 回歸 | Lasso Regression

> **最後更新**：2026-11-22 | 整合實戰案例執行結果與完整內容校訂

---

## 學習目標

本節課將深入學習 **Lasso 回歸 (Lasso Regression)** 模型，這是一種加入 L1 正則化的線性回歸方法，不僅能防止過擬合，還具有**自動特徵選擇**的能力。透過本節課，您將能夠：

- 理解 Lasso 回歸的數學原理與 L1 正則化
- 掌握 sklearn 中 `Lasso` 和 `LassoCV` 的使用方法
- 學習如何選擇最佳的正則化強度 ( $\alpha$ )
- 理解 Lasso 與 Ridge、OLS 的核心差異
- 應用 Lasso 回歸進行特徵選擇
- 解決化工領域的實際建模問題（**含完整實作案例**）

---

## 1. Lasso 回歸基本概念

### 1.1 什麼是 Lasso 回歸？

**Lasso 回歸 (Least Absolute Shrinkage and Selection Operator)**，又稱為 **L1 正則化線性回歸**，是由 Tibshirani (1996) 提出的方法。它在普通最小平方法 (OLS) 的基礎上加入 **L1 正則化項 (L1 Regularization)**，透過懲罰回歸係數的絕對值和來防止過擬合，並自動實現**特徵選擇**。

在 scikit-learn 的標準定義中（假設特徵與目標變數已中心化，或截距項 $\beta_0$ 不納入正則化懲罰），Lasso 回歸的目標函數可表示為：

$$
\min_{\beta_0, \boldsymbol{\beta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \beta_0 - \mathbf{x}_i^T \boldsymbol{\beta}\right)^2 + \alpha \sum_{j=1}^{p} |\beta_j| \right\}
$$

若特徵與目標變數皆已中心化（可省略截距項 $\beta_0$ ），則能以精簡的矩陣形式表示為：

$$
\min_{\boldsymbol{\beta}} \left\{ \frac{1}{2n} \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_1 \right\}
$$

其中：
- $n$ ：樣本數， $p$ ：特徵數
- $\mathbf{y}$ ：目標變數向量
- $\mathbf{X}$ ：特徵矩陣
- $\beta_0$ ：截距項（通常不納入 L1 懲罰，以避免模型預測值產生系統性偏移）
- $\boldsymbol{\beta} = [\beta_1, \beta_2, \dots, \beta_p]^T$ ：斜率回歸係數向量
- $\alpha$ ：**正則化強度 (Regularization Strength)**，控制懲罰項的權重（ $\alpha \ge 0$ ）
- $\| \boldsymbol{\beta} \|_1 = \sum_{j=1}^{p} |\beta_j|$ ：L1 範數（係數的絕對值和）

> **註**：許多統計教科書省略了殘差平方和前的 $\frac{1}{2n}$ 因子，將目標函數寫為 $\| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \lambda \| \boldsymbol{\beta} \|_1$ 。兩者僅差常數倍率 $2n$ ，對應關係為 $\lambda = 2n\alpha$ ，最佳解本質完全相同；但 `scikit-learn` 的 `Lasso` 帶有 $\frac{1}{2n}$ 縮放，而 `Ridge` 則不帶 $\frac{1}{2n}$ ，因此在比較兩者的超參數 $\alpha$ 數值時，必須留意其尺度差異。

### 1.2 為什麼需要 Lasso 回歸？

Lasso 回歸解決了以下重要問題：

1. **特徵選擇 (Feature Selection)**：
   - L1 懲罰會將不重要特徵的係數精確壓縮為 **0**
   - 自動識別並剔除冗餘特徵
   - 產生**稀疏解 (Sparse Solution)**

2. **防止過擬合**：
   - 正則化降低模型複雜度
   - 提高模型在未見數據上的泛化能力

3. **提高可解釋性**：
   - 簡化模型（僅保留重要特徵）
   - 便於工程師理解與跨團隊溝通

4. **處理高維數據**：
   - 當特徵數 $p$ 遠大於樣本數 $n$ 時
   - Lasso 可有效篩選關鍵變數並降維

**Lasso 回歸的核心優勢**：
- ✓ **自動特徵選擇**：將不重要特徵的係數設為 0
- ✓ **稀疏模型**：簡化模型結構
- ✓ **防止過擬合**：正則化控制模型複雜度
- ✓ **提高可解釋性**：僅保留關鍵特徵

### 1.3 L1 正則化的幾何解釋

由拉格朗日對偶性，Lasso 回歸等價於在 L1 範數約束條件下求解最小平方問題：

$$
\min_{\beta_0, \boldsymbol{\beta}} \sum_{i=1}^{n} \left(y_i - \beta_0 - \mathbf{x}_i^T \boldsymbol{\beta}\right)^2 \quad \text{subject to} \quad \sum_{j=1}^{p} |\beta_j| \leq t
$$

- L1 懲罰項將係數限制在一個**菱形區域**內（2D）或**超正八面體 (Cross-Polytope，正交多胞體)** 內（高維）
- 菱形的**尖角**位於座標軸上，與殘差平方和的橢圓等高線相切時，極容易交於座標軸上，導致對應維度的係數精確變為 0
- 這是 Lasso 能產生稀疏解的根本幾何原因

**與 Ridge 的關鍵差異**：
- **Ridge (L2)**：圓形／超球體約束區域（邊界光滑無尖角） → 係數持續收縮但幾乎不為 0
- **Lasso (L1)**：菱形／超正八面體約束區域（座標軸上有尖角） → 係數可精確變為 0（稀疏解）

---

## 2. Lasso 回歸的數學推導

### 2.1 目標函數

延續 scikit-learn 的參數化形式（假設數據已中心化，截距項 $\beta_0$ 不受懲罰），Lasso 回歸的目標是最小化以下凸損失函數：

$$
L(\boldsymbol{\beta}) = \frac{1}{2n} \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_1
$$

展開後：

$$
L(\boldsymbol{\beta}) = \frac{1}{2n} (\mathbf{y} - \mathbf{X} \boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X} \boldsymbol{\beta}) + \alpha \sum_{j=1}^{p} |\beta_j|
$$

### 2.2 求解方法

與 Ridge 不同，**Lasso 一般沒有封閉解析解**，因為 L1 範數 $|\beta_j|$ 在 $\beta_j = 0$ 處不可微分，必須仰賴數值最佳化演算法求取全域最佳解：

1. **座標下降法 (Coordinate Descent)**：
   - 固定其餘係數，逐一對單一係數 $\beta_j$ 進行一維閉式更新，反覆迭代至收斂
   - scikit-learn `Lasso` 與 `LassoCV` 的預設求解方法
   - 計算效率高、收斂快，適合高維問題

2. **最小角回歸 (LARS - Least Angle Regression)**：
   - 幾何演算法，可分段線性地追蹤整個正則化路徑
   - 可高效計算所有 $\alpha$ 轉折點對應的解（對應 `sklearn.linear_model.LassoLars`）

3. **近端梯度法 (Proximal Gradient Method, ISTA / FISTA)**：
   - 適用於大規模最佳化問題
   - 結合平滑損失項的梯度下降步與非平滑 L1 項的軟閾值近端算子

### 2.3 軟閾值算子 (Soft-Thresholding)

在特徵已標準化（每欄均值為 0、變異數為 1，即 $\frac{1}{n} \mathbf{x}_j^T \mathbf{x}_j = 1$ ）的前提下，利用次梯度條件可推導出座標下降法對第 $j$ 個係數的更新規則，其核心為**軟閾值算子 (Soft-Thresholding Operator)**：

$$
\beta_j \leftarrow \mathrm{soft}(\rho_j, \alpha) = \mathrm{sign}(\rho_j)\max\left(|\rho_j| - \alpha, 0\right) = \begin{cases}
\rho_j - \alpha & \text{if } \rho_j > \alpha \\
0 & \text{if } |\rho_j| \leq \alpha \\
\rho_j + \alpha & \text{if } \rho_j < -\alpha
\end{cases}
$$

其中偏殘差內積為：

$$
\rho_j = \frac{1}{n} \mathbf{x}_j^T \left( \mathbf{y} - \beta_0 \mathbf{1} - \sum_{k \neq j} \mathbf{x}_k \beta_k \right)
$$

代表第 $j$ 個特徵與「扣除該特徵貢獻後的偏殘差」之間的相關程度（在特殊情況下，若所有標準化特徵兩兩正交， $\rho_j$ 即等於該特徵的 OLS 估計值 $\hat{\beta}_j^{\mathrm{OLS}}$ ）。

從軟閾值函數可清楚看出 L1 正則化的雙重作用：
- **稀疏截斷**：凡是**絕對值小於或等於** $\alpha$ （即 $|\rho_j| \leq \alpha$ ）的係數會被**直接設為 0**
- **定額收縮**：超過閾值的係數會朝零方向縮減一個固定幅度 $\alpha$

### 2.4 正則化路徑

Lasso 的係數隨正則化強度 $\alpha$ 變化的軌跡稱為**正則化路徑 (Regularization Path)**：

- 當 $\alpha = 0$ ：無懲罰項，Lasso 退化為 OLS
- 當 $\alpha$ 增大：越來越多較不重要特徵的係數依序被壓縮至精確為 0
- 當 $\alpha \geq \alpha_{\max}$ ：存在一個有限臨界值 $\alpha_{\max} = \frac{1}{n} \max_{j} \left| \mathbf{x}_j^T (\mathbf{y} - \bar{y}\mathbf{1}) \right|$ ，一旦超過此值，**所有斜率係數將精確等於 0**（模型僅剩截距項 $\bar{y}$ ，呈現完全欠擬合）

觀察正則化路徑可幫助工程師直觀理解哪些特徵最先被剔除、哪些特徵在強正則化下仍保持顯著貢獻。

---

## 3. 正則化強度 α 的選擇

### 3.1 α 的作用

- $\alpha = 0$ ：無正則化，等同於 OLS
- $\alpha$ **很小**：輕微懲罰，保留大部分特徵，偏差小但稀疏性弱
- $\alpha$ **適中**：平衡特徵選擇與擬合精度，泛化表現最佳
- $\alpha$ **很大**：強烈懲罰，僅保留極少數特徵，甚至全數歸零導致模型欠擬合

### 3.2 選擇 α 的方法

#### 方法 1: LassoCV（推薦）

使用 `LassoCV` 透過 K-Fold 交叉驗證自動搜尋最佳 $\alpha$ （注意特徵矩陣需事先標準化）：

```python
from sklearn.linear_model import LassoCV

# 定義 α 候選值（對數尺度）
alphas = np.logspace(-4, 1, 100)

# 使用交叉驗證選擇最佳 α（X_train_scaled 為已標準化之訓練特徵）
lasso_cv = LassoCV(alphas=alphas, cv=5, max_iter=10000, random_state=42)
lasso_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {lasso_cv.alpha_:.6f}")
print(f"非零係數數量: {np.sum(lasso_cv.coef_ != 0)}")
```

#### 方法 2: 網格搜尋 (GridSearchCV)

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Lasso

param_grid = {'alpha': np.logspace(-4, 1, 50)}
grid_search = GridSearchCV(Lasso(max_iter=10000, random_state=42), param_grid, cv=5,
                           scoring='neg_mean_squared_error')
grid_search.fit(X_train_scaled, y_train)

print(f"最佳 α: {grid_search.best_params_['alpha']:.6f}")
```

#### 方法 3: 正則化路徑分析

```python
from sklearn.linear_model import lasso_path

# 計算整個正則化路徑（X_train_scaled 均值為 0 時，直接傳入 y_train 與先中心化 y 等價）
alphas, coefs, _ = lasso_path(X_train_scaled, y_train, alphas=np.logspace(-4, 1, 100))

# 繪製係數隨 α 變化
plt.figure(figsize=(10, 6))
for i in range(coefs.shape[0]):
    plt.plot(alphas, coefs[i], label=f'Feature {i+1}')
plt.xscale('log')
plt.xlabel('Alpha (log scale)')
plt.ylabel('Coefficients')
plt.title('Lasso Regularization Path')
plt.legend()
plt.show()
```

### 3.3 α 值的選擇策略

**經驗法則**：

1. **化工製程建模**：
   - 先在對數尺度（如 $10^{-4}$ 至 $10^{1}$ ）廣泛掃描，再聚焦觀察關鍵區間
   - 檢查每個 $\alpha$ 下保留的特徵是否符合物理化學直覺

2. **高維數據**：
   - 通常需測試較大範圍的 $\alpha$ （如 $0.1$ – $1.0$ 以上）
   - 積極剔除冗餘或雜訊變數

3. **稀疏性與精度權衡**：
   - 需要高度簡潔的模型（如降低感測器監測成本）：適度增大 $\alpha$
   - 需要追求最高預測精度：選擇交叉驗證誤差最小的 $\alpha$

4. **始終搭配交叉驗證**：
   - 以 `LassoCV` 自動評估泛化誤差
   - 切勿僅依訓練集誤差挑選 $\alpha$ ，否則會永遠偏向 $\alpha \to 0$

---

## 4. sklearn 的 Lasso 實作

### 4.1 基本使用

```python
from sklearn.linear_model import Lasso

# 建立 Lasso 模型
lasso = Lasso(alpha=0.1, max_iter=10000, random_state=42)

# 訓練模型（需使用標準化後的特徵矩陣）
lasso.fit(X_train_scaled, y_train)

# 預測
y_pred = lasso.predict(X_test_scaled)

# 查看係數
print(f"截距: {lasso.intercept_:.4f}")
print(f"係數: {lasso.coef_}")
print(f"非零係數數量: {np.sum(lasso.coef_ != 0)}")
```

### 4.2 主要參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `alpha` | 正則化強度，必須為非負數（實務上取正數； $\alpha = 0$ 等價於 OLS） | `1.0` |
| `fit_intercept` | 是否計算截距項 | `True` |
| `max_iter` | 座標下降法最大迭代次數 | `1000` |
| `tol` | 收斂容忍度 | `1e-4` |
| `positive` | 是否限制所有回歸係數為非負值 | `False` |
| `selection` | 座標下降的特徵更新順序（ `'cyclic'` 循環或 `'random'` 隨機） | `'cyclic'` |
| `random_state` | 隨機種子（在 `selection='random'` 時影響更新順序） | `None` |

### 4.3 LassoCV：自動選擇 α

```python
from sklearn.linear_model import LassoCV

# 定義 α 候選值（對數尺度）
alphas = np.logspace(-4, 1, 100)

# 使用內建交叉驗證
lasso_cv = LassoCV(alphas=alphas,
                   cv=5,            # 5-Fold 交叉驗證
                   max_iter=10000,
                   n_jobs=-1,       # 使用所有 CPU 核心加速
                   random_state=42)

lasso_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {lasso_cv.alpha_:.6f}")
print(f"選定特徵數: {np.sum(lasso_cv.coef_ != 0)}")
print(f"總特徵數: {len(lasso_cv.coef_)}")
```

### 4.4 特徵選擇

```python
# 取得非零係數的特徵索引與名稱
selected_features = np.where(lasso.coef_ != 0)[0]
selected_feature_names = X.columns[selected_features]

print("選定的特徵:")
for i, (idx, name) in enumerate(zip(selected_features, selected_feature_names)):
    print(f"  {i+1}. {name}: {lasso.coef_[idx]:.4f}")
```

---

## 5. Lasso vs. Ridge vs. OLS 比較

### 5.1 特性對比

| 特性 | OLS | Ridge (L2) | Lasso (L1) |
|------|-----|-----------|-----------|
| 目標函數（標準形式） | $\| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2$ | $\| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_2^2$ | $\frac{1}{2n} \| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_1$ |
| 解的形式 | 解析解 | 解析解 | 數值迭代解 |
| 係數估計特性 | 無偏但可能高變異數 | 有偏但低變異數（僅收縮不為 0） | 有偏且**可精確為 0（稀疏）** |
| 自動特徵選擇 | ✗ | ✗ | ✓ |
| 稀疏性 | ✗ | ✗ | ✓ |
| 多重共線性處理 | 敏感（係數劇烈波動） | 穩健（保留所有特徵並分攤權重） | 傾向任意選取其中一個 |
| 幾何約束形狀 | 無 | 圓形／超球體 | **菱形／超正八面體** |
| 計算速度 | 快 | 快 | 中等 |
| 可解釋性 | 高（低維時） | 中 | **最高（僅保留關鍵特徵）** |

> **註**：上表依 `scikit-learn` 實作慣例列出 `Lasso` 的 $\frac{1}{2n}$ 係數與 `Ridge` 的無 $\frac{1}{2n}$ 形式；實際比較兩者超參數時，請以各自的交叉驗證結果（ `LassoCV` 與 `RidgeCV` ）為準。

### 5.2 何時使用 Lasso？

**建議使用 Lasso 回歸的場景**：

1. **需要特徵選擇**：
   - 特徵數量多（數十到數千個）
   - 想要識別真正影響目標的關鍵變數
   - 希望簡化模型以便解釋與現場部署

2. **高維稀疏數據**：
   - $p \gg n$ （特徵數遠大於樣本數）
   - 先驗知識認為僅有少數特徵真正具備物理影響力

3. **提高可解釋性**：
   - 需要向非技術背景的廠務或管理人員解釋模型
   - 需要找出關鍵製程控制參數

4. **化工製程中的典型案例**：
   - 從眾多感測器訊號中找出影響產率或品質的關鍵參數
   - 簡化複雜的多變數軟感測器模型
   - 降低線上儀表監測與維護成本（僅需監測關鍵變數）

**不建議單獨使用 Lasso 的場景**：

1. **特徵間高度相關且皆具物理重要性**：
   - Lasso 會任意選取其中一個並將其餘歸零，導致特徵選擇不穩定
   - 此時 **Ridge** 或 **Elastic Net** 更合適

2. **特徵數少且皆為已知關鍵變數**：
   - OLS 或 Ridge 更簡單直接

3. **需要保留所有特徵的完整貢獻進行分析**：
   - Ridge 更合適

---

## 6. 化學工程應用案例

### 6.1 反應器操作優化

**問題背景**：
- 化學反應器常具備 20 個以上的操作變數與監測變數
- 目標為預測產品收率或轉化率
- 挑戰：從眾多變數中找出真正驅動反應的關鍵因素

**Lasso 回歸的價值**：
- 自動識別出 5–8 個核心操作變數
- 簡化監測與控制策略
- 降低操作與儀表維護成本

### 6.2 產品品質預測

**問題背景**：
- 聚合物或特用化學品品質受眾多因素影響（溫度、壓力、催化劑、單體配比、進料純度等）
- 需要建立具備高度可解釋性的品質預測模型
- 挑戰：候選變數多，但只有部分真正顯著影響品質

**Lasso 回歸的應用**：
- 識別影響產品品質的關鍵配方與操作因子
- 建立簡潔的品質控制準則
- 輔助配方設計與異常根因追蹤

### 6.3 能耗預測與優化

**問題背景**：
- 化工廠公用工程與單元設備能耗受眾多操作條件影響
- 歷史資料庫包含大量製程參數與感測紀錄
- 需要找出主要耗能驅動因素

**Lasso 回歸的價值**：
- 識別主要耗能環節與關鍵變數
- 制定針對性的節能操作建議
- 量化調整關鍵參數後的節能潛力

### 6.4 軟感測器 (Soft Sensor) 模型開發

**問題背景**：
- 某些關鍵品質變數（如精餾塔頂組成、聚合物分子量）難以線上即時量測（實驗室化驗延遲高或線上分析儀昂貴）
- 需要從大量易測的溫度、壓力、流量訊號中建立軟感測器（又稱軟測量）模型
- 挑戰：從數十個輔助變數中挑選出精簡且可靠的輸入集合

**Lasso 回歸的應用**：
- 自動挑選最相關的輔助變數
- 建立簡潔、低維護成本的軟感測器模型
- 避免冗餘感測器雜訊干擾，提升模型強健性

---

## 7. 實戰案例：化學催化反應產率預測

> 本節展示完整的 Lasso 回歸實作案例（對應程式演練檔 `Unit10_Lasso_Regression.ipynb` ），使用模擬的化學催化反應數據，演示如何利用 Lasso 自動識別關鍵操作參數並評估模型性能。

### 7.1 案例背景

**研究目標**：建立催化反應產率預測模型，並從 8 個候選操作參數中自動識別真正影響產率的關鍵變數。

**數據設計**：
- 樣本數：500 個反應批次
- 特徵數：8 個操作參數（皆由均勻分布獨立隨機抽樣產生）
  - **4 個重要特徵**（真實影響產率）：
    - `Temperature_C`（反應溫度 $T$ ，80–120 °C）
    - `Pressure_bar`（反應壓力 $P$ ，1–5 bar）
    - `Catalyst_wt%`（催化劑濃度 $C$ ，0.5–2.5 wt%）
    - `Time_min`（反應時間 $t$ ，30–180 min）
  - **4 個冗餘特徵**（真實係數為 0，不影響產率）：
    - `Stirring_Speed_rpm`（攪拌速度，100–500 rpm）
    - `Feed_Rate_Lh`（進料速率，10–50 L/h）
    - `pH`（酸鹼值，6.0–8.0）
    - `Solvent_Ratio`（溶劑比例，0.1–0.5）

**真實資料生成模型**：

$$
\mathrm{Yield} = 50 + 0.6 \cdot T + 3.5 \cdot P + 5.0 \cdot C + 0.08 \cdot t + \epsilon
$$

其中 $\epsilon \sim \mathcal{N}(0, 3^2)$ 為常態分布的隨機雜訊（標準差 $\sigma = 3.0$ ）。

> **註**：此合成基準數據為了單純驗證線性回歸與 Lasso 的特徵選擇能力，並未對目標值施加 100% 上限截斷，故 `Yield_%` 數值範圍落於 110%–163%（可將其視為相對產率指數或單批產量基準指標）。

**實驗目的**：
1. 驗證 Lasso 能否自動剔除 4 個冗餘特徵並保留全部 4 個重要特徵
2. 檢驗 Lasso 估計的特徵係數（還原至原始尺度後）是否接近真實參數值
3. 比較 Lasso、Ridge 與 OLS 的預測精度與稀疏性

**執行結果（數據生成）**：

```
✓ 數據生成完成
數據集大小: (500, 9)
特徵數量: 8 (其中 4 個重要，4 個冗餘)

前5筆數據:
   Temperature_C  Pressure_bar  Catalyst_wt%    Time_min  Stirring_Speed_rpm  \
0      94.981605      3.792647      0.870266  107.862268          204.682273
1     118.028572      3.144385      1.583802  101.877282          198.791520
2     109.279758      2.238110      2.245892   33.846310          462.501832
3     103.946339      4.255180      1.964450   81.187174          199.818480
4      86.240746      3.738925      2.113122   87.029343          208.779890

   Feed_Rate_Lh        pH  Solvent_Ratio     Yield_%
0     43.100757  7.345406       0.214608  137.229460
1     40.581112  7.593363       0.421056  148.831238
2     32.941158  6.500936       0.498895  135.518894
3     48.241886  7.249748       0.112010  144.945869
4     18.018981  7.143492       0.458946  130.981372

數據統計摘要:
       Temperature_C  Pressure_bar  Catalyst_wt%    Time_min
count     500.000000    500.000000    500.000000  500.000000
mean       99.942468      2.927806      1.535116  104.471473
std        11.947536      1.141974      0.594386   43.051478
min        80.202463      1.018528      0.509880   30.482740
25%        89.651188      1.916397      0.982456   66.161141
50%       100.526550      2.887286      1.579477  106.333701
75%       110.244995      3.905347      2.054688  140.606438
max       119.718592      4.998871      2.498827  179.752127

       Stirring_Speed_rpm  Feed_Rate_Lh          pH  Solvent_Ratio     Yield_%
count          500.000000    500.000000  500.000000     500.000000  500.000000
mean           299.937444     30.198714    6.995680       0.293164  136.346995
std            114.323663     11.828932    0.565975       0.116016    9.950196
min            100.626042     10.000465    6.003984       0.100261  110.977058
25%            207.244876     20.392567    6.499440       0.192581  128.987882
50%            298.404991     30.074164    7.037926       0.283511  136.352018
75%            397.317351     40.716257    7.451372       0.400349  143.460539
max            498.175006     49.912834    7.997785       0.499823  162.595654
```

**數據觀察**：
- ✓ 成功生成 500 筆反應批次數據，共 9 欄（8 個特徵 + 1 個目標變數）
- ✓ 各特徵均值與範圍均符合設計區間，例如 `Temperature_C` 均值約 99.94 °C、範圍 `[80.20, 119.72]`
- ✓ `Yield_%` 均值 136.35%、標準差 9.95%，分布合理且無異常值或缺失值
- ✓ 注意 8 個特徵的數值尺度差異極大（如 `Solvent_Ratio` 標準差僅 `0.116`，而 `Stirring_Speed_rpm` 標準差高達 `114.32`，相差近 1000 倍），因此建模前**必須進行特徵標準化**

### 7.2 數據探索分析與前處理

計算全體 500 筆數據的相關係數矩陣，觀察各特徵與產率的 Pearson 相關係數（下表依絕對值由大到小排序）：

```
與產率的相關係數（絕對值由大到小）:
Temperature_C         0.724503
Pressure_bar          0.406509
Catalyst_wt%          0.339319
Time_min              0.337629
pH                    0.066725
Solvent_Ratio         0.029696
Stirring_Speed_rpm    0.028306
Feed_Rate_Lh          0.018652
```

![相關性矩陣熱力圖](outputs/P3_Unit10_Lasso_Regression/figs/correlation_matrix.png)

**熱力圖與相關性觀察**：
- ✓ **4 個重要特徵顯著正相關**： `Temperature_C` 與產率相關性最高（ $r = +0.72$ ），其次為 `Pressure_bar` （ $r = +0.41$ ）、 `Catalyst_wt%` （ $r = +0.34$ ）與 `Time_min` （ $r = +0.34$ ）
- ✓ **4 個冗餘特徵相關性極弱**：熱力圖最底列顯示 `Stirring_Speed_rpm` （ $r = +0.03$ ）、 `Feed_Rate_Lh` （ $r = +0.02$ ）、 `Solvent_Ratio` （ $r = +0.03$ ）與 `pH` （ $r = -0.07$ ）的相關係數絕對值皆小於 0.07，與重要特徵之間存在明顯落差
- ⚠️ **注意 `pH` 的負相關訊號**： `pH` 與產率的帶符號相關係數為 $r = -0.0667$ （熱力圖標註 `-0.07` ，絕對值 $|r| = 0.0667$ 為冗餘特徵中最高），這與後續 Lasso 模型對 `pH` 估計出微小**負係數**（ `-0.2253` ）完全一致
- ✓ **特徵之間無顯著多重共線性**：熱力圖中特徵對特徵的非對角線元素皆介於 `-0.06` 至 `+0.10` 之間（最大僅為 `Catalyst_wt%` 與 `Stirring_Speed_rpm` 的 `+0.10` ），確認 8 個操作參數近似獨立。同時， `Stirring_Speed_rpm` 與 `Catalyst_wt%` 存在 `+0.10` 的微小抽樣正相關，因此在控制 `Catalyst_wt%` 後其偏相關幾乎歸零，這也解釋了為何後續 Lasso 率先剔除 `Stirring_Speed_rpm`

**數據前處理執行結果**：

特徵與目標變數分離：

```
特徵矩陣形狀: (500, 8)
目標變數形狀: (500,)

特徵名稱: ['Temperature_C', 'Pressure_bar', 'Catalyst_wt%', 'Time_min',
           'Stirring_Speed_rpm', 'Feed_Rate_Lh', 'pH', 'Solvent_Ratio']
```

訓練集 / 測試集切分（80% / 20%）：

```
✓ 數據切分完成
訓練集大小: (400, 8)
測試集大小: (100, 8)
```

特徵標準化驗證（Z-score，Lasso 必須標準化）：

```
✓ 特徵標準化完成
標準化後訓練集形狀: (400, 8)
標準化後測試集形狀: (100, 8)

標準化後的均值（應接近0）: [-0.  0.  0. -0.  0.  0.  0. -0.]
標準化後的標準差（應接近1）: [1. 1. 1. 1. 1. 1. 1. 1.]
```

**前處理說明**：
- ✓ 400 筆訓練、100 筆測試（80/20 切分），設定 `random_state=42` 確保實驗完全可重現
- ✓ 標準化後訓練集各欄均值為 0、標準差為 1，驗證 `StandardScaler` 運作正常
- ⚠️ `StandardScaler` 僅在訓練集上呼叫 `fit_transform` ，再以相同的均值與標準差對測試集執行 `transform` ，**嚴格避免資料洩漏 (Data Leakage)**

### 7.3 正則化強度 α 選擇

使用 **LassoCV** 進行 5-Fold 交叉驗證，在對數尺度 $[10^{-4}, 10^{1}]$ 的 100 個候選值中搜尋最佳 $\alpha$ ：

**執行結果**：

```
============================================================
LassoCV 交叉驗證結果
============================================================
最佳 α (正則化強度): 0.042292
測試的 α 範圍: [0.000100, 10.000000]
選定特徵數: 7/8
============================================================
```

**分析**：
- 5-Fold 交叉驗證選出最佳 $\alpha = 0.042292$ （屬於較輕微的正則化強度）
- 在 100 個候選 $\alpha$ 值中以最小化交叉驗證 MSE 為準則自動決定最優值
- 此設定下模型保留 7 個非零特徵，並將 1 個冗餘特徵精確壓縮為 0

### 7.4 Lasso 模型訓練與特徵選擇

使用最佳 $\alpha = 0.042292$ 訓練最終 Lasso 模型：

**係數結果**：

```
✓ Lasso 模型訓練完成

截距 (β₀): 136.6173

回歸係數 (β):
  Temperature_C       :   6.8831  [✓ 保留]
  Pressure_bar        :   3.9797  [✓ 保留]
  Catalyst_wt%        :   2.9816  [✓ 保留]
  Time_min            :   3.4884  [✓ 保留]
  Stirring_Speed_rpm  :   0.0000  [✗ 剔除]
  Feed_Rate_Lh        :   0.1600  [✓ 保留]
  pH                  :  -0.2253  [✓ 保留]
  Solvent_Ratio       :   0.1232  [✓ 保留]
```

**特徵選擇驗證結果**：

```
============================================================
Lasso 特徵選擇結果
============================================================

選定特徵 (7 個):
  1. Temperature_C       :   6.8831
  2. Pressure_bar        :   3.9797
  3. Catalyst_wt%        :   2.9816
  4. Time_min            :   3.4884
  5. Feed_Rate_Lh        :   0.1600
  6. pH                  :  -0.2253
  7. Solvent_Ratio       :   0.1232

剔除特徵 (1 個):
  1. Stirring_Speed_rpm

============================================================
驗證結果：
  ✓ 重要特徵保留：4/4 個（符合預期）
  △ 冗餘特徵剔除：1/4 個
    → 未剔除（係數極小）：['Feed_Rate_Lh', 'pH', 'Solvent_Ratio']
    → 提示：增大 α 可剔除更多冗餘特徵
============================================================
```

![特徵選擇視覺化](outputs/P3_Unit10_Lasso_Regression/figs/feature_selection_lasso.png)

**圖表與係數還原分析**：
- ✓ **4 個真實重要特徵全數保留且主導模型**：依標準化係數絕對值排序（與上圖由上至下完全一致）為： `Temperature_C` (`6.8831`) > `Pressure_bar` (`3.9797`) > `Time_min` (`3.4884`) > `Catalyst_wt%` (`2.9816`) $\gg$ `|pH|` (`0.2253`) > `Feed_Rate_Lh` (`0.1600`) > `Solvent_Ratio` (`0.1232`) > `Stirring_Speed_rpm` (`0.0000`)
- ✓ **讀圖說明**：上圖橫軸為係數**絕對值** (`Absolute Coefficient Value`)，因此實際為負值的 `pH` (`-0.2253`) 在圖中仍以正長度向右繪出；而 `Stirring_Speed_rpm` 係數精確為 `0.0000` ，故圖中無可見長條
- ✓ **標準化係數與原始真實係數對照**：由於輸入特徵已經過 Z-score 標準化，模型輸出的標準化係數 $\hat{\beta}_j^{\mathrm{std}}$ 與原始尺度係數 $\hat{\beta}_j^{\mathrm{orig}}$ 的換算關係為 $\hat{\beta}_j^{\mathrm{orig}} = \hat{\beta}_j^{\mathrm{std}} / \sigma_{x_j}$ （其中 $\sigma_{x_j}$ 為訓練集該特徵的標準差）。將係數還原回原始物理單位後，與 7.1 節真實生成模型對照如下：

| 特徵 | 特徵類型 | 真實原始係數 $\beta_j^{\mathrm{true}}$ | Lasso 還原原始係數 $\hat{\beta}_j^{\mathrm{orig}}$ | 真實標準化係數 $\beta_j^{\mathrm{true}} \sigma_{x_j}$ | Lasso 標準化係數 $\hat{\beta}_j^{\mathrm{std}}$ |
|------|----------|----------------------------------------|----------------------------------------------------|-------------------------------------------------------|-------------------------------------------------|
| `Temperature_C` | 重要 | `0.6000` | `0.5743` | `7.1913` | `6.8831` |
| `Pressure_bar` | 重要 | `3.5000` | `3.4691` | `4.0152` | `3.9797` |
| `Catalyst_wt%` | 重要 | `5.0000` | `5.0267` | `2.9657` | `2.9816` |
| `Time_min` | 重要 | `0.0800` | `0.0807` | `3.4601` | `3.4884` |
| `Stirring_Speed_rpm` | 冗餘 | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `Feed_Rate_Lh` | 冗餘 | `0.0000` | `0.0136` | `0.0000` | `0.1600` |
| `pH` | 冗餘 | `0.0000` | `-0.3981` | `0.0000` | `-0.2253` |
| `Solvent_Ratio` | 冗餘 | `0.0000` | `1.0565` | `0.0000` | `0.1232` |

由上表清楚可見，4 個重要特徵的還原係數與真實參數高度一致（誤差均在 5% 以內），圓滿達成實驗目的；同時也說明了為何在原始尺度下係數最小的 `Time_min` (`0.08`) 在標準化後的影響力（`3.4884`）反而高於 `Catalyst_wt%` (`2.9816`)——因為 `Time_min` 的操作變動範圍（30–180 min， $\sigma \approx 43$ ）遠寬於 `Catalyst_wt%` （0.5–2.5 wt%， $\sigma \approx 0.59$ ）。

**為什麼 `LassoCV` 沒有自動剔除全部 4 個冗餘特徵？**

1. **交叉驗證以預測誤差為唯一目標**： `LassoCV` 挑選的 $\alpha = 0.0423$ 是使 5-Fold MSE 最小的值；若增大 $\alpha$ 以消除剩餘 3 個極小係數（絕對值皆 $< 0.23$ ），會同時略微壓縮 4 個重要特徵的係數而引入少許偏差
2. **有限樣本的隨機雜訊**：在 400 筆訓練樣本與 $\sigma = 3.0$ 的雜訊下，冗餘特徵仍可能與隨機誤差產生微弱的偶然相關
3. **實務解決方案**：
   - 可依據正則化路徑圖手動微調增大 $\alpha$ （或採用 **1-SE Rule 單標準誤法則**），以極小的預測精度代價換取完全稀疏的真實特徵子集（詳見 7.6 節）
   - 亦可搭配領域知識或統計檢定進一步篩選係數極小的變數

### 7.5 模型比較：Lasso vs. Ridge vs. OLS

在同一組標準化訓練集與測試集上，比較 `Lasso` （ $\alpha = 0.042292$ ）、 `Ridge` （ $\alpha = 1.0$ ）與 `OLS` （ `LinearRegression` ）三種模型的表現：

**性能比較表**：

```
======================================================================
模型性能與稀疏性比較
======================================================================
Model      MAE     RMSE       R2  Non-zero Coefs
Lasso 2.347777 2.975962 0.902933               7
Ridge 2.338718 2.971148 0.903246               8
  OLS 2.335343 2.966714 0.903535               8
======================================================================
```

**關鍵觀察**：

1. **預測性能幾乎相當**：
   - 三種模型的測試集 $R^2$ 均超過 `0.90` （介於 `0.9029` 至 `0.9035` ），RMSE 差異不到 `0.01`
   - 因本資料集樣本數相對特徵數充足（ $n_{\mathrm{train}} = 400 \gg p = 8$ ）且無多重共線性，OLS 本身變異數就很小，因此三者預測誤差極為接近

2. **稀疏性差異**：
   - **Lasso**：7 個非零係數（唯一能將冗餘特徵 `Stirring_Speed_rpm` 精確歸零的模型）
   - **Ridge**：8 個非零係數（保留全部特徵）
   - **OLS**：8 個非零係數（保留全部特徵）

3. **實務意義**：
   - Lasso 在幾乎不損失預測精度的前提下實現了自動特徵選擇
   - 對於需要簡化模型、減少監測變數與提升可解釋性的化工應用，Lasso 具備明顯優勢

![係數對比視覺化](outputs/P3_Unit10_Lasso_Regression/figs/model_comparison_coefficients.png)

**三模型標準化係數詳細對照**：

| 特徵 | Lasso ( $\alpha = 0.0423$ ) | Ridge ( $\alpha = 1.0$ ) | OLS |
|------|-----------------------------|--------------------------|-----|
| `Temperature_C` | `6.8831` | `6.9022` | `6.9188` |
| `Pressure_bar` | `3.9797` | `4.0109` | `4.0209` |
| `Time_min` | `3.4884` | `3.5241` | `3.5327` |
| `Catalyst_wt%` | `2.9816` | `3.0113` | `3.0177` |
| `Feed_Rate_Lh` | `0.1600` | `0.1974` | `0.1975` |
| `Solvent_Ratio` | `0.1232` | `0.1709` | `0.1717` |
| `Stirring_Speed_rpm` | **`0.0000`** | `0.0071` | `0.0066` |
| `pH` | `-0.2253` | `-0.2672` | `-0.2666` |

**係數對比觀察**：
- 從並排圖（依帶符號係數大小排序，正值在上、負值 `pH` 在最下方）可看出，三種模型對 4 個核心特徵的估計高度一致
- **Lasso** 精確將 `Stirring_Speed_rpm` 壓縮為 `0.0000` ，且對其餘 3 個冗餘特徵（ `Feed_Rate_Lh` 、 `Solvent_Ratio` 、 `pH` ）施加了約 `0.04` 幅度的定額軟閾值收縮（絕對值均明顯小於 Ridge 與 OLS）
- **Ridge ( $\alpha = 1.0$ )** 與 **OLS** 由於特徵數少且無共線性，兩者係數非常接近，均無法將任何冗餘特徵歸零

### 7.6 正則化路徑分析

在更寬的對數區間 $\alpha \in [10^{-4}, 10^{2}]$ （共 200 個點）上計算並繪製 Lasso 正則化路徑：

![正則化路徑](outputs/P3_Unit10_Lasso_Regression/figs/lasso_regularization_path.png)

**路徑觀察與臨界點解析**：

1. **左側小 $\alpha$ 區間（ $\alpha \to 10^{-4}$ ）**：
   - 所有 8 個特徵的係數維持平穩，等同於無正則化的 OLS 解
   - 4 個重要特徵位於上方（`3.0`–`6.9`），4 個冗餘特徵聚集於零軸附近（`-0.27` 至 `+0.20`）

2. **中段冗餘特徵歸零區間（ $\alpha \in [0.007, 0.30]$ ）**：
   - 4 個冗餘特徵依序迅速被壓縮至精確為 0：
     - `Stirring_Speed_rpm` 最先歸零（ $\alpha \ge 0.0069$ ）
     - `Solvent_Ratio` 次之（ $\alpha \ge 0.1509$ ）
     - `Feed_Rate_Lh` 接續歸零（ $\alpha \ge 0.2253$ ）
     - `pH` 最後歸零（ $\alpha \ge 0.2849$ ）
   - **最佳 $\alpha$ （紅色垂直虛線， $\alpha = 0.0423$ ）**：位於 `Stirring_Speed_rpm` 歸零之後、其餘三個冗餘特徵歸零之前，故保留 7 個特徵
   - **實務洞察（手動調高 $\alpha$ ）**：由圖可見，只要將 $\alpha$ 適度提高至 $\alpha = 0.3$ ，全部 4 個冗餘特徵即會被**完全剔除**（僅保留 4/4 個真實重要特徵），此時實測測試集 $R^2 = 0.8965$ 、RMSE = `3.0723` ——僅以 `0.0064` 的 $R^2$ 微幅代價，即可獲得 100% 精準的稀疏特徵集合！

3. **右側強正則化區間（ $\alpha > 1$ ）**：
   - 4 個重要特徵依影響力由弱至強依序歸零： `Catalyst_wt%` （ $\alpha \ge 3.20$ ） $\to$ `Time_min` （ $\alpha \ge 3.55$ ） $\to$ `Pressure_bar` （ $\alpha \ge 4.05$ ） $\to$ `Temperature_C` （ $\alpha \ge 7.28$ ）
   - 當 $\alpha \ge \alpha_{\max} = 7.2818$ 時，**所有斜率係數精確等於 0**，模型完全欠擬合

### 7.7 預測結果評估

**Parity Plot（實際值 vs. 預測值）**：

![Parity Plot](outputs/P3_Unit10_Lasso_Regression/figs/parity_plot_lasso.png)

**測試集預測性能指標**：

```
預測性能：
  MAE:  2.3478
  RMSE: 2.9760
  R²:   0.9029
```

**結果分析**：
- ✓ 測試集 $R^2 = 0.9029$ ，表示模型成功解釋了 90.3% 的產率變異性（訓練集 $R^2 = 0.9005$ 、RMSE = `3.1595` ，顯示完全無過擬合）
- ✓ 測試集 RMSE = `2.9760` 幾乎等於 7.1 節資料生成時加入的隨機雜訊標準差 $\sigma = 3.0$ ，證實模型已捕捉幾乎全部的真實線性訊號，**逼近理論預測極限（貝氏誤差下界）**
- ✓ 100 個測試樣本點均勻緊密分布於 45° 紅色虛線（Perfect Prediction）兩側，涵蓋整個 110%–155% 區間且無明顯系統性偏差或異質變異數

### 7.8 交叉驗證穩定性評估

在 400 筆標準化訓練集上，以訓練完成的 Lasso 模型進行 5-Fold 交叉驗證（評分指標為 $R^2$ ）：

```
============================================================
5-Fold 交叉驗證結果 (R² Scores)
============================================================
  Fold 1: 0.9002
  Fold 2: 0.8962
  Fold 3: 0.8953
  Fold 4: 0.9008
  Fold 5: 0.8806
------------------------------------------------------------
  平均值: 0.8946
  標準差: 0.0073
============================================================
```

**穩定性分析**：
- ✓ 5-Fold 平均 $R^2 = 0.8946$ （與測試集 $R^2 = 0.9029$ 高度吻合）
- ✓ 標準差僅 `0.0073` （**遠低於 0.05 的穩定性閾值**）
- ✓ 5 個 Fold 的 $R^2$ 變化範圍僅落於 `[0.8806, 0.9008]` ，顯示模型對不同資料子集的泛化表現極為穩健

### 7.9 新操作條件預測

使用訓練好的 Lasso 模型對 3 組新設定的操作條件進行產率預測：

**預測結果**：

```
======================================================================
新操作條件預測結果
======================================================================

條件 1:
  溫度: 95.0 °C
  壓力: 2.5 bar
  催化劑: 1.20 wt%
  時間: 90 min
  → 預測產率: 130.74 %

條件 2:
  溫度: 110.0 °C
  壓力: 4.0 bar
  催化劑: 2.00 wt%
  時間: 150 min
  → 預測產率: 154.00 %

條件 3:
  溫度: 85.0 °C
  壓力: 1.5 bar
  催化劑: 0.80 wt%
  時間: 60 min
  → 預測產率: 116.79 %
======================================================================

✓ Lasso 模型使用了 7 個特徵進行預測（共 8 個）
  已自動剔除 1 個特徵：['Stirring_Speed_rpm']
```

**實務應用與誤差診斷**：
- ✓ **趨勢符合製程物理**：條件 2（高溫、高壓、高催化劑、長時間）預測產率最高（`154.00%`），條件 3（低溫、低壓、低催化劑、短時間）最低（`116.79%`），可協助工程師探索最佳操作窗口
- ⚠️ **工程診斷——未完全剔除冗餘特徵遇上外推的風險**：若將 3 組條件代入 7.1 節的真實無雜訊公式，理論真值分別為 `128.95%` 、 `152.00%` 與 `115.05%` ，模型預測值皆系統性偏高約 `+1.74%` 至 `+2.00%` 。進一步檢視程式輸入可發現，這是因為新條件中的冗餘特徵 `Solvent_Ratio` 設為 `[1.5, 2.0, 1.2]` （大幅超出訓練集範圍 `[0.1, 0.5]` ），而 $\alpha = 0.0423$ 時模型仍保留了 `Solvent_Ratio` 的微小正向係數（原始尺度約 `+1.06` ），外推放大後即產生約 `+1.5%`–`+2.0%` 的偏移！這正給了化工建模兩項重要啟示：
  1. 推論時應檢查所有輸入特徵是否落於訓練域 (Domain of Applicability) 內
  2. 若已確認某些微小係數特徵屬於冗餘雜訊（如結合 7.6 節將 $\alpha$ 調高至 `0.3` 徹底剔除），可有效避免冗餘變數飄移對線上預測造成干擾

### 7.10 模型持久化

訓練完成的 Lasso 模型、標準化器與相關中繼資料均已持久化儲存，供後續離線部署或系統整合使用：

**執行結果**：

```
✓ Lasso 模型已儲存至: .../outputs/P3_Unit10_Lasso_Regression/models/lasso_model.pkl
✓ 標準化器已儲存至: .../outputs/P3_Unit10_Lasso_Regression/models/scaler.pkl
✓ 特徵名稱已儲存至: .../outputs/P3_Unit10_Lasso_Regression/models/feature_names.json
✓ Alpha 資訊已儲存至: .../outputs/P3_Unit10_Lasso_Regression/models/alpha_info.json

============================================================
模型持久化完成！
============================================================
```

**儲存的檔案說明**：

| 檔案 | 格式 | 說明 |
|------|------|------|
| `lasso_model.pkl` | Pickle (Joblib) | 訓練完成的 Lasso 模型（含最佳 $\alpha$ 與係數） |
| `scaler.pkl` | Pickle (Joblib) | `StandardScaler` 標準化器（僅 fit 於訓練集） |
| `feature_names.json` | JSON | 8 個輸入特徵名稱與欄位順序列表 |
| `alpha_info.json` | JSON | 最佳 $\alpha$ 值與選定特徵數摘要 |

**載入已儲存模型進行推論**：

```python
import joblib, json
from pathlib import Path

MODEL_DIR = Path('outputs/P3_Unit10_Lasso_Regression/models')

# 載入模型、標準化器與特徵名稱
lasso_loaded = joblib.load(MODEL_DIR / 'lasso_model.pkl')
scaler_loaded = joblib.load(MODEL_DIR / 'scaler.pkl')
with open(MODEL_DIR / 'feature_names.json', encoding='utf-8') as f:
    feature_names = json.load(f)

# 對新數據依相同欄位順序進行標準化與預測
X_new_scaled = scaler_loaded.transform(X_new[feature_names])
y_new_pred = lasso_loaded.predict(X_new_scaled)
```

**實務意義**：
- ✓ 模型可離線部署到生產環境，無需每次重新訓練
- ✓ 標準化器、特徵欄位順序與模型打包共存，確保推論時資料前處理完全一致
- ✓ JSON 格式的中繼資料便於實驗紀錄與模型版本追蹤

### 7.11 案例總結

**Lasso 回歸在本案例中的表現**：

1. **特徵選擇與參數還原能力**：
   - ✓ 完整保留 4/4 個真實重要特徵，還原後的原始尺度係數與真實模型誤差均在 5% 以內
   - ✓ 自動剔除 1 個冗餘特徵（ `Stirring_Speed_rpm` ），其餘 3 個冗餘特徵係數極小（ $|\hat{\beta}^{\mathrm{std}}| < 0.23$ ）
   - ✓ 透過正則化路徑可直觀確認：調高至 $\alpha = 0.3$ 即可將 4 個冗餘特徵全數精確歸零

2. **預測性能**：
   - ✓ 測試集 $R^2 = 0.9029$ 、RMSE = `2.9760` （已逼近資料雜訊理論下界 $\sigma = 3.0$ ）
   - ✓ 預測精度與 Ridge、OLS 相當，但具備更高的模型稀疏性

3. **模型穩定性**：
   - ✓ 5-Fold 交叉驗證平均 $R^2 = 0.8946$ 、標準差僅 `0.0073` ，泛化穩定度極高

4. **化工實務啟示**：
   - ✓ 在反應器操作優化與軟感測器開發中，Lasso 能從大量製程變數中快速鎖定關鍵操作因子
   - ✓ 結合 `LassoCV` 、正則化路徑圖與領域知識調整 $\alpha$ ，可在預測精度與現場儀表精簡成本間取得最佳平衡

---

## 8. Lasso 回歸的優勢與限制

### 8.1 優勢

1. **自動特徵選擇**：
   - 將不重要特徵的係數精確設為 0
   - 產生稀疏模型

2. **提高可解釋性**：
   - 僅保留關鍵影響特徵
   - 便於工程師理解與跨部門溝通

3. **防止過擬合**：
   - 正則化降低模型複雜度
   - 提升未見數據的泛化能力

4. **處理高維數據**：
   - 適用於 $p \gg n$ 的高維情境
   - 有效執行特徵篩選與降維

5. **簡化模型部署**：
   - 減少現場需要監測的變數數量
   - 降低感測器建置與維護成本

### 8.2 限制

1. **多重共線性處理不如 Ridge**：
   - 當一組高度相關的特徵皆具重要性時，Lasso 傾向任意挑選其中一個並將其餘歸零
   - 特徵選擇結果對數據抽樣變動較不穩定

2. **選擇特徵數上限**：
   - 當 $p > n$ 時，Lasso 最多只能選出 $n$ 個非零特徵
   - 此時 **Elastic Net** 更合適

3. **對異常值敏感**：
   - Lasso 的殘差損失項仍為**平方誤差 (MSE)**，因此對目標值與特徵中的異常值較敏感
   - 建模前須進行異常值偵測與清理（或改用 Huber 等強健回歸損失）

4. **必須進行特徵標準化**：
   - 與 Ridge 相同，若特徵量級不一致，L1 懲罰將不公平地偏向尺度較小的變數

5. **沒有封閉解析解**：
   - 須以座標下降等數值方法迭代求解
   - 計算速度略慢於具備解析解的 OLS 與 Ridge，且須留意收斂條件

### 8.3 改進方法

當標準 Lasso 表現受限時，可考慮以下擴展方法：

1. **Elastic Net**：
   - 結合 L1 與 L2 正則化
   - 克服多重共線性造成的特徵選擇不穩定（群組效應），且突破最多選 $n$ 個特徵的限制

2. **Group Lasso**：
   - 對成組特徵（如 One-Hot 編碼後的類別變數或同源感測群組）進行整體懲罰與進出

3. **Adaptive Lasso**：
   - 依據初始估計值對不同特徵賦予差異化懲罰權重
   - 減輕對大係數的收縮偏差，提升特徵選擇一致性 (Oracle Property)

4. **非線性擴展**：
   - 結合多項式特徵 (`PolynomialFeatures`) 與 Lasso 篩選關鍵交互項
   - 或採用核方法 (Kernel Lasso) 處理非線性關係

---

## 9. 完整建模流程

### 步驟 1: 資料準備與探索

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# 讀取資料
df = pd.read_csv('data.csv')

# 檢查缺失值和異常值
print(df.isnull().sum())
print(df.describe())

# 分離特徵與目標
X = df.drop('target', axis=1)
y = df['target']

# 切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 步驟 2: 特徵標準化（必須！）

```python
from sklearn.preprocessing import StandardScaler

# Lasso 必須進行特徵標準化（僅在訓練集上 fit，避免資料洩漏）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 步驟 3: 選擇最佳 α

```python
from sklearn.linear_model import LassoCV

# 定義 α 候選值
alphas = np.logspace(-4, 1, 100)

# 使用交叉驗證選擇最佳 α
lasso_cv = LassoCV(alphas=alphas, cv=5, max_iter=10000,
                   n_jobs=-1, random_state=42)
lasso_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {lasso_cv.alpha_:.6f}")
print(f"選定特徵數: {np.sum(lasso_cv.coef_ != 0)}/{len(lasso_cv.coef_)}")
```

### 步驟 4: 訓練最終模型

```python
from sklearn.linear_model import Lasso

# 使用最佳 α 訓練模型
lasso = Lasso(alpha=lasso_cv.alpha_, max_iter=10000, random_state=42)
lasso.fit(X_train_scaled, y_train)

# 查看選定的特徵
selected_features = X.columns[lasso.coef_ != 0]
print("\n選定的特徵:")
for feature, coef in zip(selected_features, lasso.coef_[lasso.coef_ != 0]):
    print(f"  {feature}: {coef:.4f}")
```

### 步驟 5: 模型評估

```python
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 訓練集預測
y_train_pred = lasso.predict(X_train_scaled)
train_r2 = r2_score(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))

# 測試集預測
y_test_pred = lasso.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"訓練集 R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
print(f"測試集 R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
```

### 步驟 6: 比較 Lasso、Ridge、OLS

```python
from sklearn.linear_model import LinearRegression, RidgeCV

# 訓練 OLS
ols = LinearRegression()
ols.fit(X_train_scaled, y_train)

# 訓練 Ridge（建議以 RidgeCV 獨立挑選最佳 α）
ridge = RidgeCV(alphas=np.logspace(-3, 3, 100))
ridge.fit(X_train_scaled, y_train)

# 比較係數稀疏性
print("\n係數稀疏性比較:")
print(f"OLS:   非零係數 = {np.sum(ols.coef_ != 0)}")
print(f"Ridge: 非零係數 = {np.sum(ridge.coef_ != 0)}")
print(f"Lasso: 非零係數 = {np.sum(lasso.coef_ != 0)}")

# 比較預測性能
models = {'OLS': ols, 'Ridge': ridge, 'Lasso': lasso}
for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"{name}: R² = {r2:.4f}, RMSE = {rmse:.4f}")
```

### 步驟 7: 視覺化正則化路徑

```python
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path

# 計算正則化路徑（因 X_train_scaled 各欄均值為 0，直接傳入 y_train 與先中心化 y 等價）
alphas, coefs, _ = lasso_path(X_train_scaled, y_train,
                              alphas=np.logspace(-4, 2, 200),
                              max_iter=10000)

# 繪製路徑
plt.figure(figsize=(12, 7))
for i, feature in enumerate(X.columns):
    plt.plot(alphas, coefs[i], label=feature, linewidth=2)

plt.xscale('log')
plt.xlabel('Alpha (log scale)', fontsize=12, fontweight='bold')
plt.ylabel('Coefficient Value', fontsize=12, fontweight='bold')
plt.title('Lasso Regularization Path', fontsize=14, fontweight='bold')
plt.axvline(lasso_cv.alpha_, color='red', linestyle='--', linewidth=2,
            label=f'Best Alpha = {lasso_cv.alpha_:.4f}')
plt.legend(loc='best', fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 10. 實務技巧與注意事項

### 10.1 特徵標準化與避免資料洩漏

**為什麼必須標準化？**

與 Ridge 相同，Lasso 的懲罰項 $\alpha \sum_{j=1}^{p} |\beta_j|$ 對所有係數一視同仁。如果特徵尺度不同，懲罰效果會極度不均勻；此外，在交叉驗證期間標準化也必須在每一折訓練資料內獨立完成，避免資料洩漏。

**推薦做法（使用 `Pipeline` ）**：

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV

# 推薦：使用 Pipeline 確保每折交叉驗證都在折內獨立標準化，完全避免資料洩漏
pipe = make_pipeline(
    StandardScaler(),
    LassoCV(alphas=np.logspace(-4, 1, 100), cv=5, max_iter=10000, random_state=42)
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
```

### 10.2 稀疏性敏感度分析與 1-SE 法則

除了直接使用 `LassoCV` 找到的最小 MSE 對應值 $\alpha_{\min}$ 之外，實務上常透過以下兩種方式在「預測精度」與「模型精簡度」間做最後微調：

1. **觀察不同 $\alpha$ 下的保留特徵數與測試誤差**：
   ```python
   for alpha in [0.01, 0.05, 0.1, 0.3, 1.0]:
       lasso_tmp = Lasso(alpha=alpha, max_iter=10000, random_state=42)
       lasso_tmp.fit(X_train_scaled, y_train)
       n_kept = np.sum(lasso_tmp.coef_ != 0)
       val_r2 = lasso_tmp.score(X_test_scaled, y_test)
       print(f"α = {alpha:4.2f}: 保留 {n_kept} 個特徵, Test R² = {val_r2:.4f}")
   ```

2. **單標準誤法則 (1-SE Rule)**：
   - 計算 `LassoCV` 各候選 $\alpha$ 在各折交叉驗證 MSE 的平均值與標準誤 (SE)
   - 選取誤差落於「最小平均 MSE + 1 倍標準誤」範圍內**最大**的 $\alpha$
   - 如此能在統計顯著性幾乎不減損的前提下，剔除更多微弱冗餘特徵（如第 7 節案例中由 $\alpha = 0.0423$ 提高至 $\alpha = 0.3$ ）

### 10.3 收斂性設定

Lasso 使用迭代演算法求解，當特徵高度相關或 $\alpha$ 極小時可能遇到收斂警告：

```python
# 增加最大迭代次數
lasso = Lasso(alpha=0.1, max_iter=10000)

# 調整收斂容忍度
lasso = Lasso(alpha=0.1, tol=1e-5, max_iter=20000)
```

**常見警告**：

```
ConvergenceWarning: Objective did not converge.
```

**解決方法**：
- 增加 `max_iter` （如設為 `10000` 或更高）
- 確認已完成特徵標準化
- 檢查數據是否含有極端異常值或完全共線的特徵
- 適當放寬或微調 `tol` 容忍度

### 10.4 特徵選擇與係數解釋

```python
# 取得選定的特徵及其標準化係數（按絕對值由大到小排序）
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lasso.coef_
})
coef_df = coef_df[coef_df['Coefficient'] != 0].sort_values(
    'Coefficient', key=abs, ascending=False
)

print("選定特徵（按影響力排序）:")
print(coef_df)
```

> **提示**：標準化係數用於比較各特徵在各自操作範圍內的**相對重要性**；若需與物理單位或製程方程式對照，請依 $\hat{\beta}_j^{\mathrm{orig}} = \hat{\beta}_j^{\mathrm{std}} / \sigma_{x_j}$ 還原回原始尺度。

### 10.5 穩定性檢查

在存在多重共線性或樣本數較少的情境下，Lasso 的特徵選擇結果可能隨資料切分而波動，建議多次切分檢驗入選頻率：

```python
from sklearn.preprocessing import StandardScaler

# 多次切分執行檢查特徵選擇穩定性
feature_counts = pd.Series(0, index=X.columns)

for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )
    scaler_tmp = StandardScaler()
    X_tr_scaled = scaler_tmp.fit_transform(X_tr)

    lasso_tmp = Lasso(alpha=0.1, max_iter=10000, random_state=42)
    lasso_tmp.fit(X_tr_scaled, y_tr)

    selected = X.columns[lasso_tmp.coef_ != 0]
    feature_counts[selected] += 1

print("\n特徵選擇頻率（共 10 次切分）:")
print(feature_counts.sort_values(ascending=False))
```

如果發現某些重要特徵的選擇頻率不穩定（例如因多重共線性而在數個相關特徵間輪流進出），建議改用 **Elastic Net**。

---

## 11. 總結

本節課學習了 Lasso 回歸的核心概念與實作流程：

1. **數學原理**：L1 正則化透過懲罰係數絕對值和實現自動特徵選擇
2. **稀疏解與軟閾值**：菱形約束區域與軟閾值算子可將不重要特徵的係數精確設為 0
3. **正則化強度** $\alpha$ ：控制稀疏性程度，須透過交叉驗證 (`LassoCV`) 與正則化路徑選擇
4. **sklearn 實作**： `Lasso` 、 `LassoCV` 與 `lasso_path` 提供完整高效的工具鏈
5. **化工應用與實戰洞察**：自動識別關鍵製程操作變數，簡化軟感測器模型，並可將標準化係數還原回原始物理尺度驗證製程知識

**Lasso vs. Ridge vs. Elastic Net 選擇指南**：
- **特徵獨立且需要特徵選擇** $\to$ 使用 **Lasso**
- **特徵皆重要且存在多重共線性** $\to$ 使用 **Ridge**
- **同時需要特徵選擇與處理多重共線性** $\to$ 使用 **Elastic Net**

**實務關鍵提醒**：
- ⚠️ **必須在訓練集內獨立進行特徵標準化**（推薦使用 `Pipeline` ）
- ⚠️ **使用 `LassoCV` 搭配正則化路徑挑選最佳** $\alpha$
- ⚠️ **檢查不同切分下特徵選擇的穩定性**
- ⚠️ **設定足夠的 `max_iter` 確保座標下降法完全收斂**

---

## 12. 延伸學習

### 12.1 進階主題

- **Adaptive Lasso**：使用加權 L1 懲罰以改善估計偏差與特徵選擇一致性
- **Group Lasso**：對具群組結構的特徵進行整體選擇
- **Elastic Net**：結合 L1 與 L2 正則化以產生群組效應
- **Sparse Group Lasso**：同時達成組間與組內雙重稀疏性

### 12.2 相關模型

- **Elastic Net**：Lasso 與 Ridge 的混合正則化模型
- **SCAD (Smoothly Clipped Absolute Deviation)**：減少大係數收縮偏差的改進懲罰函數
- **MCP (Minimax Concave Penalty)**：非凸稀疏懲罰函數

### 12.3 Python 套件

- **`sklearn.linear_model.Lasso`**：標準 Lasso 回歸（座標下降法）
- **`sklearn.linear_model.LassoCV`**：內建交叉驗證的 Lasso
- **`sklearn.linear_model.LassoLars`**：以 LARS 演算法求解的 Lasso
- **`sklearn.linear_model.lasso_path`**：高效計算完整正則化路徑
- **`sklearn.feature_selection.SelectFromModel`**：基於 Lasso 權重執行管線化特徵篩選

### 12.4 參考資源

- [scikit-learn Lasso 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [統計學習要素 (The Elements of Statistical Learning)](https://hastie.su.domains/ElemStatLearn/)
- Tibshirani, R. (1996). *Regression shrinkage and selection via the lasso*. Journal of the Royal Statistical Society: Series B, 58(1), 267–288.

---

## 13. 下一步

完成本節課後，請繼續學習：

- **Unit10_ElasticNet_Regression**：結合 Lasso 與 Ridge 的優點，解決多重共線性下的特徵選擇穩定性問題
- **Unit10_Linear_Models_Homework**：綜合比較各類線性與正則化回歸模型
- **Unit11_NonLinear_Models**：探索非線性回歸與特徵轉換建模方法

配合 **Unit10_Lasso_Regression.ipynb** 程式演練，您將能夠完整掌握 Lasso 回歸的實作技巧，並有效應用於化工領域的特徵選擇與製程建模問題！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit10 Lasso Regression (L1 正則化回歸)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
