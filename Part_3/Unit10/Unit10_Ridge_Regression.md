# Unit10 Ridge 回歸 | Ridge Regression

> **最後更新**：2026-11-23 | 整合實作案例執行結果與完整內容校訂

---

## 學習目標

本節課將深入學習 **Ridge 回歸 (Ridge Regression)** 模型，這是一種加入 L2 正則化的線性回歸方法，能有效解決多重共線性與過擬合問題。透過本節課，您將能夠：

- 理解 Ridge 回歸的數學原理與 L2 正則化
- 掌握 sklearn 中 `Ridge` 與 `RidgeCV` 的使用方法
- 學習如何選擇最佳的正則化強度 ( $\alpha$ )
- 理解 Ridge 回歸與普通線性回歸 (OLS) 的差異
- 應用 Ridge 回歸解決化工領域的實際問題（**含完整實作案例**）

---

## 1. Ridge 回歸基本概念

### 1.1 什麼是 Ridge 回歸？

**Ridge 回歸 (Ridge Regression)**，又稱為**嶺回歸**或 **L2 正則化線性回歸**，由 Hoerl 與 Kennard (1970) 提出。它在普通最小平方法 (Ordinary Least Squares, OLS) 的基礎上加入 **L2 正則化項 (L2 Regularization)**，透過懲罰斜率回歸係數的平方和來降低模型複雜度、抑制係數震盪並防止過擬合。

在標準設定中（截距項 $\beta_0$ 不納入正則化懲罰，以避免預測值產生系統性偏移），Ridge 回歸的目標函數可表示為：

$$
\min_{\beta_0, \boldsymbol{\beta}} \left\{ \sum_{i=1}^{n} \left(y_i - \beta_0 - \mathbf{x}_i^T \boldsymbol{\beta}\right)^2 + \alpha \sum_{j=1}^{p} \beta_j^2 \right\}
$$

若特徵矩陣與目標變數皆已中心化（可省略截距項 $\beta_0$ ），則可以精簡的矩陣形式表示為：

$$
\min_{\boldsymbol{\beta}} \left\{ \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_2^2 \right\}
$$

其中：
- $n$ ：樣本數， $p$ ：特徵數
- $\mathbf{y}$ ：目標變數向量
- $\mathbf{X}$ ：特徵矩陣（每列對應一筆樣本 $\mathbf{x}_i^T$ ）
- $\beta_0$ ：截距項（不納入 L2 懲罰）
- $\boldsymbol{\beta} = [\beta_1, \beta_2, \dots, \beta_p]^T$ ：斜率回歸係數向量
- $\alpha$ ：**正則化強度 (Regularization Strength)**，控制懲罰項的權重（ $\alpha \ge 0$ ）
- $\| \boldsymbol{\beta} \|_2^2 = \sum_{j=1}^{p} \beta_j^2$ ：L2 範數的平方（斜率係數的平方和）

> **註**：與 `scikit-learn` 中的 `Lasso`（殘差平方和前帶有 $\frac{1}{2n}$ 縮放因子）不同，`scikit-learn` 的 `Ridge` 直接採用上述不帶 $\frac{1}{2n}$ 的目標函數形式，因此 $\alpha$ 的數值量級會隨樣本數 $n$ 而變化；跨模型比較超參數 $\alpha$ 時須留意此差異。

### 1.2 為什麼需要 Ridge 回歸？

普通線性回歸 (OLS) 在以下情況下可能表現不佳：

1. **多重共線性 (Multicollinearity)**：
   - 當特徵之間高度相關時，OLS 估計的係數變異數會急劇膨脹
   - 導致模型對資料微幅擾動極度敏感，係數估計甚至可能出現與物理直覺相反的符號

2. **過擬合 (Overfitting)**：
   - 當特徵數量較多或樣本數相對有限時，模型容易過度擬合訓練數據中的雜訊
   - 導致泛化能力差，在測試集上預測誤差大幅上升

3. **數值不穩定**：
   - 當 $\mathbf{X}^T \mathbf{X}$ 接近奇異矩陣（條件數過大）甚至不可逆（例如 $p > n$ ）時，OLS 無法求得唯一穩定解

**Ridge 回歸的優勢**：
- ✓ 透過懲罰大係數來降低模型複雜度
- ✓ 有效改善多重共線性問題，讓相關特徵共同分擔權重
- ✓ 提高模型的數值穩定性與測試集泛化能力
- ✓ 保留所有特徵（係數會平滑收縮趨近於 0，但不會精確等於 0）

### 1.3 L2 正則化的幾何解釋

透過拉格朗日乘數法 (Lagrange Multiplier)，Ridge 回歸可視為在球形約束條件下求解最小平方問題：

$$
\min_{\boldsymbol{\beta}} \sum_{i=1}^{n} \left(y_i - \mathbf{x}_i^T \boldsymbol{\beta}\right)^2 \quad \text{subject to} \quad \sum_{j=1}^{p} \beta_j^2 \leq t
$$

其中約束半徑 $t > 0$ 與正則化強度 $\alpha$ 呈一一對應的反比關係（ $\alpha$ 越大， $t$ 越小）：
- L2 懲罰項將係數向量限制在一個**圓形區域**內（2D）或**超球面**內（高維）
- 由於圓形（超球面）邊界處處光滑無尖角，殘差平方和的橢圓等高線與圓形約束區域相切時，切點幾乎不會恰好落在座標軸上
- 因此，與 Lasso (L1，菱形約束) 不同，Ridge 會將係數向原點等比例平滑收縮，但**不會產生稀疏解**（係數不會精確變為 0）

---

## 2. Ridge 回歸的數學推導

### 2.1 目標函數

假設特徵矩陣 $\mathbf{X}$ 與目標向量 $\mathbf{y}$ 均已中心化（使得截距項 $\hat{\beta}_0 = \bar{y}$ 可獨立求出且不受懲罰），Ridge 回歸的目標是最小化以下損失函數：

$$
L(\boldsymbol{\beta}) = \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \| \boldsymbol{\beta} \|_2^2
$$

展開為矩陣形式後：

$$
L(\boldsymbol{\beta}) = (\mathbf{y} - \mathbf{X} \boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X} \boldsymbol{\beta}) + \alpha \boldsymbol{\beta}^T \boldsymbol{\beta}
$$

### 2.2 解析解

對 $\boldsymbol{\beta}$ 求梯度並令其等於零向量 $\mathbf{0}$ ：

$$
\frac{\partial L}{\partial \boldsymbol{\beta}} = -2 \mathbf{X}^T (\mathbf{y} - \mathbf{X} \boldsymbol{\beta}) + 2 \alpha \boldsymbol{\beta} = \mathbf{0}
$$

整理後得到正規方程 (Normal Equations)：

$$
\mathbf{X}^T \mathbf{y} = \mathbf{X}^T \mathbf{X} \boldsymbol{\beta} + \alpha \boldsymbol{\beta}
$$

$$
\mathbf{X}^T \mathbf{y} = (\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I}) \boldsymbol{\beta}
$$

由於 $\mathbf{X}^T \mathbf{X}$ 為半正定矩陣，只要 $\alpha > 0$ ，矩陣 $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ 的所有特徵值均嚴格大於 0（為正定矩陣），因此必然可逆。由此可得 **Ridge 回歸的封閉解析解**：

$$
\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}
$$

其中 $\mathbf{I}$ 是 $p \times p$ 單位矩陣。

> **補充（未中心化時的截距處理）**：當使用原始（未中心化）數據並啟用截距項時，實作中僅對斜率係數對應的對角元素加上 $\alpha$ （截距項對應位置不加 $\alpha$ ），或是先中心化求得 $\hat{\boldsymbol{\beta}}_{\text{Ridge}}$ 後，再由 $\hat{\beta}_0 = \bar{y} - \bar{\mathbf{x}}^T \hat{\boldsymbol{\beta}}_{\text{Ridge}}$ 計算截距。

### 2.3 與 OLS 的比較

**普通最小平方法 (OLS)** 的解析解為：

$$
\hat{\boldsymbol{\beta}}_{\text{OLS}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}
$$

**關鍵差異**：
- Ridge 在 $\mathbf{X}^T \mathbf{X}$ 的主對角線上加入了 $\alpha \mathbf{I}$ （即「脊 / Ridge」名稱的由來）
- 這確保了即使 $\mathbf{X}^T \mathbf{X}$ 接近奇異矩陣或出現 $p > n$ 的情況， $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ 仍然嚴格可逆且條件數顯著改善
- 當 $\alpha = 0$ 時，Ridge 退化為 OLS
- 當 $\alpha \to \infty$ 時， $\hat{\boldsymbol{\beta}}_{\text{Ridge}} \to \mathbf{0}$ （模型退化為僅預測目標平均值 $\bar{y}$ 的常數模型）

### 2.4 偏差-變異數權衡 (Bias-Variance Tradeoff)

Ridge 回歸的核心統計思想是「以微幅的估計偏差換取變異數的大幅下降」：

- **偏差 (Bias)**：當 $\alpha > 0$ 時，Ridge 估計量是有偏的（ $\mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{Ridge}}] \neq \boldsymbol{\beta}_{\text{true}}$ ），且 $\alpha$ 越大偏差越大
- **變異數 (Variance)**：係數收縮顯著降低了估計量的變異數，提升了預測穩定性
- **總預測誤差**：測試集上的期望均方誤差可分解為三項：

$$
\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Variance} + \sigma^2
$$

其中 $\sigma^2$ 為數據本身的不可約雜訊變異數。理論上（Hoerl & Kennard 存在性定理），總存在某個 $\alpha > 0$ 使得 Ridge 估計量的總均方誤差嚴格小於 OLS。透過交叉驗證調整 $\alpha$ ，我們便能在偏差與變異數之間找到最佳平衡點。

---

## 3. 正則化強度 α 的選擇

### 3.1 α 的作用

- $\alpha = 0$ ：無正則化，等同於 OLS
- $\alpha$ **很小**：輕微懲罰，係數與預測結果接近 OLS
- $\alpha$ **適中**：在擬合誤差與係數大小間取得最佳平衡，泛化能力最佳
- $\alpha$ **很大**：強烈懲罰，所有斜率係數趨近於 0，模型出現欠擬合 (Underfitting)

### 3.2 選擇 α 的方法

> **重要提醒**：以下程式碼皆假設特徵已完成標準化（ `X_train_scaled` ），或將 `StandardScaler` 與 `Ridge` / `RidgeCV` 封裝於 `Pipeline` 內執行。

#### 方法 1: 使用 `RidgeCV` 進行交叉驗證（最推薦）

`RidgeCV` 是專為 Ridge 設計的內建交叉驗證類別，能自動在候選範圍中選出最佳 $\alpha$ ：

```python
import numpy as np
from sklearn.linear_model import RidgeCV

# 定義 α 候選值（對數尺度）
alphas = np.logspace(-3, 3, 50)

# 使用 5-Fold 交叉驗證選擇最佳 α
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {ridge_cv.alpha_:.4f}")
```

#### 方法 2: 網格搜索 (`GridSearchCV` + `Pipeline`)

當需要同時調整前處理步驟或與其他模型統一驗證流程時，推薦將 `StandardScaler` 與 `Ridge` 結合為 `Pipeline` 進行網格搜索（可完全避免交叉驗證的折內資料洩漏）：

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge())
])
param_grid = {'ridge__alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
grid_search = GridSearchCV(pipe, param_grid, cv=5,
                           scoring='neg_mean_squared_error')
grid_search.fit(X_train, y_train)

print(f"最佳 α: {grid_search.best_params_['ridge__alpha']}")
```

#### 方法 3: 正則化路徑視覺化 (Regularization Path)

繪製不同 $\alpha$ 值下各特徵回歸係數的收縮軌跡，輔助判斷係數穩定區間：

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

alphas = np.logspace(-3, 3, 100)
coefs = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)
    coefs.append(ridge.coef_)

plt.figure(figsize=(10, 6))
plt.plot(alphas, coefs)
plt.xscale('log')
plt.xlabel('Alpha (log scale)')
plt.ylabel('Coefficients')
plt.title('Ridge Regularization Path')
plt.grid(True, alpha=0.3)
plt.show()
```

### 3.3 α 值的經驗法則

- **對數尺度廣域搜索**：永遠在對數尺度（如 `np.logspace(-3, 3, 50)` ）上搜索，因為 $\alpha$ 跨越多個數量級才會產生明顯變化
- **化工過程建模**：當特徵已標準化且樣本數在數百筆規模時，常可從 $\alpha \in [0.1, 100]$ 區間觀察起步
- **高維數據或強多重共線性**：通常需要較大的 $\alpha$ 以充分壓抑係數變異數
- **數據驅動決策**：始終以交叉驗證誤差為主要依據，切勿僅憑主觀臆測固定 $\alpha$

---

## 4. sklearn 的 Ridge 實作

### 4.1 基本使用

```python
from sklearn.linear_model import Ridge

# 建立 Ridge 模型（假設 X_train_scaled, X_test_scaled 已完成標準化）
ridge = Ridge(alpha=1.0)

# 訓練模型
ridge.fit(X_train_scaled, y_train)

# 預測
y_pred = ridge.predict(X_test_scaled)

# 查看截距與標準化係數
print(f"截距: {ridge.intercept_:.4f}")
print(f"係數: {ridge.coef_}")
```

### 4.2 主要參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `alpha` | 正則化強度，須為非負數（ $\alpha \ge 0$ ；設為 0 時等同 OLS） | `1.0` |
| `fit_intercept` | 是否計算截距項（截距項不納入正則化懲罰） | `True` |
| `copy_X` | 是否複製 `X` （設為 `False` 時可能就地覆寫原輸入矩陣） | `True` |
| `max_iter` | 迭代求解器的最大迭代次數（適用於 `'sparse_cg'` 、 `'lsqr'` 、 `'sag'` 、 `'saga'` 、 `'lbfgs'` ） | `None` |
| `tol` | 迭代求解器的收斂容忍度 | `1e-4` |
| `solver` | 線性方程組求解器選擇 | `'auto'` |
| `positive` | 若設為 `True` ，強制所有斜率係數為非負值（此時僅支援 `'lbfgs'` 求解器） | `False` |
| `random_state` | 隨機種子（僅於 `solver` 為 `'sag'` 或 `'saga'` 時使用） | `None` |

### 4.3 solver 選項

| solver | 適用場景 | 特點 |
|--------|---------|------|
| `'auto'` | 通用預設 | 依據資料類型（稠密/稀疏矩陣、是否設 `positive=True` ）自動選擇最合適求解器 |
| `'svd'` | 奇異矩陣／高度共線 | 使用奇異值分解 (SVD)，數值最穩定，但對大矩陣計算成本較高 |
| `'cholesky'` | 中小規模稠密矩陣 | 使用標準 `scipy.linalg.solve` （Cholesky 分解）求封閉解析解，速度快 |
| `'lsqr'` | 大規模或稀疏矩陣 | 使用專用的迭代最小平方演算法 (`scipy.sparse.linalg.lsqr`)，記憶體開銷低且速度快 |
| `'sparse_cg'` | 大規模稀疏矩陣 | 使用共軛梯度法 (Conjugate Gradient) 迭代求解，適合高維稀疏資料 |
| `'sag'` | 超大規模數據集 | 隨機平均梯度下降 (Stochastic Average Gradient)，當 $n$ 與 $p$ 皆極大時收斂快 |
| `'saga'` | 超大規模／稀疏數據 | SAG 的改進版，具備無偏梯度估計且完整支援稀疏矩陣 |
| `'lbfgs'` | 非負係數約束問題 | 僅當 `positive=True` 時使用，採有限記憶體 BFGS 最佳化求解 |

### 4.4 RidgeCV 進階機制：GCV 與 K-Fold 交叉驗證

`RidgeCV` 具有兩種交叉驗證模式：
1. **預設模式 (`cv=None`)**：採用高效的**廣義交叉驗證 (Generalized Cross-Validation, GCV)**，屬於留一法交叉驗證 (Leave-One-Out CV) 的解析近似，只需一次 SVD 分解即可同時評估所有候選 $\alpha$ ，計算速度極快。
2. **指定折數模式 (`cv=5` 等)**：改用標準 K-Fold 交叉驗證，行為與 `GridSearchCV` 類似，可搭配任意 `scoring` 指標（如 `'neg_mean_squared_error'` 或 `'r2'` ）。

```python
import numpy as np
from sklearn.linear_model import RidgeCV

# 定義 α 候選值（對數尺度）
alphas = np.logspace(-3, 3, 50)

# 模式 A：指定 5-Fold 交叉驗證
ridge_cv = RidgeCV(alphas=alphas,
                   cv=5,
                   scoring='neg_mean_squared_error')
ridge_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {ridge_cv.alpha_:.4f}")
print(f"最佳交叉驗證分數 (Neg-MSE): {ridge_cv.best_score_:.4f}")

# 模式 B：預設 GCV（計算速度最快，且可透過 store_cv_results=True 保存各 α 誤差）
ridge_gcv = RidgeCV(alphas=alphas, store_cv_results=True)
ridge_gcv.fit(X_train_scaled, y_train)
print(f"GCV 最佳 α: {ridge_gcv.alpha_:.4f}")
```

---

## 5. Ridge vs. 線性回歸比較

### 5.1 特性對比

| 特性 | 線性回歸 (OLS) | Ridge 回歸 |
|------|---------------|-----------|
| 目標函數（已中心化） | $\| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2$ | $\| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2 + \alpha \|\boldsymbol{\beta}\|_2^2$ |
| 係數估計性質 | 無偏但變異數高（共線性時） | 有偏但變異數低 |
| 多重共線性 | 敏感，係數不穩定且易變號 | 穩健，相關特徵共同分擔權重 |
| 特徵選擇能力 | 無 | 無（保留所有特徵，係數不歸零） |
| 過擬合風險 | 高（特徵多或樣本少時） | 低（受 $\alpha$ 有效控制） |
| 解的唯一性 | 不保證（共線性或 $p > n$ 時不可逆） | 保證唯一（ $\alpha > 0$ 確保正定可逆） |
| 尺度敏感性 | 預測結果對特徵線性縮放不敏感 | **高度敏感（必須先特徵標準化）** |
| 可解釋性 | 高（無偏斜率） | 中（標準化係數受收縮偏差影響） |

### 5.2 何時使用 Ridge？

**建議使用 Ridge 回歸的場景**：

1. **存在多重共線性**：
   - 化工過程中，溫度、壓力、流量、塔板溫度分布等感測變數往往高度相關
   - 變異數膨脹因子 (VIF) 偏高（如 VIF > 5–10）

2. **特徵數量較多或樣本相對有限**：
   - $p$ （特徵數）接近甚至大於 $n$ （樣本數），例如光譜分析（NIR/FTIR 化學計量學建模）
   - 高維數據建模

3. **模型出現過擬合**：
   - 訓練集表現良好但測試集誤差明顯偏大
   - 交叉驗證分數變異數大、係數數值異常龐大

4. **希望保留所有特徵**：
   - 相比 Lasso，Ridge 不會將任何特徵係數壓縮為 0
   - 適合依據領域知識認為所有變數均具物理貢獻的情況

**不建議單獨使用 Ridge 的場景**：

1. **需要自動特徵選擇與簡化感測器**：改用 **Lasso** 或 **Elastic Net**
2. **特徵彼此獨立且樣本數遠大於特徵數 ( $n \gg p$ )**：OLS 已足夠簡潔且具備無偏性
3. **需要嚴格的無偏參數統計推斷（如信賴區間與假設檢定）**：Ridge 估計量帶有收縮偏差，標準推斷公式不再直接適用

---

## 6. 化學工程應用案例

### 6.1 反應器操作優化

**問題背景**：
- 預測化學反應器的轉化率
- 操作變數：溫度、壓力、催化劑濃度、進料流量、攪拌速度等
- 挑戰：許多操作變數之間存在相關性（如溫度與壓力）

**Ridge 回歸的優勢**：
- 處理操作變數間的多重共線性
- 穩定的係數估計，便於操作優化
- 防止過擬合，提高生產穩定性

### 6.2 產品品質預測

**問題背景**：
- 預測聚合物的物理性質（黏度、分子量分布、熔點等）
- 影響因素：單體配比、反應溫度、催化劑類型、反應時間等
- 挑戰：配方變數間存在交互作用和共線性

**Ridge 回歸的應用**：
- 建立穩健的品質預測模型
- 識別關鍵影響因素
- 優化產品配方

### 6.3 能耗預測

**問題背景**：
- 預測化工廠的能源消耗
- 輸入變數：產量、環境溫度、設備效率、原料性質等
- 挑戰：變數數量多且存在相關性

**Ridge 回歸的價值**：
- 建立可靠的能耗預測模型
- 識別節能潛力
- 優化能源管理策略

### 6.4 蒸餾塔建模

**問題背景**：
- 預測蒸餾塔的分離效率或產品純度
- 操作參數：回流比、進料位置、塔頂壓力、加熱蒸汽流量等
- 挑戰：參數間存在物理約束和相關性

**Ridge 回歸的應用**：
- 建立穩健的蒸餾塔軟感測器 (Soft Sensor) 模型
- 輔助過程控制與最佳化
- 提高分離效率

---

## 7. 完整實作案例：化學催化反應產率預測

> **案例目標**：搭配 `Unit10_Ridge_Regression.ipynb` ，使用 Ridge 回歸建立化學催化反應的產率預測模型，並完整比較 Ridge 與 OLS 在多重共線性情境下的係數收縮行為與泛化性能。

### 7.1 案例背景與數據設計

**研究問題**：
- 研究一個催化反應過程，預測產物產率 (`Yield_%`)
- 操作參數：反應溫度 (`Temperature_C`, $T \in [80, 120]$ °C)、反應壓力 (`Pressure_bar`, 基礎值 $P_{\mathrm{base}} \in [1, 5]$ bar)、催化劑濃度 (`Catalyst_wt%`, $C \in [0.5, 2.5]$ wt%)、反應時間 (`Time_min`, $t \in [30, 180]$ min)
- **多重共線性設計**：於數據生成時透過 $P = P_{\mathrm{base}} + 0.6 \cdot z_T$ （其中 $z_T$ 為標準化後的溫度）使 `Temperature_C` 與 `Pressure_bar` 產生正向共線性；因 $P_{\mathrm{base}} \sim U(1, 5)$ 的標準差約為 $1.155$ ，理論 Pearson 相關係數約為 $0.6 / \sqrt{1.155^2 + 0.6^2} \approx 0.461$ ，實際抽樣量測值為 $r = 0.473$

**真實數據生成模型**：

$$
\text{Yield} = 20 + 0.5 \times T + 3.0 \times P + 5.0 \times C + 0.05 \times t + \epsilon
$$

其中 $\epsilon \sim \mathcal{N}(0, 3^2)$ 為常態分布的量測雜訊（標準差 $\sigma = 3.0\%$ ）。

**數據規模與切分**：
- 總樣本數：500 筆（訓練集 400 筆 / 測試集 100 筆，80% / 20% 切分， `random_state=42` ）
- 特徵數：4 個；建模前僅以訓練集計算均值與標準差執行 `StandardScaler` 標準化，再套用於測試集
- 全體樣本 `Yield_%` 均值為 `91.71%` 、標準差為 `9.81%` 、範圍為 `[64.80%, 120.57%]` （因模擬數據未對輸出施加 100% 截斷上限，高操作條件點會超過 100%）

### 7.2 探索性數據分析 (EDA)

**變異數膨脹因子 (VIF) 分析結果**（加入常數項 `sm.add_constant` 計算）：

```
方差膨脹因子 (VIF):
         Feature       VIF
   Temperature_C  1.292532
    Pressure_bar  1.288541
    Catalyst_wt%  1.003663
        Time_min  1.000249

解讀:
  VIF < 5   : 無明顯共線性
  VIF 5-10  : 中度共線性
  VIF > 10  : 嚴重共線性（建議使用 Ridge）
```

![Correlation Matrix](outputs/P3_Unit10_Ridge_Regression/figs/correlation_matrix.png)
*圖 7.1：特徵相關係數矩陣熱圖*

**圖片與數據解讀**：
- **特徵間共線性**：`Temperature_C` 與 `Pressure_bar` 的 Pearson 相關係數為 `0.473` ，對應的 VIF 約為 `1.29` ，顯示存在輕度共線性（理論值 $1 / (1 - 0.473^2) \approx 1.288$ ，與 VIF 計算完全吻合）；其餘特徵對之間的相關係數皆接近 0（介於 `-0.015` 至 `0.054` ），`Catalyst_wt%` 與 `Time_min` 的 VIF 均接近 `1.00`
- **與產率 (`Yield_%`) 的相關性**：由熱圖最底列（或最右欄）可見，四個操作變數與產率皆呈正相關，強度依序為 `Temperature_C` (`0.811`) > `Pressure_bar` (`0.692`) > `Catalyst_wt%` (`0.334`) > `Time_min` (`0.189`)
- 雖然本案例屬輕度共線性（VIF < 5），但仍非常適合用來對照檢驗 Ridge 回歸在溫和共線性情境下的收縮行為與穩定化特性

### 7.3 最佳正則化參數選擇

**RidgeCV 交叉驗證結果**：

```
============================================================
RidgeCV 交叉驗證結果
============================================================
最佳 α (正則化強度): 1.1514
測試的 α 範圍: [0.0010, 1000.0000]
============================================================
```

**分析**：
- 候選搜索範圍為 `np.logspace(-3, 3, 50)` （從 $10^{-3}$ 到 $10^3$ 共 50 個對數等距點）
- 經由 5-Fold 交叉驗證（以 `neg_mean_squared_error` 評估）自動選出最佳 $\alpha = 1.1514$ ，表示在當前樣本數（ $n_{\mathrm{train}} = 400$ ）與輕度共線性條件下，僅需溫和的正則化強度即可達到最佳偏差-變異數平衡

![Regularization Path](outputs/P3_Unit10_Ridge_Regression/figs/regularization_path.png)
*圖 7.2：正則化路徑（標準化回歸係數隨 $\alpha$ 變化趨勢）*

**正則化路徑解讀**：
- 紅色虛線標示最佳 $\alpha = 1.1514$ 的位置（圖例四捨五入為 `1.151` ）
- 在 $\alpha \in [10^{-3}, 10^0]$ 區間內，由於訓練集樣本數 $n = 400$ 遠大於 $\alpha$ （對角矩陣項 $\mathbf{X}^T \mathbf{X} \approx 400 \mathbf{I}$ ），四條係數曲線近乎水平
- 當 $\alpha > 10^1$ 後懲罰效應顯著浮現，所有係數開始平滑地向 0 收縮；至 $\alpha = 10^3$ 時，四個標準化係數分別收縮至約 `2.06` 、 `1.70` 、 `0.97` 、 `0.56` ，但**不會精確歸零**（此即 L2 正則化保留所有特徵的特性）

### 7.4 Ridge 模型訓練結果與係數物理意義

使用最佳 $\alpha = 1.1514$ 在**標準化訓練集 (`X_train_scaled`)** 上訓練最終 Ridge 模型，所得參數如下：

```
截距 (β₀): 91.8565

回歸係數 (β):
  Temperature_C       :   5.8673
  Pressure_bar        :   4.0853
  Catalyst_wt%        :   2.9954
  Time_min            :   1.9182
```

**標準化係數與原始物理尺度對照解讀**：
- **截距項** $\hat{\beta}_0 = 91.8565$ ：因輸入特徵皆已標準化至均值 0，截距即等於訓練集 400 筆樣本的平均產率（ $\bar{y}_{\mathrm{train}} = 91.8565\%$ ）
- **標準化係數的意義**：代表該操作變數在其操作分布中「每增加 1 個標準差」時，產率的預期增量。因此 `Temperature_C` (`5.8673`) 在設定操作範圍內對產率的相對貢獻最大，其次為 `Pressure_bar` (`4.0853`)、 `Catalyst_wt%` (`2.9954`) 與 `Time_min` (`1.9182`)
- **還原回原始物理尺度**：為了與 7.1 節的真實方程式直接對照，可依 $\hat{\beta}_j^{\mathrm{orig}} = \hat{\beta}_j^{\mathrm{std}} / \sigma_{x_j}$ 與 $\hat{\beta}_0^{\mathrm{orig}} = \hat{\beta}_0^{\mathrm{std}} - \sum_j \hat{\beta}_j^{\mathrm{orig}} \mu_{x_j}$ 還原：

| 參數 | 標準化係數 $\hat{\beta}^{\mathrm{std}}$ | 訓練集標準差 $\sigma_x$ | 還原原始尺度 $\hat{\beta}^{\mathrm{orig}}$ | 真實模型係數 |
|------|------------------------------------------|------------------------|-------------------------------------------|--------------|
| 截距 (Intercept) | `91.8565` | — | `21.1438` | `20.00` |
| `Temperature_C` | `5.8673` | `11.9856` | `0.4895` | `0.50` |
| `Pressure_bar` | `4.0853` | `1.2999` | `3.1428` | `3.00` |
| `Catalyst_wt%` | `2.9954` | `0.5931` | `5.0501` | `5.00` |
| `Time_min` | `1.9182` | `43.2507` | `0.0444` | `0.05` |

可見還原後的物理斜率與真實化學反應方程式高度一致，同時也能清楚理解為何 `Catalyst_wt%` 原始單位斜率最大 (`5.00` %/wt%)，但在標準化後因操作範圍較窄（ $\sigma_C \approx 0.59$ wt%）而使標準化影響力排在第三位。

### 7.5 Ridge vs. OLS 係數比較

**標準化係數對比表**：

```
      Feature    Ridge      OLS  Difference  Shrinkage_%
Temperature_C 5.867291 5.881085    0.013795     0.234560
 Pressure_bar 4.085294 4.090323    0.005029     0.122955
 Catalyst_wt% 2.995429 3.002742    0.007313     0.243544
     Time_min 1.918181 1.923576    0.005395     0.280490
```

![Coefficient Comparison](outputs/P3_Unit10_Ridge_Regression/figs/coefficient_comparison.png)
*圖 7.3：Ridge vs. OLS 標準化係數比較*

**分析結論**：
- Ridge 將所有回歸係數向 0 溫和壓縮，平均縮減幅度為 **0.22%**（範圍 `0.12%` 至 `0.28%` ）
- **數學印證**：對近似正交的標準化特徵，Ridge 理論收縮比例約為 $\frac{\alpha}{n + \alpha} = \frac{1.1514}{400 + 1.1514} \approx 0.287\%$ 。圖表中獨立性最高的 `Time_min` 縮減 `0.280%` ，幾乎完全符合此理論公式；而 `Temperature_C` 與 `Pressure_bar` 因正向共線性在最大特徵值方向上受到的收縮略小（`0.235%` 與 `0.123%` ）
- 由於本案例共線性輕微且 $\alpha$ 較小，長條圖上 Ridge（藍色）與 OLS（橘色）的高度在視覺上幾乎重疊

### 7.6 模型性能比較

**評估指標對比**：

```
================================================================================
模型性能比較
================================================================================
Model Dataset       R²       MSE     RMSE      MAE
Ridge   Train 0.917425  8.170614 2.858429 2.264678
Ridge    Test 0.873584 10.604943 3.256523 2.437016
  OLS   Train 0.917428  8.170229 2.858361 2.265488
  OLS    Test 0.873566 10.606445 3.256754 2.438817
================================================================================

結論:
  Ridge Test R²: 0.8736
  OLS Test R²:   0.8736
  ✓ Ridge 表現較優（正則化改善了泛化能力）
```

**關鍵發現**：
1. **訓練集性能**：OLS 在訓練集上 $R^2 = 0.917428$ 、RMSE $= 2.8584$ ，依最小平方法性質略微優於 Ridge（ $R^2 = 0.917425$ 、RMSE $= 2.8584$ ），差異僅在第六位小數
2. **測試集性能**：Ridge 在測試集各項指標皆微幅領先 OLS：
   - Test $R^2$ ：Ridge `0.873584` vs. OLS `0.873566`
   - Test RMSE：Ridge `3.2565` vs. OLS `3.2568` （改善約 `0.01%` ）
   - Test MAE：Ridge `2.4370` vs. OLS `2.4388`
3. **逼近理論雜訊下限**：數據生成時設定的不可約雜訊標準差為 $\sigma = 3.0\%$ ，而訓練集 RMSE (`2.858%`) 與測試集 RMSE (`3.257%`) 皆緊貼此理論下界，顯示模型已充分捕捉底層線性物理規律
4. **實務解讀**：在輕度共線性（VIF ≈ 1.29）且樣本充足（ $n / p = 100$ ）的情境下，Ridge 與 OLS 表現高度相近（差異 < 0.01%）；若進一步面臨**嚴重多重共線性（VIF > 10）或高維小樣本**情境，Ridge 的變異數抑制與泛化改善幅度將會更加顯著

### 7.7 預測結果視覺化

#### Parity Plot（預測值 vs. 實際值）

![Parity Plot](outputs/P3_Unit10_Ridge_Regression/figs/parity_plot.png)
*圖 7.4：Ridge 回歸的 Parity Plot（左：訓練集；右：測試集）*

**解讀**：
- 左圖（訓練集， $n = 400$ ）： $R^2 = 0.9174$ ，藍色散點緊密對稱地分布在紅色 45° 完美預測虛線兩側
- 右圖（測試集， $n = 100$ ）： $R^2 = 0.8736$ ，橘色散點與對角線吻合度依然良好，無明顯曲線趨勢或系統性偏移
- **數據範圍觀察**：因模擬公式未限制輸出上限，圖中最高實際產率達 `120.57%` ；實務化工系統建模時應留意物理邊界限制

#### 殘差分析

![Residual Analysis](outputs/P3_Unit10_Ridge_Regression/figs/residual_analysis.png)
*圖 7.5：Ridge 回歸的殘差分析（上排：殘差散佈圖；下排：殘差直方圖）*

**殘差統計**：

```
  訓練集殘差均值: -0.0000 (應接近0)
  訓練集殘差標準差: 2.8620
  測試集殘差均值: 0.2549 (應接近0)
  測試集殘差標準差: 3.2629
```

**分析結論**：
1. **零均值無偏性**：訓練集殘差均值為 `0.0000` ，測試集殘差均值為 `0.2549` （相對於標準差 `3.2629` 僅約 0.08 個標準差），無系統性偏差
2. **近似常態分布**：下排左右兩張直方圖皆呈對稱鐘形分布，中心對準紅色零點虛線，符合誤差項常態假設
3. **同質變異數檢查通過**：上排左右兩張殘差散佈圖中，點位在預測產率 70%–115% 全區間內隨機均勻分布（多落於 $\pm 10$ 範圍內），未見漏斗狀擴散或曲線結構，無異質變異數 (Heteroscedasticity) 問題
4. **誤差規模合理**：訓練集與測試集殘差標準差（ `2.8620` 與 `3.2629` ）均貼近真實雜訊標準差 $\sigma = 3.0$

### 7.8 交叉驗證評估

**5-Fold 交叉驗證結果**（於訓練集上評估 `Ridge(alpha=1.1514)` 的 $R^2$ 穩定性）：

```
============================================================
5-Fold 交叉驗證結果
============================================================
各 Fold 的 R² scores: [0.9253, 0.9114, 0.9097, 0.9361, 0.8865]
平均 R²: 0.9138
標準差: 0.0167
R² 範圍: [0.8865, 0.9361]
============================================================
```

![Cross-Validation](outputs/P3_Unit10_Ridge_Regression/figs/cross_validation.png)
*圖 7.6：5-Fold 交叉驗證結果*

**分析**：
- **交叉驗證分數穩定**：平均 $R^2 = 0.9138$ 、標準差 $= 0.0167$ ，模型在不同資料子集上的解釋力高且波動幅度小
- **各折分布與 $\pm 1$ 標準差區間對照**：圖中紅色虛線為平均 $R^2 = 0.9138$ ，紅色陰影區對應 $\pm 1$ 標準差範圍 `[0.8971, 0.9305]` 。其中 Fold 1 (`0.9253`)、Fold 2 (`0.9114`) 與 Fold 3 (`0.9097`) 落在 $\pm 1$ 標準差陰影區內；Fold 4 (`0.9361`) 略高於上限，Fold 5 (`0.8865`) 略低於下限，但全部 5 折均在 $\pm 2$ 標準差範圍內且 $R^2$ 皆高於 `0.88` ，展現穩健的泛化能力
- **嚴謹評估提醒**：Notebook 為便於逐步教學，先對 `X_train` 進行標準化與 $\alpha$ 挑選後再執行 `cross_val_score` ；在正式部署評估時，建議將 `StandardScaler` 與 `RidgeCV` 封裝於 `Pipeline` 內執行巢狀交叉驗證，以徹底杜絕折內資料洩漏

### 7.9 新操作條件預測

**預測場景設計**：

定義 3 組由低至高操作強度的條件，使用儲存的標準化器轉換後以 Ridge 模型預測：

```
新操作條件:
   Temperature_C  Pressure_bar  Catalyst_wt%  Time_min
              90           2.0           1.0        60
             100           3.5           1.5       120
             110           4.5           2.0       150
```

**預測結果與理論值對照**：

```
============================================================
預測結果:
============================================================
 Temperature_C  Pressure_bar  Catalyst_wt%  Time_min  Predicted_Yield_%
            90           2.0           1.0        60          79.198190
           100           3.5           1.5       120          93.993772
           110           4.5           2.0       150         105.887435
============================================================
```

![New Predictions](outputs/P3_Unit10_Ridge_Regression/figs/new_predictions.png)
*圖 7.7：新操作條件的產率預測*

**結果解讀與化工物理邊界提醒**：
1. **Condition 1（低強度）**：溫度 90°C、壓力 2.0 bar、催化劑 1.0 wt%、時間 60 min → 預測產率 **79.20%**（真實無雜訊理論值 `79.00%` ，誤差僅 `+0.20%` ）
2. **Condition 2（中強度）**：溫度 100°C、壓力 3.5 bar、催化劑 1.5 wt%、時間 120 min → 預測產率 **93.99%**（真實無雜訊理論值 `94.00%` ，誤差僅 `-0.01%` ）
3. **Condition 3（高強度）**：溫度 110°C、壓力 4.5 bar、催化劑 2.0 wt%、時間 150 min → 預測產率 **105.89%**（真實無雜訊理論值 `106.00%` ，誤差僅 `-0.11%` ）
4. **物理上限與外推警示**：雖然三組預測值與底層線性公式幾乎完全一致，但 **Condition 3 預測出 105.89% 已超過化學反應產率的物理上限 100%**。這提醒工程師：線性模型（包含 Ridge 與 OLS）本身不具輸出邊界約束，在真實化工反應接近高轉化率時往往存在化學平衡或副反應造成的飽和非線性行為。實務部署時應嚴格界定模型有效操作域，或採用輸出轉換（如 Logit 轉換）與物理約束後處理。

### 7.10 模型持久化與案例總結

**模型保存與部署驗證**：
Notebook 亦示範將訓練成果持久化至 `outputs/P3_Unit10_Ridge_Regression/models/` ：
- `ridge_model.pkl` ：訓練完成的 Ridge 模型物件
- `scaler.pkl` ：僅以訓練集擬合的 `StandardScaler` （部署預測新條件時必須成對載入）
- `model_info.json` ：記錄最佳 $\alpha$ 、特徵名稱、截距、係數與各評估指標，重新載入驗證後對 3 組新條件的預測輸出與原模型完全一致（ `[79.1982, 93.9938, 105.8874]` ）

**關鍵發現摘要**：

```
======================================================================
Ridge Regression 應用總結
======================================================================

【關鍵發現】
1. 最佳正則化參數: α = 1.1514
2. 係數平均縮減幅度: 0.22%
3. 測試集性能: Ridge (R² = 0.873584) 與 OLS (R² = 0.873566) 表現相近（差異 < 0.01%）
4. 測試集 RMSE: Ridge 3.2565 vs OLS 3.2568（改善約 0.01%）
5. 交叉驗證穩定性: R² = 0.9138 ± 0.0167

【Ridge Regression 優勢】
✓ 有效處理多重共線性問題 (Temperature 與 Pressure 實測相關係數 = 0.473)
✓ 透過係數縮減提升模型穩定性與泛化能力
✓ 使用 RidgeCV 自動選擇最佳 α 值，避免過擬合
✓ 保留所有特徵，適合特徵數量適中的化工系統

【適用時機】
• 當特徵間存在相關性 (VIF > 5-10)
• 當樣本數與特徵數比例較小 (n/p < 20)
• 需保留所有特徵進行物理解釋時
• 優先考慮預測穩定性而非特徵選擇時

【下一步建議】
1. 嘗試 Lasso Regression 進行自動特徵選擇
2. 使用 Elastic Net 結合 L1/L2 優勢
3. 探索非線性模型 (Polynomial Ridge, Kernel Ridge)
4. 應用於實際化工廠歷史資料
======================================================================
```

**實務啟示與理論對照**：
1. **輕度多重共線性情況**：當 VIF ≈ 1.29 且樣本充足時，Ridge 與 OLS 性能極為接近，但 Ridge 仍提供更穩定的參數估計；正則化路徑清楚展示係數隨 $\alpha$ 平滑收縮而不歸零的特性
2. **標準化與物理還原並重**：建模時務必先標準化特徵以確保公平懲罰，解讀時再將係數還原回原始物理單位與化工機理互相驗證
3. **化工應用價值**：可用於操作條件最佳化（在安全與物理操作域內尋找最佳 $T, P, C, t$ 組合）、即時軟感測器監控、輔助實驗設計與量化各操作因子之相對靈敏度

---

## 8. Ridge 回歸的優勢與限制

### 8.1 優勢

1. **解決多重共線性**：
   - 透過 L2 懲罰項穩定回歸係數估計
   - 大幅降低回歸係數的變異數

2. **防止過擬合**：
   - 正則化項有效控制模型複雜度
   - 提高在未見數據上的泛化能力

3. **數值穩定**：
   - 只要 $\alpha > 0$ ，即可保證 $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ 正定可逆
   - 徹底避免奇異矩陣與 $p > n$ 無法求逆的問題

4. **保留所有特徵**：
   - 回歸係數平滑趨近於 0 但不會完全歸零
   - 適合依據物理知識認為所有特徵均有貢獻的情境

5. **計算高效**：
   - 具備封閉解析解，且 `RidgeCV` 內建 GCV 快速驗證
   - 迭代求解器（如 `lsqr` 、 `sag` 、 `saga` ）亦適用於大規模數據

### 8.2 限制

1. **無法進行特徵選擇**：
   - 所有特徵的回歸係數均保持非零
   - 在大量無關雜訊特徵存在時，無法自動精簡模型與感測器

2. **引入估計偏差**：
   - 回歸係數估計是有偏的
   - 須在偏差與變異數之間透過交叉驗證取得權衡

3. **超參數調整需求**：
   - 須合適設定搜索範圍並以交叉驗證挑選 $\alpha$

4. **特徵尺度高度敏感**：
   - **必須進行特徵標準化**
   - 否則 L2 懲罰會對不同單位的特徵造成極度不均勻的壓縮效果

5. **線性假設與無輸出邊界**：
   - 仍然假設特徵與目標之間為線性關係，無法直接捕捉高度非線性或飽和物理現象

### 8.3 改進方法

當標準 Ridge 回歸表現受限時，可考慮：

1. **Lasso 回歸**：
   - 需要自動特徵選擇並產生稀疏解時
   - 認為僅有少數關鍵操作變數主導系統行為

2. **Elastic Net**：
   - 結合 L1 與 L2 正則化
   - 在存在群組共線性的同時仍可執行特徵選擇

3. **非線性模型**：
   - 核 Ridge 回歸 (Kernel Ridge Regression)
   - 隨機森林、梯度提升樹或類神經網路等

4. **特徵工程**：
   - 結合多項式特徵 (`PolynomialFeatures`) 加入交互項與二次項
   - 結合化工領域知識（如 Arrhenius 倒數溫度 $1 / T$ 、無因次群）構造物理特徵

---

## 9. 完整建模流程

### 步驟 1: 資料準備與多重共線性探索

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split

# 讀取資料
df = pd.read_csv('data.csv')

# 分離特徵與目標
X = df.drop('target', axis=1)
y = df['target']

# 檢查相關係數矩陣
correlation_matrix = X.corr()
print(correlation_matrix)

# 計算 VIF（務必加入常數項以取得正確的 VIF 值）
X_with_const = sm.add_constant(X)
vif_data = pd.DataFrame({
    'Feature': X.columns,
    'VIF': [variance_inflation_factor(X_with_const.values, i + 1)
            for i in range(X.shape[1])]
}).sort_values('VIF', ascending=False)
print(vif_data)

# 切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 步驟 2: 特徵標準化（必須！）

```python
from sklearn.preprocessing import StandardScaler

# Ridge 回歸必須進行特徵標準化（僅在訓練集 fit，避免資料洩漏）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 步驟 3: 選擇最佳 α

```python
from sklearn.linear_model import RidgeCV

# 定義 α 候選值（對數尺度）
alphas = np.logspace(-3, 3, 50)

# 使用交叉驗證選擇最佳 α
ridge_cv = RidgeCV(alphas=alphas, cv=5,
                   scoring='neg_mean_squared_error')
ridge_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {ridge_cv.alpha_:.4f}")
```

### 步驟 4: 訓練最終模型

```python
from sklearn.linear_model import Ridge

# 使用最佳 α 訓練模型
ridge = Ridge(alpha=ridge_cv.alpha_)
ridge.fit(X_train_scaled, y_train)

print(f"截距: {ridge.intercept_:.4f}")
print(f"標準化係數: {ridge.coef_}")
```

### 步驟 5: 模型評估

```python
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 訓練集預測
y_train_pred = ridge.predict(X_train_scaled)
train_r2 = r2_score(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)

# 測試集預測
y_test_pred = ridge.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

print(f"訓練集 R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
print(f"測試集 R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
```

### 步驟 6: 比較 Ridge 與 OLS

```python
from sklearn.linear_model import LinearRegression

# 訓練 OLS 模型
ols = LinearRegression()
ols.fit(X_train_scaled, y_train)

# 評估 OLS
y_test_pred_ols = ols.predict(X_test_scaled)
ols_r2 = r2_score(y_test, y_test_pred_ols)
ols_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_ols))

print("\n模型比較:")
print(f"OLS   - R²: {ols_r2:.4f}, RMSE: {ols_rmse:.4f}")
print(f"Ridge - R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
```

### 步驟 7: 視覺化正則化路徑

```python
import matplotlib.pyplot as plt

alphas = np.logspace(-3, 3, 100)
coefs = []

for alpha in alphas:
    ridge_temp = Ridge(alpha=alpha)
    ridge_temp.fit(X_train_scaled, y_train)
    coefs.append(ridge_temp.coef_)

plt.figure(figsize=(10, 6))
for i, feature in enumerate(X.columns):
    plt.plot(alphas, [c[i] for c in coefs], label=feature)
plt.xscale('log')
plt.xlabel('Alpha (log scale)', fontsize=12)
plt.ylabel('Coefficients', fontsize=12)
plt.title('Ridge Regularization Path', fontsize=14)
plt.axvline(ridge_cv.alpha_, color='red', linestyle='--',
            label=f'Best Alpha = {ridge_cv.alpha_:.3f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 10. 實務技巧與注意事項

### 10.1 特徵標準化與避免資料洩漏

**為什麼必須標準化？**

Ridge 的懲罰項 $\alpha \sum_{j=1}^{p} \beta_j^2$ 對所有斜率係數的平方一視同仁。然而，特徵的物理數值尺度與對應回歸係數的大小呈**反比關係**（因貢獻項為 $\beta_j x_j$ ）：
- **數值尺度小的特徵**（例如催化劑濃度 0.01 mol/L）：為產生相同等級的輸出變化，其原始斜率係數 $|\beta_j|$ 必須非常大，導致 $\beta_j^2$ 龐大而被**過度懲罰**
- **數值尺度大的特徵**（例如反應溫度 300 K 或時間 1000 s）：其原始斜率係數 $|\beta_j|$ 數值很小，導致 $\beta_j^2$ 微小而**幾乎不受懲罰（懲罰不足）**
- 若未標準化，正則化效果將取決於工程師選擇的物理單位（例如用 K 還是 °C、用 mol/L 還是 mmol/L），造成嚴重不均勻與失真

**推薦做法（使用 `Pipeline` 完全避免交叉驗證資料洩漏）**：

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

# 推薦：將 StandardScaler 與 RidgeCV 封裝於 Pipeline 中
# 確保每一折交叉驗證都在折內獨立標準化，避免資料洩漏
pipe = make_pipeline(
    StandardScaler(),
    RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5,
            scoring='neg_mean_squared_error')
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
```

### 10.2 標準化係數還原回原始物理尺度

標準化後的係數用於比較各變數在各自操作範圍內的**相對重要性**；若要與物理方程式或實驗單位對照，可依下列公式還原：

$$
\hat{\beta}_j^{\mathrm{orig}} = \frac{\hat{\beta}_j^{\mathrm{std}}}{\sigma_{x_j}}, \qquad \hat{\beta}_0^{\mathrm{orig}} = \hat{\beta}_0^{\mathrm{std}} - \sum_{j=1}^{p} \frac{\hat{\beta}_j^{\mathrm{std}} \mu_{x_j}}{\sigma_{x_j}}
$$

```python
# 從已訓練的 scaler 與 ridge 模型還原原始物理尺度係數
orig_coefs = ridge.coef_ / scaler.scale_
orig_intercept = ridge.intercept_ - np.sum(orig_coefs * scaler.mean_)
```

### 10.3 多重共線性診斷注意事項

在實務建模前，建議結合**相關係數矩陣熱圖**（偵測兩兩線性相關）與 **VIF**（偵測多變數間的線性相依關係）：

```python
import matplotlib.pyplot as plt
import seaborn as sns

# 繪製特徵相關係數熱圖
plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()
```

> **常見陷阱**：使用 `statsmodels` 的 `variance_inflation_factor` 時，**務必先以 `sm.add_constant(X)` 加上常數欄**，並從索引 `1` 開始計算各特徵的 VIF（如同第 9 章步驟 1 所示）；若遺漏常數項，計算出的 VIF 會嚴重失真偏高。

### 10.4 模型保存與部署

部署時必須將 `Ridge` 模型與對應的 `StandardScaler` 成對保存（若採用 `Pipeline` 則僅需保存單一 `pipe` 物件，更不易出錯）：

```python
import pandas as pd
import joblib

# 保存模型與標準化器
joblib.dump(ridge, 'ridge_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# 載入模型與標準化器
ridge_loaded = joblib.load('ridge_model.pkl')
scaler_loaded = joblib.load('scaler.pkl')

# 預測新數據（若 scaler 以 DataFrame 擬合，建議以相同欄位名稱的 DataFrame 傳入）
X_new = pd.DataFrame([[90, 2.0, 1.0, 60]], columns=X.columns)
X_new_scaled = scaler_loaded.transform(X_new)
y_pred = ridge_loaded.predict(X_new_scaled)
```

### 10.5 截距項的處理

**`scikit-learn` 的 `Ridge` 預設 (`fit_intercept=True`) 會自動進行數據中心化處理**：
- 內部自動減去特徵與目標的平均值後求解斜率係數
- 截距項 $\beta_0$ **不受 L2 正則化懲罰**，最後再回算截距
- 若依物理定律確定模型必須通過原點（例如無進料時產量必為零），才將 `fit_intercept` 設為 `False` ：

```python
ridge_no_intercept = Ridge(alpha=1.0, fit_intercept=False)
```

---

## 11. 總結

本節課學習了 Ridge 回歸的核心概念與實作流程：

1. **數學原理**：L2 正則化透過懲罰斜率係數平方和來降低變異數、抑制多重共線性並防止過擬合
2. **解析解**：在中心化數據下具封閉解 $\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$ ，且 $\alpha > 0$ 保證矩陣可逆
3. **正則化強度** $\alpha$ ：控制偏差-變異數權衡，須透過交叉驗證 (`RidgeCV`) 與正則化路徑選擇
4. **sklearn 實作**： `Ridge` 與 `RidgeCV`（支援 GCV 與 K-Fold）提供高效穩健的工具鏈
5. **化工應用與實戰洞察**：在催化反應案例中驗證了標準化係數與原始物理尺度的對應關係、係數收縮行為，以及線性模型外推時的物理邊界注意事項
6. **關鍵差異**：Ridge 保留所有特徵而不歸零；若需自動特徵選擇則應改用 Lasso 或 Elastic Net

**實務關鍵提醒**：
- ⚠️ **必須進行特徵標準化**（並優先使用 `Pipeline` 避免交叉驗證資料洩漏）
- ⚠️ **使用 `RidgeCV` 在對數尺度上選擇最佳** $\alpha$
- ⚠️ **比較 Ridge 與 OLS 的測試集性能與係數穩定性**
- ⚠️ **留意線性模型的物理邊界與有效操作域**

---

## 12. 延伸學習

### 12.1 進階主題

- **Kernel Ridge Regression**：結合核技巧 (Kernel Trick) 與 L2 正則化處理非線性關係
- **Bayesian Ridge Regression**：從貝葉斯高斯先驗 (Gaussian Prior) 視角理解 L2 正則化並自動估計超參數
- **Ridge 回歸的統計推斷**：有偏估計下的信賴區間建構（如 Bootstrap 重抽樣）與假設檢定議題
- **Multi-task Ridge Regression**：多輸出回歸問題的聯合正則化建模

### 12.2 相關模型

- **Lasso Regression (L1)**：具稀疏解與自動特徵選擇能力
- **Elastic Net**：結合 L1 與 L2 正則化，兼顧群組共線性與特徵選擇
- **Principal Component Regression (PCR) / Partial Least Squares (PLS)**：以潛在變數投影處理嚴重多重共線性與化學計量學光譜數據

### 12.3 Python 套件

- **`sklearn.linear_model.Ridge`**：標準 Ridge 回歸
- **`sklearn.linear_model.RidgeCV`**：內建 GCV / K-Fold 交叉驗證的 Ridge
- **`sklearn.kernel_ridge.KernelRidge`**：核 Ridge 非線性回歸
- **`statsmodels.stats.outliers_influence.variance_inflation_factor`**：VIF 多重共線性診斷
- **`mlxtend.evaluate.bias_variance_decomp`**：經驗偏差-變異數分解工具

### 12.4 參考資源

- [scikit-learn Ridge 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [統計學習要素 (The Elements of Statistical Learning)](https://hastie.su.domains/ElemStatLearn/)
- Hoerl, A. E., & Kennard, R. W. (1970). *Ridge regression: Biased estimation for nonorthogonal problems*. Technometrics, 12(1), 55–67.

---

## 13. 下一步

完成本節課後，請繼續學習：

- **Unit10_Lasso_Regression**：了解 L1 正則化與自動特徵選擇
- **Unit10_ElasticNet_Regression**：結合 Ridge 與 Lasso 的優點，解決多重共線性下的特徵選擇穩定性問題
- **Unit10_Linear_Models_Homework**：綜合比較各類線性與正則化回歸模型

配合 **Unit10_Ridge_Regression.ipynb** 程式演練，您將能夠完整掌握 Ridge 回歸的實作技巧，並有效應用於化工領域的多重共線性建模問題！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit10 Ridge Regression (L2 正則化回歸)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---