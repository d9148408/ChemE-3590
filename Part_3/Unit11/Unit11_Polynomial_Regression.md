# Unit11 多項式回歸 | Polynomial Regression

> **最後更新**：2026-11-22

---

## 學習目標

本節課將深入學習**多項式回歸 (Polynomial Regression)** 模型，這是線性回歸的延伸，用於捕捉特徵與目標變數之間的非線性關係。通過本節課，您將能夠：

- 理解多項式回歸的數學原理與特徵工程
- 掌握 sklearn 中 `PolynomialFeatures` 和 `Pipeline` 的使用
- 學習如何選擇最佳多項式次數並避免過擬合
- 應用多項式回歸解決化工領域的實際問題
- 理解模型的優勢與限制

---

## 1. 多項式回歸基本概念

### 1.1 什麼是多項式回歸？

**多項式回歸 (Polynomial Regression)** 是線性回歸的擴展，透過將原始特徵的**高次項**和**交互項**加入模型，以捕捉特徵與目標變數之間的**非線性關係**。

雖然多項式回歸看似「非線性」，但從數學角度來看，它仍是**線性模型**，因為模型對**參數（係數）** 是線性的，只是對**特徵**是非線性的。

### 1.2 為什麼需要多項式回歸？

在許多實際應用中，特徵與目標之間的關係並非簡單的線性關係。例如：

#### 化工領域的非線性現象

1. **反應速率與溫度**：
   - Arrhenius 方程展現指數關係，可用多項式近似

2. **吸附量與濃度**：
   - Langmuir 或 Freundlich 吸附等溫線呈現曲線關係

3. **黏度與溫度**：
   - Andrade 方程或 Vogel-Fulcher-Tammann (VFT) 方程描述非線性關係

4. **相平衡**：
   - 汽液平衡曲線、溶解度曲線等呈現複雜的曲線關係

5. **製程產率與操作條件**：
   - 產率通常在某個操作範圍內達到最大值（拋物線型）

### 1.3 數學表達

#### 1.3.1 單變數多項式回歸

對於單一特徵 $x$ ， $d$ 次多項式回歸的形式為：

$$
y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \cdots + \beta_d x^d + \epsilon
$$

**範例（二次多項式）**：

$$
y = \beta_0 + \beta_1 x + \beta_2 x^2 + \epsilon
$$

#### 1.3.2 多變數多項式回歸

對於兩個特徵 $x_1, x_2$ ，二次多項式回歸包含：

$$
y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_1^2 + \beta_4 x_1 x_2 + \beta_5 x_2^2 + \epsilon
$$

**特徵擴展**：原始 2 個特徵 → 擴展為 6 個特徵（包含截距）
- 常數項： $1$
- 一次項： $x_1, x_2$
- 二次項： $x_1^2, x_2^2$
- 交互項： $x_1 x_2$

#### 1.3.3 一般形式

對於 $n$ 個特徵和 $d$ 次多項式，擴展後的特徵數量為：

$$
\mathrm{Number\ of\ features} = \binom{n + d}{d} = \frac{(n + d)!}{n! \cdot d!}
$$

**範例**：
- $n = 2$ 個特徵， $d = 2$ 次多項式： $\binom{2+2}{2} = 6$ 個特徵
- $n = 3$ 個特徵， $d = 3$ 次多項式： $\binom{3+3}{3} = 20$ 個特徵
- $n = 5$ 個特徵， $d = 3$ 次多項式： $\binom{5+3}{3} = 56$ 個特徵

---

## 2. 多項式回歸的實現原理

### 2.1 特徵工程

多項式回歸的核心是**特徵工程 (Feature Engineering)**：將原始特徵 $\mathbf{x} = [x_1, x_2, \ldots, x_n]$ 轉換為包含高次項和交互項的新特徵向量。

**轉換過程**：

$$
\phi(\mathbf{x}) = [1, x_1, x_2, \ldots, x_n, x_1^2, x_1 x_2, \ldots, x_n^d]
$$

然後使用**線性回歸**擬合轉換後的特徵：

$$
y = \boldsymbol{\beta}^T \phi(\mathbf{x}) + \epsilon
$$

### 2.2 為什麼仍是線性模型？

雖然模型對原始特徵 $\mathbf{x}$ 是非線性的，但對**參數** $\boldsymbol{\beta}$ 是線性的，因此可以使用線性回歸的所有方法求解：

$$
\hat{\boldsymbol{\beta}} = (\Phi^T \Phi)^{-1} \Phi^T \mathbf{y}
$$

其中 $\Phi$ 是擴展後的特徵矩陣。

### 2.3 優勢與挑戰

**優勢**：
- 可捕捉非線性關係
- 保留線性模型的簡單性和可解釋性
- 可使用線性回歸的所有工具（正則化、統計推斷等）

**挑戰**：
- **維度爆炸**：特徵數量隨次數呈指數增長
- **過擬合風險**：高次多項式容易過擬合訓練資料
- **數值不穩定**：高次項數值範圍極大，可能導致計算問題
- **外推能力差**：在訓練資料範圍外預測不可靠

---

## 3. sklearn 中的多項式回歸

### 3.1 PolynomialFeatures 類別

**類別**：`sklearn.preprocessing.PolynomialFeatures`

**功能**：生成多項式特徵和交互項特徵。

**主要參數**：

```python
PolynomialFeatures(
    degree=2,                 # 多項式次數（預設 2）
    interaction_only=False,   # 是否僅生成交互項（不含高次項）
    include_bias=True,        # 是否包含截距列（全為 1 的列）
    order='C'                 # 輸出陣列的記憶體排列方式
)
```

**參數說明**：

1. **`degree`** (int, 預設 2)：
   - 多項式的最高次數
   - 範例： $d = 2$ 會生成 $x_1, x_2, x_1^2, x_1 x_2, x_2^2$ 等特徵

2. **`interaction_only`** (bool, 預設 False)：
   - True: 僅生成交互項（如 $x_1 x_2$ ），不生成高次項（如 $x_1^2$ ）
   - False: 生成所有高次項和交互項

3. **`include_bias`** (bool, 預設 True)：
   - True: 第一列為全 1（對應截距項）
   - False: 不包含截距列

4. **`order`** (str, 預設 'C')：
   - 'C': C-style（行優先）
   - 'F': Fortran-style（列優先）

### 3.2 基本使用範例

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# 原始特徵 (3 個樣本, 2 個特徵)
X = np.array([[1, 2],
              [3, 4],
              [5, 6]])

# 建立多項式特徵轉換器 (2 次多項式)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

print(f"原始特徵形狀: {X.shape}")
print(f"擴展後形狀: {X_poly.shape}")
print(f"特徵名稱: {poly.get_feature_names_out(['x1', 'x2'])}")
```

**輸出**：
```
原始特徵形狀: (3, 2)
擴展後形狀: (3, 6)
特徵名稱: ['1' 'x1' 'x2' 'x1^2' 'x1 x2' 'x2^2']
```

**擴展後的特徵矩陣**：

```
X_poly = [[1,  1,  2,   1,   2,   4],    # 樣本 1
          [1,  3,  4,   9,  12,  16],    # 樣本 2
          [1,  5,  6,  25,  30,  36]]    # 樣本 3
          #   x1  x2  x1² x1x2 x2²
```

### 3.3 僅生成交互項

```python
poly = PolynomialFeatures(degree=2, interaction_only=True)
X_poly = poly.fit_transform(X)

print(f"特徵名稱: {poly.get_feature_names_out(['x1', 'x2'])}")
```

**輸出**：
```
特徵名稱: ['1' 'x1' 'x2' 'x1 x2']
```

**說明**：僅保留 $x_1, x_2, x_1 x_2$ ，移除 $x_1^2, x_2^2$

---

## 4. 使用 Pipeline 建立多項式回歸

### 4.1 為什麼使用 Pipeline？

在多項式回歸中，通常需要執行以下步驟：

1. 特徵標準化（避免數值不穩定）
2. 多項式特徵擴展
3. 線性回歸擬合

使用 **Pipeline** 可以將這些步驟串聯起來，優點包括：
- 避免資料洩漏 (Data Leakage)
- 程式碼簡潔易維護
- 便於交叉驗證和參數調整

### 4.2 基本 Pipeline 架構

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 建立 Pipeline（include_bias=False 可避免與 LinearRegression 的截距項重複）
pipeline = Pipeline([
    ('scaler', StandardScaler()),                               # 步驟 1: 標準化
    ('poly', PolynomialFeatures(degree=2, include_bias=False)), # 步驟 2: 多項式擴展
    ('regressor', LinearRegression())                           # 步驟 3: 線性回歸
])

# 訓練模型
pipeline.fit(X_train, y_train)

# 預測
y_pred = pipeline.predict(X_test)
```

### 4.3 為什麼需要標準化？

多項式回歸中，高次項的數值範圍會急劇增大：

**範例**：假設 $x \in [1, 10]$
- $x$ ：範圍 $[1, 10]$
- $x^2$ ：範圍 $[1, 100]$
- $x^3$ ：範圍 $[1, 1000]$

**問題**：
1. **數值不穩定**：高次項主導回歸，低次項被忽略
2. **矩陣條件數大**： $\mathbf{X}^T \mathbf{X}$ 接近奇異，求逆困難
3. **優化困難**：梯度下降演算法收斂慢

**解決方案**：
- 在多項式擴展**之前**進行標準化，將原始特徵縮放到相同尺度（平均值 0，標準差 1）
- 若搭配 **Ridge / Lasso 正則化**，建議在多項式展開**之後**再進行一次標準化，確保各階次項（如 $z, z^2, \dots, z^d$ ）在相同變異數尺度下承受公平的正則化懲罰

---

## 5. 選擇最佳多項式次數

### 5.1 偏差-變異權衡 (Bias-Variance Tradeoff)

多項式次數 $d$ 的選擇涉及**偏差 (Bias)** 與**變異 (Variance)** 的權衡：

| 多項式次數 | 模型複雜度 | 偏差 | 變異 | 風險 |
|-----------|-----------|------|------|------|
| **低** (如 $d=1$ ) | 低（欠擬合） | 高 | 低 | 無法捕捉真實關係 |
| **中** (如 $d=2,3$ ) | 適中 | 中 | 中 | **最佳平衡** |
| **高** (如 $d \geq 5$ ) | 高（過擬合） | 低 | 高 | 對訓練資料過度擬合 |

### 5.2 視覺化診斷

**學習曲線 (Learning Curve)**：觀察訓練誤差與驗證誤差隨訓練樣本數的變化

```python
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    pipeline, X, y, cv=5, 
    train_sizes=np.linspace(0.1, 1.0, 10)
)
```

**驗證曲線 (Validation Curve)**：觀察不同 $d$ 值下的訓練和驗證分數

```python
from sklearn.model_selection import validation_curve

param_range = [1, 2, 3, 4, 5, 6, 7, 8]
train_scores, val_scores = validation_curve(
    pipeline, X, y,
    param_name='poly__degree',
    param_range=param_range,
    cv=5
)
```

### 5.3 交叉驗證選擇

使用 **洗牌後的 $K$ 折交叉驗證**選擇最佳次數（當特徵依序排列時，務必設定 `shuffle=True` 以避免首尾折變成純外推測試）：

```python
from sklearn.model_selection import KFold, cross_val_score

kf = KFold(n_splits=5, shuffle=True, random_state=42)
degrees = range(1, 8)
cv_rmse = []

for d in degrees:
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('regressor', LinearRegression())
    ])
    
    scores = -cross_val_score(pipeline, X, y, cv=kf, scoring='neg_root_mean_squared_error')
    cv_rmse.append(scores.mean())

best_degree = degrees[np.argmin(cv_rmse)]
print(f"最佳多項式次數: {best_degree}")
```

### 5.4 實務建議

1. **起始點**：從 $d=2$ 開始嘗試
2. **範圍**：通常 $d \in [1, 5]$ 即可，很少超過 10
3. **資料量**：資料越多，可嘗試越高的次數
4. **領域知識**：結合物理/化學原理選擇合適的次數
5. **正則化**：高次多項式應搭配 Ridge 或 Lasso 正則化

---

## 6. 多項式回歸在化工領域的應用

### 6.1 典型應用場景

#### 6.1.1 反應動力學建模
- **場景**：描述反應速率與溫度、濃度的關係
- **範例**：近似 Arrhenius 方程或複雜反應機理
- **多項式次數**：通常 2-3 次即可

#### 6.1.2 吸附等溫線擬合
- **場景**：固體吸附劑的吸附量與濃度/壓力關係
- **範例**：Freundlich、Langmuir 等溫式的多項式近似
- **多項式次數**：2-4 次

#### 6.1.3 物性關聯
- **場景**：物理化學性質與溫度、壓力的關係
- **範例**：黏度-溫度曲線、密度-溫度曲線、蒸氣壓曲線
- **多項式次數**：2-3 次

#### 6.1.4 製程優化
- **場景**：產率/品質與操作變數的關係（響應曲面）
- **範例**：催化反應產率優化、結晶粒徑控制
- **多項式次數**：2 次（二階響應曲面）

#### 6.1.5 熱力學性質估算
- **場景**：熱容、焓、熵與溫度的關係
- **範例**：Shomate 方程（多項式形式）
- **多項式次數**：2-4 次

### 6.2 化工案例：反應器溫度對產率的影響

**背景**：某催化反應的產率與反應溫度呈現拋物線關係（有最佳溫度點）。

**實驗資料**：
- 溫度範圍：150–250 °C（等間距 20 個實驗點）
- 產率範圍：76.68–93.46 %
- 真實關係模型（最佳溫度 200 °C、理論最大產率 92 %，加入標準差 2 % 的高斯測量雜訊）：

$$
y = -0.005 (T - 200)^2 + 92 + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 2^2)
$$

**物理機制**：
- 低溫：反應速率慢，產率低
- 最佳溫度：反應速率與選擇性平衡，產率最高
- 高溫：副反應增加，產率下降

**模型選擇**：多項式回歸（比較不同次數）

#### 6.2.1 原始資料視覺化

![Raw Data](outputs/P3_Unit11_Polynomial_Regression/figs/01_raw_data.png)

**圖 6.1**：催化反應實驗資料。藍點為測量值，紅色虛線為真實關係（拋物線）。可明顯看出溫度與產率之間的非線性關係，存在最佳溫度點。

---

## 7. 完整程式碼實作

本節展示完整的多項式回歸實作流程，包含資料生成、模型訓練、評估、交叉驗證、殘差診斷與正則化比較。所有程式碼與輸出均可於配套的 Jupyter Notebook（`Unit11_Polynomial_Regression.ipynb`）中完整重現。

### 7.1 實作結果 A：模型訓練與評估

我們訓練了 5 個不同次數的多項式回歸模型（ $d = 1$ 到 $5$ ），並在訓練集和測試集上評估模型效能。

**資料分割**：
- 訓練集：14 個樣本 (70%)
- 測試集：6 個樣本 (30%)

**評估結果**：

| Degree | Train $R^2$ | Test $R^2$ | Train RMSE (%) | Test RMSE (%) | Train MAE (%) | Test MAE (%) |
|--------|-------------|------------|----------------|---------------|---------------|--------------|
| 1 | 0.3705 | **-2.8343** | 3.8275 | 7.1137 | 3.2912 | 5.0627 |
| **2** | **0.9172** | **0.6446** | **1.3879** | **2.1657** | **1.1814** | **1.9907** |
| 3 | 0.9366 | 0.6278 | 1.2147 | 2.2163 | 0.9920 | 2.0353 |
| 4 | 0.9366 | 0.6181 | 1.2143 | 2.2450 | 0.9858 | 2.0541 |
| 5 | 0.9471 | **-0.2084** | 1.1094 | 3.9935 | 0.8462 | 3.4706 |

**觀察發現**：
1. **Degree 1 (線性)**：嚴重欠擬合，Test $R^2 = -2.8343$ 、Test RMSE = 7.11 %，無法捕捉拋物線趨勢
2. **Degree 2 (二次)**：表現最佳，測試集達到最高的 $R^2$ （0.6446）與最低的 RMSE（2.17 %）
3. **Degree 3–4**：訓練集 $R^2$ 略升，但測試集 $R^2$ 微幅下滑（0.6278 與 0.6181），開始出現輕微過擬合
4. **Degree 5**：訓練集表現最高（Train $R^2 = 0.9471$ ），但測試集 $R^2$ 驟降至 $-0.2084$ 、RMSE 惡化至 3.99 %，顯著過擬合

#### 7.1.1 不同次數模型的視覺化比較

![Polynomial Comparison](outputs/P3_Unit11_Polynomial_Regression/figs/02_polynomial_comparison.png)

**圖 7.1**：不同次數多項式回歸的擬合效果。藍點為訓練資料，紅點為測試資料，綠色虛線為真實拋物線關係，橙色實線為模型預測曲線。

**分析**：
- **Degree 1**：直線無法捕捉拋物線形狀，擬合明顯欠佳
- **Degree 2**：成功捕捉拋物線關係，擬合曲線平順且最貼近真實關係
- **Degree 3–4**：局部擬合更貼近訓練雜訊，曲線開始出現輕微偏移
- **Degree 5**：明顯過擬合，曲線在低溫邊界（150–160 °C）劇烈上揚震盪

#### 7.1.2 模型效能比較

![Performance Comparison](outputs/P3_Unit11_Polynomial_Regression/figs/03_performance_comparison.png)

**圖 7.2**：模型效能隨多項式次數的變化。左圖為 $R^2$ 分數，右圖為 RMSE (%)。

**關鍵發現**：
- 訓練集 $R^2$ 隨次數增加而持續提升、訓練集 RMSE 單調下降（典型的過擬合特徵）
- 測試集 $R^2$ 在 $d = 2$ 時達到峰值（0.645），測試集 RMSE 降至最低點（2.17 %）
- 當 $d = 5$ 時測試集 RMSE 急劇增加至 3.99 %，泛化能力大幅惡化
- **最佳平衡點**： $d = 2$

---

### 7.2 實作結果 B：交叉驗證選擇最佳次數

由於原始溫度資料 $X$ 是依照 150 °C 至 250 °C 遞增排序的，若直接使用未洗牌的 $K$ 折交叉驗證（`shuffle=False`），第一折與最後一折將變成「純外推測試」，會導致高次多項式在邊界處嚴重發散並扭曲驗證分數。因此，此處採用 **洗牌後的 5 折交叉驗證**（`KFold(n_splits=5, shuffle=True, random_state=42)`）評估 $d = 1$ 至 $7$ 的模型效能。

此外，在總樣本數僅 20 筆（每折驗證集僅 4 筆）的小樣本情境下，單折 $R^2$ 易受樣本變異數影響，因此我們同時檢視 **CV** $R^2$ 與具明確物理單位的 **CV RMSE (%)**。

**交叉驗證結果**：

| Degree | CV $R^2$ （Mean $\pm$ 1 SD） | CV RMSE (%)（Mean $\pm$ 1 SD） |
|--------|-----------------------------|-------------------------------|
| 1 | $-5.2109 \pm 4.9718$ | $5.4006 \pm 1.8562$ |
| **2** | $\mathbf{0.1522 \pm 0.8171}$ | $\mathbf{1.7315 \pm 0.3861}$ |
| 3 | $0.1339 \pm 0.9382$ | $1.9142 \pm 0.4363$ |
| 4 | $0.0953 \pm 0.9322$ | $1.9618 \pm 0.4093$ |
| 5 | $-1.0582 \pm 2.1948$ | $2.5196 \pm 1.2389$ |
| 6 | $-0.3593 \pm 1.9192$ | $2.0110 \pm 0.3401$ |
| 7 | $-0.8982 \pm 1.9136$ | $3.0551 \pm 1.4109$ |

**結論**：
- **最佳多項式次數**： $d = 2$ （CV $R^2$ 最高與 CV RMSE 最低兩項指標完全一致）
- CV RMSE = 1.73 %，極為接近真實資料設定的測量雜訊標準差 $\sigma = 2.0$ %
- 當 $d \ge 5$ 時，CV $R^2$ 全為負值且標準差明顯擴大，顯示高次多項式在小資料集上極不穩定

#### 7.2.1 交叉驗證結果視覺化

![Cross Validation](outputs/P3_Unit11_Polynomial_Regression/figs/04_cross_validation.png)

**圖 7.3**：洗牌 5 折交叉驗證結果。左圖為 CV $R^2$ 分數（含 $\pm 1\sigma$ 誤差條），右圖為 CV RMSE (%)。紅色虛線標示最佳次數（ $d = 2$ ）。

**分析**：
- **左圖（CV $R^2$ ）**：在 $d = 2$ 達到最高值，於 $d = 2$ – $4$ 維持正值，超過 $d = 5$ 後轉負且波動加劇
- **右圖（CV RMSE）**：呈現清晰的 U 形曲線， $d = 1$ 因欠擬合高達 5.40 %， $d = 2$ 降至最低點 1.73 %，隨後隨次數上升而惡化至 3.06 %（ $d = 7$ ）

#### 7.2.2 驗證曲線分析

![Validation Curve](outputs/P3_Unit11_Polynomial_Regression/figs/05_validation_curve.png)

**圖 7.4**：多項式回歸驗證曲線（ $d = 1$ 至 $7$ ）。左圖為 $R^2$ 分數，右圖為 RMSE (%)；藍線為訓練分數，紅線為交叉驗證分數，陰影區域為 $\pm 1\sigma$ 範圍，綠色虛線標示最佳次數（ $d = 2$ ）。

**偏差-變異權衡**：
- **欠擬合區（ $d = 1$ ）**：訓練誤差與驗證誤差同時偏高（Train RMSE = 4.30 %、CV RMSE = 5.40 %），模型偏差 (Bias) 過大
- **最佳複雜度（ $d = 2$ ）**：驗證 RMSE 降至谷底（1.73 %），且訓練誤差（1.44 %）與驗證誤差間隙最小，達成最佳偏差-變異平衡
- **過擬合區（ $d \ge 3$ ）**：訓練 RMSE 隨次數單調下降（至 $d = 7$ 降至 1.14 %），但驗證 RMSE 反轉上升至 3.06 % 且不確定度帶明顯加寬，呈現典型的高變異 (High Variance) 過擬合現象

---

### 7.3 實作結果 C：最終模型與預測

使用交叉驗證選出的最佳次數（ $d = 2$ ）建立最終模型，並以**全部 20 筆資料**重新訓練。

#### 7.3.1 模型係數

**1. 標準化特徵空間方程式**：

$$
\hat{y}(z) = 91.7797 - 1.1482 z - 4.7275 z^2
$$

其中標準化溫度 $z = (T - 200.00) / 30.3488$ 。

**係數詳細資訊（標準化特徵空間）**：
- 截距 (Intercept)： `91.7797`
- $z$ （一次項）： `-1.1482`
- $z^2$ （二次項）： `-4.7275`

**2. 換算為原始溫度尺度 $T$ (°C) 之多項式方程式**：

$$
\hat{y}(T) = -105.9634 + 2.0153 T - 0.005133 T^2
$$

對照真實資料生成方程式 $y(T) = -0.005 (T - 200)^2 + 92 = -108.0000 + 2.0000 T - 0.005000 T^2$ ，可見三個係數皆與真實物理參數高度吻合。

#### 7.3.2 預測特定溫度下的產率

| 溫度 (°C) | 預測產率 (%) | 真實產率 (%) | 預測誤差 (%) |
|-----------|--------------|--------------|--------------|
| 170 | 88.30 | 87.50 | +0.80 |
| 185 | 91.19 | 90.88 | +0.32 |
| 195 | 91.84 | 91.88 | -0.03 |
| 200 | 91.78 | 92.00 | -0.22 |
| 205 | 91.46 | 91.88 | -0.41 |
| 215 | 90.06 | 90.88 | -0.82 |
| 230 | 86.03 | 87.50 | -1.47 |

**觀察**：
- 在最佳操作區間（185–205 °C）內，模型預測值與真實產率之絕對誤差皆小於 0.42 %
- 溫度偏離最佳點時產率平滑下降，完整反映催化反應的拋物線特性

#### 7.3.3 最佳操作條件

分別透過在 150–250 °C 範圍內密集網格搜尋（500 點）與二次函數解析解 $T^* = -a_1 / (2 a_2)$ 求解，結果高度一致：

- **網格搜尋最佳溫度**：196.29 °C（預測最大產率：**91.85 %**）
- **解析解最佳溫度**：196.31 °C（預測最大產率：**91.85 %**）
- **真實理論最佳條件**：200.00 °C（理論最大產率：**92.00 %**）
- 最佳溫度估計誤差僅約 3.7 °C，最大產率誤差僅 0.15 %，在測量雜訊標準差為 2.0 % 且僅 20 筆實驗點的條件下表現非常優異。

#### 7.3.4 最終模型視覺化

![Final Model](outputs/P3_Unit11_Polynomial_Regression/figs/06_final_model.png)

**圖 7.5**：最終二次多項式回歸模型（ $d = 2$ ）。藍點為實驗資料，綠色虛線為真實關係，橙色實線為二次擬合曲線，紅色星號標示最佳操作點（196.29 °C, 91.85 %）。

**模型特點**：
- 橙色二次曲線平滑擬合實驗資料並緊密貼合綠色真實曲線
- 成功捕捉單峰拋物線特性且在 150–250 °C 範圍內無邊界震盪
- 最佳操作點非常接近真實理論最佳點（200.00 °C, 92.00 %）

---

### 7.4 實作結果 D：殘差分析

#### 7.4.1 殘差統計量與常態性檢定

| 統計量 | 數值 |
|--------|------|
| 平均值 (Mean) | 0.0000 % |
| 標準差 (Std) | 1.4738 % |
| 最大值 (Max) | 2.7268 % |
| 最小值 (Min) | -2.8642 % |
| 平均絕對誤差 (MAE) | 1.2009 % |
| 全資料 $R^2$ | 0.8977 |
| Shapiro-Wilk 常態性檢定 | $W = 0.9719$ ， $p = 0.7941$ |

**評估**：
- 殘差平均值為 0.0000 %，無系統性偏差
- 殘差標準差 1.47 %（合理接近真實雜訊 $\sigma = 2.0$ %），最大殘差在 $\pm 2.9$ % 以內，無極端離群值
- Shapiro-Wilk 檢定 $p = 0.7941 > 0.05$ ，無法拒絕殘差服從常態分佈的虛無假設

#### 7.4.2 殘差診斷圖

![Residuals Analysis](outputs/P3_Unit11_Polynomial_Regression/figs/07_residuals_analysis.png)

**圖 7.6**：二次多項式最終模型殘差診斷圖。左上：殘差 vs 預測值；右上：殘差 vs 溫度；左下：殘差直方圖；右下：Q-Q 圖。

**診斷結果**：

1. **殘差 vs 預測值**（左上）：
   - 殘差隨機散佈在 0 軸上下，無明顯曲線或漏斗形趨勢
   - ✓ 滿足線性模型與同質變異性假設

2. **殘差 vs 溫度**（右上）：
   - 殘差在整個 150–250 °C 區間內均勻分佈，無系統性殘留曲率
   - ✓ 確認二次多項式已充分捕捉溫度-產率的非線性結構

3. **殘差直方圖**（左下）：
   - 中心集中在 0 附近，分佈大致對稱
   - ✓ 符合常態雜訊特性

4. **Q-Q 圖**（右下）：
   - 所有樣本點緊密貼合 45 度紅色參考線，配合 Shapiro-Wilk $p = 0.7941$
   - ✓ 殘差滿足常態分佈假設

**結論**：最終二次模型的殘差完全符合線性回歸的基本統計假設，模型診斷通過。

---

### 7.5 實作結果 E：正則化方法比較

在第 7.1 節中，5 次多項式（ $d = 5$ ）因模型過於複雜而產生嚴重過擬合（Test $R^2 = -0.2084$ ，低溫邊界劇烈上揚）。此處以 $d = 5$ 的高次多項式為例，在多項式特徵展開後再次進行標準化（確保各階次項在相同尺度下承受懲罰），比較無正則化 (OLS)、Ridge ( $L_2$ ) 與 Lasso ( $L_1$ ) 正則化的抑制過擬合效果：

| 方法 | Train $R^2$ | Test $R^2$ | Test RMSE (%) | 非零係數個數 |
|------|-------------|------------|---------------|--------------|
| No Regularization | 0.9471 | -0.2084 | 3.99 | 5 |
| Ridge ( $\alpha = 0.1$ ) | 0.9388 | 0.7147 | 1.94 | 5 |
| **Ridge ( $\alpha = 1.0$ )** | **0.9165** | **0.7743** | **1.73** | **5** |
| Ridge ( $\alpha = 10.0$ ) | 0.8165 | 0.6100 | 2.27 | 5 |
| Lasso ( $\alpha = 0.1$ ) | 0.9227 | 0.7319 | 1.88 | 3 |
| Lasso ( $\alpha = 1.0$ ) | 0.8337 | 0.7630 | 1.77 | 3 |

#### 7.5.1 正則化效果視覺化

![Regularization Comparison](outputs/P3_Unit11_Polynomial_Regression/figs/08_regularization_comparison.png)

**圖 7.7**：5 次多項式正則化比較。左圖呈現無正則化（灰虛線）在低溫邊界劇烈震盪，而 Ridge ( $\alpha = 1.0$ ) 與 Lasso ( $\alpha = 0.1$ ) 成功將曲線撫平並貼近真實拋物線；右圖為各方法之 Test RMSE (%) 橫條比較。

**分析**：

1. **Ridge ( $\alpha = 1.0$ ) 表現最佳**：
   - Test $R^2$ 由無正則化的 $-0.2084$ 大幅提升至 `0.7743`，Test RMSE 由 3.99 % 降至 `1.73 %`
   - 有效抑制高次項震盪，同時保留平滑拋物線趨勢

2. **Lasso ( $\alpha = 0.1$ 與 $\alpha = 1.0$ ) 展現稀疏特徵選擇**：
   - Test $R^2$ 分別達到 `0.7319` 與 `0.7630`（Test RMSE 分別為 1.88 % 與 1.77 %）
   - 自動將 5 個多項式特徵中的 2 個冗餘高次項係數壓縮為精確的 0（僅保留 3 個非零係數）

3. **過強正則化（Ridge $\alpha = 10.0$ ）**：
   - 訓練與測試效能同步下滑（Train $R^2$ 降至 0.8165，Test $R^2$ 降至 0.6100、Test RMSE 升至 2.27 %），顯示懲罰強度過高會使模型轉向欠擬合

**建議**：
- 若因未知系統結構而必須使用較高次多項式，務必在**多項式展開後再次標準化**並搭配適度的 Ridge 或 Lasso 正則化
- 正則化超參數 $\alpha$ 應透過交叉驗證調整，以平衡偏差與變異

---

### 7.6 完整程式碼範例

以下為與配套 Jupyter Notebook（`Unit11_Polynomial_Regression.ipynb`）完全同步的核心實作程式碼架構，直接執行即可重現第 7.1–7.5 節之所有數值結果與圖表：

#### 7.6.1 資料生成

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    validation_curve,
)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 設定隨機種子與繪圖風格
SEED = 42
np.random.seed(SEED)
sns.set_style("whitegrid")

# 生成模擬資料：催化反應的溫度-產率關係 (150-250 °C, 20 個等間距點)
n_samples = 20
temperature = np.linspace(150, 250, n_samples)
true_yield = -0.005 * (temperature - 200) ** 2 + 92
measured_yield = true_yield + np.random.normal(0, 2, size=n_samples)

X = temperature.reshape(-1, 1)
y = measured_yield

# 資料分割（70% 訓練 / 30% 測試）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED
)
```

#### 7.6.2 模型訓練與評估

```python
# 建立不同次數的多項式回歸模型 (degree 1 到 5)
degrees = [1, 2, 3, 4, 5]
models = {}
results = []

for d in degrees:
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('regressor', LinearRegression())
    ])

    pipeline.fit(X_train, y_train)
    models[d] = pipeline

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    results.append({
        'Degree': d,
        'Train_R2': r2_score(y_train, y_pred_train),
        'Test_R2': r2_score(y_test, y_pred_test),
        'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'Train_MAE': mean_absolute_error(y_train, y_pred_train),
        'Test_MAE': mean_absolute_error(y_test, y_pred_test),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
```

#### 7.6.3 視覺化不同次數的模型

```python
X_plot = np.linspace(150, 250, 200).reshape(-1, 1)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, d in enumerate(degrees):
    ax = axes[idx]
    y_plot = models[d].predict(X_plot)

    ax.scatter(X_train, y_train, color='blue', alpha=0.6, s=80,
               edgecolors='black', label='Training Data')
    ax.scatter(X_test, y_test, color='red', alpha=0.6, s=80,
               edgecolors='black', label='Test Data')
    ax.plot(X_plot, -0.005 * (X_plot.flatten() - 200) ** 2 + 92,
            'g--', linewidth=1.5, alpha=0.6, label='True Relationship')
    ax.plot(X_plot, y_plot, color='orange', linewidth=3,
            label=f'Polynomial Fit (d={d})')

    test_r2 = results_df.loc[results_df['Degree'] == d, 'Test_R2'].values[0]
    test_rmse = results_df.loc[results_df['Degree'] == d, 'Test_RMSE'].values[0]
    ax.set_title(f'Degree {d}\nTest R² = {test_r2:.3f}, RMSE = {test_rmse:.2f}%')
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Yield (%)')
    ax.legend(loc='best', fontsize=9)
    ax.set_ylim([75, 95])
    ax.grid(True, alpha=0.3)

fig.delaxes(axes[-1])
plt.tight_layout()
plt.show()
```

#### 7.6.4 交叉驗證選擇最佳次數

```python
# 使用洗牌後的 5 折交叉驗證，避免依溫度排序造成純外推測試
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = []

for d in range(1, 8):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('regressor', LinearRegression())
    ])

    scores_r2 = cross_val_score(pipeline, X, y, cv=kf, scoring='r2')
    scores_rmse = -cross_val_score(
        pipeline, X, y, cv=kf, scoring='neg_root_mean_squared_error'
    )
    cv_results.append({
        'Degree': d,
        'CV_R2_Mean': scores_r2.mean(),
        'CV_R2_Std': scores_r2.std(),
        'CV_RMSE_Mean': scores_rmse.mean(),
        'CV_RMSE_Std': scores_rmse.std(),
    })

cv_df = pd.DataFrame(cv_results)
print(cv_df.to_string(index=False))

best_degree = int(cv_df.loc[cv_df['CV_RMSE_Mean'].idxmin(), 'Degree'])
print(f"\n最佳多項式次數: Degree {best_degree}")
```

#### 7.6.5 繪製驗證曲線

```python
param_range = np.arange(1, 8)
base_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(include_bias=False)),
    ('regressor', LinearRegression())
])

train_rmse, test_rmse = validation_curve(
    base_pipe, X, y,
    param_name='poly__degree',
    param_range=param_range,
    cv=kf,
    scoring='neg_root_mean_squared_error'
)
train_rmse, test_rmse = -train_rmse, -test_rmse

plt.figure(figsize=(10, 6))
plt.plot(param_range, train_rmse.mean(axis=1), label='Training RMSE',
         color='blue', marker='o')
plt.fill_between(param_range,
                 train_rmse.mean(axis=1) - train_rmse.std(axis=1),
                 train_rmse.mean(axis=1) + train_rmse.std(axis=1),
                 alpha=0.2, color='blue')
plt.plot(param_range, test_rmse.mean(axis=1), label='Cross-Validation RMSE',
         color='red', marker='s')
plt.fill_between(param_range,
                 test_rmse.mean(axis=1) - test_rmse.std(axis=1),
                 test_rmse.mean(axis=1) + test_rmse.std(axis=1),
                 alpha=0.2, color='red')
plt.axvline(x=best_degree, color='green', linestyle='--',
            label=f'Best Degree = {best_degree}')
plt.xlabel('Polynomial Degree')
plt.ylabel('RMSE (%)')
plt.title('Validation Curve: RMSE')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.show()
```

#### 7.6.6 最終模型與預測

```python
# 使用最佳次數 (Degree 2) 建立最終模型並以全部資料訓練
final_model = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=best_degree, include_bias=False)),
    ('regressor', LinearRegression())
])
final_model.fit(X, y)

# 換算回原始溫度尺度 T (°C) 的係數
scaler = final_model.named_steps['scaler']
mu, sigma = scaler.mean_[0], scaler.scale_[0]
b0 = final_model.named_steps['regressor'].intercept_
b1, b2 = final_model.named_steps['regressor'].coef_
a2 = b2 / (sigma ** 2)
a1 = b1 / sigma - 2 * b2 * mu / (sigma ** 2)
a0 = b0 - b1 * mu / sigma + b2 * (mu ** 2) / (sigma ** 2)
print(f"擬合方程式: y_hat(T) = {a0:.4f} + ({a1:.4f})*T + ({a2:.6f})*T^2")

# 尋找最佳操作溫度（網格搜尋與二次解析解）
T_range = np.linspace(150, 250, 500).reshape(-1, 1)
Y_pred = final_model.predict(T_range)
optimal_idx = np.argmax(Y_pred)
optimal_temp = T_range[optimal_idx][0]
optimal_yield = Y_pred[optimal_idx]
analytical_temp = -a1 / (2 * a2)

print(f"網格搜尋最佳溫度: {optimal_temp:.2f} °C, 預測最大產率: {optimal_yield:.2f} %")
print(f"解析解最佳溫度:   {analytical_temp:.2f} °C")
```

#### 7.6.7 殘差分析

```python
y_pred_all = final_model.predict(X)
residuals = y - y_pred_all
shapiro_stat, shapiro_p = stats.shapiro(residuals)

print(f"殘差平均值: {0.0 if abs(residuals.mean()) < 1e-12 else residuals.mean():.4f} %")
print(f"殘差標準差: {residuals.std():.4f} %")
print(f"平均絕對誤差 (MAE): {np.abs(residuals).mean():.4f} %")
print(f"Shapiro-Wilk 檢定: W = {shapiro_stat:.4f}, p = {shapiro_p:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes[0, 0].scatter(y_pred_all, residuals, alpha=0.6, s=100, edgecolors='black')
axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 0].set_xlabel('Predicted Yield (%)')
axes[0, 0].set_ylabel('Residuals (%)')
axes[0, 0].set_title('Residuals vs Predicted Values')

axes[0, 1].scatter(X.flatten(), residuals, alpha=0.6, s=100, edgecolors='black')
axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Temperature (°C)')
axes[0, 1].set_ylabel('Residuals (%)')
axes[0, 1].set_title('Residuals vs Temperature')

axes[1, 0].hist(residuals, bins=10, edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Residuals (%)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Histogram of Residuals')

stats.probplot(residuals, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot')

plt.tight_layout()
plt.show()
```

#### 7.6.8 正則化方法比較

```python
# 以嚴重過擬合的 Degree 5 多項式示範正則化效果（展開後再標準化）
test_degree = 5
regularization_methods = {
    'No Regularization': LinearRegression(),
    'Ridge (α=0.1)': Ridge(alpha=0.1),
    'Ridge (α=1.0)': Ridge(alpha=1.0),
    'Ridge (α=10.0)': Ridge(alpha=10.0),
    'Lasso (α=0.1)': Lasso(alpha=0.1, max_iter=10000),
    'Lasso (α=1.0)': Lasso(alpha=1.0, max_iter=10000),
}

reg_results = []
for name, regressor in regularization_methods.items():
    pipeline = Pipeline([
        ('scaler_in', StandardScaler()),
        ('poly', PolynomialFeatures(degree=test_degree, include_bias=False)),
        ('scaler_poly', StandardScaler()),
        ('regressor', regressor)
    ])

    pipeline.fit(X_train, y_train)
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    n_nonzero = int(np.sum(np.abs(pipeline.named_steps['regressor'].coef_) > 1e-4))

    reg_results.append({
        'Method': name,
        'Train_R2': r2_score(y_train, y_pred_train),
        'Test_R2': r2_score(y_test, y_pred_test),
        'Test_RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'NonZero_Coefs': n_nonzero,
    })

reg_df = pd.DataFrame(reg_results)
print(reg_df.to_string(index=False))
```

---

## 8. 模型診斷與改進

在完成基本模型訓練後，進一步的診斷與改進步驟包括：

### 8.1 殘差分析要點

**診斷項目**：
1. **殘差隨機性**：殘差應隨機分佈，無明顯模式
2. **同質變異性**：殘差變異應在預測值範圍內保持一致
3. **常態性**：殘差應近似常態分佈（Q-Q 圖與 Shapiro-Wilk 檢定）
4. **獨立性**：殘差之間應無相關性

**實作結果總結**（參見 7.4 節）：
- 殘差平均值為 0.0000 %（無系統性偏差），標準差為 1.47 %
- 殘差對預測值與溫度皆均勻散佈（滿足同質變異性）
- Q-Q 圖緊貼參考線且 Shapiro-Wilk 檢定 $p = 0.7941 > 0.05$ （符合常態分佈）
- 二次模型之統計假設完全成立

### 8.2 正則化改進策略

**為何使用正則化**：
- 防止高次多項式過擬合與邊界震盪
- 縮減高次項係數幅度，降低模型變異
- 提升未見資料的泛化能力

**正則化方法選擇（ $L_1$ vs $L_2$ ）**：
- **Ridge ( $L_2$ )**：均勻壓縮所有特徵係數，適合所有高次項皆具貢獻的情境
- **Lasso ( $L_1$ )**：可將冗餘高次項係數壓縮為 0，兼具特徵選擇與稀疏建模能力

**實作結果總結**（參見 7.5 節， $d = 5$ ）：
- **Ridge** ( $\alpha = 1.0$ ) 獲得最佳測試效能（Test $R^2 = 0.7743$ ，Test RMSE = 1.73 %），將原本嚴重過擬合的 5 次模型（Test $R^2 = -0.2084$ ）大幅拉回平滑曲線
- **Lasso** ( $\alpha = 0.1$ 與 $\alpha = 1.0$ ) 自動將冗餘項歸零（僅保留 3 個非零係數），Test $R^2$ 達 0.7319–0.7630
- 過強正則化（Ridge $\alpha = 10.0$ ）會使模型效能下降（Train $R^2 = 0.8165$ 、Test $R^2 = 0.6100$ ），轉向欠擬合

---

## 9. 優勢與限制

### 9.1 優勢

1. **捕捉非線性關係**：
   - 可擬合曲線、拋物線等非線性模式
   - 適合物理/化學系統的近似建模

2. **保持線性模型優點**：
   - 模型可解釋性較好
   - 訓練速度快
   - 理論基礎完善

3. **實作簡單**：
   - sklearn 提供完整工具鏈
   - 可與 Pipeline、正則化無縫整合

4. **靈活性高**：
   - 可自由選擇多項式次數
   - 可控制是否包含交互項

### 9.2 限制

1. **外推能力差**：
   - 在訓練資料範圍外預測不可靠
   - 高次多項式在邊界處震盪劇烈

2. **維度爆炸**：
   - 特徵數量隨次數呈指數增長
   - 高維情況下計算成本高

3. **過擬合風險**：
   - 高次多項式容易過擬合訓練資料
   - 需謹慎選擇次數並使用正則化

4. **數值不穩定**：
   - 高次項數值範圍極大
   - 必須進行特徵縮放

5. **不適合複雜模式**：
   - 對於高度非線性、不連續的關係表現不佳
   - 此時應考慮決策樹、隨機森林等方法

### 9.3 改進策略

1. **使用正則化**：搭配 Ridge 或 Lasso 防止過擬合
2. **特徵選擇**：僅保留重要的交互項
3. **分段多項式**：使用樣條回歸 (Spline Regression)
4. **貝氏方法**：使用貝氏線性回歸獲得不確定性估計
5. **集成方法**：結合多個不同次數的模型

---

## 10. 實務建議

### 10.1 選擇多項式次數的經驗法則

| 資料特徵 | 建議次數 |
|---------|---------|
| 平滑曲線，單一峰值/谷值 | $d = 2$ |
| 曲線有 2-3 個轉折點 | $d = 3$ |
| 複雜曲線，多個轉折 | $d = 4 \sim 5$ |
| 訓練樣本 < 20 | $d \leq 2$ |
| 訓練樣本 20-100 | $d \leq 3$ |
| 訓練樣本 > 100 | $d \leq 5$ |

### 10.2 化工應用檢查清單

- [ ] **物理合理性**：預測結果符合物理/化學原理
- [ ] **外推檢查**：避免在訓練範圍外進行預測
- [ ] **殘差分析**：確認殘差符合假設（常態、獨立、同質）
- [ ] **交叉驗證**：使用 CV 評估泛化能力
- [ ] **正則化**：高次多項式搭配 Ridge/Lasso
- [ ] **特徵縮放**：必須標準化原始特徵
- [ ] **模型簡化**：優先選擇較低次數（奧卡姆剃刀）

### 10.3 常見錯誤

❌ **錯誤 1**：未進行特徵標準化
```python
# 錯誤示範
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)
model = LinearRegression().fit(X_poly, y)  # 數值不穩定！
```

✅ **正確做法**：
```python
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # 先標準化
    ('poly', PolynomialFeatures(degree=3)),
    ('regressor', LinearRegression())
])
pipeline.fit(X, y)
```

❌ **錯誤 2**：盲目使用高次多項式
```python
# 錯誤示範：使用 10 次多項式但只有 15 個樣本
poly = PolynomialFeatures(degree=10)  # 過擬合！
```

✅ **正確做法**：使用交叉驗證選擇次數

❌ **錯誤 3**：對已排序資料進行未洗牌的交叉驗證
```python
# 錯誤示範：X 依溫度遞增排序，直接 cv=5 (shuffle=False) 會導致首尾折純外推！
scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2')
```

✅ **正確做法**：使用 `KFold(n_splits=5, shuffle=True, random_state=42)` 隨機分折

❌ **錯誤 4**：在訓練範圍外預測
```python
# 訓練範圍：X in [150, 250]
# 預測：X = 350  # 外推結果不可靠！
```

---

## 11. 總結

多項式回歸是線性回歸的自然延伸，透過特徵工程引入非線性能力。本教材通過化工催化反應的溫度-產率關係案例，完整展示了多項式回歸的理論與實踐。

### 11.1 核心概念回顧

**理論基礎**：
- 透過多項式特徵擴展將非線性問題轉化為線性問題
- 本質上仍是線性模型，可使用最小平方法 (OLS) 求解
- 需在模型複雜度與泛化能力間權衡（偏差-變異權衡）

**數學模型**（以本案例之二次多項式為例）：

$$
y = \beta_0 + \beta_1 x + \beta_2 x^2 + \epsilon
$$

### 11.2 實作結果總結

本教材案例（催化反應溫度-產率建模）的關鍵發現：

**資料規模**：
- 總樣本數：20（訓練集 14，測試集 6）
- 溫度範圍：150–250 °C
- 產率範圍：76.68–93.46 %

**模型選擇**：
- **最佳多項式次數**： $d = 2$ （通過洗牌 5 折交叉驗證，CV $R^2$ 與 CV RMSE 一致選出）
- CV $R^2 = 0.1522$ （最高）、CV RMSE = 1.73 %（最低，接近真實雜訊 $\sigma = 2.0$ %）
- 測試集表現最佳（Test $R^2 = 0.6446$ 、Test RMSE = 2.17 %）
- 當 $d = 5$ 時明顯過擬合（Test $R^2 = -0.2084$ ，低溫邊界劇烈震盪）

**最佳操作條件**：
- **最佳溫度**：196.29 °C（二次解析解 196.31 °C）
- **預測最大產率**：91.85 %
- 換算回原始溫度尺度之擬合方程式 $\hat{y}(T) = -105.9634 + 2.0153 T - 0.005133 T^2$ 與真實關係 $y(T) = -108.0 + 2.0 T - 0.005 T^2$ 高度吻合

**模型診斷**：
- 殘差平均值 = 0.0000 %（無系統性偏差）
- 殘差標準差 = 1.47 %、全資料 $R^2 = 0.8977$
- Q-Q 圖緊貼參考線且 Shapiro-Wilk 常態性檢定 $p = 0.7941 > 0.05$
- 殘差隨機分佈，滿足線性回歸所有基本假設

**正則化改進（ $d = 5$ ）**：
- **Ridge** ( $\alpha = 1.0$ ) 表現最佳：Test $R^2 = 0.7743$ 、Test RMSE = 1.73 %
- **Lasso** ( $\alpha = 1.0$ ) 次之：Test $R^2 = 0.7630$ 、Test RMSE = 1.77 %，並自動將冗餘高次項係數歸零（僅保留 3 個非零係數）
- 無正則化 5 次多項式嚴重過擬合：Test $R^2 = -0.2084$ 、Test RMSE = 3.99 %
- 過強正則化（Ridge $\alpha = 10.0$ ）使效能下降（Test $R^2 = 0.6100$ ），轉向欠擬合

### 11.3 關鍵實踐原則

**必須遵守的原則**：
1. **特徵標準化**：避免高次項數值爆炸；搭配正則化時於展開後再次標準化
2. **隨機交叉驗證**：對排序資料務必開啟 `shuffle=True`，避免外推扭曲驗證分數
3. **正則化**：高次多項式應搭配適度 Ridge 或 Lasso
4. **殘差診斷**：結合視覺化與 Shapiro-Wilk 等統計檢定確認假設成立
5. **範圍限制**：避免在訓練資料範圍外進行外推預測

**化工應用建議**：
- 適合擬合平滑的曲線關係（溫度-轉化率、壓力-選擇性等）
- 可用於反應曲面建模和製程優化
- 結合領域知識選擇合適的模型複雜度
- 驗證預測結果的物理合理性

### 11.4 方法比較

| 模型 | 優勢 | 劣勢 | 適用場景 |
|------|------|------|----------|
| **線性回歸** | 簡單、可解釋性強 | 無法捕捉非線性 | 線性關係 |
| **多項式回歸** | 捕捉平滑曲線 | 高次過擬合、外推不穩 | 單變數/低維平滑曲線擬合 |
| **樣條回歸** | 分段平滑、靈活 | 需選擇節點 | 複雜曲線 |
| **決策樹** | 非參數、可處理交互作用 | 不平滑、易過擬合 | 非連續關係 |
| **隨機森林** | 高準確度、穩健 | 黑箱、計算成本較高 | 複雜非線性 |

### 11.5 進階學習方向

**相關技術**：
- **樣條回歸 (Spline Regression)**：分段多項式，更靈活
- **廣義加性模型 (GAM)**：可結合多種平滑方法
- **核方法 (Kernel Methods)**：無限維特徵空間
- **高斯過程回歸 (GPR)**：提供不確定性量化

**推薦資源**：
- Scikit-learn 官方文件：Polynomial Regression
- 《Introduction to Statistical Learning》第 7 章
- 《The Elements of Statistical Learning》第 5 章

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit11 Polynomial Regression 多項式回歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---

