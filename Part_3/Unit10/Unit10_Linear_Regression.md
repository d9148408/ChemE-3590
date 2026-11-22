# Unit10 線性回歸 | Linear Regression

> **最後更新**：2026-11-23 | 整合實作案例執行結果與完整內容校訂

---

## 學習目標

本節課將深入學習**線性回歸 (Linear Regression)** 模型，這是機器學習中最基礎也最重要的回歸方法。透過本節課，您將能夠：

- 理解線性回歸的數學原理與最小二乘法 (OLS)
- 掌握 sklearn 中 `LinearRegression` 的使用方法
- 學習線性回歸的假設條件與診斷方法
- 應用線性回歸解決化工領域的實際問題（**含完整實作案例**）
- 理解模型的優勢與限制

---

## 1. 線性回歸基本概念

### 1.1 什麼是線性回歸？

**線性回歸 (Linear Regression)** 是一種統計學習方法，用於建立**自變數 (Independent Variables)** 與**因變數 (Dependent Variable)** 之間的線性關係模型。

對於具有 $n$ 個特徵的資料集，線性回歸模型可表示為：

$$
y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_n x_n + \epsilon
$$

對於 $m$ 筆觀測樣本，可以矩陣形式表示：

$$
\mathbf{y} = \mathbf{X} \boldsymbol{\beta} + \boldsymbol{\epsilon}
$$

其中：
- $y$ ：因變數（目標變數、響應變數），矩陣形式中 $\mathbf{y} \in \mathbb{R}^{m}$
- $x_1, x_2, \ldots, x_n$ ：自變數（特徵、預測變數）；設計矩陣 $\mathbf{X} \in \mathbb{R}^{m \times (n+1)}$ 的第一行全為 $1$ （對應截距項），其餘 $n$ 行為特徵值
- $\beta_0$ ：截距項 (Intercept)
- $\beta_1, \beta_2, \ldots, \beta_n$ ：回歸係數 (Regression Coefficients)，參數向量 $\boldsymbol{\beta} = [\beta_0, \beta_1, \ldots, \beta_n]^T \in \mathbb{R}^{n+1}$
- $\epsilon$ ：誤差項 (Error Term)，假設各樣本誤差獨立同分佈 (i.i.d.) 且服從常態分佈 $N(0, \sigma^2)$ ，誤差向量 $\boldsymbol{\epsilon} \in \mathbb{R}^{m}$

### 1.2 模型的目標

線性回歸的目標是找到一組最佳的回歸係數 $\boldsymbol{\beta} = [\beta_0, \beta_1, \ldots, \beta_n]^T$ ，使得模型的預測值 $\hat{y}$ 與實際值 $y$ 之間的誤差最小。

---

## 2. 最小二乘法 (Ordinary Least Squares, OLS)

### 2.1 損失函數

線性回歸使用**殘差平方和 (Residual Sum of Squares, RSS)** 作為損失函數：

$$
\mathrm{RSS}(\boldsymbol{\beta}) = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{m} \left( y_i - \sum_{j=0}^{n} \beta_j x_{ij} \right)^2
$$

其中 $m$ 是訓練樣本數， $x_{i0} = 1$ （對應截距項）。

以矩陣形式表示：

$$
\mathrm{RSS}(\boldsymbol{\beta}) = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
$$

### 2.2 解析解 (Closed-form Solution)

最小二乘法的目標是找到使 RSS 最小的 $\boldsymbol{\beta}$ ：

$$
\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \mathrm{RSS}(\boldsymbol{\beta})
$$

將 RSS 對 $\boldsymbol{\beta}$ 求偏導並令其為零向量：

$$
\frac{\partial \mathrm{RSS}}{\partial \boldsymbol{\beta}} = -2 \mathbf{X}^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{0}
$$

解得：

$$
\mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}
$$

這組線性聯立方程稱為**正規方程 (Normal Equation)**。當 $\mathbf{X}^T \mathbf{X}$ 可逆（即設計矩陣 $\mathbf{X}$ 為滿行秩、特徵間無完全多重共線性且 $m \ge n + 1$ ）時，唯一最佳解析解為：

$$
\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}
$$

> **數值計算備註**：直接計算 $(\mathbf{X}^T \mathbf{X})^{-1}$ 在特徵高度相關時容易因條件數過大而產生數值不穩定。實務上（包括 `scikit-learn` 底層呼叫的 `scipy.linalg.lstsq` ）通常採用**奇異值分解 (SVD)** 求解最小平方問題，即使面對接近奇異的矩陣也能保持良好的數值精度。

### 2.3 幾何解釋

從幾何角度來看，線性回歸是將目標向量 $\mathbf{y}$ 投影到由設計矩陣 $\mathbf{X}$ 的**行向量 (Column Vectors)** 所張成的**行空間 (Column Space)** $\mathrm{Col}(\mathbf{X})$ 上。預測值 $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$ 是 $\mathbf{y}$ 在該子空間上的正交投影，而殘差向量 $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ 與行空間中的所有行向量正交（即 $\mathbf{X}^T (\mathbf{y} - \hat{\mathbf{y}}) = \mathbf{0}$ ）。

---

## 3. 線性回歸的基本假設

使用線性回歸時，應確保資料滿足以下假設：

### 3.1 線性關係 (Linearity)

**假設**：因變數與自變數之間存在線性關係。

**檢驗方法**：
- 殘差圖 (Residual Plot)：殘差 vs 預測值，應呈現隨機分佈
- 散佈圖矩陣：觀察各特徵與目標變數的關係

### 3.2 獨立性 (Independence)

**假設**：觀測值之間互相獨立，誤差項（殘差）無自相關。

**檢驗方法**：
- Durbin-Watson 檢定（統計量接近 $2$ 表示無明顯一階自相關）
- 殘差的自相關函數圖 (ACF)

### 3.3 同質變異性 (Homoscedasticity)

**假設**：誤差項（殘差）的變異數為常數，不隨自變數或預測值大小而變化。

**檢驗方法**：
- 殘差圖：殘差 vs 預測值，變異寬度應均勻分佈（無漏斗形擴散或收縮）
- Breusch-Pagan 檢定
- White 檢定

### 3.4 常態性 (Normality)

**假設**：誤差項服從常態分佈 $N(0, \sigma^2)$ （注意：此假設針對的是誤差項／殘差，而非目標變數 $y$ 本身的邊際分佈）。

**檢驗方法**：
- Q-Q 圖 (Quantile-Quantile Plot)
- 殘差直方圖
- Shapiro-Wilk 檢定
- Kolmogorov-Smirnov 檢定

### 3.5 無多重共線性 (No Multicollinearity)

**假設**：自變數之間不存在高度線性相關。

**檢驗方法**：
- 相關係數矩陣
- 變異數膨脹因子 (Variance Inflation Factor, VIF)

**VIF 計算公式**：

$$
\mathrm{VIF}_j = \frac{1}{1 - R_j^2}
$$

其中 $R_j^2$ 是將第 $j$ 個特徵對其他所有特徵進行線性回歸的決定係數。

**判斷標準**：
- $\mathrm{VIF} < 5$ ：無明顯多重共線性問題
- $5 \le \mathrm{VIF} < 10$ ：中度多重共線性，需留意係數穩定性
- $\mathrm{VIF} \ge 10$ ：嚴重多重共線性，建議處理（如移除共線特徵、PCA 或改用 Ridge 回歸）

---

## 4. sklearn 中的 LinearRegression

### 4.1 模型類別與參數

**類別**：`sklearn.linear_model.LinearRegression`

**主要參數**：

```python
LinearRegression(
    fit_intercept=True,     # 是否計算截距項
    copy_X=True,            # 是否複製 X (避免修改原始資料)
    n_jobs=None,            # 並行計算的工作數 (-1 表示使用所有處理器)
    positive=False          # 是否強制係數為非負值 (適用於特定物理約束場景)
)
```

> **版本提示**：在較新版本的 scikit-learn（1.6+）中另提供 `tol=1e-6` 參數，用於設定非負最小平方求解器的收斂容忍度。

**參數說明**：

1. **`fit_intercept`** (bool, 預設 `True`)：
   - `True`：模型包含截距項 $\beta_0$
   - `False`：強制回歸線通過原點（截距設為 $0$ ）

2. **`copy_X`** (bool, 預設 `True`)：
   - `True`：複製輸入資料，避免修改原始資料
   - `False`：直接在原資料上操作（節省記憶體，但可能覆寫原始資料）

3. **`n_jobs`** (int, 預設 `None`)：
   - `None` 或 `1`：單執行緒
   - `-1`：使用所有可用的處理器（主要在多目標回歸 `n_targets > 1` 或大型稀疏矩陣時發揮加速效果）
   - 其他正整數：指定執行緒數量

4. **`positive`** (bool, 預設 `False`)：
   - `True`：強制所有回歸係數為非負值（ $\beta_j \ge 0$ ）
   - `False`：係數可為任意實數

### 4.2 主要方法

#### 4.2.1 模型訓練

```python
model.fit(X, y)
```

**參數**：
- `X`：特徵矩陣，形狀 `(n_samples, n_features)`
- `y`：目標向量，形狀 `(n_samples,)` 或 `(n_samples, n_targets)`

**回傳值**：
- 訓練後的模型物件（支援鏈式呼叫）

#### 4.2.2 模型預測

```python
y_pred = model.predict(X)
```

**參數**：
- `X`：特徵矩陣，形狀 `(n_samples, n_features)`

**回傳值**：
- `y_pred`：預測值，形狀 `(n_samples,)` 或 `(n_samples, n_targets)`

#### 4.2.3 模型評分

```python
score = model.score(X, y)
```

**參數**：
- `X`：特徵矩陣
- `y`：真實目標值

**回傳值**：
- 決定係數 $R^2$ （範圍： $(-\infty, 1]$ ， $R^2 = 1$ 表示完美預測；在測試集或無截距模型上可能小於 $0$ ）

### 4.3 模型屬性

訓練完成後，可透過以下屬性取得模型參數：

```python
model.coef_             # 回歸係數 (不含截距)，形狀 (n_features,) 或 (n_targets, n_features)
model.intercept_        # 截距項
model.n_features_in_    # 訓練時使用的特徵數量
model.feature_names_in_ # 特徵名稱 (若輸入為 pandas DataFrame)
```

**範例**：

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print(f"回歸係數: {model.coef_}")
print(f"截距項: {model.intercept_}")
print(f"R² score: {model.score(X_test, y_test):.3f}")
```

---

## 5. 模型評估指標

### 5.1 決定係數 (R-squared, $R^2$ )

**定義**：

$$
R^2 = 1 - \frac{\mathrm{SS}_{\mathrm{res}}}{\mathrm{SS}_{\mathrm{tot}}} = 1 - \frac{\sum_{i=1}^{m} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{m} (y_i - \bar{y})^2}
$$

其中：
- $\mathrm{SS}_{\mathrm{res}}$ ：殘差平方和 (Residual Sum of Squares)
- $\mathrm{SS}_{\mathrm{tot}}$ ：總平方和 (Total Sum of Squares)
- $\bar{y}$ ：目標變數的平均值

**解釋**：
- $R^2$ 表示模型解釋目標變數總變異的比例
- $R^2 = 1$ ：模型完美預測所有資料點
- $R^2 = 0$ ：模型預測能力等於直接使用樣本平均值
- $R^2 < 0$ ：模型表現比使用平均值還差（常見於過擬合、模型不適用或強制無截距時）

**sklearn 實作**：

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_true, y_pred)
```

### 5.2 調整後決定係數 (Adjusted $R^2$ )

**定義**：

$$
R^2_{\mathrm{adj}} = 1 - \frac{(1 - R^2)(m - 1)}{m - n - 1}
$$

其中 $m$ 是樣本數， $n$ 是特徵數量（須滿足 $m > n + 1$ ）。

**用途**：
- 懲罰過多的無效特徵變數，避免單純增加特徵而使 $R^2$ 虛增
- 用於比較不同特徵數量的模型
- 只有當新增特徵對模型的解釋力提升超過自由度損失時， $R^2_{\mathrm{adj}}$ 才會增加

**Python 實作**：

```python
m, n = X.shape
r2_adj = 1 - (1 - r2) * (m - 1) / (m - n - 1)
```

### 5.3 均方誤差 (Mean Squared Error, MSE)

**定義**：

$$
\mathrm{MSE} = \frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2
$$

**sklearn 實作**：

```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_true, y_pred)
```

### 5.4 均方根誤差 (Root Mean Squared Error, RMSE)

**定義**：

$$
\mathrm{RMSE} = \sqrt{\frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2}
$$

**特點**：與目標變數具有相同單位，更易於工程判讀，且對較大誤差給予較高權重。

**sklearn 實作**：

```python
import numpy as np
from sklearn.metrics import mean_squared_error

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
# 在 scikit-learn >= 1.4 亦可直接使用 root_mean_squared_error(y_true, y_pred)
```

### 5.5 平均絕對誤差 (Mean Absolute Error, MAE)

**定義**：

$$
\mathrm{MAE} = \frac{1}{m} \sum_{i=1}^{m} |y_i - \hat{y}_i|
$$

**特點**：與目標變數同單位，相較於 MSE / RMSE 對異常值較不敏感。

**sklearn 實作**：

```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_true, y_pred)
```

### 5.6 平均絕對百分比誤差 (Mean Absolute Percentage Error, MAPE)

**定義**：

$$
\mathrm{MAPE} = \frac{100\%}{m} \sum_{i=1}^{m} \left| \frac{y_i - \hat{y}_i}{y_i} \right|
$$

**特點**：以相對百分比形式表示誤差，便於跨尺度比較。

**注意**：當 $y_i = 0$ 或接近 $0$ 時，分母趨近於零會導致 MAPE 數值爆炸或失效。

**sklearn 實作**：

```python
from sklearn.metrics import mean_absolute_percentage_error

mape = mean_absolute_percentage_error(y_true, y_pred) * 100  # 轉為百分比
```

---

## 6. 化工領域應用案例

### 6.1 反應產率預測

**背景**：某化學反應的產率受反應溫度、壓力、催化劑濃度和反應時間影響。

**資料特徵**：
- $x_1$ ：反應溫度 (°C)
- $x_2$ ：反應壓力 (bar)
- $x_3$ ：催化劑濃度 (wt%)
- $x_4$ ：反應時間 (min)

**目標變數**：
- $y$ ：產物產率 (%)

**模型形式**：

$$
y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_3 + \beta_4 x_4 + \epsilon
$$

**解釋**：
- $\beta_1$ ：在其他操作變數保持不變時，溫度每增加 1 °C，產率的平均變化量
- $\beta_2$ ：在其他操作變數保持不變時，壓力每增加 1 bar，產率的平均變化量
- 其餘參數依此類推（此即多元回歸中**偏回歸係數**的物理意義）

### 6.2 蒸餾塔操作優化

**背景**：預測蒸餾塔塔頂產品純度。

**資料特徵**：
- 進料流量 (kg/hr)
- 進料組成 (mol%)
- 回流比
- 加熱功率 (kW)
- 塔頂壓力 (bar)

**目標變數**：
- 塔頂產品純度 (mol%)

### 6.3 物性估算

**背景**：根據分子結構預測化合物的物理性質。

**範例：預測沸點**

**資料特徵**：
- 分子量
- 官能基數量 (羥基、羧基等)
- 碳原子數
- 分子極性指標

**目標變數**：
- 沸點 (°C)

### 6.4 品質控制

**背景**：預測聚合物的機械性質。

**資料特徵**：
- 單體配比
- 聚合溫度
- 聚合時間
- 分子量
- 結晶度

**目標變數**：
- 拉伸強度 (MPa)
- 斷裂伸長率 (%)

---

## 7. 實作案例：化學反應產率預測

本節展示使用線性回歸模型預測化學反應產率的完整實作案例（對應程式演練 [Unit10_Linear_Regression.ipynb](Unit10_Linear_Regression.ipynb) ）。我們使用模擬的催化反應數據，建立操作參數與產物產率之間的定量關係，並驗證最小二乘法還原真實物理參數的能力。

### 7.1 案例背景與數據生成

研究一個催化反應過程，四個獨立均勻分佈的操作參數範圍如下：
- **反應溫度 (`Temperature_C`)**：80–120 °C
- **反應壓力 (`Pressure_bar`)**：1–5 bar
- **催化劑濃度 (`Catalyst_wt%`)**：0.5–2.5 wt%
- **反應時間 (`Time_min`)**：30–180 min

**數據集規模**：500 筆模擬實驗數據（固定隨機種子 `SEED = 42` ，無缺失值，欄位型態皆為 `float64` ）

**數據生成公式（真實物理關係 + 高斯測量雜訊）**：

$$
\mathrm{Yield} = 20.0 + 0.5 \times \mathrm{Temp} + 3.0 \times \mathrm{Pressure} + 5.0 \times \mathrm{Catalyst} + 0.05 \times \mathrm{Time} + \epsilon
$$

其中雜訊項 $\epsilon \sim N(0, 2^2)$ （理論不可約雜訊標準差 $\sigma = 2.0\%$ ）。

**真實模型參數**（用於驗證）：
```text
截距 (β₀): 20.0
溫度係數 (β₁): 0.5   (%/°C)
壓力係數 (β₂): 3.0   (%/bar)
催化劑係數 (β₃): 5.0 (%/wt%)
時間係數 (β₄): 0.05  (%/min)
```

### 7.2 數據探索與視覺化

#### 7.2.1 數據預覽與統計摘要

**數據預覽**（前 10 筆）：

| Index | Temperature_C | Pressure_bar | Catalyst_wt% | Time_min | Yield_% |
|------:|--------------:|-------------:|-------------:|---------:|--------:|
| 0     | 94.98         | 3.79         | 0.87         | 107.86   | 86.86   |
| 1     | 118.03        | 3.14         | 1.58         | 101.88   | 99.81   |
| 2     | 109.28        | 2.24         | 2.25         | 33.85    | 93.82   |
| 3     | 103.95        | 4.26         | 1.96         | 81.19    | 99.36   |
| 4     | 86.24         | 3.74         | 2.11         | 87.03    | 91.08   |
| 5     | 86.24         | 1.65         | 1.82         | 89.82    | 80.04   |
| 6     | 82.32         | 4.64         | 1.88         | 117.03   | 93.35   |
| 7     | 114.65        | 4.29         | 2.20         | 110.04   | 106.15  |
| 8     | 104.04        | 4.80         | 1.00         | 121.19   | 97.43   |
| 9     | 108.32        | 3.90         | 1.48         | 144.73   | 99.01   |

**統計摘要**（500 筆樣本）：

| 統計量 | Temperature_C | Pressure_bar | Catalyst_wt% | Time_min | Yield_% |
|-------|--------------:|-------------:|-------------:|---------:|--------:|
| count | 500.00        | 500.00       | 500.00       | 500.00   | 500.00  |
| mean  | 99.94         | 2.93         | 1.54         | 104.47   | 91.69   |
| std   | 11.95         | 1.14         | 0.59         | 43.05    | 8.13    |
| min   | 80.20         | 1.02         | 0.51         | 30.48    | 69.13   |
| 25%   | 89.65         | 1.92         | 0.98         | 66.16    | 86.48   |
| 50%   | 100.53        | 2.89         | 1.58         | 106.33   | 91.86   |
| 75%   | 110.24        | 3.91         | 2.05         | 140.61   | 97.72   |
| max   | 119.72        | 5.00         | 2.50         | 179.75   | 115.86  |

#### 7.2.2 產率分佈

![產率分佈圖](outputs/P3_Unit10_Linear_Regression/figs/yield_distribution.png)

**產率統計**：
- 平均值：91.69%（中位數：91.86%）
- 標準差：8.13%
- 最小值：69.13%
- 最大值：115.86%

**圖表觀察與關鍵說明**：
1. **分佈形態**：左圖直方圖與右圖核密度估計 (KDE) 曲線顯示，產率集中在 85%–100% 區間，呈現單峰、近似對稱的鐘形分佈。這是由四個獨立均勻分佈特徵線性加總並疊加高斯雜訊所致（類似中央極限定理效應）。
2. **統計觀念釐清**：線性回歸的「常態性假設」要求的是**誤差項（殘差）** $\epsilon$ 服從常態分佈，而非目標變數 $y$ 本身的邊際分佈；誤差項常態性須透過後續的殘差分析（7.4.2 節）加以驗證。
3. **物理邊界提醒**：部分高操作條件下的模擬產率超過 100%（最高達 115.86%），係因本案例為純教學驗證之無界線性公式（四參數全取上限時理論均值為 $20 + 0.5 \times 120 + 3.0 \times 5 + 5.0 \times 2.5 + 0.05 \times 180 = 116.5\%$ ），未加入 $[0\%, 100\%]$ 的物理截斷。實際化工反應產率受質量守恆限制不得超過 100%，實務上應搭配物理邊界約束或非線性轉換（如 logit 轉換）。

#### 7.2.3 特徵與產率的關係

![特徵與產率散佈圖](outputs/P3_Unit10_Linear_Regression/figs/feature_vs_yield.png)

**圖表觀察與關鍵發現**：
- **溫度 vs 產率（左上）**：呈現**最明顯的線性正相關**趨勢，隨溫度從 80 °C 上升至 120 °C，產率平均由約 82% 明顯攀升至約 102%，點雲斜率最清晰。
- **壓力 vs 產率（右上）**：呈現**中度正相關**，隨壓力由 1 bar 增至 5 bar，產率整體向上偏移，但受其他三個同時變動參數影響，點雲較為發散。
- **催化劑濃度 vs 產率（左下）**：呈現**中度正相關**，趨勢強度略低於壓力。
- **反應時間 vs 產率（右下）**：呈現**較弱正相關**，點雲最分散，僅可見微幅上升趨勢。

#### 7.2.4 相關係數分析

![相關係數矩陣](outputs/P3_Unit10_Linear_Regression/figs/correlation_matrix.png)

**與產率的皮爾森相關係數**（由大到小）：

```text
Temperature_C : 0.7565  (圖中顯示 0.757，最強正相關)
Pressure_bar  : 0.4271  (圖中顯示 0.427，中度正相關)
Catalyst_wt%  : 0.3925  (圖中顯示 0.392，中度正相關)
Time_min      : 0.2396  (圖中顯示 0.240，較弱正相關)
```

**多重共線性檢查**：
- 從熱力圖非對角線可見，四個自變數之間的相關係數介於 `-0.026`（壓力與催化劑）至 `0.054`（溫度與催化劑）之間，絕對值皆小於 `0.06`（遠低於 `0.1` ）。
- 確認特徵間幾乎完全獨立、無多重共線性問題，符合 OLS 線性回歸的基本假設。

### 7.3 模型訓練與結果

#### 7.3.1 資料切分與標準化

**訓練集／測試集切分**：80% / 20%（`random_state=42` ）
- 訓練集大小：`(400, 4)`
- 測試集大小：`(100, 4)`

**特徵標準化**：使用 `StandardScaler` 進行 Z-score 標準化（僅在訓練集計算均值 $\mu$ 與標準差 $\sigma$ ，再套用至測試集以避免資料洩漏）：

$$
x_{\mathrm{scaled}} = \frac{x - \mu}{\sigma}
$$

訓練集標準化後各特徵平均值皆為 $0$ （浮點精度約 $10^{-16}$ ）、標準差均為 $1.0$ 。

#### 7.3.2 模型係數與物理參數還原

在標準化特徵空間訓練模型後，學習到的係數 $\hat{\beta}_j^*$ 滿足 $\hat{\beta}_j^* = \hat{\beta}_j \cdot \sigma_j$ ，我們可同時檢視標準化係數並透過 $\hat{\beta}_j = \hat{\beta}_j^* / \sigma_j$ 、 $\hat{\beta}_0 = \hat{\beta}_0^* - \sum_{j=1}^{4} \hat{\beta}_j \mu_j$ 還原至原始特徵空間，直接與真實生成參數比對：

| 特徵 | 標準化係數 ( $\hat{\beta}_j^*$ ) | 理論標準化係數 ( $\beta_j \cdot \sigma_j$ ) | 還原原始係數 ( $\hat{\beta}_j$ ) | 真實原始係數 ( $\beta_j$ ) | 訓練集標準差 ( $\sigma_j$ ) |
|------|-----------------------------------:|--------------------------------------------:|---------------------------------:|---------------------------:|----------------------------:|
| **Temperature_C** | **5.9772** | 5.9928 | 0.4987 | 0.50 | 11.9856 |
| **Pressure_bar**  | 3.5538 | 3.4416 | 3.0978 | 3.00 | 1.1472 |
| **Catalyst_wt%**  | 2.9904 | 2.9657 | 5.0416 | 5.00 | 0.5931 |
| **Time_min**      | 2.0032 | 2.1625 | 0.0463 | 0.05 | 43.2507 |
| **截距項**        | 91.8259 ( $\hat{\beta}_0^*$ ) | - | 20.1655 ( $\hat{\beta}_0$ ) | 20.00 | - |

![係數長條圖](outputs/P3_Unit10_Linear_Regression/figs/coefficients_barplot.png)

**係數深度解讀（關鍵觀念）**：
1. **標準化係數排序（在操作範圍內的相對貢獻）**：
   - 圖中四個長條皆為綠色（正相關），影響程度依序為 **溫度 (5.977) > 壓力 (3.554) > 催化劑濃度 (2.990) > 反應時間 (2.003)**，與相關係數排序完全一致。
   - 標準化係數代表「某操作變數增加 **1 個標準差** 時，產率的預期增加量」。例如溫度每增加 1 個標準差（約 11.99 °C），產率平均提升約 5.98%。
2. **為何標準化係數排序與原始係數排序不同？**
   - 在原始特徵空間中，單位斜率排序為 **催化劑 (5.04 %/wt%) > 壓力 (3.10 %/bar) > 溫度 (0.50 %/°C) > 時間 (0.046 %/min)**；但因為各參數的操作區間跨度不同（溫度跨度達 40 °C，全區間可貢獻 $0.5 \times 40 = 20\%$ 產率；而催化劑跨度僅 2.0 wt%，全區間貢獻 $5.0 \times 2.0 = 10\%$ ），乘上各自標準差 $\sigma_j$ 後，**溫度成為操作視窗內對產率變異影響最大的參數**。
   - **重要結論**：標準化係數反映的是「在現行操作範圍內變動 1 個標準差的影響力」，而原始係數反映的是「每變動 1 個物理單位的靈敏度」，兩者意義不同，解讀時切勿混淆！
3. **真實參數驗證**：
   - 還原後的原始係數（截距 20.17、溫度 0.499、壓力 3.10、催化劑 5.04、時間 0.046）與真實生成參數（20.0、0.50、3.00、5.00、0.05）高度吻合，證明 OLS 在無共線性且樣本充足時能精準估計真實物理參數。
   - 標準化空間的截距 `91.8259` 恰好等於訓練集平均產率 $\bar{y}_{\mathrm{train}}$ （因所有標準化特徵均值皆為 0）。

#### 7.3.3 模型評估指標

```text
======================================================================
                    模型評估結果
======================================================================
指標                       訓練集                  測試集
----------------------------------------------------------------------
R² Score                0.946853                0.915783
MSE                     3.631213                4.713975
RMSE                    1.905574                2.171169
MAE                     1.510325                1.625878
======================================================================

✓ 模型表現優秀！測試集 R² > 0.9
```

**結果分析**：
- **高解釋力（測試集 $R^2 = 0.9158$ ）**：模型成功解釋測試集 91.6% 的產率變異。
- **接近理論誤差極限（RMSE = 2.17%）**：本數據集生成時加入了 $\epsilon \sim N(0, 2^2)$ 的隨機雜訊，因此任何模型在此數據上的理論最小 RMSE（不可約誤差）約為 2.0%。本模型訓練集 RMSE 為 1.91%、測試集 RMSE 為 2.17%，幾乎已達理論最佳水準！
- **良好泛化能力**：訓練集與測試集 $R^2$ 僅相差 0.031（0.9469 vs 0.9158），RMSE 差距僅 0.27%，顯示無明顯過擬合現象。

### 7.4 視覺化結果與殘差診斷

#### 7.4.1 預測值 vs 實際值（Parity Plot）

![Parity Plot](outputs/P3_Unit10_Linear_Regression/figs/parity_plot.png)

**圖表觀察**：
- 左圖（訓練集， $R^2 = 0.9469, \mathrm{RMSE} = 1.91$ ）與右圖（測試集， $R^2 = 0.9158, \mathrm{RMSE} = 2.17$ ）的散點皆緊密分佈在 45° 紅色虛線（完美預測線）兩側約 $\pm 4\%$ 帶狀區間內。
- 整體從低產率（約 70%）到高產率（約 110%）皆無明顯彎曲或系統性偏移，證實線性模型結構設定正確且泛化表現一致。

#### 7.4.2 殘差分析

![殘差分析](outputs/P3_Unit10_Linear_Regression/figs/residual_analysis.png)

**殘差統計**：
```text
訓練集殘差均值: -0.0000 (應接近0) ✓
訓練集殘差標準差: 1.9080
測試集殘差均值: 0.1711 (應接近0) ✓
測試集殘差標準差: 2.1753
```

> **數值細節**：OLS 含截距項時，訓練集殘差總和在數學上恆等於 $0$ （顯示 `-0.0000` 為浮點運算極小誤差）；此外，pandas 計算樣本標準差預設分母為 $m - 1$ （`ddof=1` ），故訓練集殘差標準差 `1.9080` 略大於 `RMSE = 1.9056` （分母為 $m$ ）。

**診斷結果**：
1. **殘差散佈圖（左上：訓練集、右上：測試集）**：
   - 殘差均勻且隨機地分佈在 $y = 0$ 紅色虛線上下約 $[-6, +6]$ 區間內，沒有曲線趨勢（確認**線性關係**假設成立）。
   - 殘差散佈寬度在整個預測產率範圍（約 70%–112%）中保持一致，無漏斗形擴散或收縮（確認**同質變異性**假設成立）。
2. **殘差直方圖（左下：訓練集、右下：測試集）**：
   - 呈現以 $0$ 為中心的近似對稱鐘形分佈，且標準差（1.91% 與 2.18%）吻合數據生成時設定的高斯雜訊標準差 $\sigma = 2.0\%$ （確認**誤差項常態性**假設成立）。

### 7.5 交叉驗證

![交叉驗證結果](outputs/P3_Unit10_Linear_Regression/figs/cross_validation.png)

**5-Fold 交叉驗證結果**（於 400 筆訓練集上進行）：
```text
各 Fold 的 R² scores: [0.9516, 0.9413, 0.9430, 0.9599, 0.9268]
平均 R²: 0.9445
標準差: 0.0110
R² 範圍: [0.9268, 0.9599]
```

**圖表觀察與結論**：
- 5 個折疊的 $R^2$ 均高於 `0.926` ，最高為 Fold 4（ `0.9599` ）、最低為 Fold 5（ `0.9268` ），其餘三折皆落在紅色虛線（平均 `0.9445` ）的 $\pm 1$ 標準差粉紅陰影帶（ `[0.9335, 0.9555]` ）內。
- 標準差僅 `0.0110` ，顯示模型對不同資料子集切分具高度穩定性，且交叉驗證平均 $R^2$ （0.9445）與訓練集 $R^2$ （0.9469）極為接近。
- **實務提醒**：Notebook 中直接對 `X_train_scaled` 執行 `cross_val_score` ；對無正則化的 OLS 而言，線性縮放不改變預測結果與 $R^2$ ，但在進階建模（如 Ridge／Lasso 或含特徵選擇時），建議一律使用 `Pipeline([('scaler', StandardScaler()), ('model', ...)])` 避免任何資料洩漏。

### 7.6 新數據預測

**預測場景**：利用訓練完成的模型與訓練集標準化器，評估 3 組新的反應操作條件，並與真實理論產率比對以驗證準確度：

| 條件 | Temperature (°C) | Pressure (bar) | Catalyst (wt%) | Time (min) | **模型預測產率 (%)** | 理論無雜訊產率 (%) | 偏差 (%) |
|-----:|-----------------:|---------------:|---------------:|-----------:|---------------------:|-------------------:|---------:|
| 1    | 90               | 2.0            | 1.0            | 60         | **79.06**            | 79.00              | +0.065   |
| 2    | 100              | 3.5            | 1.5            | 120        | **94.00**            | 94.00              | -0.002   |
| 3    | 110              | 4.5            | 2.0            | 150        | **105.99**           | 106.00             | -0.006   |

![新條件預測結果](outputs/P3_Unit10_Linear_Regression/figs/new_predictions.png)

**結果解讀與工程提醒**：
- **預測精準度極高**：三組新操作條件的預測值（79.06%、94.00%、105.99%）與理論真實均值（79.00%、94.00%、106.00%）偏差皆小於 `0.07%` ，顯示模型精準學會了底層線性機制。
- **物理邊界警示（條件 3 達 105.99%）**：由於純線性模型本身不含物理上限約束，當四個正向參數同時設在較高區間時，預測值會自然突破 100%。在真實化工製程優化中，產率不可能超過 100%，此時應設定目標上限或改用具飽和效應的非線性／轉換模型。

### 7.7 模型持久化與載入驗證

**儲存內容**（位於 `outputs/P3_Unit10_Linear_Regression/models/` ）：
1. **訓練好的模型**：`linear_regression_model.pkl`
2. **標準化器**：`scaler.pkl`（部署預測時**必須**與模型一併保存並載入，確保新數據使用與訓練集相同的 $\mu$ 與 $\sigma$ ）
3. **模型資訊**：`model_info.json`

**`model_info.json` 內容**（與 7.3.2 節標準化係數完全一致）：
```json
{
    "model_type": "LinearRegression",
    "features": ["Temperature_C", "Pressure_bar", "Catalyst_wt%", "Time_min"],
    "intercept": 91.82594199359727,
    "coefficients": {
        "Temperature_C": 5.977240212523579,
        "Pressure_bar": 3.553778795547821,
        "Catalyst_wt%": 2.990400564417011,
        "Time_min": 2.003228266036925
    },
    "train_r2": 0.9468531461457893,
    "test_r2": 0.9157829641012185,
    "train_rmse": 1.905574146821789,
    "test_rmse": 2.1711691216760167,
    "cv_mean_r2": 0.944506041701958,
    "cv_std_r2": 0.011040081131529707
}
```

**載入模型預測驗證**（重新載入 `.pkl` 後對測試集前 5 筆樣本進行推論）：

| Temperature_C | Pressure_bar | Catalyst_wt% | Time_min | Actual_Yield (%) | Predicted_Yield (%) | Error (%) |
|--------------:|-------------:|-------------:|---------:|-----------------:|--------------------:|----------:|
| 105.73        | 2.81         | 0.92         | 128.42   | 93.33            | 92.20               | +1.13     |
| 112.62        | 3.49         | 0.54         | 159.42   | 99.58            | 97.22               | +2.36     |
| 82.85         | 1.10         | 0.99         | 139.92   | 71.64            | 76.39               | -4.75     |
| 89.68         | 1.51         | 2.01         | 170.54   | 91.73            | 87.58               | +4.15     |
| 116.30        | 1.48         | 2.49         | 40.41    | 97.41            | 97.18               | +0.22     |

模型與標準化器可順利還原並正常預測，誤差分佈符合測試集雜訊水準。

### 7.8 案例總結

**模型性能總結**：
```text
✓ 訓練集 R²: 0.9469  |  RMSE: 1.91%  |  MAE: 1.51%
✓ 測試集 R²: 0.9158  |  RMSE: 2.17%  |  MAE: 1.63%
✓ 5-Fold 交叉驗證平均 R²: 0.9445 (±0.0110)
```

**關鍵發現**：
1. **操作範圍內總貢獻排序（標準化係數）**：
   - **反應溫度 (`Temperature_C`)** 影響最大（標準化係數 `5.98` ，與產率相關係數 `0.757` ）
   - **反應壓力 (`Pressure_bar`)** 次之（標準化係數 `3.55` ，相關係數 `0.427` ）
   - **催化劑濃度 (`Catalyst_wt%`)** 第三（標準化係數 `2.99` ，相關係數 `0.392` ）
   - **反應時間 (`Time_min`)** 影響相對最小（標準化係數 `2.00` ，相關係數 `0.240` ）
2. **單位靈敏度還原（原始特徵空間係數）**：
   - 還原後的斜率（催化劑 `5.04 %/wt%` 、壓力 `3.10 %/bar` 、溫度 `0.50 %/°C` 、時間 `0.046 %/min` 、截距 `20.17%` ）精準重現真實模擬參數。
3. **診斷與可靠度**：
   - 殘差滿足線性、同質變異與常態性假設，且測試集 RMSE（2.17%）貼近理論雜訊下限（2.0%）。

**工程應用建議**：
1. **操作優化方向**：
   - 在現行操作視窗（80–120 °C、1–5 bar、0.5–2.5 wt%、30–180 min）內，提升**反應溫度**與**反應壓力**帶來的總產率增幅最為顯著；若評估單位投入效率，則**催化劑濃度**每增加 1 wt% 可提升約 5% 產率。
   - 實務優化需綜合考量設備耐溫耐壓限制、加熱／加壓能耗成本與催化劑耗材費用，而非單純將參數推向極端上限。
   - **反應時間**影響幅度最小，但直接影響反應器單位時間產能 (Throughput)，實務上可優先縮短時間以換取較高設備利用率。
2. **模型應用與邊界限制**：
   - 本模型僅適用於線性關係假設成立且位於訓練操作範圍內之內插預測。
   - 外推預測（超出訓練範圍）或推近物理邊界（如產率逼近 100% 飽和區）時須格外謹慎，必要時應改用含交互項／多項式特徵或非線性模型。

---

## 8. 線性回歸的優勢與限制

### 8.1 優勢

1. **簡單易懂**：模型結構清晰，係數具有明確的物理意義
2. **計算效率高**：具有解析解且訓練速度快，適合大規模資料
3. **可解釋性強**：每個特徵的影響可透過係數量化
4. **理論完善**：有嚴謹的統計學基礎（如高斯-馬可夫定理），可進行假設檢定與信賴區間推論
5. **低變異與穩定性佳**：在樣本數充足、無嚴重異常值與多重共線性時，估計結果穩定且不易過擬合

### 8.2 限制

1. **線性假設**：無法直接捕捉複雜的非線性關係與交互作用
2. **對異常值敏感**：因採用平方損失函數，極端異常值會顯著拉偏回歸線
3. **多重共線性問題**：特徵高度相關時，係數估計變異膨脹且不穩定
4. **外推風險**：在訓練資料範圍外預測可能嚴重失真，甚至違反物理邊界
5. **假設限制**：進行統計推論時需滿足線性、獨立、同質變異與常態性等假設

### 8.3 改進方法

當線性回歸表現不佳時，可考慮：

1. **特徵工程**：
   - 加入交互項： $x_1 \times x_2$
   - 加入多項式項： $x^2, x^3$
   - 非線性轉換： $\log(x)$ 、 $\sqrt{x}$ 或目標變數轉換

2. **正則化模型**：
   - Ridge Regression (L2)
   - Lasso Regression (L1)
   - Elastic Net (L1 + L2)

3. **穩健回歸**：
   - Huber Regression
   - RANSAC Regression

4. **非線性模型**：
   - 決策樹、隨機森林、梯度提升樹
   - 支援向量回歸 (SVR)
   - 神經網路

---

## 9. 完整建模流程

### 步驟 1: 資料準備

```python
import pandas as pd
from sklearn.model_selection import train_test_split

# 讀取資料
df = pd.read_csv('data.csv')

# 分離特徵與目標
X = df[['feature1', 'feature2', 'feature3']]
y = df['target']

# 切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 步驟 2: 資料前處理

```python
from sklearn.preprocessing import StandardScaler

# 特徵標準化 (僅在訓練集 fit，避免資料洩漏)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 步驟 3: 模型訓練

```python
from sklearn.linear_model import LinearRegression

# 建立模型
model = LinearRegression()

# 訓練模型
model.fit(X_train_scaled, y_train)
```

### 步驟 4: 模型預測

```python
# 訓練集預測
y_train_pred = model.predict(X_train_scaled)

# 測試集預測
y_test_pred = model.predict(X_test_scaled)
```

### 步驟 5: 模型評估

```python
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 計算評估指標
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"訓練集 R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
print(f"測試集 R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
```

### 步驟 6: 結果視覺化

```python
import matplotlib.pyplot as plt

# 預測值 vs 實際值
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_train, y_train_pred, alpha=0.5)
plt.plot([y_train.min(), y_train.max()], 
         [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Training Set: Actual vs Predicted')

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], 
         [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Test Set: Actual vs Predicted')

plt.tight_layout()
plt.show()
```

---

## 10. 實用技巧與建議

### 10.1 特徵選擇

**方法 1: 相關係數分析**

```python
# 計算特徵與目標的相關係數 (排除目標變數本身)
correlations = df.corr()['target'].drop('target').sort_values(ascending=False)
print(correlations)

# 選擇相關係數絕對值較高的特徵
selected_features = correlations[abs(correlations) > 0.3].index.tolist()
```

**方法 2: 逐步回歸 (Stepwise Regression)**

可使用 `mlxtend` 套件實作：

```python
from sklearn.linear_model import LinearRegression
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

sfs = SFS(LinearRegression(), 
          k_features='best',
          forward=True,
          scoring='r2',
          cv=5)
sfs.fit(X_train, y_train)
```

> 逐步回歸的完整理論（前向選擇、後向消除、雙向逐步）與 AIC/BIC/p-value 選擇準則，以及化工實戰案例，詳見 [Unit10_Stepwise_Regression.md](Unit10_Stepwise_Regression.md) 。該方法以本單元的 OLS 為內核，是線性回歸的特徵選擇延伸。

### 10.2 處理多重共線性

**檢查 VIF**：

```python
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 計算 VIF 時必須先加入常數項 (截距)，否則 statsmodels 預設無截距會導致 VIF 嚴重高估
X_with_const = sm.add_constant(X)

vif_data = pd.DataFrame({
    "Feature": X.columns,
    "VIF": [variance_inflation_factor(X_with_const.values, i + 1)
            for i in range(X.shape[1])]
})
print(vif_data)
```

**解決方法**：
- 移除 $\mathrm{VIF} > 10$ 的冗餘特徵
- 使用主成分分析 (PCA) 降維
- 使用正則化模型（Ridge、Lasso、Elastic Net）

### 10.3 診斷殘差

```python
import matplotlib.pyplot as plt
from scipy import stats

residuals = y_test - y_test_pred

# 殘差診斷三合一圖
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(y_test_pred, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')

plt.subplot(1, 3, 2)
plt.hist(residuals, bins=30, edgecolor='black')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residual Histogram')

plt.subplot(1, 3, 3)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot')

plt.tight_layout()
plt.show()
```

### 10.4 交叉驗證

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 建議將前處理與模型包入 Pipeline，確保每一折各自擬合 StandardScaler 以避免資料洩漏
pipe = make_pipeline(StandardScaler(), LinearRegression())

# 5-fold 交叉驗證
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='r2')
print(f"交叉驗證 R² scores: {cv_scores}")
print(f"平均 R²: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
```

---

## 11. 總結

本節課學習了線性回歸的核心概念與完整實作流程：

1. **數學原理**：最小二乘法透過最小化殘差平方和（正規方程／SVD）求得最佳回歸係數，幾何上對應目標向量在設計矩陣行空間上的正交投影
2. **基本假設**：線性關係、獨立性、同質變異性、誤差項常態性、無多重共線性
3. **sklearn 實作**：`LinearRegression` 提供簡潔的 API 進行模型訓練、預測與評分
4. **評估指標**： $R^2$ 、 $R^2_{\mathrm{adj}}$ 、MSE、RMSE、MAE、MAPE 等指標衡量模型性能
5. **化工應用與實作**：從模擬催化反應產率預測案例中，釐清了「標準化係數（操作範圍內影響力）」與「原始係數（單位靈敏度）」的差異，並完成殘差診斷、交叉驗證與模型持久化
6. **優勢與限制**：簡單高效、可解釋性強，但受限於線性假設、異常值敏感性與物理外推邊界

線性回歸是所有回歸模型的基礎，雖然結構簡潔但功能強大。在實際應用中，當資料符合線性假設且無嚴重多重共線性時，線性回歸往往能提供準確且高度可解釋的結果。

---

## 12. 延伸學習

### 12.1 進階主題

- **廣義線性模型 (Generalized Linear Models, GLM)**：擴展到非常態分佈的因變數
- **局部加權回歸 (LOWESS/LOESS)**：非參數回歸方法
- **分位數回歸 (Quantile Regression)**：預測條件分位數而非條件均值
- **穩健回歸 (Robust Regression)**：對異常值更穩健的回歸方法

### 12.2 Python 套件

- **`statsmodels`**：提供詳細的統計檢定（p-value、t 檢定、F 檢定、VIF）與模型診斷工具
- **`scipy.stats`**：統計檢定函數（Shapiro-Wilk、Q-Q Plot 等）
- **`mlxtend`**：特徵選擇工具（逐步回歸）

### 12.3 參考資源

- [scikit-learn LinearRegression 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [統計學習導論 (Introduction to Statistical Learning)](https://www.statlearning.com/)
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer.

---

## 13. 下一步

完成本節課後，請繼續學習 Unit10 的其他線性回歸進階主題：

- **[Unit10_Ridge_Regression.md](Unit10_Ridge_Regression.md)**：了解 L2 正則化如何改善多重共線性問題
- **[Unit10_Lasso_Regression.md](Unit10_Lasso_Regression.md)**：學習 L1 正則化與自動特徵選擇
- **[Unit10_ElasticNet_Regression.md](Unit10_ElasticNet_Regression.md)**：結合 Ridge 與 Lasso 的優點
- **[Unit10_SGD_Regression.md](Unit10_SGD_Regression.md)**：適用於大規模與線上串流數據的隨機梯度下降回歸
- **[Unit10_Stepwise_Regression.md](Unit10_Stepwise_Regression.md)**：以逐步回歸進行包裹式特徵選擇（以本單元的 OLS 為內核，自動挑選重要特徵）

配合 **[Unit10_Linear_Regression.ipynb](Unit10_Linear_Regression.ipynb)** 程式演練，您將能夠完整掌握線性回歸的實作技巧！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit10 Linear Regression 線性回歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
