# Unit10 Elastic Net 回歸 | Elastic Net Regression

> **最後更新**：2026-11-22 | 整合實戰案例執行結果與完整內容校訂

---

## 學習目標

本節課將深入學習 **Elastic Net 回歸 (Elastic Net Regression)** 模型，這是一種結合 **L1 正則化 (Lasso)** 和 **L2 正則化 (Ridge)** 的線性回歸方法，兼具特徵選擇和穩定性的優點。透過本節課，您將能夠：

- 理解 Elastic Net 回歸的數學原理與混合正則化
- 掌握 sklearn 中 `ElasticNet` 和 `ElasticNetCV` 的使用方法
- 學習如何選擇最佳的正則化強度 ( $\alpha$ ) 和混合比例 ( `l1_ratio` )
- 理解 Elastic Net 與 Lasso、Ridge 的核心差異
- 應用 Elastic Net 處理多重共線性與特徵選擇
- 解決化工領域的實際建模問題（**含完整實作案例**）

---

## 1. Elastic Net 回歸基本概念

### 1.1 什麼是 Elastic Net 回歸？

**Elastic Net 回歸** 是由 Zou 和 Hastie (2005) 提出的正則化線性回歸方法，它在損失函數中同時加入 **L1 懲罰項 (Lasso)** 和 **L2 懲罰項 (Ridge)**，以克服兩者的局限性。

在 scikit-learn 的標準定義中（假設特徵與目標變數已中心化，或截距項 $\beta_0$ 不納入正則化懲罰），Elastic Net 回歸的目標函數可表示為：

$$
\min_{\boldsymbol{\beta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2 + \alpha \left[ \rho \sum_{j=1}^{p} |\beta_j| + \frac{1-\rho}{2} \sum_{j=1}^{p} \beta_j^2 \right] \right\}
$$

或以矩陣形式表示：

$$
\min_{\boldsymbol{\beta}} \left\{ \frac{1}{2n} \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \left[ \rho \| \boldsymbol{\beta} \|_1 + \frac{1-\rho}{2} \| \boldsymbol{\beta} \|_2^2 \right] \right\}
$$

其中：
- $n$ ：樣本數， $p$ ：特徵數
- $\mathbf{y}$ ：目標變數向量
- $\mathbf{X}$ ：特徵矩陣
- $\boldsymbol{\beta}$ ：回歸係數向量（不含截距項）
- $\alpha$ ：**總正則化強度 (Overall Regularization Strength)**
- $\rho$ ：**L1 比例 (L1 Ratio)**，控制 L1 和 L2 的混合比例（sklearn 中稱為 `l1_ratio`）
  - $\rho = 0$ ：純 Ridge 回歸
  - $\rho = 1$ ：純 Lasso 回歸
  - $0 < \rho < 1$ ：Elastic Net（混合）

**改寫為更直觀的形式**：

$$
\mathrm{Loss} = \frac{1}{2}\,\mathrm{MSE} + \alpha \cdot \rho \cdot \| \boldsymbol{\beta} \|_1 + \alpha \cdot \frac{1-\rho}{2} \cdot \| \boldsymbol{\beta} \|_2^2
$$

### 1.2 為什麼需要 Elastic Net 回歸？

Elastic Net 解決了 Lasso 和 Ridge 各自的限制：

**Lasso 的限制**：
1. **多重共線性問題**：
   - 當特徵高度相關時，Lasso 會任意選擇其中一個
   - 選擇不穩定，微小數據變化可能導致完全不同的特徵選擇
   
2. **選擇特徵數限制**：
   - 當 $p > n$ （特徵數 > 樣本數）時
   - Lasso 最多選擇 $n$ 個特徵
   - 可能錯過重要的相關特徵

**Ridge 的限制**：
1. **無法進行特徵選擇**：
   - 所有係數都非零（僅收縮）
   - 模型可解釋性較差
   - 無法簡化模型

**Elastic Net 的優勢**：
- ✓ **保留 Lasso 的特徵選擇能力**（L1 懲罰）
- ✓ **繼承 Ridge 的穩定性**（L2 懲罰）
- ✓ **處理多重共線性**：L2 懲罰鼓勵相關特徵一起進出
- ✓ **群組效應 (Grouping Effect)**：傾向於一起選擇或剔除相關特徵
- ✓ **突破 Lasso 的 $n$ 特徵限制**

### 1.3 Elastic Net 的核心特性

**混合正則化的幾何解釋**：
- Elastic Net 的約束區域是 **Lasso 的菱形** 和 **Ridge 的圓形** 的混合
- 既有 Lasso 的尖角（產生稀疏解）
- 又有 Ridge 的平滑性（穩定性）

**群組效應 (Grouping Effect)**：
- 當兩個特徵高度相關時
- Elastic Net 傾向於給予它們相似的係數
- 而非像 Lasso 那樣隨機選擇其中一個

**雙重收縮**：
- 係數同時受到 L1 和 L2 的收縮
- L1 負責將不重要係數推向 0（稀疏性）
- L2 負責穩定係數估計（防止過大）

---

## 2. Elastic Net 回歸的數學推導

### 2.1 目標函數

延續 scikit-learn 的參數化形式（截距項 $\beta_0$ 不受懲罰），Elastic Net 回歸的目標是最小化以下損失函數：

$$
L(\boldsymbol{\beta}) = \frac{1}{2n} \| \mathbf{y} - \mathbf{X} \boldsymbol{\beta} \|_2^2 + \alpha \rho \| \boldsymbol{\beta} \|_1 + \frac{\alpha(1-\rho)}{2} \| \boldsymbol{\beta} \|_2^2
$$

展開後：

$$
L(\boldsymbol{\beta}) = \frac{1}{2n} \sum_{i=1}^{n} (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2 + \alpha \rho \sum_{j=1}^{p} |\beta_j| + \frac{\alpha(1-\rho)}{2} \sum_{j=1}^{p} \beta_j^2
$$

> **註**：部分統計文獻省略了殘差平方和前的 $\frac{1}{2n}$ 因子，將目標函數寫為 $\| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2 + \lambda_1 \| \boldsymbol{\beta} \|_1 + \lambda_2 \| \boldsymbol{\beta} \|_2^2$ 。兩者僅差常數倍率 $2n$ ，對應關係為 $\lambda_1 = 2n\alpha\rho$ 與 $\lambda_2 = n\alpha(1-\rho)$ ，不影響模型本質；但在實務上比較 scikit-learn 的 `ElasticNet`（含 $\frac{1}{2n}$ ）與 `Ridge`（不含 $\frac{1}{2n}$ ）時，必須留意相同 $\alpha$ 數值對應的正則化尺度差異。

### 2.2 參數說明

**總正則化強度 $\alpha$ （ `alpha` ）**：
- 控制正則化的總體強度
- $\alpha = 0$ ：無正則化（OLS）
- $\alpha$ 越大：正則化越強，係數越小或為 0

**L1 比例 $\rho$ （ `l1_ratio` ）**：
- 控制 L1 和 L2 的混合比例
- $\rho = 0$ ：純 Ridge 回歸
- $\rho = 1$ ：純 Lasso 回歸
- $\rho = 0.5$ ：L1 和 L2 各佔一半

### 2.3 求解方法

與 Lasso 類似，Elastic Net 目標函數中的 L1 絕對值項在零點不可微分，因此沒有封閉解析解，需要數值最佳化求解：

1. **座標下降法 (Coordinate Descent)**：
   - sklearn 的預設方法
   - 逐個更新係數（搭配軟閾值算子 Soft-Thresholding）
   - 收斂快且穩定

2. **LARS-EN (Least Angle Regression - Elastic Net)**：
   - LARS 的 Elastic Net 擴展
   - 可計算整個正則化路徑

3. **近端梯度法 (Proximal Gradient Method)**：
   - 適合大規模問題
   - 結合梯度下降與近端算子

### 2.4 Elastic Net 的「雙重收縮」效應

**定理 (Zou & Hastie, 2005)**：
在原始論文的無 $\frac{1}{2n}$ 形式中（假設特徵標準化為 $\| \mathbf{x}_j \|_2^2 = 1$ ），目標函數為 $L(\lambda_1, \lambda_2, \boldsymbol{\beta}) = \| \mathbf{y} - \mathbf{X}\boldsymbol{\beta} \|_2^2 + \lambda_1 \| \boldsymbol{\beta} \|_1 + \lambda_2 \| \boldsymbol{\beta} \|_2^2$ 。其直接極小化所得之估計量稱為「樸素 Elastic Net (naive Elastic Net)」 $\hat{\boldsymbol{\beta}}^{\mathrm{naive}}$ ；為補償 L1 與 L2 同時施加所造成的過度收縮（雙重收縮偏差），論文提出將係數乘上縮放校正因子：

$$
\hat{\boldsymbol{\beta}}^{\mathrm{EN}} = (1 + \lambda_2) \hat{\boldsymbol{\beta}}^{\mathrm{naive}}
$$

若改以 scikit-learn 的標準化約定（每欄變異數為 1，即 $\frac{1}{n}\| \mathbf{x}_j \|_2^2 = 1$ ）搭配含 $\frac{1}{2n}$ 的目標函數，等效的 L2 收縮校正因子則為 $1 + \alpha(1-\rho)$ 。

> **注意**：sklearn 的 `ElasticNet` 實作計算的是未經縮放校正的 $\hat{\boldsymbol{\beta}}^{\mathrm{naive}}$ ，並未套用 $(1 + \lambda_2)$ 校正因子（因交叉驗證已直接對預測誤差挑選最佳的 $\alpha$ 與 $\rho$ ）。

**實務意義**：
- 樸素 Elastic Net 對係數同時施加了 L1 與 L2 的雙重收縮
- 在理論推導中，可透過 $(1 + \lambda_2)$ 縮放因子校正 L2 帶來的額外偏差
- 在 sklearn 實作中，直接透過交叉驗證（ `ElasticNetCV` ）選擇最佳 $(\alpha, \rho)$ 即可獲得良好預測精度

---

## 3. 參數選擇：α 與 l1_ratio

### 3.1 參數的作用

**總正則化強度（ $\alpha$ ）**：
- 控制正則化的總體強度
- 類似於 Lasso 和 Ridge 中的 $\alpha$

**L1 比例（ `l1_ratio` ，即 $\rho$ ）**：
- 控制 L1 和 L2 的混合比例
- 決定模型更像 Lasso 還是 Ridge

### 3.2 參數選擇策略

> **前置條件**：以下範例假設訓練集特徵已先行完成標準化（ `X_train_scaled` ），或搭配 `sklearn.pipeline.Pipeline` 使用。

#### 方法 1: ElasticNetCV（推薦）

使用 `ElasticNetCV` 自動搜索最佳 $\alpha$ 和 `l1_ratio` ：

```python
from sklearn.linear_model import ElasticNetCV
import numpy as np

# 定義候選值
alphas = np.logspace(-4, 1, 100)
l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]

# 使用交叉驗證選擇最佳參數（使用已標準化的訓練集特徵）
enet_cv = ElasticNetCV(
    alphas=alphas,
    l1_ratio=l1_ratios,
    cv=5,
    max_iter=10000,
    random_state=42,
    n_jobs=-1
)
enet_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {enet_cv.alpha_:.6f}")
print(f"最佳 l1_ratio: {enet_cv.l1_ratio_:.2f}")
print(f"非零係數數量: {np.sum(enet_cv.coef_ != 0)}")
```

#### 方法 2: 網格搜索

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import ElasticNet

param_grid = {
    'alpha': np.logspace(-4, 1, 50),
    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
}

grid_search = GridSearchCV(
    ElasticNet(max_iter=10000),
    param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print(f"最佳參數: {grid_search.best_params_}")
```

### 3.3 `l1_ratio` 的選擇指南

| `l1_ratio` | 特性 | 適用場景 |
|------------|------|----------|
| 0.1 | 90% Ridge + 10% Lasso | 強多重共線性，需要穩定性 |
| 0.3–0.5 | 平衡混合 | 一般情況，兼顧穩定性與稀疏性 |
| 0.7–0.9 | 70–90% Lasso + 10–30% Ridge | 需要較強的特徵選擇 |
| 0.95–0.99 | 接近純 Lasso | 需要高度稀疏模型但保留一點穩定性 |

**經驗法則**：
- **多重共線性嚴重** → `l1_ratio = 0.1–0.3`
- **需要特徵選擇但特徵相關** → `l1_ratio = 0.5–0.7`
- **需要高度稀疏模型** → `l1_ratio = 0.9–0.99`

### 3.4 參數調優流程

**步驟 1：廣範圍搜索**
```python
# 粗略搜索
alphas_coarse = np.logspace(-3, 2, 20)
l1_ratios_coarse = [0.1, 0.5, 0.9]
```

**步驟 2：細化搜索**
```python
# 根據初步結果細化
alphas_fine = np.logspace(-1, 1, 50)
l1_ratios_fine = [0.3, 0.5, 0.7, 0.8, 0.9]
```

**步驟 3：驗證穩定性**
```python
# 多次執行檢查不同切分下的特徵選擇與預測穩定性
for seed in range(10):
    # 重新切分訓練/測試集並進行標準化、訓練與評估
    pass
```

---

## 4. sklearn 的 Elastic Net 實作

### 4.1 基本使用

```python
from sklearn.linear_model import ElasticNet

# 建立 Elastic Net 模型
enet = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)

# 訓練模型（需先完成特徵標準化）
enet.fit(X_train_scaled, y_train)

# 預測
y_pred = enet.predict(X_test_scaled)

# 查看係數
print(f"截距: {enet.intercept_}")
print(f"係數: {enet.coef_}")
print(f"非零係數數量: {np.sum(enet.coef_ != 0)}")
```

### 4.2 主要參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `alpha` | 總正則化強度 | 1.0 |
| `l1_ratio` | L1 比例（0=Ridge, 1=Lasso；官方建議 `l1_ratio=0` 時改用 `Ridge` 以免座標下降收斂不穩定） | 0.5 |
| `fit_intercept` | 是否計算截距項 | True |
| `max_iter` | 最大迭代次數 | 1000 |
| `tol` | 收斂容忍度 | 1e-4 |
| `positive` | 是否限制係數為正 | False |
| `selection` | 座標下降的選擇策略（ `'cyclic'` 或 `'random'` ） | `'cyclic'` |
| `random_state` | 隨機種子 | None |

### 4.3 ElasticNetCV：自動選擇參數

```python
from sklearn.linear_model import ElasticNetCV

# 定義候選值
alphas = np.logspace(-4, 1, 100)
l1_ratios = np.linspace(0.1, 1.0, 10)

# 使用內建交叉驗證
enet_cv = ElasticNetCV(
    alphas=alphas,
    l1_ratio=l1_ratios,
    cv=5,  # 5-fold 交叉驗證
    max_iter=10000,
    n_jobs=-1,  # 使用所有 CPU
    random_state=42
)

enet_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {enet_cv.alpha_:.6f}")
print(f"最佳 l1_ratio: {enet_cv.l1_ratio_:.2f}")
print(f"選定特徵數: {np.sum(enet_cv.coef_ != 0)}/{len(enet_cv.coef_)}")
```

### 4.4 特徵選擇

```python
# 取得非零係數的特徵
selected_features = X.columns[enet.coef_ != 0]

print(f"\n選定的特徵 ({len(selected_features)} 個):")
for i, (idx, name) in enumerate(zip(np.where(enet.coef_ != 0)[0], 
                                     selected_features)):
    print(f"  {i+1}. {name}: {enet.coef_[idx]:.4f}")
```

---

## 5. Elastic Net vs Lasso vs Ridge 比較

### 5.1 特性對比表

| 特性 | OLS | Ridge (L2) | Lasso (L1) | Elastic Net |
|------|-----|-----------|-----------|-------------|
| 懲罰項 | 無 | $\alpha \sum \beta_j^2$ | $\alpha \sum \lvert \beta_j \rvert$ | $\alpha \left[ \rho \sum \lvert \beta_j \rvert + \frac{1-\rho}{2} \sum \beta_j^2 \right]$ |
| 解的形式 | 解析解 | 解析解 | 數值解 | 數值解 |
| 係數特性 | 無偏但高變異數 | 收縮但非零 | 稀疏（可為 0） | **稀疏且穩定** |
| 特徵選擇 | ✗ | ✗ | ✓ | ✓ |
| 多重共線性 | 敏感 | 穩健 | 不穩定 | **穩健** |
| 群組效應 | ✗ | ✓ | ✗ | **✓（改進）** |
| 特徵數限制 | 無 | 無 | 最多 $n$ | **無** |
| 可解釋性 | 高 | 中 | 高 | **高** |

### 5.2 係數行為比較

**相關特徵的處理**：
- **Ridge**：給予相似的係數（平均效應）
- **Lasso**：隨機選擇其中一個
- **Elastic Net**：傾向於一起選擇或剔除（群組效應）

**範例**：假設 $x_1$ 和 $x_2$ 高度相關（ $r = 0.95$ ）

| 模型 | $\beta_1$ | $\beta_2$ | 行為 |
|------|-----------|-----------|------|
| Ridge | 0.45 | 0.48 | 兩者都保留，係數相近 |
| Lasso | 0.67 | 0.00 | 隨機選擇 $x_1$ |
| Elastic Net | 0.52 | 0.43 | 兩者都保留，係數穩定 |

### 5.3 何時使用 Elastic Net？

**強烈推薦使用 Elastic Net 的場景**：

1. **高度相關的特徵群**：
   - 化工過程中的相關操作變數
   - 例如：不同位置的溫度、壓力測量

2. **特徵數遠大於樣本數（ $p \gg n$ ）**：
   - Lasso 僅能選擇最多 $n$ 個特徵
   - Elastic Net 無此限制

3. **需要穩定的特徵選擇**：
   - 模型需要在不同數據子集上保持一致
   - 用於生產環境的模型

4. **群組特徵選擇**：
   - 相關特徵應該一起進出模型
   - 例如：多個原料濃度指標

**不推薦使用 Elastic Net 的場景**：

1. **特徵完全獨立且重要**：
   - OLS 或 Ridge 即可
   - 無需複雜的混合正則化

2. **需要最大稀疏性**：
   - 純 Lasso 更激進的特徵選擇
   - Elastic Net 的 L2 部分會保留更多特徵

3. **樣本數極少**：
   - 簡單模型更合適
   - 避免過度調參

---

## 6. 化學工程應用案例

### 6.1 多變數反應器建模

**問題背景**：
- 反應器有多個高度相關的操作變數
- 例如：不同區域的溫度、不同催化劑組分
- Lasso 選擇不穩定，Ridge 無法簡化

**Elastic Net 的價值**：
- 識別重要特徵群（群組效應）
- 提供穩定的特徵選擇
- 保持高預測精度

### 6.2 高維光譜數據分析

**問題背景**：
- 近紅外光譜 (NIR)、拉曼光譜等
- 特徵數（波長）遠大於樣本數
- 相鄰波長高度相關

**Elastic Net 的應用**：
- 選擇關鍵波長區域
- 處理高維相關性
- 建立穩健的定量模型

### 6.3 配方優化

**問題背景**：
- 多組分配方設計
- 組分間常具共線約束（如質量分率總和為 1）或存在協同、拮抗交互作用
- 需要識別關鍵組分與交互項組合

**Elastic Net 的優勢**：
- 搭配交互作用項特徵工程（如 `PolynomialFeatures` ）後，可穩定篩選關鍵組分與交互項
- 群組選擇相關組分，處理配方比例共線性
- 簡化配方設計並維持預測穩健性

### 6.4 流程監控與軟測量

**問題背景**：
- 大量過程變數（溫度、壓力、流量等）
- 變數間存在物理相關性
- 需要建立穩健的預測模型

**Elastic Net 的價值**：
- 自動識別關鍵過程變數
- 處理測量間的相關性
- 提供穩定可靠的預測

---

## 7. 實戰案例：化學反應器產率預測

### 7.1 案例背景

本案例使用模擬的化學反應數據建立 Elastic Net 回歸模型，展示混合正則化的核心優勢：**穩定的特徵選擇** + **處理多重共線性**。

**數據設計（ $n = 500$ 樣本）**：
- **4 個重要特徵**： `Temperature_C` （溫度，80–120 °C）、 `Pressure_bar` （壓力，1–5 bar）、 `Catalyst_wt%` （催化劑濃度，0.5–2.5 wt%）、 `Time_min` （反應時間，30–180 min）— 真實影響產率
- **2 組高度相關特徵**（由溫度與壓力加入微小測量雜訊衍生，用於測試群組效應）：
  - **溫度相關組**： `T1_inlet_C` （入口溫度）、 `T2_outlet_C` （出口溫度）— 兩者間相關係數 $r = 0.9711$ （與主溫度 $r \approx 0.99$ ）
  - **壓力相關組**： `P1_inlet_bar` （入口壓力）、 `P2_outlet_bar` （出口壓力）— 兩者間相關係數 $r = 0.9915$ （與主壓力 $r \approx 1.00$ ）
- **2 個冗餘特徵**： `Stirring_Speed_rpm` （攪拌速度，200–500 rpm）、 `pH` （6.0–8.0）— 不影響產率

**真實模型**：

$$
\mathrm{Yield} = 50 + 0.6\,T + 3.5\,P + 5.0\,C + 0.08\,t + \epsilon
$$

其中 $\epsilon \sim \mathcal{N}(0, 3^2)$ 為隨機雜訊（不可約誤差標準差 $\sigma = 3.0$ ）。

> **註**：本教學模擬案例採用純線性疊加公式產生合成指標 `Yield_%` （範圍約 106.6 ~ 162.2，可視為相對於基準值的相對產率指數），重點在於驗證正則化演算法於多重共線性下的係數行為。

**目標**：驗證 Elastic Net 能否穩定地處理高度相關特徵群組並有效抑制共線性導致的係數震盪。

---

### 7.2 探索性數據分析

#### 數據概覽

模擬數據生成完成，共 **500 筆樣本、10 個特徵**：

```
======================================================================
樣本數: 500
特徵數: 10
======================================================================

數據前5行:
   Temperature_C  Pressure_bar  Catalyst_wt%    Time_min  T1_inlet_C  \
0      94.981605      3.792647      0.870266  107.862268   93.225640
1     118.028572      3.144385      1.583802  101.877282  116.374812
2     109.279758      2.238110      2.245892   33.846310  108.826800
3     103.946339      4.255180      1.964450   81.187174  104.681070
4      86.240746      3.738925      2.113122   87.029343   88.067915

   T2_outlet_C  P1_inlet_bar  P2_outlet_bar  Stirring_Speed_rpm        pH  \
0    93.665372      3.979743       3.763792          379.789786  6.787271
1   117.421120      3.183347       3.066010          354.112357  6.946871
2   106.588016      2.151281       2.411604          286.455358  7.709095
3   102.307824      4.308643       4.169503          201.939307  6.680009
4    85.288304      3.475350       3.683370          348.871767  7.739299

      Yield_%
0  131.281842
1  147.973625
2  137.196292
3  138.831626
4  129.537446
```

**摘要統計**（ `Yield_%` 範圍：106.59 ~ 162.19，均值 136.09）：

```
       Temperature_C  Pressure_bar  Catalyst_wt%    Time_min    Yield_%
count     500.000000    500.000000    500.000000  500.000000  500.000000
mean       99.942468      2.927806      1.535116  104.471473  136.091616
std        11.947536      1.141974      0.594386   43.051478    9.771916
min        80.202463      1.018528      0.509880   30.482740  106.589968
25%        89.651188      1.916397      0.982456   66.161141  129.529184
50%       100.526550      2.887286      1.579477  106.333701  136.417618
75%       110.244995      3.905347      2.054688  140.606438  142.743303
max       119.718592      4.998871      2.498827  179.752127  162.186805
```

**相關特徵組相關性驗證**：
```
  T1_inlet 與 T2_outlet 相關係數: 0.9711
  P1_inlet 與 P2_outlet 相關係數: 0.9915
✓ 兩組特徵都高度相關（r > 0.9），符合設計要求
```

---

#### 特徵與產率的相關性

```
======================================================================
特徵與產率的 Pearson 相關係數（絕對值排序）
======================================================================
  Temperature_C       : 0.719053  ← 重要特徵（溫度）
  T1_inlet_C          : 0.708181  ← 相關特徵（入口溫度）
  T2_outlet_C         : 0.706334  ← 相關特徵（出口溫度）
  Pressure_bar        : 0.413763  ← 重要特徵（壓力）
  P2_outlet_bar       : 0.413615  ← 相關特徵（出口壓力）
  P1_inlet_bar        : 0.410019  ← 相關特徵（入口壓力）
  Catalyst_wt%        : 0.351872  ← 重要特徵（催化劑）
  Time_min            : 0.347563  ← 重要特徵（時間）
  Stirring_Speed_rpm  : 0.011980  ← 冗餘特徵
  pH                  : 0.007587  ← 冗餘特徵
```

**觀察結果**（上表依 Pearson 相關係數**絕對值**排序）：
- ✓ **溫度群組相關性最高**： `Temperature_C` （0.7191）與其衍生的 `T1_inlet_C` （0.7082）、 `T2_outlet_C` （0.7063）與產率呈強正相關
- ✓ **壓力群組次之，催化劑與時間亦呈顯著正相關**： `Pressure_bar` （0.4138）及其衍生的 `P2_outlet_bar` （0.4136）、 `P1_inlet_bar` （0.4100）緊隨其後；另兩個重要特徵 `Catalyst_wt%` （0.3519）與 `Time_min` （0.3476）相關性同樣明顯
- ✓ **冗餘特徵相關性接近 0**： `Stirring_Speed_rpm` （實際值 $-0.0120$ ）與 `pH` （ $+0.0076$ ）幾乎與產率無關

#### 相關性矩陣熱力圖

![相關性矩陣](outputs/P3_Unit10_ElasticNet_Regression/figs/correlation_matrix.png)

**關鍵發現**：
- **溫度群組高度共線**：主變數 `Temperature_C` 與 `T1_inlet_C` / `T2_outlet_C` 的相關係數高達 $r = 0.99$ （精確值 0.9867 / 0.9869），而 `T1_inlet_C` 與 `T2_outlet_C` 之間相關係數為 $r = 0.97$ （精確值 0.9711）
- **壓力群組幾乎完全共線**：主變數 `Pressure_bar` 與 `P1_inlet_bar` / `P2_outlet_bar` 的相關係數在圖中四捨五入達 $r = 1.00$ （精確值 0.9962 / 0.9958）， `P1_inlet_bar` 與 `P2_outlet_bar` 之間相關係數為 $r = 0.99$ （精確值 0.9915）
- **與產率的符號關係**：由最底列 `Yield_%` 可見 `Stirring_Speed_rpm` 為微弱負相關（ $-0.01$ ）， `pH` 為微弱正相關（ $+0.01$ ），而溫度與壓力兩組高度共線區塊正是後續測試多重共線性與群組效應的核心所在

#### 相關特徵組散點圖

![相關特徵組](outputs/P3_Unit10_ElasticNet_Regression/figs/correlated_feature_groups.png)

兩組特徵都呈現極明顯的正線性關係，符合高相關性設計；其中壓力組（右圖， $r = 0.9915$ ）因疊加的測量雜訊相對於變數範圍較小，散點比溫度組（左圖， $r = 0.9711$ ）更緊密集中於對角線附近。

---

### 7.3 數據預處理

#### 特徵與目標變數分離

```
======================================================================
數據分離完成
======================================================================
特徵矩陣 X: (500, 10)
目標變數 y: (500,)

特徵列表:
  1. Temperature_C
  2. Pressure_bar
  3. Catalyst_wt%
  4. Time_min
  5. T1_inlet_C
  6. T2_outlet_C
  7. P1_inlet_bar
  8. P2_outlet_bar
  9. Stirring_Speed_rpm
  10. pH
```

#### 訓練集 / 測試集切分（80% / 20%）

```
======================================================================
訓練集/測試集切分完成
======================================================================
訓練集: X_train (400, 10), y_train (400,)
測試集: X_test  (100, 10), y_test  (100,)
切分比例: 80% / 20%
```

#### 特徵標準化（Z-score）

Elastic Net 的懲罰項對所有係數一視同仁，**必須先進行標準化**，否則懲罰效果因特徵尺度不同而不均勻。

```
======================================================================
特徵標準化完成
======================================================================
標準化後訓練集: (400, 10)
標準化後測試集: (100, 10)

標準化統計（訓練集）:
  均值: 0.000000 (應接近 0)  ✓
  標準差: 1.000000 (應接近 1)  ✓
```

---

### 7.4 ElasticNetCV 參數選擇

使用 5-Fold 交叉驗證自動搜索最佳 $\alpha$ 和 `l1_ratio` ：

```
======================================================================
ElasticNetCV 交叉驗證結果
======================================================================
最佳 α (總正則化強度): 0.047508
最佳 l1_ratio (L1比例): 0.99
  → L1 懲罰權重: 99%
  → L2 懲罰權重: 1%
測試的 α 範圍: [0.000100, 10.000000]
測試的 l1_ratio 範圍: [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
選定特徵數: 8/10
======================================================================
```

**解讀**：
- **最佳混合比例（ `l1_ratio = 0.99` ）**：非常接近 Lasso（ `1.0` ），說明在此數據集中以 L1 稀疏懲罰為主導、輔以 1% L2 正則化即可取得最低交叉驗證誤差
- **最佳正則化強度（ $\alpha = 0.047508$ ）**：溫和偏中度的總正則化強度
- **選定 8/10 特徵**：自動將 2 個特徵的係數壓縮至精確為 0

---

### 7.5 Elastic Net 模型訓練

使用最佳參數訓練最終模型：

```
✓ Elastic Net 模型訓練完成

截距 (β₀): 136.3626

回歸係數 (β):
  Temperature_C       :   5.4130  [✓ 保留]  ← 重要特徵
  Pressure_bar        :   4.0443  [✓ 保留]  ← 重要特徵
  Catalyst_wt%        :   3.0789  [✓ 保留]  ← 重要特徵
  Time_min            :   3.5755  [✓ 保留]  ← 重要特徵
  T1_inlet_C          :   0.9898  [✓ 保留]  ← 溫度組
  T2_outlet_C         :   0.5501  [✓ 保留]  ← 溫度組
  P1_inlet_bar        :   0.0000  [✗ 剔除]  ← 壓力組
  P2_outlet_bar       :   0.0000  [✗ 剔除]  ← 壓力組
  Stirring_Speed_rpm  :   0.0502  [✓ 保留]  ← 冗餘特徵（極小係數）
  pH                  :  -0.1628  [✓ 保留]  ← 冗餘特徵（極小係數）
```

**標準化空間真實係數檢驗**：
因訓練前已進行 Z-score 標準化，理論上各真實特徵的標準化係數約為 $\beta_j^{\mathrm{std}} = \beta_j^{\mathrm{true}} \cdot \sigma_{x_j}$ ：
- **溫度總效應**：理論值 $0.6 \times 11.94 \approx 7.16$ ；模型將此效應分攤於 `Temperature_C` （5.41）+ `T1_inlet_C` （0.99）+ `T2_outlet_C` （0.55）= **6.95**，高度吻合
- **壓力總效應**：理論值 $3.5 \times 1.14 \approx 3.99$ ；模型剔除共線的 `P1/P2` 後， `Pressure_bar` 係數為 **4.04**，精準還原真實效應
- **催化劑與時間**：理論值分別約 **2.97** 與 **3.44**，模型估計值為 **3.08** 與 **3.58**，誤差極小

---

### 7.6 群組效應驗證

```
======================================================================
群組效應觀察
======================================================================
溫度相關組:
  T1_inlet:    0.9898
  T2_outlet:   0.5501
  → 兩者都保留，係數差異: 0.4397
  ✓ 展現群組效應（傾向一起選擇）

壓力相關組:
  P1_inlet:    0.0000
  P2_outlet:   0.0000
  → 兩者都剔除
  ✓ 展現群組效應（傾向一起剔除）
======================================================================
```

**重要發現**：
1. **溫度組（ `T1_inlet_C` / `T2_outlet_C` ）**：兩者都被保留，係數同為正值且相對接近（0.99 vs 0.55）
2. **壓力組（ `P1_inlet_bar` / `P2_outlet_bar` ）**：因與 `Pressure_bar` 近乎完全共線（ $r \approx 1.00$ ），兩者同時被壓縮歸零
3. ✓ **驗證群組效應**：高度相關的特徵傾向一起保留或一起剔除

#### 係數視覺化（按特徵類型分組）

![Elastic Net 係數](outputs/P3_Unit10_ElasticNet_Regression/figs/elastic_net_coefficients_grouped.png)

**圖例說明**：
- **深綠色**：重要特徵（4 個基礎操作參數）
- **橘色**：溫度相關組（ `T1_inlet_C` 、 `T2_outlet_C` ）
- **藍色**：壓力相關組（ `P1_inlet_bar` 、 `P2_outlet_bar` ）
- **灰色**：冗餘特徵（ `Stirring_Speed_rpm` 、 `pH` ）

**觀察**：
- 4 個重要特徵係數明顯最大（3.08 ~ 5.41）
- 溫度組兩者均為正向保留（橘色長條）
- 壓力組兩者係數皆為 0（因此圖中無藍色長條顯示）
- 冗餘特徵係數極接近零（ `Stirring_Speed_rpm` 為 +0.05， `pH` 為 -0.16），對預測貢獻微乎其微

---

### 7.7 四模型性能比較

比較 Elastic Net（ $\alpha = 0.0475$ , `l1_ratio = 0.99` ）、Lasso（ $\alpha = 0.0475$ ）、Ridge（ $\alpha = 0.0475$ ）與 OLS 四種模型：

```
====================================================================================================
四種模型性能比較
====================================================================================================
      Model  MAE_Train  MAE_Test  RMSE_Train  RMSE_Test  R²_Train  R²_Test  Non-zero Coefs
Elastic Net   2.231685  2.568798    2.766200   3.242156  0.923670 0.858028               8
      Lasso   2.231510  2.567605    2.766107   3.239150  0.923675 0.858291               8
      Ridge   2.214097  2.574962    2.747999   3.270812  0.924671 0.855507              10
        OLS   2.213293  2.574127    2.747917   3.270671  0.924676 0.855520              10
====================================================================================================
```

**解讀**：
- **Elastic Net vs Lasso**：因交叉驗證選出的 `l1_ratio = 0.99` 極接近純 Lasso，兩者預測性能與非零特徵數（8/10）幾乎一致
- **Elastic Net / Lasso vs Ridge / OLS**：Elastic Net 與 Lasso 在測試集上具有較低的 RMSE（3.24 vs 3.27）與較高的 $R^2$ （0.858 vs 0.856），同時自動剔除 2 個高度共線特徵，泛化能力與模型簡潔度均更佳
- **為何 Ridge 與 OLS 幾乎相同？** 因為實驗中直接將 Elastic Net 的 $\alpha = 0.0475$ 套用於 `Ridge` ，而 scikit-learn 的 `Ridge` 損失函數未除以 $2n$ （ $2n = 800$ ），使 $\alpha = 0.0475$ 對 Ridge 而言正則化極為微弱（等效於縮放後僅約 $5.9 \times 10^{-5}$ ），幾乎退化為 OLS

#### 四種模型係數詳細比較

各特徵在四種模型下的回歸係數（標準化特徵空間）：

```
====================================================================================================
四種模型係數比較
====================================================================================================
           Feature  Elastic Net     Lasso     Ridge       OLS
     Temperature_C     5.413003  5.609238  5.604270  5.662285
      Pressure_bar     4.044308  4.045958  8.455195  8.784253
      Catalyst_wt%     3.078906  3.078916  3.123939  3.123942
          Time_min     3.575451  3.575534  3.649496  3.651435
        T1_inlet_C     0.989845  0.892710  0.875589  0.845843
       T2_outlet_C     0.550137  0.450675  0.521258  0.493227
      P1_inlet_bar     0.000000  0.000000 -2.350479 -2.527938
     P2_outlet_bar     0.000000  0.000000 -2.023519 -2.175332
Stirring_Speed_rpm     0.050163  0.051257  0.136256  0.138921
                pH    -0.162845 -0.162677 -0.221519 -0.221921
====================================================================================================
```

**關鍵對比分析**：

| 特徵 | Elastic Net | Lasso | Ridge (弱正則化) | OLS |
|------|-------------|-------|------------------|-----|
| `Pressure_bar` | **4.04** | **4.05** | 8.46 (膨脹) | 8.78 (膨脹) |
| `P1_inlet_bar` | **0.00** (剔除) | **0.00** (剔除) | -2.35 (負值抵消) | -2.53 (負值抵消) |
| `P2_outlet_bar` | **0.00** (剔除) | **0.00** (剔除) | -2.02 (負值抵消) | -2.18 (負值抵消) |
| `T1_inlet_C` | 0.99 | 0.89 | 0.88 | 0.85 |
| `T2_outlet_C` | 0.55 | 0.45 | 0.52 | 0.49 |

> **多重共線性震盪解析**：壓力組（ `Pressure_bar` 、 `P1_inlet_bar` 、 `P2_outlet_bar` ）彼此相關係數高達 $r \approx 0.996$ 。在 OLS 與弱正則化 Ridge 中，為了擬合訓練集中的微小雜訊，模型出現典型的共線性變異數膨脹：`Pressure_bar` 係數被拉高至真實標準化效應（約 4.0）的兩倍以上（8.46 ~ 8.78），同時將 `P1_inlet_bar` 與 `P2_outlet_bar` 拉為顯著負值（-2.02 ~ -2.53），以維持三者淨和仍約為 $4.08$ 。反觀 Elastic Net 與 Lasso 藉由 L1 懲罰直接將多餘的 `P1/P2` 歸零，讓 `Pressure_bar` 穩定還原為 4.04，大幅改善係數的物理解釋性！

#### 四模型係數並排比較

![四模型係數比較](outputs/P3_Unit10_ElasticNet_Regression/figs/model_comparison_coefficients.png)

**圖中標記**：
- **紅框**：溫度相關組（ `T1_inlet_C` 、 `T2_outlet_C` ）
- **藍框**：壓力相關組（ `P1_inlet_bar` 、 `P2_outlet_bar` ）

**關鍵觀察**：
1. **Elastic Net（左上橘色）**：保留溫度組並將高度共線的壓力組同時歸零，4 個核心特徵係數比例最貼近真實模型
2. **Lasso（右上藍色）**：因本例 `l1_ratio = 0.99` ，係數分布與 Elastic Net 非常相近
3. **Ridge（左下綠色）**：保留全部 10 個特徵；因本實驗沿用 $\alpha = 0.0475$ 致正則化極弱，仍可見 `Pressure_bar` 大幅膨脹且 `P1/P2` 為負值（若改用 `RidgeCV` 選擇較大 $\alpha$ 則可有效壓平膨脹）
4. **OLS（右下灰色）**：無正則化，共線性引起的正負係數抵消膨脹現象最嚴重

**相關特徵組係數數值比較**：

*溫度組（ `T1_inlet_C` vs `T2_outlet_C` ）：*
- Elastic Net：T1 = 0.9898, T2 = 0.5501 → 兩者同向保留，係數差異 0.4397（展現群組保留效應）
- Lasso：T1 = 0.8927, T2 = 0.4507 → 兩者同向保留，係數差異 0.4420
- Ridge（弱正則化）：T1 = 0.8756, T2 = 0.5213 → 兩者保留，係數差異 0.3543
- OLS：T1 = 0.8458, T2 = 0.4932 → 兩者保留，係數差異 0.3526（因資料對稱生成而非正則化群組效應）

*壓力組（ `P1_inlet_bar` vs `P2_outlet_bar` ）：*
- Elastic Net：P1 = 0.0000, P2 = 0.0000 → 兩者同時剔除（消除共線膨脹）
- Lasso：P1 = 0.0000, P2 = 0.0000 → 兩者同時剔除
- Ridge（弱正則化）：P1 = -2.3505, P2 = -2.0235 → 兩者呈負值以抵消膨脹的 `Pressure_bar` （8.4552）
- OLS：P1 = -2.5279, P2 = -2.1753 → 兩者呈更大負值以抵消膨脹的 `Pressure_bar` （8.7843）

---

### 7.8 正則化路徑分析

![正則化路徑](outputs/P3_Unit10_ElasticNet_Regression/figs/regularization_path.png)

**路徑細節觀察（固定 `l1_ratio = 0.99` ）**：
- **極小 $\alpha$ 區域（ $\alpha \approx 10^{-4}$ ）**：所有 10 個係數均接近 OLS 解，可明顯看到 `Pressure_bar` （橘色線）高達 ~8.78，而 `P1_inlet_bar` （粉紅線）與 `P2_outlet_bar` （灰色線）呈現負值（-2.53 與 -2.18）
- **共線壓力組率先歸零（ $\alpha \approx 0.009$ ）**：隨著 $\alpha$ 增加， `P1_inlet_bar` （粉紅線）與 `P2_outlet_bar` （灰色線）**同步且最快歸零**，同一區間內 `Pressure_bar` （橘色線）迅速從 8.78 收斂回真實標準化效應 ~4.05，這完美解釋了為何在最佳 $\alpha = 0.0475$ （紅色虛線）處被剔除的是 `P1/P2`
- **冗餘特徵歸零區間（ $\alpha \approx 0.1 \sim 0.2$ ）**： `Stirring_Speed_rpm` （黃綠線）與 `pH` （青色線）係數原本就很小，於最佳 $\alpha = 0.0475$ 右側的 $\alpha \approx 0.1 \sim 0.2$ 陸續歸零
- **溫度相關組同步收縮（群組效應）**： `T1_inlet_C` （紫色線）與 `T2_outlet_C` （棕色線）在整個路徑中維持同向平滑變化（於 `Temperature_C` 藍線開始大幅收縮時先略微承接部分權重，再分別於 $\alpha \approx 3.8 \sim 6.5$ 歸零）
- **全數歸零**：當 $\alpha > 8$ 時，包含最強特徵 `Temperature_C` （藍色線）在內的所有係數皆被壓縮至 0

---

### 7.9 預測評估

#### Parity Plot（實際值 vs 預測值）

![Parity Plot](outputs/P3_Unit10_ElasticNet_Regression/figs/parity_plot_elastic_net.png)

**模型性能**：
- **訓練集**： $R^2 = 0.9237$ , $\mathrm{RMSE} = 2.7662$
- **測試集**： $R^2 = 0.8580$ , $\mathrm{RMSE} = 3.2422$
- **對照理論誤差下界**：因模擬資料加入的隨機雜訊標準差為 $\sigma = 3.0$ （不可約誤差下界），測試集 $\mathrm{RMSE} = 3.2422$ 已極接近理論最佳精度 `3.0` ；且散點均勻分布於紅色對角虛線兩側，無系統性偏差或明顯過擬合

---

### 7.10 交叉驗證穩定性

針對訓練集（400 筆樣本）執行 5-Fold 交叉驗證，評估模型在不同資料子集上的穩定性：

![交叉驗證](outputs/P3_Unit10_ElasticNet_Regression/figs/cross_validation.png)

```
======================================================================
5-Fold 交叉驗證結果
======================================================================
RMSE:
  各折結果: [2.7479, 2.6511, 3.0344, 2.9411, 2.8806]
  平均值: 2.8510
  標準差: 0.1365

R²:
  各折結果: [0.9224, 0.9330, 0.9201, 0.9134, 0.8967]
  平均值: 0.9171
  標準差: 0.0120

======================================================================
穩定性評估
======================================================================
✓ 模型非常穩定（R² 標準差 < 0.02）
```

**結論**：
- 5 折交叉驗證的 RMSE（2.65 ~ 3.03，均值 2.8510）與 $R^2$ （0.897 ~ 0.933，均值 0.9171）表現高度一致，標準差極小（ $R^2$ 標準差僅 0.0120）
- 註：因 5-Fold CV 係於訓練集上執行，平均 $R^2$ （0.9171）略高於獨立測試集（0.8580，僅 100 筆樣本之抽樣變異），兩者均顯示模型具優良穩定性

---

### 7.11 穩定性測試：Elastic Net vs Lasso

進行 10 次不同隨機切分（固定最佳 $\alpha = 0.0475$ 與 `l1_ratio = 0.99` ），比較 Elastic Net 和 Lasso 的特徵選擇穩定性：

```
執行特徵選擇穩定性測試（10次隨機切分）...

Trial 1/10: Elastic Net 選擇 8/10, Lasso 選擇 8/10
Trial 2/10: Elastic Net 選擇 6/10, Lasso 選擇 6/10
Trial 3/10: Elastic Net 選擇 7/10, Lasso 選擇 6/10
Trial 4/10: Elastic Net 選擇 7/10, Lasso 選擇 7/10
Trial 5/10: Elastic Net 選擇 7/10, Lasso 選擇 7/10
Trial 6/10: Elastic Net 選擇 5/10, Lasso 選擇 5/10
Trial 7/10: Elastic Net 選擇 6/10, Lasso 選擇 5/10
Trial 8/10: Elastic Net 選擇 6/10, Lasso 選擇 6/10
Trial 9/10: Elastic Net 選擇 6/10, Lasso 選擇 6/10
Trial 10/10: Elastic Net 選擇 6/10, Lasso 選擇 6/10
```

**特徵選擇穩定性統計（10 次試驗）**：

```
==========================================================================================
特徵選擇穩定性比較（10次試驗）
==========================================================================================
           Feature  Elastic Net (%)  Lasso (%)  Difference
     Temperature_C            100.0      100.0         0.0
      Pressure_bar            100.0      100.0         0.0
      Catalyst_wt%            100.0      100.0         0.0
          Time_min            100.0      100.0         0.0
        T1_inlet_C            100.0       90.0        10.0
       T2_outlet_C             30.0       20.0        10.0
      P1_inlet_bar              0.0        0.0         0.0
     P2_outlet_bar             10.0       10.0         0.0
Stirring_Speed_rpm             20.0       20.0         0.0
                pH             80.0       80.0         0.0
==========================================================================================
```

**相關特徵組穩定性分析**：
- **溫度相關組（ `T1_inlet_C` vs `T2_outlet_C` ）**：Elastic Net 為 T1 = 100%、T2 = 30%（差距 70%）；Lasso 為 T1 = 90%、T2 = 20%（差距 70%）。Elastic Net 在 `T1_inlet_C` 與 `T2_outlet_C` 的保留率皆比 Lasso 高出 10%
- **壓力相關組（ `P1_inlet_bar` vs `P2_outlet_bar` ）**：兩模型結果一致，P1 = 0%、P2 = 10%（差距 10%），整體幾乎皆被穩定剔除

![穩定性比較](outputs/P3_Unit10_ElasticNet_Regression/figs/stability_comparison.png)

**圖例說明**：
- **紅框**：溫度相關組（ `T1_inlet_C` 、 `T2_outlet_C` ）
- **藍框**：壓力相關組（ `P1_inlet_bar` 、 `P2_outlet_bar` ）
- **橘色柱**：Elastic Net 選擇頻率
- **藍色柱**：Lasso 選擇頻率

**結論與進階解讀**：
- **核心特徵（ `Temperature_C` , `Pressure_bar` , `Catalyst_wt%` , `Time_min` ）**：兩模型於 10 次切分中皆達到 100% 穩定選入
- **為何兩模型差距不大？** 因為本例交叉驗證選出的 `l1_ratio = 0.99` 含有 99% L1 權重，已極度接近純 Lasso；若將 `l1_ratio` 調降至 `0.3–0.5` ，Elastic Net 的群組保留與穩定性優勢會更加顯著
- **為何冗餘特徵 `pH` 有 80% 選入率？** 在此固定 500 筆模擬資料集中， `pH` 碰巧帶有微小抽樣偽相關（係數約 `-0.16` ），且最佳 $\alpha = 0.0475$ 小於 `pH` 的歸零門檻（從 7.8 節路徑圖可知約需 $\alpha \approx 0.2$ 才會歸零），但其實際係數極小，不影響預測精度

---

### 7.12 新操作條件預測

使用訓練好的 Elastic Net 模型預測 3 種新操作條件的產率：

![新條件預測](outputs/P3_Unit10_ElasticNet_Regression/figs/new_conditions_predictions.png)

```
======================================================================
新操作條件預測結果
======================================================================
條件      溫度(°C)  壓力(bar)   催化劑(wt%)  時間(min)   預測產率(%)
條件 1    95.0      2.5         1.5          90          130.27
條件 2    110.0     4.0         2.0          150         151.79
條件 3    100.0     3.0         1.8          120         138.96
======================================================================
```

**預測結果與理論無雜訊期望值對照**：

| 操作條件 | 定位說明 | 理論期望值（無雜訊） | 模型預測值 | 預測誤差 |
|----------|----------|----------------------|------------|----------|
| **條件 1（Moderate）** | 溫和低負荷條件 | 130.45% | **130.27%** | -0.18% |
| **條件 2（High Load）** | 高溫高壓高負荷條件 | 152.00% | **151.79%** | -0.21% |
| **條件 3（Optimal）** | 兼顧安全、能耗與產率的平衡建議條件 | 139.10% | **138.96%** | -0.14% |

三組新操作條件的預測值與真實無雜訊公式之誤差均小於 **0.25%**，展現出優異的泛化預測準確度。

---

### 7.13 模型持久化

```
✓ Elastic Net 模型已儲存至: 
  d:\MyGit\ChemE-3590\Part_3\Unit10\outputs\P3_Unit10_ElasticNet_Regression\models\elastic_net_model.pkl

✓ 標準化器已儲存至: 
  d:\MyGit\ChemE-3590\Part_3\Unit10\outputs\P3_Unit10_ElasticNet_Regression\models\scaler.pkl

✓ 模型資訊已儲存至: 
  d:\MyGit\ChemE-3590\Part_3\Unit10\outputs\P3_Unit10_ElasticNet_Regression\models\model_info.json

✓ 訓練數據已儲存至: 
  d:\MyGit\ChemE-3590\Part_3\Unit10\outputs\P3_Unit10_ElasticNet_Regression\models\training_data.csv

✓ 模型載入測試成功，測試預測 R²: 0.8580
```

所有模型與數據已成功持久化，可供未來載入推論與重現分析使用。

---

### 7.14 案例總結與建議

#### 核心發現

1. **混合正則化效果**：
   - 最佳參數： $\alpha = 0.0475$ , `l1_ratio = 0.99`
   - 選定 8/10 特徵，自動剔除 2 個與主壓力高度共線的壓力組特徵（ `P1_inlet_bar` 、 `P2_outlet_bar` ），同時將 2 個獨立冗餘特徵（ `Stirring_Speed_rpm` 、 `pH` ）壓縮至接近零
   - `l1_ratio` 接近 1 說明本資料集以 L1 稀疏篩選為主導即可有效消除共線性膨脹

2. **群組效應與共線性抑制驗證**：
   - ✓ **溫度組（ `T1_inlet_C` / `T2_outlet_C` ）**：兩者同向保留並共同分攤部分溫度效應
   - ✓ **壓力組（ `P1_inlet_bar` / `P2_outlet_bar` ）**：兩者同步歸零，成功避免 OLS 中 `Pressure_bar` 膨脹至 8.78 與 `P1/P2` 變為負值的係數震盪現象
   - ✓ 高度相關的特徵傾向於一起進出模型

3. **模型性能**：
   - 測試集 $R^2 = 0.8580$ , $\mathrm{RMSE} = 3.2422$ （極接近理論雜訊下界 $\sigma = 3.0$ ）
   - 測試集預測表現優於未調參之 OLS / 弱正則化 Ridge（ $\mathrm{RMSE} = 3.271$ ）
   - 訓練集 5-Fold 交叉驗證 $R^2 = 0.9171 \pm 0.0120$ （非常穩定）

4. **穩定性**：
   - 5-Fold CV 的 $R^2$ 標準差 $< 0.02$ （極佳）
   - 4 個核心操作特徵在 10 次隨機切分中 100% 穩定選入
   - 次要共線特徵（ `T2_outlet_C` 、 `P2_outlet_bar` ）選入率較低，如實反映其物理冗餘性

#### 實務建議

**何時使用 Elastic Net**：
1. ✓ 特徵高度相關（如本案例中的溫度/壓力多測點群組）
2. ✓ 需要穩定的特徵選擇（多次執行結果一致）
3. ✓ 需要兼顧特徵選擇與係數穩定性
4. ✓ 特徵數大於樣本數（ $p > n$ ，Elastic Net 無特徵數上限）

**操作要點**：
1. **必須標準化**：Elastic Net 對特徵尺度敏感
2. **使用 `ElasticNetCV`**：自動搜索最佳 $\alpha$ 和 `l1_ratio`
3. **檢查穩定性**：多次隨機切分驗證特徵選擇一致性
4. **解讀 `l1_ratio`**：
   - `l1_ratio` → 1：接近 Lasso（強特徵選擇）
   - `l1_ratio` → 0：接近 Ridge（穩定性優先；若純 L2 建議改用 `Ridge` ）
   - 0.3–0.7：平衡混合

**局限性**：
- 需要調整兩個超參數（ $\alpha$ 與 `l1_ratio` ）
- 計算成本較單獨的 Lasso 或 Ridge 高
- 當 `l1_ratio` 接近 0 或 1 時，Elastic Net 趨近於 Ridge 或 Lasso

#### 化工領域應用啟示

本案例展示了 Elastic Net 在化工數據建模中的典型應用場景：

1. **多測點變數**：反應器不同位置的溫度、壓力測量（高度相關）
2. **群組特徵選擇**：相關測點傾向一起保留或剔除，避免 OLS 係數正負抵消膨脹
3. **穩定預測模型**：交叉驗證標準差小，適合實際部署
4. **自動特徵篩選**：從 10 個特徵中自動剔除冗餘共線測點，精簡感測器維度

**建議工作流程**：
1. EDA → 識別高度相關特徵組
2. `ElasticNetCV` （搭配 `StandardScaler` / `Pipeline` ）→ 自動選擇 $\alpha$ 和 `l1_ratio`
3. 穩定性測試 → 多次切分驗證特徵選擇一致性
4. 模型比較 → 與 Lasso、Ridge（使用 `RidgeCV` 獨立調參）、OLS 對比
5. 交叉驗證 → 評估泛化能力
6. 持久化 → 保存模型與標準化器供生產使用

---

## 8. Elastic Net 的優勢與限制

### 8.1 優勢

1. **兼具 Lasso 和 Ridge 的優點**：
   - 特徵選擇能力（L1）
   - 穩定性（L2）

2. **群組效應 (Grouping Effect)**：
   - 傾向於一起選擇相關特徵
   - 避免隨機選擇

3. **處理多重共線性**：
   - 比 Lasso 更穩健
   - 相關特徵不會互相排斥

4. **突破特徵數限制**：
   - 當 $p > n$ 時，可選擇超過 $n$ 個特徵
   - Lasso 有此限制

5. **穩定的特徵選擇**：
   - 對數據擾動不敏感
   - 適合生產環境

### 8.2 限制

1. **需要調整兩個超參數**：
   - $\alpha$ 和 `l1_ratio`
   - 增加計算複雜度

2. **計算成本較高**：
   - 比單獨的 Lasso 或 Ridge 慢
   - 需要搜索參數空間

3. **解釋稍複雜**：
   - 混合正則化不如單一正則化直觀
   - 需要解釋 `l1_ratio` 的作用

4. **仍需特徵標準化**：
   - 與 Lasso 和 Ridge 一樣
   - 必須標準化特徵

### 8.3 改進與擴展

1. **Adaptive Elastic Net**：
   - 對不同特徵使用不同權重
   - 改善特徵選擇的一致性

2. **Group Elastic Net**：
   - 對預定義的特徵組進行整體懲罰
   - 適合結構化特徵

3. **Sparse Group Elastic Net**：
   - 組間和組內雙重稀疏性
   - 更靈活的特徵選擇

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

# 檢查特徵間的相關性
correlation_matrix = df.corr()
print(correlation_matrix['target'].sort_values(ascending=False))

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

# Elastic Net 必須進行特徵標準化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 步驟 3: 選擇最佳參數

```python
from sklearn.linear_model import ElasticNetCV

# 定義候選值
alphas = np.logspace(-4, 1, 100)
l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]

# 使用交叉驗證選擇最佳參數
enet_cv = ElasticNetCV(
    alphas=alphas,
    l1_ratio=l1_ratios,
    cv=5,
    max_iter=10000,
    n_jobs=-1,
    random_state=42
)
enet_cv.fit(X_train_scaled, y_train)

print(f"最佳 α: {enet_cv.alpha_:.6f}")
print(f"最佳 l1_ratio: {enet_cv.l1_ratio_:.2f}")
print(f"選定特徵數: {np.sum(enet_cv.coef_ != 0)}/{len(enet_cv.coef_)}")
```

### 步驟 4: 訓練最終模型

```python
from sklearn.linear_model import ElasticNet

# 使用最佳參數訓練模型
enet = ElasticNet(
    alpha=enet_cv.alpha_,
    l1_ratio=enet_cv.l1_ratio_,
    max_iter=10000
)
enet.fit(X_train_scaled, y_train)

# 查看選定的特徵
selected_features = X.columns[enet.coef_ != 0]
print(f"\n選定的特徵:")
for feature, coef in zip(selected_features, enet.coef_[enet.coef_ != 0]):
    print(f"  {feature}: {coef:.4f}")
```

### 步驟 5: 模型評估

```python
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 訓練集預測
y_train_pred = enet.predict(X_train_scaled)
train_r2 = r2_score(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)

# 測試集預測
y_test_pred = enet.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

print(f"訓練集 R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
print(f"測試集 R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
```

### 步驟 6: 比較四種模型

```python
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV

# 訓練所有模型（Ridge 與 Lasso 亦建議透過 CV 獨立選擇最佳 α）
models = {
    'OLS': LinearRegression(),
    'Ridge': RidgeCV(alphas=np.logspace(-3, 3, 50)),
    'Lasso': LassoCV(alphas=np.logspace(-4, 1, 100), cv=5, max_iter=10000, random_state=42),
    'Elastic Net': enet
}

results = []
for name, model in models.items():
    if name != 'Elastic Net':
        model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    n_features = np.sum(model.coef_ != 0)
    
    results.append({
        'Model': name,
        'R²': r2,
        'RMSE': rmse,
        'Non-zero Coefs': n_features
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
```

### 步驟 7: 視覺化正則化路徑

```python
import matplotlib.pyplot as plt
from sklearn.linear_model import enet_path

# 計算 Elastic Net 路徑（因 X_train_scaled 各欄均值為 0，直接傳入 y_train 所得路徑與先中心化 y 等價）
eps = 5e-3  # 路徑長度
alphas, coefs, _ = enet_path(
    X_train_scaled, 
    y_train,
    l1_ratio=enet_cv.l1_ratio_,
    eps=eps,
    n_alphas=100
)

# 繪製路徑
plt.figure(figsize=(12, 7))
for i, feature in enumerate(X.columns):
    plt.plot(alphas, coefs[i], label=feature, linewidth=2)

plt.xscale('log')
plt.xlabel('Alpha (log scale)', fontsize=12, fontweight='bold')
plt.ylabel('Coefficient Value', fontsize=12, fontweight='bold')
plt.title(f'Elastic Net Regularization Path (l1_ratio={enet_cv.l1_ratio_:.2f})', 
          fontsize=14, fontweight='bold')
plt.axvline(enet_cv.alpha_, color='red', linestyle='--', linewidth=2,
            label=f'Best α = {enet_cv.alpha_:.4f}')
plt.legend(loc='best', fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

---

## 10. 實務技巧與注意事項

### 10.1 特徵標準化是必須的（避免資料洩漏）

**為什麼必須標準化？**

與 Lasso 和 Ridge 相同，Elastic Net 的懲罰項對所有係數一視同仁。如果特徵尺度不同，懲罰效果會不均勻。此外，**標準化器必須僅在訓練集上擬合（ `fit_transform` ）**，測試集只能套用 `transform` ，或直接包入 `Pipeline` 以防止交叉驗證時發生資料洩漏：

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV

# 推薦：使用 Pipeline 確保每折交叉驗證都在折內獨立標準化
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('enet', ElasticNetCV(
        alphas=np.logspace(-4, 1, 100),
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99],
        cv=5,
        max_iter=10000,
        random_state=42
    ))
])
pipe.fit(X_train, y_train)
```

### 10.2 參數選擇策略

- **避開 `l1_ratio = 0`**：scikit-learn 的 `ElasticNet` 使用座標下降法，當 `l1_ratio` 過接近 0 時數值收斂較慢且不穩定；若需純 L2 正則化請改用 `Ridge` / `RidgeCV`
- **候選網格設計**：通常以對數均勻尺度搜索 $\alpha$ （如 `np.logspace(-4, 2, 100)` ）， `l1_ratio` 則可依第 3.3 節指南設定候選集合（如 `[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]` ）
- **避免過窄的 $\alpha$ 範圍**：若選出的最佳 $\alpha$ 落在候選區間的端點，應向外擴展搜索範圍重新驗證

### 10.3 收斂性設定

```python
# 增加最大迭代次數
enet = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)

# 調整容忍度
enet = ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-5)
```

### 10.4 特徵選擇與解釋

```python
# 取得選定的特徵及其係數
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': enet.coef_,
    'Abs_Coefficient': np.abs(enet.coef_)
})

# 僅顯示非零係數
selected_df = coef_df[coef_df['Coefficient'] != 0].sort_values(
    'Abs_Coefficient', 
    ascending=False
)

print("選定特徵（按重要性排序）:")
print(selected_df)
```

### 10.5 穩定性檢查

```python
# 檢查不同數據分割下的特徵選擇穩定性
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

feature_counts = Counter()

for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    
    enet = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
    enet.fit(X_tr_scaled, y_tr)
    
    selected = X.columns[enet.coef_ != 0]
    feature_counts.update(selected)

print("\n特徵選擇頻率 (10次執行):")
for feature, count in feature_counts.most_common():
    print(f"  {feature}: {count}/10")
```

### 10.6 與 Lasso 和 Ridge 的性能對比

```python
# 系統化比較（建議搭配 Pipeline 避免交叉驗證折間資料洩漏）
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet

models_to_compare = {
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Lasso': make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000)),
    'Elastic Net (0.3)': make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.3, max_iter=10000)),
    'Elastic Net (0.5)': make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)),
    'Elastic Net (0.7)': make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.7, max_iter=10000))
}

for name, model in models_to_compare.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"{name}: R² = {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## 11. 總結

本節課學習了 Elastic Net 回歸的核心概念：

1. **混合正則化**：結合 L1 和 L2 懲罰項，兼具兩者優點
2. **群組效應**：傾向於一起選擇或剔除相關特徵，避免隨機選擇
3. **參數控制**： $\alpha$ 控制總強度， `l1_ratio` 控制 L1/L2 混合比例
4. **sklearn 實作**： `ElasticNet` 和 `ElasticNetCV` 提供便捷的 API
5. **化工應用**：處理多變數相關性，建立穩健預測模型
6. **核心優勢**：穩定的特徵選擇 + 處理多重共線性

**Elastic Net vs Lasso vs Ridge 選擇指南**：
- **特徵高度相關 + 需要特徵選擇** → 使用 Elastic Net
- **需要最大稀疏性** → 使用 Lasso
- **所有特徵都重要** → 使用 Ridge
- **特徵獨立且少** → 使用 OLS

**記住**：
- ⚠️ **必須進行特徵標準化（且僅於訓練集擬合標準化器）**
- ⚠️ **使用 `ElasticNetCV` 自動選擇 $\alpha$ 和 `l1_ratio`**
- ⚠️ **檢查特徵選擇的穩定性**
- ⚠️ **設定足夠的 `max_iter` 確保收斂**
- ⚠️ **`l1_ratio` 的選擇依賴於問題特性**

---

## 12. 延伸學習

### 12.1 進階主題

- **Adaptive Elastic Net**：對不同特徵使用不同權重
- **Group Elastic Net**：對特徵組進行整體懲罰
- **Sparse Group Elastic Net**：組間和組內雙重稀疏性
- **非線性擴展**：Kernel Elastic Net

### 12.2 相關模型

- **Multi-task Elastic Net**：多任務學習的 Elastic Net 擴展
- **Elastic Net Logistic Regression**：分類問題的 Elastic Net
- **Elastic Net Cox Model**：生存分析的 Elastic Net

### 12.3 Python 套件

- **`sklearn.linear_model.ElasticNet`**：標準 Elastic Net 回歸
- **`sklearn.linear_model.ElasticNetCV`**：帶交叉驗證的 Elastic Net
- **`sklearn.linear_model.enet_path`**：計算正則化路徑
- **`sklearn.linear_model.MultiTaskElasticNet`**：多任務 Elastic Net

### 12.4 參考資源

- [scikit-learn Elastic Net 官方文件](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- Zou, H., & Hastie, T. (2005). *Regularization and variable selection via the elastic net*. Journal of the Royal Statistical Society: Series B, 67(2), 301-320.
- [統計學習要素 (The Elements of Statistical Learning)](https://hastie.su.domains/ElemStatLearn/)

---

## 13. 下一步

完成本節課後，請繼續學習：

- **Unit10_SGD_Regression**：使用隨機梯度下降的線性模型
- **Unit10_Linear_Models_Homework**：綜合比較所有線性模型
- **Unit11_NonLinear_Models_Overview**：探索非線性建模方法

配合 **Unit10_ElasticNet_Regression.ipynb** 程式演練，您將能夠完整掌握 Elastic Net 回歸的實作技巧，並有效應用於化工領域的複雜建模問題！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit10 Elastic Net Regression 彈性網路回歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
