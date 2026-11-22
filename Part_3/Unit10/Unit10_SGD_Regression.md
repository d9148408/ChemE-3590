# Unit10 隨機梯度下降回歸 | SGD Regression

> **最後更新**：2026-11-22 | 完成理論審查、sklearn API 校訂與完整實戰案例數據／圖表同步

---

## 學習目標

本節課將深入學習**隨機梯度下降回歸 (Stochastic Gradient Descent Regression, SGD Regression)** 模型，這是一種基於一階隨機梯度優化的線性回歸框架，特別適用於**高維大規模數據**、**記憶體受限串流處理**、**含異常值工業數據**與**在線增量學習**場景。通過本節課，您將能夠：

- 理解 SGD 的數學原理、梯度更新規則與收斂動態行為
- 掌握 scikit-learn 中 `SGDRegressor` 的正確參數設定與 API 使用方式
- 理解特徵標準化對 SGD 收斂的決定性影響，並能將標準化係數還原為原始物理單位
- 比較四種學習率調度策略（`optimal`、`constant`、`invscaling`、`adaptive`）的收斂特性
- 靈活選用損失函數（`squared_error`、`huber`、`epsilon_insensitive`）以抵禦感測器異常值
- 搭配 L1 / L2 / Elastic Net 正則化實現自動特徵篩選
- 運用 `partial_fit()` 實作在線學習與**催化劑老化概念漂移 (Concept Drift)** 即時追蹤
- 客觀評估 SGD 與傳統線性求解器的計算複雜度與高維擴展性（**含完整 50,000 筆化工實戰案例**）

---

## 1. SGD 回歸基本概念

### 1.1 什麼是 SGD 回歸？

**隨機梯度下降回歸 (Stochastic Gradient Descent Regression, SGD Regression)** 是一種透過**一階迭代優化演算法**求解線性回歸參數的方法。與需要掃描全部樣本才更新一次權重的批量梯度下降 (Batch Gradient Descent, BGD) 不同，SGD **每次只使用單一個隨機樣本**（或小批量）計算損失梯度並即時更新參數，因此記憶體需求極低，且能對新抵達的數據進行增量學習。

**核心思想**：
- 透過迭代更新的方式，沿著單一樣本的負梯度方向逐步調整模型參數
- 每次參數更新僅需 $O(p)$ 計算量（ $p$ 為特徵數），無須建立或反轉 $p \times p$ 矩陣
- 同一套框架可彈性組合多種損失函數（含抗異常值損失）與多種正則化懲罰項
- 原生支援**增量學習 (Incremental Learning)** 與**在線學習 (Online Learning)**

### 1.2 為什麼需要 SGD 回歸？

SGD 回歸在現代化工數據科學中解決了以下四大工程痛點：

1. **高維與超大規模數據處理**：
   - 傳統解析解（OLS / Ridge SVD）需負擔 $O(n p^2 + p^3)$ 計算複雜度與 $O(np)$ 記憶體，當特徵數 $p$ 達數千（如光譜波段或高階交互特徵）或樣本數 $n$ 達數百萬筆時，記憶體與運算量急遽膨脹
   - SGD 每個 epoch 僅需 $O(np)$ 時間，且透過分批串流處理僅需 $O(p)$ 常駐模型記憶體

2. **在線學習 (Online Learning) 與概念漂移追蹤**：
   - 支援 `partial_fit()` 增量更新：新操作數據到達時不需重讀歷史大檔即可微調模型
   - 適用於**動態化工環境**：如催化劑活性隨時間老化、熱交換器結垢或原料批號切換造成的分佈漂移

3. **抗異常值與模型彈性**：
   - 支援多種損失函數：`squared_error`、`huber`、`epsilon_insensitive`、`squared_epsilon_insensitive`
   - 支援多種正則化：`None`、`'l2'`、`'l1'`、`'elasticnet'`
   - 單一類別即可統一模擬 OLS、Ridge、Lasso、Elastic Net、Huber 回歸與線性 SVR

4. **可控的早停與收斂機制**：
   - 可搭配 `early_stopping=True` 於驗證誤差不再改善時自動停止訓練
   - 支援 `warm_start=True` 保留既有權重接續訓練

**SGD 回歸的核心優勢**：
- ✓ **高維與海量可擴展性**：訓練時間對 $n$ 與 $p$ 皆為線性 $O(np \cdot \mathrm{iter})$
- ✓ **極低記憶體需求**：可逐批串流學習（Out-of-Core），不必將全量數據一次載入記憶體
- ✓ **原生在線學習**：sklearn 線性回歸模型中唯一原生提供 `partial_fit()`
- ✓ **高度彈性**：自由組合魯棒損失（如 Huber）與稀疏正則化（如 L1）

### 1.3 梯度下降方法比較

在機器學習中，有三種主要的梯度下降優化策略：

| 方法 | 每次更新使用樣本數 | 更新頻率 | 單次更新計算量 | 收斂穩定性 | 適用場景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **批量梯度下降 (BGD)** | 全部樣本 $n$ | 低（每 epoch 1 次） | 高 $O(np)$ | 平滑穩定 | 中小型離線數據集 |
| **隨機梯度下降 (SGD)** | 1 個樣本 | 極高（每 epoch $n$ 次） | 極低 $O(p)$ | 震盪較大 | **大規模數據、高維特徵、在線學習** |
| **小批量梯度下降 (MBGD)** | 小批量 $m$ （如 32, 64） | 中 | 中 $O(mp)$ | 較穩定 | 深度學習、GPU 向量化加速 |

**參數更新公式對比**：

1. **批量梯度下降 (BGD)**：

$$
\boldsymbol{\beta}^{(t+1)} = \boldsymbol{\beta}^{(t)} - \eta \cdot \frac{1}{n} \sum_{i=1}^{n} \nabla L(\boldsymbol{\beta}^{(t)}, \mathbf{x}_i, y_i)
$$

2. **隨機梯度下降 (SGD)**：

$$
\boldsymbol{\beta}^{(t+1)} = \boldsymbol{\beta}^{(t)} - \eta^{(t)} \cdot \nabla L(\boldsymbol{\beta}^{(t)}, \mathbf{x}_i, y_i)
$$

其中 $(\mathbf{x}_i, y_i)$ 為**隨機抽取的單一樣本**。

3. **小批量梯度下降 (MBGD)**：

$$
\boldsymbol{\beta}^{(t+1)} = \boldsymbol{\beta}^{(t)} - \eta^{(t)} \cdot \frac{1}{m} \sum_{i \in \mathrm{batch}} \nabla L(\boldsymbol{\beta}^{(t)}, \mathbf{x}_i, y_i)
$$

### 1.4 SGD 的收斂行為

SGD 的優化過程具有三個典型階段與特性：

1. **初期快速下降階段**：
   - 雖然單一樣本梯度帶有隨機雜訊，但其期望值等於真實全體梯度（無偏估計量），因此初期損失函數會極快下降。

2. **後期震盪階段**：
   - 逼近最優解時，若維持固定步長，參數會在最優解鄰域持續**震盪**。
   - 透過**學習率衰減**（如 `invscaling`、`optimal` 或 `adaptive` 階梯降速）可有效壓縮震盪半徑，逼近精確解。

3. **鞍點與局部極值逃逸能力**：
   - 在非凸優化問題中，隨機梯度雜訊有助於跳脫鞍點；在線性回歸的凸優化問題中，則需仰賴適當的學習率衰減與特徵標準化來保證收斂精度。

```text
Loss
  |
  |     BGD (平滑單調下降，但每步成本高)
  |    \
  |     \
  |      \    SGD (初期下降極快，後期微幅震盪收斂)
  |       \~~~~\~/~\~/~\_
  |_________________________ Iterations
```

---

## 2. SGD 回歸的數學原理

### 2.1 目標函數

SGD 回歸的目標是最小化帶正則化項的經驗風險目標函數：

$$
\min_{\boldsymbol{\beta}, \beta_0} \quad J(\boldsymbol{\beta}, \beta_0) = \frac{1}{n} \sum_{i=1}^{n} L(y_i, \mathbf{x}_i^T \boldsymbol{\beta} + \beta_0) + \alpha R(\boldsymbol{\beta})
$$

其中：
- $L(y_i, \hat{y}_i)$ ：單一樣本之**損失函數 (Loss Function)**， $\hat{y}_i = \mathbf{x}_i^T \boldsymbol{\beta} + \beta_0$
- $R(\boldsymbol{\beta})$ ：**正則化懲罰項 (Regularization Term)**（通常不懲罰截距 $\beta_0$ ）
- $\alpha \ge 0$ ：正則化強度超參數
- $n$ ：訓練樣本總數

### 2.2 常見損失函數

scikit-learn 的 `SGDRegressor` 提供四種核心損失函數：

1. **平方損失 (Squared Error Loss)** — `loss='squared_error'`（預設值）：

$$
L(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2
$$

- 對應**普通最小平方法 (OLS)**，梯度隨殘差線性無上限放大，**對異常值高度敏感**。

2. **Huber 損失 (Huber Loss)** — `loss='huber'`：

$$
L(y, \hat{y}) = \begin{cases}
\frac{1}{2}(y - \hat{y})^2 & \text{if } |y - \hat{y}| \leq \epsilon \\
\epsilon |y - \hat{y}| - \frac{1}{2}\epsilon^2 & \text{if } |y - \hat{y}| > \epsilon
\end{cases}
$$

- 小誤差（令殘差 $r = y - \hat{y}$ ， $|r| \le \epsilon$ ）維持二次平滑、收斂精準；大誤差（ $|r| > \epsilon$ ）轉為線性懲罰，**梯度大小上限被截斷在 $\epsilon$**，對工業感測器異常值極具魯棒性。

3. **Epsilon-不敏感損失（ $\epsilon$ -Insensitive Loss ）** — `loss='epsilon_insensitive'`：

$$
L(y, \hat{y}) = \max(0, |y - \hat{y}| - \epsilon)
$$

- 當誤差落在容忍管帶 $|y - \hat{y}| \le \epsilon$ 內時損失與梯度皆為 $0$ ，對應**線性支持向量回歸 (Linear SVR)**，同樣對大異常值具線性抗干擾能力。

4. **平方 Epsilon-不敏感損失（Squared $\epsilon$ -Insensitive Loss）** — `loss='squared_epsilon_insensitive'`：

$$
L(y, \hat{y}) = \max(0, |y - \hat{y}| - \epsilon)^2
$$

- 在容忍帶外採平方懲罰，平滑但對極端異常值仍敏感。

### 2.3 正則化項

`SGDRegressor` 支援四種正則化配置（注意：scikit-learn 1.2 以上版本須使用 Python `None` 而非字串 `'none'`）：

1. **無正則化** — `penalty=None`：

$$
R(\boldsymbol{\beta}) = 0
$$

2. **L2 正則化 (Ridge 風格)** — `penalty='l2'`（預設值）：

$$
R(\boldsymbol{\beta}) = \frac{1}{2} \| \boldsymbol{\beta} \|_2^2 = \frac{1}{2} \sum_{j=1}^{p} \beta_j^2
$$

3. **L1 正則化 (Lasso 風格)** — `penalty='l1'`：

$$
R(\boldsymbol{\beta}) = \| \boldsymbol{\beta} \|_1 = \sum_{j=1}^{p} |\beta_j|
$$

4. **Elastic Net 正則化** — `penalty='elasticnet'`：

$$
R(\boldsymbol{\beta}) = \rho \| \boldsymbol{\beta} \|_1 + \frac{1 - \rho}{2} \| \boldsymbol{\beta} \|_2^2
$$

其中 $\rho \in [0, 1]$ 由 `l1_ratio` 參數控制。

### 2.4 單樣本梯度計算與參數更新

以平方損失搭配 L2 正則化為例，單一樣本 $(\mathbf{x}_i, y_i)$ 的瞬時目標函數為：

$$
J_i(\boldsymbol{\beta}, \beta_0) = \frac{1}{2}(y_i - \mathbf{x}_i^T \boldsymbol{\beta} - \beta_0)^2 + \frac{\alpha}{2} \| \boldsymbol{\beta} \|_2^2
$$

對係數向量 $\boldsymbol{\beta}$ 取梯度：

$$
\nabla_{\boldsymbol{\beta}} J_i(\boldsymbol{\beta}, \beta_0) = -(y_i - \hat{y}_i) \mathbf{x}_i + \alpha \boldsymbol{\beta}
$$

代入隨機梯度更新公式 $\boldsymbol{\beta}^{(t+1)} = \boldsymbol{\beta}^{(t)} - \eta^{(t)} \nabla_{\boldsymbol{\beta}} J_i$ ：

$$
\boldsymbol{\beta}^{(t+1)} = (1 - \eta^{(t)} \alpha) \boldsymbol{\beta}^{(t)} + \eta^{(t)} (y_i - \hat{y}_i^{(t)}) \mathbf{x}_i
$$

其中：
- $\eta^{(t)}$ ：第 $t$ 步的**學習率 (Learning Rate)**
- $(1 - \eta^{(t)} \alpha)$ ：L2 正則化引發的**權重衰減 (Weight Decay)** 因子
- 若改用 Huber 損失，當殘差超過門檻 $|y_i - \hat{y}_i| > \epsilon$ 時，誤差項 $(y_i - \hat{y}_i)$ 會被截斷為 $\epsilon \cdot \mathrm{sign}(y_i - \hat{y}_i)$ ，從數學上直接杜絕單一異常讀值摧毀權重更新！

### 2.5 標準化空間與原始物理單位之係數換算

由於 SGD 必須在標準化特徵 $\tilde{x}_{ij} = (x_{ij} - \mu_j) / \sigma_j$ 上訓練，模型學到的 `coef_` 為**標準化係數** $\tilde{\beta}_j$ （代表「特徵變動 1 個標準差 $\sigma_j$ 時對產率的影響」）。若要進行化工物理機制詮釋（每增加 $1\ ^\circ\mathrm{C}$ 或 $1\ \mathrm{bar}$ 的影響），務必換算回原始物理單位：

$$
\beta_j = \frac{\tilde{\beta}_j}{\sigma_j}, \qquad \beta_0 = \tilde{\beta}_0 - \sum_{j=1}^{p} \frac{\tilde{\beta}_j \mu_j}{\sigma_j}
$$

---

## 3. SGD 回歸的關鍵參數

### 3.1 學習率調度策略 (`learning_rate`)

學習率 $\eta$ 是 SGD 最核心的超參數，決定每步更新的步長與穩定度。`SGDRegressor` 支援四種策略：

1. **倒數縮放衰減 (Invscaling)** — `learning_rate='invscaling'`（**`SGDRegressor` 預設值**）：

$$
\eta^{(t)} = \frac{\eta_0}{t^{\mathrm{power\_t}}}
$$

- 預設 `eta0=0.01`、`power_t=0.25`，初期步長適中並隨步數平滑衰減，對一般迴歸任務收斂迅速。

2. **常數學習率 (Constant)** — `learning_rate='constant'`：

$$
\eta^{(t)} = \eta_0
$$

- 步長固定不衰減，適合**持續概念漂移的在線學習**（讓模型對最新工況保持固定追蹤靈敏度），但在離線靜態資料上後期容易在最優解附近震盪。

3. **理論最優學習率 (Optimal)** — `learning_rate='optimal'`：

$$
\eta^{(t)} = \frac{1}{\alpha (t_0 + t)}
$$

- 依據 Bottou 啟發式公式自動由 `alpha` 推導衰減速率；當 `alpha` 極小（如 `1e-4`）時初期步長可能偏大，建議搭配適當正則化強度使用。

4. **自適應階梯學習率 (Adaptive)** — `learning_rate='adaptive'`：
   - 初始維持 $\eta = \eta_0$ ；每當連續 `n_iter_no_change` 個 epoch 訓練損失（或早停驗證分數）改善幅度小於 `tol` 時，**自動將學習率除以 5**（ $\eta \leftarrow \eta / 5$ ），直到步長足夠小或收斂為止。
   - **實務最推薦**：特別適合搭配 `loss='huber'` 或 `penalty='l1'`，能兼顧初期快步前進與後期精細收斂！

### 3.2 正則化參數 (`alpha`)

`alpha` 控制正則化懲罰強度，範圍為 $[0, +\infty)$ ：

$$
\mathrm{Total\ Loss} = \mathrm{Data\ Loss} + \alpha \cdot R(\boldsymbol{\beta})
$$

- `alpha=0.0001`（預設）：極輕微正則化，適合高信噪比數據。
- 搭配 `penalty='l1'` 進行特徵篩選時，常須提高 `alpha`（例如 `0.01 ~ 0.2`）並檢視正則化路徑，才能精準將雜訊特徵係數壓縮為 `0`。

### 3.3 迭代次數 (`max_iter`) 與早停法 (`early_stopping`)

- **1 個 epoch**：完整隨機遍歷所有訓練樣本一次（預設 `shuffle=True`）。
- 預設 `max_iter=1000`、`tol=1e-3`；設定 `tol=1e-4` 可提升收斂精度。
- 開啟 `early_stopping=True` 後，模型會自動保留 `validation_fraction`（預設 `0.1`）比例資料作為內部驗證集，若連續 `n_iter_no_change`（預設 `5`）個 epoch 驗證分數無顯著進步即提前終止。

### 3.4 關鍵參數速查表

| 參數 | 說明 | `SGDRegressor` 預設值 | 實務調參建議 |
| :--- | :--- | :--- | :--- |
| `loss` | 損失函數 | `'squared_error'` | 含感測器異常值強烈推薦 `'huber'` |
| `epsilon` | Huber / SVR 門檻 | `0.1` | 使用 `'huber'` 時常設 `1.35`（兼顧 95% 高斯效率與抗異常值） |
| `penalty` | 正則化類型 | `'l2'` | 無正則化填 `None`；特徵選擇用 `'l1'` 或 `'elasticnet'` |
| `alpha` | 正則化強度 | `0.0001` | 透過正則化路徑或交叉驗證選擇 |
| `l1_ratio` | Elastic Net 之 L1 比例 | `0.15` | 僅當 `penalty='elasticnet'` 時有效 |
| `learning_rate` | 學習率策略 | `'invscaling'` | 離線高精度推薦 `'adaptive'`；概念漂移在線更新推薦 `'constant'` |
| `eta0` | 初始學習率 | `0.01` | 配合 `'huber'` 時建議略調大至 `0.05` 以補償梯度截斷 |
| `max_iter` | 最大 epoch 數 | `1000` | 搭配 `tol=1e-4` 確保充分收斂 |
| `shuffle` | 每 epoch 洗牌順序 | `True` | **務必保持 `True`** 以確保隨機梯度無偏性 |
| `warm_start` | 保留既有權重 | `False` | 多次 `fit()` 續訓或在線學習時設為 `True` |
| `random_state` | 隨機種子 | `None` | 務必固定（如 `42`）確保實驗可重現 |

---

## 4. scikit-learn 中的 `SGDRegressor` 使用方法

### 4.1 基本使用流程（含標準化與物理係數還原）

```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 1. 劃分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 數據標準化（SGD 對特徵尺度極度敏感，必須先標準化！）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. 建立 SGD 模型
sgd_model = SGDRegressor(
    loss='squared_error',
    penalty='l2',
    alpha=0.0001,
    learning_rate='adaptive',
    eta0=0.01,
    max_iter=1000,
    tol=1e-4,
    random_state=42
)

# 4. 訓練與預測
sgd_model.fit(X_train_scaled, y_train)
y_pred_test = sgd_model.predict(X_test_scaled)

# 5. 評估與還原原始物理係數
test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
raw_coef = sgd_model.coef_ / scaler.scale_
raw_intercept = sgd_model.intercept_[0] - np.sum(sgd_model.coef_ * scaler.mean_ / scaler.scale_)

print(f"Test R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, Epochs: {sgd_model.n_iter_}")
print(f"Raw Physical Intercept: {raw_intercept:.4f}")
print(f"Raw Physical Coefficients: {raw_coef}")
```

### 4.2 不同損失函數與異常值魯棒性

```python
models = {
    'Squared Error': SGDRegressor(loss='squared_error', learning_rate='adaptive', eta0=0.01, random_state=42),
    'Huber Loss':    SGDRegressor(loss='huber', epsilon=1.35, learning_rate='adaptive', eta0=0.05, random_state=42),
    'Eps-Insens':    SGDRegressor(loss='epsilon_insensitive', epsilon=0.5, learning_rate='adaptive', eta0=0.05, random_state=42),
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"{name:14s}: Test R² = {model.score(X_test_scaled, y_test):.4f}")
```

### 4.3 不同正則化方法（注意 `penalty=None`）

```python
regularizations = {
    'No Penalty':  SGDRegressor(penalty=None, max_iter=1000, random_state=42),
    'L2 (Ridge)':  SGDRegressor(penalty='l2', alpha=0.05, max_iter=1000, random_state=42),
    'L1 (Lasso)':  SGDRegressor(penalty='l1', alpha=0.15, max_iter=1000, random_state=42),
    'Elastic Net': SGDRegressor(penalty='elasticnet', alpha=0.15, l1_ratio=0.7, max_iter=1000, random_state=42),
}

for name, model in regularizations.items():
    model.fit(X_train_scaled, y_train)
    n_nonzero = np.sum(np.abs(model.coef_) > 1e-3)
    print(f"{name:12s}: Test R² = {model.score(X_test_scaled, y_test):.4f}, Non-zero = {n_nonzero}")
```

### 4.4 早停法 (`early_stopping=True`)

```python
sgd_early = SGDRegressor(
    loss='huber',
    epsilon=1.35,
    penalty='l2',
    alpha=0.0001,
    learning_rate='adaptive',
    eta0=0.05,
    max_iter=2000,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    tol=1e-4,
    random_state=42
)
sgd_early.fit(X_train_scaled, y_train)
print(f"Stopped at epoch: {sgd_early.n_iter_}, Test R²: {sgd_early.score(X_test_scaled, y_test):.4f}")
```

### 4.5 在線學習與串流更新 (`partial_fit`)

```python
sgd_online = SGDRegressor(
    loss='huber',
    epsilon=1.35,
    penalty='l2',
    alpha=0.0001,
    learning_rate='constant',   # 概念漂移場景常採常數步長以保持適應力
    eta0=0.005,
    warm_start=True,
    random_state=42
)

# 逐批增量更新，不會重置先前學到的權重
for X_batch_scaled, y_batch in stream_batches:
    sgd_online.partial_fit(X_batch_scaled, y_batch)
```

| 方法 | 行為 | 權重重置 | 適用場景 |
| :--- | :--- | :--- | :--- |
| `fit()` | 執行多輪 epoch 至收斂 | 是（除非 `warm_start=True`） | 離線批量訓練 |
| `partial_fit()` | 僅以當前批次掃描 1 個 epoch 更新 | **否** | **串流大數據、即時在線適應** |

### 4.6 結合 `Pipeline` 與超參數搜索（杜絕資料洩漏）

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('sgd', SGDRegressor(learning_rate='adaptive', max_iter=1000, tol=1e-4, random_state=42))
])

param_grid = {
    'sgd__loss': ['squared_error', 'huber'],
    'sgd__penalty': ['l2', 'l1', 'elasticnet'],
    'sgd__alpha': [1e-4, 1e-2, 0.15],
    'sgd__eta0': [0.01, 0.05]
}

grid = GridSearchCV(pipe, param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)
```

---

## 5. SGD 與其他線性模型的比較

### 5.1 模型數學等價性

| 傳統線性模型 | 對應 `SGDRegressor` 設定 | 特性說明 |
| :--- | :--- | :--- |
| **OLS (普通最小平方法)** | `loss='squared_error'`, `penalty=None` | 無正則化線性回歸 |
| **Ridge Regression** | `loss='squared_error'`, `penalty='l2'` | L2 權重衰減，處理共線性 |
| **Lasso Regression** | `loss='squared_error'`, `penalty='l1'` | L1 稀疏特徵選擇 |
| **Elastic Net** | `loss='squared_error'`, `penalty='elasticnet'` | 混合 L1 + L2 正則化 |
| **Huber Regression** | `loss='huber'`, `penalty='l2'` | 梯度截斷抗感測器異常值 |
| **Linear SVR** | `loss='epsilon_insensitive'`, `penalty='l2'` | 容忍管帶 $\epsilon$ 內不敏感損失 |

### 5.2 計算複雜度與記憶體需求比較

| 模型 | 訓練時間複雜度（ $n > p$ ） | 預測複雜度 | 記憶體需求 | 原生在線更新 |
| :--- | :--- | :--- | :--- | :---: |
| **OLS** | $O(n p^2 + p^3)$ | $O(p)$ | $O(np + p^2)$ | ✗ |
| **Ridge (SVD / Cholesky)** | $O(n p^2 + p^3)$ | $O(p)$ | $O(np + p^2)$ | ✗ |
| **Lasso (Coordinate Descent)** | $O(n p \cdot \mathrm{iter})$ | $O(p)$ | $O(np)$ | ✗ |
| **Elastic Net** | $O(n p \cdot \mathrm{iter})$ | $O(p)$ | $O(np)$ | ✗ |
| **SGDRegressor** | **$O(n p \cdot \mathrm{iter})$** | $O(p)$ | **$O(p)$ （串流模式）** | **✓ (`partial_fit`)** |

**關鍵計算洞見**：
- **切勿迷信「SGD 永遠比 Ridge 快」**：當特徵數 $p$ 較小（如 $p = 10$ ）且數據可完全載入記憶體時，現代多執行緒 BLAS/LAPACK 加速的直接求解器（OLS / Ridge）執行速度往往快於單執行緒逐樣本迭代的 SGD。
- **SGD 真正完勝的三個工程邊界**：
  1. **高維特徵空間**（如 $p \ge 1,500$ 的光譜波段或高階交互特徵）：直接求解器因 $O(n p^2 + p^3)$ 急遽劣化，SGD 的 $O(np)$ 線性擴展正式反超！
  2. **超大規模記憶體受限**（數百萬至數千萬筆 DCS 紀錄）：SGD 可分塊串流訓練，記憶體僅與單批大小或 $O(p)$ 相關。
  3. **動態在線更新與魯棒稀疏組合**：需即時追蹤設備老化漂移，或同時結合 Huber 損失與 L1 稀疏篩選時，SGD 具備不可取代性。

---

## 6. SGD 回歸在化工領域的典型應用場景

### 6.1 海量 DCS 歷史數據串流建模（Out-of-Core）

現代化工廠分散式控制系統 (DCS) 以秒級頻率採集數百個感測點，單月歷史檔即可達數 GB。透過 `partial_fit()` 分塊讀取 CSV / Parquet，可在一般工作站完成百萬級樣本建模：

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor

scaler = StandardScaler()
sgd = SGDRegressor(loss='huber', epsilon=1.35, penalty='l2', alpha=1e-4, random_state=42)

# 第一輪掃描：利用 StandardScaler.partial_fit 計算增量均值與標準差
for chunk in pd.read_csv('dcs_5M_records.csv', chunksize=50000):
    scaler.partial_fit(chunk[feature_cols])

# 第二輪掃描：逐塊標準化並以 SGD.partial_fit 增量訓練
for chunk in pd.read_csv('dcs_5M_records.csv', chunksize=50000):
    X_s = scaler.transform(chunk[feature_cols])
    sgd.partial_fit(X_s, chunk['Yield_%'])
```

### 6.2 感測器異常值干擾防護（Huber 損失）

現場流量計阻塞、熱電偶瞬間干擾或採樣管路結垢，常造成 3%–10% 非對稱尖峰或驟降讀值。採用 `loss='huber'` 可將大殘差梯度鎖死於 $\pm \epsilon$ ，避免少數異常點將整條回歸超平面拉偏。

### 6.3 催化劑老化與概念漂移追蹤（Concept Drift）

連續觸媒反應器運轉數月後，催化劑活性逐漸衰退，凍結於開爐初期的靜態軟感測器預測誤差將不斷擴大。定期透過實驗室化驗新數據呼叫 `partial_fit()` 搭配常數學習率（如 `learning_rate='constant', eta0=0.005`），即可讓模型隨老化軌跡自我校準。

### 6.4 多變數程序關鍵因子篩選（L1 正則化）

面對數十個 DCS 監測訊號（其中許多與目標產率無實質關聯），透過 `SGDRegressor(loss='huber', penalty='l1')` 可同時抗異常值並將無關變數係數精準壓縮為 $0$ ，協助製程工程師鎖定核心操縱變數並降低感測器維護成本。

---

## 7. SGD 回歸的優勢、限制與選型指南

### 7.1 優勢與限制總覽

| 面向 | 核心優勢 | 主要限制與對策 |
| :--- | :--- | :--- |
| **尺度與數值穩定** | 支援高維 $O(np)$ 線性擴展與低記憶體串流 | **對特徵尺度極端敏感**（未標準化將直接梯度爆炸）→ **必須搭配 `StandardScaler`** |
| **優化與超參數** | 支援四種學習率策略與早停法 | 超參數較多、小樣本震盪較大 → **優先選 `learning_rate='adaptive'` 並設 `tol=1e-4`** |
| **模型彈性** | 可任意組合 Huber / SVR 損失與 L1/L2/ENet 懲罰 | Huber 梯度截斷會減緩初期步進 → **配合較大 `eta0`（如 `0.05`）確保充分收斂** |
| **在線適應性** | 唯一支援 `partial_fit()` 的 sklearn 線性回歸模型 | 每次打亂具隨機性 → **固定 `random_state=42`** 並定期監控驗證誤差 |

### 7.2 化工建模情境選型速查表

| 工程場景 | 推薦模型 | 核心理由 |
| :--- | :--- | :--- |
| 小型／低維離線實驗數據（ $n < 10^4, p < 100$ ） | `Ridge` / `Lasso` / `HuberRegressor` | 解析或凸最佳化精確穩定、速度極快 |
| 高維光譜或高階交互特徵（ $p \ge 1,500$ ） | **`SGDRegressor`** | $O(np)$ 線性擴展，避開 $O(np^2 + p^3)$ 瓶頸 |
| 含感測器異常值之海量工業 DCS 數據 | **`SGDRegressor(loss='huber', learning_rate='adaptive')`** | 梯度截斷抗異常值，參數估計無偏 |
| 多餘監測變數需自動篩選且含異常值 | **`SGDRegressor(loss='huber', penalty='l1')`** | 兼顧魯棒性與稀疏特徵選擇 |
| 催化劑老化／串流即時軟感測器 | **`SGDRegressor(warm_start=True)` + `partial_fit()`** | 即時增量微調，徹底消除概念漂移崩盤 |

---

## 8. 完整實戰案例：連續化工反應器產率預測與線上追蹤

本節完整同步 [`Unit10_SGD_Regression.ipynb`](Unit10_SGD_Regression.ipynb) 的最新實作成果。我們建立一組包含 **50,000 筆**操作紀錄、**10 個化工變數**（6 個真實關鍵變數 + 4 個無關雜訊變數）與 **5% 非對稱感測器異常值**的連續反應器模擬資料集，系統性演練標準化驗證、學習率調度、Huber 魯棒損失、L1 稀疏篩選、在線概念漂移追蹤、高維擴展性基準測試與模型部署。

### 8.1 案例背景與物理數據生成

**目標變數**：連續反應器產品產率 `Yield_%`（設定於基準工況中心為 $65.0\%$ ，自然量測雜訊 $\sigma = 1.5\%$ ，正常產率落於物理合理的 $29.47\%$ – $98.02\%$ ）。  
**異常值設定**：隨機挑選 5%（2,500 筆）樣本注入**非對稱感測器故障**（70% 訊號驟降／結垢偏低、30% 正向尖峰干擾，幅值 $18$ – $35\%$ ）。

| 操作變數 | 物理範圍 | 真實物理係數 $\beta_j$ | 角色分類 | 實測標準差 $\sigma_j$ |
| :--- | :--- | :---: | :--- | :---: |
| `Temperature_C` | $150$ – $250\ ^\circ\mathrm{C}$ | $+0.220\ \%/^\circ\mathrm{C}$ | 關鍵操作變數 | $28.8404$ |
| `Pressure_bar` | $10$ – $50\ \mathrm{bar}$ | $+0.250\ \%/\mathrm{bar}$ | 關鍵操作變數 | $11.5310$ |
| `Catalyst_wt%` | $0.1$ – $2.0\ \mathrm{wt\%}$ | $+6.000\ \%/\mathrm{wt\%}$ | 關鍵操作變數 | $0.5490$ |
| `Residence_Time_min` | $10$ – $60\ \mathrm{min}$ | $+0.280\ \%/\mathrm{min}$ | 關鍵操作變數 | $14.4216$ |
| `Feed_Rate_L/hr` | $50$ – $200\ \mathrm{L/hr}$ | $-0.080\ \%/(\mathrm{L/hr})$ | 關鍵操作變數 | $43.4095$ |
| `Stirring_Speed_rpm` | $100$ – $500\ \mathrm{rpm}$ | $+0.015\ \%/\mathrm{rpm}$ | 關鍵操作變數 | $115.3282$ |
| `pH` | $5.0$ – $9.0$ | $0.000$ | 無關雜訊變數 | $1.1529$ |
| `Initiator_conc_M` | $0.01$ – $0.10\ \mathrm{M}$ | $0.000$ | 無關雜訊變數 | $0.0260$ |
| `Coolant_Flow_L/min` | $5.0$ – $20.0\ \mathrm{L/min}$ | $0.000$ | 無關雜訊變數 | $4.3269$ |
| `Feed_Composition` | $0.70$ – $0.95$ | $0.000$ | 無關雜訊變數 | $0.0720$ |

![數據分佈與特徵尺度對數比較](outputs/P3_Unit10_SGD_Regression/figs/sgd_data_overview.png)

**圖表解讀**：
- **左圖**：正常樣本（47,500 筆）呈鐘形分佈於 $29.47\%$ – $98.02\%$ （均值 $64.99\%$ 、標準差 $9.65\%$ ）；5% 非對稱感測器故障（2,500 筆）使實測讀值向下拖尾至 $7.94\%$ 、向上尖峰突破 $117.27\%$ ，整體均值被下拉至 $64.43\%$ 。
- **右圖**：10 個原始操作變數之標準差橫跨 **$4,435.2\times$**（`Stirring_Speed_rpm` $= 115.328$ vs. `Initiator_conc_M` $= 0.026$ ），構成極端病態的損失等高線，直接凸顯標準化對 SGD 的必要性。

### 8.2 數據切分與標準化必要性的震撼對比

將 50,000 筆資料以 80/20 切分為訓練集（40,000 筆，含 2,015 筆異常值）與測試集（10,000 筆，含 485 筆異常值），並**僅於訓練集擬合 `StandardScaler`** 後套用至測試集，實測「未標準化」與「標準化後」的 `SGDRegressor`（`invscaling`, `eta0=0.01`）：

| 實驗條件 | All Test $R^2$ | All Test RMSE | Clean Test $R^2$ | Clean Test RMSE | 數值行為診斷 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **未標準化 SGD** | $-6.8564 \times 10^{23}$ | $9.4298 \times 10^{12}\%$ | — | — | **嚴重梯度爆炸發散！** |
| **標準化後 SGD** | $0.7172$ | $6.0559\%$ | **$0.9710$** | **$1.6560\%$** | 穩定收斂，精準貼合真實訊號 |

> **工程啟示**：在未標準化特徵上直接執行 SGD 並非「精度略差」，而是會因高尺度方向步長過大引發災難性數值發散。部署 `SGDRegressor` 時務必將 `StandardScaler` 綁定於 `Pipeline` 之中。

### 8.3 基本 SGD 模型、物理係數還原與四種學習率策略比較

以 `Squared Error + L2 + Adaptive LR (eta0=0.01, tol=1e-4)` 訓練基本模型，僅需 **58 個 epoch（約 0.24 秒）**即收斂（All Train $R^2 = 0.6989$ 、All Test $R^2 = 0.7179$ 、Clean Test $R^2 = 0.9724$ 、Clean RMSE $= 1.6164\%$ ）。透過 $\beta_j = \tilde{\beta}_j / \sigma_j$ 還原為原始物理單位後，與真實參數高度吻合：

| 特徵變數 | 真實標準化係數 $\tilde{\beta}_j$ | 估計標準化係數 | 真實物理係數 $\beta_j$ | 還原物理係數 | 物理詮釋 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Temperature_C` | $+6.3411$ | $+6.3461$ | $+0.2200$ | $+0.2202$ | 溫度每升 $1\ ^\circ\mathrm{C}$ ，產率提升 $0.22\%$ （最大影響因子） |
| `Residence_Time_min` | $+4.0321$ | $+4.0160$ | $+0.2800$ | $+0.2789$ | 停留時間每增 $1\ \mathrm{min}$ ，產率提升 $0.28\%$ |
| `Feed_Rate_L/hr` | $-3.4741$ | $-3.4148$ | $-0.0800$ | $-0.0786$ | 進料流量過大縮短有效接觸時間，產率下降 |
| `Catalyst_wt%` | $+3.2918$ | $+3.2619$ | $+6.0000$ | $+5.9453$ | 催化劑每增 $1\ \mathrm{wt\%}$ 產率大幅提高 $6.0\%$ |
| `Pressure_bar` | $+2.8803$ | $+2.8693$ | $+0.2500$ | $+0.2490$ | 壓力提升促進氣液傳質與正向反應 |
| `Stirring_Speed_rpm` | $+1.7283$ | $+1.6836$ | $+0.0150$ | $+0.0146$ | 增強混合傳質，正向貢獻溫和 |
| 4 個雜訊變數 (`pH` 等) | $0.0000$ | $-0.015 \sim +0.037$ | $0.0000$ | 微小雜訊殘留 | L2 無法歸零，須由第 8.5 節 L1 剔除 |

> **關鍵觀念辨析**：`Temperature_C` 的標準化係數 $+6.3461$ 代表的是「溫度每增加 **1 個訓練集標準差（ `scaler.scale_` $= 28.8232\ ^\circ\mathrm{C}$ ）**時產率提升 $6.35\%$ 」，換算為每 $1\ ^\circ\mathrm{C}$ 則是 $6.3461 / 28.8232 = +0.2202\ \%/^\circ\mathrm{C}$ 。切勿將標準化係數直接當成每單位物理變化量解讀！

接著比較四種學習率調度策略於 40,000 筆訓練集之收斂速度與精度：

| 學習率策略 | 收斂 Epochs | 訓練時間 (s) | All Test $R^2$ | Clean Test $R^2$ | Clean Test RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `optimal (alpha=1e-3)` | $62$ | $0.239$ | $0.7166$ | $0.9708$ | $1.6621\%$ |
| `constant (eta0=0.005)` | $9$ | $0.049$ | $0.7153$ | $0.9708$ | $1.6644\%$ |
| `invscaling (eta0=0.01)` | $16$ | $0.121$ | $0.7172$ | $0.9710$ | $1.6560\%$ |
| **`adaptive (eta0=0.01)`** | **$58$** | **$0.278$** | **$0.7179$** | **$0.9724$** | **$1.6164\%$** |

![學習率策略收斂動態對比](outputs/P3_Unit10_SGD_Regression/figs/sgd_learning_rate_comparison.png)

**圖表解讀**：
- **`invscaling`（藍線）**：預設策略於 16 個 epoch 即快速平穩收斂至 $1.6560\%$ ，適合快速基線建模。
- **`adaptive`（綠線）**：透過停滯後自動將步長除以 5 的階梯衰減機制，於第 30 epoch 後消除高頻震盪，獲得四者中最低的 Clean RMSE（ $1.6164\%$ ）。
- **`constant`（紅線）**雖最早觸發停止（9 epochs），但因固定步長無法細調，殘留較大震盪誤差（ $1.6644\%$ ）。

### 8.4 損失函數比較與 0%–20% 異常值壓力測試

在 5% 非對稱感測器故障下，同時檢視全測試集、乾淨真實訊號測試集、真實係數 L2 誤差與截距偏誤（真實乾淨均值為 $65.0172\%$ ）：

| 損失函數 | All Test $R^2$ | All Test MAE | Clean Test $R^2$ | Clean RMSE | Clean MAE | 係數 L2 誤差 | 截距偏誤 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Squared Error` | $0.7179$ | $2.4966\%$ | $0.9724$ | $1.6164\%$ | $1.3002\%$ | $0.0923$ | $-0.6017\%$ |
| **`Huber (eps=1.35)`** | $0.7171$ | **$2.4138\%$** | **$0.9762$** | **$1.5008\%$** | **$1.2058\%$** | **$0.0297$** | **$-0.0432\%$** |
| `Epsilon-Insensitive (eps=0.5)` | $0.7170$ | $2.4140\%$ | $0.9762$ | $1.5007\%$ | $1.2059\%$ | $0.0311$ | $-0.0375\%$ |

進一步將訓練集異常值比例從 $0\%$ 逐步拉升至 $20\%$ 進行壓力測試（評估指標為乾淨真實訊號之 Clean Test RMSE）：

| 訓練集感測器異常值比例 | `Squared Error` Clean RMSE | `Huber (eps=1.35)` Clean RMSE | `Eps-Insensitive (eps=0.5)` Clean RMSE |
| :---: | :---: | :---: | :---: |
| $0\%$ （無異常值） | $1.5002\%$ | $1.5002\%$ | $1.5003\%$ |
| $5\%$ | $1.5907\%$ | **$1.5007\%$** | $1.5006\%$ |
| $10\%$ | $1.8467\%$ | **$1.5029\%$** | $1.5025\%$ |
| $15\%$ | $2.2256\%$ | **$1.5074\%$** | $1.5064\%$ |
| $20\%$ （重度故障） | $2.6558\%$ （劣化 $+77\%$ ） | **$1.5153\%$**（僅升 $+0.015\%$ ） | $1.5134\%$ |

![損失函數異常值壓力測試與參數恢復精度](outputs/P3_Unit10_SGD_Regression/figs/sgd_loss_robustness.png)

**深度分析**：
- 表面上在含異常值的 All Test $R^2$ 上三者皆約 $0.717$ ，但一檢視真實物理參數與乾淨訊號便高下立判：70% 負向驟降故障將 `Squared Error` 的截距硬生生向下拖偏 **$-0.602\%$**，係數 L2 誤差達 $0.0923$ ；
- 反觀 **`Huber Loss`** 透過梯度截斷，把截距偏誤壓低至 **$-0.043\%$**（縮小 **14 倍**）、係數誤差降至 **$0.0297$**（縮小 **3.1 倍**），Clean RMSE $= 1.5008\%$ 幾乎完美觸及不可約量測雜訊下界 $\sigma = 1.50\%$ ！即使異常值比例飆高至 20%，Huber 依然穩如泰山。

### 8.5 正則化路徑與 L1 自動特徵篩選

結合 `loss='huber'` 掃描 L1 正則化路徑（ $\alpha \in [10^{-4}, 1.0]$ ），並對比 L2、L1 與 Elastic Net 的特徵篩選結果：

| 正則化模型 | 非零特徵數 | 精準剔除之無關變數 | Clean Test $R^2$ | Clean Test RMSE |
| :--- | :---: | :--- | :---: | :---: |
| `SGD-Huber-L2 (alpha=0.05)` | $10 / 10$ | 無（全部保留非零小係數） | $0.9691$ | $1.7106\%$ |
| **`SGD-Huber-L1 (alpha=0.15)`** | **$6 / 10$** | **`pH`, `Initiator_conc_M`, `Coolant_Flow_L/min`, `Feed_Composition`** | **$0.9714$** | **$1.6453\%$** |
| `SGD-Huber-ENet (alpha=0.15, l1=0.7)` | $6 / 10$ | 同上 4 個雜訊變數（額外 L2 收縮導致偏差略增） | $0.9584$ | $1.9854\%$ |

![L1 正則化路徑與特徵篩選對比](outputs/P3_Unit10_SGD_Regression/figs/sgd_regularization_feature_selection.png)

**圖表解讀**：
- 左圖顯示隨 $\log_{10}(\alpha)$ 增加，4 個雜訊特徵自始貼近 0，於 $\alpha = 0.15$ （橘色虛線）時所有 4 個雜訊特徵完全歸零，6 個真實關鍵變數（溫度、停留時間、進料流量、催化劑、壓力、攪拌轉速）全數清晰保留；
- 右圖對照真實標準化係數、L2 與 L1：L1 在高雜訊工業資料中成功執行「魯棒自動特徵選擇」，實務上可先以 L1 篩出 6 個關鍵變數後，再用低正則化 `SGD-Huber-L2` 重訓（Relaxed Lasso 策略）以同時兼具精簡特徵與零收縮偏差！

### 8.6 在線學習 (`partial_fit`) 與催化劑老化概念漂移追蹤

本節進行兩項核心在線學習實證：
- **實驗 A（串流分批學習）**：將 40,000 筆訓練集切成 10 批（每批 4,000 筆）依序餵入 `SGDRegressor(loss='huber', warm_start=True).partial_fit()`。僅看過第 1 批（4,000 筆）Clean $R^2$ 即達 $0.9477$ （RMSE $= 2.2261\%$ ）；第 2 批（8,000 筆）即躍升至 **$0.9756$**（RMSE $= 1.5206\%$ ）；第 10 批穩定於 **$0.9757$**（RMSE $= 1.5173\%$ ），幾乎追平全量批次訓練基準（ $1.5008\%$ ）！
- **實驗 B（100 天催化劑老化概念漂移）**：模擬觸媒活性每天衰減 $0.25\%$ （Day 100 活性降至 $75\%$ ），對比第 0 天凍結的靜態模型與每 10 天以 600 筆新數據呼叫 `partial_fit()` 的在線 SGD 模型：

| 運轉天數 | 催化劑相對活性 | 靜態模型 $R^2$ | 靜態模型 RMSE | 在線 SGD $R^2$ | 在線 SGD RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Day 0 | $100.0\%$ | $0.9747$ | $1.5463\%$ | $0.9747$ | $1.5463\%$ |
| Day 20 | $95.0\%$ | $0.8460$ | $3.6854\%$ | **$0.9751$** | **$1.4816\%$** |
| Day 50 | $87.5\%$ | $0.0261$ | $8.4544\%$ | **$0.9672$** | **$1.5511\%$** |
| Day 80 | $80.0\%$ | $-1.9070$ | $13.2037\%$ | **$0.9573$** | **$1.6010\%$** |
| **Day 100** | **$75.0\%$** | **$-4.3516$** | **$16.4686\%$** | **$0.9540$** | **$1.5275\%$** |

![串流在線學習曲線與催化劑老化概念漂移追蹤](outputs/P3_Unit10_SGD_Regression/figs/sgd_online_learning.png)

**圖表解讀**：
- 右圖粉紅陰影區直觀呈現靜態模型在催化劑老化下的災難性崩盤（第 50 天 $R^2$ 已跌破 $0.03$ ，第 100 天 RMSE 飆破 $16.47\%$ ）；而在線 SGD 僅透過 `partial_fit()` 搭配常數學習率 `eta0=0.005` 即全程緊貼物理雜訊下界（RMSE 穩守 $1.45\%$ – $1.63\%$ 、 $R^2 > 0.95$ ），展現無可取代的動態軟感測器價值。

### 8.7 九大線性模型綜合比較與高維擴展性基準測試

#### (1) 化工反應器案例九大線性模型對比（40,000 × 10，含 5% 異常值）

| 模型 | Clean Test $R^2$ | Clean RMSE | Clean MAE | 係數 L2 誤差 | 非零特徵數 | 訓練時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SGD-Huber-L2`** | **$0.9762$** | **$1.5008\%$** | **$1.2058\%$** | **$0.0297$** | $10 / 10$ | $0.3408$ |
| `HuberRegressor` | $0.9762$ | $1.5008\%$ | $1.2059\%$ | $0.0288$ | $10 / 10$ | $0.1196$ |
| `OLS` | $0.9724$ | $1.6161\%$ | $1.3000\%$ | $0.0930$ | $10 / 10$ | $0.0124$ |
| `Ridge (L2)` | $0.9724$ | $1.6161\%$ | $1.3000\%$ | $0.0931$ | $10 / 10$ | $0.0066$ |
| `SGD-Squared-L2` | $0.9724$ | $1.6164\%$ | $1.3002\%$ | $0.0923$ | $10 / 10$ | $0.1649$ |
| **`SGD-Huber-L1`** | **$0.9714$** | **$1.6453\%$** | $1.3237\%$ | $0.6713$ | **$6 / 10$** | $0.4235$ |
| `Lasso (L1)` | $0.9706$ | $1.6693\%$ | $1.3409$ | $0.4349$ | $6 / 10$ | $0.0071$ |
| `Elastic Net` | $0.9674$ | $1.7571\%$ | $1.4099$ | $0.7006$ | $6 / 10$ | $0.0104$ |
| `SGD-Huber-ENet` | $0.9584$ | $1.9854\%$ | $1.5975\%$ | $1.2911$ | $6 / 10$ | $0.3610$ |

#### (2) 高維特徵計算擴展性基準測試（固定 $n = 10,000$ ，特徵維度 $p = 50 \to 2,000$ ）

| 特徵維度 $p$ | OLS 時間 (s) | Ridge (SVD, $O(np^2)$ ) 時間 (s) | SGD ( $O(np)$ ) 時間 (s) | Ridge(SVD) / SGD 時間比 |
| :---: | :---: | :---: | :---: | :---: |
| $50$ | $0.0130$ | $0.0197$ | $0.0240$ | $0.82\times$ （直接求解器較快） |
| $200$ | $0.0436$ | $0.0634$ | $0.0726$ | $0.87\times$ |
| $500$ | $0.1578$ | $0.2155$ | $0.3478$ | $0.62\times$ |
| $1,000$ | $0.3971$ | $0.6022$ | $0.8439$ | $0.71\times$ |
| $1,500$ | $0.8151$ | $1.1791$ | $1.1975$ | $0.98\times$ （**抵達速度交叉點**） |
| **$2,000$** | $1.3147$ | **$2.0293$** | **$1.6067$** | **$1.26\times$ （SGD 正式反超！）** |

![九大線性模型精度對比與高維特徵擴展性基準](outputs/P3_Unit10_SGD_Regression/figs/sgd_scalability_comparison.png)

**客觀科學結論**：
1. 在含 5% 異常值的化工案例中，**`SGD-Huber-L2` 與 `HuberRegressor` 並列第一**（Clean RMSE $= 1.5008\%$ ），顯著領先所有平方損失模型（OLS / Ridge / Lasso 約 $1.616\%$ – $1.669\%$ ）；且 `SGD-Huber-L1` 在同樣精準剔除 4 個雜訊特徵的情況下，誤差亦優於傳統 `Lasso`（ $1.6453\%$ vs. $1.6693\%$ ）。
2. 在低維度（ $p = 10$ ）下，多執行緒 LAPACK 加速的 `Ridge`（ $0.0066\ \mathrm{s}$ ）確實快於 `SGDRegressor`；然而當特徵數 $p$ 攀升至 $1,500$ – $2,000$ 以上（如光譜分析或大量高階交互特徵），`Ridge(SVD)` 因 $O(np^2)$ 呈現拋物線加速膨脹，在 $p = 2,000$ 時被線性成長 $O(np)$ 的 SGD 正式反超（ $1.61\ \mathrm{s}$ vs. $2.03\ \mathrm{s}$ ），特徵越多優勢越顯著！

### 8.8 最佳模型診斷視覺化（Parity Plot 與殘差偏誤檢定）

選取表現最全面且支援後續在線微調的 **`SGD-Huber-L2`** 作為主部署模型，檢視三合一診斷圖：

![最佳 SGD-Huber 模型 Parity Plot 與殘差偏誤對比](outputs/P3_Unit10_SGD_Regression/figs/sgd_parity_plot.png)

**圖表分析**：
1. **訓練集與測試集 Parity Plot（左、中圖）**：藍／綠色正常樣本緊密對齊黑色虛線 $y = x$ （Clean Train $R^2 = 0.9755$ 、Clean Test $R^2 = 0.9762$ ，毫無過擬合）；紅色 `×` 標記的 5% 感測器異常值雖嚴重偏離對角線，但未對主回歸線產生任何扭曲。
2. **乾淨殘差分佈偏誤檢定（右圖）**：`Squared Error`（紅）之殘差中心明顯向右偏移至 **$+0.594\%$**（意即模型系統性低估正常產率約 $0.6\%$ ），而 **`Huber Loss`（綠）**殘差對稱居中於 **$+0.037\%$**（幾乎零偏誤），RMSE $= 1.501\%$ 與理論雜訊完美重合！

### 8.9 模型持久化與產物總覽

所有審查重跑後之模型檔、標準化器、評估報表與 7 張高解析度英文圖表均已完整輸出至 `outputs/P3_Unit10_SGD_Regression/`：

| 輸出目錄／檔案 | 說明 | 核心摘要 |
| :--- | :--- | :--- |
| `models/sgd_best_model.pkl` | 最佳魯棒主模型 (`SGD-Huber-L2`) | Clean $R^2 = 0.9762$ 、Clean RMSE $= 1.5008\%$ 、Epochs $= 74$ |
| `models/sgd_sparse_l1_model.pkl` | 稀疏特徵選擇版 (`SGD-Huber-L1`) | 自動保留 6/10 關鍵特徵、Clean $R^2 = 0.9714$ |
| `models/scaler.pkl` | 訓練集擬合之 `StandardScaler` | 封存 10 特徵之 $\mu_j, \sigma_j$ 供推論與在線更新共用 |
| `models/model_info.json` | 完整模型中繼資料與雙空間係數 | 含標準化係數、還原物理係數與全套評估指標 |
| `results_loss_comparison.csv` | 三種損失函數評估對照表 | Squared / Huber / Epsilon-Insensitive 完整指標 |
| `results_model_comparison.csv` | 九大線性模型綜合評估表 | 精度、稀疏度與訓練耗時一覽 |
| `results_online_drift.csv` | 100 天催化劑老化追蹤報表 | Day 0–100 靜態 vs. 在線 SGD 誤差對照 |
| `results_scalability_benchmark.csv` | 高維擴展性基準測試報表 | $p = 50 \to 2,000$ 實測訓練秒數 |
| `figs/sgd_*.png`（共 7 張） | 全英文 300 DPI 診斷與分析圖表 | 涵蓋數據、學習率、魯棒性、L1 路徑、在線漂移、擴展性與 Parity Plot |

---

## 9. 標準工作流程與故障排查

### 9.1 生產級標準工作流程（Pipeline + Huber + Adaptive）

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import joblib

# Step 1: 切分資料
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: 封裝 Pipeline（杜絕標準化資料洩漏）
sgd_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('sgd', SGDRegressor(
        loss='huber',
        epsilon=1.35,
        penalty='l2',
        alpha=0.0001,
        learning_rate='adaptive',
        eta0=0.05,
        max_iter=1000,
        tol=1e-4,
        random_state=42
    ))
])

# Step 3: 訓練與 5-Fold 交叉驗證
sgd_pipe.fit(X_train, y_train)
cv_r2 = cross_val_score(sgd_pipe, X_train, y_train, cv=5, scoring='r2')

# Step 4: 測試集評估與封裝部署
y_pred = sgd_pipe.predict(X_test)
print(f"5-Fold CV R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
print(f"Test R²: {r2_score(y_test, y_pred):.4f} | RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f} | MAE: {mean_absolute_error(y_test, y_pred):.4f}")

joblib.dump(sgd_pipe, 'sgd_huber_pipeline.pkl')
```

### 9.2 常見故障排查指南

| 異常現象 | 最常見根因 | 立即修正對策 |
| :--- | :--- | :--- |
| **Test $R^2 \ll 0$ （如 $-10^{20}$ ）或出現 `NaN`** | 未進行特徵標準化，或 `eta0` 過大引發梯度爆炸 | 務必先以 `StandardScaler` 標準化，或調降 `eta0` 並改用 `learning_rate='adaptive'` |
| **`loss='huber'` 欠擬合、收斂極慢** | Huber 梯度受 `epsilon` 截斷，搭配預設小 `eta0=0.01` 步長不足 | 調高初始步長（如 `eta0=0.05`）並配合 `learning_rate='adaptive'` 與 `tol=1e-4` |
| **報錯 `InvalidParameterError: penalty='none'`** | scikit-learn 1.2+ 已移除字串 `'none'` | 改傳 Python 物件 `penalty=None` |
| **在線 `partial_fit()` 後對老化漂移無感** | 沿用 `invscaling` / `optimal`，後期學習率衰減趨近於 $0$ | 概念漂移追蹤請改用 `learning_rate='constant'` 搭配小常數步長（如 `eta0=0.005`） |
| **L1 正則化沒有將雜訊特徵歸零** | `alpha` 預設 `1e-4` 太小，軟閾值收縮不足 | 繪製正則化路徑並逐步上調 `alpha`（如 `0.05 ~ 0.2`）檢視非零特徵數 |
| **每次執行係數與分數略有浮動** | `shuffle=True` 未固定隨機種子 | 固定 `random_state=42` 確保完全可重現 |

---

## 10. 總結

1. **核心機制**：SGD 以每次單樣本 $O(p)$ 一階更新取代 $O(np^2 + p^3)$ 矩陣反轉，換取高維擴展性、極低常駐記憶體與原生在線學習能力。
2. **四大實務鐵律**：
   - **必做標準化**：未標準化直接梯度爆炸（實測 $R^2 = -6.86 \times 10^{23}$ ）。
   - **善用 Huber 抗異常值**：在 5%–20% 工業感測器異常值下守住 $\sigma = 1.50\%$ 理論誤差下界，徹底消除截距偏誤。
   - **區分標準化與物理係數**：物理解讀前務必除以 $\sigma_j$ 還原原單位。
   - **依場景選擇學習率**：離線高精度用 `adaptive`；概念漂移在線追蹤用 `constant` 搭配 `partial_fit()`。

---

## 11. 進階主題與擴展

### 11.1 結合多項式特徵工程處理非線性關係

```python
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDRegressor

poly_sgd = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('sgd', SGDRegressor(loss='huber', epsilon=1.35, penalty='l1', alpha=0.05,
                         learning_rate='adaptive', eta0=0.05, random_state=42))
])
```

### 11.2 與現代深度學習優化器（Adam / RMSprop）的銜接

`SGDRegressor` 採用經典一階隨機梯度與全域純量學習率調度；當進入深層非線性神經網路（Part 4）時，將進一步延伸至對每個參數維度獨立自適應縮放步長的 **Momentum、RMSprop 與 Adam** 優化器，而其核心基礎正是本單元所建立的隨機梯度下降直覺。

---

## 參考資源

### 官方文檔
- [scikit-learn: `SGDRegressor` API Reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDRegressor.html)
- [scikit-learn User Guide: Stochastic Gradient Descent](https://scikit-learn.org/stable/modules/sgd.html)

### 延伸閱讀
1. Bottou, L. (2010). *Large-Scale Machine Learning with Stochastic Gradient Descent*. COMPSTAT 2010.
2. Robbins, H., & Monro, S. (1951). *A Stochastic Approximation Method*. Annals of Mathematical Statistics, 22(3), 400–407.
3. Huber, P. J. (1964). *Robust Estimation of a Location Parameter*. Annals of Mathematical Statistics, 35(1), 73–101.

### 相關課程單元
- `Unit10_Linear_Regression`：基礎線性回歸與 OLS 解析解
- `Unit10_Ridge_Regression`：L2 正則化與共線性處理
- `Unit10_Lasso_Regression`：L1 正則化與稀疏特徵選擇
- `Unit10_ElasticNet_Regression`：L1 + L2 混合正則化與群組效應
- `Unit10_Stepwise_Regression`：逐步迴歸與 AIC/BIC 模型篩選

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit10 隨機梯度下降回歸 (SGD Regression)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
