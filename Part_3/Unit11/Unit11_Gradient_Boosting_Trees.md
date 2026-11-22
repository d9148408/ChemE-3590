# Unit 11: 梯度提升樹回歸 (Gradient Boosting Trees Regression)

**課程名稱**：AI 在化工上之應用  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：梯度提升樹回歸模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解梯度提升樹的序列學習原理與 Boosting 機制
2. 掌握梯度下降在函數空間的應用概念
3. 使用 `sklearn.ensemble.GradientBoostingRegressor` 建立模型
4. 理解梯度提升樹的關鍵超參數（學習率、樹數量、深度）
5. 應用早停機制避免過擬合
6. 分析特徵重要性與模型收斂過程
7. 比較梯度提升樹與隨機森林的性能差異
8. 應用梯度提升樹於化工製程預測問題

---

## 1. 梯度提升樹回歸簡介

### 1.1 什麼是梯度提升樹？

**梯度提升樹 (Gradient Boosting Trees, GBT)** 是一種基於 **Boosting** 的集成學習方法，通過 **序列地訓練多棵決策樹**，每棵新樹都專注於修正前面樹的預測誤差。

**核心概念**：
- **序列學習 (Sequential Learning)**：新樹依賴前面樹的結果
- **梯度下降 (Gradient Descent)**：在函數空間中尋找最佳模型
- **殘差修正 (Residual Correction)**：每棵樹預測前一輪的殘差
- **加法模型 (Additive Model)**：最終預測是所有樹的加權和

**工作原理**：
```
初始化：F₀(x) = 常數（如 y 的平均值）

for m = 1 to M:
    1. 計算殘差：rₘ = y - Fₘ₋₁(x)
    2. 訓練新樹：hₘ(x) 擬合殘差 rₘ
    3. 更新模型：Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)
       其中 η 是學習率（learning rate）

最終預測：F(x) = F₀(x) + η·Σ hₘ(x)
```

### 1.2 為什麼需要梯度提升樹？

**隨機森林的侷限**：
- **獨立訓練**：每棵樹獨立，無法針對性改進
- **平均效應**：簡單平均可能抹平細節
- **固定權重**：所有樹權重相同（1/n）

**梯度提升樹的改進**：
- **序列優化 (Sequential Optimization)**：後續樹專注修正前面的錯誤
- **自適應學習 (Adaptive Learning)**：每棵樹針對難預測的樣本
- **加權組合 (Weighted Combination)**：通過學習率控制每棵樹的貢獻
- **更高準確度 (Higher Accuracy)**：通常比隨機森林提升 2-5% 性能

### 1.3 梯度提升樹 vs 隨機森林

| 特性 | 隨機森林 (RF) | 梯度提升樹 (GBT) |
|------|--------------|------------------|
| **訓練方式** | 並行 (Parallel) | 序列 (Sequential) |
| **樹之間關係** | 獨立 | 依賴（修正前面的錯誤） |
| **預測方式** | 平均所有樹 | 加權和（學習率控制） |
| **樹的深度** | 深（無限制或 max_depth 大） | 淺（通常 3-8 層） |
| **樹的數量** | 多（100-500 棵） | 適中（50-200 棵） |
| **訓練速度** | 快（可並行） | 慢（必須序列） |
| **過擬合風險** | 低（Bagging 降低變異） | 中等（需要調整學習率） |
| **準確度** | 高 | 非常高（通常最佳） |
| **可解釋性** | 中等 | 中等 |
| **對異常值** | 魯棒 | 較敏感 |

**視覺化對比**：
```
隨機森林 (Bagging)：
Tree1 ────┐
Tree2 ────┤
Tree3 ────┼──> 平均 ──> 預測
  ...     │
TreeN ────┘

梯度提升樹 (Boosting)：
初始模型 F₀
    ↓
Tree1 (修正殘差₁) → F₁ = F₀ + η·h₁
    ↓
Tree2 (修正殘差₂) → F₂ = F₁ + η·h₂
    ↓
Tree3 (修正殘差₃) → F₃ = F₂ + η·h₃
    ↓
    ... → 最終預測
```

### 1.4 化工領域應用案例

| 應用領域 | 預測目標 | 優勢 |
|---------|---------|------|
| **產率優化** | 反應產率 | 捕捉複雜非線性，準確度最高 |
| **品質控制** | 產品規格 | 精準預測關鍵參數 |
| **製程監控** | 關鍵變數 | 識別微小偏差 |
| **設備維護** | 剩餘壽命 | 時間序列預測能力強 |
| **能耗預測** | 能源消耗 | 處理複雜特徵交互 |

---

## 2. 梯度提升樹的數學原理

### 2.1 損失函數與梯度下降

**目標**：最小化損失函數 $L(y, F(x))$

對於回歸問題，常用 **均方誤差 (MSE)**：

$$
L(y, F(x)) = \frac{1}{2}(y - F(x))^2
$$

**梯度提升的核心思想**：在函數空間中進行梯度下降。

**標準梯度下降**（參數空間）：

$$
\theta_{t+1} = \theta_t - \eta \frac{\partial L}{\partial \theta}
$$

**函數梯度下降**（函數空間）：

$$
F_{m}(x) = F_{m-1}(x) - \eta \left.\frac{\partial L(y, F(x))}{\partial F(x)}\right|_{F=F_{m-1}}
$$

對於 MSE 損失 $L(y, F(x)) = \frac{1}{2}(y - F(x))^2$ ，其梯度為 $\frac{\partial L}{\partial F} = -(y - F(x))$ ，因此負梯度為：

$$
-\frac{\partial L(y, F(x))}{\partial F(x)} = -\left[-(y - F(x))\right] = y - F(x) = r_m
$$

這正是 **殘差 (Residual)**！因此，在 MSE 損失下，每棵新樹擬合的目標即是前一輪預測的殘差。

### 2.2 梯度提升算法

**輸入**：
- 訓練數據 $\{(x_i, y_i)\}_{i=1}^{n}$
- 損失函數 $L(y, F(x))$
- 樹的數量 $M$
- 學習率 $\eta$ （又稱 shrinkage）

**算法步驟**：

1. **初始化**：

$$
F_0(x) = \arg\min_{\gamma} \sum_{i=1}^{n} L(y_i, \gamma)
$$

對 MSE 損失， $F_0(x) = \bar{y}$ （目標值的平均數）。

2. **對於** $m = 1, 2, \ldots, M$ ：

   a. **計算負梯度**（偽殘差）：

   $$
   r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F=F_{m-1}}, \quad i=1,\ldots,n
   $$

   b. **訓練弱學習器**（決策樹）擬合 $r_{im}$ ：

   $$
   h_m(x) = \mathrm{DecisionTree}(\{(x_i, r_{im})\})
   $$

   c. **更新模型**：

   $$
   F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)
   $$

3. **輸出**：

$$
F(x) = F_0(x) + \eta \sum_{m=1}^{M} h_m(x)
$$

### 2.3 學習率 (Learning Rate) 的作用

學習率 $\eta$ 控制每棵樹的貢獻：

- **$\eta$ 太大**（如 0.5–1.0）：
  - 訓練快速
  - 容易過擬合
  - 性能可能不穩定

- **$\eta$ 太小**（如 0.001–0.01）：
  - 訓練緩慢
  - 需要更多樹
  - 更好的泛化能力

- **推薦範圍**：0.01–0.1

**重要權衡**：

$$
\text{較小的 } \eta + \text{較多的樹 } M = \text{更好的泛化性能}
$$

但計算成本也隨之增加！

### 2.4 正則化策略

為了防止過擬合，梯度提升樹使用多種正則化方法：

1. **Shrinkage（學習率）**：

   $$
   F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x), \quad 0 < \eta \leq 1
   $$

2. **子採樣 (Subsampling)**：
   - 每次訓練只使用部分樣本（類似 Bagging）
   - `subsample=0.8` 表示使用 80% 的數據

3. **樹的複雜度控制**：
   - `max_depth=3-8`：限制樹深度（GBT 通常用淺樹）
   - `min_samples_split`：最小分裂樣本數
   - `min_samples_leaf`：最小葉節點樣本數

4. **早停 (Early Stopping)**：
   - 監控驗證集性能
   - 當驗證誤差不再下降時停止訓練

### 2.5 特徵重要性

與隨機森林類似，梯度提升樹的特徵重要性基於 **雜質減少**：

$$
\text{Importance}(f) = \sum_{m=1}^{M} \sum_{t \in T_m} I(v_t = f) \cdot \Delta i_t
$$

其中：
- $T_m$ ：第 $m$ 棵樹的所有節點
- $v_t$ ：節點 $t$ 使用的特徵
- $\Delta i_t$ ：節點 $t$ 的雜質減少量

**與隨機森林的差異**：
- GBT 的特徵重要性受樹的順序影響（早期樹可能更重要）
- GBT 通常使用淺樹，特徵重要性可能更集中

---

## 3. 梯度提升樹的超參數

### 3.1 樹數量與學習率參數

| 參數 | 說明 | 推薦範圍 | 影響 |
|------|------|---------|------|
| **n_estimators** | 樹的數量 | 50-200 | 更多樹 = 更好性能（但易過擬合） |
| **learning_rate** | 學習率（shrinkage） | 0.01-0.1 | 控制每棵樹的貢獻 |

**關鍵權衡**：
```python
# 策略 1：快速訓練
n_estimators=50, learning_rate=0.1  # 較快但可能過擬合

# 策略 2：高性能（推薦）
n_estimators=100, learning_rate=0.05  # 平衡

# 策略 3：極致性能
n_estimators=200, learning_rate=0.01  # 慢但最佳
```

### 3.2 樹複雜度參數

| 參數 | 說明 | 推薦範圍 | 化工應用建議 |
|------|------|---------|-------------|
| **max_depth** | 最大樹深度 | 3-8 | GBT 用淺樹（與 RF 不同） |
| **min_samples_split** | 節點分裂最小樣本數 | 10-50 | 防止過度分裂 |
| **min_samples_leaf** | 葉節點最小樣本數 | 5-20 | 確保葉節點可靠 |
| **max_features** | 每次分裂考慮的特徵數 | 'sqrt', 'log2', None | 引入隨機性 |

**化工案例建議**：
- 資料量 < 500：`max_depth=3-4`
- 資料量 500-2000：`max_depth=4-6`
- 資料量 > 2000：`max_depth=5-8`

### 3.3 正則化參數

| 參數 | 說明 | 推薦範圍 | 作用 |
|------|------|---------|------|
| **subsample** | 訓練每棵樹的樣本比例 | 0.5-1.0 | < 1.0 引入隨機性（Stochastic GB） |
| **loss** | 損失函數 | 'squared_error', 'absolute_error', 'huber' | Huber 對異常值魯棒 |
| **alpha** | Huber 損失的參數 | 0.9 | 僅當 loss='huber' |

**Stochastic Gradient Boosting**：
```python
# 每棵樹只使用 80% 的數據
subsample=0.8
```
- 類似 Bagging，引入隨機性
- 減少過擬合
- 加快訓練速度

### 3.4 早停與驗證參數

| 參數 | 說明 | 建議 |
|------|------|------|
| **n_iter_no_change** | 驗證誤差不改善的迭代次數 | 10-20 |
| **validation_fraction** | 用於早停的驗證集比例 | 0.1-0.2 |
| **tol** | 容忍度（誤差改善閾值） | 1e-4 |

**早停機制**：
```python
gb = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    n_iter_no_change=10,      # 10 次迭代無改善則停止
    validation_fraction=0.1,  # 使用 10% 數據作驗證
    tol=1e-4
)
```

---

## 4. sklearn 實作：GradientBoostingRegressor

### 4.1 基本用法

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# 資料分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 建立梯度提升樹模型
gb_model = GradientBoostingRegressor(
    n_estimators=100,      # 樹的數量
    learning_rate=0.1,     # 學習率
    max_depth=5,           # 最大深度（通常 3-8）
    min_samples_split=10,  # 分裂最小樣本
    min_samples_leaf=5,    # 葉節點最小樣本
    subsample=0.8,         # 子採樣比例（Stochastic GB）
    random_state=42,
    verbose=1              # 顯示訓練進度
)

# 訓練模型
gb_model.fit(X_train, y_train)

# 預測
y_pred_train = gb_model.predict(X_train)
y_pred_test = gb_model.predict(X_test)

# 評估
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Train R²: {train_r2:.4f}")
print(f"Test R²: {test_r2:.4f}")
print(f"Test RMSE: {test_rmse:.2f}")
```

### 4.2 使用早停機制

```python
# 啟用早停
gb_model = GradientBoostingRegressor(
    n_estimators=200,           # 最多 200 棵樹
    learning_rate=0.05,
    max_depth=4,
    n_iter_no_change=10,        # 10 次無改善則停止
    validation_fraction=0.1,    # 10% 數據作驗證
    tol=1e-4,
    random_state=42,
    verbose=1
)

gb_model.fit(X_train, y_train)

# 查看實際訓練的樹數量
print(f"實際訓練的樹數量: {gb_model.n_estimators_}")
```

### 4.3 訓練過程可視化

```python
import matplotlib.pyplot as plt

# 計算每一步的訓練和測試誤差
train_scores = []
test_scores = []

for i, y_pred in enumerate(gb_model.staged_predict(X_train)):
    train_scores.append(mean_squared_error(y_train, y_pred))
    
for i, y_pred in enumerate(gb_model.staged_predict(X_test)):
    test_scores.append(mean_squared_error(y_test, y_pred))

# 繪製學習曲線
plt.figure(figsize=(10, 6))
plt.plot(train_scores, label='Train MSE', alpha=0.8)
plt.plot(test_scores, label='Test MSE', alpha=0.8)
plt.xlabel('Number of Trees')
plt.ylabel('MSE')
plt.title('Learning Curve: Gradient Boosting')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### 4.4 特徵重要性分析

```python
# 取得特徵重要性
importances = gb_model.feature_importances_
feature_names = ['Temperature', 'Pressure', 'Catalyst']

# 排序
indices = np.argsort(importances)[::-1]

# 輸出排名
print("\n特徵重要性排名:")
for i, idx in enumerate(indices):
    print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

# 視覺化
plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices], alpha=0.7)
plt.xticks(range(len(importances)), [feature_names[i] for i in indices])
plt.xlabel('Feature')
plt.ylabel('Importance')
plt.title('Feature Importance in Gradient Boosting')
plt.grid(True, alpha=0.3, axis='y')
plt.show()
```

### 4.5 部分依賴圖 (Partial Dependence Plot)

部分依賴圖顯示特徵對預測的邊際效應：

```python
from sklearn.inspection import PartialDependenceDisplay

# 繪製部分依賴圖
fig, ax = plt.subplots(figsize=(14, 4), ncols=3)
PartialDependenceDisplay.from_estimator(
    gb_model, 
    X_train, 
    features=[0, 1, 2],  # Temperature, Pressure, Catalyst
    feature_names=feature_names,
    ax=ax,
    grid_resolution=50
)
plt.suptitle('Partial Dependence Plots', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 5. 化工案例：催化反應器優化（延續前面案例）

### 5.1 問題描述

**背景**：延續 Unit11_Decision_Tree 和 Unit11_Random_Forest 的催化反應器案例。

**目標**：比較梯度提升樹與隨機森林的性能差異。

**資料特徵**：
- **溫度 (Temperature)**：150–250°C
- **壓力 (Pressure)**：1.0–5.0 bar
- **催化劑用量 (Catalyst)**：0.5–2.0 g
- **目標變數**：產率 (Yield)：軟約束於 50–95%，實測樣本分佈 54.77%–93.31%（平均 75.60%、標準差 6.41%；理論無雜訊基準 $R^2 \approx 0.7792$ ，雜訊下限 $\mathrm{RMSE} \approx 3.01\%$ ）

**資料規模**：1000 個實驗數據點（700 訓練，300 測試）

### 5.2 資料生成（與 Random Forest 相同）

```python
import numpy as np
import pandas as pd

# 設定隨機種子
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 生成 1000 個樣本
n_samples = 1000

# 生成特徵
temperature = np.random.uniform(150, 250, n_samples)
pressure = np.random.uniform(1.0, 5.0, n_samples)
catalyst = np.random.uniform(0.5, 2.0, n_samples)

# 標準化到 [0, 1]
temp_normalized = (temperature - 150) / 100
pressure_normalized = (pressure - 1.0) / 4.0
catalyst_normalized = (catalyst - 0.5) / 1.5

# 產率模型（與 Random Forest 相同，以便比較）
yield_base = 50.0
temp_effect = 15 * (1 - 3*(temp_normalized - 0.5)**2)
pressure_effect = 12 * np.sqrt(pressure_normalized)
catalyst_effect = 8 * np.log(1 + 2*catalyst_normalized)
interaction_effect = 5 * temp_normalized * pressure_normalized
temp_penalty = np.where(temp_normalized > 0.75, -8 * (temp_normalized - 0.75)**2, 0)
pressure_penalty = np.where(pressure_normalized < 0.25, -6 * (0.25 - pressure_normalized)**2, 0)

yield_value = (yield_base + temp_effect + pressure_effect + 
               catalyst_effect + interaction_effect + 
               temp_penalty + pressure_penalty)

# 添加噪聲
noise = np.random.normal(0, 3.0, n_samples)
yield_value += noise

# 軟約束到 [50, 95]
def soft_bound(x, lower=50, upper=95):
    x_norm = (x - lower) / (upper - lower)
    x_norm = np.where(x_norm < 0, 0.01 + 0.1*x_norm, x_norm)
    x_norm = np.where(x_norm > 1, 0.99 + 0.01*(x_norm-1), x_norm)
    x_norm = np.clip(x_norm, 0.001, 0.999)
    return lower + (upper - lower) * x_norm

yield_value = soft_bound(yield_value, 50, 95)

# 建立 DataFrame
data = pd.DataFrame({
    'Temperature': temperature,
    'Pressure': pressure,
    'Catalyst': catalyst,
    'Yield': yield_value
})

print("✓ 資料生成完成")
print(f"資料集大小: {data.shape}")
print(f"\n產率統計：")
print(f"  平均值: {data['Yield'].mean():.2f}%")
print(f"  標準差: {data['Yield'].std():.2f}%")
print(f"  範圍: [{data['Yield'].min():.2f}%, {data['Yield'].max():.2f}%]")
```

### 5.3 模型建立與訓練

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
import time

# 資料分割
X = data[['Temperature', 'Pressure', 'Catalyst']].values
y = data['Yield'].values
feature_names = ['Temperature', 'Pressure', 'Catalyst']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE
)

print("✓ 資料分割完成")
print(f"訓練集大小: {X_train.shape}")
print(f"測試集大小: {X_test.shape}")

# 建立梯度提升樹模型
print("\n開始訓練梯度提升樹模型...")
start_time = time.time()

gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    subsample=0.8,
    max_features='sqrt',
    random_state=RANDOM_STATE,
    verbose=0
)

gb_model.fit(X_train, y_train)
elapsed = time.time() - start_time

print(f"✓ 訓練完成，耗時: {elapsed:.2f}s")

# 預測
y_pred_train = gb_model.predict(X_train)
y_pred_test = gb_model.predict(X_test)

# 評估
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)

print("\n" + "="*60)
print("梯度提升樹模型性能評估")
print("="*60)
print(f"訓練集 R²: {train_r2:.4f}")
print(f"測試集 R²: {test_r2:.4f}")
print(f"測試集 RMSE: {test_rmse:.2f}%")
print(f"測試集 MAE: {test_mae:.2f}%")
print(f"過擬合差距: {train_r2 - test_r2:.4f}")
print("="*60)
```

### 5.4 學習曲線與早停機制分析

```python
# 計算每一步（1 至 n_estimators 棵樹）的訓練與測試誤差變化
train_scores, test_scores = [], []
train_r2_list, test_r2_list = [], []

for y_pred in gb_model.staged_predict(X_train):
    train_scores.append(mean_squared_error(y_train, y_pred))
    train_r2_list.append(r2_score(y_train, y_pred))
    
for y_pred in gb_model.staged_predict(X_test):
    test_scores.append(mean_squared_error(y_test, y_pred))
    test_r2_list.append(r2_score(y_test, y_pred))

n_trees_axis = np.arange(1, len(train_scores) + 1)
best_tree_num = int(np.argmax(test_r2_list)) + 1

# 繪製學習曲線
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左圖：MSE 隨樹數量的變化
ax1 = axes[0]
ax1.plot(n_trees_axis, train_scores, label='Train MSE', alpha=0.9, linewidth=2)
ax1.plot(n_trees_axis, test_scores, label='Test MSE', alpha=0.9, linewidth=2)
ax1.axvline(best_tree_num, color='green', linestyle='--', label=f'Best Test (Tree #{best_tree_num})')
ax1.set_xlabel('Number of Trees', fontsize=12)
ax1.set_ylabel('Mean Squared Error', fontsize=12)
ax1.set_title('Learning Curve: MSE vs Number of Trees', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# 右圖：R² 隨樹數量的變化
ax2 = axes[1]
ax2.plot(n_trees_axis, train_r2_list, label='Train R²', alpha=0.9, linewidth=2)
ax2.plot(n_trees_axis, test_r2_list, label='Test R²', alpha=0.9, linewidth=2)
ax2.axvline(best_tree_num, color='green', linestyle='--', label=f'Best Test (Tree #{best_tree_num})')
ax2.set_xlabel('Number of Trees', fontsize=12)
ax2.set_ylabel('R² Score', fontsize=12)
ax2.set_title('Learning Curve: R² vs Number of Trees', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 早停機制（Early Stopping）示範
gb_es = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    min_samples_split=10, min_samples_leaf=15, subsample=0.8,
    validation_fraction=0.1, n_iter_no_change=15, tol=1e-4,
    random_state=RANDOM_STATE
)
gb_es.fit(X_train, y_train)
print(f"早停實際樹數: {gb_es.n_estimators_} 棵 (Test R² = {gb_es.score(X_test, y_test):.4f})")
```

### 5.5 特徵重要性分析

```python
# 取得特徵重要性
importances = gb_model.feature_importances_

# 排序
indices = np.argsort(importances)[::-1]

print("\n特徵重要性排名 (Gradient Boosting):")
for i, idx in enumerate(indices):
    print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f} ({importances[idx]*100:.1f}%)")

# 視覺化
plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices], alpha=0.7, color='darkorange', edgecolor='black', linewidth=1.5)
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], fontsize=12)
plt.xlabel('Feature', fontsize=13, fontweight='bold')
plt.ylabel('Importance', fontsize=13, fontweight='bold')
plt.title('Feature Importance in Gradient Boosting Trees', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()
```

### 5.6 預測結果可視化

```python
# 散點圖：預測 vs 實際
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 訓練集
ax1 = axes[0]
ax1.scatter(y_train, y_pred_train, alpha=0.6, edgecolors='k', linewidths=0.5, s=60)
ax1.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2.5)
ax1.set_xlabel('Actual Yield (%)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Predicted Yield (%)', fontsize=12, fontweight='bold')
ax1.set_title(f'Training Set (R² = {train_r2:.4f})', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 測試集
ax2 = axes[1]
ax2.scatter(y_test, y_pred_test, alpha=0.6, edgecolors='k', linewidths=0.5, s=60, color='orange')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5)
ax2.set_xlabel('Actual Yield (%)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Predicted Yield (%)', fontsize=12, fontweight='bold')
ax2.set_title(f'Test Set (R² = {test_r2:.4f})', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### 5.7 部分依賴圖

```python
from sklearn.inspection import PartialDependenceDisplay

# 繪製部分依賴圖（使用 method='brute' 呈現真實預測產率 % 尺度）
pdp_feature_labels = ['Temperature (°C)', 'Pressure (bar)', 'Catalyst (g)']
fig, axes = plt.subplots(figsize=(15, 4.5), ncols=3)
PartialDependenceDisplay.from_estimator(
    best_gb,
    X_train,
    features=[0, 1, 2],
    feature_names=pdp_feature_labels,
    method='brute',
    ax=axes,
    grid_resolution=50
)
plt.suptitle('Partial Dependence Plots - Gradient Boosting (Predicted Yield Scale)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 6. 超參數調整 (GridSearchCV)

### 6.1 參數網格設計

```python
from sklearn.model_selection import GridSearchCV

# 定義參數網格（與 Notebook 實作一致，共 729 組 × 5-Fold = 3,645 次擬合）
param_grid = {
    'n_estimators': [100, 150, 200],
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [4, 5, 6],
    'min_samples_split': [10, 20, 30],
    'min_samples_leaf': [5, 10, 15],
    'subsample': [0.8, 0.9, 1.0]
}

print("開始超參數網格搜尋...")
print(f"參數組合總數: {np.prod([len(v) for v in param_grid.values()])}")

# 建立 GridSearchCV
grid_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=RANDOM_STATE),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    verbose=0,
    n_jobs=-1
)

# 執行網格搜尋
grid_search.fit(X_train, y_train)

# 最佳參數
print("\n" + "="*60)
print("最佳參數:")
for param, value in sorted(grid_search.best_params_.items()):
    print(f"  {param}: {value}")
print(f"\n最佳 5-Fold 交叉驗證 R²: {grid_search.best_score_:.4f}")
print("="*60)

# 最佳模型
best_gb = grid_search.best_estimator_
```

### 6.2 最佳模型評估

```python
# 預測
y_pred_train_best = best_gb.predict(X_train)
y_pred_test_best = best_gb.predict(X_test)

# 評估指標
train_r2_best = best_gb.score(X_train, y_train)
test_r2_best = best_gb.score(X_test, y_test)
test_rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_test_best))
test_mae_best = mean_absolute_error(y_test, y_pred_test_best)

print("\n" + "="*60)
print("最佳梯度提升樹模型性能評估")
print("="*60)
print(f"訓練集 R²: {train_r2_best:.4f}")
print(f"測試集 R²: {test_r2_best:.4f}")
print(f"測試集 RMSE: {test_rmse_best:.2f}%")
print(f"測試集 MAE: {test_mae_best:.2f}%")
print(f"過擬合差距: {train_r2_best - test_r2_best:.4f}")
print("="*60)
```

---

## 7. 實驗結果總結與討論

### 7.1 模型性能比較

**實際執行結果**（所有模型皆使用完全相同的 700 筆訓練集 / 300 筆測試集分割， `SEED = 42` ）：

| 模型 | 訓練 $R^2$ | 測試 $R^2$ | 過擬合差距 | 測試 RMSE | 測試 MAE | 單次訓練時間 |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| 隨機森林 (300 trees, `max_depth=12`) | 0.8671 | 0.7216 | 0.1455 | 3.58% | 2.98% | 0.561s |
| 梯度提升樹 (基礎配置，100 trees) | 0.9150 | 0.7558 | 0.1591 | 3.35% | 2.76% | 0.134s |
| 梯度提升樹 (早停機制，實際 105 trees) | 0.8365 | 0.7687 | **0.0678** | 3.26% | **2.67%** | 0.192s |
| **梯度提升樹 (最佳參數，100 trees)** | **0.8411** | **0.7694** | **0.0718** | **3.25%** | **2.68%** | **0.183s** |

> **參考基準**：本模擬數據含標準差 $\sigma = 3.0\%$ 的高斯實驗量測雜訊，理論無雜訊基準為 $R^2 \approx 0.7792$ （雜訊下限 $\mathrm{RMSE} \approx 3.01\%$ ）。最佳梯度提升樹測試 $R^2 = 0.7694$ 、 $\mathrm{RMSE} = 3.25\%$ 已高度逼近物理可達上限！

**關鍵發現**：

1. **性能提升顯著**：
   - 梯度提升樹（最佳參數）測試 $R^2 = 0.7694$ （5-Fold CV $R^2 = 0.7305$ ），相較隨機森林的 `0.7216` 相對提升 **+6.63%**。
   - RMSE 從 `3.58%` 降低至 **3.25%**，誤差相對改善 **+8.99%**。
   - MAE 從 `2.98%` 降低至 **2.68%**，誤差相對改善 **+9.99%**。

2. **過擬合控制大幅進步**：
   - 基礎配置：過擬合差距 `0.1591`（中度過擬合，顯示 `lr=0.10, max_depth=5` 在 100 棵樹下偏複雜）。
   - 最佳參數：透過降低學習率至 `0.05`、限制樹深至 `max_depth=4` 並提高葉節點最小樣本數至 `min_samples_leaf=15`，過擬合差距大幅收斂至 **0.0718**（輕微過擬合，可接受範圍）。
   - 早停機制：僅憑 `n_iter_no_change=15` 在上限 300 棵樹中於 **第 105 棵樹**自動停止（節省 **65.0%** 迭代），測試 $R^2 = 0.7687$ 、過擬合差距更低至 **0.0678**，幾乎與完整 GridSearchCV 並駕齊驅。

3. **訓練效率驚豔**：
   - 梯度提升樹最佳參數單次訓練僅耗時 **0.183s**，比隨機森林（300 棵深樹，**0.561s**）快約 **3 倍**。
   - 原因：本案例特徵數僅 3 個、樣本 700 筆，GBT 採用淺樹（ `max_depth=4` ）且僅需 100 棵樹，計算負擔遠小於 300 棵深達 12 層的隨機森林。

4. **特徵重要性排序**：
   - Temperature：**41.4%**（ `0.4140` ，最重要）
   - Pressure：**35.7%**（ `0.3568` ）
   - Catalyst：**22.9%**（ `0.2292` ）

### 7.2 特徵相關性分析

![相關性矩陣](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/01_correlation_matrix.png)

**分析結果**：
- 各操作變數與產率（Yield）的 **Pearson 線性相關係數**依序為：`Pressure`（ $r = 0.546$ ）> `Catalyst`（ $r = 0.412$ ）> `Temperature`（ $r = 0.132$ ）。
- **關鍵化工洞見（線性相關 vs 非線性重要性）**：`Temperature` 的線性相關係數僅 `0.132`（看似最低），但在後續梯度提升樹的特徵重要性卻以 **41.4%** 高居第一！主因溫度對產率呈現**倒 U 型二次非線性效應**（150–200°C 隨溫度升溫而增加、200–250°C 因熱降解與副反應而下降），正負斜率在全區間線性相關計算中互相抵消。這正凸顯樹模型捕捉非單調化工動力學關係的巨大優勢。
- 特徵彼此間的相關係數皆極低（ $|r| \le 0.029$ ），代表實驗設計各操作變數近似獨立，無多重共線性問題。

### 7.3 學習曲線與早停機制分析

![學習曲線](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/02_learning_curves.png)

**重要觀察**：

1. **收斂軌跡與最佳停止點**：
   - 基礎模型（ `learning_rate=0.10, max_depth=5` ）在前 30 棵樹內誤差迅速下降，測試集於 **第 52 棵樹** 達到最佳表現（Test $R^2 = 0.7645$ ，Test MSE = `10.81`）。
   - 第 52 棵樹之後，訓練 MSE 仍持續下滑至接近 `3.4`，但測試 MSE 略微回升至 `11.21`（第 100 棵樹 Test $R^2 = 0.7558$ ），出現輕微過擬合趨勢。

2. **早停機制實測驗證**：
   - 將早停機制應用於較保守的樹結構（上限 `n_estimators=300, learning_rate=0.05, max_depth=4, min_samples_leaf=15, subsample=0.8, validation_fraction=0.1, n_iter_no_change=15` ），模型自動於 **第 105 棵樹** 停止，**節省 65.0% 不必要的迭代**，同時取得 Test $R^2 = 0.7687$ 、RMSE = `3.26%`、MAE = `2.67%`、過擬合差距僅 `0.0678` 的優異成果。

### 7.4 學習率影響分析

![學習率比較](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/03_learning_rate_comparison.png)

**學習率實驗結果**（固定 `n_estimators=200, max_depth=5, min_samples_split=10, min_samples_leaf=5, subsample=0.8` ）：

| Learning Rate | Train $R^2$ | Test $R^2$ | 過擬合差距 | 單次耗時 | 性能診斷 |
|:---:|:---:|:---:|:---:|:---:|------|
| `0.01` | 0.8247 | 0.7232 | 0.1016 | 0.410s | 步長過小，200 棵樹尚未完全收斂（欠擬合傾向） |
| **`0.05`** | **0.9324** | **0.7429** | **0.1896** | **0.425s** | **200 棵樹條件下測試集表現最佳** |
| `0.10` | 0.9652 | 0.7176 | 0.2476 | 0.413s | 樹數偏多加上步長偏大，已明顯過擬合 |
| `0.30` | 0.9973 | 0.6688 | 0.3285 | 0.414s | 嚴重過擬合（幾乎記住所有雜訊，測試性能大幅惡化） |

**結論**：
- 在 200 棵樹與 `max_depth=5` 條件下，**`learning_rate = 0.05`** 取得最高測試 $R^2$ （`0.7429`）；若將步長拉高至 `0.10` 或 `0.30`，訓練 $R^2$ 飆升至 `0.9652–0.9973`，但測試 $R^2$ 反而跌至 `0.7176` 與 `0.6688`。
- `learning_rate = 0.01` 雖泛化差距最小（`0.1016`），但受限於 200 棵樹尚未收斂完成，需搭配更多樹數（如 500–1000 棵）。
- 實務建議：搭配早停或網格搜尋，從 **`learning_rate = 0.05`** 起步並適度限制 `max_depth`（3–5）最為穩健。

### 7.5 特徵重要性深度分析

![特徵重要性](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/04_feature_importance.png)

**與隨機森林（同測試資料集實測）比較**：

| 特徵 | 梯度提升樹 (Best GBT) | 隨機森林 (RF) | 差異 (GBT − RF) |
|------|:---:|:---:|:---:|
| Temperature | **41.4%** (0.4140) | 36.1% (0.3612) | **+5.3%** |
| Pressure | **35.7%** (0.3568) | **36.5%** (0.3654) | -0.9% |
| Catalyst | **22.9%** (0.2292) | 27.3% (0.2734) | -4.4% |

**關鍵發現**：
- 隨機森林受限於每次節點分裂的隨機特徵抽樣（ `max_features='sqrt'` ）與獨立深樹平均，將 `Pressure`（36.5%）與 `Temperature`（36.1%）評為幾乎並重。
- 梯度提升樹透過序列殘差修正，對「倒 U 型溫度響應＋高溫熱降解懲罰」所產生的局部誤差特別敏感，因此把 `Temperature` 的重要性明顯拉升至 **41.4%**（比 RF 高出 +5.3%），同時將 `Catalyst` 收斂至 `22.9%`，更準確反映物理反應器主控變數的層級關係。

### 7.6 預測精度分析

![預測 vs 實際](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/05_predictions_vs_actual.png)

**散點圖（Parity Plot）分析**：

1. **訓練集表現**（ $R^2 = 0.8411$ ，RMSE = `2.49%`，MAE = `1.97%`）：
   - 預測點緊密沿對角線 $y = x$ 分佈，未因過度擬合而死貼雜訊點（與 `lr=0.30` 的 $R^2 = 0.9973$ 形成鮮明對比）。

2. **測試集表現**（ $R^2 = 0.7694$ ，RMSE = `3.25%`，MAE = `2.68%`）：
   - 測試誤差 RMSE = `3.25%` 僅比模擬實驗固有量測雜訊下限（ $\sigma \approx 3.01\%$ ）高出 `0.24%`，顯示模型幾乎已學盡可解釋的物理訊號。
   - 預測涵蓋 `60–88%` 廣泛產率區間且無系統性偏移；在極端低產率（< 60%）與極端高產率（> 90%）邊緣處呈現輕微向均值回歸現象，符合淺樹集成搭配 `min_samples_leaf=15` 的平滑特性。

### 7.7 部分依賴圖分析

![部分依賴圖](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/06_partial_dependence.png)

**特徵對預測產率的邊際效應**（使用 `method='brute'` 顯示真實預測產率 `%` 尺度）：

1. **Temperature 效應**：
   - 呈現清晰的**倒 U 型曲線**：155°C 時平均預測產率僅約 `69.5%`，隨升溫快速爬升至 **190–210°C** 的高產平台（約 `79.2–79.5%`），超過 220°C 後因熱降解懲罰顯著下滑至 `72.4%`。

2. **Pressure 效應**：
   - 呈**單調遞增**趨勢：低壓區（1.2–2.2 bar）平均產率僅 `70.3–73.0%`（受低壓懲罰影響），加壓至 2.6 bar 以上跨過門檻後穩步攀升，在 4.8 bar 附近達約 `80.4%`。

3. **Catalyst 效應**：
   - 隨催化劑用量增加呈現**邊際效益遞減的對數式上升**：從 0.6 g（約 `71.1%`）增加至 1.5 g（約 `77.8%`）提升顯著，高於 1.6 g 後增速明顯趨緩（符合 $8\ln(1 + 2 C_{\mathrm{norm}})$ 的催化劑飽和物理機制）。

### 7.8 最佳操作條件搜尋

![3D 產率曲面](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/07_yield_surface_3d.png)

**優化結果**（2D 網格搜尋，固定 `Catalyst = 1.50 g` ）：

```
最佳操作條件（梯度提升樹 - 固定 Catalyst = 1.50 g）：
- 最佳溫度：194.90°C
- 最佳壓力：4.92 bar
- 催化劑用量：1.50 g
- 預測最大產率：87.07%

[3D 全域參考（同時放開催化劑 0.5–2.0 g）]：
- T = 194.90°C, P = 4.92 bar, Cat = 1.90 g → 預測最大產率 = 88.15%
```

**3D 曲面與化工操作意涵**：
- 產率曲面清楚呈現「中高溫（~195°C）＋高壓（~4.9 bar）」的山脊峰頂，低溫低壓區產率驟降至 ~64%，而過高溫（> 230°C）則出現熱降解滑落。
- 比較固定 `Catalyst = 1.50 g`（87.07%）與全域 `1.90 g`（88.15%）：催化劑多投入 **+26.7%**，產率僅微增 **+1.08%**；在實務工廠成本評估下，維持 `1.50 g` 往往更具經濟效益！

### 7.9 模型性能對比視覺化

![模型比較](./outputs/P3_Unit11_Gradient_Boosting_Trees/figs/08_model_comparison.png)

**視覺化比較結果**：

1. **$R^2$ 比較**：
   - 測試集表現：**GBT Best (0.7694)** ≈ **GBT EarlyStop (0.7687)** > GBT Base (0.7558) > Random Forest (0.7216)。
   - 透過 GridSearchCV 或早停正則化，GBT 不僅測試精度領先 RF 達 **+6.63%**，更把 Train–Test 過擬合差距從基礎配置的 `0.1591` 與 RF 的 `0.1455` 壓低至 **0.0678–0.0718**。

2. **誤差指標比較**：
   - RMSE：RF (`3.58%`) → GBT Base (`3.35%`) → GBT EarlyStop (`3.26%`) → **GBT Best (`3.25%`)**。
   - MAE：RF (`2.98%`) → GBT Base (`2.76%`) → **GBT EarlyStop (`2.67%`)** ≈ **GBT Best (`2.68%`)**。

### 7.10 超參數調整結果與輸出產物總覽

**GridSearchCV 最佳參數**（729 組 × 5-Fold CV = 3,645 次擬合，最佳 CV $R^2 = 0.7305$ ）：

```python
{
    'learning_rate': 0.05,
    'max_depth': 4,
    'min_samples_leaf': 15,
    'min_samples_split': 10,
    'n_estimators': 100,
    'subsample': 0.8
}
```

**參數選擇解析**：

1. **`learning_rate = 0.05` + `n_estimators = 100`**：
   - 較溫和的步長（0.05）搭配 100 棵樹（ $K = \eta \cdot M = 5$ ）有效避免高學習率對量測雜訊的過度擬合，並與早停實驗（105 棵樹）高度吻合。

2. **`max_depth = 4`**：
   - 比隨機森林的 12 層大幅淺化，單棵樹最多僅切出 $2^4 = 16$ 個葉區域，足以捕捉溫度、壓力、催化劑間的三元交互作用，同時杜絕單樹過擬合。

3. **`min_samples_leaf = 15` + `min_samples_split = 10`**：
   - 強力的葉節點樣本下限（每片葉子至少 15 筆實驗數據）在含 $\sigma = 3\%$ 量測雜訊的化工數據中至關重要，能有效平滑雜訊並抑制極端預測。

4. **`subsample = 0.8`**：
   - 啟用隨機梯度提升（Stochastic Gradient Boosting），每輪隨機抽樣 80% 數據建立殘差樹，結合 Bagging 降變異與 Boosting 降偏差的雙重優勢。

**本單元 Notebook 實作輸出產物總覽**（路徑：`./outputs/P3_Unit11_Gradient_Boosting_Trees/`）：

| 類別 | 檔案名稱 | 內容說明 |
|------|----------|----------|
| **視覺化圖表** | `figs/01_correlation_matrix.png` | 操作變數與產率 Pearson 線性相關性熱圖 |
| **視覺化圖表** | `figs/02_learning_curves.png` | 基礎模型 MSE 與 $R^2$ 學習曲線（標示最佳測試第 52 棵樹） |
| **視覺化圖表** | `figs/03_learning_rate_comparison.png` | 四種學習率（0.01 / 0.05 / 0.10 / 0.30）於 200 棵樹下之性能對照 |
| **視覺化圖表** | `figs/04_feature_importance.png` | 最佳 GBT 模型特徵重要性長條圖（Temperature 41.4% 居冠） |
| **視覺化圖表** | `figs/05_predictions_vs_actual.png` | 訓練集與測試集 Parity Plot（含 RMSE / MAE 註記） |
| **視覺化圖表** | `figs/06_partial_dependence.png` | 三操作變數真實產率尺度部分依賴圖（PDP） |
| **視覺化圖表** | `figs/07_yield_surface_3d.png` | 固定催化劑 1.5 g 之 3D 產率曲面與最佳操作點 |
| **視覺化圖表** | `figs/08_model_comparison.png` | 隨機森林與三種 GBT 配置（基礎／早停／最佳）全面性能比較 |
| **數據報表** | `learning_rate_comparison.csv` | 不同學習率實驗 Train/Test $R^2$ 、過擬合差距與耗時紀錄 |
| **數據報表** | `feature_importance.csv` | 最佳模型特徵重要性數值表 |
| **數據報表** | `model_comparison.csv` | 隨機森林與 GBT 各配置指標對照表 |
| **數據報表** | `model_summary.csv` | 單元實作完整實驗總結報表 |
| **模型檔案** | `models/best_gb_model.pkl` | 經 `joblib` 序列化保存之最佳梯度提升樹模型（170.7 KB） |

---

## 8. 梯度提升樹 vs 隨機森林：深度對比

### 8.1 理論差異

| 維度 | 隨機森林 (RF) | 梯度提升樹 (GBT) |
|------|--------------|------------------|
| **學習策略** | Bagging（並行） | Boosting（序列） |
| **樹的訓練** | 獨立訓練 | 依賴前面樹的結果 |
| **樹的深度** | 深（8-15 層） | 淺（3-6 層） |
| **樹的數量** | 多（100-500） | 適中（50-200） |
| **預測方式** | 簡單平均 | 加權和（學習率） |
| **訓練速度** | 快（可並行） | 慢（必須序列） |
| **準確度** | 高 | 非常高（通常最佳） |
| **過擬合風險** | 低 | 中等（需調學習率） |
| **對異常值** | 魯棒 | 較敏感 |
| **超參數調整** | 相對簡單 | 較複雜（學習率關鍵） |

### 8.2 性能對比

**基於實際執行結果**：

**準確度**：
- 梯度提升樹（最佳參數）Test $R^2 = \mathbf{0.7694}$
- 隨機森林 Test $R^2 = 0.7216$
- **相對提升幅度：+6.63%**（顯著超越一般預期的 2–5%）
- RMSE 改善：**+8.99%**（從 3.58% 降至 3.25%）
- MAE 改善：**+9.99%**（從 2.98% 降至 2.68%）

**訓練時間**：
- 隨機森林（300 trees, `max_depth=12`）：`0.561s`
- 梯度提升樹（最佳參數，100 trees, `max_depth=4`）：**`0.183s`**
- **實測結果：在本案例規模下，梯度提升樹比隨機森林快約 3 倍！**
- 原因：GBT 採用淺樹（ `max_depth=4` ）且僅需 100 棵樹；在大規模高維資料（數十萬筆以上）時 RF 的多核心並行優勢才會浮現，但在中小規模化工實驗數據上，淺樹 GBT 在速度與準確度皆勝出。

**記憶體與部署體積**：
- 隨機森林：300 棵深樹（ `max_depth=12` ），模型體積龐大
- 梯度提升樹：100 棵淺樹（ `max_depth=4` ）， `best_gb_model.pkl` 僅 **170.7 KB**，極適合部署至廠區邊緣裝置或軟感測器

**過擬合控制**：
- 隨機森林 Train–Test 差距：`0.1455`（14.5%）
- 梯度提升樹（最佳參數）Train–Test 差距：**`0.0718`**（7.2%）；早停模型更低至 **`0.0678`**（6.8%）
- **梯度提升樹泛化能力顯著更優**

### 8.3 何時選擇梯度提升樹？

✅ **推薦使用梯度提升樹的情境**：

1. **追求極致準確度**
   - 競賽、關鍵決策
   - 可容忍較長訓練時間

2. **結構化數據**
   - 表格數據（非圖像、文本）
   - 特徵數適中（< 100）

3. **有充足時間調參**
   - 可以仔細調整學習率
   - 可以使用早停機制

4. **資料品質較好**
   - 異常值較少
   - 標註準確

**化工案例**：
- 產率優化（準確度優先）
- 品質預測（精準度要求高）
- 配方設計（探索最佳條件）

### 8.4 何時選擇隨機森林？

✅ **推薦使用隨機森林的情境**：

1. **需要快速原型**
   - 可並行訓練
   - 超參數相對簡單

2. **資料含噪聲/異常值**
   - Bagging 提供更好魯棒性
   - 對異常值不敏感

3. **需要不確定性估計**
   - 可計算預測標準差
   - 預測區間量化

4. **大規模資料**
   - 可利用並行加速
   - 記憶體允許

**化工案例**：
- 即時監控（速度要求）
- 探索性分析（快速迭代）
- 不確定性量化（風險評估）

### 8.5 混合策略

**實務建議**：

1. **開發階段**：
   ```
   決策樹 → 理解數據結構
      ↓
   隨機森林 → 快速建立 baseline
      ↓
   梯度提升樹 → 追求最佳性能
   ```

2. **部署階段**：
   - 離線預測：梯度提升樹（準確度優先）
   - 線上即時：隨機森林（速度優先）

3. **集成多模型**：
   - Stacking：用隨機森林和梯度提升樹作為基礎模型
   - Blending：加權平均兩種模型的預測

---

## 9. 實務應用建議

### 9.1 超參數調整策略

**階段 1：快速原型**
```python
# 使用預設或簡單參數
gb = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3
)
```

**階段 2：粗調**
```python
# 粗網格搜尋
param_grid_coarse = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.3],
    'max_depth': [3, 5, 7]
}
```

**階段 3：細調**
```python
# 基於粗調結果細化
param_grid_fine = {
    'n_estimators': [80, 100, 120],
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [4, 5, 6],
    'min_samples_split': [10, 20, 30]
}
```

### 9.2 學習率與樹數量的權衡

**經驗法則**：
```
學習率 × 樹數量 ≈ 常數 K

K ≈ 10-20（經驗值）

範例：
- learning_rate=0.1, n_estimators=100 → K=10
- learning_rate=0.05, n_estimators=200 → K=10
- learning_rate=0.01, n_estimators=1000 → K=10
```

**推薦配置**：

| 場景 | learning_rate | n_estimators | 備註 |
|------|---------------|--------------|------|
| 快速測試 | 0.1-0.3 | 50-100 | 開發階段 |
| 標準配置 | 0.05-0.1 | 100-200 | 生產環境 |
| 高精度 | 0.01-0.05 | 200-500 | 競賽/關鍵應用 |

### 9.3 早停機制應用

```python
# 推薦配置
gb = GradientBoostingRegressor(
    n_estimators=500,           # 設定較大值
    learning_rate=0.05,
    max_depth=5,
    n_iter_no_change=20,        # 20 次無改善則停止
    validation_fraction=0.1,    # 10% 作驗證
    tol=1e-4,                   # 容忍度
    random_state=42,
    verbose=1
)

gb.fit(X_train, y_train)
print(f"實際訓練: {gb.n_estimators_} 棵樹")
```

**優點**：
- 自動找到最佳樹數量
- 防止過擬合
- 節省訓練時間

### 9.4 化工實務五大黃金守則與常見陷阱

1. **守則一｜淺樹為王（`max_depth = 3–5`）**：Boosting 依賴序列修正殘差，單棵樹過深會立即死背實驗量測雜訊（如本案例最佳 `max_depth = 4` ，遠淺於 RF 的 `12` ）。
2. **守則二｜小步長配早停（Shrinkage + Early Stopping）**：從 `learning_rate = 0.05` 起步並啟用 `n_iter_no_change = 15` ，既可避免高學習率過擬合，又能省下逾 60% 計算迭代。
3. **守則三｜葉節點樣本門檻抗雜訊**：化工感測器常有 2–5% 隨機誤差，設定 `min_samples_leaf = 10–20` 與 `subsample = 0.8` 是穩住泛化差距的關鍵防線。
4. **守則四｜切勿單憑線性相關篩選變數**：如本案例 `Temperature` 線性相關僅 `0.132` 卻是重要性第一（`41.4%`），務必結合 PDP 與特徵重要性判讀非單調動力學關係。
5. **守則五｜嚴守操作域邊界，切忌樹模型外推**：梯度提升樹本質仍為分段常數葉節點加權和，超出訓練溫度／壓力範圍只會停留在邊界常數，絕不可直接用於區間外推預測！

---

## 10. 總結與建議

### 10.1 核心要點

**基於本單元實驗的核心發現**：

1. **序列學習的力量**：
   - 後續樹專注修正前面的殘差，精準逼近複合非線性產率曲面。
   - 基礎模型於第 52 棵樹達峰值（Test $R^2 = 0.7645$ ），而早停模型於 **第 105 棵樹**自動收斂（節省 65.0% 迭代，Test $R^2 = 0.7687$ ）。

2. **學習率與樹數量的協同**：
   - 本案例 GridSearchCV 最佳配置為 **`learning_rate = 0.05`** 搭配 **`n_estimators = 100`**。
   - 學習率對比實驗證實：在 200 棵樹條件下， `learning_rate = 0.05` 測試 $R^2$ 最高（`0.7429`），拉高至 `0.30` 則嚴重過擬合（Train `0.9973` vs Test `0.6688`）。

3. **淺樹與葉節點正則化效果顯著**：
   - 本案例最佳 **`max_depth = 4`**、**`min_samples_leaf = 15`**、**`subsample = 0.8`**（相較 RF 的 `max_depth = 12`）。
   - 模型體積僅 **170.7 KB**，兼具高精準度與輕量部署優勢。

4. **準確度高度逼近理論上限**：
   - 測試 $R^2 = \mathbf{0.7694}$ （RF = `0.7216`，相對提升 **+6.63%**），極接近資料雜訊理論上限（ $R^2 \approx 0.7792$ ）。
   - RMSE 改善 **+8.99%**（3.58% → 3.25%），MAE 改善 **+9.99%**（2.98% → 2.68%）。

5. **泛化能力優異**：
   - Train–Test 差距從基礎配置的 `0.1591` 與 RF 的 `0.1455`，成功收斂至 **`0.0718`**（早停模型更低至 **`0.0678`**）。

6. **訓練效率領先**：
   - 單次訓練時間僅 **`0.183s`**（RF = `0.561s`），在中小規模化工實驗數據上同時達成「更準、更穩、更快、更小」。

### 10.2 化工應用建議

**基於本單元催化反應器案例的實戰建議**：

| 建議 | 說明 | 本案例實測驗證 |
|------|------|----------------|
| **起始配置** | `n_estimators=100, learning_rate=0.05, max_depth=4` | ✅ GridSearchCV 證實為最佳主架構 |
| **正則化組合** | `min_samples_leaf=15, subsample=0.8` | ✅ 將過擬合差距由 `0.1591` 降至 `0.0718` |
| **早停機制** | 設定 `n_iter_no_change=15, validation_fraction=0.1` | ✅ 於 105 棵樹自動停止，節省 65.0% 迭代且 Test $R^2 = 0.7687$ |
| **學習曲線** | 繪製 `staged_predict` 檢查收斂與過擬合轉折點 | ✅ 基礎模型精準定位第 52 棵樹為測試峰值 |
| **與 RF 比較** | 同分割公平基準測試，比較精度、差距與速度 | ✅ GBT 測試 $R^2$ 提升 +6.63%、RMSE 改善 +8.99%、快約 3 倍 |
| **部署考量** | 保存最佳模型並搭配操作域邊界檢查 | ✅ `best_gb_model.pkl` 僅 170.7 KB，首選離線與軟感測部署 |

**實戰性能指標**：
- 測試 $R^2$ ：**0.7694**（優於 RF 的 0.7216，相對提升 +6.63%）
- 測試 RMSE：**3.25%**（優於 RF 的 3.58%，相對改善 +8.99%）
- 測試 MAE：**2.68%**（優於 RF 的 2.98%，相對改善 +9.99%）
- 單次訓練時間：**0.183s**（快於 RF 的 0.561s）
- 過擬合差距：**0.0718**（顯著優於 RF 的 0.1455）
- **結論：梯度提升樹是本催化反應器案例的全面最佳模型**

### 10.3 學習路徑

**已學習的集成模型**：

| 模型 | 單元 | 策略 | 優勢 |
|------|------|------|------|
| **隨機森林** | 本單元前半 | Bagging（並行） | 快速、魯棒、易用 |
| **梯度提升樹** | 本單元 | Boosting（序列） | 準確度最高 |

**進階學習方向**：

1. **XGBoost / LightGBM / CatBoost**：
   - 梯度提升的優化版本
   - 更快、更準、更好用
   - 業界主流（Kaggle 競賽首選）

2. **AdaBoost**：
   - 另一種 Boosting 方法
   - 對異常值更敏感
   - 歷史重要性

3. **Stacking / Blending**：
   - 組合多種模型
   - 進一步提升性能

### 10.4 實務檢查清單

建立梯度提升樹模型時，檢查以下項目：

**資料準備**：
- [ ] 資料清理完成（處理異常值）
- [ ] 特徵縮放（GBT 對特徵尺度不敏感，可選）
- [ ] 資料分割（70/30 或 80/20）

**模型建立**：
- [ ] 選擇合適的學習率（0.05-0.1）
- [ ] 設定適當的樹數量（100-200 或使用早停）
- [ ] 限制樹的深度（3-6 層）
- [ ] 考慮子採樣（0.8-0.9）

**訓練與驗證**：
- [ ] 啟用早停機制
- [ ] 監控訓練過程（verbose=1）
- [ ] 繪製學習曲線
- [ ] 檢查收斂性

**性能評估**：
- [ ] 計算 R², RMSE, MAE
- [ ] 檢查過擬合程度（Train-Test 差距）
- [ ] 與隨機森林比較
- [ ] 分析特徵重要性
- [ ] 繪製部分依賴圖

**部署考量**：
- [ ] 儲存最佳模型
- [ ] 記錄超參數配置
- [ ] 估計預測時間
- [ ] 考慮模型大小

---

## 11. 參考資料

**經典論文**：
- Friedman, J. H. (2001). "Greedy function approximation: A gradient boosting machine." *Annals of Statistics*, 29(5), 1189-1232.
- Friedman, J. H. (2002). "Stochastic gradient boosting." *Computational Statistics & Data Analysis*, 38(4), 367-378.

**sklearn 官方文件**：
- [GradientBoostingRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
- [Ensemble Methods Guide](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)
- [User Guide: Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-tree-boosting)

**進階閱讀**：
- Chen, T., & Guestrin, C. (2016). "XGBoost: A scalable tree boosting system." *KDD 2016*.
- Ke, G., et al. (2017). "LightGBM: A highly efficient gradient boosting decision tree." *NIPS 2017*.

**化工應用文獻**：
- Zendehboudi, S., et al. (2018). "Applications of hybrid models in chemical, petroleum, and energy systems: A systematic review." *Applied Energy*, 228, 2539-2566.

---

**課程結束**

**下一單元**：Unit 11 - 支持向量機 (Support Vector Machine)

**問題與討論**：歡迎課後與老師交流！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit11 Gradient Boosting Trees 梯度提升樹
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---