# Unit 11: 決策樹回歸 (Decision Tree Regression)

**課程名稱**：AI 在化工上之應用 (ChemE 3590)  
**課程單元**：Part 3 - Unit 11 決策樹回歸  
**授課教師**：莊曜禎 助理教授  
**單元主題**：決策樹回歸模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解決策樹回歸的基本原理與樹狀結構
2. 掌握節點分裂準則（MSE、MAE）與特徵選擇機制
3. 使用 `sklearn.tree.DecisionTreeRegressor` 建立模型
4. 理解決策樹的超參數（深度、樣本數、特徵數）
5. 診斷與防止決策樹過擬合（剪枝策略）
6. 應用決策樹於化工製程預測問題
7. 視覺化決策樹結構與決策邊界

---

## 1. 決策樹回歸簡介

### 1.1 什麼是決策樹回歸？

**決策樹回歸 (Decision Tree Regression)** 是一種基於樹狀結構的非參數監督式學習方法，通過一系列的**二元決策規則**將特徵空間遞迴地分割成多個區域，每個區域內的樣本預測值為該區域內所有樣本的**平均值**（或中位數）。

**核心概念**：
- 樹狀結構由**節點 (Nodes)** 和**分支 (Branches)** 組成
- **根節點 (Root Node)**：整個資料集
- **內部節點 (Internal Nodes)**：決策點，基於某個特徵進行分裂
- **葉節點 (Leaf Nodes)**：最終預測值

**決策過程**：
```
輸入特徵 x → 根節點 → 判斷條件 → 左子樹/右子樹 → ... → 葉節點 → 預測值 ŷ
```

### 1.2 決策樹與線性模型的差異

| 特性 | 線性/多項式回歸 | 決策樹回歸 |
|------|----------------|-----------|
| **模型形式** | 參數化，固定函數形式 | 非參數化，自適應結構 |
| **決策邊界** | 線性或平滑曲線 | 分段常數（階梯狀） |
| **特徵關係** | 加性關係 | 自動捕捉交互作用 |
| **可解釋性** | 係數解釋 | 規則序列解釋 |
| **外推能力** | 可外推 | 無法外推（限於訓練範圍） |
| **對異常值敏感度** | 高（基於平方誤差） | 較低（分裂規則較穩健） |

### 1.3 決策樹的優勢

1. **非參數性質**：無需假設資料分佈形式
2. **自動特徵選擇**：演算法自動選擇重要特徵
3. **處理非線性**：捕捉複雜的非線性關係
4. **交互作用**：自動考慮特徵間的交互效應
5. **可解釋性**：決策路徑直觀易懂
6. **混合資料**：可同時處理數值和類別特徵
7. **無需標準化**：對特徵尺度不敏感

### 1.4 化工領域應用案例

| 應用領域 | 預測目標 | 輸入特徵 |
|---------|---------|---------|
| **反應工程** | 轉化率、選擇性 | 溫度、壓力、催化劑量 |
| **分離程序** | 產品純度 | 進料組成、塔板數、回流比 |
| **製程控制** | 產品品質 | 操作參數、原料性質 |
| **設備診斷** | 設備狀態 | 溫度、壓力、流量異常 |
| **配方優化** | 產品性能 | 配方組成、製程條件 |

---

## 2. 決策樹的數學原理

### 2.1 樹結構的數學表示

設訓練資料集為 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ ，其中：
- $\mathbf{x}_i \in \mathbb{R}^p$ ： $p$ 維特徵向量
- $y_i \in \mathbb{R}$ ：連續目標變數

決策樹將特徵空間 $\mathbb{R}^p$ 分割成 $M$ 個不重疊的區域 $\{R_1, R_2, \ldots, R_M\}$ ，對於任意輸入 $\mathbf{x}$ ，模型預測為：

$$
f(\mathbf{x}) = \sum_{m=1}^{M} c_m \cdot \mathbb{1}(\mathbf{x} \in R_m)
$$

其中：
- $c_m$ ：區域 $R_m$ 的預測常數（通常為該區域內樣本的平均值）
- $\mathbb{1}(\cdot)$ ：指示函數

### 2.2 節點分裂準則

#### 2.2.1 均方誤差 (Mean Squared Error, MSE)

對於節點 $t$ 包含的樣本集 $\mathcal{D}_t = \{(\mathbf{x}_i, y_i) \mid \mathbf{x}_i \in R_t\}$ ，該節點的 **MSE** 定義為：

$$
\mathrm{MSE}(t) = \frac{1}{N_t} \sum_{i \in \mathcal{D}_t} (y_i - \bar{y}_t)^2
$$

其中：
- $N_t = |\mathcal{D}_t|$ ：節點內樣本數
- $\bar{y}_t = \frac{1}{N_t} \sum_{i \in \mathcal{D}_t} y_i$ ：節點內樣本平均值

#### 2.2.2 最優分裂點選擇

對於特徵 $j$ 和分裂閾值 $s$ ，將節點 $t$ 分裂為左右子節點：

$$
\begin{aligned}
R_{\mathrm{left}}(j, s) &= \{\mathbf{x} \mid x_j \leq s\} \\
R_{\mathrm{right}}(j, s) &= \{\mathbf{x} \mid x_j > s\}
\end{aligned}
$$

**最優分裂點** $(j^*, s^*)$ 使得分裂後的總 MSE 最小：

$$
(j^*, s^*) = \arg\min_{j, s} \left[ N_{\mathrm{left}} \cdot \mathrm{MSE}_{\mathrm{left}} + N_{\mathrm{right}} \cdot \mathrm{MSE}_{\mathrm{right}} \right]
$$

等價於**最大化雜質減少量 (Impurity Reduction)**：

$$
\Delta I(t, j, s) = \mathrm{MSE}(t) - \left( \frac{N_{\mathrm{left}}}{N_t} \mathrm{MSE}_{\mathrm{left}} + \frac{N_{\mathrm{right}}}{N_t} \mathrm{MSE}_{\mathrm{right}} \right)
$$

#### 2.2.3 平均絕對誤差 (MAE)

對於對異常值更穩健（魯棒）的情況，可使用 **MAE** 準則：

$$
\mathrm{MAE}(t) = \frac{1}{N_t} \sum_{i \in \mathcal{D}_t} |y_i - \tilde{y}_t|
$$

其中 $\tilde{y}_t$ 為節點內樣本的**中位數**。

### 2.3 樹的生長演算法（CART）

**CART (Classification and Regression Trees)** 是最常用的決策樹演算法：

**演算法流程**：

1. **初始化**：整個訓練集作為根節點
2. **遞迴分裂**：
   - 對於每個內部節點 $t$ ：
     - 遍歷所有特徵 $j = 1, \ldots, p$
     - 對每個特徵，遍歷所有可能的分裂點 $s$
     - 選擇使雜質減少量最大的 $(j^*, s^*)$
     - 若雜質減少量 > 閾值，則分裂為左右子節點
     - 否則，標記為葉節點
3. **終止條件**：
   - 達到最大深度 `max_depth`
   - 節點樣本數 < `min_samples_split`
   - 葉節點樣本數 < `min_samples_leaf`
   - 雜質減少量 < `min_impurity_decrease`
4. **預測**：葉節點的預測值為該節點內所有樣本的平均值

**時間複雜度**：
- 訓練： $O(N \cdot p \cdot \log N)$ （平衡樹情況）
- 預測： $O(\log N)$

### 2.4 特徵重要性 (Feature Importance)

特徵 $j$ 的重要性定義為該特徵在所有節點分裂中貢獻的**總雜質減少量**：

$$
\mathrm{Importance}(j) = \sum_{t \text{ splits on } j} \frac{N_t}{N} \cdot \Delta I(t)
$$

標準化（歸一化）後：

$$
\mathrm{Importance}_{\mathrm{norm}}(j) = \frac{\mathrm{Importance}(j)}{\sum_{j'=1}^{p} \mathrm{Importance}(j')}
$$

**解釋**：
- 重要性高的特徵在樹的上層節點出現頻率高
- 對減少預測誤差貢獻大

---

## 3. 決策樹的超參數

### 3.1 樹複雜度參數

| 超參數 | 說明 | 預設值 | 建議範圍 |
|--------|------|--------|---------|
| `max_depth` | 樹的最大深度 | `None`（無限制） | 2-20 |
| `min_samples_split` | 分裂內部節點所需的最小樣本數 | 2 | 2-20 |
| `min_samples_leaf` | 葉節點所需的最小樣本數 | 1 | 1-10 |
| `max_leaf_nodes` | 最大葉節點數 | `None` | 10-100 |
| `min_impurity_decrease` | 分裂所需的最小雜質減少量 | 0.0 | 0.0-0.01 |

### 3.2 特徵選擇參數

| 超參數 | 說明 | 預設值 | 選項 |
|--------|------|--------|------|
| `max_features` | 每次分裂考慮的最大特徵數 | `None`（所有特徵） | `'sqrt'`, `'log2'`, `int`, `float` |
| `splitter` | 分裂策略 | `'best'` | `'best'`, `'random'` |

**`max_features` 說明**：
- `None`：使用所有特徵（註：舊版 `scikit-learn` 曾支援 `'auto'`，自 1.3 版起已移除）
- `'sqrt'`： $\sqrt{p}$ 個特徵
- `'log2'`： $\log_2(p)$ 個特徵
- `int`：固定數量
- `float`：比例（如 0.5 表示 50%）

### 3.3 其他參數

| 超參數 | 說明 | 預設值 |
|--------|------|--------|
| `criterion` | 分裂準則 | `'squared_error'` (MSE) |
| `random_state` | 隨機種子 | `None` |
| `ccp_alpha` | 成本複雜度剪枝參數 | 0.0 |

---

## 4. 過擬合與剪枝策略

### 4.1 過擬合的原因

決策樹容易**過擬合**的原因：

1. **無限增長**：若不設限制，樹會一直分裂直到每個葉節點只有一個樣本
2. **記憶訓練集**：對訓練資料過度擬合，捕捉雜訊而非真實規律
3. **決策邊界複雜**：生成過於複雜的階梯狀邊界

**典型症狀**：
- 訓練集 $R^2 \approx 1.0$ （完美擬合）
- 測試集 $R^2 \ll$ 訓練集 $R^2$ （泛化能力差）

### 4.2 預剪枝 (Pre-Pruning)

**策略**：在樹生長過程中提前停止分裂

**方法**：
1. **限制深度**：`max_depth=5`
2. **限制樣本數**：`min_samples_split=20`, `min_samples_leaf=10`
3. **限制雜質減少**：`min_impurity_decrease=0.01`
4. **限制葉節點數**：`max_leaf_nodes=50`

**優點**：計算效率高，訓練速度快  
**缺點**：可能過早停止，錯過後續的優秀分裂

### 4.3 後剪枝 (Post-Pruning)

**策略**：先生長完整的樹，再從下往上移除不必要的子樹

**成本複雜度剪枝 (Cost-Complexity Pruning, CCP)**：

定義樹 $T$ 的成本複雜度為：

$$
R_\alpha(T) = R(T) + \alpha \cdot |T|
$$

其中：
- $R(T) = \sum_{m=1}^{|T|} N_m \cdot \mathrm{MSE}_m$ ：樹的總誤差
- $|T|$ ：葉節點數（樹的複雜度）
- $\alpha \geq 0$ ：複雜度懲罰係數

**過程**：
1. 生長完整的樹 $T_0$
2. 對於每個內部節點 $t$ ，計算移除該子樹後的成本變化
3. 選擇 $\alpha$ 值，剪除不值得保留的子樹
4. 使用交叉驗證選擇最佳 $\alpha$

**sklearn 實現**：
```python
from sklearn.tree import DecisionTreeRegressor

# 訓練完整的樹
tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)

# 計算剪枝路徑
path = tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

# 訓練不同 alpha 的樹，選擇最佳 alpha
```

### 4.4 超參數調整策略

**推薦流程**：

1. **先粗調 `max_depth`**：
   ```python
   from sklearn.model_selection import GridSearchCV
   
   param_grid = {'max_depth': [3, 5, 7, 10, 15, 20, None]}
   grid = GridSearchCV(DecisionTreeRegressor(), param_grid, cv=5)
   ```

2. **再細調其他參數**：
   ```python
   param_grid = {
       'max_depth': [5, 7, 10],
       'min_samples_split': [2, 5, 10],
       'min_samples_leaf': [1, 2, 4]
   }
   ```

3. **驗證最終模型**：
   - 訓練集 vs 測試集性能
   - 學習曲線分析
   - 樹結構視覺化

---

## 5. sklearn 實作：DecisionTreeRegressor

### 5.1 基本用法

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# 生成資料
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 建立模型
tree_model = DecisionTreeRegressor(
    max_depth=5,                    # 最大深度
    min_samples_split=10,           # 分裂最小樣本數
    min_samples_leaf=5,             # 葉節點最小樣本數
    random_state=42
)

# 訓練模型
tree_model.fit(X_train, y_train)

# 預測
y_pred_train = tree_model.predict(X_train)
y_pred_test = tree_model.predict(X_test)

# 評估
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
print(f"Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
```

### 5.2 視覺化決策樹結構

```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 10))
plot_tree(
    tree_model,
    feature_names=['Temperature', 'Pressure', 'Catalyst'],
    filled=True,               # 填充顏色
    rounded=True,              # 圓角方框
    fontsize=10
)
plt.title("Decision Tree Structure")
plt.show()
```

### 5.3 匯出樹的文字描述

```python
from sklearn.tree import export_text

tree_rules = export_text(
    tree_model,
    feature_names=['Temperature', 'Pressure', 'Catalyst']
)
print(tree_rules)
```

**輸出範例**：
```
|--- Temperature <= 180.0
|   |--- Pressure <= 2.5
|   |   |--- value: [85.3]
|   |--- Pressure > 2.5
|   |   |--- value: [88.1]
|--- Temperature > 180.0
|   |--- value: [92.5]
```

### 5.4 特徵重要性分析

```python
# 取得特徵重要性
importances = tree_model.feature_importances_
feature_names = ['Temperature', 'Pressure', 'Catalyst']

# 排序
indices = np.argsort(importances)[::-1]

# 繪圖
plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), [feature_names[i] for i in indices])
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.show()

# 列印
for i in indices:
    print(f"{feature_names[i]}: {importances[i]:.4f}")
```

---

## 6. 化工案例：反應器操作優化

### 6.1 問題描述

**背景**：催化反應器生產某化學品，產率受溫度、壓力、催化劑用量影響。

**目標**：建立決策樹模型預測產率，並找出最佳操作條件。

**資料特徵**：
- **溫度 (Temperature)**：150-250°C
- **壓力 (Pressure)**：1-5 bar
- **催化劑用量 (Catalyst)**：0.5-2.0 g
- **目標變數**：產率 (Yield)：70-95%

**資料規模**：100 個實驗數據點（模擬生成，70/30 分割為訓練集與測試集）

> **演練檔案與執行環境**：本案例完整程式碼與執行結果對應至 `Unit11_Decision_Tree.ipynb`（執行環境：`numpy 1.26.4`、`pandas 2.3.3`、`scipy 1.15.2`、`matplotlib 3.10.8`、`scikit-learn 1.7.2`，隨機種子 `RANDOM_STATE = 42`），所有產出圖表、模型與數據檔皆儲存於 `outputs/P3_Unit11_Decision_Tree/`。

### 6.2 資料生成（模擬實驗數據）

為了展示決策樹捕捉非線性效應、變數交互作用與閾值跳躍的能力，先將操作變數標準化至 $[0, 1]$ 區間：

$$
\tilde{T} = \frac{T - 150}{100}, \quad \tilde{P} = \frac{P - 1}{4}, \quad \tilde{C} = \frac{C - 0.5}{1.5}
$$

再組合線性基礎效應、高溫分段拋物線懲罰、溫催交互作用、壓催協同效應、高壓高催化劑閾值增益以及高斯量測雜訊 $\varepsilon \sim \mathcal{N}(0, 1.5^2)$ ，並限制於 70–95 % 之物理範圍內：

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 100

# 生成特徵
temperature = np.random.uniform(150, 250, n_samples)
pressure = np.random.uniform(1, 5, n_samples)
catalyst = np.random.uniform(0.5, 2.0, n_samples)

# 複雜的非線性關係（決策樹能捕捉）
# 標準化特徵至 0-1 範圍
temp_normalized = (temperature - 150) / 100
pressure_normalized = (pressure - 1) / 4
catalyst_normalized = (catalyst - 0.5) / 1.5

# 基礎產率：溫度與壓力的線性基礎效應
yield_base = 72 + 15 * temp_normalized + 8 * pressure_normalized

# 溫度過高懲罰
temp_penalty = -5 * (temp_normalized - 0.6) ** 2 * (temp_normalized > 0.6)

# 交互作用
interaction_effect = 3 * catalyst_normalized * (temp_normalized > 0.4) * (temp_normalized < 0.8)

# 協同效應
synergy_effect = 2.5 * pressure_normalized * catalyst_normalized

# 閾值效應
threshold_effect = 2 * (pressure > 3.5).astype(int) * (catalyst > 1.5).astype(int)

# 加入高斯雜訊
noise = np.random.normal(0, 1.5, n_samples)

# 最終產率
yield_value = yield_base + temp_penalty + interaction_effect + synergy_effect + threshold_effect + noise
yield_value = np.clip(yield_value, 70, 95)

# 建立 DataFrame
data = pd.DataFrame({
    'Temperature': temperature,
    'Pressure': pressure,
    'Catalyst': catalyst,
    'Yield': yield_value
})
```

**資料概覽（`data.head()` 前 5 筆模擬實驗數據）**：

| Index | Temperature (°C) | Pressure (bar) | Catalyst (g) | Yield (%) |
|:-----:|:----------------:|:--------------:|:------------:|:---------:|
| 0 | 187.454012 | 1.125717 | 1.463047 | 77.988339 |
| 1 | 245.071431 | 3.545642 | 0.626210 | 89.893464 |
| 2 | 223.199394 | 2.257424 | 0.742443 | 89.235470 |
| 3 | 209.865848 | 3.034283 | 1.847831 | 89.837430 |
| 4 | 165.601864 | 4.630266 | 1.409644 | 79.939034 |

**資料統計**：
- 總樣本數：100（全體產率平均 84.43%、標準差 5.75%、範圍 72.24–95.00%）
- 訓練集：70 (70%)，產率平均 84.67%、標準差 5.53%、範圍 72.24–95.00%
- 測試集：30 (30%)，產率平均 83.88%、標準差 6.10%、範圍 73.32–95.00%

**完整描述統計（`data.describe()` 輸出）**：

| 統計量 | Temperature (°C) | Pressure (bar) | Catalyst (g) | Yield (%) |
|--------|:----------------:|:--------------:|:------------:|:---------:|
| count  | 100              | 100            | 100          | 100       |
| mean   | 197.02           | 2.99           | 1.28         | 84.43     |
| std    | 29.75            | 1.17           | 0.44         | 5.75      |
| min    | 150.55           | 1.03           | 0.51         | 72.24     |
| 25%    | 169.32           | 1.97           | 0.92         | 80.19     |
| 50%    | 196.41           | 3.02           | 1.34         | 84.75     |
| 75%    | 223.02           | 4.06           | 1.63         | 88.59     |
| max    | 248.69           | 4.94           | 1.99         | 95.00     |

**產率邊界分析**：
- 達到上限 (95%) 的樣本數：5 個 (5.0%)
- 達到下限 (70%) 的樣本數：0 個 (0.0%)

> 說明：5% 的樣本因 `np.clip` 截斷而達到 95% 上限，無樣本落在 70% 下限，顯示資料整體偏向中高產率分佈。訓練集與測試集的目標分佈相當一致（均值分別為 84.67% 與 83.88%）。

**探索性資料分析**：

![特徵分佈圖](outputs/P3_Unit11_Decision_Tree/figs/01_feature_distributions.png)

**圖說**：三個輸入特徵（溫度、壓力、催化劑用量）及目標產率的直方圖分佈。溫度、壓力與催化劑用量皆大致均勻分佈（符合隨機均勻採樣設計），產率集中於 72.24–95.00% 範圍。

![特徵與產率關係圖](outputs/P3_Unit11_Decision_Tree/figs/02_feature_vs_yield.png)

**圖說**：各特徵與產率的散佈圖。溫度與產率呈明顯正相關且在高溫段趨緩；壓力對產率亦具正向影響；催化劑用量單獨對產率的邊際趨勢相對分散，須與溫度、壓力組合共同考量其交互與閾值效應。

![相關性矩陣](outputs/P3_Unit11_Decision_Tree/figs/03_correlation_matrix.png)

**圖說**：特徵與產率的 Pearson 相關係數矩陣（採對稱色階 $[-1, 1]$ ）。溫度與產率線性相關性最高（ $r = 0.787$ ），壓力次之（ $r = 0.472$ ），催化劑與產率線性相關性較低（ $r = 0.095$ ），因為催化劑主要透過與溫度、壓力的非線性交互作用與閾值增益影響產率。三個輸入特徵兩兩之間幾乎無共線性（ $|r| < 0.15$ ）。

**與目標變數 `Yield` 之 Pearson 相關係數排序（Notebook 輸出）**：

| 變數 | 與 `Yield` 之相關係數 $r$ | 線性關聯強度解讀 |
|------|:-------------------------:|------------------|
| `Yield` | 1.000000 | 目標變數本身 |
| `Temperature` | 0.786752 | 強正相關（最主要線性驅動因子） |
| `Pressure` | 0.471568 | 中度正相關（次要正向操作因子） |
| `Catalyst` | 0.095101 | 弱線性相關（主要透過非線性交互與閾值生效） |

### 6.3 實驗結果分析

#### 6.3.1 模型比較

我們先訓練兩個基準決策樹模型進行比較：

| 模型 | 實際深度 | 葉節點數 | 訓練集 $R^2$ | 測試集 $R^2$ | 訓練集 RMSE | 測試集 RMSE |
|------|:--------:|:--------:|:------------:|:------------:|:-----------:|:-----------:|
| **模型 A：無限制樹** | 11 | 68 | 1.0000 | 0.9013 | 0.00 | 1.92 |
| **模型 B：受控樹 (`max_depth=5, min_samples_split=10, min_samples_leaf=5`)** | 4 | 11 | 0.9019 | 0.7977 | 1.73 | 2.75 |

**關鍵觀察**：
- **模型 A（無限制樹）**：長至深度 11、共 68 個葉節點（幾乎等於 70 筆訓練樣本），完美記憶訓練集（ $R^2 = 1.0000$ 、 $\mathrm{RMSE} = 0.00$ ），屬於典型的高變異過擬合結構（訓練/測試 $R^2$ 差距 = 0.0987）。
- **模型 B（手動受控樹）**：在僅有 70 筆訓練樣本的條件下，同時設定 `min_samples_split=10` 與 `min_samples_leaf=5` 過於嚴格，導致樹深度僅達 4、葉節點縮減至 11 個；不僅測試集 $R^2$ 由 0.9013 大幅降至 0.7977（ $\mathrm{RMSE}$ 惡化至 2.75），訓練/測試 $R^2$ 差距（0.1042）反較模型 A 更大，反映**預剪枝過嚴導致的欠擬合（高偏差）傾向**。
- **啟示**：手動憑經驗設定剪枝門檻容易過鬆或過嚴，因此需透過下一節的交叉驗證網格搜尋（`GridSearchCV`）系統性尋找最佳超參數平衡點。本比較結果已儲存至 `outputs/P3_Unit11_Decision_Tree/model_comparison.csv`。

#### 6.3.2 超參數優化結果

通過 **5-fold 交叉驗證網格搜尋**（測試 5 × 4 × 4 = 80 種參數組合、共 400 次模型擬合），找到最佳超參數組合：

```text
最佳參數：
  - max_depth: 7
  - min_samples_leaf: 2
  - min_samples_split: 2

最佳 CV R²: 0.7332
```

**最佳模型性能與三模型對照**：

| 模型 | 樹深度 | 葉節點數 | 訓練集 $R^2$ | 訓練集 RMSE (%) | 測試集 $R^2$ | 測試集 RMSE (%) | 測試集 MAE (%) |
|------|:------:|:--------:|:------------:|:---------------:|:------------:|:---------------:|:--------------:|
| 模型 A：無限制樹 | 11 | 68 | 1.0000 | 0.00 | 0.9013 | 1.92 | — |
| 模型 B：手動受控樹 | 4 | 11 | 0.9019 | 1.73 | 0.7977 | 2.75 | — |
| **最佳模型（GridSearchCV）** | **7** | **30** | **0.9736** | **0.90** | **0.8759** | **2.15** | **1.73** |

**性能分析**：
- 測試集 $R^2 = 0.8759$ 表示模型可解釋 87.59% 的產率變異；平均絕對誤差 $\mathrm{MAE} = 1.73\%$ 、均方根誤差 $\mathrm{RMSE} = 2.15\%$ ，接近資料本身所含之量測雜訊水準（ $\sigma = 1.5\%$ ）。
- 相較於模型 A（68 個葉節點），最佳模型將葉節點大幅精簡 56% 至 30 個，顯著降低樹結構複雜度並提升規則可讀性；相較於模型 B（欠擬合，測試集 $R^2 = 0.7977$ ），測試集解釋力提升近 0.08。
- 最佳模型已透過 `joblib` 儲存至 `outputs/P3_Unit11_Decision_Tree/models/best_decision_tree.joblib`。

#### 6.3.3 特徵重要性分析

![特徵重要性圖](outputs/P3_Unit11_Decision_Tree/figs/04_feature_importance.png)

**圖說**：最佳決策樹之特徵重要性水平條形圖（由上至下依重要性降冪排列）。`Temperature` 貢獻超過六成（0.632），`Pressure` 約佔三分之一（0.339），`Catalyst` 則佔 0.028；完整數值已輸出至 `outputs/P3_Unit11_Decision_Tree/feature_importance.csv`。

**特徵重要性排名**：

| 排名 | 特徵 | 重要性（精確值） | 權重佔比 | 解釋 |
|:----:|------|:----------------:|:--------:|------|
| 1 | `Temperature` | 0.632348 | 63.2% | 溫度是影響產率的最關鍵因素，貢獻 63.2% 的雜質減少權重 |
| 2 | `Pressure` | 0.339227 | 33.9% | 壓力次之，貢獻 33.9% 的決策權重 |
| 3 | `Catalyst` | 0.028426 | 2.8% | 催化劑用量影響相對較小，僅貢獻 2.8% |

**化工意義**：
- **溫度主導性**：符合阿倫尼烏斯定律 (Arrhenius equation)，溫度對反應速率的影響呈指數關係
- **壓力效應**：對氣相反應，壓力增加會提高反應物濃度，進而提升轉化率
- **催化劑角色**：在本案例中催化劑主要起輔助作用，可能在高溫區域才顯著影響產率（交互作用）

#### 6.3.4 決策規則解讀

決策樹生成的關鍵路徑規則（依樹的實際分裂順序）：

![決策樹結構圖](outputs/P3_Unit11_Decision_Tree/figs/05_tree_structure.png)

**圖說**：最佳模型（`max_depth=7`）的完整決策樹結構。每個節點顯示分裂條件、`squared_error`、樣本比例及預測值。根節點以溫度 190.81°C 為第一分裂點，最右下角葉節點（`value = 95.0`）即為最高產率區。

```
1. Temperature <= 190.81°C
   ├─ Pressure <= 3.06 bar → 低產率區 (73.52–80.29%)
   └─ Pressure > 3.06 bar → 中產率區 (79.00–87.69%)

2. Temperature > 190.81°C
   ├─ Pressure <= 3.53 bar → 中高產率區 (82.83–89.15%)
   └─ Pressure > 3.53 bar
      ├─ Temperature <= 202.85°C → 高產率區 (88.73%)
      └─ Temperature > 202.85°C → 更高產率區 (89.77–95.00%)
         ├─ Catalyst <= 0.77 g → 次高產率區 (89.77–91.52%)
         └─ Catalyst > 0.77 g
            ├─ Pressure <= 4.47 bar → 高產率區 (92.11–93.46%)
            └─ Pressure > 4.47 bar → 頂級產率區 (95.00%)
```

**完整決策規則（`export_text` 輸出，儲存於 `tree_rules.txt`）**：

```
|--- Temperature <= 190.81
|   |--- Pressure <= 3.06
|   |   |--- Temperature <= 159.52
|   |   |   |--- Pressure <= 2.30
|   |   |   |   |--- value: [73.52]
|   |   |   |--- Pressure >  2.30
|   |   |   |   |--- value: [76.38]
|   |   |--- Temperature >  159.52
|   |   |   |--- Pressure <= 2.01
|   |   |   |   |--- Temperature <= 173.98
|   |   |   |   |   |--- value: [76.48]
|   |   |   |   |--- Temperature >  173.98
|   |   |   |   |   |--- value: [78.12]
|   |   |   |--- Pressure >  2.01
|   |   |   |   |--- Catalyst <= 1.48
|   |   |   |   |   |--- value: [80.29]
|   |   |   |   |--- Catalyst >  1.48
|   |   |   |   |   |--- value: [78.52]
|   |--- Pressure >  3.06
|   |   |--- Pressure <= 4.64
|   |   |   |--- Catalyst <= 0.95
|   |   |   |   |--- Temperature <= 166.01
|   |   |   |   |   |--- value: [79.00]
|   |   |   |   |--- Temperature >  166.01
|   |   |   |   |   |--- Catalyst <= 0.74
|   |   |   |   |   |   |--- value: [81.95]
|   |   |   |   |   |--- Catalyst >  0.74
|   |   |   |   |   |   |--- value: [81.01]
|   |   |   |--- Catalyst >  0.95
|   |   |   |   |--- Temperature <= 161.40
|   |   |   |   |   |--- value: [81.77]
|   |   |   |   |--- Temperature >  161.40
|   |   |   |   |   |--- Temperature <= 180.80
|   |   |   |   |   |   |--- Temperature <= 173.37
|   |   |   |   |   |   |   |--- value: [83.24]
|   |   |   |   |   |   |--- Temperature >  173.37
|   |   |   |   |   |   |   |--- value: [85.16]
|   |   |   |   |   |--- Temperature >  180.80
|   |   |   |   |   |   |--- value: [81.80]
|   |   |--- Pressure >  4.64
|   |   |   |--- value: [87.69]
|--- Temperature >  190.81
|   |--- Pressure <= 3.53
|   |   |--- Temperature <= 213.04
|   |   |   |--- Pressure <= 2.70
|   |   |   |   |--- Temperature <= 206.96
|   |   |   |   |   |--- Pressure <= 1.99
|   |   |   |   |   |   |--- Catalyst <= 1.50
|   |   |   |   |   |   |   |--- value: [83.78]
|   |   |   |   |   |   |--- Catalyst >  1.50
|   |   |   |   |   |   |   |--- value: [84.18]
|   |   |   |   |   |--- Pressure >  1.99
|   |   |   |   |   |   |--- value: [85.17]
|   |   |   |   |--- Temperature >  206.96
|   |   |   |   |   |--- value: [82.83]
|   |   |   |--- Pressure >  2.70
|   |   |   |   |--- value: [87.50]
|   |   |--- Temperature >  213.04
|   |   |   |--- Temperature <= 235.89
|   |   |   |   |--- Temperature <= 227.31
|   |   |   |   |   |--- Pressure <= 2.31
|   |   |   |   |   |   |--- value: [87.16]
|   |   |   |   |   |--- Pressure >  2.31
|   |   |   |   |   |   |--- value: [88.79]
|   |   |   |   |--- Temperature >  227.31
|   |   |   |   |   |--- Pressure <= 2.13
|   |   |   |   |   |   |--- value: [85.76]
|   |   |   |   |   |--- Pressure >  2.13
|   |   |   |   |   |   |--- value: [85.94]
|   |   |   |--- Temperature >  235.89
|   |   |   |   |--- value: [89.15]
|   |--- Pressure >  3.53
|   |   |--- Temperature <= 202.85
|   |   |   |--- value: [88.73]
|   |   |--- Temperature >  202.85
|   |   |   |--- Catalyst <= 0.77
|   |   |   |   |--- Catalyst <= 0.67
|   |   |   |   |   |--- value: [91.52]
|   |   |   |   |--- Catalyst >  0.67
|   |   |   |   |   |--- value: [89.77]
|   |   |   |--- Catalyst >  0.77
|   |   |   |   |--- Pressure <= 4.47
|   |   |   |   |   |--- Catalyst <= 1.38
|   |   |   |   |   |   |--- value: [92.11]
|   |   |   |   |   |--- Catalyst >  1.38
|   |   |   |   |   |   |--- value: [93.46]
|   |   |   |   |--- Pressure >  4.47
|   |   |   |   |   |--- value: [95.00]
```

> **規則說明**：上述為 `sklearn.tree.export_text()` 的完整輸出，共 30 個葉節點。每個 `value: [X.XX]` 為該葉節點的平均預測產率（%）。樹從根節點（Temperature ≤ 190.81°C）開始依序向下分裂，直至深度 7 為止。

**操作指導**：
- **低溫區 (< 190°C)**：即使高壓也難以突破 88%，最高葉節點值約 87.69%
- **高溫中溫段 (190-202°C) + 高壓**：可達約 88.73%（單一葉節點）
- **高溫高壓 (T > 202.85°C, P > 4.47 bar, C > 0.77 g)**：達到最高產率 **95.00%**
- **催化劑門檻**：在 T > 202.85°C 且 P > 3.53 bar 條件下，催化劑 > 0.77 g 才有顯著提升效果

#### 6.3.5 最佳操作條件搜尋

通過向量化三維網格搜尋遍歷整個操作範圍（50 × 50 × 50 = 125,000 組條件），由於決策樹屬於**分段常數模型**，凡落入最右下角葉節點（`Temperature > 202.85 °C`、`Pressure > 4.47 bar`、`Catalyst > 0.77 g`）之所有操作點皆輸出最大預測產率 **95.00%**（共 6,888 / 125,000 個網格點，佔 5.51%）：

```
代表性最佳操作點（網格搜尋首個最優解，對應最低溫度與最低催化劑邊界）：
  - 溫度：203.06°C
  - 壓力：4.51 bar
  - 催化劑：0.78 g
  - 預測最大產率：95.00%

完整最佳操作網格區間（皆預測為 95.00%）：
  - 溫度範圍：[203.06, 250.00] °C (決策規則：Temperature > 202.85 °C)
  - 壓力範圍：[4.51, 5.00] bar    (決策規則：Pressure > 4.47 bar)
  - 催化劑範圍：[0.78, 2.00] g     (決策規則：Catalyst > 0.77 g)
```

**不同操作條件的預測結果與決策路徑對應**：

| 條件 | 溫度 (°C) | 壓力 (bar) | 催化劑 (g) | 預測產率 (%) | 對應葉節點決策路徑摘要 |
|:----:|:---------:|:----------:|:----------:|:------------:|------------------------|
| 1 | 180 | 2.5 | 1.0 | 80.29 | `T <= 190.81` → `P <= 3.06` → `T > 159.52` → `P > 2.01` → `C <= 1.48` |
| 2 | 200 | 3.5 | 1.5 | 87.50 | `T > 190.81` → `P <= 3.53` → `T <= 213.04` → `P > 2.70` |
| 3 | 220 | 4.0 | 1.8 | 93.46 | `T > 190.81` → `P > 3.53` → `T > 202.85` → `C > 0.77` → `P <= 4.47` → `C > 1.38` |
| 4 | 170 | 1.5 | 0.8 | 76.48 | `T <= 190.81` → `P <= 3.06` → `T > 159.52` → `P <= 2.01` → `T <= 173.98` |
| 5 | 230 | 4.5 | 2.0 | 95.00 | `T > 190.81` → `P > 3.53` → `T > 202.85` → `C > 0.77` → `P > 4.47`（頂級產率區） |

**實務建議**：
- 推薦操作窗口：溫度 205–220 °C（留出安全裕度，高於 202.85 °C 分裂門檻且避開極高溫懲罰區）、壓力 4.5–4.8 bar（高於 4.47 bar 分裂門檻）
- 催化劑用量：在模型規則下 > 0.77 g 即進入高產率葉節點，實務可於 0.8–1.5 g 區間進行成本與真實反應動力學之平衡驗證
- 避免極高溫（> 235 °C）可能導致副反應與能耗上升

#### 6.3.6 模型診斷

![預測值 vs 實際值](outputs/P3_Unit11_Decision_Tree/figs/06_predictions_vs_actual.png)

**預測 vs 實際值**：
- **訓練集**：散點高度集中在 45° 完美預測線附近（ $R^2 = 0.9736$ ），顯示模型對訓練資料擬合良好。
- **測試集**：整體緊隨對角線（ $R^2 = 0.8759$ ），但受限於葉節點離散輸出特性，部分測試點呈現水平群聚與階梯誤差。

![殘差分析圖](outputs/P3_Unit11_Decision_Tree/figs/07_residuals_analysis.png)

**殘差分析**：

| 資料集 | 殘差均值 (%) | 殘差標準差 (%) | 最小值 (%) | 最大值 (%) |
|--------|:------------:|:--------------:|:----------:|:----------:|
| 訓練集 (`n = 70`) | 0.0000 | 0.8981 | -2.1900 | +2.3341 |
| 測試集 (`n = 30`) | -0.5980 | 2.0657 | -3.6393 | +3.5670 |

- 訓練集殘差均值為 0.00%、標準差為 0.90%，顯示模型在訓練集上完全無系統偏差。
- 測試集殘差均值為 **-0.60%**、標準差為 **2.07%**，與 $\mathrm{RMSE} = 2.15\%$ 完全一致：

$$
\mathrm{RMSE}^2 = \mathrm{std}^2 + \mathrm{mean}^2 \approx 2.0657^2 + (-0.5980)^2 \approx 4.6247 \implies \mathrm{RMSE} \approx 2.15\%
$$

- **分區殘差特徵**：低預測值區（70–80%）殘差均值僅 -0.05%，正負大致對稱；偏負的殘差主要集中於中高預測值區（80–95%，均值約 -0.68% 至 -0.85%），顯示模型在中高產率段對部分測試點有輕微高估傾向。

#### 6.3.7 學習曲線分析

![學習曲線](outputs/P3_Unit11_Decision_Tree/figs/08_learning_curve.png)

**觀察重點**：
- **極小樣本階段（訓練集 = 5 筆）**：訓練分數僅 $R^2 = 0.3302 \pm 0.2372$ ，交叉驗證分數為負值（ $R^2 = -0.1423 \pm 0.2773$ ），顯示樣本極少時決策樹無法建立有效劃分。
- **快速成長階段（訓練集 = 11–16 筆）**：訓練分數迅速躍升至 $R^2 = 0.9366 \pm 0.0121$ ，交叉驗證分數回升至 $R^2 = 0.5903 \pm 0.0857$ 。
- **收斂趨勢階段（訓練集 = 39–56 筆）**：訓練分數維持於 $R^2 = 0.9625$ 至 $0.9763$ ，交叉驗證分數隨樣本數穩步攀升至最終 $R^2 = 0.7332 \pm 0.0598$ （標準差明顯收斂），但兩條曲線仍保有約 0.24 的差距。
- **改進啟示**：學習曲線呈典型「高訓練分數＋隨樣本上升的驗證分數」特徵（高變異），表示增加實驗樣本量或改採集成學習方法（如隨機森林、梯度提升樹）預期可進一步縮小泛化差距。

---

## 7. 實驗結果總結與討論

### 7.1 完整實驗流程回顧

本案例通過以下步驟完成決策樹回歸分析：

1. **資料生成**：模擬 100 個催化反應實驗數據點
2. **探索性分析**：特徵分佈、相關性分析、特徵-產率關係視覺化
3. **資料分割**：70% 訓練集（70 樣本），30% 測試集（30 樣本）
4. **模型訓練**：
   - 無限制決策樹（展示過擬合）
   - 受控決策樹（max_depth=5）
   - 網格搜尋最佳模型（80 種參數組合）
5. **模型評估**：性能指標、學習曲線、殘差分析
6. **樹結構分析**：視覺化、特徵重要性、決策規則
7. **應用**：預測新樣本、尋找最佳操作條件

### 7.2 關鍵發現

#### 7.2.1 模型性能總結

**最佳模型（GridSearchCV 優化後）**：
```
參數設定：
  - max_depth: 7
  - min_samples_leaf: 2
  - min_samples_split: 2
  
模型結構：
  - 樹深度：7 層
  - 葉節點數：30 個
  - 訓練時間：< 1 秒（400 次 CV 擬合）

性能指標：
  - 交叉驗證 CV R²：0.7332
  - 訓練集 R²：0.9736 | RMSE：0.90%
  - 測試集 R²：0.8759 (87.59% 變異解釋力)
  - 測試集 RMSE：2.15% (預測標準誤差)
  - 測試集 MAE：1.73% (平均絕對誤差)
  - 訓練/測試 R² 差距：0.0977 (泛化能力良好)
```

#### 7.2.2 特徵重要性洞察

**定量結果**：
- Temperature: 63.2% (主導因素)
- Pressure: 33.9% (次要因素)
- Catalyst: 2.8% (輔助因素)

**化工解釋**：
1. **溫度主導**：
   - 符合反應動力學理論（指數依賴關係）
   - 樹模型在高溫區域分裂最頻繁
   - 溫度閾值 190.81°C 為重要決策點

2. **壓力協同**：
   - 在高溫區，壓力效應更顯著
   - 閾值 3.53 bar 區分中高產率區

3. **催化劑有限作用**：
   - 僅在特定溫度-壓力組合下才顯著
   - 可能存在催化劑飽和效應

#### 7.2.3 決策規則的物理意義

**核心規則鏈**：
```
IF Temperature > 190.81°C AND Pressure > 3.53 bar:
    IF Temperature > 202.85°C AND Catalyst > 0.77 g:
        IF Pressure > 4.47 bar:
            → Yield = 95.00% (最高產率區)
```

**操作指導**：
- **必要條件**：溫度 > 190°C + 壓力 > 3.5 bar
- **充分條件**：溫度 > 202.85°C + 壓力 > 4.47 bar + 催化劑 > 0.77 g
- **催化劑優化**：0.8–1.5 g 為兼顧成本與產率之重點驗證範圍（模型顯示 > 0.77 g 即進入高產率葉節點，且在次高壓區 `Pressure <= 4.47 bar` 中 > 1.38 g 僅小幅提升）

### 7.3 模型的實務價值與風險警示

#### 7.3.1 操作優化建議

基於決策樹規則與網格搜尋結果，提出以下操作建議：

**推薦操作窗口**（取自最右下角最高產率葉節點並保留邊界安全裕度）：
```
代表最佳點：Temperature = 203.06°C, Pressure = 4.51 bar, Catalyst = 0.78 g
建議操作窗口：
  - Temperature: 205–220°C（高於 202.85°C 分裂門檻，並避開高溫副反應懲罰區）
  - Pressure: 4.5–4.8 bar（高於 4.47 bar 分裂門檻，留出壓力波動裕度）
  - Catalyst: 0.8–1.5 g（高於 0.77 g 分裂門檻）
  
模型預測產率：95.00%
```

**成本與物理機理權衡提醒**：
- 決策樹模型在 `Temperature > 202.85 °C`、`Pressure > 4.47 bar` 且 `Catalyst > 0.77 g` 之整個葉節點區域內皆輸出常數預測 95.00%，因此表面上似乎可將催化劑由 1.5 g 降至 0.78 g（節省 48%）而維持滿產率。
- 然而回顧真實物理反應特性（催化劑與壓力存在連續協同效應，且在 > 1.5 g 處具有額外閾值增益），決策樹的分段常數簡化可能掩蓋葉節點內部的微幅產率梯度；在實務降本前，建議於 0.8–1.5 g 區間補充驗證實驗以確認實際產率與經濟性之最佳平衡點。

#### 7.3.2 風險警示

**模型限制**：
1. **外推風險**：訓練範圍限定於溫度 150–250 °C、壓力 1–5 bar、催化劑 0.5–2.0 g，超出範圍之預測（如 300 °C）不可靠。
2. **階梯狀跳躍**：在分裂閾值附近（如 `Pressure = 3.53 bar` 或 `4.47 bar`），微小操作波動會導致模型預測值產生不連續跳躍。
3. **未納入之現場因素**：本模擬模型尚未納入原料品質變異、催化劑失活老化與反應器傳熱效率衰減等因素。

### 7.4 改進方向

#### 7.4.1 資料層面

- **增加樣本量**：當前僅 100 筆樣本（70 筆訓練），建議擴增至 200–500 筆，並特別加強高溫高壓高產率區域的實驗設計 (DoE) 取樣密度。
- **擴充製程特徵**：納入滯留時間、催化劑批次／壽命、原料進料純度與冷卻水溫等變數。

#### 7.4.2 模型層面

**後剪枝（成本複雜度剪枝）**：
```python
path = tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas
# 透過交叉驗證選擇最佳 ccp_alpha
```

**集成方法（隨機森林）**：
```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=100, max_depth=7, random_state=42)
rf.fit(X_train, y_train)
# 本案例實測測試集 R² 可由 0.8759 提升至 0.8794（RMSE 降至 2.12%）
```

#### 7.4.3 解釋性增強

**部分依賴圖 (Partial Dependence Plot)**：
```python
from sklearn.inspection import PartialDependenceDisplay

PartialDependenceDisplay.from_estimator(
    best_tree, X_train, features=[0, 1, 2],
    feature_names=['Temperature', 'Pressure', 'Catalyst']
)
```

**SHAP 值分析**：
```python
import shap

explainer = shap.TreeExplainer(best_tree)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, feature_names=['Temperature', 'Pressure', 'Catalyst'])
```

### 7.5 實驗結論

本案例成功展示了決策樹回歸在化工製程建模與操作優化中的完整流程：
- **技術成果**：透過 `GridSearchCV` 建立深度 7、30 個葉節點之最佳模型，測試集達 $R^2 = 0.8759$ 、 $\mathrm{RMSE} = 2.15\%$ 、 $\mathrm{MAE} = 1.73\%$ ，並完整保存至 `outputs/P3_Unit11_Decision_Tree/models/best_decision_tree.joblib`。
- **製程洞察**：辨識出溫度（63.2%）與壓力（33.9%）為主導變數，並萃取出高產率操作視窗（`T > 202.85 °C`、`P > 4.47 bar`、`C > 0.77 g`）。
- **實務啟示**：決策樹極適合探索性分析與可解釋規則萃取；若追求更高預測穩定性與平滑度，建議結合集成樹模型與物理領域知識進行驗證。

**演練產出檔案總覽（`outputs/P3_Unit11_Decision_Tree/`）**：

| 類別 | 檔案路徑 | 內容說明 |
|------|----------|----------|
| 視覺化圖表 | `figs/01_feature_distributions.png` | 特徵與產率直方圖分佈（EDA） |
| 視覺化圖表 | `figs/02_feature_vs_yield.png` | 三個特徵與產率之散佈關係圖 |
| 視覺化圖表 | `figs/03_correlation_matrix.png` | 特徵與產率對稱色階 Pearson 相關性矩陣 |
| 視覺化圖表 | `figs/04_feature_importance.png` | 最佳決策樹特徵重要性降冪水平條形圖 |
| 視覺化圖表 | `figs/05_tree_structure.png` | 深度 7、30 個葉節點之完整決策樹結構圖 |
| 視覺化圖表 | `figs/06_predictions_vs_actual.png` | 訓練集與測試集預測值 vs 實際值對照圖 |
| 視覺化圖表 | `figs/07_residuals_analysis.png` | 訓練集與測試集殘差散佈與分佈直方圖 |
| 視覺化圖表 | `figs/08_learning_curve.png` | 5-fold 交叉驗證學習曲線 |
| 模型檔案 | `models/best_decision_tree.joblib` | 網格搜尋最佳 `DecisionTreeRegressor` 序列化模型 |
| 數據與規則 | `model_comparison.csv` | 模型 A（無限制樹）與模型 B（受控樹）評估對照表 |
| 數據與規則 | `feature_importance.csv` | 特徵重要性精確數值表 |
| 數據與規則 | `tree_rules.txt` | `export_text()` 匯出之完整文字決策規則 |

---

## 8. 決策樹 vs 其他回歸模型

### 8.1 本案例實測性能比較

在**完全相同的催化反應器模擬資料集與 70/30 分割（`random_state=42`）**上，各類回歸模型的實測比較如下：

| 模型 | 測試集 $R^2$ | 測試集 RMSE (%) | 測試集 MAE (%) | 模型結構複雜度 | 核心特性 |
|------|:------------:|:---------------:|:--------------:|:--------------:|----------|
| **線性回歸 (Linear Regression)** | 0.8438 | 2.41 | 2.04 | 4 個線性係數 | 簡單、可外推，但無法捕捉非線性與閾值跳躍 |
| **二次多項式回歸 (Polynomial, deg=2)** | 0.8712 | 2.19 | 1.75 | 10 個多項式係數 | 曲線平滑，能捕捉二次項與兩兩乘積交互 |
| **決策樹回歸 (最佳單棵樹)** | **0.8759** | **2.15** | **1.73** | **30 個葉節點（深度 7）** | 自動捕捉非線性與閾值規則、可解釋性高 |
| **隨機森林 (`n_estimators=100, max_depth=7`)** | 0.8794 | 2.12 | 1.78 | 100 棵樹集成 | 降低單棵樹變異數、預測更平滑穩健 |
| **梯度提升樹 (`GradientBoostingRegressor`)** | **0.8829** | **2.09** | **1.67** | 100 棵殘差樹集成 | 逐步修正殘差、精度最高，但調參較複雜 |

**關鍵觀察**：
- **不可約雜訊上限考量**：本模擬資料含高斯量測雜訊 $\sigma = 1.5\%$ （測試集產率標準差 6.10%），理論貝氏最優上限約為 $R^2_{\max} \approx 1 - 1.5^2 / 6.10^2 \approx 0.94$ ；在僅 70 筆訓練樣本的條件下，各非線性模型皆已逼近小樣本下的實務極限。
- **決策樹勝過線性回歸**：由於資料內含溫度高溫懲罰、溫催交互作用與高壓閾值跳躍，最佳決策樹測試集 $R^2$ （0.8759）明顯優於純線性回歸（0.8438），且無需手動建立交互特徵。
- **單棵樹 vs 集成樹**：隨機森林（0.8794）與梯度提升樹（0.8829）進一步降低預測變異數與 RMSE，但犧牲了單一規則樹的直觀可解釋性。

### 8.2 詳細優劣勢分析

#### 8.2.1 決策樹的優勢

**本案例中的具體體現**：

1. **自動特徵選擇**
   - 無需人工指定 Temperature × Pressure 交互項
   - 樹模型自動在節點分裂中考慮交互作用
   - 特徵重要性分析直接識別 Temperature (63.2%) 為關鍵因素

2. **捕捉閾值效應**
   ```
   Temperature <= 190.81°C → 低產率區
   Temperature > 190.81°C → 高產率區
   ```
   線性模型難以捕捉此類分段關係

3. **處理複雜非線性**
   - 溫度過高懲罰（拋物線效應）
   - 壓力-催化劑協同效應
   - 多個分段線性區域

4. **可解釋性**
   - 決策路徑直觀：「IF T>190 AND P>3.5 THEN ...」
   - 工程師可理解並驗證規則的物理合理性

#### 8.2.2 決策樹的劣勢

**本案例中暴露的問題**：

1. **階梯狀預測**
   - 在 Pressure = 3.53 bar 附近，微小變化導致預測跳躍
   - 實際產率應是連續變化，但樹模型預測為階梯

2. **無法外推**
   - 訓練範圍：150-250°C
   - 若預測 260°C，模型會輸出最接近的葉節點值（不可靠）
   - 線性/多項式模型可外推（但需謹慎）

3. **高變異性**
   - 資料微小變化可能導致樹結構大幅改變
   - 交叉驗證 R² (0.733) 低於測試集 R² (0.876)，顯示變異性

4. **過擬合風險**
   - 無限制樹 (`depth=11`, 68 個葉節點) 完美記憶 70 筆訓練資料之雜訊，結構過於複雜且對資料擾動極度敏感
   - 需透過交叉驗證仔細調整 `max_depth`、`min_samples_leaf` 等超參數

### 8.3 適用場景指南

#### 8.3.1 選擇決策樹的情境

**強烈推薦**（本案例符合）：
- ✅ 資料存在明顯非線性關係（溫度-產率拋物線）
- ✅ 特徵間有交互作用（溫度-壓力協同）
- ✅ 存在閾值效應（190°C 轉折點）
- ✅ 需要可解釋的規則（操作指導）
- ✅ 資料量充足（100 樣本，70 訓練）
- ✅ 容忍階梯狀預測

**其他適合場景**：
- 製程故障診斷（分類問題）
- 產品品質分級（有明確閾值）
- 探索性資料分析（快速識別關鍵因素）

#### 8.3.2 避免使用決策樹的情境

**不推薦**：
- ❌ 需要平滑預測曲線（如控制系統）
- ❌ 需要外推預測（如市場預測）
- ❌ 資料量極小（< 50 樣本）
- ❌ 特徵間呈完美線性關係
- ❌ 對預測連續性要求高

**替代方案**：
- 平滑曲線 → 多項式回歸、高斯過程回歸
- 外推 → 線性回歸、物理機理模型
- 小樣本 → 正則化線性模型（Ridge/Lasso）
- 線性關係 → 線性回歸
- 連續性 → 樣條回歸、核回歸

### 8.4 混合策略建議

#### 8.4.1 模型組合

**Stacking 策略**（理論）：
```python
# Level 0: 基礎模型
tree_pred = decision_tree.predict(X_test)
linear_pred = linear_regression.predict(X_test)

# Level 1: 元模型（加權平均）
final_pred = 0.7 * tree_pred + 0.3 * linear_pred
```

**預期效果**：
- 結合決策樹的非線性捕捉能力
- 利用線性模型的平滑性與外推穩定度
- 有助於降低單棵樹的預測變異數並平滑化階梯邊界

#### 8.4.2 決策樹 + 領域知識

**改進方向**：
1. **特徵工程**
   - 添加物理導出特徵： $T \times P$ 、 $\ln(k) \propto 1/T$ （阿倫尼烏斯關係）
   - 有助於以更淺的樹結構表達複雜動力學效應，提升精度與可解釋性

2. **約束決策樹**
   - 依物理單調性約束（如進階樹模型支援的 `monotonic_cst`）確保分裂結果符合物理規律

3. **混合模型**
   - 線性／機理基礎模型 + 決策樹殘差校正
   - 保留物理外推能力的同時捕捉系統性非線性殘差

### 8.5 化工製程建模的三階段最佳實踐

對於**化工製程優化類問題**，建議採用以下漸進式開發策略：

1. **階段 1：探索階段（單棵決策樹）**
   - 快速辨識關鍵操縱變數（如本案例 `Temperature = 63.2%`）與轉折門檻（`190.81 °C`），萃取可供現場工程師審核的 `IF-THEN` 規則。
2. **階段 2：優化階段（集成樹模型）**
   - 進階採用隨機森林或梯度提升樹（見第 7.4.2 節程式碼範例），於本案例可將測試集 $R^2$ 提升至 0.8794–0.8829、 $\mathrm{RMSE}$ 降至 2.09–2.12%，並平滑化預測邊界。
3. **階段 3：部署與維護階段**
   - **即時規則指導**：將剪枝決策樹規則轉化為標準操作視窗表（SOP）供現場監控；
   - **高精度預測引擎**：於背景以隨機森林／梯度提升樹提供高穩健度預測，並定期結合新批次工廠數據重新校準。

---

## 9. 優勢與限制

### 9.1 優勢

1. **直觀可解釋**：
   - 決策路徑清晰，易於向非技術人員解釋
   - 可視覺化樹結構

2. **自動特徵工程**：
   - 自動選擇重要特徵
   - 自動處理特徵交互作用
   - 無需手動創建多項式特徵

3. **非參數性質**：
   - 無需假設資料分佈
   - 適應各種非線性關係

4. **穩健性（魯棒性）**：
   - 對特徵尺度不敏感（無需標準化）
   - 對異常值較不敏感（基於分裂規則）

5. **處理混合資料**：
   - 可同時處理數值和類別特徵
   - 自動處理缺失值（某些實現）

### 9.2 限制

1. **過擬合傾向**：
   - 無限制生長的樹會完全記憶訓練集
   - 需要仔細調整超參數或剪枝

2. **預測不平滑**：
   - 階梯狀預測邊界
   - 不適合需要平滑預測的場景

3. **無法外推**：
   - 預測值受限於訓練集範圍
   - 對訓練範圍外的輸入，預測不可靠

4. **不穩定性**：
   - 資料微小變化可能導致樹結構大幅改變
   - 高變異性（variance）

5. **偏向主導特徵**：
   - 若某特徵主導性強，樹會優先分裂該特徵
   - 可能忽略其他重要特徵

### 9.3 改進策略

1. **集成方法**：
   - **隨機森林 (Random Forest)**：多棵樹投票，降低變異
   - **梯度提升樹 (Gradient Boosting)**：逐步修正誤差

2. **特徵工程**：
   - 對高基數類別特徵進行分組
   - 創建領域知識驅動的衍生特徵

3. **超參數調整**：
   - 使用交叉驗證選擇最佳參數
   - 嘗試成本複雜度剪枝

4. **結合其他模型**：
   - Stacking：將決策樹與線性模型結合
   - Blending：加權平均多種模型

---

## 10. 實務建議

### 10.1 決策樹超參數調整指南

**初學者推薦設定**（平衡性能與簡潔性）：
```python
DecisionTreeRegressor(
    max_depth=5,                # 限制深度防止過擬合
    min_samples_split=20,       # 每個內部節點至少 20 個樣本
    min_samples_leaf=10,        # 每個葉節點至少 10 個樣本
    random_state=42
)
```

**進階調參範圍**：
```python
param_grid = {
    'max_depth': [3, 5, 7, 10, 15, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10],
    'max_features': ['sqrt', 'log2', None],
    'min_impurity_decrease': [0.0, 0.001, 0.01]
}
```

### 10.2 化工應用檢查清單

建立決策樹模型時，化工工程師應檢查：

- [ ] **物理合理性**：樹的決策規則是否符合化學/物理原理？
- [ ] **特徵重要性**：排名前三的特徵是否與領域知識一致？
- [ ] **樹深度**：是否過深（> 10 層）導致過擬合？
- [ ] **葉節點樣本數**：每個葉節點是否有足夠樣本（≥ 5）？
- [ ] **訓練 vs 測試性能**：R² 差距是否 < 0.1？
- [ ] **外推警告**：是否避免在訓練範圍外預測？
- [ ] **決策邊界**：階梯狀邊界是否可接受？

### 10.3 常見錯誤

❌ **錯誤 1**：使用無限制深度的樹
```python
# 錯誤示範：容易過擬合
tree = DecisionTreeRegressor()  # 預設 max_depth=None
tree.fit(X_train, y_train)
# 結果：Train R² = 1.0, Test R² = 0.3（嚴重過擬合）
```

✅ **正確做法**：設定合理的深度限制
```python
tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10)
tree.fit(X_train, y_train)
```

❌ **錯誤 2**：在訓練範圍外預測
```python
# 訓練資料：Temperature ∈ [150, 250]
# 預測：Temperature = 300°C  # 不可靠！
```

✅ **正確做法**：逐特徵檢查輸入是否超出訓練範圍
```python
if (X_new < X_train.min(axis=0)).any() or (X_new > X_train.max(axis=0)).any():
    print("Warning: Prediction outside training range!")
```

❌ **錯誤 3**：忽略特徵重要性分析
```python
# 未檢查特徵重要性，盲目使用所有特徵
```

✅ **正確做法**：分析並移除不重要的特徵
```python
importances = tree.feature_importances_
important_features = [f for f, imp in zip(feature_names, importances) if imp > 0.05]
```

---

## 11. 總結

### 11.1 核心要點回顧

**理論基礎**：
- 決策樹通過遞迴二元分裂將特徵空間劃分為區域
- 每個區域的預測值為該區域內樣本的平均值
- 分裂準則：MSE（均方誤差）或 MAE（平均絕對誤差）

**數學模型**：

$$
f(\mathbf{x}) = \sum_{m=1}^{M} c_m \cdot \mathbb{1}(\mathbf{x} \in R_m)
$$

**最優分裂**：

$$
(j^*, s^*) = \arg\min_{j, s} \left[ N_{\mathrm{left}} \cdot \mathrm{MSE}_{\mathrm{left}} + N_{\mathrm{right}} \cdot \mathrm{MSE}_{\mathrm{right}} \right]
$$

### 11.2 關鍵實踐原則

**必須遵守的原則**：
1. **限制樹複雜度**：設定 `max_depth`、`min_samples_leaf` 防止過擬合
2. **交叉驗證**：使用 CV 選擇超參數
3. **特徵重要性**：分析並解釋重要特徵
4. **視覺化檢查**：繪製樹結構確認合理性
5. **範圍限制**：避免外推預測

**化工應用建議**：
- 適合捕捉複雜的非線性關係和交互作用
- 可用於製程優化、故障診斷、品質預測
- 結合領域知識解釋決策規則
- 考慮使用集成方法（隨機森林、梯度提升）提升性能

### 11.3 決策樹 vs 其他模型

| 模型 | 優勢 | 劣勢 | 最佳應用 |
|------|------|------|---------|
| **線性回歸** | 簡單、可解釋、可外推 | 僅限線性關係 | 簡單線性趨勢 |
| **多項式回歸** | 平滑曲線、可外推 | 需手動選次數、難處理交互 | 平滑曲線擬合 |
| **決策樹** | 自動特徵選擇、捕捉交互 | 階梯狀、易過擬合、無法外推 | 複雜非線性與交互 |
| **隨機森林** | 高準確度、穩健 | 黑箱、計算成本高 | 高維複雜關係 |

### 11.4 進階學習方向

**相關技術**：
- **隨機森林 (Random Forest)**：多棵樹的集成，降低變異
- **梯度提升樹 (Gradient Boosting)**：XGBoost、LightGBM、CatBoost
- **額外樹 (Extra Trees)**：更隨機的分裂策略
- **貝氏加性回歸樹 (BART)**：貝氏框架下的決策樹

**推薦資源**：
- Scikit-learn 官方文件：Decision Trees
- 《Introduction to Statistical Learning》第 8 章
- 《The Elements of Statistical Learning》第 9 章
- Breiman, L. (2001). "Random Forests". *Machine Learning*, 45(1), 5-32.

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit11 Decision Tree 決策樹回歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
