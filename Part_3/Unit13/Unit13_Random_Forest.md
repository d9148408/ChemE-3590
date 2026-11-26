# Unit 13: 隨機森林 (Random Forest)

**課程名稱**：AI 在化工上之應用 (ChemE 3590)  
**授課教師**：莊曜禎 助理教授  
**單元主題**：Unit 13 隨機森林 (Random Forest) — 回歸與分類應用  
**適用對象**：化學工程學系學生  
**最後更新**：2026-11-24

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解隨機森林的集成學習原理與 Bagging 機制
2. 掌握隨機特徵選擇與決策樹組合的優勢
3. 使用 `sklearn.ensemble.RandomForestRegressor` 與 `RandomForestClassifier` 建立模型
4. 理解隨機森林的超參數（樹的數量、深度、特徵數）
5. 分析特徵重要性與模型穩定性
6. 應用隨機森林於化工製程的回歸與分類問題
7. 比較隨機森林與單棵決策樹的性能差異
8. 掌握 OOB (Out-of-Bag) 驗證與不確定性估計方法

---

## 目錄

1. [隨機森林簡介](#1-隨機森林簡介)
2. [數學原理與理論基礎](#2-數學原理與理論基礎)
3. [隨機森林的工作原理](#3-隨機森林的工作原理)
4. [sklearn 實作](#4-sklearn-實作)
5. [超參數調整策略](#5-超參數調整策略)
6. [回歸應用：催化反應器優化](#6-回歸應用催化反應器優化)
7. [分類應用：催化反應成功預測](#7-分類應用催化反應成功預測)
8. [模型評估與解釋](#8-模型評估與解釋)
9. [隨機森林 vs 決策樹對比](#9-隨機森林-vs-決策樹對比)
10. [優勢與限制](#10-優勢與限制)
11. [進階主題](#11-進階主題)
12. [實務建議與最佳實踐](#12-實務建議與最佳實踐)
13. [總結](#13-總結)
14. [參考資料](#14-參考資料)

---

## 1. 隨機森林簡介

### 1.1 什麼是隨機森林？

**隨機森林 (Random Forest)** 是一種基於 **集成學習 (Ensemble Learning)** 的強大機器學習方法，通過結合多棵決策樹的預測結果來提升模型的準確度和穩定性。

**核心概念**：
- **森林**：由多棵獨立訓練的決策樹組成
- **隨機性**：每棵樹使用不同的資料子集和特徵子集
- **集成預測**：
  - 回歸問題：取所有樹預測值的平均
  - 分類問題：多數投票或平均機率

**工作原理**：
```
訓練階段：
for i = 1 to n_estimators:
    1. Bootstrap 採樣：從訓練集隨機抽取樣本（有放回）
    2. 隨機特徵：每次分裂時隨機選擇特徵子集
    3. 訓練決策樹 i

預測階段（回歸）：
ŷ = (1/n_estimators) × Σ ŷᵢ

預測階段（分類）：
ŷ = mode{ŷ₁, ŷ₂, ..., ŷₙ} 或平均機率
```

### 1.2 為什麼需要隨機森林？

**單棵決策樹的問題**：
- **高變異性**：訓練資料微小變化導致樹結構大幅改變
- **容易過擬合**：無限制生長會記憶訓練集
- **預測不穩定**：對新資料的泛化能力有限

**隨機森林的改進**：
- **降低變異 (Variance Reduction)**：多棵樹的平均減少預測波動
- **提升泛化 (Better Generalization)**：集成效應提升測試集性能
- **更穩健 (Robustness)**：對異常值和雜訊更穩健
- **自動特徵選擇**：通過特徵重要性排序識別關鍵變數

### 1.3 隨機森林 vs 決策樹

| 特性 | 單棵決策樹 | 隨機森林 |
|------|-----------|---------|
| **模型複雜度** | 單一樹結構 | 多棵樹集成 |
| **訓練速度** | 快（秒級） | 較慢（需訓練多棵樹） |
| **預測速度** | 快 | 較慢（需彙總多棵樹） |
| **準確度** | 中等 | 高（通常提升 5-15%） |
| **穩定性** | 低（高變異） | 高（集成降低變異） |
| **過擬合風險** | 高 | 低（Bagging 效應） |
| **可解釋性** | 高（可視覺化樹） | 中等（多棵樹難以視覺化） |
| **特徵重要性** | 單一視角 | 多視角平均（更可靠） |

### 1.4 化工領域應用案例

| 應用領域 | 預測目標 | 任務類型 | 優勢 |
|---------|---------|---------|------|
| **製程優化** | 產率、純度 | 回歸 | 捕捉複雜非線性關係 |
| **品質預測** | 產品性質 | 回歸/分類 | 處理多個相關特徵 |
| **故障診斷** | 設備狀態 | 分類 | 穩健性強，減少誤判 |
| **能耗預測** | 能源消耗 | 回歸 | 自動識別關鍵參數 |
| **配方設計** | 配方性能 | 回歸/分類 | 處理特徵交互作用 |
| **反應成功率** | 成功/失敗 | 分類 | 不確定性量化 |

---

## 2. 數學原理與理論基礎

### 2.1 集成學習基礎

**集成學習的核心思想**：結合多個弱學習器（weak learners）形成強學習器（strong learner）。

**數學表示**：

**回歸問題**：
設有 $B$ 個基礎模型 $f_1, f_2, \ldots, f_B$ ，集成模型的預測為：

$$
f_{\text{ensemble}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} f_b(\mathbf{x})
$$

**分類問題（硬投票）**：

$$
\hat{y} = \text{mode}\{f_1(\mathbf{x}), f_2(\mathbf{x}), \ldots, f_B(\mathbf{x})\}
$$

**分類問題（軟投票/平均機率）**：

$$
P(y = k | \mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} P_b(y = k | \mathbf{x})
$$

**為何集成有效？** (偏差-變異分解)

單一模型的預測誤差可分解為：

$$
\text{Error} = \text{Bias}^2 + \text{Variance} + \text{Noise}
$$

- **Bias (偏差)**：模型假設與真實關係的差距
- **Variance (變異)**：模型對訓練資料變化的敏感度
- **Noise (雜訊)**：資料本身的隨機誤差

**集成效應**：

$$
\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} f_b\right) = \frac{1}{B} \text{Var}(f)
$$

若各樹獨立，集成的變異數為單棵樹的 $1/B$ ，但實際上樹之間有相關性：

$$
\text{Var}_{\text{ensemble}} = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2
$$

其中：
- $\rho$ ：樹之間的相關性
- $\sigma^2$ ：單棵樹的變異
- **目標**：降低 $\rho$ （通過隨機性）同時增加 $B$

### 2.2 Bootstrap 聚合 (Bagging)

**Bagging = Bootstrap Aggregating**

**Bootstrap 採樣**：
對於訓練集 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ ，第 $b$ 棵樹的訓練集 $\mathcal{D}_b$ 通過以下方式生成：

1. 從 $\mathcal{D}$ 中有放回地隨機抽取 $N$ 個樣本
2. 約有 63.2% 的樣本被抽中（at least once）
3. 剩餘 36.8% 的樣本稱為 **Out-of-Bag (OOB)** 樣本

**OOB 樣本的作用**：
- 可作為驗證集（無需額外切分）
- OOB 誤差是泛化誤差的無偏估計

**數學證明**（樣本被抽中的機率）：

$$
P(\text{sample selected}) = 1 - \left(1 - \frac{1}{N}\right)^N \xrightarrow{N\to\infty} 1 - e^{-1} \approx 0.632
$$

### 2.3 隨機特徵選擇

**Random Feature Selection**：每次節點分裂時，只考慮隨機選擇的 $m$ 個特徵。

**特徵數量 $m$ 的選擇**：
- **回歸問題預設值**： $m = p/3$ 或 $m = \sqrt{p}$
  - 其中 $p$ 是總特徵數
- **分類問題預設值**： $m = \sqrt{p}$

**為何隨機選擇特徵？**

1. **降低樹之間的相關性**：
   - 若不隨機，主導特徵會在每棵樹的頂層出現
   - 導致所有樹結構相似，集成效果差
   
2. **強制考慮次要特徵**：
   - 某些特徵可能在特定子集中更重要
   - 隨機性使得次要特徵有機會被選中

3. **增加樹的多樣性 (Decorrelation)**：
   - 避免某些強特徵主導所有樹
   - 提升集成效果

**演算法虛擬碼**：
```
for b = 1 to B:
    # Bootstrap 採樣
    D_b = sample(D, size=N, replace=True)
    
    # 建立樹
    tree_b = DecisionTree()
    
    for each node in tree_b:
        # 隨機選擇特徵
        features = random_sample(all_features, size=m)
        
        # 從選定特徵中找最佳分裂
        best_split = find_best_split(D_b, features)
        
        # 分裂節點
        split_node(best_split)
```

### 2.4 預測與聚合

**回歸問題的預測**：
對於新樣本 $\mathbf{x}^*$ ，隨機森林的預測為所有樹預測的平均：

$$
\hat{y}^* = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(\mathbf{x}^*)
$$

**分類問題的預測**：

**硬投票 (Hard Voting)**：

$$
\hat{y}^* = \text{mode}\{\hat{f}_1(\mathbf{x}^*), \hat{f}_2(\mathbf{x}^*), \ldots, \hat{f}_B(\mathbf{x}^*)\}
$$

**軟投票 (Soft Voting)**：

$$
\hat{y}^* = \arg\max_k \frac{1}{B} \sum_{b=1}^{B} P_b(y = k | \mathbf{x}^*)
$$

**預測區間 (Prediction Interval - 回歸專用)**：
利用多棵樹的預測分佈，可估計預測的不確定性：

$$
\text{Prediction Interval} = \left[ \hat{y}^* \pm 1.96 \times \text{SD}(\{\hat{f}_b(\mathbf{x}^*)\}_{b=1}^{B}) \right]
$$

其中 SD 是所有樹預測值的標準差。

### 2.5 特徵重要性

隨機森林的特徵重要性通過兩種方式計算：

#### 2.5.1 基於雜質減少 (Impurity-based / Gini Importance)

特徵 $j$ 的重要性為該特徵在所有樹、所有節點分裂中貢獻的**平均雜質減少量**：

$$
\text{Importance}(j) = \frac{1}{B} \sum_{b=1}^{B} \sum_{t \in T_b, \text{ splits on } j} \frac{N_t}{N} \cdot \Delta I(t)
$$

其中：
- $T_b$ ：第 $b$ 棵樹的所有節點
- $N_t$ ：節點 $t$ 的樣本數
- $\Delta I(t)$ ：分裂後的雜質減少量（Gini 或 Entropy）

**優點**：計算快速，sklearn 預設方法  
**缺點**：對高基數特徵有偏好

#### 2.5.2 基於排列重要性 (Permutation-based)

1. 計算模型在驗證集上的基準性能 $S_0$
2. 對特徵 $j$ ：
   - 隨機打亂該特徵的值
   - 重新計算性能 $S_j$
   - 重要性 = $S_0 - S_j$
3. 重複多次取平均

**優點**：無偏估計，可應用於任何模型  
**缺點**：計算成本高

**解釋**：如果打亂特徵後性能大幅下降，說明該特徵很重要。

---

## 3. 隨機森林的工作原理

### 3.1 完整算法流程圖

```
┌─────────────────────────────────────────────────────┐
│                    訓練階段                           │
├─────────────────────────────────────────────────────┤
│  Step 1: 準備訓練數據                                 │
│    - 訓練集 D = {(x₁,y₁), ..., (xₙ,yₙ)}            │
│    - 特徵數 p, 樣本數 N                              │
├─────────────────────────────────────────────────────┤
│  Step 2: 重複 B 次 (建立 B 棵樹)                     │
│    for b = 1 to B:                                  │
│      2.1 Bootstrap 採樣                              │
│          - 從 D 中有放回抽取 N 個樣本 → Dᵦ          │
│          - ~63.2% 樣本被選中                         │
│          - ~36.8% 樣本為 OOB 樣本                    │
│                                                      │
│      2.2 建立決策樹 Tᵦ                               │
│          for 每個節點分裂:                           │
│            - 隨機選擇 m 個特徵 (m < p)              │
│              * 回歸: m = p/3 或 √p                   │
│              * 分類: m = √p                          │
│            - 從 m 個特徵中找最佳分裂點               │
│            - 分裂節點                                │
│                                                      │
│      2.3 完全生長（或限制深度）                       │
│          - 通常讓樹完全生長 (max_depth=None)         │
│          - 或設定停止條件 (min_samples_leaf)         │
├─────────────────────────────────────────────────────┤
│  Step 3: 儲存所有樹                                  │
│    Forest = {T₁, T₂, ..., Tᵦ}                       │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                    預測階段                           │
├─────────────────────────────────────────────────────┤
│  輸入: 新樣本 x*                                     │
│                                                      │
│  for b = 1 to B:                                    │
│    ŷᵦ* = Tᵦ.predict(x*)                            │
│                                                      │
│  回歸任務:                                           │
│    ŷ* = (1/B) × Σ ŷᵦ*  (平均)                      │
│                                                      │
│  分類任務:                                           │
│    硬投票: ŷ* = mode{ŷ₁*, ..., ŷᵦ*}                │
│    軟投票: ŷ* = argmax Σ P(y=k|x*)                  │
└─────────────────────────────────────────────────────┘
```

### 3.2 關鍵機制詳解

#### 3.2.1 Bootstrap 採樣的效果

**為什麼 Bagging 有效？**

假設有 $B$ 個獨立的預測模型，每個模型的誤差為 $\epsilon$ ，則集成模型的誤差為：

$$
\text{Error}_{\text{ensemble}} = \frac{\epsilon}{\sqrt{B}}
$$

- 當 $B = 100$ 時，誤差減少到原來的 1/10
- **關鍵假設**：模型之間需要獨立（通過隨機採樣和隨機特徵實現）

#### 3.2.2 隨機特徵選擇的效果

考慮一個數據集有一個非常強的特徵（如化學反應中的溫度），如果不限制特徵：

- **所有樹都會在第一次分裂使用這個強特徵**
- 樹之間高度相關，集成效果有限

通過隨機特徵選擇：

- 有些樹無法使用強特徵，被迫使用其他特徵
- 樹之間差異增大（decorrelation）
- 集成效果顯著提升

**樹的相關性與集成效果**：

集成模型的變異數可以表示為：

$$
\text{Var}_{\text{ensemble}} = \rho \sigma^2 + \frac{1-\rho}{B} \sigma^2
$$

其中：
- $\rho$ ：樹之間的平均相關性（0到1）
- $\sigma^2$ ：單棵樹的變異數
- $B$ ：樹的數量

**關鍵洞察**：

- 當 $\rho = 0$ （完全獨立）： $\text{Var} = \sigma^2 / B$ （理想情況）
- 當 $\rho = 1$ （完全相關）： $\text{Var} = \sigma^2$ （無集成效果）
- **隨機特徵選擇降低 $\rho$ ，增強集成效果**

#### 3.2.3 Out-of-Bag (OOB) 評估

每棵樹約有 36.8% 的樣本未被使用，可用於驗證：

**回歸問題的 OOB 分數**：

$$
\text{OOB Score} = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i^{\text{OOB}})^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}
$$

**分類問題的 OOB 分數**：

$$
\text{OOB Score} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\{y_i = \hat{y}_i^{\text{OOB}}\}
$$

**OOB 評估的優勢**：

- 無需額外的驗證集
- 相當於免費的交叉驗證
- 可評估模型泛化能力

---

## 4. sklearn 實作

### 4.1 RandomForestRegressor（回歸）

#### 4.1.1 基本用法

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# 資料分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 建立隨機森林回歸模型
rf_regressor = RandomForestRegressor(
    n_estimators=200,        # 200 棵樹
    max_depth=10,            # 最大深度 10
    max_features='sqrt',     # 每次分裂考慮 sqrt(p) 個特徵
    min_samples_split=5,     # 分裂最小樣本數
    min_samples_leaf=2,      # 葉節點最小樣本數
    bootstrap=True,          # 使用 Bootstrap
    oob_score=True,          # 計算 OOB 分數
    n_jobs=-1,               # 使用所有核心
    random_state=42
)

# 訓練模型
rf_regressor.fit(X_train, y_train)

# 預測
y_pred_train = rf_regressor.predict(X_train)
y_pred_test = rf_regressor.predict(X_test)

# 評估
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
oob_score = rf_regressor.oob_score_

print(f"Train R²: {train_r2:.4f}")
print(f"Test R²: {test_r2:.4f}")
print(f"OOB R²: {oob_score:.4f}")
```

### 4.2 RandomForestClassifier（分類）

#### 4.2.1 基本用法

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 建立隨機森林分類器
rf_classifier = RandomForestClassifier(
    n_estimators=100,          # 樹的數量
    max_depth=None,            # 樹的最大深度（None=不限制）
    min_samples_split=2,       # 分裂所需最小樣本數
    min_samples_leaf=1,        # 葉節點最小樣本數
    max_features='sqrt',       # 每次分裂考慮的特徵數量
    bootstrap=True,            # 是否使用 Bootstrap 採樣
    oob_score=True,            # 是否計算 OOB 分數
    random_state=42,           # 隨機種子
    n_jobs=-1                  # 使用所有 CPU 核心
)

# 訓練模型
rf_classifier.fit(X_train, y_train)

# 預測
y_pred = rf_classifier.predict(X_test)
y_proba = rf_classifier.predict_proba(X_test)  # 返回機率

# 評估
accuracy = accuracy_score(y_test, y_pred)
oob_score = rf_classifier.oob_score_

print(f"Accuracy: {accuracy:.4f}")
print(f"OOB Score: {oob_score:.4f}")
print(classification_report(y_test, y_pred))
```

### 4.3 關鍵屬性與方法

訓練後可訪問的屬性：

```python
# 特徵重要性（回歸與分類通用）
feature_importances = rf_model.feature_importances_

# 所有的決策樹
all_trees = rf_model.estimators_

# 單棵樹的存取
first_tree = rf_model.estimators_[0]

# OOB 分數
oob_score = rf_model.oob_score_

# 分類器特有：類別標籤
if hasattr(rf_model, 'classes_'):
    classes = rf_model.classes_
    
# 分類器特有：OOB 預測機率
if hasattr(rf_model, 'oob_decision_function_'):
    oob_proba = rf_model.oob_decision_function_
```

---

## 5. 超參數調整策略

### 5.1 關鍵超參數詳解

| 超參數 | 說明 | 預設值 | 建議範圍 | 影響 |
|--------|------|--------|---------|------|
| `n_estimators` | 樹的數量 | 100 | 50-500 | ↑數量 → ↑性能，但邊際效益遞減 |
| `max_features` | 每次分裂考慮的最大特徵數 | 'sqrt' (分類), None (回歸) | 'sqrt', 'log2', 0.3-0.8 | 控制樹的多樣性 |
| `max_depth` | 樹的最大深度 | `None` | None, 5-20 | 限制模型複雜度 |
| `min_samples_split` | 分裂內部節點所需最小樣本數 | 2 | 2-20 | 控制過擬合 |
| `min_samples_leaf` | 葉節點所需最小樣本數 | 1 | 1-10 | 平滑預測 |
| `bootstrap` | 是否使用 Bootstrap 採樣 | `True` | True, False | True 才能計算 OOB |
| `oob_score` | 是否計算 OOB 分數 | `False` | True, False | 快速驗證 |
| `n_jobs` | 並行運算的核心數 | `None` | -1 (全部) | 加速訓練 |

### 5.2 調參優先級

根據參數對性能的影響排序：

1. **🔥 最重要**：
   - `n_estimators`: 50-200 之間嘗試
   - `max_features`: 'sqrt', 'log2', 0.5

2. **⚙️ 次要**：
   - `max_depth`: None 或 10, 15, 20
   - `min_samples_split`: 2, 5, 10

3. **🔧 微調**：
   - `min_samples_leaf`: 1, 2, 4
   - `max_leaf_nodes`
   - `min_impurity_decrease`

### 5.3 GridSearchCV 系統化調參

```python
from sklearn.model_selection import GridSearchCV

# 定義參數網格
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_features': ['sqrt', 'log2', 0.5],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# 回歸問題
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,                    # 5-fold 交叉驗證
    scoring='r2',            # R² 作為評分標準
    verbose=1,
    n_jobs=-1
)

# 分類問題
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',      # 準確率作為評分標準
    verbose=1,
    n_jobs=-1
)

# 執行搜索
grid_search.fit(X_train, y_train)

# 最佳參數
print("最佳參數:", grid_search.best_params_)
print(f"最佳交叉驗證分數: {grid_search.best_score_:.4f}")

# 使用最佳模型
best_rf = grid_search.best_estimator_
```

### 5.4 RandomizedSearchCV（大參數空間）

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

# 定義參數分佈
param_distributions = {
    'n_estimators': randint(50, 500),
    'max_features': ['sqrt', 'log2', 0.3, 0.5, 0.7],
    'max_depth': [None] + list(range(10, 51, 10)),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10)
}

# 建立 RandomizedSearch
random_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions=param_distributions,
    n_iter=100,              # 嘗試 100 種組合
    cv=5,
    scoring='r2',
    n_jobs=-1,
    random_state=42,
    verbose=2
)

random_search.fit(X_train, y_train)
```

### 5.5 實務調參流程

```python
# 階段 1: 基線模型
rf_baseline = RandomForestRegressor(n_estimators=100, random_state=42)
rf_baseline.fit(X_train, y_train)
baseline_score = rf_baseline.score(X_test, y_test)
print(f"Baseline R²: {baseline_score:.4f}")

# 階段 2: 調整樹的數量
for n_est in [50, 100, 200, 300]:
    rf = RandomForestRegressor(n_estimators=n_est, random_state=42, n_jobs=-1, oob_score=True)
    rf.fit(X_train, y_train)
    test_score = rf.score(X_test, y_test)
    oob_score = rf.oob_score_
    print(f"n={n_est}: Test R²={test_score:.4f}, OOB R²={oob_score:.4f}")

# 階段 3: 調整特徵數量
for max_feat in ['sqrt', 'log2', 0.5]:
    rf = RandomForestRegressor(n_estimators=100, max_features=max_feat, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    test_score = rf.score(X_test, y_test)
    print(f"max_features={max_feat}: Test R²={test_score:.4f}")

# 階段 4: GridSearch 精細調優
# (使用前述程式碼)
```

---

## 6. 回歸應用：催化反應器優化

對應實作程式碼：[Unit13_Random_Forest_Regression.ipynb](./Unit13_Random_Forest_Regression.ipynb)

### 6.1 案例背景

**研究目標**：建立隨機森林回歸模型預測化工催化反應器的產率 (Yield)，量化預測不確定性，並搜尋最佳操作條件。

**輸入特徵**（連續變數）：
- **Temperature（溫度）**：150–250 °C（二次倒 U 型效應，峰值位於 200 °C，高於 225 °C 產生副反應懲罰）
- **Pressure（壓力）**：1.0–5.0 bar（平方根邊際遞減效應，低於 2.0 bar 效率下降，並與溫度具正向協同作用）
- **Catalyst（催化劑用量）**：0.5–2.0 g（對數型飽和增長效應）

**輸出目標**：
- **Yield（產率）**：自然分佈於 50–95% 區間（含標準差 3.0% 之模擬實驗誤差，透過平滑軟約束避免硬截斷；實測範圍 54.77%–93.31%）

**資料規模**：
- 訓練集：700 樣本（70%）
- 測試集：300 樣本（30%）
- 總計：1000 個模擬實驗樣本（隨機種子 `RANDOM_STATE = 42`）

---

### 6.2 資料集特性分析

**描述性統計**（實測輸出）：

```plaintext
資料集大小: (1000, 4)

資料統計：
       Temperature     Pressure     Catalyst        Yield
count  1000.000000  1000.000000  1000.000000  1000.000000
mean    199.025655     3.028069     1.253609    75.596686
std      29.213736     1.168760     0.436011     6.413503
min     150.463202     1.012873     0.500017    54.765301
25%     173.597327     1.964297     0.892026    71.339591
50%     199.680738     3.074936     1.250921    75.991539
75%     224.431959     4.041860     1.638655    80.110571
max     249.971767     4.997655     1.996731    93.307578

產率分佈詳細檢查：
  實際最小值: 54.77%
  實際最大值: 93.31%
  平均值: 75.60%
  標準差: 6.41%
  中位數: 75.99%

極端值統計：
  < 51% 的樣本數: 0 (0.0%)
  > 94% 的樣本數: 0 (0.0%)
```

**資料特點**：
- 產率自然分佈於 54.77%–93.31% 區間，平均值 75.60%、標準差 6.41%，無邊界堆積現象。
- 實驗雜訊標準差為 3.0%（佔總變異數約 $3.0^2 / 6.41^2 pprox 21.9\%$ ），因此理論可解釋變異上限約為 $R^2 pprox 0.78$ 。

![相關性矩陣](./outputs/P3_Unit13_Random_Forest/figs/01_correlation_matrix.png)

**特徵相關性分析（重要教學洞察）**：
- **Pressure–Yield ($r = 0.546$)**：顯著正相關，反映壓力對產率具有單調遞增貢獻。
- **Catalyst–Yield ($r = 0.412$)**：中等正相關，呈現對數型增長趨勢。
- **Temperature–Yield ($r = 0.132$)**：線性相關係數看似很低！但這**絕不代表溫度不重要**——因為溫度與產率呈現倒 U 型二次關係（在 200 °C 達峰值，低溫與過高溫皆使產率下降），正負斜率相互抵銷導致線性 Pearson 相關係數偏低。這正是必須使用非線性模型（如隨機森林）而非僅依賴線性相關篩選變數的絕佳範例。
- 三個輸入特徵彼此間相關係數僅 0.015–0.029，近似互相獨立，無共線性干擾。

---

### 6.3 模型性能比較（不同樹數量）

固定適度正則化條件（`max_depth=12`, `max_features='sqrt'`, `min_samples_split=5`, `min_samples_leaf=2`），由 25 棵起測試至 300 棵樹（避免極少樹數導致部分樣本無 OOB 估計）：

| 樹數量 (`n_estimators`) | 訓練 $R^2$ | 測試 $R^2$ | OOB $R^2$ | 訓練時間 |
| :---: | :---: | :---: | :---: | :---: |
| 25 棵 | 0.8865 | 0.7146 | 0.6712 | 0.18 s |
| 50 棵 | 0.8906 | 0.7206 | 0.6940 | 0.25 s |
| 100 棵 | 0.8923 | **0.7236** | 0.7054 | 0.37 s |
| 150 棵 | 0.8919 | 0.7217 | 0.7051 | 0.48 s |
| 200 棵 | 0.8923 | 0.7210 | 0.7069 | 0.71 s |
| 300 棵 | 0.8924 | 0.7222 | **0.7105** | 0.86 s |

![性能隨樹數量變化](./outputs/P3_Unit13_Random_Forest/figs/02_trees_performance.png)

**關鍵發現**：
1. **25 → 100 棵提升顯著**：OOB $R^2$ 由 0.6712 迅速上升至 0.7054（+0.0342），測試 $R^2$ 亦提升至 0.7236。
2. **100 棵以上進入高原收斂期**：測試 $R^2$ 穩定維持在 0.721–0.724 之間，OOB $R^2$ 緩步收斂至 0.7105，且**增加樹數量不會引發過擬合**（訓練 $R^2$ 始終維持在 0.892 附近）。
3. **訓練時間與樹數線性成長**：由 0.18 s（25 棵）線性增長至 0.86 s（300 棵）。

**實務建議**：
- 推薦 **100–200 棵樹** 作為日常建模平衡點；若追求更穩定的 OOB 與不確定性區間估計，可設為 **300 棵**。
- 避免低於 25–30 棵樹（OOB 估計不完整且預測波動大）。

---

### 6.4 超參數優化與單棵決策樹基準對照

透過 `GridSearchCV` 進行 **216 種參數組合 × 5-Fold 交叉驗證（共 1080 次擬合）**，並啟用 `oob_score=True` 同步監測最佳模型的袋外表現：

```plaintext
最佳參數:
  max_depth: 15
  max_features: log2
  min_samples_leaf: 3
  min_samples_split: 5
  n_estimators: 300

最佳 5-Fold 交叉驗證 R²: 0.7032
最佳模型 OOB R²:        0.7102
```

> **技術註記**：由於本案例僅有 $p = 3$ 個特徵，在 `scikit-learn` 中 `max_features='sqrt'`（ $\lfloor\sqrt{3}
floor = 1$ ）與 `max_features='log2'`（ $\lfloor\log_2 3
floor = 1$ ）皆代表每次分裂隨機挑選 1 個特徵，因此兩者交叉驗證分數完全相同。

**最佳隨機森林 vs 單棵決策樹實測對照表**：

| 模型 | 訓練 $R^2$ | 測試 $R^2$ | 測試 RMSE | 測試 MAE | 過擬合差距 (Train − Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 單棵決策樹（未限制深度） | 1.0000 | 0.5967 | 4.30% | 3.47% | 0.4033（嚴重過擬合） |
| 單棵決策樹（相同正則化參數） | 0.9082 | 0.6431 | 4.05% | 3.28% | 0.2651（高度過擬合） |
| **最佳隨機森林（300 棵樹）** | **0.8683** | **0.7214** | **3.58%** | **2.98%** | **0.1469（中度過擬合）** |

- 最佳隨機森林於訓練集 RMSE = 2.26%、MAE = 1.78%；於測試集 RMSE = 3.58%、MAE = 2.98%。
- 最佳模型 OOB $R^2$ （0.7102）與測試集 $R^2$ （0.7214）差距僅 **0.0111**，證明 OOB 能可靠反映真實泛化能力。

![預測 vs 實際值](./outputs/P3_Unit13_Random_Forest/figs/04_predictions_vs_actual.png)

**圖表與性能深度解讀**：
- **顯著超越單棵決策樹**：相較於未限深單棵決策樹，隨機森林將測試 $R^2$ 從 0.5967 大幅拉升至 **0.7214（+0.1247）**、RMSE 降低 0.72 個百分點、過擬合差距縮減 63.6%；即使相較於施加相同正則化的單棵決策樹（0.6431），仍提升 **+0.0783**。
- **接近雜訊理論極限**：資料本身含 3.0% 高斯實驗誤差，隨機森林測試集 RMSE = 3.58% 已非常逼近不可約雜訊底限（3.0%）。
- **邊界收縮現象**：Parity Plot 左右兩端（產率 < 62% 與 > 88%）呈現輕微向均值靠攏的現象，這是樹集成取平均以及葉節點 `min_samples_leaf=3` 的固有特性。

---

### 6.5 特徵重要性分析

![特徵重要性](./outputs/P3_Unit13_Random_Forest/figs/03_feature_importance.png)

**隨機森林結果**（300 棵樹 MDI 均值 ± 跨樹標準差）：

| 排名 | 特徵 | 重要性均值 ± 標準差 | 佔比 | Pearson 相關係數 ($r$) |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **Pressure（壓力）** | $0.3669 \pm 0.0686$ | **36.69%** | 0.546 |
| 2 | **Temperature（溫度）** | $0.3585 \pm 0.0771$ | **35.85%** | 0.132 |
| 3 | **Catalyst（催化劑用量）** | $0.2746 \pm 0.0601$ | **27.46%** | 0.412 |

**分析與化工意義**：
1. **壓力與溫度並列核心主導因子**（36.69% 與 35.85%）：兩者合計貢獻超過 72.5% 的變異解釋力，且在實際動力學中具溫壓協同交互作用。
2. **揭示線性相關的盲區**：Temperature 的線性相關係數僅 `0.132`，但在隨機森林中重要性高達 **35.85%**（幾乎與 Pressure 相當），證明基於不純度下降的樹集成能準確捕捉「200 °C 最佳峰值」的倒 U 型非線性效應。
3. **催化劑貢獻穩定但呈飽和效應**（27.46%，標準差最小 ±0.0601）：符合對數型增長特性，低用量時提升顯著，高用量後邊際效益遞減。
4. **跨樹標準差意義**：每根誤差棒代表 300 棵子樹因 Bootstrap 抽樣與 `max_features='log2'` 隨機選特徵所產生的評分波動，提供單棵樹所沒有的穩定性資訊。

---

### 6.6 預測不確定性量化

隨機森林可匯集 300 棵子樹對同一工況的獨立預測分佈，以 $\hat{y}^* \pm 1.96 \times \mathrm{SD}(\{\hat{f}_b(\mathbf{x}^*)\})$ 建構 95% 預測區間：

```plaintext
95% 預測區間覆蓋率: 91.7%
平均預測標準差:     3.09%
最小 / 最大標準差:  1.74% / 4.76%
```

![預測區間](./outputs/P3_Unit13_Random_Forest/figs/05_prediction_intervals.png)

**不確定性分析與工程價值**：
1. **區間校準良好**：在 300 筆測試樣本中，**91.7%** 的實際產率落於 95% 預測區間內，且平均預測標準差 **3.09%** 與真實實驗誤差（3.0%）幾乎吻合。
2. **動態風險辨識**：不同操作點的預測標準差介於 **1.74%（高確信度區）** 至 **4.76%（低確信度／邊界陡峭區）** 之間。
3. **主動實驗設計 (Active Learning)**：工程師可優先針對預測標準差 > 4.0% 的低確信度區域安排補測實驗，以最少成本精進模型精度並訂定操作安全裕度。

---

### 6.7 最佳操作條件搜尋

固定催化劑用量 `Catalyst = 1.50 g`，在 50 × 50 網格（共 2500 個溫度–壓力組合）上使用最佳隨機森林預測產率曲面：

```plaintext
最佳操作條件搜尋結果
============================================================
最佳溫度:     194.90 °C
最佳壓力:     4.76 bar
催化劑用量:   1.50 g
預測最大產率: 86.29%
============================================================
```

![3D 產率響應面](./outputs/P3_Unit13_Random_Forest/figs/06_yield_surface_3d.png)

**響應面分析與操作建議**：
1. **物理一致性驗證**：搜尋出的最佳溫度 **194.90 °C** 貼近真實動力學峰值（200 °C 附近），最佳壓力 **4.76 bar** 位於高壓協同區，預測產率達 **86.29%**。
2. **操作穩健視窗（高產率高原）**：在溫度 180–210 °C、壓力 4.0–5.0 bar 區間存在寬廣的高產率平台（> 82%），對微小溫控波動具良好耐受度。
3. **高溫安全紅線與階梯曲面提醒**：當溫度 > 230 °C 時產率急劇下滑（副反應懲罰）；此外 3D 曲面呈現細微「階梯波紋」，這是決策樹軸對齊分段常數的本質，隨 300 棵樹平均後已大幅平滑。

---

### 6.8 回歸案例總結與產物總覽

**核心實測指標摘要**：
- 測試集 $R^2 = 0.7214$ （訓練 $R^2 = 0.8683$ 、OOB $R^2 = 0.7102$ 、5-Fold CV $R^2 = 0.7032$ ）
- 測試集 RMSE = `3.58%`、MAE = `2.98%`（逼近 3.0% 不可約實驗雜訊）
- 較未限深單棵決策樹 $R^2$ 提升 `+0.1247`、過擬合差距由 `0.4033` 降至 `0.1469`
- 特徵重要性：Pressure (`36.69%`) > Temperature (`35.85%`) > Catalyst (`27.46%`)
- 最佳操作條件： $T = 194.90\text{ }^\circ\text{C}$ 、 $P = 4.76\text{ bar}$ 、 $\mathrm{Catalyst} = 1.50\text{ g}$ → 預測產率 `86.29%`
- 95% 預測區間覆蓋率 `91.7%`，平均標準差 `±3.09%`

**Notebook 輸出產物**（位於 `outputs/P3_Unit13_Random_Forest/`）：
- 圖檔：`figs/01_correlation_matrix.png` ~ `figs/06_yield_surface_3d.png`（共 6 張高解析度英文標註圖）
- 數據與模型：`feature_importance.csv`、`model_comparison.csv`、`model_summary.csv`、`models/best_rf_regressor.pkl`

---

## 7. 分類應用：催化反應成功預測

對應實作程式碼：[Unit13_Random_Forest_Classifier.ipynb](./Unit13_Random_Forest_Classifier.ipynb)

### 7.1 案例背景

**研究目標**：根據五項化工反應器操作參數，預測催化反應是否成功（二元分類），並進行多維度模型評估與決策樹基準對比。

**輸入特徵**（5 個連續變數，延續 Unit 11 決策樹分類案例設計）：
- **Temperature（溫度）**：150–250 °C（主導因子，基礎權重最高並具三項協同效應）
- **Pressure（壓力）**：10–40 bar
- **Catalyst（催化劑濃度）**：0.5–5.0 %
- **Ratio（反應物莫耳比例）**：1.0–3.0
- **Time（反應時間）**：1.0–5.0 hr

**輸出目標**：
- **Success**：`1` = 反應成功，`0` = 反應失敗（依操作條件計算成功機率後進行 Bernoulli 隨機抽樣，模擬真實製程的隨機擾動）

**資料規模**：
- 訓練集：1600 樣本（80%，分層抽樣 `stratify=y`）
- 測試集：400 樣本（20%）
- 總計：2000 個模擬實驗樣本（隨機種子 `SEED = 42`）

---

### 7.2 數據生成結果

**v4.0 簡化優化版數據特性**：

```plaintext
✓ 數據形狀: (2000, 6)
✓ 成功率: 43.80% (876 筆)
✓ 失敗率: 56.20% (1124 筆)
✓ 訓練集成功率: 43.81% | 測試集成功率: 43.75%
```

![類別分佈圖](./outputs/P3_Unit13_Random_Forest_Classifier/figs/class_distribution.png)

**圖表說明**：
- 左圖顯示絕對樣本計數（失敗 1124 筆 vs 成功 876 筆），右圖顯示比例分佈（56.2% vs 43.8%）。
- 類別比例約為 56:44，屬於輕微不平衡但無須過度重採樣；採用 `stratify=y` 分層切分確保訓練集與測試集之正負比例高度一致。

---

### 7.3 多維度模型性能對比

為避免僅憑單一測試切分之單一指標誤判模型優劣，本實作同時比較五個模型在 **Test Accuracy**、**5-Fold CV Accuracy (±Std)**、**Test F1-Score** 與 **Test ROC-AUC** 上的表現：

| 模型 | 測試準確率 | 5-Fold CV 準確率 (±Std) | 測試 F1-Score | 測試 ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **GridSearch Optimized RF** | 67.75% | **67.81% ± 1.58%** | **0.5852** | **0.7155** |
| Decision Tree (`max_depth=3`) | **68.00%** | 67.06% ± 1.82% | 0.5817 | 0.7023 |
| Basic RF (100 trees) | 66.50% | 66.69% ± 1.71% | 0.5649 | 0.6945 |
| OOB RF (100 trees) | 66.50% | 66.69% ± 1.71% | 0.5649 | 0.6945 |
| Decision Tree (unconstrained) | 59.00% | 60.25% ± 2.12% | 0.5341 | 0.5841 |

![模型比較圖](./outputs/P3_Unit13_Random_Forest_Classifier/figs/model_comparison.png)

**深度對比洞察**：
1. **大幅擊敗未限深單棵決策樹**：未限制深度的單棵決策樹因過度記憶雜訊，測試準確率僅 `59.00%`、ROC-AUC 僅 `0.5841`；GridSearch 優化隨機森林將測試準確率提升 **+8.75 個百分點（相對提升 +14.83%）**、ROC-AUC 提升 **+0.1314**。
2. **全面檢視優化 RF vs 淺層決策樹 (`depth=3`)**：
   - 在單一 400 筆測試集上，淺層決策樹準確率（68.00%）與優化隨機森林（67.75%）僅差 **1 筆樣本（0.25%）**。
   - 然而觀察更穩健的泛化指標：優化隨機森林在 **5-Fold 交叉驗證平均準確率（67.81% vs 67.06%）**、**跨折穩定性（Std 1.58% vs 1.82%）**、**F1-Score（0.5852 vs 0.5817）** 以及 **ROC-AUC 機率排序能力（0.7155 vs 0.7023，+0.0131）** 四項指標上**全數領先**！
3. **為何差距不像真實複雜工業資料那樣高達 8–15%？**：因本模擬資料以軸對齊階梯分數門檻加上 Bernoulli 隨機機率抽樣產生，淺層決策樹恰好能對齊主要門檻，且資料本身含有約 30% 不可約貝葉斯雜訊。

---

### 7.4 特徵重要性排名

基於基礎隨機森林模型（100 棵樹）的 Gini 不純度下降（MDI）結果：

| 排名 | 特徵 | 重要性 (MDI) | 佔比 | 化工物理意義 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Temperature** | **0.2884** | **28.84%** | 反應動力學主導變數（基礎 45 分 + 三項協同） |
| 2 | **Catalyst** | 0.1892 | 18.92% | 影響活化能與高溫協同效應 |
| 3 | **Pressure** | 0.1839 | 18.39% | 影響氣相濃度與高溫高壓黃金組合 |
| 4 | **Ratio** | 0.1704 | 17.04% | 最適計量比窗口（1.8–2.5） |
| 5 | **Time** | 0.1681 | 16.81% | 停留時間視窗（3.0–4.5 hr） |

![特徵重要性圖](./outputs/P3_Unit13_Random_Forest_Classifier/figs/feature_importance.png)

**圖表說明**：
- **Temperature（28.84%）** 明確居首，遠高於其餘四個特徵（16.8%–18.9%），正確辨識出模擬設計中的核心主導因素。
- 次要變數（Ratio、Time）的重要性仍達約 17%，反映無限制深度（`max_depth=None`）之基礎隨機森林在深層葉節點分裂時，會利用連續特徵微幅切分隨機抽樣雜訊，這是基於 Gini MDI 評估連續變數時常見的現象。

---

### 7.5 詳細評估指標（基礎隨機森林）

#### 7.5.1 混淆矩陣分析

**實測數值**（基礎隨機森林 `rf_basic` 於 400 筆測試集）：

|  | 預測：Failure (0) | 預測：Success (1) | 實際總數 |
| :--- | :---: | :---: | :---: |
| **真實：Failure (0)** | **TN = 179** (79.56%) | FP = 46 (20.44%) | 225 |
| **真實：Success (1)** | FN = 88 (50.29%) | **TP = 87** (49.71%) | 175 |

![混淆矩陣](./outputs/P3_Unit13_Random_Forest_Classifier/figs/confusion_matrix.png)

**實測指標計算**：
- **Accuracy（準確率）**： $(179 + 87) / 400 = 66.50\%$
- **Precision（成功類精確率）**： $87 / (87 + 46) = 65.41\%$
- **Recall（成功類召回率）**： $87 / (87 + 88) = 49.71\%$
- **Specificity（失敗類特異度）**： $179 / 225 = 79.56\%$
- **F1-Score（成功類）**： $0.5649$
- **解讀**：因訓練資料中失敗樣本較多（56.2%），在預設閾值 0.50 下模型對失敗類辨識度高（79.56%），但對成功類偏保守（Recall 僅 49.71%），實務上可透過調整分類閾值依成本權衡取捨。

#### 7.5.2 ROC 曲線與 AUC 分數

**基礎隨機森林實測 ROC 指標**：

```plaintext
AUC Score:         0.6945
Optimal Threshold: 0.6300  (Youden's J = TPR - FPR 最大值)
TPR at Optimal:    0.3771
FPR at Optimal:    0.0756
```

![ROC 曲線](./outputs/P3_Unit13_Random_Forest_Classifier/figs/roc_curve.png)

**解讀**：
- 基礎隨機森林（未限深）AUC 為 **0.6945**，明顯優於隨機猜測（0.5000）；經 `GridSearchCV` 限制深度至 `max_depth=10` 後，測試集 ROC-AUC 進一步提升至 **0.7155**（進入 0.7–0.8 良好區間）。
- 紅點標示 Youden's $J$ 最佳點（閾值 `0.630`），此時誤報率極低（FPR = 7.56%），適合「寧缺勿濫、避免誤開失敗批次」的高成本製程；若需避免錯失潛在成功配方，則應調低閾值（例如 0.35–0.40）換取更高 Recall。

---

### 7.6 模型穩定性驗證與學習曲線診斷

#### 7.6.1 5-Fold 交叉驗證結果（最佳隨機森林）

```plaintext
5-Fold CV 分數: [0.6500, 0.6969, 0.6813, 0.6750, 0.6875]
平均準確率:     0.6781
標準差:         0.0158 (1.58%)
95% 信賴區間:   [0.6471, 0.7091]
```

![交叉驗證](./outputs/P3_Unit13_Random_Forest_Classifier/figs/cross_validation.png)

**分析**：
- 5 折準確率介於 65.00%–69.69%，平均 **67.81%**、標準差 **±1.58%**，95% 信賴區間為 `[0.6471, 0.7091]`，且測試集準確率（67.75%）幾乎正中交叉驗證均值（差距僅 0.06%），表現出極佳的切分一致性。

#### 7.6.2 學習曲線分析

```plaintext
訓練集最終分數: 0.9406 (±0.0095)
驗證集最終分數: 0.6781 (±0.0158)
過擬合差距:     0.2625
```

![學習曲線](./outputs/P3_Unit13_Random_Forest_Classifier/figs/learning_curve.png)

**客觀診斷重點**：
1. **訓練曲線（藍色）**：小樣本時達 1.000，隨訓練樣本增加至 1280 筆仍維持在 **0.9406 (±0.0095)**，顯示 `max_depth=10, min_samples_leaf=1` 仍具較高模型容量，記憶了部分隨機抽樣雜訊。
2. **驗證曲線（橙色）**：由 0.63 穩定爬升至 **0.6781 (±0.0158)**，在 1000–1280 筆區間仍有微幅上升趨勢。
3. **改善方向**：訓練與驗證間存在 **0.2625** 過擬合差距（屬於高雜訊分類任務中常見的「高變異」訊號）；若欲進一步壓低訓練過擬合並提升泛化，可在後續實驗中擴大 `min_samples_leaf`（如 5–20）或調降 `max_depth`（如 5–8）。

---

### 7.7 超參數調優結果（GridSearchCV）

搜尋 **324 種參數組合 × 5-Fold CV（共 1620 次訓練）**：

```json
{
  "max_depth": 10,
  "max_features": "sqrt",
  "min_samples_leaf": 1,
  "min_samples_split": 2,
  "n_estimators": 100
}
```

**調參成果**：
- 最佳 5-Fold CV 準確率：**0.6781**
- 測試集準確率：**0.6775**（較基礎模型 0.6650 提升 **+1.25 個百分點**，相對提升 +1.88%）
- 測試集 F1-Score：由 `0.5649` 提升至 **`0.5852`**（+0.0203）
- 測試集 ROC-AUC：由 `0.6945` 提升至 **`0.7155`**（+0.0210）
- 關鍵原因：將 `max_depth` 從無限制 (`None`) 收斂至 `10`，有效抑制了深層葉節點對雜訊的過度分裂。

---

### 7.8 OOB (Out-of-Bag) 驗證

針對 100 棵樹隨機森林啟用 `oob_score=True` 進行袋外驗證：

```plaintext
OOB Score:    0.6613
測試集 Score: 0.6650
差距:         0.0038 (0.38 個百分點)
```

**解讀**：
- OOB 準確率（66.13%）與獨立測試集準確率（66.50%）高度一致，差距僅 **0.38 個百分點**，再次驗證 OOB 在分類任務中作為「免費內部驗證集」的高度可靠性。

---

### 7.9 分類案例總結與產物總覽

**核心實測指標摘要**：
- 最佳模型（GridSearch RF）：測試準確率 `67.75%`、5-Fold CV `67.81% ± 1.58%`、F1-Score `0.5852`、ROC-AUC `0.7155`
- 基礎模型（100 棵樹）：測試準確率 `66.50%`、OOB `66.13%`（差距僅 `0.38%`）、Precision `65.41%`、Recall `49.71%`、ROC-AUC `0.6945`
- 對照基準：較未限深決策樹（Acc `59.00%`、AUC `0.5841`）展現壓倒性優勢；較淺層決策樹（`depth=3`，Acc `68.00%`、CV `67.06%`、AUC `0.7023`）在 CV 均值、穩定性、F1 與 ROC-AUC 全面勝出
- 最重要特徵：Temperature (`28.84%`) 居首，其次 Catalyst (`18.92%`)、Pressure (`18.39%`)

**Notebook 輸出產物**（位於 `outputs/P3_Unit13_Random_Forest_Classifier/`）：
- 圖檔：`figs/class_distribution.png`、`figs/feature_importance.png`、`figs/confusion_matrix.png`、`figs/roc_curve.png`、`figs/cross_validation.png`、`figs/learning_curve.png`、`figs/model_comparison.png`（共 7 張高解析度英文標註圖）
- 模型與表格：`models/best_random_forest.pkl`、`models/basic_random_forest.pkl`、`models/oob_random_forest.pkl`、`models/best_params.json`、`models/feature_importance.csv`、`models/model_comparison.csv`

---

## 8. 模型評估與解釋

### 8.1 回歸評估指標

**核心指標**：

1. ** $R^2$ （決定係數）**：

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - ar{y})^2}
$$

- 範圍： $(-\infty, 1]$ ，越接近 1 表示擬合度越高
- 解釋：模型可解釋目標變數變異的比例
- **回歸案例實測**：測試 $R^2 = 0.7214$ （逼近資料雜訊理論上限）

2. **RMSE（均方根誤差）**：

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

- 單位：與目標變數相同，對較大誤差較敏感
- **回歸案例實測**：測試 RMSE = 3.58%（訓練 RMSE = 2.26%）

3. **MAE（平均絕對誤差）**：

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

- 對離群值更穩健，直觀反映平均絕對偏差
- **回歸案例實測**：測試 MAE = 2.98%（訓練 MAE = 1.78%）

### 8.2 分類評估指標

**核心指標**：

1. **Accuracy（準確率）**：

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

- **分類案例實測**：基礎 RF `66.50%`；GridSearch 優化 RF `67.75%`（5-Fold CV `67.81% ± 1.58%`）

2. **Precision（精確率）**：

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

- 預測為正（成功）的樣本中，實際為正的比例
- **分類案例實測**：基礎 RF `65.41%`

3. **Recall / Sensitivity（召回率）**：

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

- 實際為正的樣本中，被正確預測的比例
- **分類案例實測**：基礎 RF `49.71%`

4. **F1-Score**：

$$
F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

- Precision 與 Recall 的調和平均
- **分類案例實測**：基礎 RF `0.5649`；GridSearch 優化 RF `0.5852`

5. **ROC-AUC**：
- 衡量模型在所有分類閾值下區分正負樣本的排序能力
- **分類案例實測**：基礎 RF `0.6945`；GridSearch 優化 RF `0.7155`

### 8.3 特徵重要性解釋方法

#### 8.3.1 基於不純度下降的重要性（MDI，sklearn 預設）

**優點**：
- 計算速度快，無須重新訓練模型
- `sklearn` 的 `feature_importances_` 屬性直接提供

**缺點**：
- 對連續或高基數特徵（unique 值多）有偏好
- 在高度相關特徵間會分攤權重，需搭配領域知識解讀

#### 8.3.2 基於排列的重要性（Permutation Importance）

```python
from sklearn.inspection import permutation_importance

# 計算排列重要性（於獨立測試集或驗證集上執行）
perm_importance = permutation_importance(
    rf_model, X_test, y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

feature_names = X.columns
importances = perm_importance.importances_mean
std = perm_importance.importances_std

for i in range(len(feature_names)):
    print(f"{feature_names[i]}: {importances[i]:.4f} ± {std[i]:.4f}")
```

**優點**：
- 屬於無偏泛化評估，可應用於任何模型，且不偏袒高基數特徵

**缺點**：
- 計算成本較高（需重複打亂並重新預測）
- 特徵高度共線時，單獨打亂單一特徵的重要性可能被低估

---

## 9. 隨機森林 vs 決策樹對比

### 9.1 性能比較（本單元實測對照）

**回歸任務**（催化反應器產率預測）：

| 模型 | 訓練 $R^2$ | 測試 $R^2$ | 測試 RMSE | 過擬合差距 | 穩定性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 單棵決策樹（未限制深度） | 1.0000 | 0.5967 | 4.30% | 0.4033 | 低 |
| 單棵決策樹（正則化 `depth=15`） | 0.9082 | 0.6431 | 4.05% | 0.2651 | 中低 |
| **最佳隨機森林（300 trees）** | **0.8683** | **0.7214** | **3.58%** | **0.1469** | **高** |

**分類任務**（催化反應成功預測）：

| 模型 | 測試準確率 | 5-Fold CV (±Std) | 測試 F1 | 測試 ROC-AUC | 穩定性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 單棵決策樹（未限制深度） | 59.00% | 60.25% ± 2.12% | 0.5341 | 0.5841 | 低 |
| 單棵決策樹（淺層 `depth=3`） | **68.00%** | 67.06% ± 1.82% | 0.5817 | 0.7023 | 中 |
| **最佳隨機森林（GridSearch）** | 67.75% | **67.81% ± 1.58%** | **0.5852** | **0.7155** | **高** |

**關鍵差異**：
- 回歸任務中，隨機森林測試 $R^2$ 較未限深單棵樹提升 **+0.1247**、較正則化單棵樹提升 **+0.0783**，並顯著壓低過擬合差距。
- 分類任務中，隨機森林大幅超越未限深單棵樹（Acc +8.75%、AUC +0.1314）；與淺層決策樹相比，在單一測試集準確率相近（僅差 1 筆樣本），但在 5-Fold CV 均值、跨折標準差、F1 與 ROC-AUC 四項關鍵指標全面勝出。
- 訓練時間雖略高於單棵樹，但透過 `n_jobs=-1` 多核並行仍於 1 秒內完成。

### 9.2 決策邊界可視化

**單棵決策樹**：
- 決策邊界呈階梯狀（平行於座標軸）
- 容易過擬合，對訓練數據微小變化敏感

**隨機森林**：
- 決策邊界更平滑（多棵樹的平均）
- 更好的泛化能力
- 對異常值和雜訊更穩健

### 9.3 選擇建議

**使用單棵決策樹的情境**：
- ✅ 需要高度可解釋性（可視覺化樹結構）
- ✅ 數據量小（<1000 樣本）
- ✅ 計算資源受限
- ✅ 特徵交互作用簡單

**使用隨機森林的情境**：
- ✅ 追求更高的預測準確度
- ✅ 數據量充足（>1000 樣本）
- ✅ 特徵複雜且有非線性關係
- ✅ 需要穩健的預測（對異常值不敏感）
- ✅ 可接受較長的訓練時間

---

## 10. 優勢與限制

### 10.1 隨機森林的優勢

1. **高準確度**：
   - 通過集成多棵樹，通常優於單一模型
   - 回歸案例：測試 $R^2$ 較未限深單棵決策樹提升 0.1247（0.5967 → 0.7214），較正則化單棵樹提升 0.0783（0.6431 → 0.7214）

2. **穩健性強**：
   - 對異常值不敏感（多棵樹的平均）
   - 對缺失值有一定容忍度

3. **過擬合風險低**：
   - Bagging 機制天然正則化
   - 增加樹數量不會導致過擬合（只是邊際收益遞減）

4. **自動特徵選擇**：
   - 提供特徵重要性排序
   - 無需手動特徵工程

5. **處理非線性**：
   - 捕捉複雜的非線性關係
   - 自動識別特徵交互作用

6. **並行化訓練**：
   - 每棵樹可獨立訓練
   - `n_jobs=-1` 充分利用多核 CPU

7. **OOB 評估**：
   - 免費的驗證集（無需額外數據）
   - 快速評估泛化性能

### 10.2 隨機森林的限制

1. **可解釋性差**：
   - 多棵樹難以視覺化
   - 無法像線性模型那樣直接解釋係數
   - **緩解方法**：使用特徵重要性、SHAP 值

2. **計算成本高**：
   - 訓練時間與樹數量成正比
   - 預測時需彙總所有樹的結果
   - **緩解方法**：並行化、限制樹數量（100-200 棵）

3. **記憶體消耗大**：
   - 需存儲所有樹
   - 300 棵深度 12 的樹可能佔用數百 MB
   - **緩解方法**：限制 `max_depth`、使用模型壓縮

4. **外推能力弱**：
   - 無法預測超出訓練範圍的值（回歸）
   - 例如：訓練集產率介於 54.77%–93.31%，模型無法外推預測超過訓練域極值之產率
   - **解決方法**：擴大訓練數據範圍

5. **對線性關係效率低**：
   - 若數據是純線性的，線性回歸更合適
   - 隨機森林會"過度複雜化"問題

6. **類別不平衡敏感**：
   - 預設投票機制偏向多數類
   - **緩解方法**：`class_weight='balanced'`、SMOTE、調整閾值

### 10.3 與其他模型的比較

| 特性 | 隨機森林 | XGBoost/LightGBM | 深度學習 |
|------|---------|-----------------|---------|
| **準確度** | 高 | 極高 | 極高（大數據） |
| **訓練速度** | 中 | 快（並行化優化） | 慢 |
| **可解釋性** | 中 | 中 | 低 |
| **數據需求** | 中（>1000） | 中 | 高（>10000） |
| **超參數調優** | 簡單 | 複雜 | 非常複雜 |
| **過擬合風險** | 低 | 中（需正則化） | 高 |
| **特徵工程** | 自動 | 自動 | 需要（對圖像等除外） |

---

## 11. 進階主題

### 11.1 Extremely Randomized Trees (Extra-Trees)

**與隨機森林的差異**：
- 不使用 Bootstrap（每棵樹用全部數據）
- 分裂點完全隨機選擇（而非最優分裂）

**優點**：
- 訓練速度更快
- 變異更小（樹之間更不相關）

**sklearn 實作**：
```python
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier

model = ExtraTreesRegressor(
    n_estimators=100,
    max_features='sqrt',
    random_state=42
)
```

### 11.2 處理類別不平衡

**方法 1：調整類別權重**
```python
rf_classifier = RandomForestClassifier(
    class_weight='balanced',  # 自動調整權重
    random_state=42
)
```

**方法 2：調整預測閾值**
```python
# 預測機率
y_proba = rf_classifier.predict_proba(X_test)[:, 1]

# 使用自定義閾值（預設 0.5）
threshold = 0.3
y_pred_custom = (y_proba > threshold).astype(int)
```

**方法 3：SMOTE 過採樣**
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
```

### 11.3 特徵選擇

**基於特徵重要性的遞迴消除**：
```python
from sklearn.feature_selection import RFECV

selector = RFECV(
    estimator=RandomForestRegressor(n_estimators=100, random_state=42),
    step=1,
    cv=5,
    scoring='r2'
)
selector.fit(X_train, y_train)

# 最佳特徵數
print(f"最佳特徵數: {selector.n_features_}")
print(f"選中特徵: {X.columns[selector.support_]}")
```

### 11.4 模型壓縮與加速

**方法 1：限制樹的複雜度**
```python
rf_compressed = RandomForestRegressor(
    n_estimators=50,        # 減少樹數量
    max_depth=8,            # 限制深度
    max_leaf_nodes=64,      # 限制葉節點數
    random_state=42
)
```

**方法 2：模型蒸餾（Knowledge Distillation）**
- 用複雜的隨機森林訓練
- 用簡單的決策樹模擬其預測
- 適用於部署到資源受限環境

### 11.5 SHAP 值解釋

**SHAP (SHapley Additive exPlanations)** 提供比特徵重要性更詳細的解釋：

```python
import shap

# 建立 SHAP 解釋器
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)

# 視覺化單一樣本的預測
shap.force_plot(
    explainer.expected_value,
    shap_values[0, :],
    X_test.iloc[0, :]
)

# 全局特徵重要性
shap.summary_plot(shap_values, X_test)
```

---

## 12. 實務建議與最佳實踐

### 12.1 數據準備

1. **特徵標準化**（可選）：
   - 隨機森林對特徵尺度不敏感
   - 但標準化有助於特徵重要性的比較

2. **處理缺失值**：
   - 填補缺失值（中位數/均值）
   - 或使用支援缺失值的實作（如 HistGradientBoostingRegressor）

3. **編碼類別特徵**：
   - 使用 Label Encoding（有序）或 One-Hot Encoding（無序）
   - 避免高基數類別變數（>50 個類別）

### 12.2 超參數調優策略

**階段 1：快速基線**
```python
rf_baseline = RandomForestRegressor(n_estimators=100, random_state=42)
rf_baseline.fit(X_train, y_train)
baseline_score = rf_baseline.score(X_test, y_test)
```

**階段 2：粗調**
```python
param_grid_coarse = {
    'n_estimators': [50, 100, 200],
    'max_features': ['sqrt', 0.5]
}
```

**階段 3：精調**
```python
param_grid_fine = {
    'n_estimators': [80, 100, 120],
    'max_features': [0.4, 0.5, 0.6],
    'max_depth': [8, 10, 12],
    'min_samples_split': [2, 5]
}
```

### 12.3 性能優化技巧

1. **並行化**：
   ```python
   rf = RandomForestRegressor(n_jobs=-1)  # 使用所有 CPU 核心
   ```

2. **減少樹數量**：
   - 100-200 棵通常足夠
   - 繪製性能 vs 樹數量曲線，找到平衡點

3. **限制樹深度**：
   - `max_depth=10-15` 通常足夠
   - 過深的樹增加計算成本且易過擬合

4. **使用 OOB 分數**：
   - 代替交叉驗證，節省時間

### 12.4 診斷與除錯

**問題 1：訓練/測試差距大（過擬合）**
- **症狀**：Train R² = 0.95, Test R² = 0.65
- **解決方法**：
  - 增加 `min_samples_split`（如 10）
  - 減少 `max_depth`（如 10）
  - 減少 `max_features`（如 'log2'）

**問題 2：測試性能差（欠擬合）**
- **症狀**：Train R² = 0.60, Test R² = 0.58
- **解決方法**：
  - 增加 `n_estimators`
  - 增加 `max_depth`（或設為 None）
  - 檢查數據品質（異常值、錯誤標註）

**問題 3：訓練時間過長**
- **症狀**：訓練 >10 分鐘
- **解決方法**：
  - 使用 `n_jobs=-1`
  - 減少 `n_estimators`
  - 限制 `max_depth`
  - 考慮使用 LightGBM（更快）

### 12.5 部署注意事項

1. **模型儲存**：
   ```python
   import joblib
   joblib.dump(rf_model, 'model.pkl')
   
   # 載入
   rf_loaded = joblib.load('model.pkl')
   ```

2. **預測速度優化**：
   - 限制樹數量（50-100 棵）
   - 限制樹深度
   - 考慮模型蒸餾

3. **版本管理**：
   - 記錄 sklearn 版本（`sklearn.__version__`）
   - 記錄訓練數據版本
   - 記錄超參數配置

---

## 13. 總結

### 13.1 核心要點

1. **隨機森林原理**：
   - Bagging（Bootstrap Aggregating）+ 隨機特徵選擇
   - 通過降低變異提升泛化能力

2. **關鍵優勢**：
   - 高準確度（通常優於單一模型）
   - 穩健性強（對異常值、雜訊不敏感）
   - 自動特徵選擇（提供重要性排序）
   - 低過擬合風險（增加樹不會過擬合）

3. **適用場景**：
   - 中小型數據集（1000-100000 樣本）
   - 複雜非線性關係
   - 需要特徵重要性分析
   - 可接受中等訓練時間

4. **超參數優先級**：
   - 🔥 `n_estimators`（100-200）
   - 🔥 `max_features`（'sqrt', 'log2', 0.5）
   - ⚙️ `max_depth`（None, 10, 15）
   - 🔧 `min_samples_split`, `min_samples_leaf`

### 13.2 實際案例啟示

**回歸案例（催化反應器產率預測與優化）**：
- 測試 $R^2 = 0.7214$ 、RMSE = `3.58%`、MAE = `2.98%`、OOB $R^2 = 0.7102$ （較單棵未限深樹提升 +0.1247）
- Pressure（`36.69%`）與 Temperature（`35.85%`）並列核心主導因子，成功捕捉溫度的非線性倒 U 型效應
- 95% 預測區間覆蓋率 `91.7%`（平均 SD `±3.09%`），最佳操作條件為 $T = 194.90\text{ }^\circ\text{C}$ 、 $P = 4.76\text{ bar}$ （預測產率 `86.29%`）

**分類案例（催化反應成功預測）**：
- 最佳隨機森林：測試準確率 `67.75%`、5-Fold CV `67.81% ± 1.58%`、F1-Score `0.5852`、ROC-AUC `0.7155`（OOB 與基礎測試集僅差 `0.38%`）
- Temperature 為首要關鍵因子（`28.84%`），與反應動力學設計高度吻合
- 透過多維度指標對比，驗證了隨機森林在泛化穩定性與機率排序上的綜合優勢

### 13.3 進階學習方向

1. **Gradient Boosting**：
   - XGBoost, LightGBM, CatBoost
   - 通常比隨機森林更準確

2. **特徵工程**：
   - 多項式特徵、交互項
   - 領域知識驅動的特徵

3. **模型解釋**：
   - SHAP 值、LIME
   - Partial Dependence Plots

4. **AutoML**：
   - TPOT, H2O AutoML
   - 自動化超參數調優

---

## 14. 參考資料

### 14.1 經典論文

1. **Breiman, L. (2001)**. "Random Forests". *Machine Learning*, 45(1), 5-32.
   - 隨機森林的原始論文

2. **Breiman, L. (1996)**. "Bagging Predictors". *Machine Learning*, 24(2), 123-140.
   - Bootstrap Aggregating 的理論基礎

3. **Hastie, T., Tibshirani, R., & Friedman, J. (2009)**. *The Elements of Statistical Learning*. Springer.
   - Chapter 15: Random Forests

### 14.2 官方文件

- **scikit-learn Random Forest**:  
  https://scikit-learn.org/stable/modules/ensemble.html#forest

- **sklearn.ensemble.RandomForestRegressor**:  
  https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html

- **sklearn.ensemble.RandomForestClassifier**:  
  https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html

### 14.3 線上教學

- **StatQuest: Random Forests (YouTube)**:  
  https://www.youtube.com/watch?v=J4Wdy0Wc_xQ

- **Kaggle Learn: Intermediate Machine Learning**:  
  https://www.kaggle.com/learn/intermediate-machine-learning

### 14.4 延伸閱讀

- **XGBoost Documentation**:  
  https://xgboost.readthedocs.io/

- **LightGBM Documentation**:  
  https://lightgbm.readthedocs.io/

- **SHAP (SHapley Additive exPlanations)**:  
  https://github.com/slundberg/shap

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 隨機森林 (Random Forest)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
