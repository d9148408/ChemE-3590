# Unit12 分類模型總覽 | Classification Models Overview

---

## 課程目標

本單元將深入介紹分類模型 (Classification Models) 的理論基礎與實務應用，專注於 scikit-learn 模組提供的各種分類方法。學生將學習：

- 理解分類問題的本質與數學原理
- 掌握從回歸到分類的轉換邏輯
- 學習使用 sklearn 建立、訓練與評估分類模型
- 了解分類模型在化工領域的實際應用案例
- 掌握分類模型的評估指標與選擇策略

---

## 1. 分類模型基礎理論

### 1.1 什麼是分類問題？

分類 (Classification) 是監督式學習中的核心任務之一，目標是根據特徵變數預測**離散的類別標籤**。與回歸預測連續數值不同，分類預測的是樣本屬於哪一個類別。

#### 1.1.1 分類問題的類型

**二元分類 (Binary Classification)**：
- 目標變數只有兩個類別（正類/負類，0/1）
- 範例：良品/不良品、安全/危險、反應成功/失敗

**多元分類 (Multi-class Classification)**：
- 目標變數有三個或以上的類別
- 範例：產品等級（A/B/C/D）、故障類型識別

**多標籤分類 (Multi-label Classification)**：
- 一個樣本可同時屬於多個類別
- 範例：化學品危害分類（可燃、腐蝕、毒性等）

### 1.2 從回歸到分類：為什麼回歸模型也可以做分類？

許多分類模型實際上是回歸模型的延伸，其核心思想是：

1. **先計算連續分數並轉換為機率**：先透過線性組合或回歸模型計算連續分數，再經由激活函數轉換為樣本屬於某類別的機率值（0 到 1 之間）
2. **再進行決策**：根據機率值與閾值比較，決定最終類別

數學上，分類可以視為：

$$
P(y=1|\mathbf{x}) = f(\mathbf{x})
$$

其中 $f(\mathbf{x})$ 是將特徵 $\mathbf{x}$ 映射到 $[0, 1]$ 區間的函數。

**關鍵轉換：激活函數 (Activation Function)**

為了將連續回歸輸出轉換為機率，需要使用激活函數：

- **Sigmoid 函數** (邏輯函數)：

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

將 $(-\infty, +\infty)$ 映射到 $(0, 1)$ ，適用於二元分類。

- **Softmax 函數**：

$$
\mathrm{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}, \quad i = 1, 2, \ldots, K
$$

將 $K$ 個類別的連續分數轉換為總和為 1 的機率分佈（ $\sum_{i=1}^{K} \mathrm{softmax}(z_i) = 1$ ），適用於多元分類。

### 1.3 分類模型的優點

分類模型在化工領域具有以下優勢：

1. **決策明確**：直接給出類別判斷，便於執行操作
2. **風險管理**：可設定不同閾值平衡誤判成本
3. **異常檢測**：識別製程異常、產品不良等問題
4. **品質控制**：自動化分級與檢驗流程

### 1.4 分類模型的基本假設

與回歸模型類似，分類模型也有一些基本要求：

1. **特徵相關性**：特徵與目標類別存在關聯
2. **類別可分性**：不同類別在特徵空間中具有一定的區隔度
3. **訓練資料充足**：每個類別都有足夠的樣本數
4. **類別平衡性**：各類別樣本數量不宜差異過大（若不平衡需特殊處理）

### 1.5 分類 vs. 分群：監督式 vs. 非監督式學習的釐清

學生常見的混淆：「分類 (Classification) 和分群 (Clustering) 聽起來很像，而且老師說這兩種方法都可以做故障檢測，它們到底有什麼差別？」

本節特別釐清這兩個概念的本質差異。

#### 1.5.1 核心差異

| 比較項目 | 分類 (Classification) | 分群 (Clustering) |
|---------|----------------------|-----------------|
| **學習類型** | 監督式學習 (Supervised) | 非監督式學習 (Unsupervised) |
| **是否需要標籤** | ✅ **需要**：每筆訓練資料必須有已知類別標籤 | ❌ **不需要**：資料完全沒有標籤 |
| **學習目標** | 學習已知類別的決策邊界 | 自動發現資料中的自然分組結構 |
| **輸出結果** | 預測新樣本屬於**哪個已知類別** | 將資料劃分為若干**群組編號**（無意義的 0、1、2…） |
| **典型演算法** | 邏輯迴歸、SVC、決策樹、Gradient Boosting | K-Means、DBSCAN、階層式分群 |
| **評估方式** | 對照真實標籤計算準確率、F1 等 | 輪廓係數 (Silhouette Score)、Davies-Bouldin 指數 |

> **一句話記憶**：分類是「老師改作業」（有答案可對照），分群是「自己整理書桌」（自行歸納相似的物品）。

#### 1.5.2 為什麼兩者都能應用於故障檢測？

雖然本質不同，但兩者能從**不同角度**解決故障檢測問題，關鍵在於**是否擁有歷史標籤資料**：

**情境 A：擁有大量已標記的歷史故障記錄 → 使用分類**

工廠已有多年的製程數據，且每筆數據都標記了「正常」或「故障類型」。此時可以訓練分類模型，直接學習正常與各種故障模式之間的決策邊界。

```python
# 監督式：分類用於故障診斷
from sklearn.ensemble import GradientBoostingClassifier

# y_train 包含標籤：0=正常, 1=軸承故障, 2=齒輪故障
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# 預測新量測數據屬於哪種故障類型
fault_type = model.predict(X_new)
```

**情境 B：缺乏故障標籤（故障本來就罕見）→ 使用分群進行異常檢測**

新設備剛上線，只有大量「正常運行」數據，幾乎沒有故障範例可供標記。此時先對正常數據進行分群，建立「正常行為的輪廓」，當新樣本落在所有群組之外（距離所有群心都很遠）時，即判定為異常。

```python
# 非監督式：分群用於異常檢測
from sklearn.cluster import KMeans
import numpy as np

# 只用正常運行資料訓練（實務上因 KMeans 基於歐氏距離，建議先進行特徵標準化）
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_normal)

# 計算新樣本到最近群心的距離
distances = kmeans.transform(X_new).min(axis=1)

# 距離超過閾值 → 異常
threshold = np.percentile(kmeans.transform(X_normal).min(axis=1), 99)
is_anomaly = distances > threshold
```

#### 1.5.3 兩種方法的選擇策略

```
有已標記的故障歷史資料？
    ├─ 是 → 使用「分類」(本單元重點)
    │          → 可直接識別故障類型（輸出：正常/軸承故障/齒輪故障）
    │          → 評估指標：準確率、召回率、F1
    └─ 否 → 使用「分群 / 異常檢測」(非監督式學習)
               → 只能判斷「是否異常」，無法告知具體故障類型
               → 評估指標：輪廓係數、人工驗證
```

**實務上的組合策略**：

1. **第一階段（非監督式）**：用分群先找出異常樣本，讓工程師逐一確認並貼上標籤
2. **第二階段（監督式）**：累積足夠標籤後，訓練分類模型，提升診斷精度與效率

---

## 2. sklearn 中的分類模型方法

scikit-learn 提供了多種分類模型，從線性到非線性、從簡單到複雜，適用於不同的應用場景。

### 2.1 邏輯迴歸 (Logistic Regression)

**模型**：`sklearn.linear_model.LogisticRegression`

**核心概念**：
- 雖然名稱為「回歸」，實際上是**分類模型**
- 使用 Sigmoid 函數將線性組合轉換為機率
- 適用於線性可分或近似線性可分的問題

**數學原理**：

對於二元分類，邏輯迴歸預測正類的機率為：

$$
P(y=1|\mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}
$$

訓練目標是最小化**對數損失 (Log Loss / Binary Cross-Entropy)**：

$$
L(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \ln(\hat{p}_i) + (1-y_i) \ln(1-\hat{p}_i) \right]
$$

其中 $m$ 為樣本總數， $\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i)$ 為模型預測第 $i$ 筆樣本屬於正類的機率（實作上 `sklearn` 預設會額外加入正則化懲罰項以避免過擬合）。

**主要參數**：
- `penalty`: 正則化類型 (`'l1'`, `'l2'`, `'elasticnet'`, `None`，須與 `solver` 相容)
- `C`: 正則化強度的倒數（越小正則化越強）
- `solver`: 優化演算法 (`'lbfgs'`, `'liblinear'`, `'newton-cg'`, `'sag'`, `'saga'`)
- `max_iter`: 最佳化迭代次數上限（預設 100，若未收斂可調大）
- `class_weight`: 類別權重 (`'balanced'` 或自訂字典)
- *註*：舊版中的 `multi_class` 參數自 scikit-learn 1.5 起已棄用；新版對多元分類預設自動採用 Multinomial（交叉熵）策略，若需 One-vs-Rest 策略建議搭配 `OneVsRestClassifier(LogisticRegression())`。

**適用場景**：
- 二元或多元分類問題
- 需要機率輸出
- 特徵與對數勝算 (log-odds) 呈線性關係
- 需要模型可解釋性

### 2.2 支持向量分類 (Support Vector Classification, SVC)

**模型**：`sklearn.svm.SVC`

**核心概念**：
- 尋找最佳**決策邊界 (Decision Boundary)** 使類別間隔最大化
- 透過**核函數 (Kernel Function)** 處理非線性問題
- 只依賴**支持向量 (Support Vectors)** 進行決策

**數學原理**：

在二元 SVC 推導中，類別標籤記為 $y_i \in \{-1, +1\}$ 。在線性可分的**硬間隔 (Hard Margin)** 情況下，目標是找到最大間隔超平面：

$$
\max_{\mathbf{w}, b} \frac{2}{\|\mathbf{w}\|} \quad \text{subject to} \quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1
$$

實務資料通常存在重疊或雜訊，因此 `SVC` 採用**軟間隔 (Soft Margin)**，引入鬆弛變數 $\xi_i \geq 0$ 與懲罰參數 $C$ ，求解以下最佳化問題：

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{m} \xi_i \quad \text{subject to} \quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0
$$

對於非線性問題，透過核函數隱式映射到高維特徵空間：

$$
K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)
$$

**主要參數**：
- `C`: 懲罰參數（控制對誤分類與間隔違規的容忍度；越大越嚴格）
- `kernel`: 核函數類型 (`'linear'`, `'poly'`, `'rbf'`, `'sigmoid'`)
- `gamma`: RBF、poly、sigmoid 核的係數 (`'scale'`, `'auto'` 或數值)
- `degree`: 多項式核的次數
- `probability`: 是否啟用機率估計（預設 `False`；設為 `True` 才可呼叫 `predict_proba()`，會增加訓練計算時間）
- `class_weight`: 類別權重 (`'balanced'` 或自訂字典)

**適用場景**：
- 高維度特徵空間
- 樣本數量小到中等（大數據集計算成本高）
- 需要處理非線性邊界
- 對異常值有一定容忍度

### 2.3 決策樹分類 (Decision Tree Classifier)

**模型**：`sklearn.tree.DecisionTreeClassifier`

**核心概念**：
- 透過樹狀結構進行分層決策
- 每個節點根據特徵進行分割
- 葉節點代表最終類別

**分割準則**：

**基尼不純度 (Gini Impurity)**：

$$
\mathrm{Gini} = 1 - \sum_{i=1}^{K} p_i^2
$$

**資訊熵 (Entropy)**：

$$
\mathrm{Entropy} = -\sum_{i=1}^{K} p_i \log_2(p_i)
$$

其中 $p_i$ 是節點中類別 $i$ 的樣本比例。

**主要參數**：
- `criterion`: 分割準則 (`'gini'`, `'entropy'`, `'log_loss'`)
- `max_depth`: 樹的最大深度
- `min_samples_split`: 分割節點所需的最小樣本數
- `min_samples_leaf`: 葉節點所需的最小樣本數
- `max_features`: 尋找最佳分割時考慮的最大特徵數
- `class_weight`: 類別權重

**適用場景**：
- 需要模型可解釋性（視覺化決策路徑）
- 特徵包含經數值編碼後的混合型變數（註：sklearn 的 CART 實作不原生接受字串型類別特徵，仍須先編碼）
- 資料有非線性關係
- 不需要特徵標準化

### 2.4 梯度提升分類 (Gradient Boosting Classifier)

**模型**：`sklearn.ensemble.GradientBoostingClassifier`

**核心概念**：
- **Boosting 策略**：依序建立決策樹，每棵樹修正前一棵的誤差
- **梯度下降**：沿著損失函數的負梯度方向更新模型
- **加性模型**：最終預測是所有樹的加權和

**數學原理**：

模型以加性形式依序建構對數勝算（log-odds）函數：

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, h_m(\mathbf{x})
$$

其中 $h_m(\mathbf{x})$ 是第 $m$ 棵擬合損失函數負梯度的決策樹（已包含各葉節點最佳輸出值）， $\eta$ 是學習率（`learning_rate`）。累積 $M$ 棵樹後，再透過 Sigmoid（二元分類）或 Softmax（多元分類）將 $F_M(\mathbf{x})$ 轉換為類別機率。

**主要參數**：
- `n_estimators`: 提升迭代次數（樹的數量）
- `learning_rate`: 學習率（縮減每棵樹的貢獻）
- `max_depth`: 每棵樹的最大深度（預設 3，通常較淺如 3–5）
- `min_samples_split`: 分割節點所需的最小樣本數
- `min_samples_leaf`: 葉節點所需的最小樣本數
- `subsample`: 訓練每棵樹的樣本子集比例（小於 1.0 時為隨機梯度提升）
- `loss`: 損失函數 (`'log_loss'`, `'exponential'`；其中 `'exponential'` 僅支援二元分類)
- *註*：`GradientBoostingClassifier` 不支援 `class_weight` 參數，處理類別不平衡時應於 `fit()` 傳入 `sample_weight`。

**適用場景**：
- 追求最高預測準確度
- 特徵與目標有複雜非線性關係
- 需要特徵重要性分析
- 有足夠的計算資源和時間

**注意事項**：
- 訓練時間較長（序列訓練無法跨樹平行化）
- 容易過擬合（需謹慎調參，可搭配早停 `n_iter_no_change`）
- 對標籤雜訊與極端異常值較敏感

### 2.5 高斯樸素貝氏分類器 (Gaussian Naive Bayes)

**模型**：`sklearn.naive_bayes.GaussianNB`

**核心概念**：
- 基於**貝氏定理 (Bayes' Theorem)**
- 假設特徵之間**條件獨立**（Naive 假設）
- 假設連續特徵在各類別下服從**高斯分佈**

**數學原理**：

貝氏定理：

$$
P(y|\mathbf{x}) = \frac{P(\mathbf{x}|y) P(y)}{P(\mathbf{x})}
$$

在條件獨立性假設下（設共有 $n$ 個特徵）：

$$
P(\mathbf{x}|y) = \prod_{i=1}^{n} P(x_i|y)
$$

對於高斯分佈假設：

$$
P(x_i|y) = \frac{1}{\sqrt{2\pi\sigma_{y,i}^2}} \exp\left(-\frac{(x_i - \mu_{y,i})^2}{2\sigma_{y,i}^2}\right)
$$

其中 $\mu_{y,i}$ 與 $\sigma_{y,i}^2$ 分別為類別 $y$ 中第 $i$ 個特徵的樣本平均值與變異數。

**主要參數**：
- `priors`: 各類別的先驗機率
- `var_smoothing`: 為數值穩定性加入的變異數平滑項

**適用場景**：
- 訓練資料較少
- 需要極快速訓練和即時預測（基線模型）
- 連續型數值特徵且彼此相對獨立（如感測器量測值、物化性質）
- 多元分類問題
- *註*：若為文字分類、垃圾郵件過濾等離散詞頻／二元計數特徵，則應選用 `MultinomialNB` 或 `BernoulliNB`。

**優點**：
- 訓練和預測速度極快
- 參數少，不易過擬合
- 可直接輸出各類別的機率估計，提供分類信心度

**限制**：
- 特徵獨立假設在實務中常不成立（高度相關特徵會使機率估計過於極端）
- 特徵服從高斯分佈的假設可能不符實際

### 2.6 模型比較總結

| 模型 | 線性/非線性 | 可解釋性 | 訓練速度 | 預測速度 | 適合資料量 | 特徵要求 |
|------|-------------|----------|----------|----------|------------|----------|
| Logistic Regression | 線性 | 高 | 快 | 快 | 中到大 | 需標準化 |
| SVC | 線性 / 非線性（視核函數） | 低 | 慢 | 中 | 小到中 | 需標準化 |
| Decision Tree | 非線性 | 高 | 快 | 快 | 中 | 無需縮放 |
| Gradient Boosting | 非線性 | 低至中（具特徵重要性） | 慢 | 中 | 中到大 | 無需縮放 |
| Gaussian Naive Bayes | 非線性（二次邊界） | 高 | 極快 | 極快 | 小到大 | 假設條件獨立與高斯分佈 |

---

## 3. 資料前處理技術

分類模型的資料前處理與回歸模型類似，但有一些分類特有的考量。

### 3.1 特徵縮放

**標準化 (Standardization)**：

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**何時需要**：
- 邏輯迴歸、SVC：強烈建議
- 決策樹系列：不需要
- 高斯樸素貝氏分類器：通常不需要（特徵縮放不改變單變數高斯密度相對比例，但在特徵尺度差異極大時有助於 `var_smoothing` 之數值穩定性）

### 3.2 類別變數編碼

**獨熱編碼 (One-Hot Encoding)**：

```python
from sklearn.preprocessing import OneHotEncoder

# drop='first' 可避免線性模型的共線性問題；樹狀模型可省略 drop
encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
X_train_encoded = encoder.fit_transform(X_train_categorical)
X_test_encoded = encoder.transform(X_test_categorical)
```

**標籤編碼 (Label Encoding)**：

```python
from sklearn.preprocessing import LabelEncoder

# 僅建議用於目標變數 y（不宜用於無序類別特徵 X，以免引入虛假大小順序）
le = LabelEncoder()
y_encoded = le.fit_transform(y)
```

### 3.3 處理類別不平衡問題

類別不平衡是分類問題中的常見挑戰，當某個類別樣本數遠少於其他類別時，模型容易偏向多數類。

#### 3.3.1 類別權重調整

**在模型中設置 `class_weight`**：

```python
from sklearn.linear_model import LogisticRegression

# 自動平衡
model = LogisticRegression(class_weight='balanced')

# 或手動設定
model = LogisticRegression(class_weight={0: 1, 1: 10})
```

> **注意**：`GradientBoostingClassifier` 與 `GaussianNB` 不支援 `class_weight` 參數；若需平衡類別權重，請使用 `sklearn.utils.class_weight.compute_sample_weight('balanced', y_train)` 計算樣本權重後，傳入 `model.fit(X_train, y_train, sample_weight=sample_weights)`。

權重計算方式：

$$
w_i = \frac{n_{\mathrm{samples}}}{n_{\mathrm{classes}} \times n_{\mathrm{samples}, i}}
$$

#### 3.3.2 重採樣技術

> **防範資料洩漏**：重採樣技術（過採樣／欠採樣／組合策略）**僅能應用於訓練集**，絕對不可對驗證集或測試集進行重採樣；若搭配交叉驗證，應使用 `imblearn.pipeline.Pipeline` 將重採樣包在每一折的訓練步驟內。

**過採樣 (Oversampling)**：增加少數類樣本

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

**欠採樣 (Undersampling)**：減少多數類樣本

```python
from imblearn.under_sampling import RandomUnderSampler

rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
```

**組合策略**：

```python
from imblearn.combine import SMOTETomek

smt = SMOTETomek(random_state=42)
X_resampled, y_resampled = smt.fit_resample(X_train, y_train)
```

#### 3.3.3 閾值調整

預測時依誤判成本調整決策閾值（最佳閾值應於**驗證集**決定，而非在測試集上調優；若使用 `SVC` 須先設定 `probability=True`）：

```python
# 預測正類機率
y_proba = model.predict_proba(X_test)[:, 1]

# 自訂閾值（預設為 0.5）
threshold = 0.3
y_pred_adjusted = (y_proba >= threshold).astype(int)
```

### 3.4 Pipeline 整合

將特徵縮放與對尺度敏感的模型（如 `SVC` 或 `LogisticRegression`）封裝進 `Pipeline`，可確保交叉驗證與測試預測時完全避免資料洩漏：

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', SVC(kernel='rbf', probability=True, random_state=42))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

---

## 4. 模型評估方法

分類模型的評估指標與回歸模型完全不同，需要考慮混淆矩陣及衍生指標。

### 4.1 混淆矩陣 (Confusion Matrix)

混淆矩陣是分類評估的基礎，顯示預測與實際的對應關係。

**二元分類混淆矩陣**（依 `scikit-learn` 預設標籤順序 `0 = 負類, 1 = 正類` 排列）：

|  | 預測為負類 (0) | 預測為正類 (1) |
|---|-----------|-----------|
| **實際為負類 (0)** | TN (真陰性) | FP (假陽性) |
| **實際為正類 (1)** | FN (假陰性) | TP (真陽性) |

> **排版對照提醒**：部分統計教材會將正類置於左上角，但 `sklearn.metrics.confusion_matrix` 預設依類別值升序排列（`labels=[0, 1]`），因此左上角為 TN、右下角為 TP。視覺化時務必加上軸刻度標籤（或使用 `ConfusionMatrixDisplay`）以避免誤讀。

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Negative (0)', 'Positive (1)'],
    yticklabels=['Negative (0)', 'Positive (1)']
)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()
```

### 4.2 準確率 (Accuracy)

最直觀的評估指標，表示預測正確的比例。

$$
\mathrm{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

```python
from sklearn.metrics import accuracy_score

acc = accuracy_score(y_test, y_pred)
```

**注意**：在類別不平衡時，準確率可能誤導（多數類偏差）。

### 4.3 精確率 (Precision)

預測為正類的樣本中，實際為正類的比例。

$$
\mathrm{Precision} = \frac{TP}{TP + FP}
$$

```python
from sklearn.metrics import precision_score

precision = precision_score(y_test, y_pred)
```

**意義**：衡量**假陽性**的控制能力。高精確率表示預測為正類時較可靠。

### 4.4 召回率 / 靈敏度 (Recall / Sensitivity)

實際為正類的樣本中，被正確預測的比例。

$$
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

```python
from sklearn.metrics import recall_score

recall = recall_score(y_test, y_pred)
```

**意義**：衡量**假陰性**的控制能力。高召回率表示能找出大部分正類樣本。

### 4.5 F1 分數 (F1-Score)

精確率和召回率的調和平均數。

$$
F1 = 2 \times \frac{\mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}
$$

```python
from sklearn.metrics import f1_score

f1 = f1_score(y_test, y_pred)
```

**意義**：在精確率和召回率之間取得平衡，適合類別不平衡問題。

### 4.6 ROC 曲線與 AUC

**ROC 曲線 (Receiver Operating Characteristic Curve)**：

- X 軸：假陽性率（False Positive Rate, FPR）： $\mathrm{FPR} = \frac{FP}{FP + TN}$
- Y 軸：真陽性率（True Positive Rate, TPR / Recall）： $\mathrm{TPR} = \frac{TP}{TP + FN}$

**AUC (Area Under Curve)**：ROC 曲線下方的面積
- AUC = 1：完美分類器
- AUC = 0.5：隨機猜測
- AUC > 0.8：通常認為是良好的模型

> **進階提醒（Precision-Recall 曲線）**：當正負類別**極度不平衡**（例如少數類低於 5%）時，ROC-AUC 可能因大量的 TN 而顯得過於樂觀；此時建議同時搭配 **PR 曲線 (Precision-Recall Curve)** 與 **Average Precision (PR-AUC)** 評估模型在少數類上的鑑別力。

```python
from sklearn.metrics import roc_curve, roc_auc_score, auc

# 計算 ROC 曲線
y_proba = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

# 計算 AUC
roc_auc = auc(fpr, tpr)
# 或直接使用
roc_auc = roc_auc_score(y_test, y_proba)

# 繪製 ROC 曲線
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()
```

### 4.7 分類報告 (Classification Report)

綜合顯示主要評估指標：

```python
from sklearn.metrics import classification_report

report = classification_report(y_test, y_pred)
print(report)
```

輸出範例：
```
              precision    recall  f1-score   support

           0       0.88      0.92      0.90       100
           1       0.91      0.86      0.88        90

    accuracy                           0.89       190
   macro avg       0.89      0.89      0.89       190
weighted avg       0.89      0.89      0.89       190
```

### 4.8 多元分類評估

對於多元分類，可採用不同的平均策略：

- **macro average**：每個類別同等重要，計算各類別指標的算術平均（重視少數類表現）
- **weighted average**：依各類別樣本數加權平均
- **micro average**：將所有類別的 TP、FP、FN 合併計算（在單標籤多元分類中，micro-Precision = micro-Recall = micro-F1 = Accuracy）

```python
# 多元分類的 F1 分數
f1_macro = f1_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')
f1_micro = f1_score(y_test, y_pred, average='micro')
```

---

## 5. 交叉驗證與超參數調整

### 5.1 K-折交叉驗證 (K-Fold Cross-Validation)

在 `scikit-learn` 中，對分類器使用 `cross_val_score(..., cv=5)` 時，預設即採用不洗牌的分層 5 折交叉驗證；若資料已預先切分訓練與測試集，應僅在訓練集 `(X_train, y_train)` 內進行交叉驗證與調參：

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
print(f'Cross-validation scores: {scores}')
print(f'Mean accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})')
```

**分層 K-折交叉驗證 (Stratified K-Fold)**：

顯式建立 `StratifiedKFold` 並設定 `shuffle=True`，可同時隨機打亂資料（避免原始排序偏差）並保持每折中各類別的比例與原始資料集相同，特別適合類別不平衡問題。

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1')
```

### 5.2 網格搜索 (Grid Search)

窮舉式搜索最佳超參數組合。

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier

param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f'Best parameters: {grid_search.best_params_}')
print(f'Best F1 score: {grid_search.best_score_:.3f}')

# 使用最佳模型
best_model = grid_search.best_estimator_
```

### 5.3 隨機搜索 (Randomized Search)

隨機採樣參數組合，比網格搜索更有效率。

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_distributions = {
    'n_estimators': randint(50, 300),        # 整數區間 [50, 300)
    'learning_rate': uniform(0.01, 0.3),     # 連續區間 [0.01, 0.31]（uniform(loc, scale)）
    'max_depth': randint(3, 10),             # 整數區間 [3, 10)
    'min_samples_split': randint(2, 20),     # 整數區間 [2, 20)
    'subsample': uniform(0.6, 0.4)           # 連續區間 [0.6, 1.0]
}

random_search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_distributions,
    n_iter=50,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)
```

### 5.4 評估指標選擇

針對不同問題選擇合適的評估指標：

| 問題類型 | 推薦指標 | 原因 |
|---------|---------|------|
| 類別平衡 | Accuracy | 直觀且有效 |
| 類別不平衡 | F1-score, ROC-AUC, PR-AUC | 避免多數類偏差 |
| 重視假陽性控制 | Precision | 如：垃圾郵件過濾 |
| 重視假陰性控制 | Recall | 如：疾病檢測、安全監控 |
| 需要機率輸出 | Log Loss, AUC | 評估機率預測品質 |

```python
# 使用多個評估指標
from sklearn.model_selection import cross_validate

scoring = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1',
    'roc_auc': 'roc_auc'
}

scores = cross_validate(model, X_train, y_train, cv=5, scoring=scoring)

for metric, values in scores.items():
    if metric.startswith('test_'):
        print(f'{metric[5:]}: {values.mean():.3f} (+/- {values.std():.3f})')
```

---

## 6. 化工領域應用案例

分類模型在化學工程領域有廣泛的應用，以下列舉幾個典型案例：

### 6.1 製程異常檢測

**問題描述**：
根據製程參數（溫度、壓力、流量等）即時判斷設備運行狀態是否正常。

**應用模型**：
- **梯度提升分類器**：可捕捉參數間複雜的非線性關係，處理多個感測器資料
- **決策樹分類器**：提供可解釋的決策規則

**特徵範例**：
- 操作溫度、壓力、流量
- 統計特徵（移動平均、標準差）
- 時序特徵（變化率、趨勢）

**目標變數**：
- 正常運行 vs. 異常狀態
- 或細分為：正常 / 輕微異常 / 嚴重異常

**評估重點**：
- 高召回率（避免漏檢異常）
- 可接受的假陽性率（避免過多誤報）

### 6.2 產品品質分級

**問題描述**：
根據生產參數和檢測數據，將產品分為不同品質等級（A/B/C 級或合格/不合格）。

**應用模型**：
- **邏輯迴歸**：簡單問題，需要可解釋性
- **支持向量分類**：處理中等規模、高維度數據
- **決策樹**：視覺化決策規則，便於製程優化

**特徵範例**：
- 原料性質
- 操作條件（溫度、時間、催化劑用量）
- 產品物理/化學性質

**目標變數**：
- 二元分類：合格/不合格
- 多元分類：A級/B級/C級/不合格

**評估重點**：
- 準確率與混淆矩陣（了解誤判類型）
- 精確率（避免錯誤分級）

### 6.3 化學反應成功預測

**問題描述**：
預測在給定條件下，化學反應是否能成功進行或達到預期轉化率。

**應用模型**：
- **梯度提升**：追求最高預測準確度，處理複雜的非線性關係
- **支持向量分類**：處理中等規模數據的非線性問題
- **貝氏分類器**：資料量少時的快速建模

**特徵範例**：
- 反應物濃度、比例
- 反應溫度、壓力、時間
- 催化劑類型和用量
- 溶劑性質

**目標變數**：
- 反應成功/失敗
- 轉化率等級（高/中/低）

**評估重點**：
- F1-score（平衡成功和失敗類別的預測）
- ROC-AUC（評估整體分類能力）

### 6.4 設備故障診斷

**問題描述**：
根據設備運行數據和振動/聲音訊號，診斷設備故障類型。

**應用模型**：
- **支持向量分類**：處理高維特徵（如頻譜分析結果）
- **梯度提升分類**：多感測器融合，特徵重要性分析
- **決策樹**：簡單故障樹診斷邏輯

**特徵範例**：
- 振動訊號頻譜特徵
- 溫度、壓力異常指標
- 運轉時間、負載情況
- 歷史維護記錄

**目標變數**：
- 正常/軸承故障/齒輪故障/不平衡等

**評估重點**：
- 多元分類的混淆矩陣
- 各故障類型的召回率（避免漏診）

### 6.5 安全風險等級評估

**問題描述**：
評估化學品處理或製程操作的安全風險等級。

**應用模型**：
- **邏輯迴歸**：可解釋性強，符合法規要求
- **決策樹**：視覺化風險決策路徑
- **梯度提升分類**：綜合多因素的風險評估

**特徵範例**：
- 化學品性質（毒性、易燃性、反應性）
- 操作條件（溫度、壓力、濃度）
- 安全措施（防護設備、監控系統）
- 環境因素（通風、溫度、濕度）

**目標變數**：
- 低風險/中風險/高風險
- 安全/需警戒/危險

**評估重點**：
- 高召回率（不能漏判高風險情況）
- Macro F1-score 或成本敏感的 $F_\beta$ 分數（ $\beta > 1$ ；因高風險事件通常為少數類，依樣本數加權的 weighted F1 反而會稀釋其重要性）

### 6.6 實際應用考量

在化工領域應用分類模型時，需要特別注意：

1. **安全性優先**：寧可誤報也不能漏檢危險情況
2. **可解釋性**：模型決策需要能向工程師和管理層解釋
3. **即時性**：某些應用需要快速預測（如異常檢測）
4. **穩健性**：模型需對感測器雜訊和異常值有容忍度
5. **持續更新**：隨著製程變化，模型需要定期重新訓練

---

## 7. 實用技巧與最佳實踐

### 7.1 模型選擇策略

**初步建模階段**：
1. 從簡單模型開始（邏輯迴歸、決策樹）
2. 建立基準線 (Baseline) 性能
3. 理解資料特性與問題複雜度

**模型改進階段**：
1. 嘗試集成學習模型（梯度提升）或核方法（支持向量機）
2. 進行超參數調整
3. 處理類別不平衡問題

**最終選擇考量**：
- 預測性能
- 訓練和預測時間
- 可解釋性需求
- 維護成本

### 7.2 特徵工程技巧

**領域知識融入**：
```python
# 範例：化工製程特徵（計算比值時須確保分母不為 0）
df['temp_pressure_ratio'] = df['temperature'] / df['pressure']
df['space_velocity'] = df['flow_rate'] / df['reactor_volume']           # 空間速度 (SV = F / V)
df['conversion_efficiency'] = df['product_yield'] / df['reactant_input']
```

**時序特徵**（注意：滾動視窗與差分會在序列開頭產生 `NaN`，後續須進行缺失值處理）：
```python
# 移動平均
df['temp_ma_5'] = df['temperature'].rolling(window=5).mean()

# 變化率
df['temp_change'] = df['temperature'].diff()

# 標準差（波動性）
df['temp_std_10'] = df['temperature'].rolling(window=10).std()
```

**交互特徵**：
```python
from sklearn.preprocessing import PolynomialFeatures

# 建立交互項（於訓練集擬合，再轉換測試集）
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_train_interactions = poly.fit_transform(X_train)
X_test_interactions = poly.transform(X_test)
```

### 7.3 模型診斷與除錯

**學習曲線 (Learning Curve)**：

```python
from sklearn.model_selection import learning_curve
import numpy as np

train_sizes, train_scores, val_scores = learning_curve(
    model, X_train, y_train, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='f1'
)

train_mean = train_scores.mean(axis=1)
val_mean = val_scores.mean(axis=1)

plt.plot(train_sizes, train_mean, label='Training score')
plt.plot(train_sizes, val_mean, label='Validation score')
plt.xlabel('Training Set Size')
plt.ylabel('F1 Score')
plt.legend()
plt.title('Learning Curve')
plt.show()
```

**特徵重要性分析**：

```python
# 樹模型的特徵重要性
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.tight_layout()
plt.show()
```

**錯誤分析**：

```python
# 找出預測錯誤的樣本
errors = X_test[y_test != y_pred]
print(f'Number of errors: {len(errors)}')

# 分析錯誤樣本的特徵分佈
errors_analysis = pd.DataFrame(errors)
print(errors_analysis.describe())
```

### 7.4 模型儲存與部署

**儲存模型**：

```python
import joblib

# 儲存模型
joblib.dump(model, 'classification_model.pkl')

# 儲存 Pipeline（含前處理）
joblib.dump(pipeline, 'classification_pipeline.pkl')

# 載入模型
loaded_model = joblib.load('classification_model.pkl')
```

**模型版本管理**：

```python
import datetime
import json

model_version = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
model_filename = f'model_{model_version}.pkl'
joblib.dump(model, model_filename)

# 儲存模型中繼資料 (Metadata)
metadata = {
    'version': model_version,
    'model_type': type(model).__name__,
    'features': feature_names,
    'performance': {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'auc': float(roc_auc_score(y_test, y_proba))
    }
}

with open(f'metadata_{model_version}.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
```

### 7.5 常見錯誤與解決方案

| 問題 | 可能原因 | 解決方案 |
|------|---------|---------|
| 訓練集準確但測試集差 | 過擬合 | 增加正則化、減少模型複雜度、增加訓練數據 |
| 兩者準確率都低 | 欠擬合 | 增加特徵、使用更複雜模型、調整超參數 |
| 某類別完全預測錯誤 | 類別不平衡 | 使用 `class_weight` 或 `sample_weight`、重採樣、調整閾值 |
| 預測機率不準確 | 模型未校準 | 使用 `CalibratedClassifierCV` |
| 訓練時間過長 | 資料量大或模型複雜 | 使用 SGD 系列、減少特徵、調整 `n_jobs` |

**模型校準**：

```python
from sklearn.calibration import CalibratedClassifierCV

# 校準模型的機率輸出
calibrated_model = CalibratedClassifierCV(model, method='sigmoid', cv=5)
calibrated_model.fit(X_train, y_train)
```

---

## 8. 分類 vs. 回歸：何時使用哪種方法

### 8.1 選擇依據

| 考量因素 | 分類 | 回歸 |
|---------|------|------|
| **目標變數** | 離散類別標籤 | 連續數值 |
| **預測輸出** | 類別或機率 | 具體數值 |
| **評估指標** | 準確率、F1、AUC | MSE、RMSE、R² |
| **應用範例** | 良品/不良品判定 | 產量預測 |
| **決策邊界** | 明確的類別分界 | 連續的函數關係 |

### 8.2 可以轉換的情況

**回歸轉分類**：
- 將連續目標變數離散化（如：溫度 → 低/中/高溫）
- 適用於只需要類別判斷的場景

```python
# 範例：將連續溫度轉為類別（若可能有超出範圍之極端值，可用 -np.inf 與 np.inf 作為端點）
df['temp_category'] = pd.cut(df['temperature'],
                               bins=[0, 50, 100, 150],
                               labels=['Low', 'Medium', 'High'])
```

**分類轉回歸**：
- 使用機率輸出作為連續預測值
- 適用於需要信心度量化的場景

```python
# 使用預測機率作為"風險分數"
risk_score = model.predict_proba(X)[:, 1]
```

### 8.3 實務建議

- 若業務需求是**做決策**（如：是否停機檢修），使用**分類**
- 若業務需求是**預測數值**（如：預測產量），使用**回歸**
- 若兩者皆可，考慮**評估指標的可解釋性**和**模型選擇的靈活性**

---

## 9. 課前準備

在開始本單元之前，請確保您已經：

1. ✅ 完成 Unit10 (線性模型回歸) 和 Unit11 (非線性模型回歸)
2. ✅ 理解基本統計概念：機率、條件機率、貝氏定理
3. ✅ 熟悉 sklearn 基本操作流程
4. ✅ 安裝必要套件：
   ```bash
   pip install numpy pandas scipy matplotlib seaborn scikit-learn imbalanced-learn joblib
   ```
5. ✅ 準備 Jupyter Notebook 或 Python IDE 環境

---

## 10. 本單元學習路徑

完成本總覽後，您將依序學習以下主題與實際應用案例：

1. **Unit12_Logistic_Regression**：邏輯迴歸的詳細理論與實作
2. **Unit12_Support_Vector_Classification**：SVC 的核函數與應用
3. **Unit12_Decision_Tree_Classifier**：決策樹分類的原理與視覺化
4. **Unit12_Gradient_Boosting_Classifier**：梯度提升的進階技術
5. **Unit12_Gaussian_Naive_Bayes**：高斯樸素貝氏分類器的機率推論
6. **Unit12_Example_WaterQuality**：實際案例 1 — 水質安全分類預測（二元分類、類別不平衡與風險導向評估）
7. **Unit12_Example_Electrical_Fault_detection_and_classification**：實際案例 2 — 電力故障檢測與分類（二元檢測與多元故障分類）
8. **Unit12_Classification_Models_Homework**：綜合練習與模型比較

每個子主題都包含詳細的數學推導、程式碼實作和化工領域的應用案例，請按順序學習以獲得最佳效果。

---

## 11. 進階主題預覽

本單元之後，您還可以深入學習：

1. **集成學習進階**：
   - Stacking (堆疊)
   - Voting Classifiers (投票分類器)
   - XGBoost, LightGBM (進階梯度提升)

2. **深度學習分類**：
   - 多層感知器 (MLP Classifier)
   - 卷積神經網路 (CNN) 用於影像分類
   - 序列模型用於時序分類

3. **不平衡學習**：
   - 進階重採樣技術 (ADASYN, Borderline-SMOTE)
   - 成本敏感學習 (Cost-sensitive Learning)
   - 異常檢測 (Anomaly Detection)

4. **多標籤與多輸出分類**：
   - Binary Relevance
   - Classifier Chains
   - Label Powerset

---

## 12. 總結

本單元介紹了分類模型的核心概念：

- **分類問題**是預測離散類別標籤，與回歸預測連續數值不同
- **從回歸到分類**的關鍵是使用激活函數將輸出轉換為機率
- **sklearn 提供多種分類模型**，從邏輯迴歸到集成學習，各有優缺點
- **評估指標**包括準確率、精確率、召回率、F1、AUC 等，需根據問題選擇
- **類別不平衡**是常見挑戰，可透過權重調整、重採樣、閾值調整解決
- **化工應用**涵蓋異常檢測、品質分級、故障診斷、安全評估等領域

掌握分類模型後，您將能夠解決化工領域中的各種決策問題，從製程監控到產品品質控制，大幅提升生產效率與安全性。

接下來的各子單元將深入探討每種分類模型的細節與實作，請繼續學習！

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Classification Models Overview 分類模型總覽
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---

