# Unit14 模型評估與選擇 | Model Evaluation and Selection

**逢甲大學 化學工程學系**  
**課程名稱**: AI在化工上之應用 (ChemE 3590)  
**授課教師**: 莊曜禎 助理教授

---

## 📚 課程大綱 (Table of Contents)

1. [單元簡介](#1-單元簡介)
2. [模型評估的重要性](#2-模型評估的重要性)
3. [回歸模型評估指標](#3-回歸模型評估指標)
4. [分類模型評估指標](#4-分類模型評估指標)
5. [交叉驗證進階技巧](#5-交叉驗證進階技巧)
6. [偏差-方差權衡](#6-偏差-方差權衡)
7. [學習曲線與驗證曲線](#7-學習曲線與驗證曲線)
8. [模型比較的統計檢定](#8-模型比較的統計檢定)
9. [多目標模型選擇](#9-多目標模型選擇)
10. [模型可解釋性基礎與實戰演練](#10-模型可解釋性基礎與實戰演練)
11. [程式實作一：多模型全面評估、診斷與統計檢定](#11-程式實作一多模型全面評估診斷與統計檢定)
12. [程式實作二：端到端模型選擇 Pipeline 與部署](#12-程式實作二端到端模型選擇-pipeline-與部署)
13. [總結與最佳實踐](#13-總結與最佳實踐)

---

## 1. 單元簡介

### 1.1 學習目標

在前面的 Unit10-13 中，我們學習了各種監督式學習模型，包括：
- **Unit10**: 線性模型 (Linear Regression, Ridge, Lasso, ElasticNet, SGD)
- **Unit11**: 非線性模型 (Polynomial, Decision Tree, Gradient Boosting, SVM, GPR)
- **Unit12**: 分類模型 (Logistic Regression, SVC, Decision Tree, Gradient Boosting, Naive Bayes)
- **Unit13**: 集成學習 (Stacking, Random Forest, XGBoost, LightGBM, CatBoost)

本單元 (Unit14) 將教導學生如何**系統性地評估和選擇最適合的模型**，這是機器學習建模流程中最關鍵的一環。

**核心學習目標**：
1. 理解各種模型評估指標的含義、適用場景與限制
2. 掌握交叉驗證的進階技巧，確保模型泛化能力
3. 診斷模型的過擬合與欠擬合問題
4. 學會使用統計方法比較不同模型的性能
5. 在多重考量下 (準確度、成本、可解釋性) 做出最佳模型選擇

### 1.2 為什麼模型評估如此重要？

> **"In God we trust, all others bring data."** — W. Edwards Deming

在工業實務中，選錯模型可能導致：
- ❌ **安全風險**: 故障預測模型失準，導致設備事故
- ❌ **經濟損失**: 產量預測偏差，造成原料浪費或產能不足
- ❌ **法規問題**: 排放預測不準確，違反環保法規
- ❌ **資源浪費**: 過度複雜的模型增加計算成本和維護難度

因此，我們需要：
- ✅ **客觀的評估標準**: 不能僅憑 "感覺" 選擇模型
- ✅ **系統性的比較方法**: 公平比較不同模型的優劣
- ✅ **全面的性能考量**: 不只看準確度，還要考慮成本、穩健性、可解釋性

### 1.3 化工領域的特殊考量

化工程序建模有其獨特性：

| 考量面向 | 化工特點 | 對模型選擇的影響 |
|---------|---------|-----------------|
| **安全性** | 涉及高溫、高壓、有毒物質 | 需要高可靠性模型，誤判代價極高 |
| **可解釋性** | 工程師需理解模型邏輯 | 黑箱模型需額外解釋工具 |
| **即時性** | 線上控制需即時回應 | 模型計算速度很重要 |
| **小樣本** | 實驗數據取得成本高 | 需要擅長處理小數據的模型 |
| **多目標** | 產率、能耗、品質需平衡 | 單一指標不足以評估模型 |
| **動態變化** | 程序條件隨時間改變 | 模型需具備穩健性 |

### 1.4 本單元架構

```
Unit14 模型評估與選擇
│
├── 第一部分：評估指標
│   ├── 回歸指標 (MAE, MSE, RMSE, R², MAPE)
│   └── 分類指標 (Accuracy, Precision, Recall, F1, ROC-AUC)
│
├── 第二部分：驗證方法
│   ├── 交叉驗證技巧 (K-Fold, Stratified, Time Series, Nested CV)
│   ├── 偏差-方差權衡
│   └── 學習曲線與驗證曲線
│
├── 第三部分：模型比較
│   ├── 統計檢定方法 (t-test, Wilcoxon test)
│   └── 多目標決策框架
│
└── 第四部分：可解釋性與化工實作演練
    ├── 模型可解釋性基礎 (Feature Importance, Permutation Importance, 1D/2D PDP)
    ├── 多模型全面評估、診斷與統計檢定 (11 模型 × 10,000 筆反應器數據)
    └── 端到端模型選擇 Pipeline 與持久化部署 (混合特徵與即時推論)
```

---

## 2. 模型評估的重要性

### 2.1 模型評估 vs 模型訓練

許多初學者容易陷入的迷思：

| 迷思 | 事實 |
|------|------|
| "我的模型在訓練集上 R² = 0.99，很厲害！" | 可能過擬合，測試集表現可能很差 |
| "準確度 95%，應該可以用了吧？" | 不平衡數據下，準確度可能誤導 |
| "這個模型訓練最快，就用它吧！" | 訓練快不代表預測準，需綜合評估 |
| "複雜的模型（如深度學習）一定比簡單模型好" | 小數據下，簡單模型可能更穩健 |

**正確的建模心態**：
```
訓練模型 ≠ 完成建模
評估模型 → 發現問題 → 改進模型 → 再評估 → ... → 部署應用
```

### 2.2 評估指標的選擇原則

選擇評估指標時，需考慮：

#### 2.2.1 業務目標對齊

不同的化工應用，對錯誤的容忍度不同：

**案例 1: 反應器溫度預測**
- 目標：維持穩定操作，避免超溫
- 關注：**最大誤差 (Max Error)**，而非平均誤差
- 原因：即使 99 次預測準確，1 次大誤差就可能導致安全事故

**案例 2: 產品品質分級 (合格/不合格)**
- 目標：減少客訴，寧可誤判合格為不合格
- 關注：**Recall (召回率)**，確保不放過不合格品
- 原因：不合格品流入市場的代價 >> 誤判合格品的代價

**案例 3: 催化劑活性預測**
- 目標：準確估計催化劑性能，優化配方
- 關注：**R² 和 MAPE**，評估整體預測能力
- 原因：需要全面評估預測的準確度和相對誤差

#### 2.2.2 數據特性考量

| 數據特性 | 推薦指標 | 原因 |
|---------|---------|------|
| **不平衡分類** | Precision, Recall, F1, ROC-AUC | Accuracy 會被多數類主導 |
| **異常值多** | MAE, Median Absolute Error | MSE/RMSE 對異常值敏感 |
| **尺度差異大** | MAPE, R² | 絕對誤差 (MAE/RMSE) 無法比較不同尺度問題 |
| **時間序列** | 方向準確度 (Directional Accuracy) | 趨勢預測可能比數值準確性更重要 |
| **多目標問題** | Pareto 前沿分析 | 單一指標無法反映多目標平衡 |

#### 2.2.3 模型可比性

評估多個模型時，需確保：
- ✅ **相同的訓練/測試集劃分**
- ✅ **相同的評估指標**
- ✅ **相同的前處理流程**
- ✅ **多次交叉驗證取平均**

### 2.3 常見的評估陷阱

#### 陷阱 1: 數據洩漏 (Data Leakage)

**錯誤做法**：
```python
# ❌ 在劃分訓練/測試集"之前"進行標準化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 使用全部數據計算均值/標準差
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```

**問題**：測試集的統計資訊洩漏到訓練過程，高估模型性能。

**正確做法**：
```python
# ✅ 先劃分，再只用訓練集進行標準化
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 只用訓練集
X_test_scaled = scaler.transform(X_test)  # 測試集用訓練集的參數
```

#### 陷阱 2: 過度擬合測試集

**問題情境**：
1. 訓練多個模型，在測試集上比較
2. 選出測試集表現最好的模型
3. 基於測試集結果調整超參數
4. 重複步驟 1-3 多次

**後果**：測試集變成 "隱性的訓練集"，模型在真實新數據上表現不佳。

**解決方案**：使用三組數據集
```
訓練集 (Training Set) → 訓練模型參數
驗證集 (Validation Set) → 選擇模型、調整超參數
測試集 (Test Set) → 最終評估，只用一次！
```

或使用 **Nested Cross-Validation** (嵌套交叉驗證)。

#### 陷阱 3: 忽略時間序列的順序性

**化工場景**：預測反應器下一小時的溫度

**錯誤做法**：
```python
# ❌ 隨機劃分訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

**問題**：用 "未來" 的數據預測 "過去"，高估模型性能。

**正確做法**：
```python
# ✅ 按時間順序劃分
split_point = int(0.8 * len(X))
X_train, X_test = X[:split_point], X[split_point:]
y_train, y_test = y[:split_point], y[split_point:]
```

或使用 **Time Series Cross-Validation**。

### 2.4 評估流程的最佳實踐

**標準評估流程 (5 步驟)**：

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score

# 步驟 1: 劃分數據集 (70% 訓練, 15% 驗證, 15% 測試)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

# 步驟 2: 使用 Pipeline 封裝前處理與模型，在訓練集上進行交叉驗證（避免數據洩漏）
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', model)
])
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='r2')
print(f"CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# 步驟 3: 透過內層交叉驗證於訓練集調整超參數
param_grid = {'model__alpha': [0.1, 1.0, 10.0]}
grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='r2')
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# 步驟 4: 在獨立驗證集上進行跨模型比較與多指標檢核
y_val_pred = best_model.predict(X_val)
print(f"Validation MAE: {mean_absolute_error(y_val, y_val_pred):.3f}")
print(f"Validation R²: {r2_score(y_val, y_val_pred):.3f}")

# 步驟 5: 確認最終唯一候選模型後，在測試集上評估（只做一次！）
y_test_pred = best_model.predict(X_test)
print(f"Test R²: {r2_score(y_test, y_test_pred):.3f}")
```

**關鍵原則**：
- 📌 **測試集只用一次**：作為模型最終的無偏估計
- 📌 **驗證集用於調參**：可以多次使用，但要記錄所有嘗試
- 📌 **訓練集用於擬合**：可以用交叉驗證評估穩定性
- 📌 **記錄所有實驗**：避免選擇性報告，確保結果可重現

---

## 3. 回歸模型評估指標

回歸模型用於預測連續數值 (如溫度、壓力、產率)，常見評估指標包括：

### 3.1 平均絕對誤差 (MAE - Mean Absolute Error)

#### 定義

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

其中：
- $y_i$ ：真實值
- $\hat{y}_i$ ：預測值
- $n$ ：樣本數

#### 特性

✅ **優點**：
- 直觀易懂，與目標變數同單位
- 對異常值不敏感 (robust)
- 所有誤差權重相同

❌ **缺點**：
- 無法區分高估和低估
- 不可微分 (在某些梯度最佳化演算法中不適用)

#### 適用場景

- 當**異常值存在**但不應主導評估
- 需要**直觀解釋**誤差大小
- 化工案例：預測反應物濃度，偶爾的測量誤差不應過度影響評估

#### sklearn 實作

```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_true, y_pred)
print(f"MAE: {mae:.3f}")
```

### 3.2 均方誤差 (MSE - Mean Squared Error)

#### 定義

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

#### 特性

✅ **優點**：
- 可微分，適合梯度下降優化
- 數學性質良好
- 放大大誤差的影響

❌ **缺點**：
- 單位是目標變數的平方，不直觀
- 對異常值非常敏感
- 難以跨問題比較

#### 適用場景

- 當**大誤差代價遠高於小誤差**
- 需要**懲罰極端預測偏差**
- 化工案例：反應器溫度控制，大幅偏離可能導致安全問題

#### sklearn 實作

```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_true, y_pred)
print(f"MSE: {mse:.3f}")
```

### 3.3 均方根誤差 (RMSE - Root Mean Squared Error)

#### 定義

$$
\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

#### 特性

✅ **優點**：
- 與目標變數同單位 (比 MSE 更直觀)
- 保留 MSE 對大誤差的敏感性
- 最常用的回歸指標之一

❌ **缺點**：
- 仍對異常值敏感
- 受數據尺度影響

#### 適用場景

- **綜合評估**預測準確度的首選
- 當大誤差需要被重點關注
- 化工案例：產量預測，大幅偏差影響生產計畫

#### sklearn 實作

```python
from sklearn.metrics import mean_squared_error, root_mean_squared_error
import numpy as np

# 方法 1：scikit-learn 1.4+ 推薦寫法
rmse = root_mean_squared_error(y_true, y_pred)
print(f"RMSE: {rmse:.3f}")

# 方法 2：跨版本相容寫法（避免舊版 squared=False 在 1.6+ 移除）
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
print(f"RMSE: {rmse:.3f}")
```

### 3.4 決定係數 (R² - Coefficient of Determination)

#### 定義

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}
$$

其中：
- $\text{SS}_{\text{res}}$ ：殘差平方和 (Residual Sum of Squares)
- $\text{SS}_{\text{tot}}$ ：總平方和 (Total Sum of Squares)
- $\bar{y}$ ：真實值的平均

#### 特性

✅ **優點**：
- **無單位**，範圍 $(-\infty, 1]$ 
- $R^2 = 1$ ：完美預測
- $R^2 = 0$ ：模型與平均值預測相同
- $R^2 < 0$ ：模型比平均值還差
- 可跨問題比較

❌ **缺點**：
- 在線性回歸訓練集上添加更多特徵會導致 $R^2$ 單調增加 (過度擬合風險)
- 不能單獨判斷線性相關性，且於測試集上可能出現負值（表示預測劣於均值基準）；調整後 $R^2$ 的自由度公式 $n - p - 1$ 亦僅嚴格適用於線性模型
- 訓練集上的 $R^2$ 可能過於樂觀

#### 適用場景

- **比較不同模型**在相同數據上的表現
- 評估模型解釋了多少變異
- 化工案例：比較不同催化劑性能預測模型

#### sklearn 實作

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_true, y_pred)
print(f"R²: {r2:.3f}")
```

#### 進階：調整後的 R² (Adjusted R²)

$$
R^2_{\text{adj}} = 1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}
$$

其中：
- $n$ ：樣本數
- $p$ ：特徵數

**目的**：懲罰模型複雜度，防止過度添加無用特徵。

```python
def adjusted_r2(r2, n_samples, n_features):
    return 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)

adj_r2 = adjusted_r2(r2, n_samples=100, n_features=5)
```

### 3.5 平均絕對百分比誤差 (MAPE - Mean Absolute Percentage Error)

#### 定義

$$
\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|
$$

#### 特性

✅ **優點**：
- **相對誤差**，易於理解 (如 "誤差 5%")
- 無單位，可跨尺度比較
- 業務部門容易接受

❌ **缺點**：
- 當 $y_i \approx 0$ 時會爆炸
- 對低估的懲罰比高估重
- 不對稱性

#### 適用場景

- 需要**相對誤差**評估
- 目標變數不接近零
- 化工案例：預測產品價格，百分比誤差更有意義

#### sklearn 實作

```python
from sklearn.metrics import mean_absolute_percentage_error
import numpy as np

# 注意：sklearn 回傳值為小數比率，須乘以 100 才為百分比 (%)
# 若樣本中存在 y_true == 0，sklearn 會除以極小值 eps (~2.22e-16) 導致 MAPE 爆炸至 10^13
mask = np.abs(y_true) > 1.0  # 濾除近零分母樣本
safe_mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100
print(f"Safe MAPE: {safe_mape:.2f}%")
```

### 3.6 指標比較與選擇

| 指標 | 單位 | 對異常值敏感度 | 可解釋性 | 適用場景 |
|------|------|--------------|---------|---------|
| **MAE** | 與 $y$ 同 | 低 | ★★★★★ | 存在異常值，需直觀解釋 |
| **MSE** | $y^2$ | 極高 | ★★☆☆☆ | 大誤差代價高，優化目標 |
| **RMSE** | 與 $y$ 同 | 高 | ★★★★☆ | 綜合評估，最常用 |
| **R²** | 無 | 中 | ★★★★☆ | 比較模型，解釋變異 |
| **MAPE** | % | 中 | ★★★★★ | 相對誤差重要，業務溝通 |

### 3.7 化工案例：反應器產率預測

**場景**：預測化學反應產率 (單位：%)，範圍 60-95%

**數據特點**：
- 100 個歷史反應數據
- 目標變數：產率 (Yield)
- 特徵：溫度、壓力、催化劑量、反應時間

**模型比較結果**：

| 模型 | MAE | RMSE | R² | MAPE |
|------|-----|------|----|----|
| Linear Regression | 2.3% | 3.1% | 0.85 | 2.8% |
| Random Forest | 1.8% | 2.5% | 0.91 | 2.2% |
| XGBoost | 1.5% | 2.2% | 0.93 | 1.9% |

**決策考量**：
1. **準確度**：XGBoost 最佳 (MAPE 1.9%)
2. **穩健性**：MAE 顯示 XGBoost 對個別預測也較可靠
3. **解釋性**：Random Forest 特徵重要性更易解讀
4. **計算成本**：Linear Regression 最快，適合即時應用

**最終選擇**：
- 若重視準確度 → **XGBoost**
- 若需要快速推理 → **Linear Regression**
- 若需要解釋性 → **Random Forest** + SHAP 分析

---

## 4. 分類模型評估指標

分類模型用於預測離散類別 (如合格/不合格、故障類型A/B/C)，評估方式與回歸模型完全不同。

### 4.1 混淆矩陣 (Confusion Matrix)

混淆矩陣是所有分類指標的基礎。

#### 二元分類混淆矩陣

|  | 預測為正類 (Positive) | 預測為負類 (Negative) |
|--|---------------------|---------------------|
| **實際為正類** | TP (True Positive) | FN (False Negative) |
| **實際為負類** | FP (False Positive) | TN (True Negative) |

**化工案例**：產品品質檢測 (正類=不合格，負類=合格)

| 情況 | 含義 | 後果 |
|------|------|------|
| **TP** | 正確識別不合格品 | ✅ 避免不良品流出 |
| **TN** | 正確識別合格品 | ✅ 正常出貨 |
| **FP** (Type I Error) | 誤判合格品為不合格 | ⚠️ 浪費良品，增加成本 |
| **FN** (Type II Error) | 誤判不合格品為合格 | ❌ 客訴、召回、品牌損害 |

**重點**：FN 和 FP 的代價通常**不對等**，需根據業務場景決定優先降低哪一個。

#### sklearn 實作

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# 提取各項數值
tn, fp, fn, tp = cm.ravel()
```

### 4.2 準確率 (Accuracy)

#### 定義

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{\text{正確預測數}}{\text{總樣本數}}
$$

#### 特性

✅ **優點**：
- 最直觀的指標
- 計算簡單

❌ **缺點**：
- **不平衡數據下嚴重誤導**
- 無法區分不同類型的錯誤

#### 不平衡數據陷阱

**案例**：反應器故障預測
- 正常運行：9900 筆
- 故障：100 筆

**模型 A** (全部預測為正常)：
- Accuracy = 9900 / 10000 = **99%** ✨
- 但完全無法預測故障！❌

**模型 B** (正確預測 80% 故障)：
- TP=80, FN=20, TN=9800, FP=100
- Accuracy = (80+9800) / 10000 = **98.8%**
- 看似比模型 A 差，但實際有用！

**結論**：不平衡數據時，Accuracy 無意義，需要其他指標。

#### sklearn 實作

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy: {accuracy:.3f}")
```

### 4.3 精確率 (Precision)

#### 定義

$$
\text{Precision} = \frac{TP}{TP + FP} = \frac{\text{正確預測為正類的數量}}{\text{所有預測為正類的數量}}
$$

#### 含義

在所有**模型預測為正類**的樣本中，真正是正類的比例。

**問題**："當模型說這是不合格品時，它有多可信？"

#### 適用場景

- 當 **FP 代價很高**
- 化工案例：
  - **新材料篩選**：誤判為有潛力的材料浪費後續昂貴的實驗
  - **產品召回決策**：誤判觸發召回造成巨大成本

#### sklearn 實作

```python
from sklearn.metrics import precision_score

precision = precision_score(y_true, y_pred)
print(f"Precision: {precision:.3f}")
```

### 4.4 召回率 (Recall / Sensitivity / True Positive Rate)

#### 定義

$$
\text{Recall} = \frac{TP}{TP + FN} = \frac{\text{正確預測為正類的數量}}{\text{實際為正類的數量}}
$$

#### 含義

在所有**實際為正類**的樣本中，模型成功識別的比例。

**問題**："實際的不合格品中，有多少被模型抓出來了？"

#### 適用場景

- 當 **FN 代價很高**
- 化工案例：
  - **設備故障預警**：漏掉故障徵兆可能導致停機或事故
  - **安全事故預測**：寧可誤報也不能漏報
  - **環保排放監測**：漏檢超標排放可能面臨法律責任

#### sklearn 實作

```python
from sklearn.metrics import recall_score

recall = recall_score(y_true, y_pred)
print(f"Recall: {recall:.3f}")
```

### 4.5 F1 分數 (F1-Score)

#### 定義

$$
F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times TP}{2 \times TP + FP + FN}
$$

#### 特性

- Precision 和 Recall 的**調和平均數**
- 平衡兩者的權重
- 當 Precision 或 Recall 任一個很低時，F1 也會很低

#### 適用場景

- 需要**平衡 Precision 和 Recall**
- 不平衡數據的綜合評估
- 化工案例：品質檢測系統，既要減少誤判 (Precision)，又要避免漏檢 (Recall)

#### sklearn 實作

```python
from sklearn.metrics import f1_score

f1 = f1_score(y_true, y_pred)
print(f"F1-Score: {f1:.3f}")
```

#### 進階：F-beta 分數

$$
F_\beta = (1 + \beta^2) \times \frac{\text{Precision} \times \text{Recall}}{\beta^2 \times \text{Precision} + \text{Recall}}
$$

- $\beta > 1$ ：更重視 Recall
- $\beta < 1$ ：更重視 Precision
- $\beta = 1$ ：即 F1-Score

```python
from sklearn.metrics import fbeta_score

# 更重視 Recall (FN 代價更高)
f2 = fbeta_score(y_true, y_pred, beta=2)

# 更重視 Precision (FP 代價更高)
f0_5 = fbeta_score(y_true, y_pred, beta=0.5)
```

### 4.6 ROC 曲線與 AUC

#### ROC 曲線 (Receiver Operating Characteristic Curve)

**定義**：
- X 軸：False Positive Rate (FPR) = $\frac{FP}{FP + TN}$ 
- Y 軸：True Positive Rate (TPR) = Recall = $\frac{TP}{TP + FN}$ 

**原理**：
- 分類模型通常輸出機率 $P(y=1)$ 
- 設定不同閾值 (threshold) 將機率轉為類別
- 閾值越低，越容易預測為正類 → TPR ↑, FPR ↑
- 繪製所有閾值下的 (FPR, TPR) 點連成曲線

#### AUC (Area Under the ROC Curve)

**定義**：ROC 曲線下方的面積

**範圍**：0 到 1
- AUC = 0.5：隨機猜測 (對角線)
- AUC = 1.0：完美分類
- AUC < 0.5：比隨機還差 (預測反了)

**優點**：
- 不受分類閾值影響
- 不受類別不平衡影響 (比 Accuracy 穩健)
- 單一數值，易於比較模型

**缺點**：
- 不直觀，難以向非技術人員解釋
- 對極度不平衡數據，Precision-Recall Curve 更好

#### sklearn 實作

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# 計算 ROC 曲線
y_proba = model.predict_proba(X_test)[:, 1]  # 正類的機率
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

# 計算 AUC
auc = roc_auc_score(y_test, y_proba)

# 繪製 ROC 曲線
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()
```

### 4.7 Precision-Recall 曲線

#### 適用場景

當**正類樣本非常少**時 (極度不平衡)，PR 曲線比 ROC 曲線更能反映模型性能。

**原因**：ROC 曲線的 FPR 分母包含大量負類 (TN)，即使 FP 很多，FPR 仍可能很低，無法反映問題。

#### sklearn 實作

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
ap = average_precision_score(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f'PR Curve (AP = {ap:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.show()
```

### 4.8 多分類評估指標

#### 混淆矩陣

多分類問題的混淆矩陣是 $n \times n$ 矩陣 (n 為類別數)。

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues')
plt.show()
```

#### Macro / Micro / Weighted 平均

多分類的 Precision, Recall, F1 有三種平均方式：

| 平均方式 | 計算方法 | 適用場景 |
|---------|---------|---------|
| **Macro** | 各類別指標的算術平均 | 各類別同等重要 |
| **Micro** | 全局 TP, FP, FN 計算 | 重視樣本多的類別 |
| **Weighted** | 按類別樣本數加權平均 | 平衡類別重要性與樣本數 |

```python
from sklearn.metrics import classification_report

print(classification_report(y_true, y_pred, target_names=class_names))
```

**輸出範例**：
```
              precision    recall  f1-score   support

     Class A       0.85      0.90      0.87       100
     Class B       0.78      0.72      0.75        50
     Class C       0.92      0.88      0.90       150

    accuracy                           0.87       300
   macro avg       0.85      0.83      0.84       300
weighted avg       0.87      0.87      0.87       300
```

### 4.9 指標選擇決策樹

```
是否為不平衡數據？
├─ 否 → Accuracy + F1-Score
└─ 是 → FP 和 FN 哪個代價更高？
    ├─ FN 代價高 (漏報嚴重) → 優化 Recall
    ├─ FP 代價高 (誤報嚴重) → 優化 Precision
    └─ 都重要 → F1-Score + ROC-AUC / PR-AUC
```

### 4.10 化工案例：反應器故障分類

**場景**：預測反應器故障類型
- 類別 A：正常運行 (9000 筆)
- 類別 B：輕微異常 (800 筆)
- 類別 C：嚴重故障 (200 筆)

**模型比較**：

| 模型 | Accuracy | Macro F1 | Weighted F1 | Class C Recall |
|------|----------|----------|-------------|---------------|
| Logistic Regression | 0.92 | 0.65 | 0.89 | 0.45 |
| Random Forest | 0.94 | 0.78 | 0.92 | 0.72 |
| XGBoost | 0.95 | 0.82 | 0.94 | 0.85 |

**決策考量**：
1. **Accuracy** 受類別 A 主導，不可靠
2. **Macro F1** 平等對待各類別，XGBoost 最佳
3. **Class C Recall** 最關鍵 (嚴重故障不能漏報)
4. XGBoost 對嚴重故障的召回率 85%，顯著優於其他模型

**最終選擇**：**XGBoost**，並針對類別 C 調整分類閾值進一步提升 Recall。

---

## 5. 交叉驗證進階技巧

交叉驗證 (Cross-Validation, CV) 是評估模型泛化能力的黃金標準，比單次劃分訓練/測試集更穩健。

### 5.1 K-Fold Cross-Validation (K 折交叉驗證)

#### 原理

1. 將數據集隨機劃分為 K 個大小相等的子集 (folds)
2. 每次使用 K-1 個 fold 訓練，1 個 fold 測試
3. 重複 K 次，每個 fold 都作為測試集一次
4. 取 K 次結果的平均作為最終評估

#### 優點

- 充分利用數據 (每個樣本都被測試過)
- 評估更穩健，減少隨機劃分的影響
- 可計算性能的**標準差**，評估模型穩定性

#### sklearn 實作

```python
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(random_state=42)

# 5 折交叉驗證
scores = cross_val_score(model, X, y, cv=5, scoring='r2')

print(f"Cross-validation R² scores: {scores}")
print(f"Mean R²: {scores.mean():.3f} ± {scores.std():.3f}")
```

#### K 值選擇

| K 值 | 訓練集比例 | 計算成本 | 方差 | 偏差 | 適用場景 |
|------|----------|---------|------|------|---------|
| **K=5** | 80% | 低 | 較高 | 較低 | 大數據集，快速評估 |
| **K=10** | 90% | 中 | 適中 | 適中 | **最常用**，平衡偏差與方差 |
| **K=N** (LOOCV) | $\frac{N-1}{N}$ | 極高 | 極高 | 極低 | 小數據集 |

**建議**：一般使用 **K=5 或 K=10**。

### 5.2 Stratified K-Fold Cross-Validation (分層 K 折)

#### 問題

標準 K-Fold 可能導致某些 fold 的類別分佈不均，尤其在**不平衡數據**中。

**例子**：
- 總數據：1000 筆 (900 正常, 100 故障)
- 5-Fold 劃分時，可能某個 fold 只有 5 個故障樣本，另一個有 30 個

#### 解決方案

Stratified K-Fold 確保每個 fold 的**類別比例**與原始數據相同。

#### sklearn 實作

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='f1')

print(f"Stratified CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
```

**使用時機**：
- ✅ 分類問題 (特別是不平衡數據)
- ❌ 回歸問題 (無類別概念)

### 5.3 Time Series Cross-Validation (時間序列交叉驗證)

#### 問題

化工程序數據常具有**時間序列特性**：
- 前後樣本存在相關性
- 隨機劃分會導致 "用未來預測過去"
- 標準 K-Fold 會**嚴重高估**模型性能

#### 解決方案：時間序列分割 (Time Series Split)

**原理**：
- 保持時間順序
- 訓練集始終在測試集之前
- 逐步擴大訓練集

**圖示**：
```
Fold 1: [Train] [Test]
Fold 2: [Train---] [Test]
Fold 3: [Train-------] [Test]
Fold 4: [Train-----------] [Test]
Fold 5: [Train---------------] [Test]
```

#### sklearn 實作

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)

for train_index, test_index in tscv.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f"Fold R²: {score:.3f}")
```

**化工案例**：反應器溫度預測
- 數據：連續 1000 小時的運行記錄
- 目標：預測下一小時溫度
- 必須使用 TimeSeriesSplit，否則模型會 "作弊"

### 5.4 Leave-One-Out Cross-Validation (留一法)

#### 原理

- 特殊的 K-Fold，其中 K = N (樣本數)
- 每次只留一個樣本作為測試集
- 重複 N 次

#### 優點

- 訓練集最大 (N-1 個樣本)
- 偏差最低

#### 缺點

- 計算成本極高 (訓練 N 次)
- 方差高 (測試集只有 1 個樣本)

#### 適用場景

- **小數據集** (N < 100)
- 計算資源充足
- 化工案例：昂貴的催化劑實驗，只有 50 個樣本

#### sklearn 實作

```python
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import r2_score

loo = LeaveOneOut()

# ✅ 方法 1：使用單點誤差指標 (MAE / MSE)，避免單樣本無法計算 R² 的 NaN 錯誤
neg_mae_scores = cross_val_score(model, X, y, cv=loo, scoring='neg_mean_absolute_error')
print(f"LOOCV MAE: {-neg_mae_scores.mean():.3f} ± {neg_mae_scores.std():.3f}")

# ✅ 方法 2：彙整所有 N 筆留一預測值，再統一計算整體 LOOCV R²
y_loo_pred = cross_val_predict(model, X, y, cv=loo)
print(f"Overall LOOCV R²: {r2_score(y, y_loo_pred):.3f}")
```

> ⚠️ **實作陷阱提醒**：切勿在 `LeaveOneOut()` 中直接設定 `scoring='r2'`！因每一折驗證集僅含 1 筆樣本，總平方和 $\text{SS}_{\text{tot}} = 0$ ，`sklearn` 會回傳 `NaN` 並發出 `UndefinedMetricWarning`。請改用 `neg_mean_absolute_error` 或透過 `cross_val_predict` 彙整全部預測後再計算整體 $R^2$ 。

### 5.5 Nested Cross-Validation (嵌套交叉驗證)

#### 問題

使用交叉驗證調整超參數時，可能**過度擬合驗證集**，導致高估模型性能。

#### 解決方案：兩層 CV

**外層 CV**：評估模型泛化能力 (公正評估)  
**內層 CV**：選擇超參數 (調參)

**流程**：
```
外層 Fold 1:
  ├─ 內層 CV (5-Fold) → 找出最佳超參數
  └─ 用最佳超參數在外層測試集評估
外層 Fold 2:
  ├─ 內層 CV (5-Fold) → 找出最佳超參數
  └─ 用最佳超參數在外層測試集評估
...
外層 Fold 5:
  ├─ 內層 CV (5-Fold) → 找出最佳超參數
  └─ 用最佳超參數在外層測試集評估

最終評估 = 外層 5 個 fold 的平均
```

#### sklearn 實作

```python
from sklearn.model_selection import GridSearchCV, cross_val_score

# 內層 CV：超參數搜索
param_grid = {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, 15]}
inner_cv = 5
grid_search = GridSearchCV(RandomForestRegressor(), param_grid, cv=inner_cv)

# 外層 CV：評估泛化能力
outer_cv = 5
scores = cross_val_score(grid_search, X, y, cv=outer_cv, scoring='r2')

print(f"Nested CV R²: {scores.mean():.3f} ± {scores.std():.3f}")
```

#### 計算成本

- 外層 5-Fold × 內層 5-Fold × 超參數組合 9 個 = **225 次訓練**
- 適合小數據集或關鍵應用
- 大數據集可用單層 CV + 獨立測試集

### 5.6 交叉驗證最佳實踐

#### 實踐建議

1. **標準數據集** → K-Fold (K=5 或 10)
2. **不平衡分類** → Stratified K-Fold
3. **時間序列** → Time Series Split
4. **小數據集** → LOOCV 或 K=10
5. **調參需求** → Nested CV 或 訓練/驗證/測試 三分法

#### 常見錯誤

❌ **錯誤 1**：在 CV 之前進行特徵選擇
```python
# ❌ 特徵選擇使用了全部數據
selected_features = select_features(X, y)
X_selected = X[selected_features]
cv_score = cross_val_score(model, X_selected, y, cv=5)
```

✅ **正確做法**：特徵選擇應在 CV 的每個 fold 內部進行
```python
# ✅ 使用 Pipeline 確保特徵選擇在 CV 內部
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest

pipe = Pipeline([
    ('feature_selection', SelectKBest(k=10)),
    ('model', RandomForestRegressor())
])
cv_score = cross_val_score(pipe, X, y, cv=5)
```

❌ **錯誤 2**：時間序列使用隨機劃分
❌ **錯誤 3**：測試集參與 CV (應該完全獨立)

#### 評估報告範例

```python
from sklearn.model_selection import cross_validate

cv_results = cross_validate(
    model, X, y, cv=5,
    scoring=['r2', 'neg_mean_absolute_error', 'neg_root_mean_squared_error'],
    return_train_score=True
)

print("Cross-Validation Results:")
print(f"Train R²: {cv_results['train_r2'].mean():.3f} ± {cv_results['train_r2'].std():.3f}")
print(f"Test R²: {cv_results['test_r2'].mean():.3f} ± {cv_results['test_r2'].std():.3f}")
print(f"Test MAE: {-cv_results['test_neg_mean_absolute_error'].mean():.3f}")
print(f"Test RMSE: {-cv_results['test_neg_root_mean_squared_error'].mean():.3f}")
```

**輸出範例**：
```
Cross-Validation Results:
Train R²: 0.958 ± 0.012
Test R²: 0.876 ± 0.045
Test MAE: 2.34
Test RMSE: 3.21
```

**分析**：
- Train R² 顯著高於 Test R² → 可能存在輕微過擬合
- Test R² 的標準差 0.045 → 模型在不同 fold 上表現穩定

---

## 6. 偏差-方差權衡

### 6.1 核心概念

機器學習模型的預測誤差可分解為三個部分：

$$
\text{Total Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}
$$

#### 偏差 (Bias)

**定義**：模型預測的期望值與真實值之間的差距。

**含義**：
- 高偏差 = **系統性錯誤**
- 模型過於簡化，無法捕捉數據的真實規律
- 對應**欠擬合 (Underfitting)**

**化工例子**：
- 用線性模型擬合化學反應速率 vs 溫度 (實際是 Arrhenius 非線性關係)
- 模型在訓練集和測試集上都表現不佳

#### 方差 (Variance)

**定義**：模型預測值對不同訓練集的敏感程度。

**含義**：
- 高方差 = **對訓練數據過度敏感**
- 模型過於複雜，記住了訓練數據的雜訊
- 對應**過擬合 (Overfitting)**

**化工例子**：
- 用 20 階多項式擬合 30 個催化劑實驗數據
- 訓練集 R²=0.99，測試集 R²=0.45

#### 不可約誤差 (Irreducible Error)

**定義**：數據本身的雜訊，無論模型多好都無法消除。

**來源**：
- 測量誤差
- 未觀測的影響因素
- 隨機波動

**化工例子**：
- 溫度感測器精度 ±0.5°C
- 原料批次間的微小差異

### 6.2 偏差-方差權衡的視覺化理解

#### 靶心比喻

想像預測是射箭：
- **真實值** = 靶心
- **預測值** = 箭的落點

| 模型類型 | 偏差 | 方差 | 圖示 |
|---------|------|------|------|
| **理想模型** | 低 | 低 | 🎯 箭都集中在靶心 |
| **高偏差低方差** | 高 | 低 | ⭕ 箭集中但偏離靶心 (欠擬合) |
| **低偏差高方差** | 低 | 高 | ❌ 箭分散在靶心周圍 (過擬合) |
| **高偏差高方差** | 高 | 高 | ⚠️ 箭分散且偏離 (最差) |

#### 模型複雜度的影響

```
模型複雜度增加 →
├─ 偏差 ↓ (模型更靈活，能擬合複雜規律)
└─ 方差 ↑ (模型對訓練數據更敏感)

最佳模型 = 總誤差最小的平衡點
```

**圖示**：

```
誤差
│
│ \      Total Error (U 型曲線)       /
│  \                                 /
│   \___                       _____/   Variance (隨複雜度遞增)
│       \_____           _____/     ___/
│             \_________/      ____/
│ \              (最佳點)  ___/
│  \_____              ___/
│        \____________/─────────── Bias² (隨複雜度遞減)
└──────────────────────────────────→ 模型複雜度
  簡單            最佳           複雜
 (欠擬合)       (平衡點)        (過擬合)
```

### 6.3 診斷欠擬合與過擬合

#### 判斷依據

| 症狀 | 訓練誤差 | 測試誤差 | 診斷 | 解決方案 |
|------|---------|---------|------|---------|
| 訓練和測試都差 | 高 | 高 | **欠擬合** (高偏差) | 增加模型複雜度 |
| 訓練好，測試差 | 低 | 高 | **過擬合** (高方差) | 降低模型複雜度或增加數據 |
| 訓練和測試都好 | 低 | 低 | ✅ **理想狀態** | 維持 |

#### 定量指標

**過擬合指數**：

$$
\text{Overfit Index} = \frac{\text{Train Score} - \text{Test Score}}{\text{Train Score}}
$$

**經驗法則**：
- $< 5\%$ ：輕微或無過擬合（狀態健康）
- $5\text{--}15\%$ ：中度過擬合（建議調參或加強正則化）
- $> 15\%$ ：嚴重過擬合（必須降低複雜度或增加樣本）

**例子**：
```python
train_r2 = 0.95
test_r2 = 0.75
overfit_index = (train_r2 - test_r2) / train_r2 * 100
print(f"Overfit Index: {overfit_index:.1f}%")  # 21.1% → 嚴重過擬合
```

### 6.4 應對策略

#### 解決欠擬合 (高偏差)

| 策略 | 方法 | sklearn 範例 |
|------|------|-------------|
| **增加模型複雜度** | 多項式特徵 | `PolynomialFeatures(degree=3)` |
|  | 增加神經網路層數 |  |
| **增加特徵** | 特徵工程 | 交互項、領域知識特徵 |
| **減少正則化** | 降低懲罰強度 | `Ridge(alpha=0.1)` → `alpha=0.01` |
| **訓練更長時間** | 增加迭代次數 | `MLPRegressor(max_iter=1000)` |

#### 解決過擬合 (高方差)

| 策略 | 方法 | sklearn 範例 |
|------|------|-------------|
| **增加訓練數據** | 收集更多樣本 | 最有效但成本高 |
|  | 數據增強 | 化工：不同操作條件 |
| **降低模型複雜度** | 特徵選擇 | `SelectKBest(k=10)` |
|  | 減少多項式階數 | `PolynomialFeatures(degree=2)` |
| **正則化** | L1 (Lasso) | `Lasso(alpha=1.0)` |
|  | L2 (Ridge) | `Ridge(alpha=1.0)` |
|  | ElasticNet | `ElasticNet(alpha=1.0, l1_ratio=0.5)` |
| **Early Stopping** | 提前停止訓練 | `MLPRegressor(early_stopping=True)` |
| **集成方法** | Bagging | `RandomForestRegressor()` |
|  | Dropout (深度學習) |  |
| **交叉驗證** | 穩健評估 | `cross_val_score(cv=10)` |

### 6.5 化工案例：催化劑活性預測

#### 場景描述

- **數據**：50 個催化劑實驗 (小樣本)
- **特徵**：金屬含量、載體類型、焙燒溫度、比表面積 (4 個特徵)
- **目標**：催化劑活性 (轉化率 %)

#### 模型比較

| 模型 | 複雜度 | Train R² | Test R² | 診斷 |
|------|--------|---------|---------|------|
| **Linear Regression** | 低階 | 0.72 | 0.68 | 輕微欠擬合 (高偏差) |
| **Polynomial (degree=2)** | 適中 | 0.86 | 0.82 | ✅ 偏差方差平衡 |
| **Polynomial (degree=5)** | 極高 | 0.98 | 0.54 | 嚴重過擬合 (高方差) |
| **Random Forest (10 trees)** | 適中 | 0.91 | 0.78 | 輕微過擬合 (可控) |
| **Random Forest (100 trees)** | 較高 | 0.99 | 0.65 | 過擬合 (樹深未限制) |

#### 分析與決策

1. **Linear Regression**: 偏差略高，但方差低，穩健
2. **Polynomial (degree=2)**: 最佳平衡點
3. **Polynomial (degree=5)**: 訓練集完美但測試集崩潰，典型過擬合
4. **Random Forest**: 樹數過多導致記住訓練數據

**最終選擇**：
- **Polynomial (degree=2)** + **Ridge 正則化**
- 理由：平衡複雜度與泛化能力，且可解釋性較好

**進一步優化**：
```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ('poly', PolynomialFeatures(degree=2)),
    ('ridge', Ridge(alpha=10.0))  # 加入 L2 正則化
])

cv_scores = cross_val_score(pipe, X, y, cv=5, scoring='r2')
print(f"CV R²: {cv_scores.mean():.3f}")
```

### 6.6 實用工具：偏差-方差分解

雖然 sklearn 沒有內建，但可以用 `mlxtend` 套件：

```python
from mlxtend.evaluate import bias_variance_decomp

avg_expected_loss, avg_bias, avg_var = bias_variance_decomp(
    model, X_train, y_train, X_test, y_test,
    loss='mse', num_rounds=100, random_seed=42
)

print(f"Average Bias²: {avg_bias:.3f}")
print(f"Average Variance: {avg_var:.3f}")
print(f"Total MSE: {avg_expected_loss:.3f}")
```

---

## 7. 學習曲線與驗證曲線

學習曲線和驗證曲線是診斷模型問題的強大視覺化工具。

### 7.1 學習曲線 (Learning Curve)

#### 定義

學習曲線顯示**模型性能**如何隨著**訓練樣本數**變化。

**X 軸**：訓練樣本數  
**Y 軸**：模型性能 (如 R², Accuracy)  
**兩條曲線**：訓練分數 vs 交叉驗證分數

#### 原理

通過逐步增加訓練數據，觀察：
1. 模型是否從更多數據中受益？
2. 當前數據量是否充足？
3. 模型是否過擬合或欠擬合？

#### sklearn 實作

```python
from sklearn.model_selection import learning_curve
import numpy as np
import matplotlib.pyplot as plt

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5,
    scoring='r2',
    n_jobs=-1
)

# 計算平均值和標準差
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# 繪製學習曲線
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, label='Training Score', marker='o')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)
plt.plot(train_sizes, val_mean, label='Cross-Validation Score', marker='s')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2)

plt.xlabel('Training Set Size')
plt.ylabel('R² Score')
plt.title('Learning Curve')
plt.legend(loc='best')
plt.grid(True)
plt.show()
```

#### 典型模式解讀

**模式 1: 高偏差 (欠擬合)**

```
Score
│
│ ════════════════════ Train (低但平穩)
│ ════════════════════ Val (低但平穩，接近 Train)
│
└────────────────────→ Training Size
```

**特徵**：
- 訓練分數和驗證分數都**很低**
- 兩者**快速收斂**且**差距小**
- 增加數據無法顯著改善性能

**診斷**：模型太簡單，無法捕捉數據規律

**解決**：增加模型複雜度 (如多項式特徵、更深的網路)

---

**模式 2: 高方差 (過擬合)**

```
Score
│ ════════════════════ Train (高)
│
│              ___
│         ____/   
│    ____/        Val (低，緩慢上升)
│
└────────────────────→ Training Size
```

**特徵**：
- 訓練分數**很高**且穩定
- 驗證分數**較低**，隨數據增加緩慢上升
- 兩者**差距大**

**診斷**：模型過度擬合訓練數據

**解決**：
1. 增加訓練數據 (曲線顯示還有上升空間)
2. 降低模型複雜度
3. 增加正則化

---

**模式 3: 理想狀態**

```
Score
│ ════════════════════ Train (高)
│ ════════════════════ Val (高，接近 Train)
│
└────────────────────→ Training Size
```

**特徵**：
- 訓練分數和驗證分數都**很高**
- 兩者**差距小**
- 曲線趨於平穩

**診斷**：模型泛化良好 ✅

**行動**：無需調整，可考慮部署

---

**模式 4: 數據不足**

```
Score
│ ════════════════════ Train (高)
│              
│          ___/
│     ____/      
│ ___/           Val (持續上升，未收斂)
│
└────────────────────→ Training Size
```

**特徵**：
- 驗證分數**持續上升**，未趨於平穩
- 暗示更多數據可進一步改善

**診斷**：當前數據量不足以充分訓練模型

**解決**：收集更多數據

### 7.2 驗證曲線 (Validation Curve)

#### 定義

驗證曲線顯示**模型性能**如何隨**單一超參數**變化。

**X 軸**：超參數值 (如正則化強度 $\alpha$ )  
**Y 軸**：模型性能  
**兩條曲線**：訓練分數 vs 交叉驗證分數

#### 用途

- 視覺化超參數對性能的影響
- 找出過擬合/欠擬合的轉折點
- 理解超參數的作用機制

#### sklearn 實作

```python
from sklearn.model_selection import validation_curve

param_range = np.logspace(-4, 2, 10)  # alpha 從 0.0001 到 100

train_scores, val_scores = validation_curve(
    Ridge(), X, y,
    param_name='alpha',
    param_range=param_range,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# 繪製驗證曲線
plt.figure(figsize=(10, 6))
plt.semilogx(param_range, train_mean, label='Training Score', marker='o')
plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.2)
plt.semilogx(param_range, val_mean, label='Cross-Validation Score', marker='s')
plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.2)

plt.xlabel('Alpha (Regularization Strength)')
plt.ylabel('R² Score')
plt.title('Validation Curve (Ridge Regression)')
plt.legend(loc='best')
plt.grid(True)
plt.show()
```

#### 典型模式解讀

**Ridge Regression 的 Alpha 調整**：

```
R² Score
│
│ Train ─────╮
│            ╲
│             ╲____
│               
│        ╱────╲     Val
│   ____╱      ╲____
│                    
└─────────────────────→ Alpha
  0.001   0.1   10   1000
  (弱正則化)    (強正則化)
  
過擬合區域 ← 最佳點 → 欠擬合區域
```

**解讀**：
- **Alpha 太小** (左側)：正則化不足 → 過擬合 (Train 高, Val 低)
- **Alpha 最佳** (中間)：Train 和 Val 都高且接近 ✅
- **Alpha 太大** (右側)：過度懲罰 → 欠擬合 (Train 和 Val 都低)

**決策**：選擇 Val Score 最高的 Alpha 值

### 7.3 化工案例：反應溫度預測模型診斷

#### 場景

- **數據**：200 個反應實驗
- **目標**：預測反應溫度
- **模型**：Support Vector Regression (SVR)
- **問題**：測試集 R² 只有 0.65，如何改進？

#### 步驟 1: 繪製學習曲線

```python
from sklearn.svm import SVR

model = SVR(kernel='rbf', C=1.0, epsilon=0.1)

# 學習曲線分析
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, train_sizes=np.linspace(0.1, 1.0, 10), cv=5, scoring='r2'
)
```

**發現**：驗證分數隨訓練樣本增加而上升，且未收斂 → **數據不足**

**初步結論**：需要更多數據，或降低模型複雜度

#### 步驟 2: 繪製驗證曲線 (調整 C 參數)

```python
param_range = np.logspace(-2, 3, 10)  # C 從 0.01 到 1000

train_scores, val_scores = validation_curve(
    SVR(kernel='rbf', epsilon=0.1), X, y,
    param_name='C',
    param_range=param_range,
    cv=5,
    scoring='r2'
)
```

**發現**：
- 當 C=1 時，Train R²=0.90, Val R²=0.65 → 過擬合
- 當 C=0.1 時，Train R²=0.78, Val R²=0.72 → 改善 ✅

**結論**：降低 C 值 (減少模型複雜度) 可改善泛化

#### 步驟 3: 最終優化

```python
# 使用較小的 C 和交叉驗證選擇最佳 epsilon
from sklearn.model_selection import GridSearchCV

param_grid = {'C': [0.05, 0.1, 0.5], 'epsilon': [0.05, 0.1, 0.2]}
grid_search = GridSearchCV(SVR(kernel='rbf'), param_grid, cv=5, scoring='r2')
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"Best params: {grid_search.best_params_}")
print(f"CV R²: {grid_search.best_score_:.3f}")
print(f"Test R²: {best_model.score(X_test, y_test):.3f}")
```

**結果**：
- 原始模型 (C=1.0): Test R² = 0.65
- 優化模型 (C=0.1, epsilon=0.1): Test R² = 0.79 ✅

### 7.4 最佳實踐

#### 分析流程

```
1. 繪製學習曲線
   ↓
2. 診斷問題 (欠擬合/過擬合/數據不足)
   ↓
3. 繪製驗證曲線 (針對性調整超參數)
   ↓
4. 再次繪製學習曲線驗證改善
   ↓
5. 最終測試集評估
```

#### 注意事項

- ⚠️ 學習曲線計算成本高 (多次訓練)，先用小規模測試
- ⚠️ 驗證曲線只顯示單一超參數影響，複雜模型需 Grid Search
- ⚠️ 曲線只是診斷工具，不能替代最終測試集評估

---

## 8. 模型比較的統計檢定

當比較多個模型時，性能差異可能源於隨機性。統計檢定幫助我們判斷差異是否**顯著**。

### 8.1 為什麼需要統計檢定？

**場景**：比較兩個模型

| 模型 | 5-Fold CV R² |
|------|--------------|
| Model A | [0.82, 0.85, 0.81, 0.84, 0.83] → 平均 0.830 |
| Model B | [0.81, 0.83, 0.82, 0.85, 0.82] → 平均 0.826 |

**問題**：Model A 平均高 0.004，但這差異**統計顯著**嗎？還是隨機波動？

**統計檢定**可給出答案：
- **H0 (虛無假設)**：兩模型性能無差異
- **H1 (對立假設)**：兩模型性能有差異
- **p-value < 0.05** → 拒絕 H0，差異顯著

### 8.2 Paired t-test (配對 t 檢定)

#### 適用場景

- 比較**兩個模型**
- 使用**相同的 CV folds** (配對數據)
- 假設分數服從**常態分佈**

#### Python 實作

```python
from scipy.stats import ttest_rel

model_a_scores = [0.82, 0.85, 0.81, 0.84, 0.83]
model_b_scores = [0.81, 0.83, 0.82, 0.85, 0.82]

t_stat, p_value = ttest_rel(model_a_scores, model_b_scores)

print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.3f}")

if p_value < 0.05:
    print("差異顯著 ✅")
else:
    print("差異不顯著 ❌")
```

**輸出**：
```
t-statistic: 0.931
p-value: 0.405
差異不顯著 ❌
```

**結論**：雖然 Model A 平均分數略高，但統計上無顯著差異，可能是隨機波動。

### 8.3 Wilcoxon Signed-Rank Test (威爾科克森符號秩檢定)

#### 適用場景

- 比較**兩個模型**
- **不假設常態分佈** (更穩健)
- 使用相同的 CV folds

#### Python 實作

```python
from scipy.stats import wilcoxon

stat, p_value = wilcoxon(model_a_scores, model_b_scores)

print(f"Wilcoxon statistic: {stat:.3f}")
print(f"p-value: {p_value:.3f}")
```

### 8.4 化工案例：催化劑性能模型比較

**場景**：比較 3 個模型預測催化劑轉化率

```python
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

models = {
    'RF': RandomForestRegressor(),
    'GBT': GradientBoostingRegressor(),
    'SVR': SVR()
}

scores = {}
for name, model in models.items():
    scores[name] = cross_val_score(model, X, y, cv=10, scoring='r2')
    print(f"{name}: {scores[name].mean():.3f} ± {scores[name].std():.3f}")
```

**輸出**：
```
RF:  0.825 ± 0.042
GBT: 0.831 ± 0.038
SVR: 0.798 ± 0.055
```

**統計檢定 (RF vs GBT)**：
```python
t_stat, p_value = ttest_rel(scores['RF'], scores['GBT'])
print(f"RF vs GBT p-value: {p_value:.3f}")
```

**結論**：
- GBT 平均分數最高 (0.831)
- GBT vs RF: p=0.234 (不顯著)
- GBT vs SVR: p=0.018 (顯著)

**決策**：GBT 和 RF 性能相當，但 GBT 標準差較小 → 選擇 **GBT**

### 8.5 最佳實踐

- ✅ 使用相同的 CV 劃分確保可比性
- ✅ 至少 5 個 fold 才有統計意義 (10 fold 更好)
- ✅ 小差異 (< 1%) 即使顯著也可能無實際意義
- ⚠️ 多重比較時需調整顯著水準 (Bonferroni 校正)

---

## 9. 多目標模型選擇

實務中，模型選擇不只看準確度，還需考慮多種因素。

### 9.1 評估維度

| 維度 | 指標 | 化工考量 |
|------|------|---------|
| **準確度** | R², F1, RMSE | 預測可靠性 |
| **計算成本** | 訓練時間、推理時間、記憶體 | 即時控制需求 |
| **可解釋性** | 模型透明度 | 工程師理解、法規要求 |
| **穩健性** | CV 標準差、對異常值敏感度 | 操作條件變化 |
| **部署難度** | 模型複雜度、依賴套件 | 生產環境限制 |

### 9.2 決策矩陣範例

**場景**：反應器溫度預測系統

| 模型 | R² | 推理時間 (ms) | 可解釋性 | 穩健性 | 總分 |
|------|----|--------------|---------|---------|----|
| Linear | 0.75 | 0.1 | ★★★★★ | ★★★★☆ | ★★★★☆ |
| RF | 0.83 | 5.2 | ★★★☆☆ | ★★★★☆ | ★★★★☆ |
| XGBoost | 0.87 | 3.8 | ★★☆☆☆ | ★★★★★ | ★★★★★ |
| DNN | 0.89 | 12.5 | ★☆☆☆☆ | ★★★☆☆ | ★★★☆☆ |

**權重分配** (依需求調整)：
- 準確度：40%
- 推理速度：30% (即時控制重要)
- 可解釋性：20% (安全法規)
- 穩健性：10%

**加權總分計算**：
```python
weights = {'accuracy': 0.4, 'speed': 0.3, 'interpretability': 0.2, 'robustness': 0.1}
# 標準化各指標到 0-1，計算加權和
```

**決策**：
- 若追求綜合權重最高（準確度 + 速度 + 穩健性）→ **XGBoost**
- 若製程要求高透明度與工程解釋性（且可接受略增 1.4 ms 推理延遲）→ **Random Forest**
- 若為毫秒級即時控制（如 PLC/DCS 迴路）→ **Linear Regression**

### 9.3 Pareto 最佳化 (多目標權衡)

當無法同時優化所有目標時，尋找 **Pareto 前沿** (無法再改善任一目標而不犧牲其他目標的非支配解集合)。

**圖示**：準確度 ( $R^2$ ，越高越好) vs 推理時間 (ms，越左越快越好)

```
Accuracy (R²)
  0.90 │                              ● DNN (0.89, 12.5ms) [Pareto 最佳]
  0.87 │          ● XGBoost (0.87, 3.8ms) [Pareto 最佳]
  0.83 │              ○ RF (0.83, 5.2ms) [在 2D 空間被 XGBoost 支配]
       │
  0.75 │  ● Linear (0.75, 0.1ms) [Pareto 最佳]
       └──────────────────────────────────────────────→ Inference Time (ms)
         0.1     3.8   5.2           12.5
```

**2D Pareto 前沿解（準度 × 速度）**：**Linear Regression**（極速基準）、**XGBoost**（高性價比轉折點）、**DNN**（極限準度但高延遲）；而 **Random Forest** 僅在導入第三維度（可解釋性）時才進入 3D Pareto 前沿。

### 9.4 化工產業場景決策範例

#### 範例 1：催化劑篩選最佳化

**目標**：預測新催化劑的反應轉化率，減少實驗次數。

**數據**：
- 歷史數據：80 個催化劑實驗
- 特徵：金屬組成 (Pt, Pd, Rh 含量)、載體 ($\mathrm{Al_2O_3}$, $\mathrm{SiO_2}$)、焙燒溫度、比表面積
- 目標：轉化率 (%)

**評估策略**：
- 指標：MAPE (業務易理解) + $R^2$ (統計評估)
- 驗證：5-Fold CV (數據量有限)
- 關注：MAPE $< 3\%$ 為可接受 (實驗誤差約 $\pm 2\%$ )

**模型選擇流程**：
1. 快速篩選：Linear, RF, XGBoost
2. 學習曲線診斷：發現數據略不足，需正則化
3. 超參數調整：Nested CV 避免過擬合
4. 統計檢定：RF vs XGBoost ( $p = 0.072$ ，無統計顯著差異)
5. 最終決策：RF (MAPE $2.8\%$ ，可解釋性佳)

#### 範例 2：產品品質預測系統

**目標**：即時預測產品品質等級 (A/B/C)。

**數據**：
- 生產數據：5,000 批次
- 類別分佈：A = 70%, B = 25%, C = 5% (高度不平衡)
- 需求：即時預測 ($< 100\text{ ms}$)

**評估策略**：
- 指標：Macro $F_1$ (平等對待各類別) + C 類 Recall (不能漏檢不良品)
- 驗證：Stratified 10-Fold CV
- 關注：C 類 Recall $> 90\%$ 

**模型比較**：

| 模型 | Macro F1 | C Recall | 推理時間 | 決策 |
|------|---------|---------|---------|------|
| Logistic | 0.72 | 0.75 | 0.5 ms | ❌ C Recall 不足 |
| RF | 0.81 | 0.88 | 8 ms | ⚠️ 接近但未達標 |
| XGBoost | 0.85 | 0.92 | 12 ms | ✅ 符合需求 |
| LightGBM | 0.84 | 0.91 | 6 ms | ✅ 速度更快 |

**最終選擇**：**LightGBM**，並針對 C 類調整分類閾值進一步將 Recall 提升至 94%。

---

## 10. 模型可解釋性基礎與實戰演練

在化工領域中，模型不僅要「預測得準」，更必須**符合物理化學原理並讓現場工程師信任**。本節整合對應實作 `Unit14_Model_Interpretability_Basics.ipynb`，系統介紹三大核心全局可解釋性方法與化工反應器實測結果。

### 10.1 核心可解釋性方法原理與比較

1. **基於樹模型之內建特徵重要性 (MDI, Mean Decrease in Impurity)**：計算各特徵在所有決策樹節點分裂時對不純度（回歸為 MSE 減少量）的加權貢獻總和，並正規化為總和 $1$ 。優點為訓練即完成、成本極低；限制為僅限樹模型，且對高基數連續特徵或高度共線性特徵存在偏好。
2. **排列重要性 (Permutation Importance)**：屬於**模型無關 (Model-Agnostic)** 方法。將獨立測試集中單一特徵欄位隨機洗牌 $K$ 次（本實作 $K = 10$ ），量測評分指標的下降量：

$$
\mathrm{PI}_j = s - \frac{1}{K} \sum_{k=1}^{K} s_{k, j}
$$

其中 $s$ 為原始測試集 $R^2$ ， $s_{k, j}$ 為第 $k$ 次打亂特徵 $j$ 後的測試集 $R^2$ 。若打亂某重要特徵導致預測大幅惡化（甚至 $R^2 < 0$ ），則 $\mathrm{PI}_j$ 可超過 $1.0$ 。
3. **部分依賴圖 (Partial Dependence Plot, PDP)**：固定目標特徵子集 $x_S$ 於網格點，對其餘特徵 $X_C$ 的經驗分佈取期望值，直觀揭露單特徵非線性曲線（1D PDP）與雙特徵交互作用視窗（2D PDP）：

$$
\hat{f}_S(x_S) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}\!\left(x_S, x_C^{(i)}\right)
$$

| 方法 | 模型限制 | 計算成本 | 全局/局部 | 揭露資訊 | 交互作用 | 化工核心應用 |
|------|---------|---------|----------|---------|---------|-------------|
| **Feature Importance (MDI)** | 僅樹模型 | 極低（訓練內建） | 全局 | 重要性排序 | 否 | 快速初篩關鍵操作變數 |
| **Permutation Importance** | 模型無關 | 中（需重複推論） | 全局 | 重要性排序與 $\pm 1\sigma$ 誤差棒 | 否 | 跨模型穩健性驗證、偵測失效模型 |
| **Partial Dependence Plot (PDP)** | 模型無關 | 中（掃描特徵網格） | 全局 | 邊際影響方向與曲線形態 | 是（2D PDP） | 驗證動力學合理性、界定最佳操作視窗 |

### 10.2 反應器模擬數據與模型比較實測

實作 `Unit14_Model_Interpretability_Basics.ipynb` 生成 $N = 500$ 筆反應器數據（80% 訓練集 400 筆、20% 測試集 100 筆），含 6 項物理特徵：**Temperature** (150–250 °C)、**Pressure** (1–10 bar)、**Flow\_Rate** (10–100 L/min)、**Concentration** (10–90%)、**Residence\_Time** (5–60 min) 與 **Catalyst\_Loading** (0.5–5.0 kg/m³)。真實反應機制刻意設計成**溫度在 $200\ ^\circ\mathrm{C}$ 與濃度在 $50\%$ 具二次倒 U 型最佳點**（ $-0.02(T - 200)^2 - 0.01(C - 50)^2$ ），搭配壓力／停留時間／催化劑正效應、流速負效應與 $\mathcal{N}(0, 3^2)$ 雜訊，並裁切於 $[40\%, 95\%]$ 。實測 Yield 平均 $48.37\%$ 、標準差 $10.03\%$ 、範圍 $40.00\text{--}83.13\%$ （其中 $45.6\%$ 樣本因遠離最佳溫度而觸及 $40\%$ 下限）。

所有模型皆封裝於 `Pipeline([('scaler', StandardScaler()), ('model', ...)])` 並直接輸入**原始物理單位 DataFrame**，既確保 5-Fold CV 無數據洩漏，又讓後續 PDP 直接以真實化工單位顯示：

| 模型 | Train $R^2$ | 5-Fold CV $R^2$ | Test $R^2$ | Test MAE (%) | Test RMSE (%) | 工程解讀 |
|------|------------|-----------------|-----------|--------------|--------------|---------|
| **Ridge** | 0.2184 | $0.1613 \pm 0.1400$ | 0.0198 | 8.08 | 9.62 | 無法擬合對稱二次拋物線，嚴重欠擬合 |
| **Random Forest** | 0.9760 | $0.8413 \pm 0.0223$ | **0.8413** | **2.67** | **3.87** | 測試集表現最佳且與 CV 完全一致 |
| **Gradient Boosting** | 0.9987 | **$0.8641 \pm 0.0221$** | 0.8332 | 2.71 | 3.97 | 訓練擬合度極高，CV 均值略勝 RF |

### 10.3 特徵重要性與排列重要性實測解析

![樹模型內建特徵重要性比較](outputs/P3_Unit14_Model_Interpretability_Basics/figs/feature_importance_tree_models.png)

![三類模型排列重要性跨模型比較](outputs/P3_Unit14_Model_Interpretability_Basics/figs/permutation_importance_all_models.png)

| 特徵變數 | RF MDI | GB MDI | Ridge PI ( $\Delta R^2$ ) | RF PI ( $\Delta R^2$ ) | GB PI ( $\Delta R^2$ ) |
|---------|--------|--------|--------------------------|-----------------------|-----------------------|
| **Temperature** | **0.6582** | **0.6859** | $0.0060 \pm 0.0078$ | **$1.2708 \pm 0.1055$** | **$1.2697 \pm 0.1101$** |
| **Residence\_Time** | 0.1027 | 0.0923 | $0.0721 \pm 0.0338$ | $0.2099 \pm 0.0390$ | $0.2271 \pm 0.0430$ |
| **Catalyst\_Loading** | 0.1007 | 0.0901 | **$0.1332 \pm 0.0595$** | $0.1506 \pm 0.0236$ | $0.1466 \pm 0.0292$ |
| **Concentration** | 0.0895 | 0.0967 | $-0.0195 \pm 0.0098$ | $0.1283 \pm 0.0219$ | $0.1575 \pm 0.0357$ |
| **Flow\_Rate** | 0.0340 | 0.0298 | $0.0957 \pm 0.0250$ | $0.0252 \pm 0.0058$ | $0.0461 \pm 0.0146$ |
| **Pressure** | 0.0151 | 0.0052 | $0.0066 \pm 0.0043$ | $0.0025 \pm 0.0024$ | $0.0051 \pm 0.0026$ |

**深度工程解讀**：
1. **跨模型一致性驗證**：Random Forest 與 Gradient Boosting 在 MDI 與 Permutation Importance 上高度一致，均指出 **Temperature** 為壓倒性主導變數（MDI 佔 $65.8\%\text{--}68.6\%$ ；打亂溫度使測試 $R^2$ 劇降 $\approx 1.27$ ），其次為 **Residence\_Time**、**Catalyst\_Loading** 與 **Concentration**，而 **Pressure** 影響最微弱。
2. **線性模型解釋失真警示**：Ridge 的 Permutation Importance 竟將最關鍵的 **Temperature** ($0.0060$) 與 **Concentration** ($-0.0195$) 排在最後兩名！原因在於此兩變數對產率呈**對稱倒 U 型二次關係**，線性斜率期望值接近 $0$ ，導致線性模型完全「看不見」其物理效應。這凸顯了**在欠擬合模型上做特徵解釋會得出完全錯誤的工程結論**！

### 10.4 1D 與 2D 部分依賴圖（真實物理單位）操作視窗解析

![Random Forest 六項操作變數 1D 部分依賴圖](outputs/P3_Unit14_Model_Interpretability_Basics/figs/partial_dependence_plot_all_features.png)

![Random Forest 雙變數交互作用 2D 部分依賴圖](outputs/P3_Unit14_Model_Interpretability_Basics/figs/partial_dependence_plot_2d_interaction.png)

- **1D PDP 驗證動力學規律**：紅色虛線精準對齊理論設計極值——**Temperature** 於 **$200\ ^\circ\mathrm{C}$** 達到峰值（預測產率 $\approx 57.5\%$ ），低於 $165\ ^\circ\mathrm{C}$ 或高於 $232\ ^\circ\mathrm{C}$ 均回落至 $40\%$ 下限平台；**Concentration** 於 **$50\%$** 達峰；**Residence\_Time** 與 **Catalyst\_Loading** 穩定單調遞增；**Flow\_Rate** 單調遞減；**Pressure** 縱軸跨度僅 $48.08\%\text{--}48.25\%$ （幾乎水平）。
- **2D PDP 界定黃金操作視窗**：
  - 左圖（**Temperature × Residence\_Time**）：最高產率等高線區（黃色 $> 60.86\%$ ）嚴格落於**溫度 $190\text{--}210\ ^\circ\mathrm{C}$ 搭配停留時間 $> 40\text{ min}$** 的窄帶內；若溫度偏離 $200\ ^\circ\mathrm{C}$ 超過 $\pm 25\ ^\circ\mathrm{C}$ ，即使拉長停留時間至 $55\text{ min}$ 產率仍低於 $46\%$ 。
  - 右圖（**Catalyst\_Loading × Concentration**）：最高產率（ $> 51.77\%$ ）位於**高催化劑裝載量（ $> 4.5\text{ kg/m}^3$ ）搭配適中濃度（ $35\text{--}65\%$ ）**，直接為現場製程優化提供明確的操作參數建議。

---

## 11. 程式實作一：多模型全面評估、診斷與統計檢定

本節完整同步 `Unit14_Model_Comparison.ipynb` 的實測結果，示範如何在一個**高複雜度、含異質性雜訊與異常值之大規模化學反應器數據集**上，系統性比較 Unit10–13 的 11 種監督式回歸模型，並完成 5-Fold 交叉驗證、學習曲線、驗證曲線、配對統計檢定、多目標綜合評分與最終測試集無偏評估。

### 11.1 案例數據設計與分佈檢視

- **樣本規模**： $N = 10{,}000$ 筆模擬反應器操作數據，依 **70% / 15% / 15%** 切分為訓練集（7,004 筆）、驗證集（1,496 筆）與獨立測試集（1,500 筆）。
- **輸入特徵（5 項）**：`Temperature` (50–150 °C)、`Pressure` (1–10 bar)、`Catalyst_Loading` (0.1–5.0%)、`Residence_Time` (10–120 min)、`Feed_Concentration` (0.5–5.0 mol/L)。
- **真實非線性與誤差結構**：結合 Arrhenius 溫度項、飽和／抑制催化劑項、對數停留時間、週期性三角項、二元與三元交互作用，並注入常態雜訊 $\mathcal{N}(0, 4.0^2)$ 、溫度異質雜訊 $\mathcal{N}(0, (0.02 T)^2)$ 與 $2\%$ 極端異常值 $\mathcal{U}(-25, 25)$ 。系統之**理論不可約誤差標準差**約為 $\sigma_{\text{noise}} \approx 4.95\%$ 。
- **目標產率統計**：均值 $52.49\%$ 、標準差 $15.96\%$ 、中位數 $52.79\%$ 、範圍 $0.00\text{--}100.00\%$ （僅 5 筆觸及 $100\%$ 、3 筆觸及 $0\%$ ，整體分佈自然）。

![高複雜度反應器數據集特徵與產率分佈圖](outputs/P3_Unit14_Model_Comparison/figs/01_data_distribution.png)

> 💡 **安全 MAPE 計算機制**：由於訓練集含 3 筆 `Yield <= 1.0%`（含 0%）樣本，直接呼叫標準 `mean_absolute_percentage_error` 會因分母趨近 0 而爆炸至 $10^{13}$ 。本實作採用 `safe_mape_pct(y_true, y_pred, min_y=1.0)` 排除近零樣本並換算為百分比 (%)，精準呈現真實相對誤差。

### 11.2 11 種模型驗證性能與過擬合分析

下表完整彙整 11 種模型在相同劃分下之訓練集與驗證集指標（依驗證集 $R^2$ 排序）：

| 排名 | 模型 | Train $R^2$ | Val $R^2$ | Val MAE (%) | Val RMSE (%) | Val MAPE (%) | 過擬合差距 ( $\Delta R^2$ ) | 訓練時間 (s) |
|:---:|------|:-----------:|:---------:|:-----------:|:------------:|:------------:|:--------------------------:|:-----------:|
| 1 | **CatBoost** | 0.9065 | **0.8994** | **3.871** | **4.975** | 9.32 | **0.0071** | 0.541 |
| 2 | **SVR (RBF)** | 0.9093 | 0.8993 | 3.893 | 4.975 | **9.26** | 0.0100 | 13.760 |
| 3 | **LightGBM** | 0.9270 | 0.8946 | 3.967 | 5.090 | 9.56 | 0.0323 | 5.356 |
| 4 | **Gradient Boosting** | 0.9346 | 0.8938 | 3.979 | 5.110 | 9.56 | 0.0407 | 2.675 |
| 5 | **XGBoost** | 0.9324 | 0.8935 | 3.983 | 5.118 | 9.57 | 0.0390 | 0.675 |
| 6 | **Random Forest** | 0.9362 | 0.8762 | 4.355 | 5.517 | 10.39 | 0.0600 | 3.111 |
| 7 | **Decision Tree** | 0.9158 | 0.8042 | 5.453 | 6.938 | 12.93 | **0.1116** | 0.067 |
| 8 | **Ridge** | 0.6750 | 0.6647 | 7.445 | 9.080 | 18.64 | 0.0103 | 0.003 |
| 9 | **Linear Regression** | 0.6750 | 0.6647 | 7.445 | 9.080 | 18.64 | 0.0103 | 0.017 |
| 10 | **Lasso** | 0.6748 | 0.6646 | 7.447 | 9.082 | 18.73 | 0.0102 | 0.004 |
| 11 | **ElasticNet** | 0.6730 | 0.6632 | 7.461 | 9.101 | 18.98 | 0.0099 | 0.002 |

![11 種模型 R² 比較與過擬合分析](outputs/P3_Unit14_Model_Comparison/figs/02_r2_score_comparison.png)

![11 種模型 MAE 與 RMSE 比較](outputs/P3_Unit14_Model_Comparison/figs/03_mae_rmse_comparison.png)

![11 種模型訓練時間比較](outputs/P3_Unit14_Model_Comparison/figs/04_training_time_comparison.png)

![前五強模型五維正規化雷達圖](outputs/P3_Unit14_Model_Comparison/figs/05_radar_chart_top5.png)

**核心數據洞見**：
1. **明確分層的三大梯隊**：
   - **第一梯隊（CatBoost & SVR）**：驗證 $R^2 \approx 0.8993\text{--}0.8994$ 、RMSE $4.975\%$ （極度貼近理論雜訊下限 $4.95\%$ ），且過擬合差距低於 $0.010$ 。
   - **第二梯隊（LightGBM / GB / XGBoost）**：驗證 $R^2 \approx 0.8935\text{--}0.8946$ ，過擬合差距略增至 $0.032\text{--}0.041$ 。
   - **第三梯隊（線性模型群）**：受限於強非線性與交互項，訓練與驗證 $R^2$ 皆卡在 $0.663\text{--}0.675$ ，為典型**高偏差欠擬合**；單一決策樹過擬合差距達 $0.1116 > 0.10$ （紅條警戒），展現高方差風險。
2. **訓練效率的關鍵權衡**：核函數 **SVR** 在 7,004 筆訓練樣本下耗時 **13.760 s**（複雜度介於 $O(n^2)\text{--}O(n^3)$ ），而同級準確度的 **CatBoost** 僅需 **0.541 s**（快 **25.4 倍**！），**XGBoost** 亦僅需 **0.675 s**。五維雷達圖清楚顯示 CatBoost 在準確度、低誤差、低過擬合與速度五個維度構成面積最均衡的多邊形，而 SVR 則在「訓練速度」軸顯著內凹。

### 11.3 無洩漏 5-Fold 交叉驗證、學習曲線與驗證曲線診斷

為杜絕 fold 間標準化數據洩漏，本實作將 SVR 等縮放敏感模型封裝進 `Pipeline([('scaler', StandardScaler()), ('model', est)])`，並於全體 Top 5 模型使用**同一組共享 `KFold(n_splits=5, shuffle=True, random_state=42)`** 進行嚴格配對比較：

| 模型 | 5-Fold CV Mean $R^2$ | CV Std | 5-Fold 範圍 $[\min, \max]$ | 學習曲線 Final Train / CV $R^2$ | 學習曲線 Gap |
|------|:--------------------:|:------:|:--------------------------:|:-------------------------------:|:------------:|
| **CatBoost** | **0.8995** | 0.0069 | $[0.8895, 0.9078]$ | $0.9078 \ /\ 0.8994$ | **0.0084** |
| **SVR** | 0.8976 | 0.0068 | $[0.8893, 0.9077]$ | $0.9102 \ /\ 0.8976$ | 0.0127 |
| **LightGBM** | 0.8938 | 0.0072 | $[0.8840, 0.9028]$ | $0.9301 \ /\ 0.8937$ | 0.0364 |
| **XGBoost** | 0.8928 | 0.0067 | $[0.8829, 0.9002]$ | — | — |
| **Gradient Boosting** | 0.8923 | **0.0064** | $[0.8826, 0.8999]$ | — | — |

![前五強模型 5-Fold 交叉驗證分佈與誤差棒](outputs/P3_Unit14_Model_Comparison/figs/06_cv_results.png)

![CatBoost 學習曲線診斷](outputs/P3_Unit14_Model_Comparison/figs/07_learning_curve_catboost.png)

![SVR 學習曲線診斷](outputs/P3_Unit14_Model_Comparison/figs/07_learning_curve_svr.png)

![LightGBM 學習曲線診斷](outputs/P3_Unit14_Model_Comparison/figs/07_learning_curve_lightgbm.png)

![Random Forest 樹數量驗證曲線](outputs/P3_Unit14_Model_Comparison/figs/08_validation_curve_random_forest.png)

- **學習曲線診斷**：三個頂尖模型在訓練樣本超過 3,000 筆後驗證曲線均趨於平穩，證實 7,004 筆訓練資料已相當充足；其中 CatBoost 收斂差距僅 $0.0084$ ，泛化最為穩健，而 LightGBM 在小樣本區間（ $< 1{,}500$ 筆）訓練分數高達 $0.96+$ ，呈現較高的方差傾向。
- **驗證曲線診斷（Random Forest `n_estimators`）**：CV $R^2$ 由 10 棵樹的 $0.8656$ 快速爬升至 100 棵樹的 $0.8750$ ，此後進入平坦收斂區（150 棵 $0.8754$ 、300 棵 $0.8755$ 、500 棵 $0.8755$ ）——將樹量增加 5 倍（100 → 500）僅換取 $+0.0006$ 的微弱收益，證明 `n_estimators = 100` 為計算成本與精度的實務拐點。

### 11.4 成對統計檢定、綜合評分與獨立測試集最終評估

針對 CV 前三名進行配對 t 檢定與 Wilcoxon 符號秩檢定，並對 3 組兩兩比較套用 **Bonferroni 校正**（ $\alpha = 0.05 \Rightarrow \alpha' = 0.0167$ ）：

| 模型配對比較 | 平均 $\Delta R^2$ | Paired t-test ( $t$ / $p$ ) | Wilcoxon ( $W$ / $p$ ) | 統計與工程結論 |
|-------------|:-----------------:|:---------------------------:|:----------------------:|---------------|
| **CatBoost vs SVR** | $+0.0020$ | $t = 2.6101,\ p = 0.0594$ | $W = 0.0,\ p = 0.0625$ | ⚠️ **無統計顯著差異**（ $p \ge 0.05$ ），改依速度與泛化決策 |
| **CatBoost vs LightGBM** | $+0.0057$ | $t = 20.4212,\ p < 0.0001$ | $W = 0.0,\ p = 0.0625$ | ✅ **極顯著優於**（通過 Bonferroni 校正 $\alpha' = 0.0167$ ） |
| **SVR vs LightGBM** | $+0.0037$ | $t = 5.5164,\ p = 0.0053$ | $W = 0.0,\ p = 0.0625$ | ✅ **顯著優於**（通過 Bonferroni 校正 $\alpha' = 0.0167$ ） |

> 📌 **小樣本折數與 Wilcoxon 下限說明**：5-Fold 配對比較僅有 $k = 5$ 對樣本，即使某一模型 5 折全勝（ $W = 0$ ），雙尾 Wilcoxon 檢定所能達到的最小理論 $p$ 值為 $2 \times (1/2)^5 = 0.0625 > 0.05$ 。因此進行無母數檢定時，建議採用 **10-Fold CV**（全勝時最小 $p \approx 0.0020$ ）以具備充足檢定力。

進一步採用**多目標綜合評分**（ $50\%$ 驗證 $R^2$ + $25\%$ 低 MAE + $15\%$ 低過擬合 + $10\%$ 訓練速度），**CatBoost** 以 **0.8065** 遙遙領先（XGBoost `0.7560`、Gradient Boosting `0.7394`、LightGBM `0.7320`、SVR `0.7058`）。將最終唯一獲選模型 CatBoost 送入**從未參與調參與決策的 1,500 筆獨立測試集**進行一次性無偏評估：

![CatBoost 獨立測試集預測與殘差診斷圖](outputs/P3_Unit14_Model_Comparison/figs/09_test_set_evaluation.png)

- **最終測試集實測指標**：**Test $R^2 = 0.8881$**、**Test MAE = $3.949\%$**、**Test RMSE = $5.203\%$**、**安全 MAPE = $8.96\%$**。
- **殘差與不可約誤差對照**：殘差均值 $-0.416\%$ 居中無系統性偏移；殘差標準差 $5.187\%$ 僅為系統理論不可約誤差極限（ $\sigma_{\text{noise}} \approx 4.95\%$ ）的 **$1.05\times$**，證實模型幾乎已榨乾所有可學習之非線性製程訊號，少數零星落於 $\pm 20\%$ 外的離群點正對應資料生成時注入的 $2\%$ 感測器異常值。

---

## 12. 程式實作二：端到端模型選擇 Pipeline 與部署

在工業現場中，數據往往同時包含連續數值與離散類別變數（如催化劑類型、操作模式），且模型必須打包為單一可重現物件供生產系統載入推論。本節同步 `Unit14_Model_Selection_Pipeline.ipynb` 的完整工程實作成果。

### 12.1 混合特徵資料探索 (EDA) 與零洩漏 Pipeline 架構

- **數據集**：儲存於 `data/reactor_simulation/reactor_data.csv`，共 $N = 500$ 筆反應器記錄（80% 訓練 400 筆 / 20% 測試 100 筆），包含 **5 項數值特徵**（`Temperature`, `Pressure`, `Flow_Rate`, `Concentration`, `Residence_Time`）與 **2 項類別特徵**（`Catalyst_Type`：Type\_A 174 / Type\_B 165 / Type\_C 161；`Operation_Mode`：Continuous 174 / Semi-Batch 170 / Batch 156）。目標產率均值 **$78.08\%$**、標準差 **$9.08\%$**、範圍 **$49.74\text{--}98.70\%$**。
- **零洩漏前處理設計**：使用 `ColumnTransformer` 將數值欄位的 `StandardScaler()` 與類別欄位的 `OneHotEncoder(drop='first', sparse_output=False)` 封裝，再與各候選回歸模型串接為 `Pipeline([('preprocessor', preprocessor), ('regressor', model)])`，確保 5-Fold CV 每一折皆僅以該折訓練資料學習縮放與編碼參數。

![端到端反應器混合特徵資料探索分析圖](outputs/P3_Unit14_Model_Selection_Pipeline/figs/eda_analysis.png)

### 12.2 11 模型自動化評估與「嚴守 CV 選模」關鍵示範

所有 11 個模型 Pipeline 在同一組共享 5-Fold CV（`KFold(n_splits=5, shuffle=True, random_state=42)`）下自動化評估，**嚴格依照 `CV R² (mean)` 進行模型排序與決策，杜絕偷看測試集（Test-Set Snooping）**：

| 排名 (依 CV) | 模型 Pipeline | 5-Fold CV $R^2$ | Train $R^2$ | Test $R^2$ | Test MAE (%) | Test RMSE (%) | Test MAPE (%) | 訓練時間 (s) |
|:---:|------|:---------------:|:-----------:|:----------:|:------------:|:-------------:|:-------------:|:-----------:|
| **1 (獲選)** | **CatBoost** | **$0.8174 \pm 0.0539$** | 0.9372 | 0.8580 | 2.7404 | 3.4157 | 3.66 | 0.4072 |
| 2 | **SVR (RBF)** | $0.8167 \pm 0.0595$ | 0.9229 | **0.8684** | **2.6481** | **3.2891** | **3.45** | 0.0261 |
| 3 | **LightGBM** | $0.7962 \pm 0.0628$ | 0.9644 | 0.8380 | 2.9062 | 3.6493 | 3.86 | 0.1130 |
| 4 | **XGBoost** | $0.7623 \pm 0.0633$ | 0.9899 | 0.8213 | 3.0525 | 3.8324 | 4.04 | 0.1591 |
| 5 | **Ridge** | $0.7552 \pm 0.0753$ | 0.7826 | 0.7945 | 3.3340 | 4.1091 | 4.43 | 0.0115 |
| 6 | **Linear Regression** | $0.7552 \pm 0.0759$ | 0.7826 | 0.7948 | 3.3334 | 4.1067 | 4.42 | 0.0232 |
| 7 | **Lasso** | $0.7501 \pm 0.0714$ | 0.7776 | 0.7873 | 3.3599 | 4.1811 | 4.47 | 0.0107 |
| 8 | **Gradient Boosting** | $0.7493 \pm 0.0650$ | 0.9957 | 0.7876 | 3.2927 | 4.1780 | 4.40 | 0.2074 |
| 9 | **ElasticNet** | $0.7432 \pm 0.0683$ | 0.7702 | 0.7769 | 3.4375 | 4.2820 | 4.61 | 0.0105 |
| 10 | **Random Forest** | $0.7142 \pm 0.0642$ | 0.9583 | 0.7513 | 3.6690 | 4.5205 | 4.95 | 0.2051 |
| 11 | **Decision Tree** | $0.4195 \pm 0.1711$ | 0.9843 | 0.3630 | 5.7136 | 7.2351 | 7.59 | 0.0135 |

![11 種 Pipeline 模型交叉驗證、誤差、泛化一致性與時間權衡分析](outputs/P3_Unit14_Model_Selection_Pipeline/figs/model_comparison.png)

![最佳 Pipeline (CatBoost) 測試集 Parity 與殘差分析圖](outputs/P3_Unit14_Model_Selection_Pipeline/figs/best_model_CatBoost_prediction.png)

> ⚠️ **教科書級防洩漏紀律示範**：在 5-Fold CV 階段，**CatBoost** 以略高的平均分（ $0.8174$ vs $0.8167$ ）與更小的跨折標準差（ $0.0539$ vs $0.0595$ ）勝出成為選定模型；事後在獨立測試集檢驗時，雖可見 SVR 在此 100 筆樣本測試集上巧合略高（ $0.8684$ vs $0.8580$ ），但我們**絕不可因偷看測試集而回頭改選 SVR**，否則即構成第 2.3 節所述之「過度擬合測試集」陷阱！CatBoost 在測試集之殘差標準差 $3.41\%$ 已相當貼近本案例所注入的 $\sigma = 3.0\%$ 隨機雜訊極限，展現極佳泛化表現。

### 12.3 模型持久化驗證與新工況推論結果

選定最佳 Pipeline 後，使用 `joblib.dump` 連同完整前處理器打包為 `best_model_CatBoost.pkl`，並輸出結構化元資訊（`best_model_metadata.json`）與特徵綱要（`feature_names.json`）。重新載入驗證結果顯示，載入模型與原模型在測試集 100 筆樣本上之**最大預測差異為 `0.0000000000`**（位元級完全一致）。對 3 組全新未見操作工況執行即時推論（已儲存至 `new_predictions.csv`）：

| 新工況案例 | Temperature (°C) | Pressure (bar) | Flow\_Rate (L/min) | Concentration (mol/L) | Residence\_Time (min) | Catalyst\_Type | Operation\_Mode | 預測產率 (%) |
|:---------:|:----------------:|:--------------:|:------------------:|:---------------------:|:---------------------:|:--------------:|:---------------:|:------------:|
| **Case 1** | 180 | 5.0 | 50 | 2.5 | 30 | Type\_A | Continuous | **78.67%** |
| **Case 2** | 220 | 7.5 | 70 | 3.5 | 25 | Type\_B | Batch | **89.72%** |
| **Case 3** | 200 | 6.0 | 60 | 3.0 | 28 | Type\_C | Semi-Batch | **81.63%** |

### 12.4 三份實作 Notebook 產物總覽

| Notebook 實作 | 數據規模與特性 | 最佳選定模型與測試集戰績 | 輸出產物目錄 (`outputs/`) |
|--------------|---------------|------------------------|--------------------------|
| `Unit14_Model_Interpretability_Basics.ipynb` | $N = 500$ ，6 數值特徵（雙二次最佳點） | Random Forest (Test $R^2 = 0.8413$ , RMSE $3.87\%$ ) | `P3_Unit14_Model_Interpretability_Basics/`（4 圖 + 2 CSV） |
| `Unit14_Model_Comparison.ipynb` | $N = 10{,}000$ ，5 數值特徵（高複雜＋異質雜訊＋2% 異常值） | CatBoost (綜合評分 $0.8065$ ，Test $R^2 = 0.8881$ , RMSE $5.20\%$ ) | `P3_Unit14_Model_Comparison/`（11 圖 + 1 CSV） |
| `Unit14_Model_Selection_Pipeline.ipynb` | $N = 500$ ，5 數值 + 2 類別混合特徵 | CatBoost Pipeline (CV $R^2 = 0.8174$ ，Test $R^2 = 0.8580$ , MAPE $3.66\%$ ) | `P3_Unit14_Model_Selection_Pipeline/`（3 圖 + 2 CSV + `.pkl` + 2 JSON） |

---

## 13. 總結與最佳實踐

### 13.1 核心要點回顧

✅ **評估指標**：根據業務目標與數據特性選擇合適指標（注意 MAPE 除零陷阱與不平衡分類之 Accuracy 盲點）  
✅ **交叉驗證**：使用無數據洩漏之 Pipeline + CV 評估泛化能力，LOOCV 避免單樣本 $R^2$ 計算錯誤  
✅ **偏差-方差權衡**：診斷欠擬合／過擬合，平衡模型複雜度與正則化強度  
✅ **學習曲線與驗證曲線**：以視覺化曲線指導收集數據或設定超參數收斂點  
✅ **統計檢定**：透過配對 t 檢定、Wilcoxon 檢定與 Bonferroni 校正確認優勢是否顯著  
✅ **可解釋性與多目標決策**：結合 MDI / Permutation / 物理單位 PDP 驗證製程合理性，於準度、速度、穩健性間達成工程最佳平衡

### 13.2 化工建模檢查清單

**數據準備階段**：
- [ ] 檢查是否有數據洩漏
- [ ] 確認訓練/驗證/測試集劃分合理
- [ ] 時間序列數據使用時間順序劃分

**模型訓練階段**：
- [ ] 使用交叉驗證評估穩健性
- [ ] 記錄所有實驗結果 (避免選擇性報告)
- [ ] 繪製學習曲線診斷問題

**模型選擇階段**：
- [ ] 使用多種評估指標 (不只看單一指標)
- [ ] 統計檢定確認差異顯著性
- [ ] 考慮業務需求 (速度、可解釋性)
- [ ] 測試集只用一次作最終評估

**部署前檢查**：
- [ ] 驗證模型在最新數據上的性能
- [ ] 測試極端條件下的穩健性
- [ ] 準備模型監控指標
- [ ] 建立模型更新機制

### 13.3 常見錯誤總結

| 錯誤 | 後果 | 正確做法 |
|------|------|---------|
| 只看訓練集準確度 | 過擬合 | 使用交叉驗證 |
| 不平衡數據用 Accuracy | 誤導 | 使用 F1, Precision, Recall |
| 時間序列隨機劃分 | 高估性能 | Time Series Split |
| 過度調參 | 過擬合驗證集 | Nested CV |
| 忽略計算成本 | 無法部署 | 綜合評估多目標 |

### 13.4 進階學習資源

**書籍**：
- *An Introduction to Statistical Learning* (James et al.)
- *The Elements of Statistical Learning* (Hastie et al.)

**線上課程**：
- Andrew Ng - Machine Learning (Coursera)
- Fast.ai - Practical Deep Learning

**sklearn 官方文件**：
- [Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Inspection & Interpretability](https://scikit-learn.org/stable/inspection.html)

---

### 配套檔案與實作輸出總覽

| 檔案類型 | 檔案名稱 | 核心涵蓋內容與產物路徑 |
|---------|---------|----------------------|
| **教學講義** | `Unit14_Model_Evaluation_Overview.md` | 完整評估指標、CV 技巧、偏差-方差、統計檢定、可解釋性與三份實作完整解讀 |
| **實作 Notebook 1** | `Unit14_Model_Comparison.ipynb` | 11 模型 × 10,000 筆反應器數據比較、學習／驗證曲線與統計檢定（輸出：`outputs/P3_Unit14_Model_Comparison/`） |
| **實作 Notebook 2** | `Unit14_Model_Interpretability_Basics.ipynb` | 樹特徵重要性、Permutation Importance、1D/2D 物理單位 PDP（輸出：`outputs/P3_Unit14_Model_Interpretability_Basics/`） |
| **實作 Notebook 3** | `Unit14_Model_Selection_Pipeline.ipynb` | `ColumnTransformer` + `Pipeline` 零洩漏建模、模型持久化與新工況推論（輸出：`outputs/P3_Unit14_Model_Selection_Pipeline/`） |
| **超參數調優專題** | `Unit14_Hyperparameter_Tuning.md` | 搭配 GridSearch / GridSearch_v2 / Bayesian (Optuna) Notebooks 延伸學習 |
| **課堂作業** | `Unit14_Homework.ipynb` | 綜合模型評估、調參、統計檢定與模型選擇報告實作 |

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit14 模型評估與選擇 (Model Evaluation and Selection)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-26

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---

**下一單元**：Part 4 深度學習 - Unit15 DNN(MLP) 模型

