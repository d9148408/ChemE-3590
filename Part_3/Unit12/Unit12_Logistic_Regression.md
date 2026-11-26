# Unit12 邏輯迴歸 | Logistic Regression

> **最後更新**：2026-11-23

---

## 學習目標

本節課將深入學習**邏輯迴歸 (Logistic Regression)** 模型，這是機器學習中最基礎且應用最廣泛的機率型分類方法。完成本節課後，您將能夠：

- 理解邏輯迴歸的數學原理、對數勝算比 (Log-Odds) 與勝算比 (Odds Ratio) 之物理解釋
- 掌握 Sigmoid 函數的數學性質、對稱性與導數推導
- 理解對數損失 (Log Loss / Binary Cross-Entropy) 與最大似然估計 (MLE) 之關聯，以及 L1 / L2 正則化目標函數
- 熟練使用 `scikit-learn` 的 `LogisticRegression` 建立二元分類模型並解讀模型參數
- 評估分類器的排序能力 (ROC-AUC / PR-AUC) 與機率校準品質 (Log Loss / Brier Score)
- 依據化工製程誤判成本調整決策閾值，並理解邏輯迴歸的優勢、限制與適用場景

---

## 1. 邏輯迴歸基本概念

### 1.1 什麼是邏輯迴歸？

**邏輯迴歸 (Logistic Regression)** 雖然名稱中含有「迴歸」二字，但本質上是一種**監督式分類模型**，主要用於**二元分類 (Binary Classification)** 問題（亦可透過 Softmax 或 One-vs-Rest 擴展至多元分類）。它透過 Sigmoid 函數將特徵的線性組合轉換為 $[0, 1]$ 區間的類別機率值。

邏輯迴歸預測樣本屬於正類 (Class 1) 的條件機率為：

$$
P(y = 1 \mid \mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}
$$

其中：
- $\mathbf{x} = [x_1, x_2, \ldots, x_n]^T$ ：輸入特徵向量（例如反應溫度、壓力、催化劑濃度等）
- $\mathbf{w} = [w_1, w_2, \ldots, w_n]^T$ ：特徵權重向量
- $b$ ：截距項 / 偏置項 (Intercept / Bias)
- $y \in \{0, 1\}$ ：二元類別標籤（0 為負類／反應失敗，1 為正類／反應成功）

### 1.2 從線性迴歸到邏輯迴歸

線性迴歸直接以特徵的線性組合預測連續實數：

$$
\hat{y} = \mathbf{w}^T \mathbf{x} + b \in (-\infty, +\infty)
$$

若直接用線性迴歸預測二元類別，輸出值可能小於 0 或大於 1，無法解釋為機率，且對極端異常值極為敏感。邏輯迴歸引入 **Sigmoid 函數** 作為連結函數 (Link Function)，將無界的線性分數 $z = \mathbf{w}^T \mathbf{x} + b$ 壓縮映射至 $(0, 1)$ 機率區間：

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

因此模型輸出的正類預測機率為：

$$
\hat{p} = P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b)
$$

### 1.3 決策邊界 (Decision Boundary)

給定一個決策閾值 $\tau$ （預設 $\tau = 0.5$ ），分類規則定義為：

$$
\hat{y} = \begin{cases}
1 & \text{if } P(y = 1 \mid \mathbf{x}) \geq \tau \\
0 & \text{if } P(y = 1 \mid \mathbf{x}) < \tau
\end{cases}
$$

當 $\tau = 0.5$ 時，條件 $P(y = 1 \mid \mathbf{x}) = 0.5$ 等價於：

$$
\mathbf{w}^T \mathbf{x} + b = 0
$$

這在 $n$ 維特徵空間中定義了一個**線性超平面 (Linear Hyperplane)** 作為決策邊界。若在化工應用中將閾值調整為 $\tau \neq 0.5$ ，決策邊界則平行平移為 $\mathbf{w}^T \mathbf{x} + b = \ln\left(\frac{\tau}{1-\tau}\right)$ 。

---

## 2. Sigmoid 函數與數學性質

### 2.1 Sigmoid 函數定義

Sigmoid 函數（又稱為邏輯函數, Logistic Function）之數學定義為：

$$
\sigma(z) = \frac{1}{1 + e^{-z}} = \frac{e^z}{1 + e^z}
$$

其形狀呈現平滑的「S」型單調遞增曲線，在 $z = 0$ 處 $\sigma(0) = 0.5$ 且斜率達到最大值 $0.25$ 。

### 2.2 Sigmoid 函數的重要性質

#### 性質 1：值域嚴格位於 $(0, 1)$

$$
\lim_{z \to -\infty} \sigma(z) = 0, \quad \lim_{z \to +\infty} \sigma(z) = 1
$$

因此 Sigmoid 函數可將任意實數映射到合法的機率區間，且隨 $z$ 嚴格單調遞增。

#### 性質 2：點對稱性

$$
\sigma(-z) = 1 - \sigma(z)
$$

證明：

$$
\sigma(-z) = \frac{1}{1 + e^{z}} = \frac{1}{1 + e^{z}} \cdot \frac{e^{-z}}{e^{-z}} = \frac{e^{-z}}{e^{-z} + 1} = 1 - \frac{1}{1 + e^{-z}} = 1 - \sigma(z)
$$

這代表正類與負類機率之和必然恆為 1，且 $P(y = 0 \mid \mathbf{x}) = 1 - \sigma(z) = \sigma(-z)$ 。

#### 性質 3：導數形式優雅

$$
\frac{d\sigma(z)}{dz} = \sigma(z) \cdot (1 - \sigma(z))
$$

證明：

$$
\frac{d\sigma(z)}{dz} = \frac{d}{dz}\left(\frac{1}{1 + e^{-z}}\right) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z) \cdot (1 - \sigma(z))
$$

此性質使梯度計算與類神經網路反向傳播（Backpropagation）的推導極為簡潔高效。

### 2.3 勝算 (Odds)、對數勝算比 (Log-Odds) 與勝算比 (Odds Ratio)

**勝算 (Odds)** 定義為事件發生機率與不發生機率之比值：

$$
\mathrm{Odds} = \frac{P(y = 1 \mid \mathbf{x})}{P(y = 0 \mid \mathbf{x})} = \frac{P(y = 1 \mid \mathbf{x})}{1 - P(y = 1 \mid \mathbf{x})}
$$

將 Sigmoid 函數代入後可得：

$$
\mathrm{Odds} = \frac{\sigma(z)}{1 - \sigma(z)} = \frac{\frac{1}{1 + e^{-z}}}{\frac{e^{-z}}{1 + e^{-z}}} = e^z = e^{\mathbf{w}^T \mathbf{x} + b}
$$

兩邊取自然對數，即得**對數勝算比 (Log-Odds / Logit)**：

$$
\mathrm{logit}(p) = \ln(\mathrm{Odds}) = \ln\left(\frac{P(y = 1 \mid \mathbf{x})}{1 - P(y = 1 \mid \mathbf{x})}\right) = z = \mathbf{w}^T \mathbf{x} + b
$$

**權重係數的工程物理解讀（勝算比, Odds Ratio）**：
當其他特徵保持不變，僅將第 $j$ 個特徵 $x_j$ 增加 1 個單位（若經 `StandardScaler` 標準化，則為增加 1 個標準差）時，對數勝算比增加 $w_j$ ，而成功勝算將乘上**勝算比倍率**：

$$
\mathrm{OR}_j = \frac{\mathrm{Odds}(x_j + 1)}{\mathrm{Odds}(x_j)} = e^{w_j}
$$

- 若 $w_j > 0$ ，則 $\mathrm{OR}_j > 1$ ，表示提高特徵 $x_j$ 會增加正類（成功）的勝算；
- 若 $w_j < 0$ ，則 $\mathrm{OR}_j < 1$ ，表示提高特徵 $x_j$ 會降低正類的勝算；
- 若 $w_j = 0$ ，則 $\mathrm{OR}_j = 1$ ，表示該特徵對分類無影響。

---

## 3. 損失函數：對數損失 (Log Loss) 與正則化

### 3.1 為什麼不使用均方誤差 (MSE)？

若在邏輯迴歸中採用均方誤差作為損失函數：

$$
L_{\mathrm{MSE}}(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left(y_i - \sigma(\mathbf{w}^T \mathbf{x}_i + b)\right)^2
$$

由於外層複合了非線性 Sigmoid 函數， $L_{\mathrm{MSE}}$ 對於參數 $(\mathbf{w}, b)$ 屬於**非凸函數 (Non-convex)**，存在多個局部極小值與平坦梯度區，導致梯度下降難以保證收斂至全域最佳解。

### 3.2 對數損失函數 (Log Loss / Binary Cross-Entropy)

邏輯迴歸採用**對數損失函數 (Log Loss)**，在資訊理論中亦稱為**二元交叉熵 (Binary Cross-Entropy)**。對於單筆樣本 $(y, \hat{p})$ ：

$$
L(y, \hat{p}) = -\left[y \ln(\hat{p}) + (1 - y) \ln(1 - \hat{p})\right]
$$

其中 $\hat{p} = P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b)$ 。對整個包含 $m$ 筆樣本的訓練集取平均，可得經驗風險目標函數：

$$
J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i)\right]
$$

重要性質： $J(\mathbf{w}, b)$ 對 $(\mathbf{w}, b)$ 為**嚴格凸函數 (Convex)**，因此任何局部極小值即為全域最佳解。

### 3.3 對數損失的直觀理解

對數損失可依真實標籤拆解為兩種情況：

- **情況 1：真實標籤 $y = 1$ （反應成功）**

$$
L = -\ln(\hat{p})
$$

  - 當 $\hat{p} \to 1$ （預測正確且信心高），損失 $\to 0$
  - 當 $\hat{p} \to 0$ （高信心誤判），損失 $\to +\infty$

- **情況 2：真實標籤 $y = 0$ （反應失敗）**

$$
L = -\ln(1 - \hat{p})
$$

  - 當 $\hat{p} \to 0$ （預測正確且信心高），損失 $\to 0$
  - 當 $\hat{p} \to 1$ （高信心誤判），損失 $\to +\infty$

由此可見，對數損失會**嚴厲懲罰「高信心卻預測錯誤」的樣本**，同時驅動模型輸出經過良好校準的真實機率。

### 3.4 最大似然估計 (Maximum Likelihood Estimation, MLE)

對數損失並非憑空構造，而是直接源自**伯努利分佈的最大似然估計**。假設訓練樣本彼此獨立同分佈 (i.i.d.)，則給定參數下觀測到整個資料集的似然函數為：

$$
\mathcal{L}(\mathbf{w}, b) = \prod_{i=1}^{m} P(y_i \mid \mathbf{x}_i; \mathbf{w}, b) = \prod_{i=1}^{m} \hat{p}_i^{y_i} (1 - \hat{p}_i)^{1 - y_i}
$$

取自然對數將連乘轉為連加，得到**對數似然函數 (Log-Likelihood)**：

$$
\ln \mathcal{L}(\mathbf{w}, b) = \sum_{i=1}^{m} \left[y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i)\right]
$$

**最大化對數似然**等價於**最小化平均負對數似然**，亦即最小化對數損失 $J(\mathbf{w}, b)$ 。

### 3.5 梯度推導與正則化目標函數

利用鏈鎖律與 $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ ，可推得 $J(\mathbf{w}, b)$ 對權重與截距的偏導數：

$$
\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} (\hat{p}_i - y_i) x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{p}_i - y_i)
$$

寫成向量形式：

$$
\nabla_{\mathbf{w}} J = \frac{1}{m} \mathbf{X}^T (\hat{\mathbf{p}} - \mathbf{y})
$$

為防止高維特徵或有限樣本下產生過擬合， `scikit-learn` 實際最佳化的是**正則化損失函數**（其中 $C > 0$ 為正則化強度的倒數）：

- **L2 正則化 (Ridge)**：

$$
\min_{\mathbf{w}, b} \ \frac{1}{2} \|\mathbf{w}\|_2^2 + C \sum_{i=1}^{m} \left[-y_i \ln(\hat{p}_i) - (1 - y_i) \ln(1 - \hat{p}_i)\right]
$$

- **L1 正則化 (Lasso)**：

$$
\min_{\mathbf{w}, b} \ \|\mathbf{w}\|_1 + C \sum_{i=1}^{m} \left[-y_i \ln(\hat{p}_i) - (1 - y_i) \ln(1 - \hat{p}_i)\right]
$$

當 $C$ 越小時，懲罰項相對權重越大，係數被壓縮得越劇烈（L1 甚至會將不重要特徵係數精確壓為 0 以進行特徵選擇，而 L2 則是平滑縮減所有權重）。

---

## 4. scikit-learn 中的 LogisticRegression

### 4.1 基本使用方法

```python
from sklearn.linear_model import LogisticRegression

# 建立模型
model = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, random_state=42)

# 訓練模型
model.fit(X_train_scaled, y_train)

# 預測類別與機率
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]
```

### 4.2 重要參數詳解

#### 4.2.1 正則化相關參數

- **`penalty`**（預設 `'l2'` ）：
  - `'l1'` ：L1 正則化 (Lasso)，可產生稀疏權重並進行特徵選擇
  - `'l2'` ：L2 正則化 (Ridge)，平滑縮減權重，為最常用之標準選擇
  - `'elasticnet'` ：L1 與 L2 混合正則化（需搭配 `solver='saga'` 與 `l1_ratio` ）
  - `None` ：關閉正則化（注意： `scikit-learn` 1.2 起以 `None` 取代舊版字串 `'none'` ）
- **`C`**（預設 `1.0` ）：
  - 正則化強度的**倒數**（ $C = 1/\lambda$ ）
  - $C$ 越小：正則化越強，模型權重越接近 0（偏差增大、變異降低）
  - $C$ 越大：正則化越弱，越接近無正則化之最大似然估計
- **`l1_ratio`**（僅用於 `'elasticnet'` ）：L1 懲罰所佔比例，範圍 $[0, 1]$ 。

#### 4.2.2 優化演算法參數

- **`solver`**（預設 `'lbfgs'` ）：
  - `'lbfgs'` ：有限記憶體擬牛頓法，收斂快，適用於中小型資料集，支援 `'l2'` 與 `None`
  - `'liblinear'` ：座標下降法，適合小型資料集與二元分類，支援 `'l1'` 與 `'l2'`
  - `'newton-cg'` / `'newton-cholesky'` ：二階牛頓法，支援 `'l2'` 與 `None`
  - `'sag'` ：隨機平均梯度法，適合大型資料集，支援 `'l2'` 與 `None`
  - `'saga'` ：改良隨機平均梯度法，支援所有正則化類型（含 `'l1'` 與 `'elasticnet'` ），適合大型資料集
- **`max_iter`**（預設 `100` ）：最大迭代次數；若出現 `ConvergenceWarning` ，應先確認特徵已標準化並調高 `max_iter` 。

#### 4.2.3 多元分類與類別不平衡參數

- **多元分類機制**：處理 3 類以上分類時，可採用多項式 Softmax 迴歸（Multinomial Cross-Entropy）或 One-vs-Rest (OvR) 策略（註： `scikit-learn` 1.5+ 已逐步棄用 `multi_class` 參數並預設採用 Multinomial）。
- **`class_weight`**（預設 `None` ）：
  - `None` ：各類別權重相同
  - `'balanced'` ：自動依樣本頻率反比賦予權重，特別適用於化工異常偵測等少數類問題：

$$
w_k = \frac{n_{\mathrm{samples}}}{n_{\mathrm{classes}} \times n_{\mathrm{samples}, k}}
$$

  - 自訂字典：例如 `{0: 1, 1: 3}` 表示正類誤判懲罰為負類的 3 倍。

### 4.3 模型屬性與預測方法

```python
# 模型屬性
print(f"權重係數 (coef_)     : {model.coef_}")       # shape: (1, n_features) for binary
print(f"截距項 (intercept_)  : {model.intercept_}")  # shape: (1,)
print(f"實際迭代次數 (n_iter_): {model.n_iter_}")
print(f"類別標籤 (classes_)  : {model.classes_}")

# 預測方法
y_pred = model.predict(X_test_scaled)                    # 預測類別 (預設閾值 0.5)
y_proba = model.predict_proba(X_test_scaled)             # 各類別機率，每列總和為 1
y_log_proba = model.predict_log_proba(X_test_scaled)     # 對數機率
y_decision = model.decision_function(X_test_scaled)      # 線性決策分數 z = w^T x + b
```

---

## 5. 化工領域應用場景

### 5.1 產品品質合格判定

- **工程問題**：依製程操作與原料檢驗參數，即時預測最終產品是否符合規格（Spec）。
- **常見特徵**：反應溫度、壓力、滯留時間、原料純度、進料配比、催化劑用量。
- **目標變數**：合格 (1) / 不合格 (0)。
- **核心價值**：權重係數與勝算比具備高度可解釋性，可輔助製程工程師鎖定影響良率的關鍵控制變數。

### 5.2 化學反應成功預測

- **工程問題**：於實驗設計或中試放大前，評估給定反應條件能否達到目標轉化率。
- **常見特徵**：反應物莫耳比、反應溫度與壓力、催化劑濃度、反應時間、溶劑性質。
- **目標變數**：達標成功 (1) / 未達標失敗 (0)。
- **核心價值**：預篩高成功機率操作窗口，減少無效試車與原料浪費。

### 5.3 設備異常與安全預警

- **工程問題**：結合 DCS 感測訊號偵測泵浦、壓縮機或反應器是否進入異常工況。
- **常見特徵**：溫差、壓降、流量波動、馬達電流、振動頻譜特徵。
- **目標變數**：正常 (0) / 異常 (1)（常搭配 `class_weight='balanced'` 與低決策閾值降低漏報風險）。

### 5.4 批次製程等級預測

- **工程問題**：在批次反應中段即預測該批產品是否可達 A 級品標準，提早介入補救。
- **核心價值**：結合機率輸出與不確定區間 (例如 $0.4 \leq \hat{p} \leq 0.6$ ) 觸發人工複檢或取樣分析。

---

## 6. 完整實作案例：化學反應成功預測

本節對應實作檔案 [`Unit12_Logistic_Regression.ipynb`](Unit12_Logistic_Regression.ipynb)，完整重現 500 筆模擬催化反應批次資料之建模、評估、正則化路徑與決策閾值最佳化流程。

### 6.1 問題描述

某化工廠進行催化反應批次生產，目標是依給定操作條件預測該批次能否達成目標轉化率（ `success = 1` ）。

- **輸入特徵（5 個獨立均勻抽樣之製程變數）**：
  - `temperature` ：反應溫度（150–250 °C）
  - `pressure` ：反應壓力（5–30 bar）
  - `catalyst_concentration` ：催化劑濃度（0.01–0.10 mol/L）
  - `reactant_ratio` ：反應物莫耳比（1.0–3.0）
  - `reaction_time` ：反應時間（2–10 h）
- **目標變數**：
  - `success` ：二元類別（ `1` = 反應成功達標， `0` = 反應未達標失敗）

### 6.2 數據生成與探索

真實對數勝算比設定為五項製程參數之單調正向線性組合加上高斯雜訊 $\varepsilon \sim \mathcal{N}(0, 2^2)$ ：

$$
z = 0.05(T - 200) + 0.15(P - 15) + 50(C_{\mathrm{cat}} - 0.055) + 0.8(R - 2.0) + 0.3(t - 6) + \varepsilon
$$

```python
n_samples = 500
SEED = 42
np.random.seed(SEED)

temperature = np.random.uniform(150, 250, n_samples)
pressure = np.random.uniform(5, 30, n_samples)
catalyst_concentration = np.random.uniform(0.01, 0.1, n_samples)
reactant_ratio = np.random.uniform(1.0, 3.0, n_samples)
reaction_time = np.random.uniform(2, 10, n_samples)

linear_combination = (
    0.05 * (temperature - 200) +            # 提高溫度有利於加快反應速率
    0.15 * (pressure - 15) +                # 提高壓力有利於正向推動反應
    50 * (catalyst_concentration - 0.055) + # 提高催化劑濃度增加活性位點
    0.8 * (reactant_ratio - 2.0) +          # 提高反應物比例有利於提高轉化率
    0.3 * (reaction_time - 6) +             # 延長反應時間提升反應完成度
    np.random.normal(0, 2, n_samples)       # 模擬不可控製程雜訊與量測誤差
)

probability = 1 / (1 + np.exp(-linear_combination))
success = (probability > 0.5).astype(int)
```

**實測數據集摘要**（500 筆樣本、6 個欄位）：

| 特徵變數 | 均值 (Mean) | 標準差 (Std) | 最小值 (Min) | 中位數 (50%) | 最大值 (Max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `temperature` (°C) | 199.8562 | 29.8688 | 150.5062 | 201.3164 | 249.2965 |
| `pressure` (bar) | 17.0488 | 7.1373 | 5.1158 | 16.7955 | 29.9929 |
| `catalyst_concentration` (mol/L) | 0.0566 | 0.0267 | 0.0104 | 0.0586 | 0.0999 |
| `reactant_ratio` | 1.9930 | 0.5740 | 1.0064 | 2.0178 | 2.9967 |
| `reaction_time` (h) | 5.9987 | 2.2865 | 2.0125 | 5.9681 | 9.9635 |

- **類別分佈**：失敗 ( `0` ) **235 筆 (47.00%)**、成功 ( `1` ) **265 筆 (53.00%)**。由於壓力均勻分佈中心 17.5 bar 高於公式參考點 15 bar（平均貢獻 $+0.15 \times 2.5 = +0.375$ ），使整體成功率略高於 50%，兩類比例相當平衡，無需額外過採樣或類別加權。

### 6.3 數據視覺化與探索性分析

繪製分層直方圖與圓餅圖時，務必使用 `df['success'].value_counts().sort_index()` 確保索引依 `0`（Failure）在前、`1`（Success）在後排序，避免標籤與數值錯置。

```python
success_counts = df['success'].value_counts().sort_index()
pie_labels = [f"Failure (n={success_counts[0]})", f"Success (n={success_counts[1]})"]
ax.pie(success_counts.values, labels=pie_labels, autopct='%1.1f%%',
       colors=['#D9534F', '#2E8B57'], startangle=90)
```

#### 圖 1：特徵類別分佈圖與類別比例圓餅圖

![特徵類別分佈與類別比例圓餅圖](outputs/P3_Unit12_Logistic_Regression/figs/feature_distributions.png)

**圖表解讀**：
- **單調正向趨勢明顯**：在 `Temperature`（> 200 °C）、`Pressure`（> 18 bar）與 `Catalyst Conc.`（> 0.06 mol/L）三個關鍵變數上，綠色（成功）柱體隨參數值升高明顯增加、紅色（失敗）柱體集中在低數值區間，完全符合單調線性對數勝算比機制。
- **次要變數趨勢較緩和**：`Reactant Ratio` 與 `Reaction Time` 在高值端亦呈現綠色略多於紅色的傾向，但兩類重疊程度較大，顯示其單獨區分力弱於溫壓與催化劑。
- **類別平衡（右下圓餅圖）**：`Success (n=265)` 佔 **53.0%**、`Failure (n=235)` 佔 **47.0%**，屬於均衡二元分類問題。

#### 圖 2：特徵相關性熱圖

![特徵相關性熱圖](outputs/P3_Unit12_Logistic_Regression/figs/correlation_heatmap.png)

**圖表解讀**：
- **無多重共線性**：五個操作特徵彼此之間的皮爾森相關係數皆接近 0（最大僅為 `catalyst_concentration` 與 `reaction_time` 之 $|r| = 0.10$ ），確保邏輯迴歸權重估計高度穩定且各自獨立可解釋。
- **與目標變數 `success` 之正相關排序**：
  1. `temperature` ： **$r = 0.3721$**
  2. `pressure` ： **$r = 0.3631$**
  3. `catalyst_concentration` ： **$r = 0.3282$**
  4. `reaction_time` ： **$r = 0.1888$**
  5. `reactant_ratio` ： **$r = 0.1153$**
  所有特徵皆與反應成功呈正相關，且前三名明顯主導反應結果。

### 6.4 數據預處理

採用 80% / 20% 分層抽樣 (`stratify=y`) 切分為 **訓練集 400 筆**（Success = 212, Failure = 188, 成功率 53.00%）與 **測試集 100 筆**（Success = 53, Failure = 47, 成功率 53.00%），並僅於訓練集擬合 `StandardScaler` 後轉換訓練與測試集，防止資料洩漏。

**標準化器 (StandardScaler) 於訓練集估計之參數與標準化範圍**：

| 特徵變數 | 訓練集均值 $\mu_j$ | 訓練集標準差 $\sigma_j$ | 標準化 Min | 標準化 Max |
| :--- | :---: | :---: | :---: | :---: |
| `temperature` | 200.3284 | 30.2445 | -1.6473 | +1.6191 |
| `pressure` | 16.7772 | 7.2119 | -1.6170 | +1.8325 |
| `catalyst_concentration` | 0.0575 | 0.0268 | -1.7590 | +1.5799 |
| `reactant_ratio` | 2.0115 | 0.5707 | -1.7539 | +1.7204 |
| `reaction_time` | 5.9900 | 2.2501 | -1.7677 | +1.7566 |

標準化後，五個不同物理單位的特徵全數對齊至均值 `0.0000`、標準差 `1.0013`（分母 $N-1$ ），不僅加速 `lbfgs` 收斂，更讓標準化權重係數可直接比較影響力大小。

### 6.5 基礎模型訓練與參數解讀

以預設 L2 正則化設定（ `penalty='l2'`, `C=1.0`, `solver='lbfgs'` ）進行擬合，模型僅經 **6 次迭代** 即完全收斂。標準化空間截距為 $b_{\mathrm{std}} = 0.1968$ （對應所有特徵取訓練均值時之基準成功機率 $\sigma(0.1968) = 54.91\%$ ），還原至原始物理尺度之截距為 $b_{\mathrm{raw}} = -15.6280$ 。

**基礎模型標準化權重、勝算比 (Odds Ratio) 與還原物理係數對照表**：

| 排名 | 特徵變數 | 標準化權重 $w_j$ | 勝算比 $\mathrm{OR}_j = e^{w_j}$ （每 +1 SD） | 還原物理係數 $w_j / \sigma_j$ | 真實生成係數（參考） |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `temperature` | **+1.1977** | **3.31×** | +0.0396 / °C | 0.0500 / °C |
| 2 | `pressure` | **+1.1721** | **3.23×** | +0.1625 / bar | 0.1500 / bar |
| 3 | `catalyst_concentration` | **+0.9355** | **2.55×** | +34.9504 / (mol/L) | 50.0000 / (mol/L) |
| 4 | `reactant_ratio` | **+0.5325** | **1.70×** | +0.9330 / ratio | 0.8000 / ratio |
| 5 | `reaction_time` | **+0.4799** | **1.62×** | +0.2133 / h | 0.3000 / h |

**工程解讀**：
- **溫度與壓力為首要關鍵因子**：溫度每提高 1 個標準差（約 +30.2 °C），反應成功勝算提升 **3.31 倍**；壓力每提高 1 個標準差（約 +7.2 bar），成功勝算提升 **3.23 倍**；催化劑濃度每提高 1 個標準差（約 +0.027 mol/L），成功勝算提升 **2.55 倍**。
- **物理尺度還原與雜訊衰減效應 (Attenuation)**：還原後的物理係數方向與量級均忠實反映真實生成模型；因資料內含 $\mathcal{N}(0, 2^2)$ 不可控雜訊與 L2 正則化微幅收縮，部分估計係數略小於無雜訊之理論真值，屬統計上正常現象。

### 6.6 模型預測與測試集前 10 筆結果

邏輯迴歸同時提供類別預測 (`predict`)、正類機率 (`predict_proba`) 與線性對數勝算比 (`decision_function`)，滿足關係 $\hat{p} = \sigma(z)$ 。測試集前 10 筆樣本實測結果如下：

| 樣本索引 | 實際標籤 (`Actual`) | 預測標籤 (`Predicted`) | 成功機率 $\hat{p}$ | 決策分數 $z$ | 判定情形 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 1 | 1 | 0.9580 | +3.1264 | 高信心正確 (TP) |
| 1 | 0 | 0 | 0.2862 | -0.9138 | 正確 (TN) |
| 2 | 1 | 1 | 0.7725 | +1.2224 | 正確 (TP) |
| 3 | 0 | 0 | 0.0851 | -2.3755 | 高信心正確 (TN) |
| 4 | 0 | 0 | 0.0577 | -2.7940 | 高信心正確 (TN) |
| 5 | 1 | 1 | 0.5816 | +0.3293 | 邊界正確 (TP) |
| 6 | 0 | 0 | 0.3433 | -0.6487 | 正確 (TN) |
| 7 | 0 | 0 | 0.4861 | -0.0555 | 緊鄰邊界正確 (TN) |
| 8 | 1 | 0 | 0.3461 | -0.6364 | 假陰性 (FN) |
| 9 | 1 | 1 | 0.5108 | +0.0434 | 緊鄰邊界正確 (TP) |

觀察樣本 7（ $\hat{p} = 0.4861$ ）與樣本 9（ $\hat{p} = 0.5108$ ）位於決策邊界 $z \approx 0$ 附近，這類樣本最容易受到反應雜訊影響，在化工實務中可標記為「需複查灰色地帶」。

### 6.7 模型全面評估

**基礎模型 (`C=1.0, penalty='l2', solver='lbfgs'`) 量化評估總表**：

| 評估指標 | 訓練集 (n=400) | 測試集 (n=100) | 工程解讀 |
| :--- | :---: | :---: | :--- |
| 準確率 (`Accuracy`) | 0.7800 | **0.8200** | 測試表現略優於訓練，無過擬合現象 |
| `ROC-AUC` | 0.8778 | **0.8876** | 接近 0.90，具備優異正負樣本排序能力 |
| `PR-AUC` (`Average Precision`) | — | **0.9034** | 精確率－召回率曲線下面積超過 0.90 |
| 對數損失 (`Log Loss`) | 0.4330 | **0.4238** | 遠低於隨機猜測基準 $\ln 2 \approx 0.6931$ ，機率校準優良 |
| `Brier Score` | — | **0.1362** | 遠低於基準 0.25，預測機率與實際頻率貼合 |

**測試集分類報告 (`classification_report`)**：

| 類別 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Failure (0) | 0.7959 | 0.8298 | 0.8125 | 47 |
| Success (1) | 0.8431 | 0.8113 | 0.8269 | 53 |
| **Accuracy / Macro Avg** | **0.8195** | **0.8206** | **0.8197** | **100** |

**混淆矩陣拆解**：
- **TN = 39**（實際失敗、預測失敗，失敗召回率 82.98%）
- **FP = 8**（假陽性 / Type I Error：誤判會成功而投料，假陽性率 17.02%，帶來原料與工時浪費）
- **FN = 10**（假陰性 / Type II Error：誤判會失敗而放棄可行批次，假陰性率 18.87%，帶來機會成本）
- **TP = 43**（實際成功、預測成功，成功召回率 81.13%）

### 6.8 評估結果視覺化

#### 圖 3：混淆矩陣熱圖（計數與列標準化召回率）

![混淆矩陣熱圖](outputs/P3_Unit12_Logistic_Regression/figs/confusion_matrix.png)

**圖表解讀**：
- 左右雙圖分別呈現原始樣本計數（TN=39, FP=8, FN=10, TP=43）與各真實類別的列標準化召回率（Failure 82.98%、Success 81.13%）。
- 兩類別正確率差距不到 2 個百分點，顯示預設閾值 0.50 下模型對正負類預測高度均衡，沒有偏袒單一類別。

#### 圖 4：測試集 ROC 曲線與 Youden's J 最佳操作點

![ROC 曲線](outputs/P3_Unit12_Logistic_Regression/figs/roc_curve.png)

**圖表解讀**：
- 藍色實線明顯向左上角弓起，**ROC-AUC = 0.8876**，意即任意隨機抽取 1 筆成功批次與 1 筆失敗批次，模型給予成功批次更高機率的機會高達 **88.76%**。
- 紅點標示最大化 Youden's J 統計量（ $J = \mathrm{TPR} - \mathrm{FPR}$ ）之截點：**閾值 = 0.61**（ $\mathrm{TPR} = 0.75$ 、 $\mathrm{FPR} = 0.11$ ），若目標是嚴格控管假陽性投料風險，可參考此高閾值操作點。

#### 圖 5：測試集預測機率分佈圖

![預測機率分佈圖](outputs/P3_Unit12_Logistic_Regression/figs/probability_distribution.png)

**圖表解讀**：
- 實際失敗樣本（紅色）高度集中於低機率區（0.00–0.40），峰值位於 0.00–0.10；實際成功樣本（綠色）高度集中於高機率區（0.60–1.00），最高峰落在 0.95–1.00。
- 兩群分佈呈現清晰的雙峰分離結構，重疊區主要落在 **0.30–0.55** 之間（即受高斯雜訊影響之邊界樣本）。

#### 圖 6：特徵重要性（標準化權重係數與勝算比）

![特徵重要性長條圖](outputs/P3_Unit12_Logistic_Regression/figs/feature_importance.png)

**圖表解讀**：
- 五項特徵全數為正向影響（綠色長條），重要性依序為：**`temperature` (1.1977, OR=3.31×) > `pressure` (1.1721, OR=3.23×) > `catalyst_concentration` (0.9355, OR=2.55×) > `reactant_ratio` (0.5325, OR=1.70×) > `reaction_time` (0.4799, OR=1.62×)**。
- **製程優化啟示**：反應溫度與反應壓力是最具槓桿效應的控制參數，優先提升溫壓與催化劑用量比單純拉長反應時間更具生產效益。

### 6.9 代表性化工操作條件推論分析

為了具體呈現模型在現場操作決策的推論方式，我們輸入三組由低至高的典型反應條件進行預測：

| 測試案例 | 溫度 (°C) | 壓力 (bar) | 催化劑 (mol/L) | 莫耳比 | 時間 (h) | 對數勝算比 $z$ | 勝算 ($\mathrm{Odds}$) | 成功機率 $\hat{p}$ | 模型判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1 (低條件)** | 180.0 | 10.0 | 0.030 | 1.5 | 4.0 | -3.5734 | 0.0281 | **2.73%** | Failure (0) |
| **Case 2 (基準中心)** | 200.0 | 15.0 | 0.055 | 2.0 | 6.0 | -0.2019 | 0.8172 | **44.97%** | Failure (0) |
| **Case 3 (高條件)** | 220.0 | 20.0 | 0.080 | 2.5 | 8.0 | +3.1696 | 23.7981 | **95.97%** | Success (1) |

**深度觀察**：為何 Case 2（理論生成公式之 $z = 0$ 基準點）預測成功機率為 **44.97%** 而略低於 50%？因為均勻抽樣的壓力樣本均值（16.78 bar）高於基準點 15.0 bar，故當輸入 15.0 bar 時其標準化值為負（ $-0.246$ SD），再加上有限樣本抽樣變異，使估計機率落在 45% 附近——這正好示範了在操作邊界附近進行機率判讀與不確定性管理的重要性。

### 6.10 超參數調整與正則化路徑分析

以 5-Fold `GridSearchCV` 系統性掃描 $C \in \{0.001, 0.01, 0.1, 1, 10, 100\}$ 與 `penalty` $\in \{\text{'l1'}, \text{'l2'}\}$ （固定 `solver='liblinear'` 、 `scoring='roc_auc'` ），共 12 組候選模型、60 次擬合。

#### 圖 7：超參數調整曲線與 L1 / L2 正則化權重路徑

![超參數調整與正則化路徑圖](outputs/P3_Unit12_Logistic_Regression/figs/hyperparameter_tuning.png)

**5-Fold 交叉驗證 ROC-AUC 實測表**：

| $C$ 值 | L1 正則化 (Mean CV AUC) | L2 正則化 (Mean CV AUC) | 物理與數學現象說明 |
| :---: | :---: | :---: | :--- |
| 0.001 | 0.5000 | **0.8755** | L1 將全數 5 個係數壓為 0（退化為隨機）；L2 等比縮小係數，保留排序 |
| 0.01 | 0.5000 | 0.8752 | L1 仍全數歸零；L2 維持 0.875+ 高排序能力 |
| 0.1 | 0.8725 | 0.8738 | L1 啟動非零特徵（先釋放溫、壓、催化劑），兩者表現迅速靠攏 |
| 1.0 | 0.8742 | 0.8744 | L1 與 L2 係數皆穩定收斂，排序表現幾乎一致 |
| 10.0 | 0.8744 | 0.8744 | 正則化極弱，趨近無正則化最大似然估計 (MLE) |
| 100.0 | 0.8744 | 0.8744 | 係數進入平台區，無進一步變化 |

**關鍵教學洞見：排序能力 (ROC-AUC) vs 機率校準 (Log Loss)**

| 模型設定 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Log Loss | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`L2, C=1.0, lbfgs`)** | 0.8200 | 0.8431 | 0.8113 | 0.8269 | 0.8876 | 0.9034 | **0.4238** | **0.1362** |
| **GridSearch Best (`L2, C=0.001, liblinear`)** | 0.8200 | 0.8431 | 0.8113 | 0.8269 | **0.8924** | **0.9094** | 0.6576 | 0.2323 |

觀察上表可得一個在實務中極易被忽略的重要現象：
1. `GridSearchCV` 以 `roc_auc` 選出的最佳參數為 **`C=0.001, penalty='l2'`**，在測試集上的 ROC-AUC 確實微升至 **0.8924**（+0.0048）、PR-AUC 升至 **0.9094**，且 Accuracy 維持 **0.8200**。
2. 然而在如此強的 L2 懲罰下，五個權重被壓縮至 `0.029–0.069`（不到原係數的 6%），所有樣本的預測機率都被過度壓向 `0.50` 附近，導致 **Test Log Loss 由 0.4238 大幅惡化至 0.6576**（幾乎接近隨機猜測的 0.6931），**Brier Score 也從 0.1362 惡化至 0.2323**！
3. **工程選型建議**：若僅需依機率做「排序排名」（例如篩選前 20% 最高成功機率配方），`C=0.001` 表現極佳；但若化工系統需要**真實可信的機率數值**以執行成本導向閾值決策或風險量化，則應選用機率校準優良的 **`C=1.0` 基礎模型**（或將 `GridSearchCV` 的評分標準改設為 `scoring='neg_log_loss'` ）。

### 6.11 決策閾值最佳化與化工誤判成本分析

延續機率校準優良的基礎模型 (`C=1.0`)，我們設定典型不對稱化工決策成本：**假陽性成本 `FP_COST = 100`**（無效投料之原料與能耗損失）、**假陰性成本 `FN_COST = 500`**（錯失高產值合格批次之機會損失），掃描決策閾值 $\tau \in [0.05, 0.95]$ 。

#### 圖 8：Precision / Recall / F1 與成本導向決策閾值分析

![決策閾值與誤判成本最佳化圖](outputs/P3_Unit12_Logistic_Regression/figs/threshold_analysis.png)

**三種操作閾值策略實測對照**：

| 策略 | 決策閾值 $\tau$ | Accuracy | Precision | Recall | F1-Score | FP | FN | 總誤判成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **預設閾值** | 0.50 | 0.8200 | 0.8431 | 0.8113 | 0.8269 | 8 | 10 | 5,800 |
| **最高 F1 閾值** | **0.41** | 0.8200 | 0.7966 | 0.8868 | **0.8393** | 12 | 6 | 4,200 (-27.6%) |
| **最低總成本閾值** | **0.20** | 0.7000 | 0.6420 | **0.9811** | 0.7761 | 29 | 1 | **3,400 (-41.4%)** |

**實務意義**：當漏報（FN）代價是誤報（FP）的 5 倍時，將決策閾值從預設 `0.50` 下調至 **`0.20`**，可將假陰性由 10 件大幅降至僅 **1 件**（Recall 高達 **98.11%**），總誤判成本由 5,800 降至 **3,400**（**節省 41.4%**）。若希望在不犧牲過多精確率的前提下取得均衡折衷，**$\tau = 0.41$** 則同時將 F1-Score 提升至 **0.8393** 並節省 **27.6%** 成本。

### 6.12 實作產物總覽

執行 [`Unit12_Logistic_Regression.ipynb`](Unit12_Logistic_Regression.ipynb) 後，於 `outputs/P3_Unit12_Logistic_Regression/` 自動輸出以下完整產物：

| 類別 | 檔案相對路徑 | 說明 |
| :--- | :--- | :--- |
| **視覺化圖表** | `figs/feature_distributions.png` | 5 特徵類別直方圖與修正後之類別平衡圓餅圖 |
| **視覺化圖表** | `figs/correlation_heatmap.png` | 皮爾森特徵相關係數熱圖 |
| **視覺化圖表** | `figs/confusion_matrix.png` | 原始計數與列標準化混淆矩陣雙圖 |
| **視覺化圖表** | `figs/roc_curve.png` | ROC 曲線與 Youden's J 最佳操作點 |
| **視覺化圖表** | `figs/probability_distribution.png` | 測試集正負類預測機率雙峰分佈圖 |
| **視覺化圖表** | `figs/feature_importance.png` | 標準化權重係數與勝算比 (OR) 長條圖 |
| **視覺化圖表** | `figs/hyperparameter_tuning.png` | C 值 vs CV ROC-AUC 與 L1/L2 正則化權重路徑雙圖 |
| **視覺化圖表** | `figs/threshold_analysis.png` | Precision/Recall/F1 與不對稱成本閾值最佳化雙圖 |
| **訓練模型** | `models/logistic_regression_baseline.pkl`, `logistic_regression_best.pkl`, `scaler.pkl` | 基礎模型、GridSearch 模型與標準化器 |
| **量化報表** | `model_comparison.csv`, `feature_coefficients.csv`, `threshold_analysis.csv`, `lr_summary.json` | 完整評估指標、係數表、閾值掃描表與互動網頁 JSON |

---

## 7. 邏輯迴歸的優勢與限制

### 7.1 優勢

1. **高度可解釋性**：標準化權重與勝算比 ( $\mathrm{OR}_j = e^{w_j}$ ) 可直接量化每個化工變數對反應成功率的邊際影響。
2. **計算與收斂高效**：嚴格凸目標函數保證全域最佳解，本案例僅 6 次迭代即收斂，極適合即時線上軟感測器 (Soft Sensor) 部署。
3. **自然機率輸出**：輸出的條件機率可直接搭配不對稱成本矩陣調整決策閾值，並劃出需人工複檢之灰色地帶。
4. **彈性正則化支援**：L1 支援高維感測器變數篩選，L2 有效抑止共線性與過擬合。
5. **理論基礎完備**：直接連結最大似然估計與廣義線性模型 (GLM)，可進行信賴區間與顯著性檢定。

### 7.2 限制

1. **線性決策邊界限制**：在原始特徵空間僅能劃出超平面邊界，面對環狀、XOR 或複雜非線性反應曲面時擬合能力不足（可藉多項式與交互項特徵工程改善）。
2. **對極端異常值敏感**：未清理的感測器漂移或離群值可能明顯拉偏權重與截距。
3. **多重共線性影響係數解讀**：若兩個製程變數高度共線（如相鄰塔板溫度），個別係數符號與量級可能變得不穩定（需搭配 L2 正則化或主成分分析）。
4. **類別極度不平衡時偏向多數類**：需搭配 `class_weight='balanced'` 、調整決策閾值或改以 PR-AUC 評估。

### 7.3 適用場景與模型選擇指南

| 情境 | 是否優先使用邏輯迴歸 | 建議策略 |
| :--- | :---: | :--- |
| 需要明確製程參數解釋與法規審查 | **強烈建議** | 作為基準模型並報告標準化係數與勝算比 |
| 資料量適中、特徵近似線性可分 | **強烈建議** | 搭配標準化與 L2 正則化 (`C=1.0`) |
| 需依成本動態調整警報門檻 | **強烈建議** | 以 `neg_log_loss` 校準機率後再尋優閾值 |
| 存在強烈非線性交互作用（如反應失控區） | 作為基準對照 | 改採多項式邏輯迴歸、RBF-SVM 或梯度提升樹 |

---

## 8. 化工實務技巧

### 8.1 特徵工程擴展非線性能力

```python
from sklearn.preprocessing import PolynomialFeatures

# 1. 加入二次項與交互項（捕捉最佳操作溫度峰值或溫壓耦合效應）
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_train_scaled)

# 2. 領域知識衍生特徵（例如反應動力學無因次組合或對數濃度）
X['temp_pressure'] = X['temperature'] * X['pressure']
X['log_catalyst'] = np.log(X['catalyst_concentration'] + 1e-8)
```

### 8.2 模型收斂與校準診斷

1. **確認收斂**：檢查 `model.n_iter_[0] < model.max_iter` ；若未收斂，先確認是否漏做 `StandardScaler` 。
2. **同時監控 ROC-AUC 與 Log Loss**：如第 6.10 節實證所示，單看 ROC-AUC 可能誤選過度正則化（如 `C=0.001` ）而損害機率校準；建議同時檢查 Log Loss 與 Brier Score。
3. **邊界樣本人工複檢**：對預測機率落在 $[0.40, 0.60]$ 的批次啟動實驗室取樣覆核，兼顧自動化效率與製程安全。

---

## 9. 總結

本單元系統性地學習了**邏輯迴歸 (Logistic Regression)** 的數學理論與化工實務流程：

### 核心概念回顧

1. **模型本質**：以線性對數勝算比 $z = \mathbf{w}^T \mathbf{x} + b$ 搭配 Sigmoid 函數 $\sigma(z) = \frac{1}{1 + e^{-z}}$ 輸出合法機率值，構成線性決策邊界。
2. **理論基礎**：最小化二元交叉熵（對數損失）等價於最大似然估計 (MLE)，具備嚴格凸性與簡潔梯度。
3. **實作案例成果（化學反應成功預測）**：
   - 500 筆平衡批次資料（成功 53.0% / 失敗 47.0%），特徵間無共線性（ $|r| \leq 0.10$ ）。
   - 基礎模型 (`L2, C=1.0, lbfgs`) 僅 6 次迭代即收斂，測試集達 **Accuracy = 82.00%**、**ROC-AUC = 0.8876**、**PR-AUC = 0.9034**、**Log Loss = 0.4238**、**Brier Score = 0.1362**。
   - 關鍵操作因子依序為：**溫度 ($w=1.1977$, $\mathrm{OR}=3.31\times$ ) > 壓力 ($w=1.1721$, $\mathrm{OR}=3.23\times$ ) > 催化劑濃度 ($w=0.9355$, $\mathrm{OR}=2.55\times$ ) > 反應物比例 ($w=0.5325$, $\mathrm{OR}=1.70\times$ ) > 反應時間 ($w=0.4799$, $\mathrm{OR}=1.62\times$ )**。
   - 5-Fold `GridSearchCV` 揭示排序指標與校準指標之差異： `C=0.001` 雖使 Test ROC-AUC 微升至 **0.8924**，但 Test Log Loss 惡化至 **0.6576**，實務上需依「排名」或「機率決策」目標選擇 `C` 值。
   - 依不對稱成本（FP=100, FN=500）將決策閾值由 `0.50` 下調至 **`0.20`**，可將總誤判成本由 5,800 降至 **3,400（節省 41.4%）**；均衡 F1 最佳閾值則為 **`0.41`**（F1 = **0.8393**）。

### 下一步學習

完成邏輯迴歸後，建議進一步探索非線性與集成式分類模型以進行效能對照：
- **Unit12_Support_Vector_Classification**：利用核函數 (RBF Kernel) 處理非線性邊界
- **Unit12_Decision_Tree_Classifier**：建立直觀的階層式製程規則
- **Unit12_Gaussian_Naive_Bayes**：探索生成式機率分類器
- **Unit12_Gradient_Boosting_Classifier**：透過梯度提升樹極大化複雜製程之分類準確度

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Logistic Regression 邏輯迴歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
