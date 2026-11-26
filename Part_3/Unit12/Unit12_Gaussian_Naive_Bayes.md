# Unit12 高斯樸素貝氏分類器 (Gaussian Naive Bayes Classifier)

## 1. 前言

高斯樸素貝氏分類器（Gaussian Naive Bayes, GNB）是一種基於貝氏定理（Bayes' Theorem）的機率分類器。與決策樹、隨機森林、梯度提升等基於空間分割規則的演算法不同，樸素貝氏分類器從生成式機率模型（Generative Probabilistic Model）的角度來刻畫數據，透過估計每個類別下特徵的條件機率密度函數來推算後驗機率並完成分類。

在化學工程領域，GNB 特別適合用於：
- **快速線上篩選**：當需要在毫秒等級即時判斷操作條件是否處於安全／成功視窗時
- **初步異常診斷**：快速監控高頻製程感測器串流是否進入異常狀態
- **特徵弱相關系統**：當特徵來自不同物理量測機制、條件相關性較低時
- **小樣本與邊緣部署**：僅需估計極少數統計參數，在資料受限或嵌入式控制器（PLC / 邊緣端）上皆能穩定運作

本章節將深入探討 GNB 的數學原理、實作方法、機率校準與閾值調控技巧，以及在化工反應成功率預測中的完整實證分析。

---

## 2. 貝氏定理基礎

### 2.1 貝氏定理（Bayes' Theorem）

貝氏定理描述了在觀察到新證據 $B$ 的情況下，如何由先驗信念更新對事件 $A$ 的後驗機率：

$$
P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}
$$

其中：
- $P(A|B)$ ：後驗機率（Posterior Probability）——在觀察到證據 $B$ 後，事件 $A$ 發生的機率
- $P(B|A)$ ：似然度（Likelihood）——在事件 $A$ 發生的條件下，觀察到證據 $B$ 的機率
- $P(A)$ ：先驗機率（Prior Probability）——在觀察證據前，事件 $A$ 發生的基礎機率
- $P(B)$ ：邊際機率（Marginal Probability / Evidence）——觀察到證據 $B$ 的總機率，扮演正規化常數角色

### 2.2 在分類問題中的應用

在分類任務中，給定一筆包含 $n$ 個特徵的樣本向量 $\mathbf{X} = (x_1, x_2, \dots, x_n)$ ，我們希望求得該樣本屬於類別 $C_k$ 的後驗機率：

$$
P(C_k | \mathbf{X}) = \frac{P(\mathbf{X} | C_k) \cdot P(C_k)}{P(\mathbf{X})}
$$

其中分母 $P(\mathbf{X}) = \sum_{m} P(\mathbf{X} | C_m) P(C_m)$ 對所有候選類別皆相同（正規化常數），因此在比較各類別的相對機率大小時可省略分母：

$$
P(C_k | \mathbf{X}) \propto P(\mathbf{X} | C_k) \cdot P(C_k)
$$

最終的最大後驗機率（Maximum A Posteriori, MAP）分類決策為：

$$
\hat{y} = \arg\max_{k} P(C_k) \cdot P(\mathbf{X} | C_k)
$$

---

## 3. 樸素貝氏的「樸素」假設

### 3.1 特徵條件獨立假設

直接估計高維聯合條件機率分佈 $P(x_1, x_2, \dots, x_n | C_k)$ 往往面臨「維度災難」。樸素貝氏分類器的「樸素（Naive）」體現在其核心簡化假設：**在給定類別 $C_k$ 的條件下，所有特徵彼此條件獨立**。

對任意兩個不同特徵 $x_i$ 與 $x_j$ （ $i \neq j$ ）：

$$
P(x_i, x_j | C_k) = P(x_i | C_k) \cdot P(x_j | C_k)
$$

推廣至全部 $n$ 個特徵後，聯合似然度可分解為各單變數條件機率之連乘積：

$$
P(\mathbf{X} | C_k) = P(x_1, x_2, \dots, x_n | C_k) = \prod_{i=1}^{n} P(x_i | C_k)
$$

代入 MAP 決策式，即得樸素貝氏分類準則：

$$
\hat{y} = \arg\max_{k} P(C_k) \prod_{i=1}^{n} P(x_i | C_k)
$$

### 3.2 為什麼稱為「樸素」？為何仍有效？

在真實化工製程中，特徵之間往往存在物理與化學耦合關係，使條件獨立假設並不嚴格成立，例如：
- **溫度與壓力**：在密閉反應器或氣液平衡系統中受熱力學狀態方程式約束
- **pH 值與離子濃度**：受酸鹼解離平衡常數直接關聯
- **反應時間、溫度與轉化率**：透過阿瑞尼士（Arrhenius）動力學高度耦合

儘管如此，樸素貝氏分類器在實務上往往仍具良好分類排序能力，原因包括：
1. **大幅降低參數估計複雜度**：以二元離散特徵為例，聯合分佈需估計 $2^n - 1$ 個參數，獨立假設將其降為僅 $n$ 個參數；對連續高斯特徵而言，則將 $n \times n$ 完整共變異數矩陣簡化為僅含 $n$ 個對角線變異數項，極不易過擬合。
2. **分類排序對機率絕對值具容忍度**：即使特徵相關造成後驗機率估計偏離真實值，只要正確類別仍維持最高的相對排序，分類結果與 ROC-AUC 依然可以保持高水準。
3. **極致的線性運算效率**：訓練與預測皆為線性特徵複雜度 $O(n \times k)$ 。

---

## 4. 高斯樸素貝氏（Gaussian Naive Bayes）

### 4.1 高斯分佈假設

當特徵為**連續數值變數**時，Gaussian Naive Bayes 假設在給定類別 $C_k$ 下，每個特徵 $x_i$ 服從一維常態分佈（高斯分佈） $\mathcal{N}(\mu_{ik}, \sigma_{ik}^2)$ ：

$$
p(x_i | C_k) = \frac{1}{\sqrt{2\pi\sigma_{ik}^2}} \exp\left(-\frac{(x_i - \mu_{ik})^2}{2\sigma_{ik}^2}\right)
$$

其中：
- $\mu_{ik}$ ：類別 $C_k$ 中特徵 $x_i$ 的平均值
- $\sigma_{ik}^2$ ：類別 $C_k$ 中特徵 $x_i$ 的變異數

### 4.2 參數估計（訓練階段）

GNB 屬於解析封閉解（Closed-form）訓練模型，完全無需迭代梯度下降，僅需單次掃描訓練集估計以下三組參數：

#### (1) 類別先驗機率 $P(C_k)$

$$
P(C_k) = \frac{N_k}{N}
$$

其中 $N_k$ 為類別 $C_k$ 的訓練樣本數， $N$ 為總訓練樣本數。

#### (2) 類別條件均值 $\mu_{ik}$

$$
\mu_{ik} = \frac{1}{N_k} \sum_{j: y_j = C_k} x_{ij}
$$

#### (3) 類別條件變異數 $\sigma_{ik}^2$

$$
\sigma_{ik}^2 = \frac{1}{N_k} \sum_{j: y_j = C_k} (x_{ij} - \mu_{ik})^2
$$

### 4.3 對數後驗預測與二次決策邊界（推論階段）

對新樣本 $\mathbf{X}_{\mathrm{new}} = (x_1, x_2, \dots, x_n)$ ，其未正規化後驗機率為：

$$
P(C_k | \mathbf{X}_{\mathrm{new}}) \propto P(C_k) \prod_{i=1}^{n} \frac{1}{\sqrt{2\pi\sigma_{ik}^2}} \exp\left(-\frac{(x_i - \mu_{ik})^2}{2\sigma_{ik}^2}\right)
$$

為避免多個小機率密度連乘造成浮點數下溢（Numerical Underflow），實務上取自然對數將連乘轉為連加：

$$
\log P(C_k | \mathbf{X}_{\mathrm{new}}) \propto \log P(C_k) + \sum_{i=1}^{n} \left[-\frac{1}{2}\log(2\pi\sigma_{ik}^2) - \frac{(x_i - \mu_{ik})^2}{2\sigma_{ik}^2}\right]
$$

最終預測類別為：

$$
\hat{y} = \arg\max_{k} \left\{ \log P(C_k) - \frac{1}{2} \sum_{i=1}^{n} \left[\log(2\pi\sigma_{ik}^2) + \frac{(x_i - \mu_{ik})^2}{\sigma_{ik}^2}\right] \right\}
$$

> **幾何直覺**：在二分類問題中，令 $\log P(C_1 | \mathbf{X}) = \log P(C_0 | \mathbf{X})$ ，由於各類別的變異數 $\sigma_{i1}^2$ 與 $\sigma_{i0}^2$ 一般不相等，展開後為關於各特徵 $x_i$ 的**二次方程式**（不含交叉項 $x_i x_j$ ）。因此 GNB 的決策邊界是一組**軸對齊的二次曲面（Quadratic Surface，如超橢圓、拋物面或雙曲面）**；若兩類別變異數完全相等，才退化為線性超平面。

---

## 5. 化學工程應用場景

### 5.1 適合使用 GNB 的情況

#### (1) 高頻即時線上監控
在連續製程控制（DCS / SCADA）中，若每秒需對數千筆感測器讀值進行初步異常告警，GNB 的 $O(n \times k)$ 預測複雜度可於亞毫秒內完成推論：

```python
from sklearn.naive_bayes import GaussianNB
import numpy as np

# 假設每秒收集 1000 筆感測器數據（5 個連續特徵）
gnb = GaussianNB()
gnb.fit(X_train_scaled, y_train)

# 毫秒級批次推論
predictions = gnb.predict(sensor_data_scaled)
abnormal_count = np.sum(predictions == 0)
```

#### (2) 特徵相對獨立的感測系統
當製程變數來自彼此獨立的量測迴路或弱相關操作參數時，條件獨立假設的誤差最小，GNB 能以極低複雜度達成高準確率。

#### (3) 小樣本與資源受限部署
GNB 每增加一個特徵與類別，僅需多儲存 2 個浮點數（均值與變異數）：
- 決策樹／隨機森林：需要較多樣本支撐深層節點分割，模型檔案較大
- GNB：數十至上百筆樣本即可穩定估計，模型體積僅數百 Bytes 至數 KB，易於移植至嵌入式 PLC 或微控制器

#### (4) 需要風險分級與兩階段篩選的場景
GNB 直接輸出後驗機率估計值，可搭配風險分級門檻進行差異化處置：

```python
proba = gnb.predict_proba(X_new_scaled)
p_success = proba[0, 1]
print(f"預測成功機率: {p_success:.2%}")

# 依據校準後的風險門檻分級處置
if p_success >= 0.50:
    print("高信心成功：可直接放行批次操作")
elif p_success >= 0.30:
    print("邊緣不確定區：轉交 Random Forest / 工程師複核")
else:
    print("高風險失敗：建議調整溫度與壓力設定點")
```

### 5.2 不適合單獨使用 GNB 的情況

#### (1) 特徵高度共線或存在強烈交互效應
當反應成敗高度依賴特徵間的非線性乘積或協同條件（例如「高溫且高壓同時滿足」）時，條件獨立假設會使 GNB 的準確率顯著落後於樹狀集成模型。

#### (2) 嚴重偏態、重尾或多峰分佈特徵
若單一類別內的特徵呈現明顯偏態或多峰結構，單一高斯分佈將無法貼合真實密度。
**改善策略**：
- 使用 Box-Cox 或 Yeo-Johnson 轉換（ `PowerTransformer` ）使特徵趨近常態分佈
- 改採核密度估計（KDE）貝氏分類器或樹狀模型

#### (3) 複雜非線性與分段矩形邊界
GNB 僅能建構軸對齊二次曲面邊界，對於具有多段折線或交錯矩形操作視窗的製程規則，表達能力不及決策樹族模型。

---

## 6. scikit-learn 中的 GaussianNB 實作

### 6.1 基本用法

```python
from sklearn.naive_bayes import GaussianNB

# 建立模型
gnb = GaussianNB()

# 訓練模型
gnb.fit(X_train_scaled, y_train)

# 類別預測與機率預測
y_pred = gnb.predict(X_test_scaled)
y_proba = gnb.predict_proba(X_test_scaled)
```

### 6.2 核心超參數

#### `priors` （array-like, shape `(n_classes,)` ）
- **預設值**： `None` （自動依訓練集各類別比例計算經驗先驗 $N_k / N$ ）
- **功能**：手動指定各類別先驗機率 $P(C_k)$ ，總和須為 1
- **使用時機**：具備明確領域先驗、面臨類別不平衡，或希望依錯分代價調整保守程度時

```python
# 手動調整類別先驗機率（例如降低多數類先驗以提升成功召回率）
gnb = GaussianNB(priors=[0.60, 0.40])
```

#### `var_smoothing` （float）
- **預設值**： `1e-9`
- **功能**：在所有類別與特徵的變異數上加入極小平滑項，避免零變異數導致除以零或對數發散
- **數學定義**：

$$
\sigma_{ik}^2 \leftarrow \sigma_{ik}^2 + \mathrm{var\_smoothing} \times \max_{m} \mathrm{Var}(x_m)
$$

其中 $\max_m \mathrm{Var}(x_m)$ 為訓練資料中所有特徵的最大變異數。

```python
# 當特徵變異數極小或雜訊偏高時，可適度放大平滑項
gnb = GaussianNB(var_smoothing=1e-5)
```

### 6.3 訓練後模型屬性

```python
print("類別標籤 (classes_):", gnb.classes_)
print("類別先驗機率 (class_prior_):", gnb.class_prior_)
print("各類別特徵均值 (theta_):\n", gnb.theta_)
print("各類別特徵變異數 (var_):\n", gnb.var_)
```

---

## 7. GNB 與其他分類器比較

### 7.1 與決策樹（Decision Tree）比較

| 特性 | Gaussian Naive Bayes | Decision Tree |
| :--- | :--- | :--- |
| **模型複雜度** | $O(n \times k)$ 個參數 | $O(\mathrm{nodes})$ 個分裂節點 |
| **訓練速度** | 極快（單次線性掃描） | 快（對數線性排序分裂） |
| **預測速度** | 極快（ $O(n \times k)$ ） | 快（ $O(\log(\mathrm{nodes}))$ ） |
| **決策邊界** | 平滑二次曲面（軸對齊） | 軸平行階梯狀矩形分割 |
| **特徵相關性** | 假設條件獨立 | 可透過多層分裂捕捉交互作用 |
| **小樣本穩定性** | 高（低變異、不易過擬合） | 易過擬合（需剪枝控制） |
| **可解釋性** | 機率與分佈統計解釋 | 明確 IF-THEN 規則路徑 |
| **分佈假設** | 假設類別條件常態分佈 | 無參數分佈假設 |

#### 決策邏輯差異示例

**Decision Tree（硬性規則切分）**：
```text
IF Temperature > 330°C AND Temperature <= 370°C AND Pressure >= 2.0 bar THEN Success
```

**Gaussian NB（機率密度相乘）**：
```text
P(Success | T=350, P=3.0, ...) ∝ P(Success) × p(T=350 | Success) × p(P=3.0 | Success) × ...
```

### 7.2 與隨機森林（Random Forest）比較

| 特性 | Gaussian Naive Bayes | Random Forest |
| :--- | :--- | :--- |
| **模型架構** | 單一生成式機率模型 | 多棵決策樹 Bagging 集成 |
| **特徵重要性** | 透過均值差與變異數比間接判讀 | 內建 Gini / Permutation 重要性 |
| **非線性建模能力** | 弱（二次曲面） | 強（複雜非線性邊界） |
| **訓練耗時（本案）** | 亞毫秒級（~0.0009 s） | 百毫秒級（~0.186 s） |
| **記憶體佔用** | 極低（< 1 KB 核心參數） | 中高（儲存上百棵樹結構） |
| **對離群值敏感度** | 較敏感（均值與變異數易受拉偏） | 較穩健（基於分位切分） |

### 7.3 與梯度提升（Gradient Boosting）比較

| 特性 | Gaussian Naive Bayes | Gradient Boosting |
| :--- | :--- | :--- |
| **學習機制** | 單次統計參數估計 | 序列殘差梯度修正 |
| **主要超參數數** | 1–2 個（ `var_smoothing` , `priors` ） | 10+ 個（學習率、樹數、深度等） |
| **調參成本** | 極低（幾乎開箱即用） | 較高（須交叉驗證防過擬合） |
| **線上增量學習** | 原生支援 `partial_fit()` | 不直接支援單筆線上更新 |
| **適用場景定位** | 即時基線、初篩與串流監控 | 離線高精度決策與優化 |

---

## 8. GNB 的優勢與限制

### 8.1 核心優勢

#### (1) 極快的訓練與推論速度
- **訓練**：僅需一次遍歷樣本累計一階矩（總和）與二階矩（平方和），時間複雜度 $O(N \times n)$ 。
- **預測**：對每筆樣本計算 $k$ 個類別的對數高斯密度，時間複雜度 $O(n \times k)$ 。

#### (2) 極低的記憶體需求
- 核心模型只需儲存 $2 \times n \times k$ 個均值／變異數浮點數與 $k$ 個先驗機率，極度適合邊緣端部署。

#### (3) 原生增量學習能力（Online / Streaming Learning）
GNB 內建 `partial_fit()` 方法，透過遞推更新公式直接以新批次修正均值與變異數，無需保存歷史資料：

```python
gnb = GaussianNB()
# 初始批次須指定所有可能類別
gnb.partial_fit(X_batch1, y_batch1, classes=np.array([0, 1]))

# 後續串流批次即時更新
gnb.partial_fit(X_batch2, y_batch2)
gnb.partial_fit(X_batch3, y_batch3)
```

#### (4) 連續機率輸出與彈性風險門檻
GNB 直接提供每個類別的後驗機率排序分數，方便針對不同製程風險調整決策閾值。但須注意：**當條件獨立或高斯假設不成立時，原始機率可能出現系統性偏差（如過度極端或低估正類），實務上應以校準曲線與 Brier Score 檢驗，必要時進行機率校準**。

#### (5) 理論上自然容忍部分特徵缺失
在推論階段，若個別感測器暫時斷訊導致 $x_3$ 缺失，機率模型可直接在連乘中略過該特徵項（邊際化處理）：

$$
P(C_k | x_1, x_2, x_4) \propto P(C_k) \cdot p(x_1 | C_k) \cdot p(x_2 | C_k) \cdot p(x_4 | C_k)
$$

### 8.2 主要限制

#### (1) 特徵條件獨立假設過強
在存在多變數協同效應（如溫度–壓力–催化劑交互作用）的反應系統中，忽略特徵相關性會造成分類準確率上限低於樹狀集成模型。

#### (2) 高斯分佈假設未必成立
實際製程數據在個別類別下可能呈現均勻分佈、雙峰分佈（如失敗發生於過冷與過熱兩側）、嚴重偏態或重尾分佈，導致單峰高斯曲線擬合失真。

#### (3) 二次曲面決策邊界表達力受限
GNB 無法直接切出複雜的分段矩形或多區塊不連通區域。

#### (4) 特徵尺度與平滑項的交互影響
雖然從數學上來說，各特徵獨立進行單調線性縮放不會改變原始 GNB 的分類結果，但在 `scikit-learn` 中 `var_smoothing` 係乘上所有特徵的**最大變異數** $\max_m \mathrm{Var}(x_m)$ 作為全域平滑量。若特徵尺度相差懸殊（例如溫度數百 °C 與催化劑 0.1 wt%），小尺度特徵將承受過大平滑量，因此實務上仍建議先做標準化。

---

## 9. 資料前處理與調校建議

### 9.1 特徵標準化

標準化可消除量綱差異，使 `var_smoothing` 均勻作用於所有特徵，並讓 `theta_` 與 `var_` 在同一尺度下直接比較區分力：

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 9.2 偏態分佈常態化轉換

若特徵呈現強烈偏態，可先使用 Yeo-Johnson（支援負值與零值）或 Box-Cox（僅限正值）轉換：

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method='yeo-johnson')
X_train_transformed = pt.fit_transform(X_train)
X_test_transformed = pt.transform(X_test)
```

### 9.3 類別不平衡與先驗／閾值調整

當類別比例失衡或誤報／漏報成本不對稱時，有兩種等效的調控手段：
1. **調整模型先驗 `priors`** ：直接改寫貝氏公式中的 $\log P(C_k)$ 截距項。
2. **調整預測機率決策閾值（Threshold Tuning）** ：固定訓練好的模型，依 ROC 曲線與 F1 曲線選擇最佳門檻 $\tau$ 。

```python
# 方式 A：調整先驗機率
gnb_adj = GaussianNB(priors=[0.60, 0.40])

# 方式 B：調整決策閾值（例如由 0.50 降至 0.35）
y_pred_custom = (gnb.predict_proba(X_test_scaled)[:, 1] >= 0.35).astype(int)
```

---

## 10. 模型評估指標

### 10.1 準確率（Accuracy）

$$
\mathrm{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

當類別不平衡時，單看準確率容易掩蓋少數類別（如成功反應或罕見異常）的漏判問題，必須搭配以下指標綜合判斷。

### 10.2 精確率（Precision）、召回率（Recall）與特異度（Specificity）

- **精確率（Precision）**：預測為成功中，實際真的成功的比例

$$
\mathrm{Precision} = \frac{TP}{TP + FP}
$$

- **召回率（Recall / Sensitivity）**：實際成功案例中，被模型正確找出的比例

$$
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

- **特異度（Specificity）**：實際失敗案例中，被模型正確擋下的比例

$$
\mathrm{Specificity} = \frac{TN}{TN + FP}
$$

在化工實務上：
- **安全／成本優先（高 Precision）**：不願冒險投料執行會失敗或具風險的昂貴批次（最小化 $FP$ ）。
- **產能／探索優先（高 Recall）**：希望盡可能發掘可行操作條件或不錯過任何異常警訊（最小化 $FN$ ）。

### 10.3 F1 分數

精確率與召回率的調和平均數，適合類別不平衡下的綜合權衡：

$$
F_1 = 2 \times \frac{\mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}
$$

### 10.4 ROC-AUC 與 Brier Score

- **ROC-AUC**：量測模型在所有閾值下的正負樣本排序能力（1.0 為完美排序，0.5 為隨機猜測），不受單一決策閾值影響。
- **Brier Score**：量測預測機率與真實二元標籤之間的均方誤差，數值越低代表機率校準越精準：

$$
\mathrm{Brier\ Score} = \frac{1}{N} \sum_{j=1}^{N} \left(\hat{p}_j - y_j\right)^2
$$

---

## 11. 超參數調整與機率校準策略

### 11.1 `var_smoothing` 網格搜尋

```python
from sklearn.model_selection import GridSearchCV
import numpy as np

param_grid = {'var_smoothing': np.logspace(-10, -1, 20)}
grid_search = GridSearchCV(
    GaussianNB(), param_grid, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)
print("Best var_smoothing:", grid_search.best_params_)
print("Best 5-Fold CV score:", grid_search.best_score_)
```

### 11.2 類別先驗 `priors` 敏感度掃描

透過掃描不同先驗組合（如經驗先驗、平衡先驗 `[0.50, 0.50]` 、微調先驗 `[0.60, 0.40]` 與 `[0.40, 0.60]` ），可量化觀察 Precision 與 Recall 之間的位移。

### 11.3 事後機率校準（Post-hoc Calibration）

若校準曲線偏離 45° 對角線，可使用 `CalibratedClassifierCV` 進行 Platt Scaling（ `method='sigmoid'` ）或保序迴歸（ `method='isotonic'` ）修正機率偏差：

```python
from sklearn.calibration import CalibratedClassifierCV

gnb_cal = CalibratedClassifierCV(GaussianNB(), method='isotonic', cv=5)
gnb_cal.fit(X_train_scaled, y_train)
```

---

## 12. 化工案例：催化反應成功率預測

### 12.1 問題背景

延續本單元各分類演算法的共同催化反應案例，我們以 5 個關鍵操作條件預測批次反應成功（1）或失敗（0）：
- **Temperature** （反應溫度, °C）：250–450
- **Pressure** （反應壓力, bar）：1.0–5.0
- **Catalyst_Loading** （催化劑用量, wt%）：0.1–2.0
- **Reactant_Concentration** （反應物濃度, mol/L）：0.5–3.0
- **Stirring_Speed** （攪拌速度, rpm）：100–500

### 12.2 數據生成邏輯（v4.0）

使用與 Decision Tree、Random Forest、Gradient Boosting 單元完全一致的 `generate_chemical_reaction_data_v4` （ `n_samples=1000` , `noise_level=0.1` , `random_state=42` ），以確保跨模型公平比較。其成功判定由 12 分制分段計分構成（溫度 0–5 分、壓力 0–2 分、催化劑 0–2 分、三項協同加分共 +3 分、高攪拌速度 > 400 rpm 懲罰 -1 分，加入標準差 0.3 的高斯雜訊後總分 $\ge 6$ 為成功）。

### 12.3 事前模型特性預期

由於真實規則包含**多段區間跳躍**（非高斯）與**跨變數協同加分**（違反條件獨立），我們預期：
- **優勢面**：GNB 的訓練與預測速度將大幅領先樹狀模型，且不易過擬合；
- **挑戰面**：整體準確率預期低於樹狀集成模型，但透過 ROC-AUC、校準曲線與閾值分析，將能深入檢驗 GNB 在「假設部分違反」下的真實工程表現。

---

## 13. 實務設計與診斷建議

### 13.1 何時優先考慮 GNB
1. **高頻即時系統**：需要亞毫秒級推論延遲的線上監控與初步告警。
2. **資源極度受限環境**：邊緣運算節點、嵌入式 PLC 與低功耗感測器。
3. **連續串流製程**：需要 `partial_fit()` 不停機增量更新參數。
4. **快速基線模型（Baseline）**：專案初期數秒內建立下限基準。

### 13.2 混合架構與集成策略

除了作為兩階段（GNB 快速過濾 → RF/GB 精判不確定樣本）架構的第一關，GNB 亦可納入軟投票集成以提供與樹狀模型互補的平滑機率視角：

```python
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

ensemble = VotingClassifier(
    estimators=[
        ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
        ('gnb', GaussianNB())
    ],
    voting='soft'
)
ensemble.fit(X_train_scaled, y_train)
```

### 13.3 模型診斷三步驟
1. **檢視 `class_prior_` 、 `theta_` 與 `var_` **：將標準化參數還原至原始物理單位，確認學到的操作視窗是否符合化工機理。
2. **繪製特徵分佈與高斯 PDF 疊圖**：辨識哪些特徵符合單峰高斯、哪些呈雙側或多峰分佈。
3. **繪製 ROC 曲線、閾值敏感度曲線與校準曲線**：檢查是否存在機率低估或高估現象，決定是否啟用閾值最佳化或 Isotonic 校準。

---

## 14. 執行結果與深入分析

本章節完整同步 `Unit12_Gaussian_Naive_Bayes.ipynb` 使用 v4.0 數據生成函數的最新執行結果，透過 8 張視覺化圖表與完整量化指標，深入剖析 Gaussian Naive Bayes 在化工反應成功率預測中的表現、偏差成因與優化手段。

### 14.1 數據生成與分割結果

使用與 Decision Tree、Random Forest、Gradient Boosting 一致的 `generate_chemical_reaction_data_v4` （ `SEED = 42` ）：

- **數據規模**：總樣本 1,000 筆，經分層抽樣（ `stratify=y` ）切分為訓練集 **700 筆（70%）** 與測試集 **300 筆（30%）**
- **類別分佈**：
  - 總體：失敗（Class 0） **684 筆（68.40%）** 、成功（Class 1） **316 筆（31.60%）** ，不平衡比約 `2.16 : 1`
  - 訓練集：失敗 479 筆（68.43%）、成功 221 筆（31.57%）
  - 測試集：失敗 205 筆（68.33%）、成功 95 筆（31.67%）
- **特徵範圍**：Temperature `250–450 °C` 、Pressure `1.0–5.0 bar` 、Catalyst_Loading `0.1–2.0 wt%` 、Reactant_Concentration `0.5–3.0 mol/L` 、Stirring_Speed `100–500 rpm` ，並僅以訓練集擬合 `StandardScaler` 進行標準化。

---

### 14.2 模型性能總覽與四模型對比

#### 14.2.1 基本 Gaussian Naive Bayes 表現（預設閾值 0.50）

- **訓練集準確率**： **83.57%**
- **測試集準確率**： **83.00%** （訓練與測試落差僅 **0.57%** ，幾乎零過擬合）
- **測試集 ROC-AUC**： **0.9566** （排序區分能力優異）
- **訓練耗時**： **0.0009 秒（0.87 ms）**

#### 14.2.2 四種分類模型綜合比較（測試集 $n = 300$ ）

| 模型 | 測試準確率 | Precision | Recall | F1 分數 | ROC-AUC | 訓練時間 (s) | 相對 GNB 耗時 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **94.67%** | 0.9540 | 0.8737 | **0.9121** | 0.9828 | 0.1861 | 213× 慢 |
| **Gradient Boosting** | 94.00% | 0.9053 | **0.9053** | 0.9053 | **0.9864** | 0.2765 | 316× 慢 |
| **Decision Tree** | 93.67% | 0.9043 | 0.8947 | 0.8995 | 0.9658 | 0.0034 | 3.9× 慢 |
| **Gaussian NB（預設 0.50）** | 83.00% | **0.9783** | 0.4737 | 0.6383 | 0.9566 | **0.0009** | **1×（基準）** |

![四種分類模型準確率與訓練時間比較](outputs/P3_Unit12_GaussianNB/figs/model_comparison.png)

**核心洞察**：
1. **亞毫秒級訓練速度冠軍**：GNB 僅耗時 **0.87 ms** ，比 Random Forest 快 **213 倍**、比 Gradient Boosting 快 **316 倍**、比 Decision Tree 快 **3.9 倍**。
2. **最高 Precision 與優異 ROC-AUC**：雖然預設閾值 0.50 下的 Accuracy（83.00%）落後 Random Forest 11.67 個百分點，但 GNB 擁有四者最高的 **Precision（97.83%）** 與高達 **0.9566 的 ROC-AUC** （僅略低於 Decision Tree 的 0.9658）。這強烈暗示：**GNB 並非分不清好壞批次，而是預設閾值 0.50 過於嚴苛**。

---

### 14.3 分類報告與混淆矩陣

#### 14.3.1 詳細分類報告（測試集 $n = 300$ ）

```text
              precision    recall  f1-score   support

  Failed (0)       0.80      1.00      0.89       205
 Success (1)       0.98      0.47      0.64        95

    accuracy                           0.83       300
   macro avg       0.89      0.73      0.76       300
weighted avg       0.86      0.83      0.81       300
```

#### 14.3.2 混淆矩陣與詳細指標

![Gaussian Naive Bayes 混淆矩陣](outputs/P3_Unit12_GaussianNB/figs/confusion_matrix.png)

- **True Negatives (TN)**：204 筆（真實失敗且正確攔截，特異度 **99.51%** ）
- **False Positives (FP)**：僅 **1 筆**（真實失敗卻誤報成功，誤報率僅 **0.49%** ）
- **False Negatives (FN)**：**50 筆**（真實成功卻被漏判為失敗，漏判率 **52.63%** ）
- **True Positives (TP)**：45 筆（成功召回率 **47.37%** ）
- **綜合指標**：Precision = **0.9783** 、Recall = **0.4737** 、Specificity = **0.9951** 、F1 Score = **0.6383**

#### 14.3.3 錯誤模式與化工意義解讀

本案例中 GNB 的錯分比例呈現極度不對稱的 `FN : FP = 50 : 1` ：
- **極高安全性（低誤報風險）**：當模型判定「成功」時，高達 **97.83%** 的批次確實會成功（45/46），幾乎不會放行會失敗的反應條件。
- **高機會成本（高漏判風險）**：超過半數（52.6%）實際可行的操作條件遭到模型保守駁回。若用於高單價昂貴原料的安全把關，此策略相當合適；但若用於新製程條件探索，則必須透過後續介紹的閾值調控或先驗調整來釋放召回率。

---

### 14.4 學習參數與物理機制解讀

訓練完成後，GNB 的類別先驗機率為 `class_prior_ = [0.6843, 0.3157]` ，完整反映訓練集之不平衡比例。以下同時列出**標準化空間**與**還原至原始物理單位**後的各類別均值與標準差：

| 操作特徵 | Failed 均值 (標準化) | Success 均值 (標準化) | Failed 物理分佈 ( $\mu \pm \sigma$ ) | Success 物理分佈 ( $\mu \pm \sigma$ ) | 失敗／成功變異數比 | 區分力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Temperature** | -0.1172 | **+0.2540** | $342.4 \pm 67.6$ °C | **$364.3 \pm 26.9$ °C** | **6.32×** | ⭐⭐⭐⭐⭐ |
| **Pressure** | -0.0818 | **+0.1773** | $2.90 \pm 1.20$ bar | **$3.20 \pm 1.02$ bar** | 1.37× | ⭐⭐⭐⭐ |
| **Stirring_Speed** | +0.0505 | **-0.1095** | $301.4 \pm 118.5$ rpm | **$282.8 \pm 109.3$ rpm** | 1.17× | ⭐⭐⭐ |
| **Catalyst_Loading** | -0.0304 | +0.0658 | $1.03 \pm 0.58$ wt% | $1.09 \pm 0.51$ wt% | 1.31× | ⭐⭐ |
| **Reactant_Concentration** | +0.0069 | -0.0149 | $1.71 \pm 0.73$ mol/L | $1.70 \pm 0.68$ mol/L | 1.17× | ⭐ |

**關鍵物理解析**：
1. **溫度是最具決定性的控制視窗**：成功批次高度收斂於 **$364.3 \pm 26.9$ °C** （與資料生成規則中 340–380 °C 黃金溫度區間高度吻合），標準化變異數僅 `0.2092` ；反觀失敗批次橫跨低溫與高溫兩端（標準化變異數 `1.3214` ），**變異數比高達 6.32 倍**！
2. **壓力與攪拌速度方向正確**：成功批次偏好較高壓力（3.20 vs 2.90 bar）與較低攪拌速度（282.8 vs 301.4 rpm，自動學到 > 400 rpm 扣分效應）。
3. **解釋保守策略的數學根源**：由於失敗類別擁有 2.16 倍的先驗優勢，加上其餘 4 個特徵在兩類別下重疊度極高（變異數比僅 1.17–1.37 倍），只有當樣本同時落入成功類別極窄的溫度高密度核心時，對數似然比才能克服先驗門檻，因而造就極高的精確率與偏低的召回率。

---

### 14.5 機率輸出、ROC-AUC、閾值優化與校準診斷

#### 14.5.1 預測機率分佈直方圖

![預測機率分佈直方圖](outputs/P3_Unit12_GaussianNB/figs/probability_distribution.png)

由固定區間 `[0, 1]` 直方圖可見極具啟發性的現象：
- **所有測試樣本的 `P(Success)` 最大值僅為 `0.6802`** （最小值 `0.0003` 、中位數 `0.1954` ），完全沒有樣本被賦予超過 0.70 的成功機率。
- **左圖（真實成功案例， $n = 95$ ）**：正確預測（TP = 45）集中在 `0.50–0.68` ；而被誤判的 50 筆 FN 中，有高達 **46 筆** 其實緊鄰門檻（落在 `[0.25, 0.50)` 區間），其中超過一半甚至落在 `0.40–0.50` ！
- **右圖（真實失敗案例， $n = 205$ ）**：GNB 對失敗案例極有信心，絕大多數樣本的 `P(Failed)` 集中在 `0.65–1.00` ，僅有 1 筆 FP 微幅越過門檻（落在 `0.45–0.50` ）。

#### 14.5.2 ROC 曲線與 Youden's J 最佳工作點

![ROC 曲線與工作點標註](outputs/P3_Unit12_GaussianNB/figs/roc_curve.png)

- **ROC-AUC = `0.9566`** ：遠高於隨機分類器（0.50），顯示 GNB 對 300 筆測試反應的排序品質相當優異。
- 圖中紅點代表預設閾值 `0.50` （ $\mathrm{FPR} = 0.005$ , $\mathrm{TPR} = 0.474$ ），過度偏壓在曲線左下側；綠星代表 **Youden's J 最佳工作點（閾值 `0.3541` ）** ，可在 $\mathrm{FPR}$ 僅微升至 `0.078` 的前提下，將 $\mathrm{TPR}$ （Recall）一口氣拉升至 **`0.853`** ！

#### 14.5.3 決策閾值掃描與優化分析

![決策閾值敏感度分析](outputs/P3_Unit12_GaussianNB/figs/threshold_analysis.png)

| 決策閾值 $\tau$ | 測試準確率 | Precision | Recall | F1 分數 | FP (誤報) | FN (漏判) | 工程定位 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0.20 | 81.00% | 0.6284 | 0.9789 | 0.7654 | 55 | 2 | 極致探索（幾乎零漏判） |
| 0.25 | 83.33% | 0.6642 | 0.9579 | 0.7845 | 46 | 4 | 高召回初篩 |
| 0.30 | 85.67% | 0.7241 | 0.8842 | 0.7962 | 32 | 11 | 偏召回平衡 |
| **0.35（最佳）** | **90.00%** | **0.8351** | **0.8526** | **0.8438** | **16** | **14** | **最佳 Accuracy & F1 平衡點** |
| 0.40 | 89.67% | 0.8810 | 0.7789 | 0.8268 | 10 | 21 | 偏精確平衡 |
| 0.45 | 87.33% | 0.9385 | 0.6421 | 0.7625 | 4 | 34 | 穩健偏保守 |
| 0.50（預設） | 83.00% | 0.9783 | 0.4737 | 0.6383 | 1 | 50 | 高安全保守門檻 |
| 0.60 | 75.00% | 1.0000 | 0.2105 | 0.3478 | 0 | 75 | 絕對零誤報門檻 |

**重大實證發現**：完全不改變模型結構、也不增加任何運算成本，僅將決策閾值由預設 `0.50` 調整至 **`0.35`** ，GNB 的測試準確率即由 **83.00% 躍升至 90.00%（+7.00%）** ，Recall 由 **47.37% 翻倍至 85.26%** ，F1 分數由 **0.6383 飆升至 0.8438（+0.2055）** ，大幅縮短與樹狀模型的差距！

#### 14.5.4 機率校準診斷與 Isotonic 校準改善

![機率校準前後對比曲線](outputs/P3_Unit12_GaussianNB/figs/calibration_curve.png)

| 模型版本 | Brier Score (愈低愈佳) | 測試準確率 ( $\tau = 0.50$ ) | F1 分數 | 最大預測 `P(Success)` |
| :--- | :---: | :---: | :---: | :---: |
| **原始 Gaussian NB** | 0.1131 | 83.00% | 0.6383 | 0.6802 |
| **Isotonic 校準 GNB (5-Fold)** | **0.0755 (-33.2%)** | **89.33% (+6.33%)** | **0.8298 (+0.1915)** | **1.0000** |

**校準曲線深度解讀**：
- 紅色曲線（原始 GNB）在預測機率 `0.40–0.65` 區間**大幅高於 45° 完美校準虛線**——例如當模型預測成功機率約 `0.55` 時，真實成功率已高達 **96%** ！這直接證明原始 GNB 在本案例中**系統性低估正類機率**，打破了「GNB 永遠無需機率校準」的常見迷思。
- 經由 5-Fold **Isotonic Regression 校準**（藍色曲線）後，校準曲線緊貼對角線，Brier Score 大幅壓降 **33.2%** 至 `0.0755` ，即使沿用預設閾值 `0.50` 也能自動獲得 **89.33%** 準確率與 **0.8298** 的 F1 分數。

---

### 14.6 特徵分佈與高斯擬合驗證

![特徵分佈與高斯擬合曲線疊圖及區分力摘要](outputs/P3_Unit12_GaussianNB/figs/feature_distributions.png)

上圖將 5 個特徵的真實直方圖與 GNB 擬合之常態分佈 PDF 曲線疊加對比，並在右下子圖彙整標準化均值差與變異數比：

| 特徵 | Class 0 真實分佈 | Class 1 真實分佈 | 高斯假設貼合度 | 物理與統計詮釋 |
| :--- | :--- | :--- | :---: | :--- |
| **Temperature** | 雙側 U 型（避開中間） | 尖銳單峰鐘型（340–380 °C） | ⭐⭐⭐ | Class 1 高度符合高斯；Class 0 雖為雙側，但寬高斯仍成功包絡兩端並拉開 6.32 倍變異數比 |
| **Pressure** | 偏低壓區略密 | 2.5–4.0 bar 較集中 | ⭐⭐⭐ | 單變數區分力第二名（ $|\mu_1 - \mu_0| = 0.259$ ） |
| **Stirring_Speed** | 略偏高轉速 | 偏低至中轉速 | ⭐⭐ | 成功避開 > 400 rpm 懲罰區，呈反向均值偏移 |
| **Catalyst_Loading** | 近似均勻分佈 | 0.6–1.5 wt% 略微凸起 | ⭐⭐ | 兩類重疊度高，單變數貢獻有限 |
| **Reactant_Concentration** | 近似均勻分佈 | 近似均勻分佈 | ⭐ | 僅參與協同加分項，單獨看幾乎無區分力（ $|\mu_1 - \mu_0| = 0.022$ ） |

這張圖清楚呈現為何在「部分特徵近似均勻分佈、且失敗溫度呈雙側分佈」的情況下，GNB 仍能取得 `0.9566` 的高 ROC-AUC：核心動力來自 **Temperature（單峰鐘型＋6.32 倍變異數對比）與 Pressure 的強大單變數信號**。

---

### 14.7 超參數調整（ `var_smoothing` 與 `priors` ）

#### 14.7.1 `var_smoothing` 網格搜尋（5-Fold CV）

在對數空間 `np.logspace(-10, -1, 20)` 執行 5 折交叉驗證（共 100 次擬合）：
- **最佳參數**： `{'var_smoothing': 1e-10}`
- **最佳 5-Fold CV 準確率**： `0.8171`
- **測試集準確率**： `0.8300` （與預設值 `1e-9` 完全一致，改善幅度 `0.0000` ）

**原因解析**：經 `StandardScaler` 標準化後，各類別特徵變異數皆介於 `0.209–1.321` 的健康量級，加上 $10^{-9}$ 或 $10^{-10}$ 僅影響小數點後第九位，故模型對 `var_smoothing` 極度穩健、幾乎無需調參。

#### 14.7.2 類別先驗 `priors` 敏感度實測

| 先驗設定 `priors` | 測試準確率 | Precision | Recall | F1 分數 | 效果解讀 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `None`（經驗先驗 68.4% / 31.6%） | 83.00% | **0.9783** | 0.4737 | 0.6383 | 最保守，僅 1 筆誤報 |
| `[0.60, 0.40]`（適度調升成功先驗） | **89.33%** | 0.8795 | 0.7684 | **0.8202** | **最佳整體平衡（等效降低閾值）** |
| `[0.50, 0.50]`（平衡先驗） | 86.67% | 0.7477 | 0.8737 | 0.8058 | 顯著拉升召回率至 87.4% |
| `[0.40, 0.60]`（召回優先先驗） | 82.33% | 0.6458 | **0.9789** | 0.7782 | 幾乎捕捉全部成功案例（97.9%） |

從上表可印證貝氏理論：調整 `priors` 至 `[0.60, 0.40]` 與調整決策閾值至 `0.35–0.40` 具高度數學等價性，皆可將 GNB 準確率推升至 **89.33%–90.00%** ！

---

### 14.8 增量學習性能（ `partial_fit()` ）

![增量學習收斂曲線](outputs/P3_Unit12_GaussianNB/figs/incremental_learning.png)

將 700 筆訓練樣本依序切分為 5 批（每批 140 筆），逐批以 `partial_fit()` 更新模型並在固定 300 筆測試集上評估：

| Batch | 累積訓練樣本數 | 累積成功比例 | 測試準確率 | 測試 F1 | 與完整訓練差距 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 140 | 32.86% | 0.8900 | 0.7950 | +0.0600 |
| 2 | 280 | 29.29% | 0.8333 | 0.6429 | +0.0033 |
| 3 | 420 | 33.81% | 0.8567 | 0.7190 | +0.0267 |
| 4 | 560 | 31.96% | 0.8467 | 0.6892 | +0.0167 |
| **5** | **700** | **31.57%** | **0.8300** | **0.6383** | **0.0000** |

**深入統計解析**：
1. **為何 Batch 1（89.00%）反而高於完整訓練（83.00%）？**
   觀察「累積成功比例」即可洞悉關鍵：當 Batch 1 僅看 140 筆樣本時，其抽樣成功比例略高（32.86%）且小樣本估算出的溫度變異數略微偏寬，剛好抵銷了原始 GNB 系統性低估 `P(Success)` 的保守偏差，使更多邊緣成功樣本越過 0.50 門檻；到了 Batch 2 累積成功比例跌至 29.29%，模型立刻回到保守狀態（83.33%）；Batch 3 回升至 33.81% 時準確率再度升至 85.67%。
2. **數學精確收斂（Exact Online Equivalence）**：
   由於 `GaussianNB.partial_fit()` 採用精確的線上均值／變異數遞推公式（Welford / Chan 演算法），當第 5 批全部 700 筆樣本輸入完畢後，其參數與一次性 `fit()` 完全一致，測試準確率與 F1 差異皆為 **`0.0000`** ！

---

### 14.9 化工工程適用性總評與部署藍圖

| 維度 | 實證表現 | 工程評等 | 建議定位 |
| :--- | :--- | :---: | :--- |
| **推論／訓練速度** | 0.87 ms（比 RF 快 213×、比 GB 快 316×） | ⭐⭐⭐⭐⭐ | 即時 DCS/SCADA 串流監控首選 |
| **機率排序品質** | ROC-AUC = 0.9566 | ⭐⭐⭐⭐⭐ | 風險排序與兩階段分流極佳 |
| **輕量與增量學習** | 僅 22 個核心參數； `partial_fit()` 精確收斂 | ⭐⭐⭐⭐⭐ | 嵌入式邊緣節點與不停機線上更新 |
| **預設門檻分類力** | Accuracy 83.00%、Precision 97.83%、Recall 47.37% | ⭐⭐⭐ | 適合高安全把關，但探索性任務漏判多 |
| **閾值／校準後分類力** | $\tau = 0.35$ 達 **90.00%** （F1 0.8438）；校準後 89.33% | ⭐⭐⭐⭐ | 調校後已大幅逼近樹狀模型 |
| **複雜交互作用極限** | 落後 RF（94.67%）約 4.7%–11.7% | ⭐⭐ | 追求極致精度仍建議用 RF / GB |

**推薦的化工兩階段混合架構（Two-Stage Cascade）**：
```python
# Stage 1：GNB 毫秒級初篩（處理全部 100% 串流樣本）
p_succ = gnb.predict_proba(X_scaled)[:, 1]
high_conf_fail = p_succ < 0.20     # 直接攔截（FN 極低）
high_conf_succ = p_succ >= 0.55    # 直接放行（Precision 接近 100%）
uncertain_mask = (~high_conf_fail) & (~high_conf_succ)

# Stage 2：僅對落於不確定區間 [0.20, 0.55) 的邊緣樣本呼叫 Random Forest 精判
y_final = np.zeros(len(X_scaled), dtype=int)
y_final[high_conf_succ] = 1
if np.any(uncertain_mask):
    y_final[uncertain_mask] = rf_model.predict(X_scaled[uncertain_mask])
```

---

### 14.10 實驗產物總覽

執行 `Unit12_Gaussian_Naive_Bayes.ipynb` 後，所有輸出整齊歸檔於 `outputs/P3_Unit12_GaussianNB/` 目錄下：

| 類別 | 相對路徑 | 內容說明 |
| :--- | :--- | :--- |
| **視覺化圖表 (`figs/`)** | `figs/model_comparison.png` | 四種分類模型準確率與訓練時間橫條對比圖 |
| | `figs/confusion_matrix.png` | 測試集混淆矩陣（含件數與列百分比） |
| | `figs/probability_distribution.png` | 真實成功／失敗樣本的預測機率直方圖（ `[0, 1]` 統一刻度） |
| | `figs/roc_curve.png` | ROC 曲線（AUC = 0.9566）與預設 0.50 / Youden's J 0.354 工作點 |
| | `figs/threshold_analysis.png` | Accuracy、Precision、Recall、F1 隨決策閾值變化敏感度曲線 |
| | `figs/calibration_curve.png` | 原始 GNB 與 Isotonic 校準後之機率校準曲線與 Brier Score 對比 |
| | `figs/feature_distributions.png` | 5 特徵經驗分佈疊加高斯擬合曲線＋特徵區分力摘要 |
| | `figs/incremental_learning.png` | 5 批 `partial_fit()` 增量學習收斂軌跡圖 |
| **模型檔案 (`models/`)** | `models/gaussian_nb_model.pkl` | 預設參數 GaussianNB 模型 |
| | `models/gaussian_nb_best_model.pkl` | GridSearchCV 最佳 `var_smoothing` 模型 |
| | `models/gaussian_nb_calibrated_model.pkl` | 5-Fold Isotonic 機率校準 GNB 模型 |
| | `models/scaler.pkl` | 訓練集擬合之 `StandardScaler` 物件 |
| **數據報表** | `model_comparison.csv` | 四種分類模型 6 項指標與訓練耗時比較表 |
| | `threshold_analysis.csv` | 8 個關鍵決策閾值之準確率、精確率、召回率、F1、FP/FN 表 |
| | `prior_sensitivity.csv` | 4 組先驗機率配置之分類指標對照表 |
| | `incremental_learning.csv` | 5 批增量學習樣本數、累積成功率與測試表現紀錄 |
| | `gnb_summary.json` | 完整實驗指標與模型參數 JSON（供詳解投影片與互動網頁同步載入） |
| | `feature_names.txt` | 5 個輸入特徵名稱清單 |

---

## 15. 總結

### 15.1 核心要點
1. **生成式機率視角**：GNB 從貝氏定理出發，以封閉解析式估計各類別的先驗機率、均值與變異數，無須迭代訓練。
2. **假設與實證的辨證**：即使資料存在協同效應與非高斯分佈，只要關鍵特徵（如本案溫度變異數比 6.32 倍）具強大單變數信號，GNB 仍能維持高達 **0.9566** 的 ROC-AUC。
3. **別停留在預設門檻 0.50**：當類別不平衡且假設部分違反時，原始 GNB 易出現機率系統性低估；透過**閾值優化（ $\tau = 0.35 \to 90.00\%$ ）**、**調整先驗（ `[0.60, 0.40]` $\to 89.33\%$ ）**或 **Isotonic 機率校準（Brier Score 降 33.2% $\to 89.33\%$ ）**，可在毫秒成本內釋放顯著效能提升。
4. **不可取代的工程定位**：亞毫秒級推論、極低記憶體佔用與數學精確的 `partial_fit()` 增量學習，使 GNB 成為高頻即時監控、邊緣控制與兩階段初篩系統中的關鍵利器。

### 15.2 適用場景速查表

| 應用場景 | 適合度 | 核心原因 |
| :--- | :---: | :--- |
| 高頻即時製程監控 | ⭐⭐⭐⭐⭐ | 亞毫秒預測（0.87 ms 訓練），線性複雜度 $O(n \times k)$ |
| 邊緣運算／嵌入式裝置 | ⭐⭐⭐⭐⭐ | 僅存少數均值與變異數，記憶體開銷極小 |
| 串流數據不停機更新 | ⭐⭐⭐⭐⭐ | `partial_fit()` 精確遞推更新，無須保留歷史樣本 |
| 兩階段初篩與快速基線 | ⭐⭐⭐⭐⭐ | 高 Precision + 高 ROC-AUC，數秒建立基準線 |
| 高度非線性與交互協同建模 | ⭐⭐ | 僅具軸對齊二次曲面邊界，建議改用 RF / GB |

---

## 參考文獻

1. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
3. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
4. scikit-learn Documentation: Naive Bayes & Probability Calibration. https://scikit-learn.org/stable/modules/naive_bayes.html
5. Rish, I. (2001). An empirical study of the naive Bayes classifier. *IJCAI Workshop on Empirical Methods in AI*, 41–46.
6. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML*, 625–632.

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Gaussian Naive Bayes 高斯樸素貝氏分類器
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
