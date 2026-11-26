# Unit12 梯度提升分類 | Gradient Boosting Classifier

> **最後更新**：2026-11-23

---

## 學習目標

本節課將深入學習**梯度提升分類（Gradient Boosting Classifier）**，這是目前表格式數據（Tabular Data）中最強大的監督式學習方法之一，廣泛應用於製程故障診斷、產品品質分級與反應條件最佳化。透過本節課，您將能夠：

- 理解 **Boosting** 與 **Bagging** 兩大集成學習流派的核心差異（偏差降低 vs. 變異數降低）
- 掌握梯度提升於函數空間中進行梯度下降的數學框架與對數損失（Log-Loss）偽殘差推導
- 熟練使用 `scikit-learn` 中的 `GradientBoostingClassifier` 進行二分類與多分類建模
- 精通核心超參數（`learning_rate`、`n_estimators`、`max_depth`、`subsample`）之縮減權衡與正則化機制
- 運用 `staged_predict`、`staged_predict_proba` 與 **Early Stopping**（`n_iter_no_change`）即時監控並抑制過擬合
- 結合 MDI、置換特徵重要性（Permutation Importance）與部分依賴圖（PDP）詮釋化工製程物理機制
- 理解「貝葉斯最佳準確率上限」與機率校準指標（Log-Loss、ROC-AUC）在真實工程選模中的決定性意義

---

## 1. 從 Random Forest 到 Gradient Boosting

### 1.1 集成學習的兩大流派

在 `Unit12_Random_Forest_Classifier` 中，我們學習了基於 **Bagging** 的隨機森林方法。集成學習（Ensemble Learning）的核心理念是「三個臭皮匠勝過一個諸葛亮」，但組合多個基學習器（Base Learners）存在兩條截然不同的技術路線：

#### Bagging（Bootstrap Aggregating）

**核心思想**：並行訓練多個彼此獨立的強學習器（深樹），透過多數決或機率平均來**降低變異數（Variance）**。

- 每棵樹在獨立的自助抽樣（Bootstrap）樣本與隨機特徵子集上生長
- 樹與樹之間無依賴關係，極易高度並行運算
- 典型代表：**Random Forest**、Extra-Trees

```text
原始訓練集 ─┬─→ [Bootstrap 樣本 1] ─→ 深樹模型 1 ↘
            ├─→ [Bootstrap 樣本 2] ─→ 深樹模型 2 ─→ 機率平均 / 投票 ─→ 最終預測
            └─→ [Bootstrap 樣本 3] ─→ 深樹模型 3 ↗
```

#### Boosting（提升法）

**核心思想**：序列化訓練多個弱學習器（淺樹），每一棵新樹皆專門用來修正前面所有樹累加後的殘餘錯誤，逐步**降低偏差（Bias）**。

- 模型依嚴格時間順序逐棵建構，後一棵樹依賴前一階段之預測結果
- 每棵樹僅需捕捉局部殘差結構，並透過學習率（Shrinkage）小步長累加
- 典型代表：**AdaBoost**、**Gradient Boosting**、XGBoost、LightGBM、CatBoost

```text
初始常數預測 F_0 ─→ 計算偽殘差 r_1 ─→ 淺樹 f_1 修正 ─→ F_1
                  ─→ 計算偽殘差 r_2 ─→ 淺樹 f_2 修正 ─→ F_2 ─→ ... ─→ F_M 最終預測
```

### 1.2 Bagging vs. Boosting 核心比較

| 比較維度 | Bagging（Random Forest） | Boosting（Gradient Boosting） |
| :--- | :--- | :--- |
| **訓練方式** | 並行訓練（獨立建樹） | 序列訓練（逐步相依） |
| **基學習器型態** | 低偏差、高變異數之深樹（ `max_depth=None` ） | 高偏差、低變異數之淺樹（ `max_depth=3–5` ） |
| **主要統計效果** | 透過平均大幅降低變異數（Variance） | 透過殘差累加持續降低偏差（Bias） |
| **訓練速度** | 快（天然支援多核心並行） | 較慢（樹間具序列相依性） |
| **過擬合風險** | 低（增加樹數量不會惡化泛化） | 較高（樹過多或學習率過大易記憶雜訊） |
| **超參數敏感度** | 低（預設值即具穩健表現） | 高（須協調學習率、樹數、深度與子採樣） |
| **機率校準與上限** | 中高且穩健 | 調優得當時可達最高精度與最佳 Log-Loss |

---

## 2. 梯度提升的數學原理與殘差修正機制

### 2.1 加法模型與前向分步演算法

梯度提升建構一個由 $M$ 棵回歸決策樹組成的**加法模型（Additive Model）**：

$$
F_M(\mathbf{x}) = F_0(\mathbf{x}) + \sum_{m=1}^{M} \nu \, h_m(\mathbf{x})
$$

其中：
- $F_0(\mathbf{x})$ ：第 0 步常數初始預測值
- $h_m(\mathbf{x})$ ：第 $m$ 步所擬合的弱學習器（通常為葉節點數有限的 CART 回歸樹）
- $\nu \in (0, 1]$ ：學習率（Learning Rate / Shrinkage Factor），控制每棵樹對總預測值的步長貢獻

透過**前向分步演算法（Forward Stagewise Additive Modeling）**，在第 $m$ 步固定先前的累積模型 $F_{m-1}(\mathbf{x})$ ，尋找最佳的新增基函數 $h_m(\mathbf{x})$ 以最小化整體經驗損失：

$$
h_m = \arg\min_{h} \sum_{i=1}^{N} L\!\left(y_i,\, F_{m-1}(\mathbf{x}_i) + h(\mathbf{x}_i)\right)
$$

### 2.2 函數空間中的梯度下降

直接針對任意可微損失函數 $L(y, F)$ 求解上式往往缺乏封閉解。Jerome Friedman（2001）提出將傳統參數空間的梯度下降推廣至**函數空間（Function Space）**：

- **參數空間梯度下降**： $\theta_{m} = \theta_{m-1} - \alpha \nabla_{\theta} L(\theta_{m-1})$
- **函數空間梯度提升**：將每個訓練樣本上的當前預測值 $F_{m-1}(\mathbf{x}_i)$ 視為待最佳化變數，沿著損失函數的**負梯度方向**更新函數值。

定義第 $m$ 輪迭代中，第 $i$ 筆樣本的**偽殘差（Pseudo-Residual）**為損失函數對當前模型輸出 $F_{m-1}(\mathbf{x}_i)$ 的負偏導數：

$$
r_{im} = -\left[ \frac{\partial L\!\left(y_i,\, F(\mathbf{x}_i)\right)}{\partial F(\mathbf{x}_i)} \right]_{F = F_{m-1}}
$$

接著訓練一棵回歸決策樹去擬合配對資料 $\{(\mathbf{x}_i,\, r_{im})\}_{i=1}^{N}$ ，將輸入空間劃分為 $J_m$ 個互斥的葉節點區域 $R_{1m}, R_{2m}, \dots, R_{J_m m}$ 。

### 2.3 二分類對數損失（Log-Loss）完整推導

對於二分類問題（標籤 $y_i \in \{0, 1\}$ ），模型輸出 $F(\mathbf{x}_i)$ 代表**對數勝算比（Log-Odds）**，經由 Sigmoid 函數映射為正類別機率 $p_i$ ：

$$
p_i = \sigma\!\left(F(\mathbf{x}_i)\right) = \frac{1}{1 + e^{-F(\mathbf{x}_i)}}
$$

單筆樣本之負對數似然損失（二元交叉熵 / Log-Loss）為：

$$
L(y_i, F_i) = -\left[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \right] = \ln\!\left(1 + e^{F_i}\right) - y_i F_i
$$

#### 步驟 1：常數初始化 $F_0(\mathbf{x})$

令 $\sum_{i=1}^{N} \frac{\partial L(y_i, \gamma)}{\partial \gamma} = 0$ ，可得初始對數勝算比即為訓練集正負樣本比例之對數：

$$
F_0(\mathbf{x}) = \ln\!\left( \frac{\bar{y}}{1 - \bar{y}} \right), \qquad \bar{y} = \frac{1}{N}\sum_{i=1}^{N} y_i
$$

例如在我們後續的化工催化案例中，訓練集成功率 $\bar{y} = 0.4381$ ，故初始輸出 $F_0 = \ln(0.4381 / 0.5619) \approx -0.2488$ 。

#### 步驟 2：計算偽殘差（一階負梯度）

對 $F_i$ 微分可得極為簡潔的結果：

$$
\frac{\partial L(y_i, F_i)}{\partial F_i} = \frac{e^{F_i}}{1 + e^{F_i}} - y_i = p_i - y_i
$$

因此，第 $m$ 輪的負梯度（偽殘差）恰好就是**真實標籤與當前預測機率的差值**：

$$
r_{im} = y_i - p_{i,\, m-1}
$$

- 若真實為成功（ $y_i = 1$ ）而目前預測機率僅 $0.30$ ，則偽殘差 $r_{im} = +0.70$ ，下一棵樹會用力把該區域的對數勝算比往上推升。
- 若真實為失敗（ $y_i = 0$ ）而目前預測機率為 $0.80$ ，則偽殘差 $r_{im} = -0.80$ ，下一棵樹會大幅下修該區域的對數勝算比。

#### 步驟 3：葉節點最佳輸出值（單步牛頓-拉夫森近似）

與回歸平方誤差直接取葉內均值不同，分類對數損失在每個葉節點區域 $R_{jm}$ 內須最小化 $\sum_{\mathbf{x}_i \in R_{jm}} L(y_i, F_{m-1}(\mathbf{x}_i) + \gamma)$ 。進行二階泰勒展開並取單步牛頓更新，可求得葉節點最佳增量 $\gamma_{jm}$ ：

$$
\gamma_{jm} = \frac{\sum_{\mathbf{x}_i \in R_{jm}} (y_i - p_{i,\, m-1})}{\sum_{\mathbf{x}_i \in R_{jm}} p_{i,\, m-1}\left(1 - p_{i,\, m-1}\right)} = \frac{\sum_{\mathbf{x}_i \in R_{jm}} r_{im}}{\sum_{\mathbf{x}_i \in R_{jm}} p_{i,\, m-1}\left(1 - p_{i,\, m-1}\right)}
$$

其中分母 $p(1 - p)$ 即為二階導數（Hessian）。這解釋了為什麼即使預測機率極度自信（ $p \approx 0.99$ ），模型也不會因過度調整而爆炸，並確保每個葉節點皆指向對數損失最速下降的方向。

#### 步驟 4：縮減更新（Shrinkage）

將新樹的葉節點輸出乘以學習率 $\nu$ 後累加至總模型：

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \sum_{j=1}^{J_m} \gamma_{jm} \, \mathbb{I}(\mathbf{x} \in R_{jm})
$$

重複步驟 2 至步驟 4 共 $M$ 輪（或直到 Early Stopping 觸發），最終由 $p(\mathbf{x}) = \sigma(F_M(\mathbf{x}))$ 輸出 calibrated 成功機率。

---

## 3. Gradient Boosting vs. Random Forest 深入對照

### 3.1 學習行為視覺化直覺

**Random Forest（平行獨立平均）**：每棵深樹獨立捕捉不同抽樣變異，最終平均消除單棵樹的高變異數，但單棵樹無法針對困難樣本反覆補強。

```text
深樹 1 (Acc 64%) ┐
深樹 2 (Acc 65%) ├→ 機率平均 → 穩定降低變異數 (Acc ~66.5%, Gap 較大因單樹記住訓練點)
深樹 3 (Acc 63%) ┘
```

**Gradient Boosting（序列殘差精修）**：從常數基準出發，每棵淺樹只負責修補前一輪的系統性誤差。

```text
F_0 (常數 56.2%) → +ν*Tree1 → +ν*Tree2 → ... → +ν*Tree64 (Early Stop 達最佳泛化)
                                             → 若繼續累加至 Tree200+ → 開始記憶隨機雜訊 (過擬合!)
```

### 3.2 化工選模指南：何時該選哪一個？

| 應用情境 | 建議首選模型 | 工程理由 |
| :--- | :--- | :--- |
| 快速建立穩健基線、人力調參時間有限 | **Random Forest** | 幾乎不須調參、不易隨樹數增加而過擬合、可多核並行 |
| 追求最佳機率校準（Log-Loss）與排序精度（ROC-AUC） | **Gradient Boosting** | 透過對數損失直接最佳化機率輸出，搭配 Early Stopping 表現最優 |
| 製程存在複雜非線性交互與系統性漂移 | **Gradient Boosting** | 序列殘差修正能逐步逼近平滑非線性曲面（如 Arrhenius 動力學） |
| 高度隨機雜訊且樣本量極少 | **Random Forest / 淺層正則化 GB** | 須嚴格限制樹深度與採樣率，避免 Boosting 追逐雜訊 |

---

## 4. sklearn 中的 `GradientBoostingClassifier` 核心超參數詳解

### 4.1 基本呼叫架構

```python
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(
    loss='log_loss',          # 損失函數（預設對數損失，亦支援 'exponential'）
    n_estimators=100,         # 弱學習器（樹）的數量 M
    learning_rate=0.1,        # 學習率 ν（縮減係數）
    max_depth=3,              # 單棵決策樹最大深度（建議淺樹 3–5）
    min_samples_split=2,      # 節點分裂最小樣本數
    min_samples_leaf=1,       # 葉節點最小樣本數
    subsample=1.0,            # 隨機子採樣比例（< 1.0 即為 Stochastic GB）
    max_features=None,        # 每次分裂考量之特徵子集大小
    random_state=42           # 固定隨機種子確保可重現性
)

gb_model.fit(X_train, y_train)
y_pred  = gb_model.predict(X_test)
y_proba = gb_model.predict_proba(X_test)[:, 1]
```

### 4.2 四大核心超參數詳解

#### 1. `learning_rate`（學習率 $\nu$ ）與 `n_estimators`（樹數量 $M$ ）

兩者構成梯度提升最關鍵的**縮減權衡（Shrinkage Trade-off）**：

$$
\text{模型有效學習容量} \;\propto\; \mathrm{n\_estimators} \times \mathrm{learning\_rate}
$$

- **較小學習率（0.01–0.05）+ 較多樹（100–500）**：每步修正幅度溫和，對單一雜訊樣本較不敏感，通常具備更平滑的泛化表現與更低 Log-Loss，但訓練耗時較長。
- **較大學習率（0.1–0.2）+ 較少樹（15–60）**：初期收斂極快，但極容易在超過最佳樹數後迅速過擬合，驗證曲線呈現明顯「深 V 型反彈」。

#### 2. `max_depth`（單棵樹深度）

- 預設值為 `3` ，化工表格式數據建議落在 `3–5` 。
- 樹深度決定了單棵弱學習器能捕捉的**最高特徵交互階數**（深度 $d$ 最多同時捕捉 $d$ 個特徵的交互效應）。過深的樹（如 `max_depth >= 8` ）會使單步修正過度精細，迅速記憶訓練雜訊。

#### 3. `subsample`（隨機梯度提升子採樣比例）

- 當設定 `subsample < 1.0` （實務推薦 `0.7–0.8` ）時，演算法轉為 **Stochastic Gradient Boosting**（Friedman, 2002）：每棵新樹僅在隨機無放回抽取的部分訓練樣本上擬合殘差。
- 具備雙重優勢：**降低變異數並抑制過擬合**，同時縮減單棵樹擬合計算量；此外還附帶計算袋外改善量（`oob_improvement_`）。

#### 4. 結構正則化參數：`min_samples_split`、`min_samples_leaf`、`max_features`

- 調高 `min_samples_leaf` （如 `5–20` ）能避免葉節點因僅含 1–2 筆極端樣本而產生劇烈對數勝算比跳動。
- 設定 `max_features='sqrt'` 或 `'log2'` 在高維特徵（如光譜、數十個感測器通道）下能加速訓練並降低樹間相關性。

---

## 5. 訓練過程監控與提前停止（Early Stopping）

### 5.1 使用 `staged_predict` 與 `staged_predict_proba` 診斷過擬合

`GradientBoostingClassifier` 提供極具特色的生成器方法 `staged_predict(X)` 與 `staged_predict_proba(X)` ，可在模型訓練完畢後，**不需重複重新訓練**即可一次取得第 $1, 2, \dots, M$ 棵樹累加後的預測類別與預測機率：

```python
from sklearn.metrics import accuracy_score, log_loss

train_loss = [log_loss(y_train, p[:, 1]) for p in gb_model.staged_predict_proba(X_train)]
test_loss  = [log_loss(y_test,  p[:, 1]) for p in gb_model.staged_predict_proba(X_test)]
```

**曲線診斷黃金準則**：
- 訓練 Log-Loss 單調遞減、測試 Log-Loss 同步下降 → 處於**有效學習區**。
- 訓練 Log-Loss 持續下探、測試 Log-Loss 觸底後開始上揚 → **過擬合起點**，該谷底即為理想停止樹數。

### 5.2 Early Stopping 自動停機機制

實務部署中不應以測試集挑選樹數（會造成資料洩漏），而是利用內建的 `validation_fraction` 與 `n_iter_no_change` 從訓練集內部切出驗證子集自動停機：

```python
gb_early = GradientBoostingClassifier(
    n_estimators=500,          # 設定充裕上限
    learning_rate=0.05,        # 溫和學習率
    max_depth=3,               # 淺樹控制複雜度
    subsample=0.8,             # 隨機子採樣抗過擬合
    validation_fraction=0.2,   # 自訓練集內部保留 20% 作為驗證集
    n_iter_no_change=15,       # 連續 15 輪驗證損失未改善超過 tol 即自動停止
    tol=1e-4,
    random_state=42
)
gb_early.fit(X_train, y_train)
print(f"實際訓練樹數: {gb_early.n_estimators_}")
```

---

## 6. 特徵重要性與部分依賴圖（PDP）物理解讀

### 6.1 MDI 重要性 vs. 置換特徵重要性（Permutation Importance）

1. **MDI（Mean Decrease in Impurity，`feature_importances_`）**：累計所有樹每次以某特徵分裂時帶來的加權不純度減少量並正規化至總和為 1。計算快速，但對連續型、高基數變數存在偏好，且僅反映**訓練集**擬合貢獻。
2. **Permutation Importance（置換特徵重要性）**：在獨立**測試集**上隨機打亂單一特徵欄位（重複多次取均值與標準差），量測模型準確率或 AUC 的真實下降幅度。若某特徵打亂後測試分數幾乎不降（接近 0 甚至微負），說明該特徵對泛化預測並無實質貢獻。

### 6.2 部分依賴圖（Partial Dependence Plot, PDP）

特徵重要性僅告訴我們「哪個變數最重要」，卻無法呈現「該變數升高時成功率是上升、下降還是呈倒 U 型窗口」。**部分依賴圖（PDP）**透過邊際化其餘特徵 $\mathbf{x}_C$ 來量化目標特徵 $\mathbf{x}_S$ 對預測成功機率的平均效應：

$$
\mathrm{PDP}_S(\mathbf{x}_S) = \frac{1}{N} \sum_{i=1}^{N} \hat{p}\!\left(\mathbf{x}_S,\, \mathbf{x}_{C}^{(i)}\right)
$$

搭配雙變數 2D 等高線決策曲面（例如溫度 × 壓力），即可直接向製程工程師呈現安全與高產率的操作窗口。

---

## 7. 超參數調優策略與模型診斷

### 7.1 分階段調優順序（實務 SOP）

同時對 6–7 個參數做窮舉網格搜索計算量會呈指數爆炸，建議依影響力大小採三階段收斂：

1. **階段一：固定淺樹（ `max_depth=3` ）與 `learning_rate=0.05` 或 `0.1` ，先以 Early Stopping 或 CV 找出合理 `n_estimators` 區間。**
2. **階段二：調整樹結構複雜度**（ `max_depth` 、 `min_samples_split` 、 `min_samples_leaf` ），控制單棵樹對特徵交互階數的表達能力。
3. **階段三：引入隨機正則化與精細收斂**（ `subsample=0.7–0.9` 、 `max_features` ），最後視需要將學習率減半、樹數倍增並搭配 Early Stopping 定案。

### 7.2 過擬合與欠擬合診斷速查

| 診斷狀態 | 典型特徵 | 對應工程解法 |
| :--- | :--- | :--- |
| **過擬合（Overfitting）** | 訓練準確率 $\gg$ 測試準確率（差距 $> 5\%$ ）；測試 Log-Loss 觸底反彈 | 啟用 `n_iter_no_change` ；降低 `learning_rate` ；設 `subsample=0.8` ；縮小 `max_depth` 或調高 `min_samples_leaf` |
| **欠擬合（Underfitting）** | 訓練與測試準確率皆偏低；訓練損失未收斂 | 增加 `n_estimators` ；適度提高 `max_depth` （如 $3 \to 5$ ）；進行領域特徵工程（交互項、物理特徵） |
| **機率校準偏差／漏報過多** | Accuracy 尚可但少數類 Recall 偏低 | 檢視 ROC 曲線與機率分佈直方圖，依誤報／漏報成本調整決策閾值（如 $0.50 \to 0.40$ ） |

---

## 8. 化工領域應用與特殊工程考量

### 8.1 典型化工分類應用場景

1. **催化反應成功與轉化率達標預測**：結合溫度、壓力、催化劑用量、進料莫耳比與滯留時間，評估新配方操作窗口之達標機率。
2. **產品品質分級（多類別分類）**：依線上製程參數預測高分子或特化品等級（特級 / 合格 / 降級品），並透過機率校準量化誤判風險。
3. **設備與製程異常診斷**：針對熱交換器結垢、反應器熱失控或壓縮機振動異常，從多通道感測器特徵中辨識早期故障前兆。
4. **操作模式與工況識別**：自動判別批次反應之升溫期、穩態期、失活期與異常偏移區。

### 8.2 化工實務特殊考量

#### 1. 物理導向特徵工程（Physics-Informed Feature Engineering）

雖然梯度提升樹無需線性特徵縮放（Standardization），但引入符合物理化學規律的衍生特徵往往能大幅減少樹深度並提升外推穩健度：

```python
import numpy as np

# Arrhenius 動力學導向特徵（溫度轉換為絕對溫度 K）
df['Inv_Temp_K']     = 1.0 / (df['Temperature'] + 273.15)
df['Temp_x_Press']   = df['Temperature'] * df['Pressure']      # 高溫高壓協同項
df['Cat_x_Time']     = df['Catalyst'] * df['Time']             # 催化接觸當量
```

#### 2. 處理類別不平衡（`sample_weight`）

化工故障診斷與安全預警經常面臨嚴重類別不平衡（例如正常操作佔 95%、故障僅佔 5%）。須注意 `GradientBoostingClassifier` **並不直接提供 `class_weight` 參數**，正確作法是在 `fit()` 時傳入 `sample_weight` ：

```python
from sklearn.utils.class_weight import compute_sample_weight

sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
gb_model.fit(X_train, y_train, sample_weight=sample_weights)
```

#### 3. 操作域邊界檢查（防範樹模型常數外推陷阱）

所有決策樹與梯度提升樹在訓練特徵範圍之外只能輸出「邊界葉節點的常數值」，無法像物理方程或回歸外推趨勢。上線部署時務必檢核即時感測器讀值是否落於訓練域內，超域時發出外推警示。

---

## 9. Gradient Boosting 與其他分類演算法綜合比較

| 演算法 | 表格精度上限 | 機率校準（Log-Loss） | 訓練速度 | 過擬合風險 | 可解釋性 | 調參成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | 中 | 低（葉機率易過度自信） | 極快 | 高（需剪枝） | 極高（單樹規則） | 低 |
| **Random Forest** | 中高 | 良 | 快（可並行） | 低 | 中（MDI / PDP） | 低 |
| **Gradient Boosting (sklearn)** | **高** | **優** | 慢（序列） | 中高（須 Early Stop） | 中（MDI / PDP / SHAP） | 高 |
| **XGBoost / LightGBM / HistGB** | **極高** | **優** | 快（直方圖加速） | 中（內建 L1/L2 正則） | 中（TreeSHAP） | 中高 |
| **SVM (RBF)** | 中高 | 中（需 Platt 校準） | 中慢 | 低 | 低 | 中 |
| **MLP / Neural Network** | 高（大樣本） | 良 | 慢 | 高 | 極低 | 極高 |

---

## 10. 進階主題

### 10.1 多類別 Softmax 梯度提升

當分類目標具有 $K > 2$ 個類別時，`GradientBoostingClassifier(loss='log_loss')` 會自動切換至**多項式對數損失（Multinomial Deviance / Softmax Cross-Entropy）**：在每一輪迭代 $m$ 中，演算法同時為 $K$ 個類別各擬合 1 棵回歸樹（共 $K$ 棵樹），並以 Softmax 機率與 One-Hot 真實標籤之差計算第 $k$ 類偽殘差：

$$
p_{ik} = \frac{e^{F_k(\mathbf{x}_i)}}{\sum_{c=1}^{K} e^{F_c(\mathbf{x}_i)}}, \qquad r_{imk} = y_{ik} - p_{i,\, m-1,\, k}
$$

因此多類別梯度提升並非彼此孤立的 One-vs-Rest，而是透過 Softmax 分母耦合所有類別機率的聯合最佳化。

### 10.2 從 `GradientBoostingClassifier` 到現代加速實作

當化工歷史數據規模超過數萬至數百萬筆（如秒級 DCS 歷史庫）時，標準 `GradientBoostingClassifier` 的精確排序分裂將變慢，可無縫遷移至現代直方圖加速框架：

- **`HistGradientBoostingClassifier`（sklearn 內建）**：受 LightGBM 啟發，以 256-bin 直方圖分箱將複雜度大幅下降，原生支援缺失值與 Early Stopping。
- **XGBoost / LightGBM / CatBoost**：在目標函數直接加入葉權重 $L_1 / L_2$ 正則項、支援特徵並行與 GPU 加速，並可搭配 **TreeSHAP** 提供精確單樣本物理解釋。

---

## 11. 化工實戰演練：催化反應成功預測實作結果深度分析

本節完整呈現 [`Unit12_Gradient_Boosting_Classifier.ipynb`](Unit12_Gradient_Boosting_Classifier.ipynb) 在 PY310 環境（`SEED = 42`）從頭執行後之最新實測結果，所有量化指標與圖表皆直接同步自 `outputs/P3_Unit12_Gradient_Boosting_Classifier/`。

### 11.1 數據集特性與理論貝葉斯上限

沿用與隨機森林單元一致的化工催化反應模擬評分系統（v4.0，共 2,000 筆樣本、5 項操作特徵）：

- **總樣本數**：2,000 筆（失敗 `Success=0` 共 1,124 筆、佔 56.20%；成功 `Success=1` 共 876 筆、佔 43.80%）。
- **分層切分（80% / 20%）**：訓練集 1,600 筆（成功率 43.81%）；測試集 400 筆（成功率 43.75%，失敗 225 筆、成功 175 筆）。
- **關鍵發現——理論貝葉斯最佳準確率上限（Bayes Optimal Ceiling）**：由於真實標籤係由成功機率 $p(\mathbf{x}) \in [0.10, 0.95]$ 進行伯努利隨機抽樣生成，即使擁有上帝視角的完美模型，其全體理論準確率上限亦僅為 **66.95%**，測試集理論上限為 **66.71%**（存在約 33.3% 不可約隨機雜訊）。這一數值直接解釋了為何所有分類模型在此數據上的測試準確率皆收斂於 65.5%–67.5% 區間，也凸顯**機率校準指標（Log-Loss）與排序指標（ROC-AUC）**才是鑑別模型真正實力的關鍵。

### 11.2 學習率縮減權衡與提前停止（Early Stopping）實驗

在固定淺樹（ `max_depth=3` ）與隨機子採樣（ `subsample=0.8` ）下，系統性測試四組學習率於 $1 \sim 300$ 棵樹間的測試集對數損失演變，並測試啟用 `n_iter_no_change=15` 、 `validation_fraction=0.2` 的 Early Stopping 效果：

| 學習率 `learning_rate` | 最低測試 Log-Loss | 最佳樹數量 $T^*$ | $T^*$ 時測試準確率 | 跑滿 300 棵樹準確率 | 過擬合行為診斷 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0.01** | 0.5956 | 300 | **0.6800** | **0.6800** | 曲線平緩單調收斂，抗過擬合最強 |
| **0.05** | 0.5948 | 58 | 0.6725 | 0.6525 | 谷底寬廣穩定，搭配 Early Stopping 最均衡 |
| **0.10** | 0.5935 | 35 | 0.6925 | 0.6500 | 35 棵後測試損失明顯反彈上揚 |
| **0.20** | **0.5934** | 14 | 0.6850 | 0.6500 | 14 棵即達谷底，隨後劇烈過擬合（Loss $> 0.72$ ） |

![學習率權衡與 Early Stopping 效果圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/lr_tradeoff_early_stopping.png)

**Early Stopping 實測成果（ `lr=0.05` 、 `max_depth=3` 、 `subsample=0.8` 、 `patience=15` ）**：
- 模型自 500 棵樹上限中於第 **64 棵樹**自動觸發停機（節省 **87.2%** 訓練計算量）。
- 訓練準確率 **72.81%**、測試準確率 **67.50%**（過擬合差距僅 **+5.31%**），測試 **ROC-AUC 達 0.7301**、**Log-Loss 降至 0.5950**，一舉囊括全場所有模型之最優表現。

### 11.3 基礎模型過擬合診斷與 `GridSearchCV` 調優成效

我們將預設參數基礎模型（Basic GB：`n_estimators=100, lr=0.1, max_depth=3, subsample=1.0`）與 3-Fold `GridSearchCV`（54 組參數組合、162 次擬合）選出之最佳模型（Optimized GB）透過 `staged_predict` 與 `staged_predict_proba` 並列診斷：

- **GridSearchCV 最佳超參數**： `{'learning_rate': 0.05, 'max_depth': 4, 'n_estimators': 100, 'subsample': 0.8}`
- **最佳 3-Fold CV 分數**： **68.06%**；測試集準確率由 Basic GB 的 **65.50%** 提升至 **67.00%**（相對改善 **+2.29%**）。

![訓練進度與過擬合診斷圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/training_progress.png)

**逐棵曲線深度解讀**：
1. **Basic GB 明確存在過擬合**：在第 **10 棵樹**即達測試準確率峰值 **68.75%**，測試 Log-Loss 於第 **24 棵樹**達谷底 **0.6049**；之後繼續累加至第 100 棵樹時，訓練準確率一路飆升至 **78.87%**（Log-Loss 降至 `0.4843` ），測試準確率卻下滑至 **65.50%**（訓練-測試差距達 **+13.37%**，測試 Log-Loss 反彈至 `0.6145` ）。
2. **Optimized GB 的正則化改善**：藉由降低學習率至 `0.05` 並引入 `subsample=0.8` ，測試準確率峰值於第 **11 棵樹**達 **70.00%**，測試 Log-Loss 谷底降至 **0.5985**（第 **35 棵樹**），且 100 棵樹全程測試 Log-Loss（`0.6061`）均穩定低於 Basic GB；不過因 `max_depth=4` 跑滿 100 棵樹，訓練準確率達 `80.88%`（Gap `+13.87%`），再度印證「搭配 Early Stopping 及淺樹（ `depth=3` ）」比單純擴大網格更具泛化優勢。

### 11.4 五模型多指標綜合比較

在相同測試集（ $N = 400$ ）上完整評比五組模型的準確率、精確率、召回率、F1、ROC-AUC 與對數損失：

| 模型 | 訓練準確率 | 測試準確率 | 訓練-測試差距 | Precision | Recall | F1-Score | ROC-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree ( `depth=5` ) | 0.7175 | 0.6725 | +0.0450 | 0.6507 | **0.5429** | **0.5919** | 0.6962 | 0.9649 |
| Random Forest ( `100` 樹) | 1.0000 | 0.6650 | +0.3350 | 0.6541 | 0.4971 | 0.5649 | 0.6945 | 0.6272 |
| GB (Basic: `100` 樹, `lr=0.1` ) | 0.7887 | 0.6550 | +0.1337 | 0.6370 | 0.4914 | 0.5548 | 0.6955 | 0.6145 |
| **GB (Early Stop: `64` 樹, `lr=0.05` )** | **0.7281** | **0.6750** | **+0.0531** | **0.6800** | 0.4857 | 0.5667 | **0.7301** | **0.5950** |
| GB (Optimized: `100` 樹, `depth=4` ) | 0.8088 | 0.6700 | +0.1387 | 0.6569 | 0.5143 | 0.5769 | 0.7097 | 0.6061 |

![五模型多指標綜合比較圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/model_comparison.png)

**核心工程解讀**：
- **單看 Accuracy 會掩蓋機率風險**：Decision Tree 雖然測試準確率（`0.6725`）看似與最佳模型接近，但其測試 Log-Loss 高達 **0.9649**（嚴重過度自信的葉節點機率），若用於需要風險機率加權的化工決策系統將極不安全。
- **Random Forest 穩健但排序上限較低**：完全記憶訓練集（Train `1.0000`），測試 Log-Loss 改善至 `0.6272`、ROC-AUC 為 `0.6945`。
- **正則化梯度提升展現真正實力**：**GB (Early Stop)** 在測試準確率（**0.6750**）、Precision（**0.6800**）、ROC-AUC（**0.7301**，領先 DT/RF 逾 `+0.034` ）與 Log-Loss（**0.5950**）四項關鍵指標全數奪冠，並將過擬合差距壓低至 `5.31%`。

### 11.5 混淆矩陣、ROC 曲線與決策閾值敏感度分析

![基礎與調優梯度提升混淆矩陣對照圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/confusion_matrix.png)

| 模型（測試集 $N = 400$ ） | TN（真失敗） | FP（誤報成功） | FN（漏報成功） | TP（真成功） | Specificity（失敗識別率） | Recall（成功召回率） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GB (Basic)** | 176 (78.2%) | 49 (21.8%) | 89 (50.9%) | 86 (49.1%) | 78.22% | 49.14% |
| **GB (Optimized)** | 178 (79.1%) | 47 (20.9%) | 85 (48.6%) | 90 (51.4%) | 79.11% | 51.43% |
| **GB (Early Stop)** | **185 (82.2%)** | **40 (17.8%)** | 90 (51.4%) | 85 (48.6%) | **82.22%** | 48.57% |

相較於基礎模型，Optimized GB 同時減少了 2 筆誤報（FP： $49 \to 47$ ）與 4 筆漏報（FN： $89 \to 85$ ），將成功類召回率由 `49.14%` 提升至 `51.43%`、F1-Score 由 `0.5548` 提升至 `0.5769`；而 Early-Stopping GB 則進一步將誤報壓低至僅 40 筆（Specificity `82.22%`、Precision `68.00%`）。

![多模型 ROC 曲線與預測機率分佈圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/roc_curves.png)

觀察右圖 Optimized GB 預測機率直方圖可見，由於失敗類別佔 56.2%，在預設閾值 $0.50$ 下模型偏向保守（FN = 85）。透過調整決策閾值，工程師可依實驗成本彈性取捨 Precision 與 Recall：

| 分類閾值 $\tau$ | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP | 化工決策適用場景 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0.30 | 0.5675 | 0.5035 | **0.8114** | **0.6214** | 85 | 140 | 33 | 142 | 早期高通量篩選（寧可多試不漏掉好配方） |
| 0.35 | 0.6075 | 0.5378 | 0.7314 | 0.6199 | 115 | 110 | 47 | 128 | 研發探索期（高召回導向） |
| **0.40** | 0.6375 | 0.5750 | **0.6571** | **0.6133** | 140 | 85 | 60 | 115 | **平衡探索與實驗成本之推薦高召回閾值** |
| 0.45 | 0.6525 | 0.6111 | 0.5657 | 0.5875 | 162 | 63 | 76 | 99 | 輕度偏向召回 |
| **0.50（預設）** | 0.6700 | 0.6569 | 0.5143 | 0.5769 | 178 | 47 | 85 | 90 | 標準均衡分類門檻 |
| 0.55 | 0.6675 | 0.6842 | 0.4457 | 0.5398 | 189 | 36 | 97 | 78 | 保守投料策略 |
| 0.60 | **0.6775** | **0.7556** | 0.3886 | 0.5132 | 203 | 22 | 107 | 68 | 昂貴原料／高失敗代價之高把握度投產 |

### 11.6 特徵重要性（MDI vs. Permutation）與製程部分依賴圖（PDP / 2D 曲面）

| 排名 | 操作特徵 | GB (Optimized) MDI | GB (Basic) MDI | Random Forest MDI | 測試集 Permutation Importance（均值 $\pm$ 標準差） |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **Temperature** | **0.4073 (40.73%)** | **0.4614 (46.14%)** | **0.2884 (28.84%)** | **+0.1191 $\pm$ 0.0201** |
| 2 | **Catalyst** | 0.1807 (18.07%) | 0.1616 (16.16%) | 0.1892 (18.92%) | +0.0269 $\pm$ 0.0122 |
| 3 | **Pressure** | 0.1512 (15.12%) | 0.1386 (13.86%) | 0.1839 (18.39%) | +0.0199 $\pm$ 0.0136 |
| 4 | **Ratio** | 0.1342 (13.42%) | 0.1201 (12.01%) | 0.1704 (17.04%) | +0.0019 $\pm$ 0.0105 |
| 5 | **Time** | 0.1267 (12.67%) | 0.1182 (11.82%) | 0.1681 (16.81%) | +0.0094 $\pm$ 0.0123 |

![MDI 與置換特徵重要性綜合比較圖](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/feature_importance.png)

**物理與演算法解讀**：
- **為何 GB 的 `Temperature` MDI 遠高於 RF（40.7%–46.1% vs. 28.8%）？** 因為 Random Forest 在每次節點分裂皆隨機遮蔽部分特徵（ `max_features='sqrt'` ），迫使較弱特徵也被選用；而 Gradient Boosting 預設考量全部特徵並依貪心殘差最大化分裂，因此更集中突顯真正主導物理機制的 `Temperature` 。
- **Permutation Importance 徹底驗證次要特徵邊際效應**：打亂 `Temperature` 會讓測試準確率暴跌 **11.91%**，打亂 `Catalyst` 與 `Pressure` 分別下降 **2.69%** 與 **1.99%**；反觀僅佔基礎 5 分的 `Time` （ `+0.94%` ）與 `Ratio` （ `+0.19%` ）在統計誤差範圍內接近零貢獻——這說明僅靠 MDI 會高估連續次要變數的實際預測價值（MDI 各約 12–13%），實務上務必以測試集 Permutation Importance 交叉核對。

![1D 部分依賴圖與 2D 溫壓成功機率曲面](outputs/P3_Unit12_Gradient_Boosting_Classifier/figs/pdp_and_decision_surface.png)

由 1D 部分依賴圖（機率尺度）與 2D 溫壓等高線決策曲面可直觀觀察：
- **溫度臨界躍升**：當 `Temperature` 低於 $205$ °C 時平均成功機率停滯於 $0.28 - 0.34$ ；跨過 $210$ °C 後顯著攀升，超過 $230$ °C 更出現階梯式跳躍至 $0.73$ 以上，與 v4.0 高溫評分及三項溫度協同效應門檻完全對應。
- **壓力協同窗**：`Pressure` 在 $20$ bar 與 $27$ bar 附近呈現兩段顯著階梯上升；在 2D 決策曲面（固定 `Catalyst=3.0%`、`Ratio=2.1`、`Time=3.5h` ）中，高溫高壓右上象限形成深綠色高成功區域， $P = 0.50$ 決策邊界清晰落於 $210 - 220$ °C 一帶。

### 11.7 代表性化工操作工況預測與輸出產物總覽

以訓練完成之三組梯度提升模型對四個典型化工操作點進行實測推論：

| 代表性工況 | Temp ( °C ) | Press (bar) | Cat (wt%) | Ratio | Time (hr) | Opt GB 機率 | Basic GB 機率 | Early Stop 機率 | 決策判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Golden Zone（高溫高壓黃金區）** | 240.0 | 34.0 | 4.0 | 2.1 | 3.8 | **80.44%** | 84.56% | 80.12% | **Success (1)** |
| **Moderate Synergy（中度協同區）** | 222.0 | 25.0 | 2.8 | 2.0 | 3.5 | **51.05%** | 56.59% | 54.99% | **Success (1)** |
| **Borderline Operating Pt（邊界操作點）** | 208.0 | 20.0 | 2.0 | 2.2 | 3.0 | **35.14%** | 34.84% | 30.61% | Failure (0) |
| **Low Temp Cold-Start（低溫冷啟動）** | 168.0 | 14.0 | 1.0 | 1.3 | 1.8 | **12.96%** | 11.93% | 15.79% | Failure (0) |

**本單元 Notebook 輸出產物清單**（位於 `outputs/P3_Unit12_Gradient_Boosting_Classifier/`）：
- **模型與參數檔（`models/`）**：`best_gradient_boosting.pkl`、`basic_gradient_boosting.pkl`、`early_stopping_gradient_boosting.pkl`、`best_params.json`、`model_comparison.csv`、`feature_importance.csv`
- **同步摘要數據**：`gb_summary.json`（含完整評估表、逐樹曲線、學習率實驗、2D 曲面切片與瀏覽器即時推論樹結構）
- **分析圖表（`figs/`）**：`lr_tradeoff_early_stopping.png`、`training_progress.png`、`model_comparison.png`、`confusion_matrix.png`、`roc_curves.png`、`feature_importance.png`、`pdp_and_decision_surface.png`

---

## 12. 實務開發流程、常見誤區與總結檢查清單

### 12.1 化工分類建模標準流程

1. **建立透明基線**：先訓練淺層 Decision Tree 與 Random Forest，同時評估 Accuracy、ROC-AUC 與 Log-Loss。
2. **啟用正則化梯度提升**：直接以 `learning_rate=0.05` 、 `max_depth=3` 、 `subsample=0.8` 搭配 `n_iter_no_change=15` 作為 Gradient Boosting 基準，避免預設 `lr=0.1` + 無 Early Stopping 造成嚴重過擬合。
3. **進階微調與診斷**：利用 `staged_predict_proba` 檢視訓練／測試 Log-Loss 曲線，並結合 Permutation Importance 與 PDP 檢驗模型是否學到合理的化工物理機制。
4. **依業務成本調整閾值**：若誤報與漏報成本不對稱，從 ROC 曲線與閾值敏感度表中挑選最佳操作門檻 $\tau$ 。

### 12.2 常見誤區與避坑指南

| 常見誤區 | 典型症狀 | 正確處置 |
| :--- | :--- | :--- |
| 盲目使用預設 `lr=0.1, subsample=1.0` 且不設 Early Stopping | 訓練準確率接近 80%+，但測試準確率下滑且 Log-Loss 反彈 | 改用 `lr=0.05`、`subsample=0.8`、`n_iter_no_change=15` |
| 單憑測試準確率（Accuracy）做選模決策 | 誤選 Log-Loss 高達 `0.9649` 的過度自信單樹模型 | 同步核對 **ROC-AUC** 與 **Log-Loss** 兩項機率品質指標 |
| 照單全收樹模型內建 MDI 特徵重要性 | 高估連續次要特徵（如 `Ratio`、`Time`）之實際預測力 | 以獨立測試集 **Permutation Importance** 與 **PDP** 交叉驗證 |
| 誤以為 `GradientBoostingClassifier` 支援 `class_weight` | 呼叫 `class_weight='balanced'` 引發 `TypeError` | 改用 `compute_sample_weight('balanced', y_train)` 傳入 `fit()` |

### 12.3 實務檢查清單

- [ ] 已以分層抽樣切分訓練／測試集並固定 `random_state=42`
- [ ] 已使用較小學習率（ `0.01–0.05` ）與淺樹（ `max_depth=3–5` ）
- [ ] 已啟用隨機子採樣（ `subsample=0.8` ）與 Early Stopping（ `n_iter_no_change` ）抑制過擬合
- [ ] 已繪製並檢視 `staged_predict_proba` 之訓練／測試 Log-Loss 曲線
- [ ] 已同時比較 Accuracy、F1-Score、ROC-AUC 與 Log-Loss（不單看 Accuracy）
- [ ] 已交叉核對 MDI、Permutation Importance 與 PDP 物理合理性
- [ ] 已依製程誤報／漏報成本評估分類決策閾值
- [ ] 面對大樣本工業歷史資料時，規劃升級至 `HistGradientBoostingClassifier`、XGBoost 或 LightGBM

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Gradient Boosting Classifier 梯度提升分類器
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
