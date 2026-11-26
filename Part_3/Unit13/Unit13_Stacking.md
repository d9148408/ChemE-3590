# Unit 13: Stacking 堆疊法 (Stacked Generalization)

**課程名稱**：AI 在化工上之應用  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：Stacking 堆疊法（異質集成與元學習器融合）  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解 Stacking（堆疊泛化）的兩層異質集成架構（Base Layer + Meta Layer）及其與 Bagging、Boosting 的本質差異
2. 掌握 Out-of-Fold（OOF）交叉驗證生成元特徵矩陣 $Z$ 的數學機制，徹底杜絕元學習器資料洩漏（Data Leakage）
3. 熟練運用 `scikit-learn` 的 `StackingRegressor` 與 `StackingClassifier` 搭配 `Pipeline` 封裝尺度敏感模型
4. 解析元學習器實際學得的組合權重（`final_estimator_.coef_`）與基礎模型殘差相關性，量化驗證「異質多樣性」與冗餘模型自動抑制機制
5. 掌握 `passthrough=True` 消融分析與不平衡分類中的「雙重類別平衡（Double Balancing）」權衡設計
6. 根據化工場域需求（精準數值軟測量 vs. 高可靠性出廠品管攔截）設計正確的模型組合、驗證流程與無洩漏部署管線

---

## 一、Stacking 簡介

### 1.1 什麼是 Stacking？

**Stacking（堆疊法，全稱 Stacked Generalization）** 是由 David Wolpert（1992）提出、並由 Leo Breiman（1996）推廣至回歸問題的進階集成學習方法。其核心精神在於結合多個**異質基礎模型（Heterogeneous Base Models）**的預測結果，再交由第二層的**元學習器（Meta-Learner）**自動學習各模型的最佳組合權重與偏差校正，以輸出最終預測。

**核心概念：**
- **第一層（Level-0 / Base Layer）**：多個來自不同演算法家族的基礎模型獨立學習資料模式
- **第二層（Level-1 / Meta Layer）**：元學習器以第一層的跨折（Out-of-Fold）預測作為新特徵，學習最佳融合函數
- **異質多樣性（Heterogeneous Diversity）**：基礎模型應選自假設空間互補的家族（如線性回歸、隨機森林、梯度提升樹、支持向量機），讓個別模型的系統性誤差在加權融合時彼此抵銷

### 1.2 為什麼需要 Stacking？

在化工程序建模中，單一演算法往往各有擅長與盲區：
- **線性模型（Ridge / Logistic Regression）**：擅長捕捉全域線性主趨勢、計算極快且可外推，但無法表達非線性曲率或交互項
- **Bagging 樹模型（Random Forest）**：能捕捉高階特徵交互並降低變異數，但預測面呈階梯狀分段常數，對極端值平滑外插能力有限
- **梯度提升樹（GBDT / XGBoost / LightGBM / CatBoost）**：透過序列殘差修正逼近複雜非線性邊界，單模型精度高，但在小樣本雜訊區易殘留局部波動
- **核方法（SVR / SVC）**：透過 RBF 核在高維特徵空間構造平滑決策邊界與中心操作視窗，與樹模型的軸平行切割形成高度互補

Stacking 透過元學習器量化每個模型在交叉驗證中的真實可靠性與互補程度，既保留最強單模型的精度，又吸收異質模型的互補資訊以進一步降低泛化誤差。

### 1.3 Stacking vs. 其他集成方法

| 特性 | Bagging | Boosting | Stacking |
| :--- | :--- | :--- | :--- |
| **基礎模型類型** | 同質（相同演算法，如多棵深決策樹） | 同質（相同弱學習器，如淺決策樹） | **異質（不同演算法家族）** |
| **訓練方式** | 並行獨立訓練（Bootstrap 抽樣） | 序列迭代訓練（逐步修正殘差） | **兩階段訓練（OOF 交叉驗證 + 元學習器）** |
| **組合方式** | 簡單平均／多數投票 | 依殘差梯度加權累加 | **元學習器學習最優權重與截距** |
| **主要統計目標** | 降低變異數（Variance） | 降低偏差（Bias） | **融合互補偏差與變異數以逼近雜訊下界** |
| **代表實作** | `RandomForest` | `XGBoost`, `LightGBM`, `CatBoost` | `StackingRegressor` / `StackingClassifier` |

---

## 二、Stacking 的數學原理

### 2.1 基本兩層架構

假設輸入特徵矩陣為 $X \in \mathbb{R}^{n \times p}$ （ $n$ 筆樣本， $p$ 個特徵），我們選定 $M$ 個異質基礎模型 $f_1, f_2, \ldots, f_M$ 與一個元學習器 $g$ ：

**第一層（Base Models）：**

$$
\hat{y}_1 = f_1(X), \quad \hat{y}_2 = f_2(X), \quad \ldots, \quad \hat{y}_M = f_M(X)
$$

**第二層（Meta-Learner）：**

$$
\hat{y}_{\mathrm{final}} = g(\hat{y}_1, \hat{y}_2, \ldots, \hat{y}_M)
$$

以常用的線性正則化元學習器（Ridge 回歸）為例，其預測方程式可明確寫為：

$$
\hat{y}_{\mathrm{final}} = b + \sum_{m=1}^{M} w_m \, \hat{y}_m
$$

其中 $w_m$ 為第 $m$ 個基礎模型學得的權重， $b$ 為偏差校正截距項；分類任務使用 `LogisticRegression` 作為元學習器並搭配機率輸出 $p_m = P_m(y = 1 \mid X)$ 時，則對應對數勝算（Log-Odds）融合模型：

$$
P_{\mathrm{final}}(y = 1 \mid X) = \sigma\!\left(b + \sum_{m=1}^{M} w_m \, p_m\right), \quad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

### 2.2 Out-of-Fold（OOF）交叉驗證訓練流程

為了避免元學習器對過度樂觀的訓練集預測產生過擬合，Stacking 強制使用 **$K$ 折交叉驗證（ $K$-Fold Cross-Validation）** 產生元特徵矩陣 $Z$ ：

**步驟 1：產生 Out-of-Fold 元特徵（訓練階段）**

將訓練集 $(X_{\mathrm{train}}, y_{\mathrm{train}})$ 劃分為 $K$ 個互斥子集（分類任務採用分層抽樣 `StratifiedKFold`）。對每一折 $k = 1, 2, \ldots, K$ ：
1. 在其餘 $K - 1$ 折（ $\mathcal{D}_{\mathrm{train}}^{(-k)}$ ）上訓練全部 $M$ 個基礎模型 $f_m^{(-k)}$
2. 對未見過的第 $k$ 折驗證樣本（ $\mathcal{D}_{\mathrm{valid}}^{(k)}$ ）產生預測值 $z_{i,m} = f_m^{(-k)}(x_i)$

收集所有 $K$ 折的驗證預測，拼組成與訓練集等長、完全無洩漏的元特徵矩陣 $Z \in \mathbb{R}^{n_{\mathrm{train}} \times M}$ ：

$$
Z = \begin{bmatrix} z_{1,1} & z_{1,2} & \cdots & z_{1,M} \\ z_{2,1} & z_{2,2} & \cdots & z_{2,M} \\ \vdots & \vdots & \ddots & \vdots \\ z_{n,1} & z_{n,2} & \cdots & z_{n,M} \end{bmatrix}
$$

**步驟 2：訓練元學習器**

以 OOF 元特徵矩陣 $Z$ 作為輸入、真實標籤 $y_{\mathrm{train}}$ 作為目標，最小化帶正則化項 $\Omega(g)$ 的經驗損失：

$$
g^* = \arg\min_g \left[ \mathcal{L}\big(y_{\mathrm{train}}, \, g(Z)\big) + \lambda \, \Omega(g) \right]
$$

其中回歸常用 MSE + L2 正則化（Ridge），分類常用 Binary Cross-Entropy + L2 正則化（Logistic Regression）。

**步驟 3：全量重訓基礎模型與測試推論**

1. 在**完整訓練集** $(X_{\mathrm{train}}, y_{\mathrm{train}})$ 上重新訓練每個基礎模型，得到最終部署版 $f_1^*, \ldots, f_M^*$
2. 對新測試樣本 $X_{\mathrm{test}}$ 計算基礎預測 $Z_{\mathrm{test}} = [f_1^*(X_{\mathrm{test}}), \ldots, f_M^*(X_{\mathrm{test}})]$
3. 送入已訓練的元學習器產生最終預測：

$$
\hat{y}_{\mathrm{final}} = g^*(Z_{\mathrm{test}})
$$

### 2.3 為什麼必須使用 Out-of-Fold 交叉驗證？

若直接以基礎模型在「同一份訓練集」上的擬合預測來訓練元學習器，會造成嚴重的**資料洩漏（Data Leakage）**：
- 高複雜度基礎模型（如深層 Random Forest 或 GBDT）在訓練集上幾乎零誤差，導致元學習器誤以為該模型永遠完美，把權重近乎 100% 押在最容易過擬合的模型上
- 較簡單但泛化穩健的模型（如 Ridge 或 SVR）因訓練集殘差較大而被錯誤排除

使用 OOF 交叉驗證可確保元學習器所看到的每一筆 $z_{i,m}$ 皆是基礎模型對「未見樣本」的真實泛化誤差分佈，從而學出真正能降低測試集誤差的最優組合權重。

---

## 三、`scikit-learn` 中的 Stacking 實作

### 3.1 `StackingRegressor`（回歸任務標準寫法）

對特徵尺度敏感的模型（如 `Ridge`、`SVR`）務必以 `Pipeline` 封裝 `StandardScaler()`，確保縮放統計量嚴格在每一折 CV 內部獨立估計：

```python
from sklearn.ensemble import StackingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

base_models = [
    ('ridge', Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])),
    ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
    ('gbdt', GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)),
    ('svr', Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf', C=10.0))]))
]

stacking_reg = StackingRegressor(
    estimators=base_models,
    final_estimator=Ridge(alpha=0.5),
    cv=5,
    passthrough=False
)

stacking_reg.fit(X_train, y_train)
y_pred = stacking_reg.predict(X_test)
```

### 3.2 `StackingClassifier`（分類任務標準寫法）

```python
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

base_classifiers = [
    ('lr', Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])),
    ('rf', RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42)),
    ('gbdt', GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)),
    ('svc', Pipeline([('scaler', StandardScaler()), ('svc', SVC(kernel='rbf', C=10.0, probability=True, class_weight='balanced', random_state=42))]))
]

stacking_clf = StackingClassifier(
    estimators=base_classifiers,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    stack_method='predict_proba'
)

stacking_clf.fit(X_train, y_train)
y_pred = stacking_clf.predict(X_test)
y_proba = stacking_clf.predict_proba(X_test)[:, 1]
```

### 3.3 核心超參數說明

| 參數 | 功能說明 | 化工建模實務建議 |
| :--- | :--- | :--- |
| `estimators` | 異質基礎模型清單 `[(name, estimator), ...]` | 3–5 個來自不同演算法家族的模型，尺度敏感者必裝 `Pipeline` |
| `final_estimator` | 第二層元學習器 | 簡單正則化線性模型（`Ridge`、`LogisticRegression`）避免過擬合 |
| `cv` | 生成 OOF 特徵的交叉驗證折數或分割器 | 回歸用 `5` 或 `KFold(5)`；分類用 `StratifiedKFold(5)`；時序用 `TimeSeriesSplit` |
| `stack_method` | 分類器傳給元學習器的輸出型態 | 推薦 `'predict_proba'`（保留機率信心度，訊息量遠勝硬標籤 `'predict'`） |
| `passthrough` | 是否將原始特徵 $X$ 併入元特徵矩陣 | 預設 `False`；開啟 `True` 時建議元學習器亦包 `StandardScaler` |
| `n_jobs` | 基礎模型與 CV 並行核心數 | Linux/Colab 可設 `-1`；Windows 巢狀 CV 若遇行程競爭可設 `1` |

### 3.4 `passthrough` 參數的數學機制與取捨

當 `passthrough=True` 時，元學習器接收擴增特徵矩陣 $Z_{\mathrm{ext}} \in \mathbb{R}^{n \times (M + p)}$ ：

$$
Z_{\mathrm{ext}} = [Z \mid X] = [\hat{y}_1, \hat{y}_2, \ldots, \hat{y}_M, \, x_1, x_2, \ldots, x_p]
$$

- **適用時機**：原始特徵維度不高（如 $p \le 15$ ），且元學習器搭配 `StandardScaler + Ridge` 正則化，可微調個別工況下的線性殘差偏差
- **風險警示**：若原始特徵維度很高且未經標準化，元學習器的正則化懲罰會被尺度差異扭曲，反而造成過擬合

---

## 四、化工領域的典型應用場景

| 應用場域 | 任務類型 | 基礎模型互補策略 | 工程核心效益 |
| :--- | :--- | :--- | :--- |
| **反應器出口溫度軟測量** | 連續回歸 | Ridge（線性主趨勢）+ RF/GBDT（催化劑二次衰減與交互項）+ SVR（核平滑插值） | 顯著壓低 RMSE，逼近感測器量測雜訊下界，減少超溫副反應 |
| **產品出廠品質分級品管** | 不平衡二元分類 | LR + RF + GBDT + SVC（RBF 捕捉對稱操作視窗）+ Logistic 元學習器 | 可依品管成本靈活切換標準模式（高 F1）或嚴格攔截模式（高良品 Precision 與高不良品 Recall） |
| **蒸餾塔多品質軟測量** | 多輸出回歸 | 以 `MultiOutputRegressor(StackingRegressor(...))` 同時預測塔頂純度、塔底溫度與回流比 | 兼顧各變數線性熱平衡與非線性汽液相平衡（VLE）特性 |
| **化工製程異常預警** | 極度不平衡分類 | 結合類別加權基礎模型與 `predict_proba` 機率融合 | 透過平滑校準機率支援多層級警報門檻（預警 / 聯鎖 / 急停） |

---

## 五、實作案例與最新結果深度分析

本章節所有數據、報表、模型權重與視覺化圖檔均 **100% 同步**自下列兩份已驗證並乾淨重跑之 Jupyter Notebook：
- **回歸實作**：[Unit13_Stacking_Regression.ipynb](Unit13_Stacking_Regression.ipynb)（輸出目錄：`outputs/P3_Unit13_Stacking_Regression/`）
- **分類實作**：[Unit13_Stacking_Classification.ipynb](Unit13_Stacking_Classification.ipynb)（輸出目錄：`outputs/P3_Unit13_Stacking_Classification/`）

---

### 5.1 案例 1：化工反應器出口溫度預測（回歸任務）

#### 5.1.1 問題描述與物理資料生成方程式

模擬連續攪拌槽反應器（CSTR）在 1,000 組操作工況下的穩態量測資料，以 7 個操作變數預測出口溫度 `outlet_temp` (°C)：
- `flow_rate` ($Q$)：進料流量（10–50 L/min）
- `inlet_temp` ($T_{\mathrm{in}}$)：進料溫度（50–100 °C）
- `concentration` ($C$)：反應物濃度（0.5–2.0 mol/L）
- `pressure` ($P$)：反應壓力（1–5 bar）
- `catalyst_age` ($t_{\mathrm{cat}}$)：催化劑使用時間（0–1,000 hours）
- `stirring_speed` ($\omega$)：攪拌速度（100–500 rpm）
- `residence_time` ($t_r$)：停留時間（5–30 min）

出口溫度由線性主項、非線性交互／週期／老化衰減項及高斯量測雜訊疊加而成：

$$
T_{\mathrm{outlet}} = 100 + T_{\mathrm{linear}} + T_{\mathrm{nonlinear}} + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 5.0^2)
$$

$$
T_{\mathrm{linear}} = 0.8\,T_{\mathrm{in}} + 2.0\,C + 5.0\,P - 0.01\,t_{\mathrm{cat}}
$$

$$
T_{\mathrm{nonlinear}} = 0.05\,Q \cdot C + 0.002\,\omega^{1.5} + 10\sin\!\left(\frac{t_r}{5}\right) - 0.0001\,t_{\mathrm{cat}}^2
$$

此設定具備明確的**理論不可約誤差下界（Irreducible Noise Floor）**： $\sigma = 5.00$ °C，亦即任何無偏模型在測試集上的 RMSE 理論上無法長期低於 $5.00$ °C。資料以 80% / 20% 切分為訓練集（800 筆，平均 $152.99$ °C、標準差 $36.70$ °C）與測試集（200 筆，平均 $148.49$ °C、標準差 $36.65$ °C），涵蓋溫度區間 $52.44$ 至 $235.14$ °C。

#### 5.1.2 特徵相關性與物理判讀

![Chemical Reactor Feature Correlation Matrix](outputs/P3_Unit13_Stacking_Regression/figs/correlation_matrix.png)

**圖 5.1：化工反應器特徵相關係數熱力圖**

| 特徵變數 | 與 `outlet_temp` 之 Pearson 相關係數 $r$ | 物理意義與影響特性 |
| :--- | :---: | :--- |
| `catalyst_age` | **-0.8624** | 強負相關：催化劑隨運轉時間呈二次加速失活（ $-0.0001\,t_{\mathrm{cat}}^2$ ），主導出口溫度下降 |
| `inlet_temp` | **+0.2764** | 中等正相關：進料顯熱直接傳遞至出口（ $+0.8\,T_{\mathrm{in}}$ ） |
| `stirring_speed` | **+0.2340** | 正相關：攪拌強化質傳與混合，呈冪次非線性項（ $+0.002\,\omega^{1.5}$ ） |
| `pressure` | **+0.2123** | 正相關：反應壓力提升氣液溶解與反應放熱（ $+5.0\,P$ ） |
| `residence_time` | **-0.1930** | 弱負相關：因含週期正弦振盪項（ $+10\sin(t_r/5)$ ），線性係數僅捕捉部分趨勢 |
| `concentration` | **+0.0680** | 弱正相關：主要透過流量交互項（ $+0.05\,Q \cdot C$ ）發揮作用 |
| `flow_rate` | **-0.0110** | 線性相關趨近零：單獨無主效應，僅透過與濃度之乘積交互項貢獻放熱 |

輸入特徵兩兩間之 $|r| \le 0.06$ ，近乎正交獨立，有利於不同家族的基礎模型分別萃取各自擅長的非線性結構。

#### 5.1.3 基礎模型與 Stacking 完整實測對比

四個異質基礎模型皆於 `Pipeline` 內部封裝尺度縮放（`Ridge` 與 `SVR` 內建 `StandardScaler`），搭配 5-Fold 交叉驗證比較兩種 Stacking 組態（`passthrough=False` 使用 `Ridge(alpha=0.5)` 元學習器；`passthrough=True` 使用 `StandardScaler + Ridge(alpha=1.0)` 元學習器）：

**表 5.1：化工反應器溫度預測 — 基礎模型與 Stacking 性能總表（訓練集 800 筆 / 測試集 200 筆）**

| 模型 | 5-Fold CV $R^2$ | CV $R^2$ Std | 5-Fold CV RMSE (°C) | Test $R^2$ | Test RMSE (°C) | Test MAE (°C) | 測試排名 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge** (`Pipeline`) | 0.9309 | 0.0062 | 9.549 | 0.9272 | 9.863 | 7.877 | 6 |
| **SVR** (`Pipeline`, RBF) | 0.9386 | 0.0087 | 9.024 | 0.9488 | 8.277 | 6.193 | 5 |
| **Random Forest** (`depth=10`) | 0.9387 | 0.0060 | 8.965 | 0.9495 | 8.212 | 6.407 | 4 |
| **GBDT** (最佳單一基礎模型) | 0.9565 | 0.0057 | 7.539 | 0.9588 | 7.424 | 5.852 | 3 |
| **Stacking (`passthrough=False`)** | **0.9653** | **0.0051** | **6.739** | **0.9670** | **6.639** | **5.211** | **2** |
| **Stacking (`passthrough=True`)** | **0.9672** | **0.0043** | **6.552** | **0.9677** | **6.575** | **5.238** | **1** |

**關鍵量化突破：**
1. **顯著超越所有單一基礎模型**：標準 Stacking（`passthrough=False`，訓練時間 4.36 秒）將測試集 $R^2$ 由最佳單模型 GBDT 的 `0.9588` 推升至 **`0.9670`（+0.86%）**，**Test RMSE 大幅下降 10.58%**（`7.424` → **`6.639 °C`**），**Test MAE 下降 10.95%**（`5.852` → **`5.211 °C`**），且 5-Fold CV 標準差同步縮減至 `0.0051`。
2. **逼近物理量測雜訊下界**：扣除原始系統雜訊 $\sigma = 5.000$ °C 後，Stacking 的額外模型誤差（Excess Error）僅剩 $1.639$ °C；開啟 `passthrough=True` 後測試集 RMSE 更進一步壓低至 **`6.575 °C`**（ $R^2 = \mathbf{0.9677}$ ，CV 標準差降至 `0.0043`）。
3. **單一基礎模型精確排序**：四個基礎模型在測試集的真實表現排序為 **GBDT（0.9588） > Random Forest（0.9495） > SVR（0.9488） > Ridge（0.9272）**，CV 與 Test 指標高度一致，無過擬合現象。

#### 5.1.4 元學習器實測權重與殘差互補性解析

從已訓練之 `stacking_model.final_estimator_` 直接萃取的真實線性組合方程式如下：

$$
\hat{y}_{\mathrm{stack}} = -8.0065 + 0.2161\,\hat{y}_{\mathrm{ridge}} - 0.0373\,\hat{y}_{\mathrm{rf}} + 0.6256\,\hat{y}_{\mathrm{gbdt}} + 0.2478\,\hat{y}_{\mathrm{svr}}
$$

**表 5.2：基礎模型元權重與測試集殘差相關係數矩陣（揭示異質多樣性機制）**

| 基礎模型 | 元學習器實測權重 $w_m$ | 絕對權重佔比 (%) | 與 `RIDGE` 殘差相關 | 與 `RF` 殘差相關 | 與 `GBDT` 殘差相關 | 與 `SVR` 殘差相關 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GBDT** | **+0.6256** | **55.52%** | 0.419 | **0.893** | 1.000 | 0.640 |
| **SVR** | **+0.2478** | **21.99%** | 0.635 | 0.596 | 0.640 | 1.000 |
| **Ridge** | **+0.2161** | **19.18%** | 1.000 | 0.365 | 0.419 | 0.635 |
| **RF** | **-0.0373** | **3.31%** | 0.365 | 1.000 | **0.893** | 0.596 |

**教科書級核心發現 — 為什麼測試集排名第 2 的 Random Forest 權重反而接近零（-0.0373），而最弱的 Ridge 卻拿到 +0.2161？**
- 檢視表 5.2 右側殘差相關矩陣可知：**RF 與 GBDT 的殘差相關係數高達 `0.893`**！因為兩者同屬決策樹家族，犯錯的模式高度重疊，GBDT 已涵蓋 RF 的大部分非線性訊號，因此正則化元學習器自動將冗餘的 RF 權重壓縮至 `-0.0373`（僅作為微幅偏差修正）。
- 反觀 **Ridge（與 GBDT 殘差相關僅 `0.419`）** 與 **SVR（與 GBDT 殘差相關 `0.640`）** 屬於完全異質的線性與 RBF 核模型，能有效填補樹模型在極端區間的階梯截斷誤差，因此分別獲得 **+21.6%** 與 **+24.8%** 的關鍵權重！這直接以實測數據證明：**Stacking 的威力源自「低殘差相關性的異質多樣性」，而非盲目堆疊高分同質模型**。

#### 5.1.5 Parity Plot、元權重與殘差診斷視覺化

![Predictions Comparison and RMSE Benchmark](outputs/P3_Unit13_Stacking_Regression/figs/predictions_comparison.png)

**圖 5.2：各基礎模型與 Stacking 之測試集 Parity Plot（前五子圖）及 RMSE 與雜訊下界對照（第六子圖）**

- **Ridge**（ $R^2 = 0.9272$ ）在低溫（ $< 100$ °C）與高溫（ $> 200$ °C）呈現明顯二次曲率彎折（低溫偏高、高溫偏低），反映線性模型無法擬合 $-0.0001\,t_{\mathrm{cat}}^2$ 催化劑二次失活。
- **RF**（ $0.9495$ ）與 **SVR**（ $0.9488$ ）大幅拉直主對角線，但低溫端仍具若干離群點；**GBDT**（ $0.9588$ ）緊密度再升級。
- **Stacking**（ $0.9670$ ，綠色）在全溫度區間（58–220 °C）的散點最為緊密收斂；第六子圖直觀展示 Stacking（`6.64 °C`）與 Stacking PT（`6.57 °C`）最貼近紅色虛線理論雜訊下界（ $\sigma = 5.0$ °C）。

![Meta-Learner Weights and Residual Diagnostics](outputs/P3_Unit13_Stacking_Regression/figs/meta_weights_and_residuals.png)

**圖 5.3：回歸元學習器實測權重長條圖（左）與 Stacking 測試集殘差常態診斷圖（右）**

- **無偏且近似常態之殘差分佈**：測試集殘差平均為 **`-0.1272 °C`**（近乎無偏）、標準差 **`6.6375 °C`**、偏態 **`-0.1039`**（高度對稱）；落於 $\pm 1\sigma$ 與 $\pm 2\sigma$ 區間內的樣本比例分別為 **68.0%** 與 **94.5%**，與標準常態分佈理論值（68.3% / 95.4%）高度一致，證實已無顯著未捕捉之系統性非線性殘留。

#### 5.1.6 無洩漏部署推論驗證

由於 `StandardScaler` 已封裝在 `Ridge` 與 `SVR` 的內部 `Pipeline` 中，生產環境載入 `stacking_regressor.joblib` 後**直接輸入原始物理單位特徵**即可推論（無須額外管理外部 `scaler.joblib`）：

```python
import joblib
import pandas as pd

loaded_model = joblib.load('outputs/P3_Unit13_Stacking_Regression/models/stacking_regressor.joblib')
sample_reactor = pd.DataFrame([{
    'flow_rate': 30.0, 'inlet_temp': 75.0, 'concentration': 1.25,
    'pressure': 3.0, 'catalyst_age': 500.0, 'stirring_speed': 300.0, 'residence_time': 15.0
}])
pred_temp = loaded_model.predict(sample_reactor)[0]
print(f"Predicted Outlet Temp: {pred_temp:.2f} °C")  # 實測輸出: 161.21 °C (無雜訊真值: 161.18 °C, 誤差僅 +0.03 °C)
```

---

### 5.2 案例 2：化工產品品質分類（4：1 不平衡分類與雙元學習器策略）

#### 5.2.1 問題描述與對稱操作視窗生成公式

模擬化工批次產品品管檢測資料（1,000 筆，6 個製程參數），目標變數 `quality` 為二元品質判定（`1 = Good` 合格 800 筆 / 80%，`0 = Defective` 不合格 200 筆 / 20%，**4：1 不平衡分類**）。採用分層切分（`stratify=y`）劃分為訓練集 800 筆（640 良 / 160 不良）與測試集 200 筆（160 良 / 40 不良）。

潛在品質評分方程式結合了單調效應、**對稱 V 型最佳操作視窗**（偏離中性 $\mathrm{pH} = 7.0$ 或最佳反應溫度 $T = 75$ °C 皆會導致品質劣化）與冗餘干擾特徵 `viscosity`：

$$
S_{\mathrm{quality}} = \frac{\mathrm{purity} - 85}{15} \times 5 - 2\,|\mathrm{pH} - 7.0| - \frac{|T - 75|}{25} \times 3 + 0.5\,P + 3\,r_{\mathrm{cat}} + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 1^2)
$$

$$
y = \begin{cases} 1 \; (\mathrm{Good}), & S_{\mathrm{quality}} > Q_{0.20}(S_{\mathrm{quality}}) = 0.0086 \\ 0 \; (\mathrm{Defective}), & \text{otherwise} \end{cases}
$$

#### 5.2.2 探索性數據分析：為何線性相關係數看不到操作視窗？

![Class Distribution](outputs/P3_Unit13_Stacking_Classification/figs/class_distribution.png)

**圖 5.4：產品品質類別分佈與比例（4：1 不平衡，綠色 = 合格 80.0%，紅色 = 不合格 20.0%）**

![Product Quality Correlation Matrix](outputs/P3_Unit13_Stacking_Classification/figs/correlation_matrix.png)

**圖 5.5：化工產品品質特徵相關係數矩陣**

**表 5.3：各品檢特徵與 `quality` 之實測 Pearson 相關係數與物理判讀**

| 特徵變數 | 操作範圍 | 實測 Pearson $r$ | 物理意義與統計診斷 |
| :--- | :---: | :---: | :--- |
| `purity` | 85–100 % | **+0.4413** | 最強單調正相關：高純度直接提升品質評分 |
| `pressure` | 1–5 bar | **+0.1939** | 中弱單調正相關：較高反應壓力有利轉化率 |
| `catalyst_ratio` | 0.1–0.5 % | **+0.0446** | 弱單調正相關：催化劑比例在 0.1–0.5 範圍貢獻較小 |
| `ph_value` | 5.0–9.0 | **+0.0201** | **線性 $r \approx 0$ 陷阱！** 因對 $\mathrm{pH} = 7.0$ 對稱扣分（ $-2|\mathrm{pH}-7|$ ），左右正負抵銷 |
| `viscosity` | 1–10 cP | **-0.0118** | 設計之純雜訊干擾特徵，與真實品質獨立 |
| `temperature` | 50–100 °C | **-0.0220** | **線性 $r \approx 0$ 陷阱！** 因對 $T = 75$ °C 對稱扣分（ $-3|T-75|/25$ ），左右正負抵銷 |

![Feature Distributions by Quality](outputs/P3_Unit13_Stacking_Classification/figs/feature_distributions.png)

**圖 5.6：六項特徵之合格（綠）與不合格（紅）分佈直方圖（虛線標示最佳操作點 $\mathrm{pH} = 7.0$ 與 $T = 75$ °C）**

- 從圖 5.6 可一目了然：`purity` 越低紅色不良品越多；`viscosity` 紅綠比例處處均勻；而 **`ph_value` 與 `temperature` 的紅色不良品明確聚集在左右兩側極端區間、綠色良品集中在中央虛線視窗附近**！這完美解釋了為何線性模型 `LogisticRegression` 的 CV ROC-AUC 僅 `0.8390`，而能捕捉對稱視窗的非線性模型（RF、GBDT、SVC）可一舉突破 `0.920+`。

#### 5.2.3 雙重平衡陷阱與兩種 Stacking 元學習器策略實測對比

四個異質基礎分類器（`LR` 與 `SVC` 封裝於 `StandardScaler` Pipeline 內，且 `LR`、`RF`、`SVC` 設 `class_weight='balanced'`）以 `StratifiedKFold(5)` 搭配 `stack_method='predict_proba'` 訓練兩種元學習器策略：
- **`STACKING_STD`（Standard Meta，`class_weight=None`）**：避免雙重平衡，保留精準校準機率與最高 5-Fold CV F1。
- **`STACKING_BAL`（Balanced Meta，`class_weight='balanced'`）**：於第二層再次強化少數類懲罰，打造嚴格攔截不良品的品管模式。

**表 5.4：化工產品品質分類 — 基礎分類器與雙 Stacking 策略完整實測總表**

| 模型 | 5-Fold CV F1 | CV ROC-AUC | Test Acc | Good Prec | Good Rec | Test Good F1 | **Defective Rec** | Macro F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR** (`Pipeline`, Bal) | 0.8291 (±0.0282) | 0.8390 | 0.750 | 0.9435 | 0.7312 | 0.8239 | **0.825** | 0.6965 | 0.8539 | 0.9601 |
| **RF** (`depth=10`, Bal) | 0.9178 (±0.0098) | 0.9205 | 0.860 | 0.8882 | **0.9438** | 0.9152 | 0.525 | 0.7576 | **0.9195** | **0.9794** |
| **GBDT** (`depth=5`) | 0.9218 (±0.0186) | 0.9221 | **0.875** | 0.9042 | **0.9438** | **0.9235** | 0.600 | **0.7905** | 0.9080 | 0.9743 |
| **SVC** (`Pipeline`, Bal) | 0.9121 (±0.0180) | 0.9231 | 0.830 | 0.9200 | 0.8625 | 0.8903 | 0.700 | 0.7563 | 0.9098 | 0.9765 |
| **STACKING_STD (標準元)** | **0.9305** (±0.0135) | 0.9257 | 0.870 | 0.9036 | 0.9375 | 0.9202 | 0.600 | 0.7844 | 0.9166 | 0.9783 |
| **STACKING_BAL (嚴格品管)** | 0.9024 (±0.0207) | **0.9269** | 0.840 | **0.9444** | 0.8500 | 0.8947 | **0.800** | 0.7807 | 0.9166 | 0.9783 |

**深度工程解讀（客觀呈現每一項真實優勢與權衡）：**
1. **5-Fold 交叉驗證全面稱霸**：在代表泛化穩健度的 5-Fold Stratified CV 指標上，**`STACKING_STD` 拿下全場最高 CV F1（`0.9305`）**（領先 GBDT `0.9218` 與 RF `0.9178`），**`STACKING_BAL` 拿下全場最高 CV ROC-AUC（`0.9269`）**（緊隨其後為 `STACKING_STD` 的 `0.9257`，雙雙超越所有單一基礎模型！）。
2. **解開「雙重平衡（Double Balancing）」效應**：
   - 當基礎層已加權、元學習器又設 `class_weight='balanced'` 時，元截距會由 `-3.5382` 進一步下拉至 `-5.4231`，使預設決策邊界變得更保守（更傾向將邊界批次判為不良品以便複檢）。
   - 因此 **`STACKING_BAL` 的不良品攔截率（Defective Recall）一舉達 80.0%（32/40）**，遠勝 RF（52.5%）與 GBDT（60.0%），且**出廠良品精確率（Good Precision）達全場最高 94.44%**（僅 8 筆漏網不良品）；代價是 24 筆合格批次被攔下複檢（Good Recall 85.0%、Test Good F1 0.8947）。
   - 反之，若改用 **`STACKING_STD`** 取消雙重平衡，Test Accuracy 立即回升至 `0.870`、Test Good F1 回升至 `0.9202`（近乎追平 GBDT 的 `0.9235`），且維持更高的 Test ROC-AUC（`0.9166` vs. GBDT `0.9080`）。
3. **誠實解讀測試集排序**：在 200 筆單次測試集切分中，RF 的 Test ROC-AUC（`0.9195`）略高於 Stacking（`0.9166`，僅差 0.0029），GBDT 的 Test Good F1（`0.9235`）略高於 `STACKING_STD`（`0.9202`，僅差 0.0033），但 RF 的不良品攔截率僅 `52.5%`、GBDT 僅 `60.0%`；結合 5-Fold CV 表現（CV F1 與 CV ROC-AUC 皆為 Stacking 奪冠）與雙模式切換彈性，Stacking 在實務品管上具備最優的整體穩健性與風險可控性。

#### 5.2.4 ROC 曲線、雙混淆矩陣與元權重視覺化

![ROC Curves Comparison](outputs/P3_Unit13_Stacking_Classification/figs/roc_curves_comparison.png)

**圖 5.7：四個基礎分類器與雙 Stacking 策略之測試集 ROC 曲線對比**

- 兩組 Stacking 的 ROC 曲線幾乎完全重合（Test ROC-AUC 同為 **`0.9166`**，PR-AUC **`0.9783`**），印證調整元學習器 `class_weight` 主要改變的是**機率截距與操作門檻點**，而非破壞整體排序辨別能力；在低偽陽率（FPR < 0.1）嚴格品管區間，Stacking 曲線緊貼最左上包絡線。

![Side-by-Side Confusion Matrices](outputs/P3_Unit13_Stacking_Classification/figs/confusion_matrix.png)

**圖 5.8：標準元學習器（左）與平衡加權元學習器（右）測試集混淆矩陣對照**

- **左圖（`STACKING_STD`）**：`TN = 24, FP = 16, FN = 10, TP = 150`（Accuracy 87.0%，僅誤攔 10 批良品，但有 16 批不良品流入市場，適用一般工業級產線）。
- **右圖（`STACKING_BAL`）**：`TN = 32, FP = 8, FN = 24, TP = 136`（Accuracy 84.0%，成功攔截 **80.0%** 不良品，流出不良品直接砍半至 8 批、出貨良率高達 **94.4%**，適用電子級／醫藥級高規化學品品管）。

![Classification Meta Weights and Metrics](outputs/P3_Unit13_Stacking_Classification/figs/meta_weights_and_metrics.png)

**圖 5.9：分類元學習器學得之對數勝算權重（左）與全模型四核心指標權衡比較（右）**

- **元學習器實測權重**：`Standard Meta` 為 **`SVC (+2.77) > RF (+1.99) > GBDT (+1.33) > LR (+1.09)`**（截距 `-3.54`）；`Balanced Meta` 為 **`SVC (+3.08) > RF (+2.75) > GBDT (+1.09) > LR (+1.02)`**（截距 `-5.42`）。
- **物理意義**：RBF 核的 **SVC** 天然擅長刻劃圓形／菱形對稱中心視窗（ $\mathrm{pH} \approx 7, T \approx 75$ °C），因此獲得最高融合權重；**RF** 與 **GBDT** 補足純度與壓力的軸向切分邊界，而 **LR** 雖然單模型較弱，仍提供全域單調線性底盤。

#### 5.2.5 無洩漏部署推論驗證（切勿外部重複縮放）

```python
import joblib
import pandas as pd

loaded_std = joblib.load('outputs/P3_Unit13_Stacking_Classification/models/stacking_classifier.joblib')
loaded_bal = joblib.load('outputs/P3_Unit13_Stacking_Classification/models/stacking_classifier_balanced.joblib')

test_batches = pd.DataFrame([
    {'purity': 95.5, 'viscosity': 5.2, 'ph_value': 7.1, 'temperature': 76.0, 'pressure': 3.8, 'catalyst_ratio': 0.35},
    {'purity': 86.5, 'viscosity': 4.8, 'ph_value': 5.3, 'temperature': 94.0, 'pressure': 1.5, 'catalyst_ratio': 0.15}
])

# 直接傳入原始物理特徵（Pipeline 內部會自動對 LR 與 SVC 進行標準化！）
print("Std Meta P(Good):", loaded_std.predict_proba(test_batches)[:, 1])  # [0.9722, 0.0777]
print("Bal Meta P(Good):", loaded_bal.predict_proba(test_batches)[:, 1])  # [0.9186, 0.0159]
```

- **Batch A（最佳視窗內）**：`Std Meta` 判為合格（97.22%）、`Bal Meta` 亦判為合格（91.86%）。
- **Batch B（偏離視窗，低純度 + 過酸 pH 5.3 + 高溫 94 °C）**：`Std Meta` 判為不合格（7.77%）、`Bal Meta` 更果斷判為不合格（1.59%）。

---

### 5.3 雙實戰案例綜合對比

| 比較維度 | 案例 1：反應器溫度預測（回歸） | 案例 2：產品品質判定（不平衡分類） |
| :--- | :--- | :--- |
| **數據結構與特性** | 1,000 × 7，含交互項、週期項與催化劑二次衰減（ $\sigma = 5.0$ °C） | 1,000 × 6，4：1 不平衡，含對稱 V 型最佳操作視窗與雜訊特徵 |
| **異質基礎模型** | `Ridge(Pipe)`, `RF`, `GBDT`, `SVR(Pipe)` | `LR(Pipe)`, `RF`, `GBDT`, `SVC(Pipe)` |
| **元學習器與主導權重** | `Ridge(0.5)`：GBDT (+0.63) > SVR (+0.25) > Ridge (+0.22) > RF (-0.04) | `LogisticRegression`：SVC (+2.77–3.08) > RF (+1.99–2.75) > GBDT (+1.09–1.33) > LR (+1.02–1.09) |
| **核心實測突破** | Test RMSE **降 10.58%**（7.42 → 6.64 °C；PT 達 6.57 °C），逼近 $\sigma = 5.0$ °C 下界 | 5-Fold CV F1 **0.9305**（Std 最高）；CV ROC-AUC **0.9269**、Defective Recall **80.0%**、Good Prec **94.4%**（Bal 最高） |
| **單次訓練耗時** | 4.36 秒（5-Fold CV） | 4.02 秒 / 3.98 秒（5-Fold Stratified CV） |
| **主要工程啟示** | 元學習器自動抑制與 GBDT 高度共線的 RF（殘差 $r = 0.893$ ），驗證異質多樣性價值 | 警惕「雙重平衡」對預設門檻的位移效應，依品管誤判成本靈活選擇 Std 或 Bal 元學習器 |

---

## 六、基礎模型與元學習器的選型原則

### 6.1 基礎模型選擇原則：低殘差相關性的異質多樣性

選擇基礎模型時，目標不是把 5 個微調過超參數的隨機森林疊在一起，而是確保各模型具備**截然不同的假設空間與誤差型態**：

| 演算法家族 | 代表模型 | 擅長之化工物理結構 | 須注意之前處理 |
| :--- | :--- | :--- | :--- |
| **正則化線性模型** | `Ridge`, `Lasso`, `LogisticRegression` | 全域線性趨勢、質量／能量平衡主效應 | 必裝 `StandardScaler` Pipeline |
| **Bagging 樹集成** | `RandomForest`, `ExtraTrees` | 多變量交互項、對異常點具高度穩健性 | 無須標準化 |
| **Boosting 樹集成** | `GBDT`, `XGBoost`, `LightGBM`, `CatBoost` | 複雜非線性曲率、分段反應動力學邊界 | 無須標準化，須控管樹深防過擬合 |
| **核方法（Kernel）** | `SVR`, `SVC`（RBF / Poly） | 高維平滑邊界、對稱中心最佳操作視窗 | 必裝 `StandardScaler` Pipeline；分類須設 `probability=True` |
| **近鄰與神經網路** | `KNN`, `MLP` | 局部流形結構、高度平滑非線性函數 | 必裝 `StandardScaler` Pipeline |

> **數量黃金法則**：實務上以 **3–5 個異質基礎模型** 為最佳平衡點。模型過多（例如同時放 10 個樹模型）只會增加共線性與計算成本，對泛化誤差改善微乎其微。

### 6.2 元學習器選擇原則：簡單、正則化、低自由度

元學習器僅負責學習「如何加權融合並修正偏差」，絕不應重新擬合高維複雜非線性邊界：

- **回歸推薦**：`Ridge(alpha=0.1~10.0)`（通用首選，自動平滑共線基礎模型權重）、`Lasso` / `ElasticNet`（希望將冗餘基礎模型權重精確歸零時）、`RidgeCV`（自動透過內建留一法挑選最佳 $\alpha$ ）。
- **分類推薦**：`LogisticRegression(C=0.1~1.0, max_iter=1000)`（輸出平滑校準機率；若基礎層已平衡權重，預設 `class_weight=None` 避免雙重平衡；僅於極端品管攔截需求下才啟用 `class_weight='balanced'` 或透過驗證集調整決策門檻）。
- **避免使用**：深層隨機森林、深層 GBDT 或多層神經網路作為元學習器，極易在低維元特徵空間 $Z \in \mathbb{R}^{n \times M}$ 上嚴重過擬合。

### 6.3 交叉驗證分割器選擇

| 資料型態 | 建議之 `cv` 設定 | 理由 |
| :--- | :--- | :--- |
| **一般連續回歸（獨立樣本）** | `KFold(n_splits=5, shuffle=True, random_state=42)` | 充分運用資料、維持穩定 OOF 估計 |
| **類別不平衡分類** | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | 確保每一折維持相同良／不良品比例 |
| **化工時序監測數據** | `TimeSeriesSplit(n_splits=5)` | 嚴守因果順序，防止未來操作資料洩漏至過去 |
| **多批次／多廠區資料** | `GroupKFold(n_splits=5)` | 確保同一批次樣本不跨訓練折與驗證折 |

---

## 七、超參數調整與計算成本權衡

### 7.1 兩階段調參策略

直接對整個 Stacking 進行聯合網格搜尋（Grid Search）會造成組合爆炸。工程標準做法為**兩階段調參**：

1. **階段一（獨立調優基礎模型）**：先針對各異質基礎模型單獨以 5-Fold CV 調整核心參數（如 Ridge 的 `alpha`、RF 的 `max_depth`、GBDT 的 `learning_rate` 與 `max_depth`、SVR/SVC 的 `C` 與 `gamma`），剔除本質失效的弱模型。
2. **階段二（調優元學習器與結構參數）**：固定表現優異之基礎模型組合，僅搜尋元學習器正則化強度（如 `final_estimator__alpha` 或 `final_estimator__C`）與 `passthrough` 開關。

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge

param_grid = {
    'final_estimator__alpha': [0.1, 0.5, 1.0, 5.0],
    'passthrough': [False, True]
}

grid = GridSearchCV(
    StackingRegressor(estimators=base_models, final_estimator=Ridge(), cv=5),
    param_grid=param_grid,
    cv=3,
    scoring='neg_root_mean_squared_error'
)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)
```

### 7.2 計算複雜度考量

假設有 $M$ 個基礎模型與 $K$ 折交叉驗證：
- **訓練複雜度**： $O\!\left((K + 1) \sum_{m=1}^{M} T_{\mathrm{base},m}\right) + O(T_{\mathrm{meta}})$ （ $K$ 次 OOF 訓練 + 1 次全訓練集重訓）
- **推論延遲**： $O\!\left(\sum_{m=1}^{M} P_{\mathrm{base},m}\right) + O(P_{\mathrm{meta}})$ （須串聯執行全部 $M$ 個基礎模型推論）

因此當化工現場要求 **毫秒級（< 1 ms）高頻控制迴路推論** 時，可將 Stacking 用作離線軟測量基準或透過知識蒸餾（Knowledge Distillation）壓縮至單一輕量模型部署。

---

## 八、最佳實踐與五大常見地雷

### 8.1 化工 Stacking 五大黃金守則

1. **多樣性優先於數量**：檢查基礎模型在驗證集上的**殘差相關係數矩陣**，優先組合殘差相關性低的異質模型（如線性 + 樹 + 核方法）。
2. **尺度敏感模型一律封裝於 `Pipeline`**：將 `StandardScaler()` 包在 `Ridge`、`LR`、`SVR`、`SVC` 內部，既杜絕 CV 洩漏，也讓 `.joblib` 部署只需傳入原始特徵。
3. **強制使用 OOF 交叉驗證**：絕不以訓練集直接擬合預測訓練元學習器（避免資料洩漏導致元學習器過度偏袒高複雜度過擬合模型）。
4. **元學習器維持簡單且正則化**：優先選用 `Ridge` 與 `LogisticRegression`，並印出 `final_estimator_.coef_` 檢查權重是否合乎物理直覺。
5. **不平衡分類警惕「雙重平衡」**：不可在無意間於基礎層與元層同時疊加 `class_weight='balanced'`；應明確區分「標準最大 F1 模式」與「嚴格品管高攔截模式」。

### 8.2 五大常見實作錯誤對照

| 常見地雷 | 錯誤後果 | 正確修正作法 |
| :--- | :--- | :--- |
| **1. 用訓練集預測直接訓練元學習器** | 嚴重資料洩漏，過擬合模型獨佔權重 | 交由 `StackingRegressor` / `StackingClassifier` 內建 `cv=5` 產生 OOF 特徵 |
| **2. 未將 `StandardScaler` 包進 `Pipeline`** | CV 統計量洩漏，且部署時容易發生重複縮放災難 | 每個尺度敏感基礎模型獨立包裝 `Pipeline([('scaler', StandardScaler()), ...])` |
| **3. 堆疊大量同質樹模型** | 殘差高度共線（如 $r \approx 0.9$ ），訓練耗時暴增但幾乎無精度增益 | 控制 3–5 個異質家族模型（線性 + Bagging + Boosting + Kernel） |
| **4. 雙重 `class_weight='balanced'`** | 截距過度下移，導致預設門檻下多數類 Recall 與整體 F1 驟降 | 基礎層已平衡時，元學習器優先採 `class_weight=None` 或明確依成本調整閾值 |
| **5. 在測試集上反覆挑選模型組合** | 測試集過度樂觀（Test Set Leakage），上線精度崩盤 | 嚴格以 `5-Fold CV` 分數決定基礎模型組合與元學習器超參數，測試集僅評估一次 |

---

## 九、Stacking 的優勢、局限與適用時機

### 9.1 優勢與局限

| 優勢 | 局限與工程代價 |
| :--- | :--- |
| 融合異質假設空間，實測穩定壓低預測誤差與 CV 變異數 | 訓練時間為單模型的 $(K+1) \times M$ 倍，維護成本較高 |
| 正則化元學習器可自動抑制冗餘或表現欠佳之基礎模型 | 多層融合使單筆樣本的局部特徵解釋性不如單一樹模型 |
| 支援回歸、分類、多輸出與靈活之品管風險門檻切換 | 推論延遲隨基礎模型數線性增加，不適用微秒級硬體聯鎖 |
| 搭配 `Pipeline` 可打包為單一 `.joblib` 物件一鍵部署 | 當單一模型已逼近雜訊下界或資料量極少（< 200 筆）時，邊際增益有限 |

### 9.2 何時該使用 Stacking？

- **建議使用**：預測精度直接牽動高昂原料／能耗／品管成本（如高值特用化學品軟測量、出廠品質把關）、資料結構同時混合線性主趨勢與局部非線性視窗、且具備充足訓練樣本與離線重訓資源。
- **不建議使用**：樣本數極少（< 150 筆，易導致元學習器高變異）、要求極致毫秒級邊緣推理、或法規明確要求完全白箱線性方程式可追溯性。

---

## 十、進階延伸、參考文獻與課後練習

### 10.1 進階架構延伸

1. **Blending（混合法）**：以單一固定保留驗證集（Hold-out Validation Set）取代 $K$-Fold CV 生成元特徵；計算較快，但可用訓練資料減少且對切分較敏感，通常僅用於超大規模數據。
2. **Multi-Level Stacking（多層堆疊）**：建立 Level-0 → Level-1 → Level-2 三層架構，常見於大型數據競賽，但在一般化工中小型資料集上過擬合風險極高，實務多以兩層為主。
3. **動態工況加權（Feature-Weighted Linear Stacking, FWLS）**：透過 `passthrough=True` 或特徵交互項，讓不同基礎模型的權重隨反應器操作工況動態調整。

### 10.2 經典文獻與官方文件

- **Wolpert, D. H. (1992).** *Stacked Generalization*. Neural Networks, 5(2), 241–259.
- **Breiman, L. (1996).** *Stacked Regressions*. Machine Learning, 24(1), 49–64.
- **scikit-learn 官方文件**：[StackingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html) ｜ [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html) ｜ [Ensemble Methods Guide](https://scikit-learn.org/stable/modules/ensemble.html)

### 10.3 實作檔案與產物總覽

| 檔案路徑 | 說明 |
| :--- | :--- |
| [Unit13_Stacking_Regression.ipynb](Unit13_Stacking_Regression.ipynb) | 化工反應器出口溫度 Stacking 回歸實作（含元權重、殘差相關性、Passthrough 消融與 3 張高解析英文圖表） |
| [Unit13_Stacking_Classification.ipynb](Unit13_Stacking_Classification.ipynb) | 化工產品 4：1 不平衡品質分類實作（含雙元學習器策略對比、對稱操作視窗分析與 6 張高解析英文圖表） |
| `outputs/P3_Unit13_Stacking_Regression/` | `model_comparison.csv`, `meta_weights.csv`, `models/stacking_regressor.joblib`, `models/model_config.json`, `figs/*.png` |
| `outputs/P3_Unit13_Stacking_Classification/` | `model_comparison.csv`, `meta_weights.csv`, `models/stacking_classifier*.joblib`, `models/model_config.json`, `figs/*.png` |

### 10.4 課後練習

1. **基礎練習（回歸元學習器替換）**：在 `Unit13_Stacking_Regression.ipynb` 中，將元學習器由 `Ridge(alpha=0.5)` 改為 `Lasso(alpha=0.1)` 與 `RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])`，觀察 Random Forest 的權重是否被精確壓縮為 `0` 以及測試集 RMSE 變化。
2. **基礎練習（品管門檻優化）**：在 `Unit13_Stacking_Classification.ipynb` 中，保留 `STACKING_STD` 模型的機率輸出 `y_proba_std`，手動掃描分類門檻 $\tau \in [0.3, 0.8]$ ，繪製 Good Precision 與 Defective Recall 隨門檻變化的曲線，比較「直接調門檻」與「改用 Balanced Meta」之異同。
3. **進階挑戰（導入現代 GBDT 異質堆疊）**：將本單元的 `GradientBoosting` 替換或擴充加入 `XGBoost`、`LightGBM` 或 `CatBoost` 作為基礎模型，檢驗殘差相關係數矩陣並驗證多樣性增益。

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 — Stacking 堆疊法 (Stacked Generalization)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
