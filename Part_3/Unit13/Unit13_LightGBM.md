# Unit 13: LightGBM 模型 (Light Gradient Boosting Machine)

**課程名稱**：AI 在化工上之應用  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：LightGBM 模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解 LightGBM 的核心原理與四大加速技術（Histogram、Leaf-wise、GOSS、EFB）
2. 掌握 LightGBM 相較於傳統 GBDT 與 XGBoost 的優勢、權衡與適用邊界
3. 熟練使用 LightGBM Scikit-learn API 建置化工大規模回歸與多分類模型
4. 掌握 `num_leaves`、`max_depth`、`min_child_samples` 與 Early Stopping 的防過擬合策略
5. 實測原生缺失值處理、原生類別特徵分割與 GOSS 單邊梯度採樣的實際效能差異
6. 區分 Gain（總資訊增益）與 Split（分裂次數）兩種特徵重要性指標的工程判讀
7. 運用分層抽樣、反頻率樣本權重與 PR-AUC 處理 70：1 極度不平衡的化工故障診斷任務

---

## 1. LightGBM 簡介

### 1.1 什麼是 LightGBM？

**LightGBM (Light Gradient Boosting Machine)** 是由 Microsoft Research 於 2017 年發表並開源的梯度提升決策樹框架（Ke et al., NeurIPS 2017），專為大規模表格數據的**訓練速度**與**記憶體效率**進行系統級與演算法級雙重優化。

**核心特色**：
- **訓練速度極快**：在大規模數據上常較傳統 `sklearn GBDT` 快數十倍，較預排序 XGBoost 快 2–20 倍
- **記憶體佔用極低**：透過 Histogram 離散化將連續特徵壓縮為整數箱編號（預設 255 bins）
- **支援大規模與高維數據**：可輕鬆處理十萬至百萬級樣本與高維稀疏特徵
- **高精度不妥協**：結合 Leaf-wise 最佳增益分裂策略，在相同迭代輪數下通常收斂更快
- **原生支援缺失值與類別特徵**：無須事前填補數值缺失或執行高維 One-Hot Encoding
- **支援多核並行與分散式訓練**：可透過多執行緒 CPU、GPU 或 Dask 擴展至叢集環境

### 1.2 為什麼需要 LightGBM？

**傳統 Pre-sorted GBDT 在大數據場景的瓶頸**：
- **預排序計算開銷大**：每個節點分裂皆須遍歷所有樣本與特徵的排序索引，時間複雜度隨樣本數急遽攀升
- **記憶體消耗高**：須維護原始浮點特徵值與預排序索引表，高維感測器數據易發生記憶體不足
- **Level-wise 生長浪費算力**：同層所有葉節點無論增益高低一律分裂，造成大量低效益計算
- **高基數類別特徵膨脹**：傳統 One-Hot Encoding 會使樹模型被迫在極度稀疏的維度上產生偏斜深樹

**LightGBM 的五大技術突破**：
1. **Histogram-based 演算法與直方圖做差加速**：將連續特徵離散化為 $k$ 個區間，大幅壓縮記憶體與切點搜尋量
2. **Leaf-wise 樹生長策略**：每次僅分裂全域增益最大的單一葉節點，以更少分裂達成更低損失
3. **GOSS (Gradient-based One-Side Sampling)**：保留全部大梯度難分樣本，對小梯度樣本進行加權隨機採樣
4. **EFB (Exclusive Feature Bundling)**：將稀疏空間中互斥的特徵自動捆綁為單一特徵，降低有效特徵維度
5. **原生類別特徵最優分割**：依類別之累積梯度與二階導數比值排序，以 $O(k \log k)$ 尋得最佳子集切分

### 1.3 LightGBM vs XGBoost 特性比較

| 特性 | XGBoost | LightGBM |
|------|---------|----------|
| **預設樹生長策略** | Level-wise（按層生長，亦支援 `lossguide`） | Leaf-wise（按最大增益葉節點生長） |
| **預設分割演算法** | Exact / Approx / Hist（新版預設 `hist`） | Histogram-based（直方圖 + 差分加速） |
| **大規模數據訓練速度** | 快（啟用 `hist` 或 GPU 後大幅提升） | 極快（CPU 多核即達極高吞吐量） |
| **記憶體使用量** | 中等 | 低（離散箱儲存 + EFB 特徵捆綁） |
| **高維稀疏與採樣加速** | 支援稀疏感知分裂 | 內建 EFB + GOSS 雙重加速 |
| **原生類別特徵** | 支援實驗性 `enable_categorical=True` | 原生支援最優子集分割（成熟穩定） |
| **小數據過擬合風險** | 較低（受 `max_depth` 平衡約束） | 較高（須嚴格搭配 `num_leaves` 與 `min_child_samples`） |
| **核心結構超參數** | `max_depth` | `num_leaves`（搭配 `max_depth` 上限） |

### 1.4 化工領域典型應用場景

| 應用領域 | 預測目標 | LightGBM 核心優勢 |
|---------|---------|------------------|
| **全廠能源管理與軟測量** | 蒸汽、電力與每小時能耗預測 | 快速處理十萬筆以上高頻歷史感測器數據，原生容忍感測器缺值 |
| **化工設備預測性維護** | 7 類以上多故障模式即時診斷 | 支援不平衡樣本權重與極速推理，便於導入線上監控警報 |
| **高頻製程品質監控** | 蒸餾塔純度、聚合分子量分佈預測 | Histogram 離散化對製程量測雜訊具備天然正則化穩定性 |
| **多元配方與催化劑篩選** | 轉化率與選擇率預測 | 原生類別特徵分割可直接處理催化劑型號、操作模式與原料批號 |
| **線上自適應重訓系統** | 隨設備老化滾動更新模型 | 秒級訓練速度使每班或每日滾動重訓在普通工業主機即可完成 |

---

## 2. LightGBM 的核心技術原理

### 2.1 Histogram-based 決策樹與差分加速

**傳統預排序（Pre-sorted）方法的瓶頸**：
- 每次尋找最佳切點須掃描所有樣本，時間複雜度為 $O(\mathrm{\#data} \times \mathrm{\#features})$ ，記憶體須同時保存數值與排序索引。

**Histogram 離散化創新**：

將連續特徵依分位數離散化為 $k$ 個區間（預設 `max_bin = 255` ），使每個特徵僅需評估最多 $k - 1$ 個候選切點：

$$
\mathrm{feature\_value} \rightarrow \mathrm{bin\_index} \in \{0, 1, \ldots, k-1\}
$$

在每個區間內累計一階梯度和 $G_{\mathrm{bin}}$ 與二階導數（Hessian）和 $H_{\mathrm{bin}}$ ：

- **記憶體壓縮**：特徵值僅需 8-bit 無號整數（`uint8`）儲存，記憶體降為原本浮點數的約 $1/8$ 。
- **速度大幅提升**：分裂搜尋複雜度由 $O(\mathrm{\#data} \times \mathrm{\#features})$ 降至 $O(k \times \mathrm{\#features})$ 。
- **內建正則化效應**：適度分箱平滑了感測器微小隨機雜訊，有助降低過擬合風險。

**直方圖做差加速（Histogram Subtraction）**：

因為父節點的梯度直方圖必然等於左右子節點直方圖之和：

$$
\mathrm{Hist}(\mathrm{Parent}) = \mathrm{Hist}(\mathrm{Left}) + \mathrm{Hist}(\mathrm{Right})
$$

建樹時只需對**樣本數較少**的子節點建立直方圖，樣本數較多的兄弟節點直接透過向量相減求得，再將計算量額外減少近 **50%**。

### 2.2 Leaf-wise 樹生長策略

- **Level-wise（按層生長）**：同步分裂同一層所有節點，樹形對稱且不易過深，但對低增益節點投入了不必要的計算。
- **Leaf-wise（按葉生長，LightGBM 預設）**：每一步檢視當前所有可分裂葉節點，僅挑選**資訊增益最大**的單一葉節點 $L^*$ 進行分裂：

$$
L^* = \arg\max_{L \in \mathrm{Leaves}} \mathrm{Gain}(L)
$$

其二階泰勒展開分裂增益公式為：

$$
\mathrm{Gain}(L) = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
$$

其中 $G_L, G_R$ 為左右子節點一階梯度和， $H_L, H_R$ 為二階導數（Hessian）和， $\lambda$ 為 L2 正則化係數（`reg_lambda`）， $\gamma$ 為最小分裂增益門檻（`min_split_gain`）。

```
Level-wise (按層平衡生長):       Leaf-wise (最大增益優先):
          Root                            Root
         /    \                          /    \
       L1      L2                      L1      L2
      /  \    /  \                       \
     L3  L4  L5  L6                       L3
                                         /  \
                                        L4  L5
```

**防過擬合控制要點**：
Leaf-wise 在小樣本或高雜訊數據中容易長出偏斜過深的分支，因此實務上務必同時約束 `num_leaves`、`max_depth` 與 `min_child_samples`：

```python
lgb_params = {
    'num_leaves': 31,         # 核心參數：限制最大葉節點數
    'max_depth': 7,           # 搭配深度上限，建議 num_leaves < 2**max_depth
    'min_child_samples': 20   # 單一葉節點最少樣本數（原生名 min_data_in_leaf）
}
```

### 2.3 GOSS (Gradient-based One-Side Sampling)

**核心動機**：在梯度提升迭代中，梯度絕對值 $|g_i|$ 較大的樣本代表目前預測誤差大、尚未充分擬合，對分裂增益的資訊量貢獻遠高於已擬合良好的小梯度樣本。

**演算法步驟**：
1. 依樣本梯度絕對值 $|g_i|$ 由大到小排序
2. 完整保留前 $a \times 100\%$ 的大梯度樣本集合 $A$
3. 從剩餘 $(1 - a) \times 100\%$ 的小梯度樣本中，隨機抽取佔全體 $b \times 100\%$ 的樣本集合 $B$
4. 計算分裂增益時，對小梯度採樣集合 $B$ 乘上補償權重 $\frac{1 - a}{b}$ ，確保梯度估計維持無偏性：

$$
\tilde{G}_j = \sum_{i \in A_j} g_i + \frac{1 - a}{b} \sum_{i \in B_j} g_i
$$

其中：
- $A$ ：保留之大梯度樣本集合（比例 $a$ ，對應參數 `top_rate`）
- $B$ ：隨機採樣之小梯度樣本集合（比例 $b$ ，對應參數 `other_rate`）
- 舉例：設定 $a = 0.2, b = 0.1$ 時，每輪僅使用 $30\%$ 樣本（ $a + b = 0.3$ ）即可逼近全量梯度估計，大幅縮短訓練時間。

**LightGBM 4.x 推薦設定語法**：
```python
from lightgbm import LGBMRegressor

model_goss = LGBMRegressor(
    data_sample_strategy='goss',  # LightGBM 4.x 推薦參數（舊版為 boosting_type='goss'）
    top_rate=0.2,                 # a：大梯度完整保留比例
    other_rate=0.1,               # b：小梯度隨機抽樣比例
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42
)
```
> **注意**：啟用 GOSS 時不得同時啟用標準隨機列採樣（`subsample < 1.0` 搭配 `subsample_freq >= 1`），兩者屬於互斥的樣本採樣策略。

### 2.4 EFB (Exclusive Feature Bundling)

**核心動機**：高維工業資料經 One-Hot Encoding 或事件旗標轉換後常呈現高度稀疏性，許多特徵幾乎不同時為非零值（互斥特徵）。

**演算法步驟**：
1. 建立特徵衝突圖：以每個特徵為頂點，兩特徵同時非零的樣本數作為邊權重
2. 依頂點度數（衝突總數）由大到小排序，採用貪婪圖著色演算法將互斥特徵分組（允許極小衝突容忍度 `max_conflict_rate`）
3. 透過**偏移量（Offset）**將同一組內各特徵的直方圖箱區間平移至互不重疊的數值範圍，合併為單一 Bundle 特徵

**簡化範例**：
```
原始 One-Hot 特徵（3 欄互斥）：
  Status_A: [1, 0, 0, 1, 0]
  Status_B: [0, 1, 0, 0, 1]
  Status_C: [0, 0, 1, 0, 0]

EFB 偏移合併後（1 欄 Bundle）：
  Bundle_Status: [1, 2, 3, 1, 2]
```
LightGBM 會在資料集建構階段**自動啟用 EFB**（預設 `enable_bundle=True`），無須使用者手動編寫捆綁程式，即可將特徵建直方圖的複雜度由 $O(\mathrm{\#data} \times \mathrm{\#features})$ 壓縮至 $O(\mathrm{\#data} \times \mathrm{\#bundles})$ 。

### 2.5 原生類別特徵最優分割

傳統樹模型遇到類別特徵（如設備型號、操作模式、催化劑種類）時，若做 One-Hot Encoding 容易切出不平衡深樹；若做 Label Encoding 則會引入虛假的數值大小順序。

LightGBM 在每個節點分裂時，針對類別特徵尋求最佳子集分割 $S \subset \{c_1, c_2, \ldots, c_k\}$ ：

$$
\mathrm{Split} = \{ x_i \in S \} \text{ vs } \{ x_i \notin S \}
$$

$$
S^* = \arg\max_{S} \mathrm{Gain}(S)
$$

**核心加速技巧（Fisher 排序定理）**：將各類別依據「梯度總和除以 Hessian 總和加平滑項」排序：

$$
\mathrm{Score}(c) = \frac{\sum_{i \in c} g_i}{\sum_{i \in c} h_i + \lambda_{\mathrm{cat}}}
$$

排序後只需沿一維序列表線性掃描 $k - 1$ 個切點即可找到最優子集分割，將原本 $O(2^{k-1})$ 的指數搜尋降至 $O(k \log k)$ ！

**正確使用方式**：
```python
import lightgbm as lgb

# 方法 1（推薦）：直接將 DataFrame 類別欄位轉為 pandas category 型別
X_train['Equipment_Status'] = X_train['Equipment_Status'].astype('category')
X_train['Operation_Mode'] = X_train['Operation_Mode'].astype('category')

model = lgb.LGBMRegressor(num_leaves=31, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)  # LightGBM 會自動識別 category 欄位並啟用最優子集分割

# 方法 2：對整數編碼欄位明確傳入 categorical_feature 參數
# model.fit(X_train, y_train, categorical_feature=['Equipment_Status_Encoded', 'Operation_Mode_Encoded'])
```

---

## 3. LightGBM 套件安裝與 API 介面

### 3.1 安裝指令

```bash
# 使用 pip 安裝（預設即含最佳化 CPU 多執行緒版本）
pip install lightgbm

# 使用 conda-forge 安裝
conda install -c conda-forge lightgbm
```
> **GPU 版本說明**：標準 `pip install lightgbm` 在 Windows/Linux 多半為 CPU 版本；若需於超百萬筆數據啟用 OpenCL/CUDA 加速，請依官方文件編譯對應版本（`pip install lightgbm --config-settings=cmake.define.USE_CUDA=ON`）。在十萬級表格數據上，CPU 多執行緒版本通常已僅需數秒即可完成訓練。

### 3.2 驗證安裝

```python
import lightgbm as lgb
print(f"LightGBM version: {lgb.__version__}")
```

### 3.3 三大 API 介面

1. **Scikit-learn API（本課程主力，介面一致、最易整合 Pipeline）**：
   ```python
   from lightgbm import LGBMRegressor, LGBMClassifier
   model = LGBMRegressor(num_leaves=31, learning_rate=0.05, n_estimators=500, random_state=42)
   model.fit(X_train, y_train)
   ```
2. **原生 Training API（精細控制 Dataset 與進階自訂損失）**：
   ```python
   import lightgbm as lgb
   dtrain = lgb.Dataset(X_train, label=y_train)
   params = {'objective': 'regression', 'num_leaves': 31, 'learning_rate': 0.05, 'verbose': -1}
   booster = lgb.train(params, dtrain, num_boost_round=500)
   ```
3. **Dask 分散式 API（多機叢集超大規模訓練）**：
   ```python
   from lightgbm.dask import DaskLGBMRegressor
   ```

---

## 4. LightGBM 關鍵超參數詳解

### 4.1 樹結構與學習控制參數

| Scikit-learn API 參數 | 原生參數別名 | 預設值 | 推薦範圍 | 工程作用 |
| :--- | :--- | :---: | :---: | :--- |
| `num_leaves` | `num_leaves` | 31 | 15–127 | **最重要參數**：控制 Leaf-wise 樹複雜度上限 |
| `max_depth` | `max_depth` | -1（無限制） | 5–12 | 搭配 `num_leaves` 防止單側過深過擬合 |
| `learning_rate` | `eta` | 0.1 | 0.01–0.1 | 每棵樹步長，調小時須配合更多 `n_estimators` |
| `n_estimators` | `num_boost_round` | 100 | 300–2000 | 迭代樹數，強烈建議設大值並搭配 Early Stopping |
| `min_child_samples` | `min_data_in_leaf` | 20 | 20–100 | 葉節點最少樣本數，抑制小樣本雜訊分裂 |
| `subsample` | `bagging_fraction` | 1.0 | 0.7–0.9 | 列採樣比例（**務必設 `subsample_freq >= 1` 才會生效**） |
| `colsample_bytree` | `feature_fraction` | 1.0 | 0.6–0.9 | 每棵樹隨機採樣之特徵比例 |

**重要經驗公式**：
- 深度為 $\mathrm{max\_depth}$ 的完全二元樹最多具有 $2^{\mathrm{max\_depth}}$ 個葉節點，為避免過擬合建議設定：
  $\mathrm{num\_leaves} < 2^{\mathrm{max\_depth}}$
- 例如設定 `max_depth = 6` 時（ $2^6 = 64$ ），建議 `num_leaves` 取 `31`–`50` 之間。

### 4.2 正則化與效率參數

| 參數 | 預設值 | 推薦範圍 | 說明 |
| :--- | :---: | :---: | :--- |
| `reg_alpha` | 0.0 | 0.0–1.0 | L1 葉權重正則化，促進稀疏權重 |
| `reg_lambda` | 0.0 | 0.0–10.0 | L2 葉權重正則化，平滑預測輸出 |
| `min_split_gain` | 0.0 | 0.0–1.0 | 執行分裂所需最小增益（對應 XGBoost 的 `gamma`） |
| `max_bin` | 255 | 63–511 | Histogram 分箱數；調小省記憶體且防過擬合，調大增精度 |
| `data_sample_strategy` | `'bagging'` | `'bagging'`, `'goss'` | 切換標準 Bagging 或 GOSS 單邊梯度採樣 |
| `verbose` | 1 | `-1`（靜默） | 設為 `-1` 可完整關閉訓練期 info/warning 訊息 |

### 4.3 LightGBM vs XGBoost 常用參數速查對照

| LightGBM (sklearn API) | LightGBM (原生) | XGBoost | 功能說明 |
| :--- | :--- | :--- | :--- |
| `num_leaves` | `num_leaves` | `max_leaves` | 最大葉節點數 |
| `min_child_samples` | `min_data_in_leaf` | `min_child_weight`（概念類似） | 葉節點最小規模約束 |
| `colsample_bytree` | `feature_fraction` | `colsample_bytree` | 每棵樹特徵採樣比例 |
| `subsample` + `subsample_freq` | `bagging_fraction` + `bagging_freq` | `subsample` | 列採樣比例與頻率 |
| `reg_alpha` | `lambda_l1` | `reg_alpha` | L1 正則化係數 |
| `reg_lambda` | `lambda_l2` | `reg_lambda` | L2 正則化係數 |
| `min_split_gain` | `min_gain_to_split` | `gamma` | 最小分裂增益門檻 |

---

## 5. LightGBM 回歸模型實作範本

### 5.1 驗證集與 Callbacks 早停（LightGBM 4.x 標準寫法）

```python
import numpy as np
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_squared_error, r2_score

model = LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    min_child_samples=20,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# LightGBM 原生支援 NaN 缺失值，無須預先 SimpleImputer 填補
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    eval_metric='rmse',
    callbacks=[early_stopping(stopping_rounds=50), log_evaluation(period=0)]
)

y_pred = model.predict(X_test)
print(f"Best iteration: {model.best_iteration_}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}, R²: {r2_score(y_test, y_pred):.4f}")
```

### 5.2 特徵重要性（Gain vs Split 正確取法）

> **重要提醒**：`model.feature_importances_` 在 LightGBM 中預設回傳的是 **`split`（分裂次數）**，而非資訊增益！欲評估特徵對誤差降低的實質物理貢獻，務必透過 `booster_.feature_importance(importance_type='gain')` 取得總增益並搭配對照判讀。

```python
import pandas as pd

gain_imp = model.booster_.feature_importance(importance_type='gain')
split_imp = model.booster_.feature_importance(importance_type='split')

imp_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Gain': gain_imp,
    'Gain_Pct': gain_imp / gain_imp.sum() * 100,
    'Split': split_imp
}).sort_values('Gain', ascending=False)
```

- **`'split'`**：該特徵在所有樹中被選為分裂條件的總次數（預設值，容易偏向高基數連續變數）。
- **`'gain'`**：該特徵在所有分裂上所帶來的損失函數總減少量（最能反映真實物理主導因子）。

### 5.3 模型儲存與跨平台載入

```python
import joblib
import lightgbm as lgb

# 方法 1：joblib 儲存完整 sklearn wrapper（推薦 Python 專案）
joblib.dump(model, 'lightgbm_best.joblib')
loaded_model = joblib.load('lightgbm_best.joblib')

# 方法 2：LightGBM 原生文字格式（體積輕巧、支援 C++/Java/跨語言部署）
model.booster_.save_model('lightgbm_best.txt')
loaded_booster = lgb.Booster(model_file='lightgbm_best.txt')
```

---

## 6. LightGBM 多分類與不平衡資料實作範本

### 6.1 處理極度不平衡多分類（含同步加權早停）

在化工故障診斷中，正常工況與緊急停機比例常高達 70：1 以上。除了以 `stratify=y` 執行分層切分外，訓練與早停驗證集應**同步加權**，避免驗證指標偏向佔比 70% 的正常類：

```python
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, classification_report

sw_train = compute_sample_weight('balanced', y_train)
sw_val = compute_sample_weight('balanced', y_val)

clf = LGBMClassifier(
    n_estimators=500,
    num_leaves=31,
    learning_rate=0.05,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    min_child_samples=20,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

clf.fit(
    X_train, y_train,
    sample_weight=sw_train,
    eval_set=[(X_val, y_val)],
    eval_sample_weight=[sw_val],
    eval_metric='multi_logloss',
    callbacks=[early_stopping(30), log_evaluation(0)]
)

y_pred = clf.predict(X_test)
print("F1 (Macro):   ", f1_score(y_test, y_pred, average='macro'))
print("F1 (Weighted):", f1_score(y_test, y_pred, average='weighted'))
print(classification_report(y_test, y_pred))
```

---

## 7. LightGBM vs XGBoost 工程選型指南

| 評估維度 | XGBoost（同單元實測基準） | LightGBM（本單元實測基準） | 選型建議 |
| :--- | :--- | :--- | :--- |
| **100K 能耗回歸精度** | $R^2 \approx 0.9870$ | **$R^2 = 0.9876$ （RMSE = 9.46 kWh）** | 精度幾乎並駕齊驅，LightGBM 略勝 |
| **100K / 150K CPU 速度** | 快（啟用 `hist`） | **極快（回歸 3.61s、分類 3.97s）** | 十萬筆以上首選 LightGBM |
| **記憶體佔用** | 中等 | **極低（Histogram + EFB）** | 邊緣工業主機與大數據首選 LightGBM |
| **高基數類別特徵** | 須額外開啟或手動編碼 | **原生最優子集分割** | 類別特徵多時優先 LightGBM 或 CatBoost |
| **小數據（ $< 10\mathrm{K}$ ）穩定性** | 高（Level-wise 較穩健） | 須嚴格限縮 `num_leaves` 與 `min_child_samples` | 小樣本實驗數據可先選 XGBoost |

---

## 8. 實戰應用：完整化工雙案例實測分析

本章節完整呈現本單元兩份配套 Notebook（`Unit13_LightGBM_Regression.ipynb` 與 `Unit13_LightGBM_Classification.ipynb`）之最新實機執行成果，所有數據、評估表與 10 張圖表皆與 Notebook 實測結果 **100% 同步**，並與同單元 `Unit13_XGBoost` 共用相同資料生成公式與 `SEED = 42` 基準，便於跨框架精準比較。

---

### 8.1 回歸任務：化工廠全廠能源消耗預測（100,000 筆）

#### 8.1.1 案例背景與數據設計

- **對應程式**：`Unit13_LightGBM_Regression.ipynb`
- **輸出目錄**：`outputs/P3_Unit13_LightGBM_Regression/`
- **數據規模**：100,000 筆小時級時間序列（60,000 訓練 / 20,000 驗證 / 20,000 測試）
- **特徵維度**：27 個（10 基礎數值 + 2 類別特徵 + 4 時間特徵 + 11 衍生特徵）
- **目標變數**：每小時全廠能源消耗 `Energy_Consumption`（kWh），均值 **490.59 kWh**、標準差 **84.48 kWh**、範圍 **229.70–787.22 kWh**，內含高斯量測雜訊 $\sigma = 8.0$ kWh（即理論不可約誤差下限 RMSE = 8.00 kWh）。
- **現場干擾挑戰**：
  - 5 個核心數值欄位（`Feed_Flow`、`Feed_Temp`、`Pressure`、`Steam_Flow`、`Cooling_Water`）各隨機注入 **5.0% 缺失值**（合計 **25,000** 格，佔全表 0.86%）。
  - 3 個核心製程欄位（`Feed_Flow`、`Feed_Temp`、`Pressure`）各隨機注入 **10.0% 異常突波**（原數值的 2–5 倍）。
  - 類別特徵分佈：`Equipment_Status`（A：70,150、B：19,926、C：9,924）；`Operation_Mode`（1：60,080、2：29,996、3：9,924）。
- **防洩漏前處理**：傳統模型（Linear Regression、Random Forest、sklearn GBDT）僅於訓練集擬合 `SimpleImputer(strategy='mean')` 填補缺失值；**LightGBM 三組模型皆直接輸入保留原始 `NaN` 的資料矩陣**，實測原生缺失值路由能力。

#### 8.1.2 六模型性能實測對比（測試集 N = 20,000）

| 模型 | 訓練時間 (s) | 最佳迭代數 | Test RMSE (kWh) | Test MAE (kWh) | Test $R^2$ | 較 sklearn GBDT 加速 | 較 LR RMSE 改善 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 0.10 | — | 11.4394 | 9.0643 | 0.9819 | 1058.4x | 0.00% (基線) |
| Random Forest | 15.22 | 100 trees | 16.4584 | 13.0039 | 0.9625 | 6.8x | -43.87% |
| sklearn GBDT | 103.94 | 100 trees | 10.8444 | 8.5555 | 0.9837 | 1.0x | +5.20% |
| **LightGBM (GBDT)** | **3.61** | **708** | **9.4616** | **7.4543** | **0.9876** | **28.8x** | **+17.29%** |
| **LightGBM (GOSS)** | **3.25** | **628** | **9.5791** | **7.5512** | **0.9873** | **32.0x** | **+16.26%** |
| **LightGBM (Native Cat)** | **4.39** | **935** | **9.4551** | **7.4486** | **0.9876** | **23.7x** | **+17.35%** |

![回歸模型性能全面對比](outputs/P3_Unit13_LightGBM_Regression/figs/model_comparison.png)

**深度工程解讀**：
1. **精度逼近物理極限**：在同時存在 5% 感測器缺失值與 10% 極端突波下，LightGBM 三組模型之測試集 RMSE 全數壓低至 **9.46–9.58 kWh**（已極度逼近理論雜訊下限 $\sigma = 8.0$ kWh）， $R^2$ 達 **0.9876**，較線性基線降低誤差 **17.35%**，也明顯領先 `sklearn GBDT`（10.84 kWh）與受限於樹深/高方差的 `Random Forest`（16.46 kWh）。
2. **速度跨越數量級**：相較於 `sklearn GBDT` 耗時 **103.94 秒**，標準 `LightGBM (GBDT)` 跑完 708 輪迭代僅需 **3.61 秒**（加速 **28.8 倍**），而 `LightGBM (GOSS)` 僅需 **3.25 秒**（加速 **32.0 倍**），RMSE 僅微幅增加 0.1175 kWh（ $R^2$ 僅差 0.0003）。
3. **原生類別特徵優勢**：`LightGBM (Native Cat)` 直接以 `category` 型別執行最優子集分割，免手動數值編碼即取得全場最低 RMSE **9.4551 kWh** 與最低 MAE **7.4486 kWh**。
4. **為什麼 Linear Regression 的 $R^2$ 也高達 0.9819？**：因為特徵矩陣已透過領域特徵工程預先建構了 `Flow_Cubed`、`Temp_Squared`、`Temp_Flow_Interaction` 與 `Pressure_Composition_Interaction` 等非線性衍生項；而 LightGBM 進一步捕捉時間週期正弦波、分段季節階躍與缺值/突波交互效應，再把 RMSE 從 11.44 kWh 大幅壓低至 9.46 kWh。

#### 8.1.3 特徵重要性雙視角分析（Gain vs Split）

| 排名 (Gain) | 特徵名稱 | Gain 佔比 (%) | Split 次數 | 特徵類別與物理意義 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `Flow_Cubed` | **60.24%** | 1,579 | 多項式衍生項（進料流量三次方，能耗主導非線性動力項） |
| 2 | `Operating_Hours` | **12.01%** | 1,413 | 累計運行時數（長期設備結垢與老化效應） |
| 3 | `Pressure_Composition_Interaction` | **9.81%** | 1,909 | 壓力 × 組成交互項（反應熱力學負荷） |
| 4 | `Feed_Flow` | **6.39%** | 1,045 | 基礎進料流量（直接驅動泵浦與加熱負荷） |
| 5 | `Steam_Flow` | **2.88%** | 1,862 | 公用工程蒸汽流量（主要熱源消耗） |
| 6 | `Equipment_Status_Encoded` | **2.46%** | 511 | 設備狀態等級（A/B/C 階躍額外耗能） |
| 7 | `Temp_Flow_Interaction` | **1.71%** | 844 | 溫度 × 流量交互項（顯熱傳遞功率） |
| 8 | `Operation_Mode_Encoded` | **1.40%** | 443 | 操作模式切換（模式 1/2/3 能耗偏移） |

![回歸特徵重要性雙視角分析](outputs/P3_Unit13_LightGBM_Regression/figs/feature_importance.png)

**Gain vs Split 判讀要點**：
- **左側（Gain 總增益）**：`Flow_Cubed`（60.24%）、`Operating_Hours`（12.01%）、`Pressure_Composition_Interaction`（9.81%）與 `Feed_Flow`（6.39%）前 4 項即貢獻近 **88.5%** 的總誤差縮減，忠實反映能耗物理方程式的主導項。
- **右側（Split 分裂次數）**：`Pressure_Composition_Interaction`（1,909 次）與 `Steam_Flow`（1,862 次）反而超越 `Flow_Cubed`（1,579 次）；此外低基數的類別特徵 `Equipment_Status_Encoded` 僅分裂 511 次卻貢獻 2.46% Gain。這印證了**在化工特徵歸因上必須以 Gain 為主、Split 為輔**。

#### 8.1.4 數據規模擴展性實測（1,000 → 60,000 筆訓練樣本）

| 訓練樣本數 | LightGBM 時間 (s, 200 trees) | LightGBM Test RMSE | LightGBM Test $R^2$ | sklearn GBDT 時間 (s, 100 trees) | sklearn GBDT Test RMSE | sklearn GBDT Test $R^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 0.51 | 17.9140 | 0.9556 | 1.43 | 19.5058 | 0.9474 |
| 5,000 | 0.48 | 12.5374 | 0.9783 | 7.26 | 13.3311 | 0.9754 |
| 10,000 | 0.55 | 11.4941 | 0.9817 | 15.09 | 12.2819 | 0.9791 |
| 20,000 | 0.72 | 10.8356 | 0.9838 | 31.60 | 11.5965 | 0.9814 |
| 30,000 | 0.86 | 10.5654 | 0.9846 | 49.27 | 11.3244 | 0.9823 |
| **60,000** | **1.08** | **10.2116** | **0.9856** | **103.94** | **10.8444** | **0.9837** |

![回歸數據規模擴展性分析](outputs/P3_Unit13_LightGBM_Regression/figs/data_scaling_analysis.png)

- **極致時間擴展性**：當訓練樣本暴增 **60 倍**（1K → 60K），`sklearn GBDT`（100 棵樹）耗時從 1.43 秒陡升至 **103.94 秒**（膨脹 72.6 倍）；反觀固定 200 棵樹的 `LightGBM` 僅從 0.51 秒緩增至 **1.08 秒**（60K 時**快達 96.6 倍**！），且測試集 RMSE 在全規模區間皆穩定低於 `sklearn GBDT`。

---

### 8.2 分類任務：化工設備 7 類故障診斷（150,000 筆、70：1 極度不平衡）

#### 8.2.1 案例背景與探索性分析 (EDA)

- **對應程式**：`Unit13_LightGBM_Classification.ipynb`
- **輸出目錄**：`outputs/P3_Unit13_LightGBM_Classification_Advanced/`
- **數據規模**：150,000 筆時間序列（分層切分：90,000 訓練 / 30,000 驗證 / 30,000 測試）、30 個特徵（15 感測器 + 8 設備參數 + 7 衍生特徵）。
- **缺失值注入**：前 10 個核心感測器欄位各隨機注入約 5% 缺失值（合計 **74,565** 格缺失；訓練集含 44,866 格、驗證集 14,769 格、測試集 14,930 格）。傳統模型僅以 `X_train` 建立中位數填補器與標準化器（杜絕資料洩漏）；**LightGBM 直接使用保留原始 `NaN` 的數據**。
- **7 類極度不平衡實測分佈（70：1 失衡比）**：

| 類別編號 | 狀態名稱 | 英文標籤 | 總樣本數 | 佔比 (%) | 測試集樣本數 | Balanced 類別權重 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| Class 0 | 正常運行 | `Normal` | 104,965 | 69.98% | 20,993 | 0.2041 |
| Class 1 | 輕微磨損 | `Minor Wear` | 22,545 | 15.03% | 4,509 | 0.9505 |
| Class 2 | 溫度異常 | `Temp Abnormal` | 7,648 | 5.10% | 1,530 | 2.8017 |
| Class 3 | 壓力波動 | `Pressure Fluct` | 5,958 | 3.97% | 1,191 | 3.5964 |
| Class 4 | 洩漏警告 | `Leak Warning` | 4,444 | 2.96% | 889 | 4.8226 |
| Class 5 | 嚴重故障 | `Severe Fault` | 2,961 | 1.97% | 592 | 7.2353 |
| Class 6 | 緊急停機 | `Emergency Stop` | 1,479 | 0.99% | 296 | 14.4951 |

![故障類別極度不平衡分佈](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/class_distribution.png)

![四大關鍵特徵在各故障類別之機率密度分佈](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/feature_distribution_by_class.png)

**EDA 關鍵物理發現（機率密度圖解讀）**：
1. **`Temp_Inlet`（入口溫度）**：`Temp Abnormal`（綠線）峰值右移至 100–140°C，與其餘 6 類（集中在 80°C 附近）高度分離。
2. **`Pressure_Diff`（差壓）**：`Pressure Fluct`（紅線）呈現劇烈展寬分佈（0–7 bar），辨識特徵鮮明。
3. **`Vibration_Magnitude`（振動合成幅度）**：`Minor Wear`（橘線）呈現中度右尾，與 `Normal` 部分重疊；而 **`Severe Fault`（棕線）與 `Emergency Stop`（灰線）兩條密度曲線幾乎完全重合**於高振動區間。
4. **`Health_Index`（健康指數）**：清楚呈現自正常（75 分）逐步退化至嚴重故障/緊急停機（40–55 分）之階梯光譜，但 Class 5 與 Class 6 在所有感測器維度上高度重疊，預示後續混淆矩陣的物理可分性上限。

#### 8.2.2 六模型性能實測對比（測試集 N = 30,000）

| 模型 | 訓練時間 (s) | Test Accuracy | Test F1 (Macro) | Test F1 (Weighted) | 較 sklearn GBDT 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Unweighted)** | **4.53** | **0.8833** | **0.7614** | **0.8713** | **145.9x** |
| sklearn GBDT | 660.89 | 0.8273 | 0.7560 | 0.8364 | 1.0x |
| **LightGBM (Balanced)** | **3.97** | **0.8269** | **0.7538** | **0.8362** | **166.6x** |
| Random Forest | 5.99 | 0.8380 | 0.7441 | 0.8427 | 110.3x |
| SVM (20K 子集) | 21.58 | 0.7919 | 0.7340 | 0.8074 | 30.6x |
| Logistic Regression | 12.95 | 0.8052 | 0.7196 | 0.8160 | 51.0x |

![分類六模型綜合比較](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/model_comparison.png)

**核心對照洞察（Unweighted vs Balanced）**：
- **速度輾壓傳統 GBDT**：`sklearn GBDT`（僅 50 棵樹 × 7 類）耗時長達 **660.89 秒（11 分鐘）**，而 `LightGBM (Balanced)` 僅需 **3.97 秒**即收斂（第 97 輪早停），速度足足快 **166.6 倍**！
- **為什麼不能只看 Accuracy / Weighted F1？**：`LightGBM (Unweighted)` 看似拿下最高 Accuracy（0.8833）與 Weighted F1（0.8713），但拆解各類 Recall 後發現重大隱憂：

| 故障類別 | Unweighted Recall | Balanced Recall | 變化量 | 化工安全含義 |
| :--- | :---: | :---: | :---: | :--- |
| `Normal` | 0.970 | 0.836 | -13.4% | 放寬保守門檻以換取早期異常靈敏度 |
| **`Minor Wear`** | **0.472** | **0.723** | **+25.1%** | 超過半數早期磨損原本會被漏報，加權後大幅救回 |
| `Temp Abnormal` | 0.969 | 0.976 | +0.7% | 兩者皆維持極高檢出率 |
| `Pressure Fluct` | 0.945 | 0.959 | +1.4% | 加權後進一步降低漏警 |
| `Leak Warning` | 0.961 | 0.958 | -0.3% | 維持約 96% 高精度檢出 |
| `Severe Fault` | 0.882 | 0.735 | -14.7% | 與 Class 6 重疊區間重新分配邊界 |
| **`Emergency Stop`** | **0.105** | **0.236** | **+13.1% (2.25x)** | 緊急停機檢出率翻倍以上，降低致命漏報風險 |

#### 8.2.3 混淆矩陣、分類報告與貝葉斯物理可分性上限

![LightGBM Balanced 混淆矩陣](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/confusion_matrix_LightGBM.png)

| 故障類別 | Precision | Recall | F1-Score | Support | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Normal` | 0.933 | 0.836 | 0.882 | 20,993 | 0.931 | 0.961 |
| `Minor Wear` | 0.498 | 0.723 | 0.590 | 4,509 | 0.889 | 0.692 |
| `Temp Abnormal` | 0.938 | 0.976 | 0.957 | 1,530 | 0.999 | 0.994 |
| `Pressure Fluct` | 0.899 | 0.959 | 0.928 | 1,191 | 0.997 | 0.979 |
| `Leak Warning` | 0.961 | 0.958 | 0.959 | 889 | 1.000 | 0.992 |
| `Severe Fault` | 0.656 | 0.735 | 0.693 | 592 | 0.995 | 0.672 |
| `Emergency Stop` | 0.308 | 0.236 | 0.268 | 296 | 0.990 | 0.333 |
| **Macro Avg / Weighted Avg** | **0.742 / 0.856** | **0.775 / 0.827** | **0.754 / 0.836** | **30,000** | — | — |

![多分類 One-vs-Rest ROC 與 PR 曲線](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/roc_pr_curves.png)

**教科書級診斷洞見（ROC-AUC vs PR-AUC 的巨大反差）**：
1. **三大物理異常近乎完美檢出**：`Temp Abnormal`（F1 = 0.957，PR-AUC = 0.994）、`Leak Warning`（F1 = 0.959，PR-AUC = 0.992）與 `Pressure Fluct`（F1 = 0.928，PR-AUC = 0.979）皆具備鮮明物理訊號，模型辨識極為精準。
2. **嚴峻類別與其他 5 類 100% 零跨區誤報**：從混淆矩陣右下角 $2 \times 2$ 區塊可見，`Severe Fault`（592 筆）與 `Emergency Stop`（296 筆）合計 888 筆重度事故**沒有任何 1 筆被誤判成正常或輕度故障**（0 漏判至 Class 0–4！），確保了重度工安警報 100% 觸發。
3. **為什麼 `Emergency Stop` 的 ROC-AUC 高達 0.990，PR-AUC 卻精準停在 0.333？**：
   - 在這套 30 維感測器配置中，Class 5（592 筆）與 Class 6（296 筆）共享完全相同的壁溫、振動、噪音與電流異常分佈，因此在其共同重疊區域內的貝葉斯條件機率上限恰為 $\frac{296}{592 + 296} = \frac{1}{3} \approx 0.333$ （對應 `Severe Fault` 上限 $\frac{2}{3} \approx 0.667$ ，實測 PR-AUC = 0.672）。
   - **工程結論**：這生動證明了在極度不平衡監測中**絕不可只看 ROC-AUC（會產生 0.990 的虛假樂觀）**，必須以 PR-AUC 檢驗；且當模型觸及貝葉斯物理上限時，單靠換模型或調權重無法突破，必須從製程儀控面增補差異化感測訊號（如安全聯鎖遮斷閥狀態或瞬時壓力驟降斜率）。

#### 8.2.4 分類特徵重要性雙視角與數據規模擴展性

![分類特徵重要性雙視角分析](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/feature_importance.png)

- **Gain Top 6 關鍵診斷特徵**：`Noise_Level`（23.06%，精準區隔重度事故 Class 5/6）、`Temp_Inlet`（13.40%，鎖定溫度異常）、`Abnormal_Count`（12.31%，跨故障綜合計數）、`Days_Since_Maintenance`（8.95%，維護超期風險）、`Flow_Product`（6.97%，鎖定洩漏警告）、`Current`（6.16%，高電流負載異常），其次為 `Vibration_Magnitude`（4.43%）。
- **Split 次數對照**：`Temp_Inlet`（1,270 次）、`Days_Since_Maintenance`（1,221 次）與 `Vibration_Magnitude`（1,145 次）分裂最頻繁，再次印證 Gain 與 Split 排序差異。

| 訓練樣本數 | 最佳迭代數 | Accuracy | F1 (Macro) | F1 (Weighted) | 訓練時間 (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 5,000 | 59 | 0.8455 | 0.7560 | 0.8489 | 1.35 |
| 10,000 | 69 | 0.8383 | 0.7578 | 0.8446 | 1.84 |
| 30,000 | 70 | 0.8260 | 0.7472 | 0.8351 | 1.97 |
| 50,000 | 82 | 0.8251 | 0.7501 | 0.8346 | 2.43 |
| **90,000** | **91** | **0.8260** | **0.7609** | **0.8357** | **3.24** |

![分類數據規模擴展性分析](outputs/P3_Unit13_LightGBM_Classification_Advanced/figs/data_scaling_analysis.png)

- **數據擴展洞察**：訓練樣本放大 **18 倍**（5K → 90K），LightGBM 訓練時間僅從 **1.35 秒**線性溫和增至 **3.24 秒**（僅增 2.4 倍）；同時隨著少數類別樣本量充足，**F1 (Macro)** 於 90K 達到高點 **0.7609**（5K 時因對少數類欠擬合反而預測偏保守造成較高 Accuracy 但較低均衡度）。

---

### 8.3 實作產物檔案總覽

| 任務 | 輸出目錄 | 產出圖檔 (PNG) | 匯出數據報表 (CSV) | 儲存模型與前處理器 |
| :--- | :--- | :--- | :--- | :--- |
| **回歸案例** | `outputs/P3_Unit13_LightGBM_Regression/` | `model_comparison.png`, `feature_importance.png`, `data_scaling_analysis.png` (共 3 張) | `model_comparison.csv`, `feature_importance.csv`, `data_scaling.csv` | `lightgbm_best.joblib`, `lightgbm_best.txt`, `label_encoders.joblib` |
| **分類案例** | `outputs/P3_Unit13_LightGBM_Classification_Advanced/` | `class_distribution.png`, `feature_distribution_by_class.png`, `model_comparison.png`, `confusion_matrix_LightGBM.png`, `roc_pr_curves.png`, `feature_importance.png`, `data_scaling_analysis.png` (共 7 張) | `model_comparison.csv`, `classification_report.csv`, `roc_pr_summary.csv`, `feature_importance.csv`, `data_scaling.csv` | `LightGBM_classification_best.txt`, `LightGBM_classification_best.joblib`, `scaler_classification.pkl`, `imputer_classification.pkl`, `label_encoders_classification.pkl`, `feature_names_classification.pkl` |


---

## 9. 最佳實踐與調參策略

### 9.1 LightGBM 四階段系統化調參流程

1. **步驟 1 — 樹結構定位（決定模型容量）**：
   先固定 `learning_rate = 0.05` 並搭配 `early_stopping(50)`，掃描 `num_leaves`（如 `[15, 31, 63]`）與 `max_depth`（如 `[6, 8, -1]`），維持 $\mathrm{num\_leaves} < 2^{\mathrm{max\_depth}}$ 。
2. **步驟 2 — 葉節點規模與正則化（抑制雜訊過擬合）**：
   調整 `min_child_samples`（如 `[20, 50, 100]`）、`reg_alpha`（`0`–`1`）與 `reg_lambda`（`0`–`10`），特別在感測器含異常突波時效果顯著。
3. **步驟 3 — 隨機採樣（降低變異數）**：
   設定 `colsample_bytree = 0.7`–`0.8` 與 `subsample = 0.8, subsample_freq = 1`；若數據達百萬級以上可切換 `data_sample_strategy = 'goss'` 加速。
4. **步驟 4 — 細調學習率與最終收斂**：
   調降 `learning_rate` 至 `0.02`–`0.03` 並提高 `n_estimators` 至 `1500`–`3000`，以驗證集早停鎖定最佳迭代輪數。

### 9.2 常見問題診斷與解法

| 異常現象 | 常見根因 | 建議修正方案 |
| :--- | :--- | :--- |
| **訓練集極佳但驗證集退化（過擬合）** | `num_leaves` 過大或葉樣本過少 | 調降 `num_leaves`、提高 `min_child_samples`、增加 `reg_lambda` 與 `colsample_bytree < 1` |
| **訓練與驗證誤差皆高（欠擬合）** | `n_estimators` 太小未收斂或樹過淺 | 放大 `n_estimators` 搭配早停、適度提高 `num_leaves` |
| **設了 `subsample=0.8` 卻完全沒效果** | 忘記設定 `subsample_freq >= 1` | 同時指定 `subsample_freq=1` 才會啟用 Bagging 列採樣 |
| **誤將 `feature_importances_` 當作 Gain** | sklearn API 預設回傳 `split` 次數 | 改用 `model.booster_.feature_importance(importance_type='gain')` 與 `split` 雙圖對照 |
| **極度不平衡分類少數類 Recall 極低** | 未加權或特徵空間存在貝葉斯重疊 | 使用 `compute_sample_weight('balanced')` 並同步加權驗證集；若 PR-AUC 觸及上限須補強感測器特徵 |

---

## 10. 單元總結與延伸閱讀

### 10.1 核心要點回顧

1. **演算法四大支柱**：Histogram（255 箱離散化 + 做差加速）、Leaf-wise（最大增益葉優先）、GOSS（單邊梯度無偏採樣）、EFB（互斥特徵捆綁）。
2. **化工雙案例實證**：
   - 在 100K 能耗回歸任務中，LightGBM 原生處理 5% 缺失值與 10% 異常值，僅耗時 **3.61 秒**（較 `sklearn GBDT` 快 **28.8 倍**）即達 RMSE = **9.46 kWh**、 $R^2 = \mathbf{0.9876}$ ；GOSS 進一步縮短至 **3.25 秒**（加速 **32.0 倍**），原生類別特徵版本更達全場最低 RMSE **9.4551 kWh**。
   - 在 150K 70：1 設備故障診斷任務中，LightGBM 僅耗時 **3.97 秒**（較 `sklearn GBDT` 快 **166.6 倍**）；平衡加權將輕微磨損 Recall 由 `47.2%` 拉升至 `72.3%`、緊急停機 Recall 由 `10.5%` 翻倍至 `23.6%`，並透過 PR-AUC（0.333）精準揭露 Class 5/6 的物理訊號重疊瓶頸。
3. **選型原則**：十萬筆以上化工表格資料與即時重訓系統首選 LightGBM；小於一萬筆的實驗室資料則需謹慎限縮 `num_leaves` 或優先評估 XGBoost。

### 10.2 延伸閱讀

- **原始論文**：Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. Advances in Neural Information Processing Systems (NeurIPS), 30.
- **官方文件**：https://lightgbm.readthedocs.io/
- **官方 GitHub**：https://github.com/microsoft/LightGBM

---

## 11. 課程資源與 FAQ

### 11.1 配套程式與練習作業

- **回歸實作範例**：`Unit13_LightGBM_Regression.ipynb`（100,000 筆化工廠全廠能源消耗預測）
- **分類實作範例**：`Unit13_LightGBM_Classification.ipynb`（150,000 筆 70：1 極度不平衡設備故障診斷）
- **單元練習作業**：`Unit13_Ensemble_Learning_Homework.ipynb`（含 Random Forest、XGBoost、LightGBM、CatBoost 與 Stacking 演練）

### 11.2 常見問題 FAQ

**Q1：LightGBM 和 XGBoost 該如何選擇？**  
A：十萬筆以上大數據、記憶體受限或需要高頻率快速迭代時優先選 LightGBM；資料量小於一萬筆且重視預設穩定性時可優先考慮 XGBoost。

**Q2：`num_leaves` 與 `max_depth` 應該如何搭配設定？**  
A：建議遵守 $\mathrm{num\_leaves} < 2^{\mathrm{max\_depth}}$ 。例如 `max_depth = 6` 時（ $2^6 = 64$ ），可設 `num_leaves = 31` 或 `40` 以兼顧表達力與泛化能力。

**Q3：為什麼 `Emergency Stop` 的 ROC-AUC 高達 0.990，PR-AUC 卻只有 0.333？**  
A：在 70：1 極度不平衡情境下，大量正確排除的負樣本會使 ROC 的假陽率（FPR）極低而拉高 ROC-AUC；PR-AUC 專注於正例精確率與召回率，能誠實揭露 Class 6 與 Class 5 的訊號重疊瓶頸。

**Q4：如何在不寫 One-Hot Encoding 的情況下使用 LightGBM 原生類別特徵？**  
A：在 pandas DataFrame 中將類別欄位轉換為 `category` 型別（`df[col].astype('category')`），再直接傳入 `model.fit(X_train, y_train)` 即可自動啟用最優子集分割。

**Q5：什麼時候適合開啟 GOSS（`data_sample_strategy='goss'`）？**  
A：當訓練樣本達數十萬至數百萬筆且追求極致迭代速度時可啟用；本單元 100K 實測顯示 GOSS 可再縮短約 10% 訓練時間（3.61s → 3.25s），而 $R^2$ 僅微降 0.0003。

---

**下一單元**：`Unit13_CatBoost`（對稱樹與有序目標統計編碼）

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 — LightGBM 模型 (Light Gradient Boosting Machine)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
