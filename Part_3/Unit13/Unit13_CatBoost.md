# Unit 13: CatBoost 模型 (Categorical Boosting)

**課程名稱**：AI 在化工上之應用  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：CatBoost 模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解 CatBoost 的核心原理與三大創新技術（Ordered Target Statistics、Ordered Boosting、對稱樹）
2. 掌握 CatBoost 相較於 XGBoost 與 LightGBM 的優勢、權衡與適用場景
3. 熟練使用 CatBoost 套件進行大規模化工回歸與多類別故障診斷任務
4. 理解 Ordered Target Statistics 如何消除傳統 Target Encoding 的目標洩漏（Target Leakage）
5. 掌握 CatBoost 的原生類別特徵處理、缺失值容錯與類別組合機制
6. 應用 `auto_class_weights='Balanced'` 搭配 PR-AUC 處理 71：1 極度不平衡資料問題
7. 掌握 CatBoost 核心超參數（`iterations`、`learning_rate`、`depth`、`l2_leaf_reg`）與消融分析
8. 使用特徵重要性（`PredictionValuesChange`）、學習曲線與殘差分析解讀化工模型物理意義
9. 比較 GBDT 三巨頭（XGBoost、LightGBM、CatBoost）的架構異同與化工選型原則

---

## 1. CatBoost 簡介

### 1.1 什麼是 CatBoost？

**CatBoost (Categorical Boosting)** 是由俄羅斯科技公司 Yandex 於 2017 年發表並開源的梯度提升決策樹框架（Prokhorenkova et al., NeurIPS 2018），專注於解決傳統 GBDT 的兩大痛點：**類別特徵目標洩漏（Target Leakage）**與**梯度估計預測偏移（Prediction Shift）**。

**核心特色**：
- **原生類別特徵處理專家**：無需手動 One-Hot Encoding，自動透過 Ordered Target Statistics 轉化高基數類別與自動組合類別特徵
- **無偏梯度與高泛化精度**：Ordered Boosting 降低過擬合，在含雜訊與異常值的工業數據上表現極佳
- **開箱即用、調參成本低**：預設對稱樹（`depth=6`）與自動學習率即有優異基準表現
- **天然結構正則化**：對稱樹（Oblivious Trees）同層共用分裂條件，抗過擬合且推理極快
- **原生缺失值處理**：自動將缺失值導向最佳葉節點分支（`Min` / `Max`），無須事前插補
- **一鍵不平衡加權與 GPU 加速**：透過 `auto_class_weights='Balanced'` 與 `task_type='GPU'` 快速應對大規模工業資料

### 1.2 為什麼需要 CatBoost？

**傳統 GBDT 在類別特徵與殘差估計上的侷限**：
- **One-Hot Encoding 維度爆炸**：高基數類別（如 500 個批次號或供應商代碼）產生大量稀疏欄位，導致樹分裂深度浪費且記憶體暴增
- **傳統 Target Encoding 的 Target Leakage**：直接以全訓練集目標平均編碼類別特徵時，樣本自己的真實標籤 $y_i$ 混入特徵值，造成訓練集表現虛高而測試集退化
- **Prediction Shift（預測偏移）**：傳統 Boosting 使用「包含樣本 $i$ 本身」所訓練的當前模型計算該樣本殘差，導致訓練階段的殘差條件分佈與測試階段不一致

**CatBoost 的三大技術突破**：
1. **Ordered Target Statistics**：依隨機排列順序僅利用「排在當前樣本之前」的歷史觀測值計算平滑目標統計量，徹底阻斷目標洩漏
2. **Ordered Boosting**：針對不同排列維護獨立支援模型，以不含樣本 $i$ 的模型計算無偏梯度，大幅消弭預測偏移
3. **對稱樹結構（Oblivious Trees）**：樹的每一層共用相同特徵與切分閾值，兼顧結構正則化、位元查表極速推理與 GPU 高度並行化

### 1.3 GBDT 三巨頭核心特性對照

| 特性 | XGBoost | LightGBM | CatBoost |
|------|---------|----------|----------|
| **開發團隊與發表年份** | 陳天奇 (2014) | Microsoft Research (2017) | Yandex (2017 / NeurIPS 2018) |
| **預設樹結構** | Level-wise（不對稱） | Leaf-wise（不對稱） | **Oblivious Tree（對稱樹）** |
| **類別特徵處理** | 需手動編碼或實驗性支援 | 原生最優子集分割 | **Ordered Target Statistics + 自動特徵組合（最佳）** |
| **Target Leakage 防護** | 需自行切分 Out-of-Fold | 需自行控管過擬合 | **演算法原生阻斷** |
| **預設參數表現** | 良好 | 需謹慎限縮 `num_leaves` | **開箱即用最穩定** |
| **大規模訓練速度** | 快（`hist` / GPU） | **極快（CPU 多核領先）** | 中快（**GPU 加速極佳**） |
| **單筆線上推理速度** | 快 | 快 | **極快（位元索引查表）** |
| **不平衡資料支援** | `scale_pos_weight` / `sample_weight` | `class_weight` / `sample_weight` | **`auto_class_weights='Balanced'` 原生支援多分類** |

### 1.4 CatBoost 在化工領域的典型應用場景

| 應用領域 | 預測目標 | CatBoost 核心優勢 |
|---------|---------|------------------|
| **全廠能源管理與軟測量** | 每小時蒸汽與電力能耗預測 | 原生整合設備狀態、操作模式等類別特徵，抗 5% 缺值與 10% 感測突波 |
| **化工設備多類別故障診斷** | 正常／磨損／溫壓異常／洩漏／急停分類 | `auto_class_weights='Balanced'` 有效拉升極少數關鍵故障召回率 |
| **配方與催化劑開發** | 反應轉化率與產物選擇率 | 自動處理催化劑型號、溶劑種類與供應商批號及其交互組合 |
| **多廠區與多產線統一建模** | 跨設備品質指標預測 | 自動捕捉廠區、反應器編號與操作班次的系統性偏移 |
| **批次製程品質追蹤** | 批次合格率與異常預警 | 對高基數批次號與操作員代碼不發生目標洩漏，泛化穩定 |

---

## 2. CatBoost 核心技術原理

### 2.1 類別特徵處理技術：Ordered Target Statistics

#### 2.1.1 傳統編碼方法的缺陷

假設我們擁有類別特徵「催化劑供應商」與目標變數「反應產率（%）」：

| 樣本編號 | 供應商 | 真實產率 $y$ |
|:---:|:---:|:---:|
| 1 | A | 85 |
| 2 | A | 90 |
| 3 | B | 75 |
| 4 | A | 88 |

若採用傳統 **Target Encoding**，供應商 A 會被直接編碼為全局平均 $(85 + 90 + 88) / 3 = 87.67$ 。問題在於：計算樣本 1 的輸入特徵時竟然偷看了樣本 1 自己的答案 $y_1 = 85$ ！當某個罕見類別僅出現 1 次（例如供應商 B 僅樣本 3），其特徵值直接等於目標值 $75$ ，決策樹只需記住此對應便可在訓練集達成零誤差，導致嚴重的**目標洩漏（Target Leakage）**與測試集崩潰。

#### 2.1.2 Ordered Target Statistics 數學公式

CatBoost 借鏡線上學習（Online Learning）時間順序概念，先對訓練集生成隨機排列 $\sigma = (\sigma_1, \ldots, \sigma_n)$ ；針對排序中第 $i$ 筆樣本與其類別 $c$ ，**只允許使用排在它之前的歷史樣本**（ $j < i$ ）搭配貝葉斯平滑先驗計算編碼值：

$$
\mathrm{TargetStat}_i(c) = \frac{\sum_{j < i,\, \mathrm{cat}_j = c} y_j + \alpha \cdot P}{\sum_{j < i,\, \mathrm{cat}_j = c} 1 + \alpha}
$$

其中：
- $y_j$ ：排在第 $i$ 筆之前且同屬類別 $c$ 之歷史樣本目標值
- $P$ ：先驗值（Prior），回歸任務通常取訓練集目標全局平均（例如 $P = 80$ ）
- $\alpha > 0$ ：先驗平滑權重（Prior Weight，常見預設 $\alpha = 1$ ），避免歷史樣本數過少時估計值劇烈震盪

**完整手算範例**（假設隨機排列順序為樣本 $1 \rightarrow 4 \rightarrow 2 \rightarrow 3$ ，取 $P = 80$ 、 $\alpha = 1$ ）：

| 排列順序 | 原始樣本 | 供應商 | 真實產率 $y_i$ | 歷史同類紀錄（僅看 $j < i$ ） | Ordered Target Statistics 編碼結果 |
|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | 樣本 1 | A | 85 | 無 | $(0 + 1 \times 80) / (0 + 1) = \mathbf{80.00}$ |
| 2 | 樣本 4 | A | 88 | 樣本 1 ($85$) | $(85 + 1 \times 80) / (1 + 1) = \mathbf{82.50}$ |
| 3 | 樣本 2 | A | 90 | 樣本 1, 4 ($85, 88$) | $(85 + 88 + 1 \times 80) / (2 + 1) = \mathbf{84.33}$ |
| 4 | 樣本 3 | B | 75 | 無（B 首次出現） | $(0 + 1 \times 80) / (0 + 1) = \mathbf{80.00}$ |

**關鍵優勢**：
- **徹底阻斷 Target Leakage**：每個樣本的類別編碼絕不包含自身目標 $y_i$
- **低頻與未見類別平滑處理**：測試集出現訓練集未曾見過的新類別時，自動回退至先驗值 $P$
- **多重隨機排列（Multiple Permutations）**：CatBoost 內部建立多組獨立隨機排列，不同樹輪流取用，大幅降低單一排列導致的早期樣本高變異數

#### 2.1.3 自動類別特徵組合（Feature Combinations）

若化工製程中存在 `Equipment_Status`（3 類）與 `Operation_Mode`（3 類），兩者交互可能產生特定高能耗工況。CatBoost 在建立決策樹節點的過程中，會**貪婪地動態組合**當前樹已使用過的類別特徵與新的類別特徵（最多組合至 `max_ctr_complexity`，預設 4 個），並對組合後的新類別即時套用 Ordered Target Statistics，免去人工窮舉高維交叉特徵的負擔。

### 2.2 Ordered Boosting：消除預測偏移

#### 2.2.1 傳統 GBDT 的 Prediction Shift

在標準梯度提升中，第 $t$ 棵樹擬合的是前 $t-1$ 棵樹計算出的負梯度（回歸即殘差）：

$$
g_i^{(t)} = -\left.\frac{\partial L(y_i, \hat{y}_i)}{\partial \hat{y}_i}\right|_{\hat{y}_i = F_{t-1}(x_i)}
$$

因為 $F_{t-1}$ 的訓練過程已經用過 $(x_i, y_i)$ ， $F_{t-1}(x_i)$ 對訓練樣本 $x_i$ 的預測會比對未知測試樣本更貼近 $y_i$ ，使得訓練集梯度分佈與真實測試分佈產生系統性偏差，稱為**預測偏移（Prediction Shift）**。

#### 2.2.2 CatBoost 的無偏梯度估計

CatBoost 在隨機排列下，概念上對每個樣本 $i$ 僅使用由「排在其前的樣本 $1, \ldots, i-1$ 」所訓練出的獨立模型 $M_{<i}$ 來計算殘差：

$$
g_i = y_i - M_{<i}(x_i)
$$

由於直接維護 $n$ 個獨立模型的時間與記憶體複雜度為 $O(n^2)$ ，CatBoost 採用**對數倍增分塊近似**（僅維護 $M_1, M_2, M_4, M_8, \ldots, M_{2^k}$ 等 $\lceil \log_2 n \rceil$ 個支援模型），將複雜度壓縮回與標準 GBDT 同階。實務上，CatBoost 提供 `boosting_type='Ordered'`（小樣本防過擬合最強）與 `boosting_type='Plain'`（大樣本 > 50,000 筆預設自動啟用，以維持高速訓練，同時仍透過 Ordered Target Statistics 保護類別特徵）。

### 2.3 對稱樹結構 (Oblivious Decision Trees)

#### 2.3.1 結構特性與位元查表加速

與 XGBoost（Level-wise 不對稱）和 LightGBM（Leaf-wise 不對稱）不同，CatBoost 預設採用**對稱決策樹（Oblivious / Symmetric Trees）**：**同一深度的所有節點強制使用完全相同的分裂特徵與閾值**。

```text
對稱樹結構示意 (depth = 2，共 2^2 = 4 個葉節點)：
               [Flow_Cubed < 3.2e6 ?]            <-- Level 0 (Bit 0)
               /                    \
   [Operating_Hours < 50000 ?]   [Operating_Hours < 50000 ?]   <-- Level 1 (Bit 1)
         /             \               /             \
      Leaf 00       Leaf 01         Leaf 10       Leaf 11
```

若樹深度為 $d$ ，整棵樹恰有 $2^d$ 個葉節點（預設 `depth=6` 即 $64$ 個葉節點）。推理時，任一筆測試樣本僅需執行 $d$ 次相互獨立的布林比較，拼成一個 $d$ 位元二進位整數即可 **O(1) 直接查表取得葉節點輸出值**！

#### 2.3.2 工程權衡與優勢

| 面向 | 對稱樹（Oblivious Trees）的表現 |
|------|-------------------------------|
| **防過擬合能力** | 強：全域共用分裂條件相當於結構正則化，避免針對極少數異常突波點切出孤立深枝 |
| **線上邊緣推理速度** | 極快：無分支跳躍（Branchless），易於 CPU SIMD 向量化，常較非對稱樹快 10–30 倍 |
| **GPU 並行效率** | 極高：同層所有樣本評估相同條件，記憶體存取高度連續 |
| **表達能力權衡** | 單棵樹靈活度略低於 Leaf-wise，通常需搭配較多迭代輪數（如 500–1500 輪）彌補 |

### 2.4 CatBoost 完整演算法流程總結

1. **初始化**：設定初始常數預測值 $F_0(x)$ （回歸取目標平均，分類取對數先驗機率），並為類別特徵建立多組隨機排列與數值分箱（預設 `border_count=254` CPU / `128` GPU）。
2. **迭代建樹**（對 $t = 1, \ldots, T$ ）：
   - 依當前排列計算類別特徵與動態特徵組合之 Ordered Target Statistics；
   - 計算每個樣本的一階梯度（`Ordered` 或 `Plain` 模式）；
   - 逐層（ $l = 1, \ldots, d$ ）搜尋全域最佳單一分裂條件 `(feature, threshold)`，建構深度 $d$ 的對稱樹 $\mathrm{Tree}_t(x)$ ；
   - 以帶 L2 正則化（`l2_leaf_reg`）的牛頓步計算 $2^d$ 個葉節點權重並更新集成模型：

$$
F_t(x) = F_{t-1}(x) + \eta \cdot \mathrm{Tree}_t(x)
$$

3. **早停與輸出**：若提供驗證集並啟用 `early_stopping_rounds` 與 `use_best_model=True`（預設開啟），自動將模型縮減至驗證誤差最低之最佳迭代點 $t^*$ 並輸出 $F_{t^*}(x)$ 。

---

## 3. CatBoost 套件安裝與基本使用

### 3.1 安裝與硬體環境檢測

```bash
# 基本安裝（已內含 CPU 與 NVIDIA CUDA GPU 支援）
pip install catboost

# 升級至最新版本
pip install --upgrade catboost
```

驗證版本與自動偵測 GPU（建議用於跨機相容腳本）：

```python
import catboost
from catboost.utils import get_gpu_device_count

gpu_count = get_gpu_device_count()
task_type = 'GPU' if gpu_count > 0 else 'CPU'
print(f"CatBoost version: {catboost.__version__}, Task Type: {task_type} (GPUs: {gpu_count})")
```

### 3.2 兩種主要 API 與 `Pool` 資料結構

#### 3.2.1 Scikit-learn 風格 API（推薦日常建模）

```python
from catboost import CatBoostRegressor, CatBoostClassifier

# 回歸任務
reg = CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=6, verbose=False)
reg.fit(X_train, y_train, cat_features=['Equipment_Status', 'Operation_Mode'])
y_pred = reg.predict(X_test)

# 多類別分類任務（含自動不平衡加權）
clf = CatBoostClassifier(
    iterations=1000, learning_rate=0.05, depth=6,
    loss_function='MultiClass', auto_class_weights='Balanced', verbose=False
)
clf.fit(X_train, y_train, cat_features=['Equipment_Model', 'Operator_ID', 'Shift'])
y_pred_cls = clf.predict(X_test).ravel()
y_pred_proba = clf.predict_proba(X_test)
```

#### 3.2.2 `Pool` 專屬資料容器（進階分析與交叉驗證必備）

```python
from catboost import Pool

train_pool = Pool(
    data=X_train,
    label=y_train,
    cat_features=['Equipment_Status', 'Operation_Mode'],
    weight=sample_weights  # 選填
)
val_pool = Pool(data=X_val, label=y_val, cat_features=['Equipment_Status', 'Operation_Mode'])
```

**指定 `cat_features` 的注意事項**：
- 可傳入欄位名稱清單（如 `['Equipment_Status', 'Operation_Mode']`）或整數欄位索引（如 `[10, 11]`）。
- **整數型類別欄位**（如 `Operation_Mode = 1, 2, 3` 或 `Operator_ID = 1..10`）務必明確列入 `cat_features`，否則 CatBoost 會將其視為連續數值特徵。
- **類別欄位不可含浮點 `NaN`**：若類別特徵本身有缺失值，須先以字串（如 `'Missing'`）填補；數值特徵的 `NaN` 則由 CatBoost 原生自動處理。

---

## 4. CatBoost 核心超參數詳解

### 4.1 訓練控制與樹結構參數

| 參數名稱 | 意義與範圍 | 預設值 | 化工調參實務建議 |
|---------|-----------|--------|----------------|
| `iterations` | 最大樹數量（100–10,000） | `1000` | 設較大值（如 `1500`–`2000`）並搭配 `early_stopping_rounds=50` |
| `learning_rate` ($\eta$) | 單棵樹收斂步長（0.01–0.3） | 自動推算 | 基準設 `0.05`；追求極致精度調降至 `0.02`–`0.03` |
| `depth` | 對稱樹深度（1–16，葉數 $2^d$ ） | `6` | 常用 `4`–`8`；對稱樹對深度較不敏感，過深（>10）易耗時且過擬合 |
| `l2_leaf_reg` ($\lambda$) | 葉節點權重 L2 正則化係數 | `3.0` | 感測器雜訊大或過擬合時調高至 `5.0`–`10.0` |
| `random_strength` | 分裂評分隨機擾動強度 | `1.0` | 調高至 `2.0`–`5.0` 可增強對雜訊樣本的抗過擬合能力 |
| `bagging_temperature` | Bayesian Bootstrap 採樣溫度 | `1.0` | `0` 表示停用隨機權重；`>1` 增強抽樣隨機性 |

### 4.2 類別特徵與不平衡資料參數

```python
# 1. 低基數類別改用 One-Hot Encoding（預設 one_hot_max_size=2）
model_reg = CatBoostRegressor(
    cat_features=['Equipment_Status', 'Operation_Mode'],
    one_hot_max_size=10,  # 類別數 <= 10 時自動改用 One-Hot，減少排序變異
    verbose=False
)

# 2. 不平衡分類自動加權（支援二元與多類別）
model_clf_auto = CatBoostClassifier(
    loss_function='MultiClass',
    auto_class_weights='Balanced',       # 或 'SqrtBalanced' 溫和平衡
    verbose=False
)

# 3. 手動指定各類別權重（注意：class_weights 接受字典或清單，不可傳字串 'Balanced'）
model_clf_manual = CatBoostClassifier(
    loss_function='MultiClass',
    class_weights={0: 1.0, 1: 3.0, 2: 5.0, 3: 6.0, 4: 8.0, 5: 15.0, 6: 30.0},
    verbose=False
)
```

> **常見 API 誤區提醒**：自動平衡類別權重的參數名稱是 `auto_class_weights='Balanced'`（或 `'SqrtBalanced'`）；若使用 `class_weights`，則必須傳入數值清單或字典，傳入字串 `'Balanced'` 會觸發參數錯誤。

### 4.3 早停、最佳模型還原與硬體加速

```python
model = CatBoostRegressor(
    iterations=2000,
    learning_rate=0.05,
    depth=6,
    task_type='GPU',                     # CPU 環境自動改用 'CPU' 與 thread_count=-1
    train_dir='outputs/catboost_info',   # 集中存放訓練日誌，保持工作區整潔
    random_seed=42,
    verbose=200
)

model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,            # 驗證集連續 50 輪無改善即停止
    use_best_model=True                  # 自動裁切回最佳驗證迭代輪數
)
print(f"Best iteration: {model.get_best_iteration()}")
```

---

## 5. 模型訓練、評估、解釋與部署

### 5.1 交叉驗證 (`catboost.cv`)

```python
from catboost import cv, Pool

train_pool = Pool(X_train, y_train, cat_features=['Equipment_Status', 'Operation_Mode'])
cv_results = cv(
    pool=train_pool,
    params={
        'iterations': 500,
        'learning_rate': 0.05,
        'depth': 6,
        'loss_function': 'RMSE',
        'random_seed': 42
    },
    fold_count=5,
    shuffle=True,
    early_stopping_rounds=30,
    verbose=False
)
print(f"Best 5-Fold CV RMSE: {cv_results['test-RMSE-mean'].min():.4f}")
```

### 5.2 特徵重要性分析類型比較

CatBoost 提供多種特徵重要性計算法，對應不同解釋目的：

- **`PredictionValuesChange`（預設）**：衡量特徵值改變時對模型輸出預測值的平均變動幅度，總和正規化為 100%，無須額外傳入資料集，計算最快。
- **`LossFunctionChange`**：衡量移除單一特徵後損失函數（如 RMSE / MultiClass Loss）的上升幅度，**需傳入 `Pool(X_val, y_val, cat_features=...)`**，更能反映特徵對泛化誤差的真實貢獻。
- **`ShapValues`**：內建高效 TreeSHAP 計算，可直接輸出每一筆樣本對各特徵的精確 Shapley 貢獻值。

```python
# 1. 預設 PredictionValuesChange
imp_pvc = model.get_feature_importance(type='PredictionValuesChange')

# 2. LossFunctionChange（必須傳入含標籤的 Pool）
val_pool = Pool(X_val, y_val, cat_features=cat_features_indices)
imp_lfc = model.get_feature_importance(data=val_pool, type='LossFunctionChange')

# 3. TreeSHAP 單筆樣本歸因（最後一欄為基準期望值）
shap_values = model.get_feature_importance(data=val_pool, type='ShapValues')
```

### 5.3 模型保存、載入與跨平台部署

```python
# 1. 原生二進位格式（體積小、載入極快，推薦生產部署）
model.save_model('catboost_model.cbm')

# 2. JSON 格式（人類可讀，便於稽核對稱樹分裂規則）
model.save_model('catboost_model.json', format='json')

# 3. ONNX 格式（跨語言 C++ / C# / Edge 裝置推理）
model.save_model('catboost_model.onnx', format='onnx')

# 載入模型並驗證
loaded_model = CatBoostRegressor()
loaded_model.load_model('catboost_model.cbm')
y_pred = loaded_model.predict(X_test)
```

---

## 6. 超參數調整策略

### 6.1 四階段系統化調參流程

1. **階段 1 — 快速基準（開箱即用）**：固定 `depth=6`、`learning_rate=0.05`、`iterations=1500` 搭配 `early_stopping_rounds=50`，建立零調參強基準。
2. **階段 2 — 對稱樹深度掃描**：測試 `depth` $\in \{4, 6, 8\}$ 。對稱樹因結構正則化強，常在較淺深度（`depth=4` 或 `6`）即達到與深樹相當甚至更佳的泛化誤差。
3. **階段 3 — 正則化與隨機性微調**：若訓練集與驗證集差距擴大，依序提高 `l2_leaf_reg`（`3 → 5 → 10`）與 `random_strength`（`1 → 2`），或調整 `bagging_temperature`。
4. **階段 4 — 細調學習率收斂**：將 `learning_rate` 降至 `0.02`–`0.03` 並放寬 `iterations` 至 `2500`–`3000`，以驗證集早停鎖定最終部署模型。

### 6.2 搭配 `GridSearchCV` / `RandomizedSearchCV`

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint

param_distributions = {
    'depth': randint(4, 9),
    'learning_rate': uniform(0.02, 0.10),
    'l2_leaf_reg': uniform(1.0, 9.0),
    'random_strength': uniform(0.5, 2.5)
}

search = RandomizedSearchCV(
    estimator=CatBoostRegressor(iterations=800, cat_features=cat_features, random_seed=42, verbose=False),
    param_distributions=param_distributions,
    n_iter=15,
    cv=3,
    scoring='neg_root_mean_squared_error',
    random_state=42
)
search.fit(X_train, y_train)
print(f"Best parameters: {search.best_params_}")
print(f"Best CV RMSE   : {-search.best_score_:.4f}")
```

---

## 7. CatBoost 化工概念示範範例

### 7.1 範例一：多反應器催化反應產率預測（高基數類別特徵）

當化工廠包含 20 種催化劑、15 座反應器與 3 個操作班次時，直接指定 `cat_features` 即可免去 38 維 One-Hot 稀疏矩陣，且須切分獨立驗證集進行早停以避免測試集資訊洩漏：

```python
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)
n_samples = 5000
data = pd.DataFrame({
    'temperature': np.random.uniform(300, 450, n_samples),
    'pressure': np.random.uniform(1, 15, n_samples),
    'flow_rate': np.random.uniform(10, 100, n_samples),
    'concentration': np.random.uniform(0.1, 0.9, n_samples),
    'catalyst': np.random.choice([f'CAT_{i}' for i in range(1, 21)], n_samples),
    'reactor': np.random.choice([f'R{i}' for i in range(1, 16)], n_samples),
    'shift': np.random.choice(['Morning', 'Afternoon', 'Night'], n_samples)
})

# 加入催化劑類別效應與量測雜訊
cat_bonus = data['catalyst'].str.extract(r'(\d+)').astype(int)[0] * 0.4
data['yield'] = (
    0.12 * data['temperature'] + 1.5 * data['pressure']
    + 0.05 * data['flow_rate'] + 20 * data['concentration']
    + cat_bonus + np.random.normal(0, 2.5, n_samples)
)

X = data.drop('yield', axis=1)
y = data['yield']
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

model = CatBoostRegressor(
    iterations=800, learning_rate=0.05, depth=6,
    cat_features=['catalyst', 'reactor', 'shift'],
    random_seed=42, verbose=False
)
model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)

y_pred = model.predict(X_test)
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"Test R²  : {r2_score(y_test, y_pred):.4f}")
```

### 7.2 範例二：化工設備不平衡故障偵測（95% 正常 vs 5% 故障）

```python
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

# 建立分層切分並啟用 auto_class_weights='Balanced'
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

clf = CatBoostClassifier(
    iterations=500, learning_rate=0.05, depth=6,
    cat_features=['equipment_type', 'manufacturer'],
    auto_class_weights='Balanced',
    eval_metric='PRAUC',
    random_seed=42, verbose=False
)
clf.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)

y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fault']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f} | PR-AUC: {average_precision_score(y_test, y_proba):.4f}")
```

---

## 8. GBDT 三巨頭實戰選型指南

### 8.1 綜合能力評比

| 評估維度 | XGBoost | LightGBM | CatBoost |
|---------|---------|----------|----------|
| **大數據 CPU 訓練速度** | ★★★☆☆ | ★★★★★ | ★★★☆☆ |
| **GPU 加速效率** | ★★★★☆ | ★★★☆☆ | ★★★★★ |
| **原生類別特徵與高基數處理** | ★★☆☆☆ | ★★★☆☆ | ★★★★★ |
| **預設參數開箱精度與穩定性** | ★★★★☆ | ★★★☆☆ | ★★★★★ |
| **對雜訊與異常值抗過擬合** | ★★★★☆ | ★★★☆☆ | ★★★★★ |
| **邊緣端低延遲推理速度** | ★★★★☆ | ★★★★☆ | ★★★★★ |
| **調參時間成本** | 中 | 較高（須控葉數） | 低 |

### 8.2 化工工程實務選型建議

- **優先選擇 CatBoost**：含有大量類別特徵（設備狀態、操作模式、催化劑／原料批號、操作員）、追求預設開箱最高精度、感測器含雜訊／異常突波、需一鍵平衡多類別不平衡資料，或要求極速邊緣推理。
- **優先選擇 LightGBM**：超大規模高頻製程數據（數十萬至百萬級樣本）、高維稀疏感測陣列，或需在無 GPU 的普通工業電腦上頻繁滾動重訓。
- **優先選擇 XGBoost**：全數值特徵為主的通用預測任務、團隊已有成熟部署管線，或需高度客製化二階目標函數與單調性約束。

---

## 9. 學習資源與參考文獻

1. **原始核心論文**：Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: unbiased boosting with categorical features*. Advances in Neural Information Processing Systems (NeurIPS), 31.
2. **系統架構論文**：Dorogush, A. V., Ershov, V., & Gulin, A. (2018). *CatBoost: gradient boosting with categorical features support*. Workshop on ML Systems at NeurIPS.
3. **官方文件與教學**：https://catboost.ai/docs/ ｜ https://github.com/catboost/catboost

---

## 10. 實戰演練與結果分析

本章節完整呈現 CatBoost 在兩個化工進階案例中的最新實測結果、視覺化圖表與深度物理判讀，所有數值與圖檔皆 100% 同步自以下兩份已驗證 Notebook：
- 回歸實作：`Unit13_CatBoost_Regression.ipynb`（輸出目錄：`outputs/P3_Unit13_CatBoost_Regression/`）
- 分類實作：`Unit13_CatBoost_Classification.ipynb`（輸出目錄：`outputs/P3_Unit13_CatBoost_Classification/`）

---

### 10.1 案例一：化工廠全廠能源消耗預測（回歸任務）

#### 10.1.1 問題背景、特徵架構與數據探索

某化工廠需要以小時級感測器資料即時預測每小時能源消耗 `Energy_Consumption` (kWh)，以支援能源排程優化與異常能耗偵測。數據集特性如下：
- **樣本規模**：100,000 筆（切分為 60,000 訓練 / 20,000 驗證 / 20,000 測試）
- **特徵總數**：27 個（10 個基礎連續特徵 + 2 個類別特徵 + 4 個時間週期特徵 + 11 個滾動／交互／多項式／滯後衍生特徵）
- **感測器干擾設定**：5 個數值感測器各含 **5% 隨機缺失值**（每欄 5,000 筆）；`Feed_Flow`、`Feed_Temp`、`Pressure` 各含 **10% 異常突波**（放大 2–5 倍）；目標變數疊加 $\sigma = 8.0\,\mathrm{kWh}$ 隨機量測雜訊。

![能源消耗分佈與箱型圖分析](outputs/P3_Unit13_CatBoost_Regression/figs/energy_consumption_distribution.png)

**圖 10.1：能源消耗目標變數分佈與箱型圖特性**

- **近似對稱鐘形分佈**：平均值 **490.59 kWh**、中位數 **487.83 kWh**、標準差 **84.48 kWh**（變異係數約 17.2%），分佈範圍介於約 230 至 790 kWh，四分位距（IQR）約 125 kWh，無嚴重偏態，極適合以 RMSE 損失訓練梯度提升回歸模型。

![類別特徵分佈與能耗關聯](outputs/P3_Unit13_CatBoost_Regression/figs/categorical_features_analysis.png)

**圖 10.2：類別特徵樣本分佈與分組能源消耗箱型圖**

- **`Equipment_Status`（3 種設備狀態）**：狀態 A 共 **70,150 筆（70.2%）**、狀態 B 共 **19,926 筆（19.9%）**、狀態 C 共 **9,924 筆（9.9%）**；箱型圖明確呈現階梯式能耗跳升（A → B 增加約 20 kWh，A → C 增加約 40 kWh）。
- **`Operation_Mode`（3 種操作模式）**：模式 1 共 **60,080 筆（60.1%）**、模式 2 共 **29,996 筆（30.0%）**、模式 3 共 **9,924 筆（9.9%）**；模式 2 與模式 3 分別帶來顯著系統性能耗上升（+15 kWh 與 +30 kWh）。
- **化工意義**：兩個類別特徵皆直接驅動能耗基準線位移，CatBoost 透過 `cat_features=[10, 11]` 與 Ordered Target Statistics 直接學習此類階躍效應，免去 One-Hot Encoding。

#### 10.1.2 訓練收斂與學習曲線分析

主模型採用 `iterations=2000`、`learning_rate=0.05`、`depth=6`、`early_stopping_rounds=50`、`task_type='GPU'`（無 GPU 時自動切換 CPU），於第 **1,120 輪**觸發早停收斂，總訓練耗時 **26.37 秒**，驗證集最佳 RMSE 達 **8.9725 kWh**。

![CatBoost 回歸學習曲線](outputs/P3_Unit13_CatBoost_Regression/figs/learning_curve_catboost.png)

**圖 10.3：CatBoost 回歸模型訓練與驗證集 RMSE 學習曲線（全程與第 150 輪後放大檢視）**

- **快速主趨勢收斂**：前 200 輪內驗證 RMSE 即由 80.98 kWh 驟降至 ~10.1 kWh，迅速捕捉主要物理非線性關係。
- **穩定微調與無過擬合**：400 至 1,120 輪間驗證曲線平滑貼近收斂下界，未出現反彈上揚，證實對稱樹結構結合早停機制具備極佳正則化穩定性。

#### 10.1.3 模型評估結果與深度／類別消融對照

**表 10.1：CatBoost 回歸主模型（`depth=6`，原生類別特徵）三數據集評估指標**

| 資料切分 | 樣本數 | RMSE (kWh) | MAE (kWh) | $R^2$ | 最佳迭代 | 訓練時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **訓練集 (Train)** | 60,000 | 8.2136 | 6.5011 | 0.9905 | 1,120 | 26.37 |
| **驗證集 (Validation)** | 20,000 | 8.9725 | 6.9989 | 0.9887 | 1,120 | 26.37 |
| **測試集 (Test)** | 20,000 | **8.8676** | **6.9579** | **0.9891** | 1,120 | 26.37 |

**表 10.2：對稱樹深度與原生類別特徵消融對照表（測試集 20,000 筆）**

| 模型組態 | 樹深度 (`depth`) | 葉節點數 ($2^d$) | 最佳迭代 | 測試 RMSE (kWh) | 測試 MAE (kWh) | 測試 $R^2$ | 訓練時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Depth=4` (原生類別)** | 4 | 16 | 1,556 | **8.8330** | **6.9328** | **0.9892** | 23.09 |
| **`Depth=6` (主模型，原生類別)** | 6 | 64 | 1,120 | 8.8676 | 6.9579 | 0.9891 | 26.37 |
| **`Depth=8` (原生類別)** | 8 | 256 | 892 | 8.9045 | 6.9880 | 0.9890 | 27.47 |
| **`Depth=6` (移除類別特徵)** | 6 | 64 | 662 | **18.9366** | **15.2517** | **0.9504** | 5.54 |

**關鍵實驗洞見**：
1. **逼近物理量測雜訊理論極限**：資料生成雜訊標準差為 $\sigma = 8.0\,\mathrm{kWh}$ ，即便額外疊加 5% 感測器缺值與 10% 的 2–5 倍突波異常值，CatBoost 測試集 RMSE 仍僅 **8.83–8.87 kWh**（ $R^2 = \mathbf{0.9891}$ ），誤差不到平均能耗（490.59 kWh）的 **1.81%**！
2. **驗證「對稱樹對深度不敏感」特性**：`depth=4`、`6`、`8` 三組的測試集 $R^2$ 均穩定落在 `0.9890–0.9892`；其中僅 16 個葉節點的淺對稱樹（`depth=4`）反而以 **8.8330 kWh** 奪得最低誤差，凸顯對稱樹以較低複雜度換取卓越泛化抗噪能力。
3. **量化類別特徵真實價值**：移除 `Equipment_Status` 與 `Operation_Mode` 後，測試集 RMSE 由 **8.87 kWh** 暴增 **2.14 倍**至 **18.94 kWh**， $R^2$ 由 `0.9891` 驟降至 `0.9504`，直接證明原生類別編碼不可替代。

#### 10.1.4 Parity Plot、殘差診斷與特徵重要性分析

![CatBoost 回歸三數據集 Parity Plot](outputs/P3_Unit13_CatBoost_Regression/figs/parity_plot_catboost.png)

**圖 10.4：訓練集、驗證集與測試集 Parity Plot（預測值 vs 實際值）**

- 三組數據點在 230–790 kWh 全操作域內緊密沿 $y = x$ 完美對角線對稱收斂；訓練集（ $R^2 = 0.9905$ ）與測試集（ $R^2 = 0.9891$ ）差距僅 **0.0014**，無系統性高估或低估。

![CatBoost 測試集殘差診斷分析](outputs/P3_Unit13_CatBoost_Regression/figs/residual_analysis_catboost.png)

**圖 10.5：測試集殘差分佈直方圖與殘差對預測值散佈圖**

**表 10.3：測試集殘差統計檢驗摘要**

| 統計指標 | 實測數值 | 工程與統計判讀 |
| :--- | :---: | :--- |
| 殘差平均值 (Mean) | **-0.0187 kWh** | 幾乎等於 0，確認模型為無偏估計 |
| 殘差標準差 (Std) | **8.8678 kWh** | 與測試集 RMSE 一致，接近原始雜訊 $\sigma = 8.0\,\mathrm{kWh}$ |
| 殘差範圍 (Min / Max) | **-43.01 / +41.74 kWh** | 極端殘差比例極低，未受 10% 輸入異常突波嚴重干擾 |
| 偏態 (Skewness) | **-0.0130** | 高度對稱，無單側誤差傾斜 |
| 峰態 (Pearson Kurtosis) | **3.5359** | 略高於常態基準 3.0，反映極少量異常突波樣本的輕微厚尾 |
| 落於 $\pm 1\sigma$ / $\pm 2\sigma$ 區間比例 | **69.72% / 95.30%** | 與常態分佈理論值（68.3% / 95.4%）高度吻合 |

- 殘差對預測值散佈圖呈現均勻水平帶狀分佈，全區間變異數同質性良好（無漏斗效應），95.3% 的預測誤差落於 $\pm 17.7\,\mathrm{kWh}$ （約平均能耗 $\pm 3.6\%$ ）以內。

![CatBoost 回歸特徵重要性 Top 15](outputs/P3_Unit13_CatBoost_Regression/figs/feature_importance.png)

**圖 10.6：CatBoost 回歸模型 Top 15 特徵重要性（橘色標示為原生類別特徵）**

**表 10.4：回歸任務 Top 10 特徵重要性排名 (`PredictionValuesChange`)**

| 排名 | 特徵名稱 | 重要性 (%) | 化工物理意義與判讀 |
| :---: | :--- | :---: | :--- |
| 1 | `Flow_Cubed` | **45.42%** | 進料流量三次方主導泵浦／管路壓降能耗（流體力學功率 $\propto Q^3$ ） |
| 2 | `Operating_Hours` | **19.75%** | 設備累計運轉時數反映結垢、軸承磨耗與熱效率老化效應 |
| 3 | `Pressure_Composition_Interaction` | **16.07%** | 反應壓力與進料組成的熱力學／動力學耦合耗能 |
| 4 | `Steam_Flow` | **5.27%** | 公用工程加熱蒸汽直接熱負荷 |
| 5 | `Equipment_Status`（類別） | **4.35%** | 設備運行狀態（A / B / C）階躍基準能耗 |
| 6 | `Operation_Mode`（類別） | **2.52%** | 操作模式（1 / 2 / 3）切換造成的能耗位移 |
| 7 | `Temp_Flow_Interaction` | **1.67%** | 顯熱傳遞功率項（ $\dot{m} C_p T$ ） |
| 8 | `Load_Factor` | **1.34%** | 設備負載率與部分負載效率變化 |
| 9 | `Ambient_Temp` | **0.62%** | 季節性環境溫度對散熱與冷卻效應之影響 |
| 10 | `Temp_Squared` | **0.55%** | 進料溫度二次非線性熱損項 |

- **類別特徵與特徵工程雙重驗證**：兩個原生類別特徵合計貢獻 **6.87%** 預測變動量，且在消融實驗中證實移除後 RMSE 暴增超過兩倍；衍生非線性特徵（`Flow_Cubed`、`Pressure_Composition_Interaction`）遠勝原始單一 `Feed_Flow`（0.01%），證明領域知識導向的特徵工程與 CatBoost 高度互補。
- **經濟效益啟示**：以平均能耗 490.59 kWh 與實測誤差 RMSE 8.87 kWh 估算，單小時預測誤差成本僅約 1–2 美元，足以支撐即時負載調度與 3–5% 全廠節能優化。

---

### 10.2 案例二：化工設備多類別故障診斷（極度不平衡分類任務）

#### 10.2.1 問題背景與 71：1 極度不平衡分佈

某化工廠需從 **150,000 筆**（分層切分為 90,000 訓練 / 30,000 驗證 / 30,000 測試）、**30 個特徵**（15 個感測器 + 8 個含 `Equipment_Model`、`Operator_ID`、`Shift` 之設備參數 + 7 個衍生指標，其中 10 個數值感測器注入 **5% 隨機缺失值**）中即時辨識 7 種設備狀態：

![7 類故障分佈線性與對數圖](outputs/P3_Unit13_CatBoost_Classification/figs/class_distribution.png)

**圖 10.7：150,000 筆化工設備狀態分佈（左：線性尺度；右：對數尺度）**

- **極端不平衡比例 71.0：1**：最多類 `Normal`（Class 0）共 **104,965 筆（69.98%）**，最少類 `Emergency Stop`（Class 6）僅 **1,479 筆（0.99%）**（訓練集僅 887 筆、測試集僅 296 筆）。若未採取類別平衡策略，模型將傾向犧牲高風險少數類以換取表面高 Accuracy。

#### 10.2.2 平衡加權策略對照與訓練結果

在相同 `iterations=1000`、`learning_rate=0.05`、`depth=6`、`loss_function='MultiClass'`、`early_stopping_rounds=50` 設定下，直接對比未加權基準（`auto_class_weights=None`）與自動平衡（`auto_class_weights='Balanced'`）：

**表 10.5：CatBoost `auto_class_weights` 策略對照表（測試集 30,000 筆）**

| 加權策略 | Accuracy | F1 (Macro) | F1 (Weighted) | `Minor Wear` Recall | `Emergency Stop` Recall | 最佳迭代 | 訓練時間 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unweighted (`None`)** | **0.8838** | 0.7446 | **0.8705** | 47.50% | **1.69%** | 654 | 16.35 |
| **Balanced (`'Balanced'`)** | 0.8195 | **0.7455** | 0.8290 | **72.57%** | **24.66%** | 409 | **10.56** |

**表 10.6：CatBoost Balanced 主模型三數據集評估摘要**

| 資料切分 | 樣本數 | Accuracy | F1 (Macro) | F1 (Weighted) |
| :--- | :---: | :---: | :---: | :---: |
| **訓練集 (Train)** | 90,000 | 0.8337 | 0.8934 | 0.8437 |
| **驗證集 (Validation)** | 30,000 | 0.8201 | 0.7513 | 0.8299 |
| **測試集 (Test)** | 30,000 | **0.8195** | **0.7455** | **0.8290** |

- **工安權衡關鍵結論**：未加權模型雖有高達 `88.38%` 的表面準確率，卻對最致命的 `Emergency Stop` 幾乎完全失明（Recall 僅 **1.69%**，漏報率 98.3%！）。啟用 `auto_class_weights='Balanced'` 後，僅以 `6.43%` 的表面 Accuracy 代價（主要將部分邊界正常樣本保守判為輕微磨損），即將 `Minor Wear` Recall 提升 **+25.06 個百分點**（47.50% → 72.57%），並將 `Emergency Stop` Recall 暴增 **14.6 倍**（1.69% → 24.66%），且 GPU 訓練僅耗時 **10.56 秒**（409 輪收斂）！

#### 10.2.3 混淆矩陣、各類別指標與 ROC-AUC vs PR-AUC 深度診斷

![CatBoost 分類 7×7 混淆矩陣](outputs/P3_Unit13_CatBoost_Classification/figs/confusion_matrix_catboost.png)

**圖 10.8：測試集 7×7 混淆矩陣（左：絕對筆數；右：列標準化召回率百分比）**

![CatBoost 各類別 Precision/Recall/F1 對比](outputs/P3_Unit13_CatBoost_Classification/figs/per_class_metrics_catboost.png)

**圖 10.9：7 種故障狀態之 Precision、Recall 與 F1-Score 橫向對比**

![CatBoost 多類別 OvR ROC 與 PR 曲線](outputs/P3_Unit13_CatBoost_Classification/figs/roc_pr_curves_catboost.png)

**圖 10.10：測試集 One-vs-Rest ROC 曲線（左）與 Precision-Recall 曲線（右）**

**表 10.7：測試集 7 種故障類別完整診斷報表（含 ROC-AUC 與 PR-AUC）**

| 類別編號與名稱 | 測試樣本數 | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0: Normal (正常運行)** | 20,993 | 0.9332 | 0.8255 | 0.8760 | 0.9271 | 0.9580 |
| **C1: Minor Wear (輕微磨損)** | 4,509 | 0.4940 | 0.7257 | 0.5879 | 0.8854 | 0.6925 |
| **C2: Temp Abnormal (溫度異常)** | 1,530 | 0.8894 | **0.9830** | **0.9339** | **0.9994** | **0.9925** |
| **C3: Pressure Fluct (壓力波動)** | 1,191 | 0.8417 | **0.9328** | **0.8849** | **0.9953** | **0.9651** |
| **C4: Leak Warning (洩漏警告)** | 889 | **0.9426** | **0.9606** | **0.9515** | **0.9997** | **0.9920** |
| **C5: Severe Fault (嚴重故障)** | 592 | 0.6637 | 0.7466 | 0.7027 | 0.9948 | **0.6558** |
| **C6: Emergency Stop (緊急停機)** | 296 | 0.3274 | 0.2466 | 0.2813 | **0.9897** | **0.3216** |

**教科書級化工診斷洞見**：
1. **三大物理異常近乎完美檢出**：`Leak Warning`（F1 = **0.9515**，PR-AUC = **0.9920**）、`Temp Abnormal`（F1 = **0.9339**，PR-AUC = **0.9925**）與 `Pressure Fluct`（F1 = **0.8849**，PR-AUC = **0.9651**）具備高度可辨識之流量驟降、入出口過溫與壓差震盪訊號，檢出極為精準。
2. **重度工安事故 100% 零跨區漏報**：檢視混淆矩陣右下角 $2 \times 2$ 區塊，`Severe Fault`（592 筆）與 `Emergency Stop`（296 筆）合計 **888 筆**重度事件中，**沒有任何 1 筆被誤判為正常（C0）或輕中度異常（C1–C4）**（跨區漏報數 = 0！）；雖然 223 筆（75.34%）緊急停機落入嚴重故障，但仍 100% 觸發最高等級重度警報。
3. **為什麼 `Emergency Stop` 的 ROC-AUC 高達 0.9897，PR-AUC 卻停在 0.3216？**：
   - 在這套 30 維感測器設定中，Class 5（592 筆）與 Class 6（296 筆）共享高度重疊的壁溫、振動、噪音與電流異常分佈，因此在其共同重疊區域內的貝葉斯後驗機率上限恰為 $\frac{296}{592 + 296} = \frac{1}{3} \approx 0.3333$ （對應 `Severe Fault` 上限 $\frac{2}{3} \approx 0.6667$ ，而 CatBoost 實測 PR-AUC 分別為 **0.3216** 與 **0.6558**，幾乎貼齊理論極限！）。
   - **工程結論**：在 71：1 極度不平衡監測中**絕不可只看 ROC-AUC**（因海量真陰性會造成 0.990 的虛假樂觀），必須搭配 **PR-AUC** 檢驗；當模型已逼近貝葉斯物理上限時，單靠換演算法無法突破，必須從儀控面增補專屬訊號（如緊急遮斷閥 ESD 行程開關、安全釋壓閥 PSV 狀態或瞬時壓力驟降斜率）。

#### 10.2.4 分類特徵重要性分析

![CatBoost 分類 Top 20 特徵重要性](outputs/P3_Unit13_CatBoost_Classification/figs/feature_importance_classification.png)

**圖 10.11：CatBoost 多類別分類模型 Top 20 特徵重要性 (`PredictionValuesChange`)**

**表 10.8：分類任務 Top 10 關鍵診斷感測特徵**

| 排名 | 特徵名稱 | 重要性 (%) | 對應故障判讀 |
| :---: | :--- | :---: | :--- |
| 1 | `Noise_Level` | **21.75%** | 精準切隔重度事故（Class 5 / 6）與一般運轉的首要聲學訊號 |
| 2 | `Current` | **7.88%** | 馬達與壓縮機過載電流，協助辨識 Class 4–6 |
| 3 | `Temp_Wall` | **7.14%** | 設備壁面過溫異常，精準鎖定重度故障 |
| 4 | `Temp_Diff_Ambient` | **6.53%** | 壁面與環境溫差衍生指標，過濾季節性溫度漂移 |
| 5 | `Days_Since_Maintenance` | **6.47%** | 維護超期天數，顯著關聯高階設備異常（Class 3–6） |
| 6 | `Vibration_Magnitude` | **5.81%** | 三軸總振動幅度，辨識 `Minor Wear` 與重度機械故障 |
| 7 | `Abnormal_Count` | **5.24%** | 累積異常旗標計數，提供跨感測器綜合預警 |
| 8 | `Temp_Inlet` | **4.61%** | 進料溫度突升，直接鎖定 `Temp Abnormal`（Recall 98.3%） |
| 9 | `Flow_Product` | **3.28%** | 產品出口流量驟降，直接鎖定 `Leak Warning`（F1 95.2%） |
| 10 | `Temp_Outlet` | **2.92%** | 出口溫度偏移，輔助確認溫度異常 |

- **類別特徵抗噪表現**：在本案例模擬設定中，`Operator_ID`（0.14%）、`Shift`（0.14%）與 `Equipment_Model`（0.02%）與故障標籤設計為獨立無關雜訊；CatBoost 的 Ordered Target Statistics 成功抑制了高基數 `Operator_ID`（10 類）的虛假分裂，沒有像傳統 Target Encoding 般將其過度記憶為高重要性特徵！

---

### 10.3 兩大化工案例對比與實作產物總覽

**表 10.9：CatBoost 化工雙案例核心成效對照**

| 比較維度 | 案例一：全廠能源消耗預測（回歸） | 案例二：設備多類別故障診斷（分類） |
| :--- | :--- | :--- |
| **數據規模與切分** | 100,000 筆，27 特徵（60/20/20） | 150,000 筆，30 特徵，7 類（60/20/20 分層） |
| **感測器干擾與挑戰** | 5% 缺值 + 10% 突波 + 非線性耦合 | 5% 缺值 + **71：1 極度不平衡** |
| **關鍵 CatBoost 技術** | 原生 `cat_features` + 對稱樹抗突波 | `auto_class_weights='Balanced'` + 原生抗高基數雜訊 |
| **GPU 訓練時間與收斂** | 26.37 秒（1,120 輪早停） | 10.56 秒（409 輪早停） |
| **核心測試集績效** | RMSE = **8.87 kWh**, MAE = **6.96 kWh**, $R^2$ = **0.9891** | Accuracy = **81.95%**, Macro F1 = **0.7455**, 重度 0 跨區漏報 |
| **關鍵特徵與洞察** | `Flow_Cubed` (45.4%)；移去類別特徵誤差暴增 **2.14×** | `Noise_Level` (21.7%)；Balanced 使急停 Recall 增 **14.6×** |

**表 10.10：實作產物檔案總覽**

| 任務 | 輸出目錄 | 產出圖檔 (PNG) | 匯出數據報表 (CSV) | 儲存模型檔 |
| :--- | :--- | :--- | :--- | :--- |
| **回歸案例** | `outputs/P3_Unit13_CatBoost_Regression/` | `energy_consumption_distribution.png`, `categorical_features_analysis.png`, `learning_curve_catboost.png`, `parity_plot_catboost.png`, `residual_analysis_catboost.png`, `feature_importance.png`（共 6 張） | `metrics_summary.csv`, `ablation_comparison.csv`, `residual_stats.csv`, `feature_importance.csv` | `catboost_regression.cbm`, `catboost_regression.json` |
| **分類案例** | `outputs/P3_Unit13_CatBoost_Classification/` | `class_distribution.png`, `confusion_matrix_catboost.png`, `per_class_metrics_catboost.png`, `roc_pr_curves_catboost.png`, `feature_importance_classification.png`（共 5 張） | `classification_metrics.csv`, `weight_strategy_comparison.csv`, `per_class_report.csv`, `feature_importance.csv` | `catboost_classification.cbm`, `catboost_classification.json` |

---

## 11. 總結與常見問題 FAQ

### 11.1 核心要點回顧

1. **演算法三大支柱**：Ordered Target Statistics（阻斷類別特徵目標洩漏）、Ordered Boosting（降低梯度預測偏移）與對稱樹（天然結構正則化＋位元查表極速推理）。
2. **化工雙案例實證**：
   - 在 100K 能耗回歸中，面對 5% 缺值與 10% 突波仍達 $R^2 = \mathbf{0.9891}$ 、RMSE = **8.87 kWh**（`depth=4` 更達 **8.83 kWh**）；移除兩個類別特徵會讓誤差飆升 **2.14 倍**。
   - 在 150K 71：1 故障診斷中，`auto_class_weights='Balanced'` 將緊急停機 Recall 拉升 **14.6 倍**（1.69% → 24.66%），重度事件 888 筆 0 跨區漏報，且精準以 PR-AUC 診斷出 Class 5/6 的物理訊號重疊上限。
3. **實踐黃金守則**：優先直接指定 `cat_features`（勿將整數代碼留作連續特徵）、極度不平衡必檢驗 PR-AUC、固定提供獨立驗證集執行早停，並將 `train_dir` 導向 `outputs/`。

### 11.2 常見問題 FAQ

**Q1：類別欄位若是整數編碼（例如 `Operation_Mode = 1, 2, 3` 或 `Operator_ID = 1..10`），需要放進 `cat_features` 嗎？**  
A：一定要！若未列入 `cat_features`，CatBoost 會誤將操作員編號當成具有大小順序的數值變數切分。

**Q2：為什麼 `depth=4`（僅 16 個葉節點）在 100K 回歸案例中的測試誤差甚至略優於 `depth=6` 與 `depth=8`？**  
A：對稱樹同層共用切分條件，較淺深度具有更強結構正則化，面對 10% 輸入突波與 $\sigma = 8\,\mathrm{kWh}$ 雜訊時更不易擬合雜訊，搭配更多迭代輪數（1,556 輪）即可精準逼近真實物理曲面。

**Q3：為什麼 `auto_class_weights='Balanced'` 會讓整體 Accuracy 從 88.38% 降到 81.95%？這樣算變差嗎？**  
A：絕非變差！未加權模型為了討好佔 70% 的正常類別，幾乎放棄了僅佔 1% 的緊急停機（Recall 僅 1.69%）。平衡加權犧牲少量正常誤報（Recall 82.6%）換取緊急停機召回率 14.6 倍躍升與輕微磨損召回率 +25%，在化工安全上價值遠高於表面 Accuracy。

---

## 12. 課後練習

### 12.1 基礎練習
1. 在 `Unit13_CatBoost_Regression.ipynb` 中比較將 `one_hot_max_size` 設為 `2` 與 `10` 時的測試集 RMSE 與訓練耗時差異。
2. 在分類範例中改用 `auto_class_weights='SqrtBalanced'`，觀察整體 Accuracy、Macro F1 與 `Emergency Stop` Recall 的折衷變化。

### 12.2 進階挑戰
1. 使用 `model.get_feature_importance(data=val_pool, type='LossFunctionChange')` 與預設 `PredictionValuesChange` 比較前 10 大特徵排序是否一致。
2. 嘗試在分類案例的 Class 6（緊急停機）補上一項獨立儀控特徵（如「安全遮斷閥觸發訊號」或「瞬時壓降斜率」），觀察 `Emergency Stop` PR-AUC 如何突破 0.333 貝葉斯瓶頸。
3. 橫向比較本單元 `Unit13_XGBoost`、`Unit13_LightGBM` 與 `Unit13_CatBoost` 在相同 100K 能耗與 150K 故障診斷數據集上的精度、速度與特徵歸因差異。

---

**下一單元**：`Unit13_Stacking`（堆疊整合模型與異質基學習器融合）

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 — CatBoost 模型 (Categorical Boosting)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
