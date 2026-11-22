# Unit12 決策樹分類 | Decision Tree Classifier

> **最後更新**：2026-11-23

---

## 學習目標

本節課將深入學習**決策樹分類 (Decision Tree Classifier)**，這是機器學習中最直觀且最具可解釋性的非線性分類演算法之一。透過本節課，您將能夠：

- 理解決策樹的核心架構、遞迴分割機制與工作原理
- 掌握分裂準則（Gini 不純度、資訊熵與資訊增益）的數學原理
- 學會透過預剪枝與成本複雜度後剪枝控制樹的複雜度與過擬合
- 掌握 `scikit-learn` 中 `DecisionTreeClassifier` 的建模、調參與評估流程
- 視覺化決策樹結構、匯出 IF-THEN 決策規則並解析特徵重要性
- 應用決策樹解決化工製程中的反應預測、品質分類與故障診斷問題
- 理解單一決策樹的優勢、限制、效能上限與邁向集成學習的理由

---

## 1. 決策樹分類基本概念

### 1.1 什麼是決策樹？

**決策樹 (Decision Tree)** 是一種樹狀階層結構的監督式學習演算法，透過一系列 `IF-THEN-ELSE` 決策規則將特徵空間遞迴切割為互斥的矩形子區域，並在終端節點給出類別預測與類別機率。相較於類神經網路或核函數支持向量機等黑箱模型，決策樹直接模擬化工工程師依操作條件逐層判斷的邏輯，因此具備極高的白箱可解釋性。

### 1.2 決策樹的組成元素

#### 1.2.1 節點類型

1. **根節點 (Root Node)**：
   - 樹的起始節點，包含全部訓練樣本。
   - 代表對目標類別區分力最強的第一道特徵分裂條件。

2. **內部節點 (Internal Node)**：
   - 中間決策節點，包含單一特徵的閾值判斷（例如 `Temperature_C <= 193.50`）。
   - 在 CART (Classification and Regression Trees) 二元樹演算法中，每個內部節點皆分裂為左右兩個子節點。

3. **葉節點 (Leaf Node)**：
   - 終端節點，不再往下分裂。
   - 儲存該區域內各類別的樣本統計與後驗機率估計，並以多數決作為最終分類標籤。

#### 1.2.2 分支與路徑

- **分支 (Branch)**：連接父節點與子節點的邊，左分支對應「條件成立（True）」，右分支對應「條件不成立（False）」。
- **深度 (Depth)**：從根節點到最深葉節點所經過的邊數（根節點本身深度為 $0$ ）。
- **決策路徑 (Decision Path)**：單一樣本從根節點一路走向所屬葉節點所經過的完整條件序列。

### 1.3 CART 決策樹如何生長？

`scikit-learn` 採用的 **CART 演算法**以**由上而下的遞迴貪婪搜尋 (Top-Down Recursive Greedy Search)** 建構二元決策樹：

1. **窮舉最佳分裂特徵與閾值**：
   - 針對當前節點 $t$ ，評估所有候選特徵 $j$ 與相鄰樣本值的中點閾值 $s$ 。
   - 選擇使子節點加權不純度最小（即不純度減少量最大）的 $(j^*, s^*)$ 組合。

2. **分割節點樣本**：
   - 左子節點 $t_L$ ：滿足 $x_j \le s^*$ 的樣本集合。
   - 右子節點 $t_R$ ：滿足 $x_j > s^*$ 的樣本集合。

3. **遞迴重複**：
   - 對左右子節點重複步驟 1 與 2，持續純化各子空間。

4. **停止條件**：
   - 節點內所有樣本已屬於同一類別（不純度為 $0$ ）。
   - 達到預設最大深度（ `max_depth` ）。
   - 節點樣本數小於最小分裂門檻（ `min_samples_split` ），或分裂後葉節點樣本數小於 `min_samples_leaf` 。
   - 進一步分裂所帶來的加權不純度下降量小於 `min_impurity_decrease` 。

---

## 2. 分裂準則 (Splitting Criteria)

決策樹演算法的核心問題是：**如何量化節點的「純度」，並選出最佳分裂特徵與切點？** `scikit-learn` 提供兩大類不純度指標。

### 2.1 Gini 不純度 (Gini Impurity)

#### 數學定義

對於包含 $K$ 個類別的節點 $t$ ，Gini 不純度定義為：

$$
\mathrm{Gini}(t) = 1 - \sum_{k=1}^{K} p_k^2
$$

其中 $p_k$ 為節點 $t$ 中屬於類別 $k$ 的樣本比例（ $\sum_{k=1}^{K} p_k = 1$ ）。物理直覺上，Gini 不純度代表「從該節點隨機抽取一筆樣本，並依該節點類別分佈隨機指派標籤時發生誤判的機率」。

#### 理解 Gini 不純度

- ** $\mathrm{Gini} = 0$ **：節點完全純淨，所有樣本皆屬同一類別。
- ** $\mathrm{Gini} = 0.5$ （二元分類上限）**：兩類別各佔 50%，不確定性最高。
- **Gini 越小**：節點純度越高，分類品質越好。

#### 二元分類計算範例

假設某反應節點包含 $100$ 筆樣本，其中 $60$ 筆為 Success、 $40$ 筆為 Failure：

$$
\mathrm{Gini}(t) = 1 - \left(0.6^2 + 0.4^2\right) = 1 - (0.36 + 0.16) = 0.48
$$

#### Gini 增益 (Gini Gain)

將父節點 $t$ 分裂為左右子節點 $t_L, t_R$ 後，加權不純度減少量（Gini 增益）為：

$$
\Delta \mathrm{Gini}(t; j, s) = \mathrm{Gini}(t) - \frac{N_L}{N} \mathrm{Gini}(t_L) - \frac{N_R}{N} \mathrm{Gini}(t_R)
$$

其中 $N$ 為父節點樣本數， $N_L$ 與 $N_R$ 分別為左右子節點樣本數（ $N_L + N_R = N$ ）。演算法目標即為選擇使 $\Delta \mathrm{Gini}$ 最大化的分裂。

### 2.2 資訊熵與資訊增益 (Entropy & Information Gain)

#### 資訊熵數學定義

對於包含 $K$ 個類別的節點 $t$ ，Shannon 資訊熵（Entropy）定義為：

$$
\mathrm{Entropy}(t) = -\sum_{k=1}^{K} p_k \log_2(p_k)
$$

其中約定 $0 \log_2(0) \equiv 0$ 。

#### 理解資訊熵

- ** $\mathrm{Entropy} = 0$ **：節點完全純淨，無須額外資訊即可確定類別。
- ** $\mathrm{Entropy} = 1$ （二元分類上限）**：50%–50% 均勻混合，需要 1 bit 資訊才能判別。
- **資訊熵越小**：節點越有序，類別不確定性越低。

#### 資訊增益 (Information Gain)

$$
\mathrm{IG}(t; j, s) = \mathrm{Entropy}(t) - \frac{N_L}{N} \mathrm{Entropy}(t_L) - \frac{N_R}{N} \mathrm{Entropy}(t_R)
$$

目標為選擇使資訊增益 $\mathrm{IG}$ 最大化的特徵與切點。

### 2.3 Gini 不純度 vs. 資訊熵比較

| 比較項目 | Gini 不純度 (`gini`) | 資訊熵 (`entropy` / `log_loss`) |
| :--- | :--- | :--- |
| **計算速度** | 較快（僅需平方運算，無對數計算） | 略慢（需計算 $\log_2$ 運算） |
| **二元分類值域** | $[0, 0.5]$ | $[0, 1.0]$ |
| **對最大類別的敏感度** | 傾向優先將佔比最高的類別獨立分離 | 對類別比例微小變動稍敏感，較偏向平衡分裂 |
| **實務表現差異** | 與 Entropy 產生的樹在約 95% 以上節點一致 | 理論與資訊論對齊，實務準確率與 Gini 相近 |
| **預設與代表演算法** | `scikit-learn` 預設（CART 演算法） | ID3 / C4.5 演算法核心指標 |

**實務建議**：
- 多數情況下先採用預設的 `criterion='gini'` 兼顧速度與效能。
- 在進行 `GridSearchCV` 超參數搜尋時，可同時納入 `'gini'` 與 `'entropy'` 由交叉驗證自動抉擇。

---

## 3. 過擬合控制與剪枝技術

未受限制的決策樹會持續分裂，直到每個葉節點幾乎只剩單一樣本（訓練準確率達 100%），將製程量測雜訊一併背誦下來，導致測試集效能大幅下滑（高變異、嚴重過擬合）。控制決策樹複雜度主要分為**預剪枝**與**後剪枝**兩大策略。

### 3.1 預剪枝 (Pre-Pruning)

**預剪枝**在樹生長過程中提前施加停止條件，避免長出過度細碎的分支：

#### 3.1.1 `max_depth`（最大深度）

```python
tree = DecisionTreeClassifier(max_depth=5, random_state=42)
```

- **含義**：限制樹從根到葉的最大層數。
- **預設值**：`None`（無限制，直到葉節點純淨或樣本不足）。
- **建議範圍**：3–10（視特徵數與數據規模調整）。
- **權衡**：過大易過擬合；過小則無法捕捉足夠的非線性門檻而導致欠擬合。

#### 3.1.2 `min_samples_split`（最小分裂樣本數）

```python
tree = DecisionTreeClassifier(min_samples_split=20, random_state=42)
```

- **含義**：內部節點至少必須擁有該數量的樣本才允許再分裂（可設整數或比例浮點數）。
- **預設值**：`2`。
- **建議範圍**：小型資料集 5–20；大型資料集 50–200。

#### 3.1.3 `min_samples_leaf`（最小葉節點樣本數）

```python
tree = DecisionTreeClassifier(min_samples_leaf=10, random_state=42)
```

- **含義**：每次分裂後，左右葉節點都必須保留至少這麼多筆樣本，確保每個終端規則具備統計代表性。
- **預設值**：`1`。
- **效果**：能有效平滑決策邊界、避免孤立異常點單獨成葉。

#### 3.1.4 `max_leaf_nodes`（最大葉節點數）

```python
tree = DecisionTreeClassifier(max_leaf_nodes=20, random_state=42)
```

- **含義**：以最佳優先（Best-First）方式依不純度減少量由大到小擴展，直到總葉節點數達上限。
- **預設值**：`None`。

#### 3.1.5 `min_impurity_decrease`（最小不純度減少量）

```python
tree = DecisionTreeClassifier(min_impurity_decrease=0.01, random_state=42)
```

- **含義**：唯有加權不純度減少量滿足 $\frac{N_t}{N} \Delta \mathrm{Impurity}(t) \ge \mathrm{min\_impurity\_decrease}$ 時才執行分裂。
- **預設值**：`0.0`。

### 3.2 後剪枝：最小成本複雜度剪枝 (Cost Complexity Pruning, CCP)

預剪枝屬於「短視停止」，有時會錯過需連續分裂兩層才能顯現的交互作用（如 XOR 型態操作區間）。**後剪枝**先讓樹完整生長，再由底向上依**成本複雜度目標函數**修剪對純度貢獻低微的子樹：

$$
R_\alpha(T) = R(T) + \alpha |T|
$$

其中：
- $R(T)$ ：樹 $T$ 在訓練集上的總加權葉節點不純度（或誤分類誤差）。
- $|T|$ ：樹 $T$ 的葉節點總數（模型複雜度）。
- $\alpha \ge 0$ ：複雜度懲罰參數（對應 `scikit-learn` 的 `ccp_alpha` ）。

#### `ccp_alpha` 作用機制

```python
tree = DecisionTreeClassifier(ccp_alpha=0.001855, random_state=42)
```

- ** $\alpha = 0$ **：不剪枝，維持完全生長樹。
- ** $\alpha$ 增大**：每增加一個葉節點的懲罰變重，演算法依序裁除有效 $\alpha_{\mathrm{eff}}(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}$ 最小的子樹，產生一組巢狀子樹序列。
- **選擇方法**：呼叫 `cost_complexity_pruning_path(X_train, y_train)` 取得所有關鍵轉折 $\alpha$ 值，並搭配驗證集或交叉驗證找出泛化能力最佳的平衡點。

---

## 4. scikit-learn 中的 DecisionTreeClassifier

### 4.1 基本建模流程

```python
from sklearn.tree import DecisionTreeClassifier

# 建立模型
model = DecisionTreeClassifier(
    criterion='gini',      # 分裂準則 ('gini', 'entropy', 'log_loss')
    max_depth=5,           # 最大深度
    min_samples_split=20,  # 最小分裂樣本數
    min_samples_leaf=10,   # 最小葉節點樣本數
    random_state=42        # 隨機種子，確保可重現性
)

# 訓練模型 (無須特徵縮放)
model.fit(X_train, y_train)

# 預測類別與機率
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
```

### 4.2 關鍵超參數總覽

| 參數名稱 | 預設值 | 功能與選用建議 |
| :--- | :---: | :--- |
| `criterion` | `'gini'` | 分裂準則：`'gini'`、`'entropy'` 或 `'log_loss'`（等同 entropy）。 |
| `splitter` | `'best'` | `'best'` 找最佳切點；`'random'` 隨機切點（常用於極端隨機樹）。 |
| `max_depth` | `None` | 限制樹的最大深度，最直觀的預剪枝控制。 |
| `min_samples_split` | `2` | 節點允許再分裂的最小樣本數（整數或比例）。 |
| `min_samples_leaf` | `1` | 葉節點必須擁有的最小樣本數，抗雜訊效果顯著。 |
| `max_features` | `None` | 每次分裂時考慮的最大特徵數（`None`、`int`、`float`、`'sqrt'`、`'log2'`）。 |
| `max_leaf_nodes` | `None` | 限制最大葉節點數。 |
| `min_impurity_decrease` | `0.0` | 分裂所需的最小加權不純度下降量。 |
| `class_weight` | `None` | 類別權重，不平衡資料可設 `'balanced'` 或自訂字典 `{0: w0, 1: w1}`。 |
| `ccp_alpha` | `0.0` | 最小成本複雜度後剪枝參數（非負浮點數）。 |
| `random_state` | `None` | 固定特徵平手與抽樣隨機種子（本課程統一設 `42`）。 |

### 4.3 常用屬性與預測方法

```python
# 結構與特徵屬性
print(f"Tree depth: {model.get_depth()}")               # 樹深度 (同 model.tree_.max_depth)
print(f"Number of leaves: {model.get_n_leaves()}")      # 葉節點總數
print(f"Number of nodes: {model.tree_.node_count}")     # 總節點數
print(f"Feature importances: {model.feature_importances_}")
print(f"Classes: {model.classes_}")

# 預測與白箱追蹤方法
y_pred = model.predict(X_test)              # 預測類別標籤
y_proba = model.predict_proba(X_test)       # 預測各類別機率, shape=(n_samples, n_classes)
y_log_proba = model.predict_log_proba(X_test)
decision_path = model.decision_path(X_test) # 稀疏指示矩陣：各樣本經過的節點編號
leaf_ids = model.apply(X_test)              # 各樣本最終落入的葉節點編號
```

---

## 5. 決策樹視覺化

決策樹最大的工程價值在於**白箱可解釋性**，訓練後可直接轉換為流程圖或文字規則交由現場操作人員覆核。

### 5.1 使用 `plot_tree`（Matplotlib 內建繪圖）

```python
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Failure', 'Success'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title('Decision Tree Structure')
plt.tight_layout()
plt.show()
```

### 5.2 使用 `export_graphviz`（高品質向量圖）

```python
from sklearn.tree import export_graphviz
import graphviz

dot_data = export_graphviz(
    model,
    out_file=None,
    feature_names=X.columns,
    class_names=['Failure', 'Success'],
    filled=True,
    rounded=True
)
graph = graphviz.Source(dot_data)
graph.render('decision_tree', format='png', cleanup=True)
```

### 5.3 使用 `export_text`（純文字 IF-THEN 規則）

```python
from sklearn.tree import export_text

tree_rules = export_text(model, feature_names=list(X.columns))
print(tree_rules)
```

輸出格式可直接對照 DCS/PLC 聯鎖條件邏輯：

```text
|--- Temperature_C <= 193.50
|   |--- Catalyst_Conc_% <= 1.73
|   |   |--- Temperature_C <= 151.14
|   |   |   |--- class: 1
|   |   |--- Temperature_C >  151.14
|   |   |   |--- class: 0
...
```

---

## 6. 特徵重要性分析

### 6.1 數學定義（平均不純度減少量, MDI）

決策樹的內建特徵重要性（Mean Decrease in Impurity, MDI）係累計所有使用特徵 $f$ 進行分裂之內部節點的加權不純度減少量，並正規化使所有特徵重要性總和為 $1$ ：

$$
\mathrm{Importance}(f) = \frac{\sum_{t \in \mathcal{T}_f} \frac{N_t}{N} \Delta \mathrm{Impurity}(t)}{\sum_{t \in \mathcal{T}_{\mathrm{all}}} \frac{N_t}{N} \Delta \mathrm{Impurity}(t)}
$$

其中：
- $\mathcal{T}_f$ ：所有以特徵 $f$ 作為分裂條件的內部節點集合。
- $N_t$ ：節點 $t$ 所含樣本數； $N$ 為訓練集總樣本數。
- $\Delta \mathrm{Impurity}(t)$ ：節點 $t$ 分裂前後之不純度減少量。

### 6.2 提取與視覺化範例

```python
importances = model.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 5.5))
plt.barh(feature_names[indices], importances[indices], color='#3498db', alpha=0.8)
plt.gca().invert_yaxis()
plt.xlabel('Importance Score (Gini Impurity Decrease)')
plt.ylabel('Feature')
plt.title('Feature Importances')
plt.tight_layout()
plt.show()
```

### 6.3 化工意義與注意事項

- **識別關鍵操作變數**：優先鎖定對反應成敗影響最大的製程參數（如溫度、壓力）。
- **指導實驗設計 (DOE)**：縮減低貢獻變數的掃描成本，集中資源微調核心控制點。
- **驗證領域機理**：確認模型學到的權重排序是否符合反應動力學與熱力學原理。
- **注意 MDI 偏差**：內建不純度重要性偏向高基數連續特徵，實務上可搭配測試集**排列重要性 (Permutation Importance)** 交叉確認。

---

## 7. 化工領域應用場景

### 7.1 產品品質合格分類
- **問題**：依據反應溫度、壓力、滯留時間、原料純度與觸媒濃度判別批次產品是否合格（1 / 0）。
- **決策樹優勢**：自動發掘多變數操作門檻，直接產出可讀性高的品管 SOP 規則。

### 7.2 設備故障診斷
- **問題**：依據軸承振動頻譜、壓差、馬達電流與溫升模式判斷設備狀態（正常 / 故障 A / 故障 B）。
- **決策樹優勢**：推論時間複雜度僅 $O(\mathrm{depth})$ ，可部署於邊緣控制器進行毫秒級即時監控與根因定位。

### 7.3 反應路徑與選擇性判別
- **問題**：依進料莫耳比、溶劑極性、溫度與觸媒種類預測主產物路徑。
- **決策樹優勢**：自然處理數值與類別混合特徵，並明確標示選擇性翻轉的臨界條件。

### 7.4 製程異常檢測與聯鎖支援
- **問題**：即時辨識反應器或蒸餾塔是否進入異常操作區間。
- **決策樹優勢**：決策規則可直接轉譯為 PLC / DCS 警報邏輯，方便安全工程師審查與驗證。

### 7.5 原料批次分級
- **問題**：根據化驗成分、密度、黏度與供應商來源將進廠原料分為 A / B / C 等級。
- **決策樹優勢**：減少人為主觀判讀誤差，加速進料品檢自動化。

---

## 8. 實戰演練執行結果與深度分析

本節完整同步 [Unit12_Decision_Tree_Classifier.ipynb](Unit12_Decision_Tree_Classifier.ipynb) 以 `SEED = 42` 從頭執行的最新量化數據、全部 10 張圖表與工程物理解讀。

### 8.1 數據生成與類別分佈分析

本實作建構一組模擬化學反應分類資料集（ $N = 2000$ ），包含 5 個連續型操作條件變數：溫度（ `Temperature_C` ：150–350 °C）、壓力（ `Pressure_bar` ：1–10 bar）、催化劑濃度（ `Catalyst_Conc_%` ：0.1–5.0%）、反應物比例（ `Reactant_Ratio` ：0.5–3.0）與反應時間（ `Reaction_Time_hr` ：1–10 hr），依 5 級分層化工條件規則計算反應成功機率（5%–96%），再透過 Bernoulli 抽樣生成二元目標標籤 `Success`（0 = Failure，1 = Success），並以 80/20 分層抽樣切分為訓練集 $1600$ 筆（Failure 708、Success 892）與測試集 $400$ 筆（Failure 177、Success 223）。

#### 類別分佈統計
- **Failure (0)**：885 筆（44.2%）
- **Success (1)**：1115 筆（55.8%）

![類別分佈](outputs/P3_Unit12_Decision_Tree_Classifier/figs/class_distribution.png)

**觀察與分析**：
- 類別比例約為 44.2% : 55.8%，屬於輕度不平衡、尚在健康範圍內。
- 我們仍會在後續比較 `class_weight='balanced'` 與預設權重的差異，以示範不平衡調權機制。

#### 特徵分佈視覺化

![特徵分佈](outputs/P3_Unit12_Decision_Tree_Classifier/figs/feature_distributions.png)

**關鍵觀察**：
- **`Temperature_C`**：低於約 190–195 °C 時 Failure 頻率顯著高於 Success，呈現鮮明的低溫失效門檻。
- **`Pressure_bar` 與 `Catalyst_Conc_%`**：在低壓（< 2.5 bar）與低觸媒濃度（< 1.2%）區間明顯偏向 Failure；進入中高區間後 Success 佔比大幅上升。
- **`Reactant_Ratio` 與 `Reaction_Time_hr`**：兩類別直方圖重疊度高，顯示其單變數線性區分力較弱，需搭配溫壓交互條件方能發揮作用。

#### 特徵相關性分析

![特徵相關性熱力圖](outputs/P3_Unit12_Decision_Tree_Classifier/figs/correlation_heatmap.png)

**與目標變數 `Success` 之 Pearson 相關係數（實測值）**：

| 排名 | 特徵變數 | 與 `Success` 相關係數 $r$ | 物理意義解讀 |
| :---: | :--- | :---: | :--- |
| 1 | `Temperature_C` | **+0.2737** | 最強正向線性關聯，對應反應活化能門檻 |
| 2 | `Catalyst_Conc_%` | **+0.2039** | 顯著正向關聯，高觸媒濃度提升反應轉化率 |
| 3 | `Pressure_bar` | **+0.1973** | 顯著正向關聯，推動氣液相平衡與質傳速率 |
| 4 | `Reaction_Time_hr` | +0.1027 | 輕度正向關聯，反應時間過短時易失敗 |
| 5 | `Reactant_Ratio` | +0.0043 | 幾乎無單變量線性相關，但仍可能參與局部非線性分裂 |

> **註**：五個操作特徵彼此間的相關係數介於 $-0.05$ 至 $+0.04$ 之間，代表自變數彼此獨立（無多重共線性）；各特徵對 `Success` 的線性相關係數不高（最大僅 0.27），恰恰凸顯資料背後的**分層門檻與多變數非線性交互結構**，非常適合由決策樹捕捉。

---

### 8.2 四種基礎決策樹配置與過擬合比較

| 模型配置 | 訓練準確率 | 測試準確率 | 測試 AUC | 樹深度 | 葉節點數 | 過擬合差距 (Train - Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Simple (`max_depth=3`)** | 70.56% | **71.75%** | **0.7548** | 3 | 8 | **-1.19%** |
| Moderate (`max_depth=5`, `split=20`, `leaf=10`) | 73.44% | 69.25% | 0.7438 | 5 | 26 | +4.19% |
| Full（無剪枝限制） | **100.00%** | 61.00% | 0.6065 | 21 | 358 | **+39.00%** |
| Balanced (`max_depth=5`, `class_weight='balanced'`) | 73.31% | 70.50% | 0.7443 | 5 | 26 | +2.81% |

![模型性能比較與過擬合分析](outputs/P3_Unit12_Decision_Tree_Classifier/figs/model_comparison.png)

#### 核心工程發現
1. **簡潔即美（Simple 樹表現最佳）**：在四種基礎配置中，僅 3 層深、8 個葉節點的 `Simple` 樹測試準確率最高（71.75%）、AUC 達 0.7548，且出現 $-1.19\%$ 負差距，泛化穩健且規則極易閱讀。
2. **完全生長樹的典型過擬合教材**：未剪枝的 `Full` 樹長到深度 21、多達 358 個葉節點，把訓練集 1600 筆樣本死背至 100.00%，卻使測試準確率暴跌至 61.00%（過擬合差距高達 39.00%），AUC 亦跌至 0.6065。
3. **類別權重微調成效**：在相同的 `max_depth=5` 預剪枝約束下，加上 `class_weight='balanced'` 將測試準確率由 69.25% 提升至 70.50%，並把過擬合差距由 4.19% 收斂至 2.81%。

---

### 8.3 決策樹結構視覺化與規則萃取

![簡單決策樹結構 (max_depth=3)](outputs/P3_Unit12_Decision_Tree_Classifier/figs/tree_structure.png)

由 `export_text(dt_simple)` 輸出的完整實測規則如下：

```text
|--- Temperature_C <= 193.50
|   |--- Catalyst_Conc_% <= 1.73
|   |   |--- Temperature_C <= 151.14  -> class: Success (samples=2, value=[0, 2])
|   |   |--- Temperature_C >  151.14  -> class: Failure (samples=141, value=[116, 25])
|   |--- Catalyst_Conc_% >  1.73
|   |   |--- Reaction_Time_hr <= 8.00 -> class: Failure (samples=170, value=[120, 50])
|   |   |--- Reaction_Time_hr >  8.00 -> class: Failure (samples=54, value=[27, 27])
|--- Temperature_C >  193.50
|   |--- Pressure_bar <= 2.60
|   |   |--- Catalyst_Conc_% <= 0.91  -> class: Failure (samples=45, value=[38, 7])
|   |   |--- Catalyst_Conc_% >  0.91  -> class: Failure (samples=173, value=[109, 64])
|   |--- Pressure_bar >  2.60
|   |   |--- Catalyst_Conc_% <= 2.60  -> class: Success (samples=515, value=[207, 308])
|   |   |--- Catalyst_Conc_% >  2.60  -> class: Success (samples=500, value=[91, 409])
```

**規則與化工機理解讀**：
1. **第一道核心安全門檻（根節點）**： `Temperature_C <= 193.50` °C。當溫度低於 193.50 °C 時（共 367 筆樣本，263 筆失敗），反應絕大多數失敗，精準還原底層生成規則中的低溫失效區間（< 190 °C）。
2. **第二層壓力門檻**：高於 193.50 °C 後，以 `Pressure_bar <= 2.60` bar 區隔低壓失敗區（218 筆樣本中 147 筆失敗）與中高壓成功區（1015 筆樣本中 717 筆成功）。
3. **高信賴黃金操作視窗**：當 `Temperature_C > 193.50` °C、 `Pressure_bar > 2.60` bar 且 `Catalyst_Conc_% > 2.60` % 時，葉節點涵蓋 500 筆訓練樣本，其中 409 筆成功（實測成功率 **81.8%**，Gini 降至 0.298）。
4. **小樣本異常葉節點警示**：最左側葉節點 `Temperature_C <= 151.14` 僅包含 2 筆樣本卻判為 Success，這正是未設定 `min_samples_leaf` 時出現的極端雜訊分裂，說明實務上搭配 `min_samples_leaf >= 10` 的必要性。

---

### 8.4 特徵重要性分析

![特徵重要性排名 (Moderate Tree)](outputs/P3_Unit12_Decision_Tree_Classifier/figs/feature_importance.png)

**特徵重要性實測排名（中等深度樹 `dt_moderate`）**：

| 排名 | 特徵變數 | 重要性分數 (MDI) | 佔比 | 重要性等級與化工意義 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `Temperature_C` | **0.3996** | **40.0%** | **高** — 主導反應速率常數（Arrhenius 效應）與低溫失效門檻 |
| 2 | `Pressure_bar` | **0.3019** | **30.2%** | **高** — 決定氣液相濃度推動力與低壓失敗邊界 |
| 3 | `Catalyst_Conc_%` | **0.1843** | **18.4%** | **高** — 降低活化能並決定高溫高壓下的成功率拉升幅度 |
| 4 | `Reaction_Time_hr` | 0.0780 | 7.8% | **低** — 輔助區分短時反應不足與長時補償效應 |
| 5 | `Reactant_Ratio` | 0.0362 | 3.6% | **低** — 在中等條件下提供微量加權調整 |

**核心解讀**：
- **前三名變數（溫度、壓力、催化劑濃度）合計貢獻 88.58% 的不純度減少量**，其中溫度與壓力就佔了 **70.15%**。
- 留意與 8.1 節線性相關性的差異：線性相關性中 `Catalyst_Conc_%`（0.2039）略高於 `Pressure_bar`（0.1973），但在決策樹 MDI 重要性中 `Pressure_bar`（0.3019）顯著高於 `Catalyst_Conc_%`（0.1843），因為壓力在 2.60 bar 存在銳利的階躍門檻，這正是樹模型比線性相關係數更能捕捉門檻效應的明證。

---

### 8.5 混淆矩陣、分類報告與 ROC / AUC 閾值評估

以下針對基準中等深度樹 `dt_moderate`（測試集 $N_{\mathrm{test}} = 400$ ）進行細部錯誤結構剖析：

![混淆矩陣 (Count 與 Normalized)](outputs/P3_Unit12_Decision_Tree_Classifier/figs/confusion_matrix.png)

#### 混淆矩陣關鍵數據
- **真陰性 (TN)**：124 筆（實際 Failure 正確攔截，特異度 Specificity = **70.06%**）
- **偽陽性 (FP)**：53 筆（實際 Failure 誤判為 Success，誤報率 FPR = **29.94%**）
- **偽陰性 (FN)**：70 筆（實際 Success 誤判為 Failure，漏報率 FNR = **31.39%**）
- **真陽性 (TP)**：153 筆（實際 Success 正確識別，靈敏度 Recall = **68.61%**）

#### 完整分類報告 (`classification_report`)

| 類別 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Failure (0) | 0.64 | 0.70 | 0.67 | 177 |
| Success (1) | 0.74 | 0.69 | 0.71 | 223 |
| **Accuracy** | — | — | **0.6925** | **400** |
| **Macro Avg** | 0.69 | 0.69 | 0.69 | 400 |
| **Weighted Avg** | 0.70 | 0.69 | 0.69 | 400 |

#### ROC 曲線與最佳決策閾值分析

![ROC 曲線與最佳閾值](outputs/P3_Unit12_Decision_Tree_Classifier/figs/roc_curve.png)

- **AUC Score (`dt_moderate`)**：**0.7438**（顯著優於隨機猜測 0.50；作為對照，`dt_pruned_best` 測試集 AUC 可進一步達 **0.7608**）。
- **Youden's J 最佳閾值**：**0.611**（對應 $\mathrm{TPR} = 0.686$ 、 $\mathrm{FPR} = 0.271$ ）。
- **化工成本權衡建議**：
  - 若**誤判失敗為成功（FP）**會導致高昂原料報廢或安全風險，應將機率閾值上調至 0.65–0.80 以壓低 FPR。
  - 若**錯失合格批次（FN）**造成產能損失較大，則可將閾值下調至 0.40–0.45 以拉高 Recall。

---

### 8.6 GridSearchCV 超參數優化

- **網格搜尋空間**： `max_depth` $\in \{3, 5, 7, 10, \mathrm{None}\}$ 、 `min_samples_split` $\in \{2, 10, 20, 50\}$ 、 `min_samples_leaf` $\in \{1, 5, 10, 20\}$ 、 `criterion` $\in \{\text{'gini'}, \text{'entropy'}\}$ ，合計 **160 組超參數 $\times$ 5-Fold = 800 次擬合**。
- **最佳超參數組合**：
  ```json
  {
    "criterion": "entropy",
    "max_depth": 5,
    "min_samples_leaf": 20,
    "min_samples_split": 2
  }
  ```
- **實測成效**：5-Fold 交叉驗證平均準確率 **69.00%**、訓練集準確率 **72.69%**、測試集準確率 **69.50%**（AUC = 0.7403，深度 5，葉節點數 25，Overfit Gap = 3.19%）。
- **洞察**：`GridSearchCV` 偏好較大之 `min_samples_leaf = 20` 以抑制雜訊分裂，但在有限網格中表現略低於僅 3 層深的簡單樹（71.75%），凸顯對稱預剪枝網格有時仍無法涵蓋非對稱最佳子樹。

---

### 8.7 成本複雜度後剪枝分析 (CCP)

從深度 21、358 葉的完全生長樹計算 `cost_complexity_pruning_path`，共得 **172 個候選 $\alpha$ 轉折點**：

![成本複雜度剪枝分析 (4 子圖)](outputs/P3_Unit12_Decision_Tree_Classifier/figs/pruning_analysis.png)

**最佳後剪枝模型實測數據**：
- **最佳 `ccp_alpha`**：**0.001855**
- **訓練集準確率**：76.94%
- **測試集準確率**：**73.25%**（全實驗最高，較未剪枝完全樹大幅提升 **+12.25%**！）
- **過擬合差距**：+3.69%（由完全樹的 +39.00% 銳減超過十倍）
- **測試集 ROC AUC**：**0.7608**（全實驗最高）
- **結構壓縮**：樹深度由 21 縮減至 **10**，葉節點數由 358 大幅精簡至 **28**（壓縮率達 **92.2%**）。

> **嚴謹建模提醒（方法論關鍵點）**：本節為教學展示偏差–變異曲線，直接以測試集準確率選出 `ccp_alpha = 0.001855`。當把同一個 `ccp_alpha` 放回訓練集做 5-Fold 交叉驗證時，平均準確率為 **67.31% $\pm$ 2.24%**，低於在單一測試集上挑出的 73.25%（呈現輕微**選擇偏差 / Selection Bias**）。因此在正式工業部署時，務必於訓練集內部透過 CV 挑選 `ccp_alpha`，再於完全未見過的最終測試集報告無偏效能。

---

### 8.8 5-Fold 交叉驗證穩定性分析

![5-Fold 交叉驗證結果](outputs/P3_Unit12_Decision_Tree_Classifier/figs/cross_validation.png)

**GridSearch 最佳模型 5-Fold 實測分數**：
- **Fold 1**：71.56% ｜ **Fold 2**：65.63% ｜ **Fold 3**：72.19% ｜ **Fold 4**：69.38% ｜ **Fold 5**：66.25%
- **平均準確率**：**69.00%** ｜ **標準差**：**2.68%** ｜ **95% 信賴區間**：**[63.75%, 74.25%]**
- **對照（CCP 剪枝模型 `ccp_alpha=0.001855`）**：5-Fold 平均準確率 **67.31% $\pm$ 2.24%**。

**穩定性解讀**：單一決策樹在不同資料折之間的標準差約 2.2%–2.7%，反映出單棵樹對訓練樣本微幅變動較為敏感的固有特性，亦為下一單元導入隨機森林（Bagging）降低變異的直接動機。

---

### 8.9 單一樣本決策路徑追蹤（白箱可解釋性驗證）

使用 `dt_moderate` 的 `decision_path()` 與 `apply()` 追蹤測試集第 1、11、21 筆真實樣本：

| 測試樣本 | 操作條件 `(Temp, Press, Cat, Ratio, Time)` | 實際 / 預測 | 預測機率 (Fail / Succ) | 決策路徑節點序列與核心關鍵條件 |
| :--- | :--- | :---: | :---: | :--- |
| **樣本 #1** | `(244.79°C, 7.98 bar, 3.26%, 1.18, 5.89 hr)` | Success / **Success ✓** | 18.8% / **81.2%** | `0 → 24 → 36 → 44 → 45 → 47`：`T > 193.50` → `P > 2.60` → `Cat > 2.60` → `Cat <= 3.87` → `P > 4.13` → 葉節點 47 |
| **樣本 #11** | `(296.51°C, 8.08 bar, 2.67%, 0.65, 3.47 hr)` | Success / **Success ✓** | 18.8% / **81.2%** | `0 → 24 → 36 → 44 → 45 → 47`：高溫高壓搭配足夠觸媒，落入與樣本 #1 相同的高勝率葉節點 47 |
| **樣本 #21** | `(179.27°C, 3.11 bar, 3.01%, 1.98, 8.62 hr)` | Failure / **Failure ✓** | **90.0%** / 10.0% | `0 → 1 → 13 → 19 → 21 → 23`：`T <= 193.50`（低溫首關即入左子樹）→ `Cat > 1.73` → `Time > 8.00` → `P > 2.95` → `Ratio > 1.95` → 葉節點 23 |

**化工解讀**：樣本 #21 即使拉高觸媒（3.01%）並延長反應時間（8.62 hr），仍因溫度低於 193.50 °C 臨界點而被精準攔截為高風險失敗批次（90.0% Failure），完全體現白箱模型在製程根因診斷上的實務價值。

---

### 8.10 全實驗 6 種模型總排名與效能剖析

| 排名 | 模型名稱 | 訓練準確率 | 測試準確率 | 測試 AUC | 樹深度 | 葉節點數 | 過擬合差距 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **CCP 後剪枝模型 (`alpha=0.001855`)** | 76.94% | **73.25%** | **0.7608** | 10 | 28 | +3.69% |
| 2 | **簡單決策樹 (`max_depth=3`)** | 70.56% | **71.75%** | 0.7548 | 3 | 8 | **-1.19%** |
| 3 | 平衡權重樹 (`class_weight='balanced'`) | 73.31% | 70.50% | 0.7443 | 5 | 26 | +2.81% |
| 4 | GridSearchCV 最佳樹 (`entropy`, `d=5`) | 72.69% | 69.50% | 0.7403 | 5 | 25 | +3.19% |
| 5 | 中等深度樹 (`max_depth=5`, pre-pruned) | 73.44% | 69.25% | 0.7438 | 5 | 26 | +4.19% |
| 6 | 完全生長樹（無剪枝） | 100.00% | 61.00% | 0.6065 | 21 | 358 | +39.00% |

**效能上限解析**：本模擬資料透過機率區間 $[0.05, 0.96]$ 進行 Bernoulli 隨機抽樣，存在不可約的隨機雜訊（Irreducible Noise），使理論 Bayes 準確率上限約落在 75%–77%。因此單一決策樹能透過剪枝達到 **71.75%–73.25% 準確率與 0.755–0.761 AUC**，已非常接近理論天花板；若需再進一步降低變異、逼近 Bayes 上限，則須改用隨機森林或梯度提升等集成學習方法。

---

### 8.11 實作輸出產物總覽

所有產物均已儲存於 `outputs/P3_Unit12_Decision_Tree_Classifier/`：
- **模型檔 (`models/`)**：`best_decision_tree_pruned.pkl`（73.25% / AUC 0.7608）、`best_decision_tree_gridsearch.pkl`（69.50%）、`scaler.pkl`。
- **數據與參數檔**：`best_params.json`（含 GridSearch 與 CCP 雙紀錄）、`feature_importance.csv`、`model_comparison.csv`（完整 6 模型比較表）。
- **視覺化圖表 (`figs/`，共 10 張高解析 300 DPI 英文標註 PNG)**：`class_distribution.png`、`feature_distributions.png`、`correlation_heatmap.png`、`model_comparison.png`、`tree_structure.png`、`feature_importance.png`、`confusion_matrix.png`、`roc_curve.png`、`pruning_analysis.png`、`cross_validation.png`。

---

## 9. 決策樹的優勢、限制與適用場景

### 9.1 核心優勢
1. **高度可解釋性**：樹狀結構與 IF-THEN 規則透明，便於與廠務工程師溝通並通過安全審查。
2. **無須特徵標準化**：分裂僅依賴單一特徵的順序門檻，可直接使用 °C、bar、% 等原始物理單位。
3. **內建自動特徵選擇**：高層節點自動優先選取最具區分力的關鍵操作變數。
4. **捕捉非線性與交互門檻**：無須手動構造多項式交互項即可切出分層操作視窗。
5. **極速推論**：預測時間複雜度僅 $O(\mathrm{depth})$ ，適合即時控制與邊緣部署。
6. **無分佈假設且原生支援多分類**：無須假設常態分佈，亦無須 One-vs-Rest 拆解。

### 9.2 主要限制
1. **極易過擬合**：未剪枝時會長出數百葉節點記憶雜訊（本例 Train 100% vs. Test 61%）。
2. **結構高變異（不穩定性）**：訓練集微小變動可能導致根節點以下整棵樹重組。
3. **軸平行切割限制**：僅能沿單一座標軸垂直／水平切割，逼近斜向線性邊界時需大量階梯分裂。
4. **外推能力受限**：超出訓練數據域時僅沿用邊界葉節點的常數機率，無法外推趨勢。
5. **貪婪局部最佳**：每步僅追求當下不純度下降最大，不保證全域最佳樹結構。
6. **受類別不平衡影響**：少數類樣本過少時易被淹沒，須搭配 `class_weight='balanced'` 或重採樣。

### 9.3 適用場景選擇建議
- **優先採用決策樹**：需要法規可稽核的白箱規則、探索性變數篩選、快速原型驗證、PLC/DCS 規則轉換。
- **改採其他模型**：追求最高預測精度與穩定度 → 隨機森林／梯度提升（`Unit12_Gradient_Boosting_Classifier`、`Unit13`）；資料具明確平滑線性邊界 → 邏輯迴歸；高維小樣本非線性邊界 → 支持向量分類 (SVC)。

---

## 10. 實務調參與進階技巧

### 10.1 循序漸進調參策略

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

# 步驟 1：建立簡單基準樹 (快速檢視核心規則)
tree_simple = DecisionTreeClassifier(max_depth=3, random_state=42)

# 步驟 2：加入預剪枝約束
tree_moderate = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)

# 步驟 3：網格搜尋搭配 5-Fold 交叉驗證
param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 10, 20, 50],
    'min_samples_leaf': [1, 5, 10, 20],
    'criterion': ['gini', 'entropy']
}
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_tree = grid_search.best_estimator_
```

### 10.2 成本複雜度後剪枝（嚴謹 CV 挑選示範）

```python
from sklearn.model_selection import cross_val_score
import numpy as np

# 由完全樹取得候選 ccp_alpha 序列 (排除最後一個單節點退化樹)
full_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
path = full_tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas[:-1]

# 建議實務改用 CV 挑選最佳 alpha，避免測試集資料洩漏
cv_means = [
    cross_val_score(
        DecisionTreeClassifier(ccp_alpha=alpha, random_state=42),
        X_train, y_train, cv=5, scoring='accuracy'
    ).mean()
    for alpha in ccp_alphas
]
best_alpha_cv = ccp_alphas[int(np.argmax(cv_means))]
pruned_tree = DecisionTreeClassifier(ccp_alpha=best_alpha_cv, random_state=42).fit(X_train, y_train)
```

### 10.3 類別不平衡處理

```python
# 方法 1：內建自動反比權重
tree_balanced = DecisionTreeClassifier(
    max_depth=5,
    class_weight='balanced',
    random_state=42
)

# 方法 2：依化工誤判成本自訂權重 (例如漏抓故障成本為 3 倍)
tree_weighted = DecisionTreeClassifier(
    max_depth=5,
    class_weight={0: 3, 1: 1},
    random_state=42
)
```

### 10.4 排列重要性與部分依賴圖 (PDP)

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# 1. 測試集排列重要性 (消除 MDI 對高基數特徵的偏差)
perm = permutation_importance(
    model, X_test, y_test,
    n_repeats=10,
    random_state=42
)

# 2. 部分依賴圖檢視溫度與壓力的邊際效應
PartialDependenceDisplay.from_estimator(model, X_train, features=[0, 1])
plt.tight_layout()
plt.show()
```

### 10.5 單一樣本決策路徑規則萃取函式

```python
def get_decision_path_text(tree, feature_names, sample):
    """提取單一樣本由根至葉的文字決策路徑"""
    tree_ = tree.tree_
    feature = tree_.feature
    threshold = tree_.threshold

    node = 0
    path = []
    while feature[node] != -2:  # -2 代表葉節點
        fname = feature_names[feature[node]]
        th = threshold[node]
        if sample[feature[node]] <= th:
            path.append(f"{fname} <= {th:.2f}")
            node = tree_.children_left[node]
        else:
            path.append(f"{fname} > {th:.2f}")
            node = tree_.children_right[node]
    return path
```

---

## 11. 決策樹 vs. 其他分類模型

| 比較維度 | 決策樹 (DT) | 邏輯迴歸 (LR) | 支持向量分類 (SVC) | 隨機森林 (RF) |
| :--- | :---: | :---: | :---: | :---: |
| **白箱可解釋性** | 極高 | 高 | 低–中 | 低（需藉助特徵重要性/SHAP） |
| **訓練速度** | 快 | 極快 | 慢（大樣本 $O(N^2)$ – $O(N^3)$ ） | 中 |
| **推論速度** | 極快 | 極快 | 中 | 中 |
| **非線性與交互捕捉** | 強 | 弱（需手動特徵工程） | 強（RBF 核） | 極強 |
| **需要特徵縮放** | **不需要** | 需要 | **強烈需要** | **不需要** |
| **過擬合風險** | 高（須剪枝） | 低 | 中 | 低 |
| **模型穩定性** | 低（高變異） | 高 | 高 | 高 |
| **適合資料規模** | 小至中型 | 小至大型 | 小至中型 | 中至大型 |

---

## 12. 總結與學習路徑

### 12.1 核心重點回顧

1. **演算法核心**：CART 決策樹以 Gini 不純度或資訊熵為準則，遞迴切分特徵空間，形成透明的 IF-THEN 規則。
2. **過擬合是頭號敵人**：未剪枝完全樹在訓練集達 100% 卻在測試集跌至 61.00%（Gap 39%）；施加深度約束（`max_depth=3` → 71.75%）或成本複雜度後剪枝（`ccp_alpha=0.001855` → 73.25%、AUC 0.7608、葉節點由 358 降至 28）皆可大幅挽回泛化能力。
3. **化工物理可驗證**：溫度（40.0%）、壓力（30.2%）與催化劑濃度（18.4%）合計貢獻 88.6% 重要性，首道門檻 `Temperature_C <= 193.50` °C 與樣本決策路徑均與反應動力學完全呼應。
4. **認清單棵樹的邊界**：面對含隨機量測雜訊的製程資料，單棵樹存在高變異性（5-Fold CV 標準差約 2.2%–2.7%），且實務挑選 `ccp_alpha` 應採 CV 避免測試集選擇偏差。

### 12.2 下一步課程銜接

完成單一決策樹分類器後，建議銜接本課程以下單元以全面強化分類與模型調優能力：

1. **[Unit12_Gradient_Boosting_Classifier.md](Unit12_Gradient_Boosting_Classifier.md)**（同單元進階）：學習序列式殘差提升樹，系統性降低偏差並突破單棵樹的精度天花板。
2. **[Unit13_Random_Forest.md](../Unit13/Unit13_Random_Forest.md)**（集成學習）：透過 Bootstrap 抽樣與隨機特徵子集聚合多棵樹，根本性解決單一決策樹高變異不穩定的痛點。
3. **[Unit13_XGBoost.md](../Unit13/Unit13_XGBoost.md) / [Unit13_LightGBM.md](../Unit13/Unit13_LightGBM.md)**：工業界表格資料主力梯度提升框架。
4. **[Unit14_Hyperparameter_Tuning.md](../Unit14/Unit14_Hyperparameter_Tuning.md)**：深化巢狀交叉驗證、貝氏超參數優化與防資料洩漏之嚴謹評估流程。

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Decision Tree Classifier 決策樹分類器
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-23

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
