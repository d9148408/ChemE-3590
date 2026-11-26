# Unit 12 工業應用案例：電氣設備故障診斷與分類
# Electrical Fault Detection and Classification

---

## 1. 案例背景與動機

### 1.1 電力系統故障檢測的重要性

電力傳輸系統是現代電網與大型化工廠公用工程中最關鍵的基礎設施，負責將電能從發電廠穩定輸送至配電網路與製程設備。隨著工業用電負荷與供電可靠度要求持續攀升，由發電機、變壓器、輸電線與馬達負載組成的複雜動態系統，時刻面臨絕緣劣化、外力破壞或瞬態擾動所引發的電氣故障風險。

**關鍵工程挑戰**：
1. **快速回應需求**：高容量發電機組與同步電網要求保護系統在毫秒級時間內偵測故障並啟動斷路器。
2. **系統穩定性**：故障必須在最短時間內完成偵測、分類與隔離，以避免電網失步或製程非計畫停機。
3. **連鎖反應防護**：輸電線保護繼電器需準確判別故障區段與類型，防止保護誤動作引發大範圍停電。
4. **故障模式多樣性**：三相電力系統包含單相、相間、三相以及是否接地等多種故障組合，需要高精度的多類別分類能力。

### 1.2 故障類型與四元組編碼說明

在三相（A、B、C 相）電力系統中，常見的故障類型包含 5 種故障狀態與 1 種正常狀態，共 6 類：

| 類別編號 | 故障代碼 | 故障名稱 | 英文全稱 | 物理意義說明 |
|:---:|:---:|---------|---------|------|
| 0 | Normal | 無故障（正常） | No Fault (Normal) | 三相電壓與電流維持正常對稱運行 |
| 1 | LG | 單線對地故障 | Line-to-Ground | 單一相線（本資料集為 A 相）與大地短路 |
| 2 | LL | 線對線故障 | Line-to-Line | 兩相線路之間（本資料集為 B-C 相）直接短路，未接地 |
| 3 | LLG | 雙線對地故障 | Double Line-to-Ground | 兩相線路（本資料集為 A-B 相）同時與大地短路 |
| 4 | LLL | 三相短路故障 | Three-Phase | 三相線路之間對稱短路，無接地路徑 |
| 5 | LLLG | 三相對地故障 | Three-Phase-to-Ground | 三相線路同時對稱短路並接地 |

**資料集實際標籤編碼（四元組 `[G, C, B, A]`）**：
原始資料集以 4 個二元欄位記錄是否涉及接地（ `G` ）以及 C、B、A 三相，實測 7,861 筆樣本中實際出現的 6 種編碼組合如下：
- `[0, 0, 0, 0]` → Class 0：`Normal`（無故障）
- `[1, 0, 0, 1]` → Class 1：`LG`（A 相對地故障）
- `[0, 1, 1, 0]` → Class 2：`LL`（B-C 相間短路故障）
- `[1, 0, 1, 1]` → Class 3：`LLG`（A-B 相對地故障）
- `[0, 1, 1, 1]` → Class 4：`LLL`（A-B-C 三相短路故障）
- `[1, 1, 1, 1]` → Class 5：`LLLG`（A-B-C 三相對地故障）

> **注意**：建立標籤映射表時，務必先以 `groupby(['G', 'C', 'B', 'A']).size()` 檢查資料集中實際存在的編碼組合。例如本資料集的線對線故障（LL）係於 B-C 相間施加，編碼為 `[0, 1, 1, 0]` 而非 `[0, 0, 1, 1]`；若未核對實際資料而誤寫編碼，將導致未命中樣本產生異常標籤並引發類別錯位。

### 1.3 機器學習在故障診斷中的優勢

相較於傳統仰賴固定阻抗／過電流閾值與經驗規則的保護系統，機器學習分類模型具備以下優勢：

1. **自動模式辨識**：直接從多變數電氣量測資料中學習複雜非線性邊界，減少人工規則設計成本。
2. **強大泛化能力**：在不同負載水準、故障阻抗與運行工況下維持穩健分類表現。
3. **抗雜訊特性**：對感測器量測雜訊與暫態干擾具備較佳容忍度。
4. **多特徵整合**：能輕易融合領域知識衍生特徵（如零序電流、均方根值與不平衡度），大幅提升細微故障的辨識率。
5. **毫秒級即時推論**：離線訓練完成後，單一樣本推論耗時遠低於 1 ms，滿足工業即時監控需求。

---

## 2. 資料集說明

### 2.1 資料來源

本案例採用 Kaggle 公開之電力系統故障基準資料集：
- **資料集名稱**：Electrical Fault Detection and Classification
- **資料來源**：https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification/
- **資料檔案**：`classData.csv`
- **生成方式**：以 MATLAB/Simulink 建構三相電力傳輸系統模型並進行各類故障之動態模擬。

### 2.2 模擬電力系統架構

模擬電力系統主要由以下元件構成：
- **發電機組**：4 台額定電壓 11 kV 之發電機，成對配置於輸電線路兩端。
- **變壓器**：配置於系統中進行電壓等級轉換與隔離。
- **故障施加點**：於輸電線中段模擬各種類型的單相、相間、三相與接地短路故障。
- **量測點**：於系統輸出端同步量測三相線電流與三相線電壓。

### 2.3 資料特徵與規模

**輸入特徵（6 個原始電氣量測值）**：

| 特徵名稱 | 物理符號 | 說明 | 單位 | 實測範圍（Min ～ Max） |
|:---:|:---:|---------|:---:|:---:|
| `Ia` | $I_a$ | A 相線電流 | A（Ampere） | $-883.54 \sim +885.74$ |
| `Ib` | $I_b$ | B 相線電流 | A（Ampere） | $-900.53 \sim +889.87$ |
| `Ic` | $I_c$ | C 相線電流 | A（Ampere） | $-883.36 \sim +901.27$ |
| `Va` | $V_a$ | A 相線電壓 | p.u.（標么值） | $-0.6207 \sim +0.5953$ |
| `Vb` | $V_b$ | B 相線電壓 | p.u.（標么值） | $-0.6080 \sim +0.6279$ |
| `Vc` | $V_c$ | C 相線電壓 | p.u.（標么值） | $-0.6127 \sim +0.6002$ |

**輸出標籤（4 個二元狀態標記）**：

| 標籤名稱 | 說明 |
|:---:|---------|
| `G` | Ground（接地）標記：1 代表涉及接地，0 代表未接地 |
| `C` | C 相標記：1 代表 C 相發生故障，0 代表正常 |
| `B` | B 相標記：1 代表 B 相發生故障，0 代表正常 |
| `A` | A 相標記：1 代表 A 相發生故障，0 代表正常 |

**資料規模與真實類別分布（總計 7,861 筆，無缺失值）**：
- **Class 0 (`Normal`, `[0, 0, 0, 0]`)**：2,365 筆（30.09%）— 樣本數最多
- **Class 1 (`LG`, `[1, 0, 0, 1]`)**：1,129 筆（14.36%）
- **Class 2 (`LL`, `[0, 1, 1, 0]`)**：1,004 筆（12.77%）— 樣本數最少
- **Class 3 (`LLG`, `[1, 0, 1, 1]`)**：1,134 筆（14.43%）
- **Class 4 (`LLL`, `[0, 1, 1, 1]`)**：1,096 筆（13.94%）
- **Class 5 (`LLLG`, `[1, 1, 1, 1]`)**：1,133 筆（14.41%）

### 2.4 本案例的學習目標

1. **多標籤轉多分類建模**：將四元組二元標籤 `[G, C, B, A]` 正確編碼為 6 類多分類任務，並驗證標籤完整性。
2. **探索性資料分析與瓶頸診斷**：透過相關性矩陣與主成分分析（PCA）發掘三相交流系統的物理結構與類別重疊問題。
3. **領域知識驅動的特徵工程**：運用電力系統理論建構 7 個非冗餘物理衍生特徵，並以嚴格控制變因之對比實驗驗證成效。
4. **全系列分類模型評估**：系統比較 Unit 12 涵蓋的 6 種分類模型在準確率、各類別 F1-Score、訓練耗時與推論延遲上的權衡。
5. **工業部署與風險思維**：結合精確率／召回率取捨、即時性限制與分級警報設計，規劃可落地的工業故障監控架構。

---

## 3. 問題定義與建模策略

### 3.1 分類任務定義與標籤驗證

將原始 4 個二元欄位 `[G, C, B, A]` 映射為整數類別標籤 $y \in \{0, 1, 2, 3, 4, 5\}$ ，並透過 `assert` 確保所有樣本均被正確映射、無任何 `-1` 異常類別：

```python
# 建立故障類型標籤
def create_fault_label(row):
    """將四元組標籤 [G, C, B, A] 轉換為單一類別標籤"""
    g, c, b, a = int(row['G']), int(row['C']), int(row['B']), int(row['A'])
    pattern = (g, c, b, a)

    fault_map = {
        (0, 0, 0, 0): 0,  # Normal (No Fault)
        (1, 0, 0, 1): 1,  # LG (A-G)
        (0, 1, 1, 0): 2,  # LL (B-C)
        (1, 0, 1, 1): 3,  # LLG (A-B-G)
        (0, 1, 1, 1): 4,  # LLL (A-B-C)
        (1, 1, 1, 1): 5   # LLLG (A-B-C-G)
    }
    return fault_map.get(pattern, -1)

data['Fault_Type'] = data.apply(create_fault_label, axis=1)
assert (data['Fault_Type'] >= 0).all(), "發現未映射的 [G, C, B, A] 標籤組合！"
```

### 3.2 評估指標選擇

在工業電氣故障診斷中，單看整體準確率往往不足以評估安全與經濟風險，因此需同時檢視多項分類指標。對任意類別 $k$ ，令 $\mathrm{TP}_k$ 、 $\mathrm{FP}_k$ 、 $\mathrm{FN}_k$ 分別代表真陽性、偽陽性與偽陰性樣本數，核心指標定義如下：

$$
\mathrm{Accuracy} = \frac{\sum_{k=0}^{5} \mathrm{TP}_k}{N}
$$

$$
\mathrm{Precision}_k = \frac{\mathrm{TP}_k}{\mathrm{TP}_k + \mathrm{FP}_k}, \qquad \mathrm{Recall}_k = \frac{\mathrm{TP}_k}{\mathrm{TP}_k + \mathrm{FN}_k}
$$

$$
\mathrm{F1}_k = \frac{2 \cdot \mathrm{Precision}_k \cdot \mathrm{Recall}_k}{\mathrm{Precision}_k + \mathrm{Recall}_k}
$$

其中 $N$ 為測試集總樣本數（本案例 $N = 1,573$ ）。由於類別樣本數略有差異（正常狀態約佔 30.1%，其餘 5 種故障各佔 12.8% ～ 14.4%），整體指標採用各類別依樣本數加權之 Weighted Average，並搭配每類別獨立的 F1-Score 與混淆矩陣進行細部錯誤診斷：

1. **精確率（Precision）優先情境**：誤報代價高（錯誤跳脫導致製程非計畫停機與經濟損失），適用於保守型預警系統。
2. **召回率（Recall）優先情境**：漏檢代價極高（未及時切除短路故障恐造成變壓器燒毀或安全事故），適用於安全關鍵保護系統。
3. **F1-Score 平衡指標**：在精確率與召回率之間取得調和平衡，適合跨模型綜合評比。
4. **訓練與推論時間**：評估模型離線更新成本及線上即時監控可行性（工業保護通常要求單樣本推論低於 1 ms）。

### 3.3 候選分類模型比較

本案例系統性比較 Unit 12 介紹的 6 種監督式分類模型：

| 模型 | 核心特性與優勢 | 尺度敏感性 | 預期表現 |
|------|---------------|:---:|---------|
| **Logistic Regression** | 計算快速、係數可解釋、線性基線模型 | 需標準化 | 中低（受限於線性決策邊界） |
| **Support Vector Machine (RBF)** | 透過核技巧處理非線性邊界、高維泛化佳 | 需標準化 | 中上（對極窄局部閾值較不敏感） |
| **Gaussian Naive Bayes** | 訓練與推論極快、支援 `partial_fit()` 線上增量學習 | 建議標準化 | 中上（受特徵條件獨立假設限制） |
| **Decision Tree** | 非線性軸對齊切割、規則視覺化、模型極小 | 不需標準化 | 優良（善於捕捉精確數值閾值） |
| **Random Forest** | 多棵決策樹集成、低變異數、穩健抗過擬合 | 不需標準化 | 優異（兼顧高精度與訓練速度） |
| **Gradient Boosting** | 序列迭代修正殘差、擬合細微邊界能力極強 | 不需標準化 | 最佳（高精度但訓練耗時較長） |

---

## 4. 探索性資料分析（EDA）

### 4.1 資料載入與初步檢查

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 載入資料
data = pd.read_csv(DATA_DIR / 'classData.csv')

print("資料形狀:", data.shape)
print("\n前 5 筆資料:")
print(data.head())
print("\n缺失值統計:", data.isnull().sum().sum())
print("\n基本統計量:")
print(data.describe())
```

**實際輸出重點分析**：
- **資料維度**： `(7861, 10)`，包含 7,861 筆樣本、6 個連續電氣特徵與 4 個二元標籤。
- **資料完整性**：全欄位皆為 **0 個缺失值**，且數值型態分別為 `int64`（標籤）與 `float64`（量測值）。
- **尺度差異懸殊**：
  - 三相電流（ $I_a, I_b, I_c$ ）範圍達 $-900.53 \sim +901.27$ A，標準差高達 $371.11 \sim 464.74$ A。
  - 三相線電壓（ $V_a, V_b, V_c$ ）以標么值（p.u.）表示，範圍為 $-0.6207 \sim +0.6279$ ，標準差僅 $0.289 \sim 0.313$ 。
  - 兩者量級相差超過 **1,400 倍**，因此距離型與線性模型（SVM、Logistic Regression 等）務必進行特徵標準化。

### 4.2 故障類型分布分析

```python
fault_names = ['Normal', 'LG', 'LL', 'LLG', 'LLL', 'LLLG']
fault_counts = data['Fault_Type'].value_counts().sort_index()

for cls_id, count in fault_counts.items():
    print(f"Class {cls_id} ({fault_names[cls_id]:8s}): {count:5,} samples ({count/len(data)*100:5.2f}%)")
```

**圖 1：故障類型分布圖**

![故障類型分布](outputs/P3_Unit12_Electrical_Fault/figs/fault_distribution.png)

**圖表分析**：
1. **正常狀態佔比最高**：`Normal` 共有 2,365 筆（30.09%），約為其餘單一故障類別的兩倍，符合電力系統以正常運行作為主要基準狀態之設計。
2. **五類故障樣本高度均衡**：`LG`（1,129 筆，14.36%）、`LL`（1,004 筆，12.77%）、`LLG`（1,134 筆，14.43%）、`LLL`（1,096 筆，13.94%）與 `LLLG`（1,133 筆，14.41%）均落於 12.8% ～ 14.4% 之間，故障類型合計佔整體資料的 69.91%。
3. **不平衡程度評估**：最大與最小類別比例約為 $2.36 : 1$ （2,365 對 1,004），屬於輕度不平衡，無須過度擔心少數類被淹沒。
4. **切分與建模策略**：
   - 使用分層抽樣（ `stratify=y` ）確保訓練集與測試集完全維持相同的 6 類別比例。
   - 若部署於極度不平衡的實際工廠場域（如正常樣本佔 99% 以上），則可再結合 `class_weight='balanced'` 或 SMOTE 重採樣（見第 10.4 節）。

### 4.3 特徵相關性分析

```python
features = ['Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc']
correlation_matrix = data[features].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig(FIG_DIR / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
```

**圖 2：特徵相關性矩陣**

![特徵相關性矩陣](outputs/P3_Unit12_Electrical_Fault/figs/correlation_matrix.png)

**圖表分析**：
1. **三相線電壓呈顯著中度負相關**：
   - 實測相關係數為 $r(V_a, V_b) = -0.48$ 、 $r(V_a, V_c) = -0.45$ 、 $r(V_b, V_c) = -0.57$ 。
   - **物理意義**：在對稱三相交流系統中，各相相差 $120^\circ$ ，理想情況下兩兩餘弦相關為 $\cos(120^\circ) = -0.50$ ，且線電壓滿足克希荷夫電壓定律（KVL） $V_a + V_b + V_c = 0$ ，故任兩相線電壓天然呈現約 $-0.5$ 的負相關。
2. **三相電流同樣呈負相關，但受不對稱故障擾動而較分散**：
   - 實測相關係數為 $r(I_a, I_b) = -0.37$ 、 $r(I_a, I_c) = -0.28$ 、 $r(I_b, I_c) = -0.53$ 。
   - 其中 $I_b$ 與 $I_c$ 相關性達 $-0.53$ （中度負相關），反映 B-C 相間短路（LL）與三相平衡狀態下兩相電流反向變化的特性；而 A 相涉及 LG 與 LLG 接地故障，破壞了相量對稱性，使 $I_a$ 與他相的負相關略為減弱。
3. **同相電流與電壓幾乎線性無關，異相呈微弱交叉相關**：
   - 同相相關係數極低： $r(I_a, V_a) = 0.04$ 、 $r(I_b, V_b) = 0.03$ 、 $r(I_c, V_c) = 0.12$ 。
   - 異相交叉相關則可見 $r(I_a, V_b) = -0.27$ 與 $r(I_a, V_c) = 0.25$ 。
   - **物理意義**：輸電線路具高度電感性（短路故障時阻抗角接近 $90^\circ$ ），使故障電流與同相電壓相位接近正交（ $\cos 90^\circ \approx 0$ ），因而同相線性相關趨近於零，反而與相差 $120^\circ$ 的異相電壓產生非零投影。
4. **特徵選擇結論**：
   - 所有原始特徵對的絕對相關係數均小於 $0.60$ （無 $|r| > 0.8$ 之高度共線性），適合全數保留 6 個原始特徵作為模型輸入。

### 4.4 PCA 降維與特徵空間可分性分析

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(data[features])

class_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#17becf']
plt.figure(figsize=(12, 8))
for cls_id, name in enumerate(fault_names):
    mask = (data['Fault_Type'] == cls_id)
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                c=class_colors[cls_id], label=f'Class {cls_id}: {name}',
                alpha=0.65, edgecolors='k', linewidth=0.3, s=30)

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=14)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=14)
plt.title('Fault Types in PCA Space (Original 6 Features)', fontsize=16, fontweight='bold')
plt.legend(title='Fault Type', loc='upper right', fontsize=10, framealpha=0.9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / 'pca_visualization.png', dpi=300, bbox_inches='tight')
plt.show()
```

**圖 3：原始 6 特徵之 PCA 二維投影視覺化**

![PCA降維視覺化](outputs/P3_Unit12_Electrical_Fault/figs/pca_visualization.png)

**圖表深度分析**：
1. **主成分變異量解釋力極高**：
   - PC1 解釋 **52.35%** 變異量，PC2 解釋 **41.21%** 變異量，前兩個主成分合計解釋高達 **93.57%** 的總變異量。
   - 由於此處直接對原始未標準化特徵進行 PCA，而電流幅值（ $\pm 900$ A）遠大於電壓（ $\pm 0.63$ p.u.），因此 PC1 與 PC2 實質上等同於將三相正弦電流相量投影至二維平面（類似電機工程中的 Clarke 變換 $\alpha\text{-}\beta$ 平面），所以各類別呈現鮮明的**橢圓與同心圓環軌跡**。
2. **各類別幾何結構與可分性診斷**：
   - **Class 0 (`Normal`，深藍色)**：緊密收斂於原點附近的小型圓環（正常負載電流幅值低於 100 A），與所有故障大電流軌跡明確分離。
   - **Class 1 (`LG`，橘色)**：沿左下至右上斜對角延伸的狹長橢圓，反映 A 相單相接地造成單向電流脈動。
   - **Class 2 (`LL`，綠色)**：沿左上至右下斜對角延伸的狹長橢圓，與 LG 幾乎呈正交分布，反映 B-C 相間短路之反向大電流。
   - **Class 3 (`LLG`，紅色)**：寬幅水平傾斜橢圓，並於右上方可見故障初期之暫態過衝散點。
   - **Class 4 (`LLL`，紫色) 與 Class 5 (`LLLG`，青色) 嚴重重疊**：兩者皆形成最外圍半徑約 $1,000$ A 的大型圓環（三相短路大電流），紫色（LLL）圓環幾乎完全被青色（LLLG）覆蓋，僅在左中部與右上方可見少數暫態軌跡差異。
3. **對後續建模與特徵工程的關鍵啟示**：
   - 單靠原始 6 特徵與線性投影（PCA），`Normal`、`LG`、`LL`、`LLG` 具備高度幾何可分性，但 **`LLL` 與 `LLLG` 在電流幅值空間中幾乎完全重疊**。
   - 由於各類別軌跡為同心與交叉之非線性閉合曲線，線性分類器（Logistic Regression）將極難切分。
   - 要突破 `LLL` 與 `LLLG` 的混淆瓶頸，必須從電力系統物理機制著手，顯式建構能放大三相電流對稱殘差與接地效應的衍生特徵。

---

## 5. 對比實驗設計與物理特徵工程

### 5.1 嚴格控制變因之對比實驗設計

為了客觀量化「領域知識驅動的特徵工程」對故障分類的實際貢獻，本案例設計了嚴格控制變因的兩組對比實驗：

| 控制項目 | 實驗一：基線模型（Baseline） | 實驗二：增強模型（Enhanced） |
|---------|---------------------------|---------------------------|
| **特徵維度** | 6 個原始電氣特徵 | 13 個特徵（6 原始 + 7 物理衍生） |
| **資料分割** | `train_test_split(test_size=0.2, random_state=42, stratify=y)`（訓練 6,288 / 測試 1,573） | 完全相同 |
| **標準化處理** | 僅對 LR / SVM / GNB 套用訓練集擬合之 `StandardScaler`；樹模型維持原始尺度 | 完全相同 |
| **模型與超參數** | 6 種分類模型，超參數完全一致 | 完全相同 |
| **評估指標** | Accuracy、Weighted Precision/Recall/F1、Per-class F1、Confusion Matrix、耗時 | 完全相同 |

### 5.2 領域知識驅動的 7 個非冗餘衍生特徵

在原始 6 個特徵（ $I_a, I_b, I_c, V_a, V_b, V_c$ ）基礎上，我們依據三相電力系統物理理論建構 7 個互不重複的衍生特徵：

1. **三相均方根電流與電壓指標（ $I_{\mathrm{rms}}, V_{\mathrm{rms}}$ ）**：反映三相瞬時能量與整體幅值強度（例如短路故障電流幅值激增、電壓驟降）。

$$
I_{\mathrm{rms}} = \sqrt{\frac{I_a^2 + I_b^2 + I_c^2}{3}}, \qquad V_{\mathrm{rms}} = \sqrt{\frac{V_a^2 + V_b^2 + V_c^2}{3}}
$$

2. **三相電流與電壓樣本標準差（ $I_{\mathrm{std}}, V_{\mathrm{std}}$ ）**：捕捉三相間瞬時不平衡程度。令 $\bar{I} = \frac{1}{3}(I_a + I_b + I_c)$ 與 $\bar{V} = \frac{1}{3}(V_a + V_b + V_c)$ ：

$$
I_{\mathrm{std}} = \sqrt{\frac{(I_a - \bar{I})^2 + (I_b - \bar{I})^2 + (I_c - \bar{I})^2}{2}}, \qquad V_{\mathrm{std}} = \sqrt{\frac{(V_a - \bar{V})^2 + (V_b - \bar{V})^2 + (V_c - \bar{V})^2}{2}}
$$

3. **總瞬時視在功率指標（ $\mathrm{Power\_indicator}$ ）**：結合各相電流與電壓乘積絕對值，表徵系統瞬時功率流動與故障嚴重度。

$$
\mathrm{Power\_indicator} = |I_a V_a| + |I_b V_b| + |I_c V_c|
$$

4. **零序電流與零序電壓分量（ $I_0, V_0$ ）**：依據電力系統對稱分量法（Symmetrical Components），三相瞬時值的算術平均即為零序分量。

$$
I_0 = \frac{I_a + I_b + I_c}{3}, \qquad V_0 = \frac{V_a + V_b + V_c}{3}
$$

```python
# 建構 7 個非冗餘物理衍生特徵
data['I_rms'] = np.sqrt((data['Ia']**2 + data['Ib']**2 + data['Ic']**2) / 3.0)
data['V_rms'] = np.sqrt((data['Va']**2 + data['Vb']**2 + data['Vc']**2) / 3.0)
data['I_std'] = data[['Ia', 'Ib', 'Ic']].std(axis=1)
data['V_std'] = data[['Va', 'Vb', 'Vc']].std(axis=1)
data['Power_indicator'] = (
    np.abs(data['Ia'] * data['Va']) +
    np.abs(data['Ib'] * data['Vb']) +
    np.abs(data['Ic'] * data['Vc'])
)
data['I0'] = (data['Ia'] + data['Ib'] + data['Ic']) / 3.0
data['V0'] = (data['Va'] + data['Vb'] + data['Vc']) / 3.0
```

**物理機制與資料實測驗證（重要細節！）**：
- **零序電壓 $V_0 \equiv 0$ （KVL 驗證）**：全資料集 7,861 筆樣本實測得 $\max |V_0| = 1.53 \times 10^{-8}$ （僅為浮點數計算誤差）。因為本資料集量測的是**三相線電壓**，依克希荷夫電壓定律恆滿足 $V_a + V_b + V_c = 0$ ，線電壓本身不含零序分量。因此 $V_0$ 並未提供額外判別力，真正驅動分類突破的核心特徵是**零序電流** $I_0$ （以及 $I_{\mathrm{rms}}, V_{\mathrm{rms}}, I_{\mathrm{std}}, V_{\mathrm{std}}, \mathrm{Power\_indicator}$ ）。
- **零序電流 $I_0$ 如何精準切開 LLL 與 LLLG**：
  - 在不對稱接地故障（`LG`、`LLG`）中，大量故障電流經大地迴流， $|I_0|$ 峰值高達 $315 \sim 333$ A，辨識度極高。
  - 在三相對稱故障中，實測資料顯示：
    - **LLL（無接地，Class 4）**：所有 1,096 筆樣本的 $I_0$ 皆高度集中於極窄帶 $[0.6632, 0.7304]$ A（反映模擬網路不對稱殘餘偏置）。
    - **LLLG（對地短路，Class 5）**：在暫態階段 $I_0$ 劇烈飆升至最高 $264.72$ A（127 筆大於 $0.9095$ A），進入三相對稱穩態接地後則回落至接近零（1,005 筆小於 $0.5774$ A，中位數為 $-0.0007$ A），在 $[0.60, 0.80]$ A 區間內僅有 1 筆樣本。
  - **為何原始 6 特徵分不開，加上 $I_0$ 就迎刃而解？**：當僅提供範圍高達 $\pm 900$ A 的 $I_a, I_b, I_c$ 時，僅能作軸對齊切分的樹模型極難透過有限次分裂精確推算出三者之和是否落在 $0.7$ A 附近；一旦顯式給出 $I_0$ ，樹模型只需兩道數值門檻即可幾乎無誤差地分開 `LLL` 與 `LLLG`！

### 5.3 資料分割與特徵標準化

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

features_extended = ['Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc',
                     'I_rms', 'V_rms', 'I_std', 'V_std', 'Power_indicator', 'I0', 'V0']
X = data[features_extended].values
y = data['Fault_Type'].values

# 分層抽樣切分 80% 訓練集 (6,288) 與 20% 測試集 (1,573)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 僅在訓練集上擬合 StandardScaler，避免測試集資訊洩漏
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

對任一特徵 $x_j$ ，標準化轉換公式為：

$$
z_j = \frac{x_j - \mu_{j,\mathrm{train}}}{\sigma_{j,\mathrm{train}}}
$$

**切分後各類別樣本數確認**：

| 類別 | 故障代碼 | 訓練集（80%） | 測試集（20%） | 總計 |
|:---:|:---:|---:|---:|---:|
| Class 0 | Normal | 1,892 (30.09%) | 473 (30.07%) | 2,365 |
| Class 1 | LG | 903 (14.36%) | 226 (14.37%) | 1,129 |
| Class 2 | LL | 803 (12.77%) | 201 (12.78%) | 1,004 |
| Class 3 | LLG | 907 (14.42%) | 227 (14.43%) | 1,134 |
| Class 4 | LLL | 877 (13.95%) | 219 (13.92%) | 1,096 |
| Class 5 | LLLG | 906 (14.41%) | 227 (14.43%) | 1,133 |
| **合計** | — | **6,288 (100%)** | **1,573 (100%)** | **7,861** |

---

## 6. 實驗一：基線模型分析（原始 6 特徵）

### 6.1 基線模型訓練與評估結果

先僅使用原始 6 個特徵（ $I_a, I_b, I_c, V_a, V_b, V_c$ ）訓練 6 種分類模型，建立基準表現：

| 排名 | 模型 | 測試集準確率 | 訓練時間 (ms) | 測試集總預測時間 (ms) |
|:---:|------|:---:|---:|---:|
| 1 | **Gradient Boosting** | **87.41% (0.8741)** | 29,328.41 | 31.56 |
| 2 | **Decision Tree** | 86.20% (0.8620) | 70.74 | < 0.01 |
| 3 | **Random Forest** | 85.76% (0.8576) | 612.24 | 108.94 |
| 4 | **Support Vector Machine (RBF)** | 83.98% (0.8398) | 944.35 | 679.39 |
| 5 | **Gaussian Naive Bayes** | 79.40% (0.7940) | 2.00 | 1.50 |
| 6 | **Logistic Regression** | 34.27% (0.3427) | 64.22 | 1.01 |

**基線觀察重點**：
- 所有模型在原始 6 特徵下皆卡在 **87.41%** 以下的天花板，即使是最強的集成樹模型也無法突破 88%。
- Logistic Regression 僅達 34.27%（僅略優於直接全猜佔比 30.07% 的 `Normal` 類別），印證了第 4.4 節 PCA 圖所見之高度非線性同心圓環結構。

### 6.2 基線最佳模型混淆矩陣診斷

**圖 4：實驗一混淆矩陣（Gradient Boosting — 原始 6 特徵基線）**

![實驗一混淆矩陣](outputs/P3_Unit12_Electrical_Fault/figs/confusion_matrix_original_6features.png)

**基線瓶頸深度診斷**：
1. **前四類完全零誤判**：`Normal`（473/473）、`LG`（226/226）、`LL`（201/201）與 `LLG`（227/227）在原始 6 特徵下即已達到 **100% 正確分類**，無任何跨類誤判。
2. **全部 198 筆錯誤 100% 集中於 `LLL` 與 `LLLG` 互判（紅框區域）**：
   - `LLL → LLLG` 誤判：**101 筆**（佔 `LLL` 測試樣本 219 筆之 46.1%）。
   - `LLLG → LLL` 誤判：**97 筆**（佔 `LLLG` 測試樣本 227 筆之 42.7%）。
   - 兩者合計 **198 筆錯誤**（佔全測試集 1,573 筆之 12.59%），精準驗證了 $1 - 198/1573 = 87.41\%$ 之準確率來源。
3. **工程風險意涵**：
   - **安全漏檢風險**：97 次三相對地短路（LLLG）被誤判為未接地三相短路（LLL），可能導致零序接地保護動作錯誤。
   - **誤報經濟成本**：101 次 LLL 被誤判為 LLLG，誤導搶修人員排查接地系統而延長停機時間。
   - 此混淆矩陣明確指出：模型性能瓶頸並非演算法不夠強，而是**缺乏顯式零序電流特徵** $I_0$ 。

---

## 7. 實驗二：增強模型訓練與多維度比較（完整 13 特徵）

### 7.1 模型配置與批量訓練

實驗二採用與實驗一完全相同的超參數配置，僅將輸入特徵由 6 個擴增為 13 個（原始 6 特徵 + 7 物理衍生特徵）：

```python
# 需標準化特徵的模型（與實驗一超參數完全一致）
models_scaled = {
    'Logistic Regression': LogisticRegression(
        max_iter=2000, C=10.0, solver='lbfgs', multi_class='multinomial', random_state=42
    ),
    'Support Vector Machine': SVC(
        kernel='rbf', C=10.0, gamma='scale', random_state=42
    ),
    'Gaussian Naive Bayes': GaussianNB(var_smoothing=1e-9)
}

# 尺度不敏感的樹模型（使用原始物理尺度）
models_original = {
    'Decision Tree': DecisionTreeClassifier(
        random_state=42, max_depth=30, min_samples_split=5, min_samples_leaf=2
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=30, min_samples_split=5, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5, min_samples_split=5,
        random_state=42
    )
}
```

### 7.2 六種模型多維度性能比較

**實驗二完整量化結果總覽（測試集 $N = 1,573$ ）**：

| 排名 | 模型 | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | 訓練時間 (s) | 平均推論時間 (ms/sample) |
|:---:|------|:---:|:---:|:---:|:---:|---:|---:|
| 1 | **Gradient Boosting** | **0.9975** | **0.9975** | **0.9975** | **0.9975** | 54.4579 | 0.0213 |
| 2 | **Random Forest** | **0.9968** | **0.9969** | **0.9968** | **0.9968** | 0.5835 | 0.0604 |
| 3 | **Decision Tree** | **0.9911** | **0.9912** | **0.9911** | **0.9911** | 0.0723 | 0.0006 |
| 4 | **Gaussian Naive Bayes** | 0.8913 | 0.8938 | 0.8913 | 0.8915 | 0.0030 | 0.0013 |
| 5 | **Support Vector Machine** | 0.8398 | 0.8397 | 0.8398 | 0.8387 | 0.7247 | 0.3542 |
| 6 | **Logistic Regression** | 0.6923 | 0.6943 | 0.6923 | 0.6928 | 0.6450 | < 0.0001 |

**圖 5：模型性能四維度綜合對比（實驗二：完整 13 特徵）**

![模型性能綜合對比](outputs/P3_Unit12_Electrical_Fault/figs/model_performance_comparison.png)

**四子圖深度解讀**：
1. **左上（Accuracy 準確率對比）**：
   - 三種樹系列模型全面突破 99%：**Gradient Boosting（99.75%，僅 4 筆錯誤）**、**Random Forest（99.68%，僅 5 筆錯誤）**、**Decision Tree（99.11%，僅 14 筆錯誤）**。
   - **Gaussian Naive Bayes（89.13%）** 與 **Logistic Regression（69.23%）** 亦大幅躍升，唯 **SVM（83.98%）** 維持平盤（詳細數學成因見第 9.2 節）。
2. **右上（Weighted F1-Score 對比）**：
   - F1-Score 排序與數值與準確率高度一致（例如 Gradient Boosting 為 0.9975、Random Forest 為 0.9968），顯示各模型在整體精確率與召回率之間並無顯著失衡。
3. **左下（Training Time 訓練時間對比）**：
   - **Gaussian NB（0.003 s）** 與 **Decision Tree（0.072 s）** 幾乎瞬時完成；**Random Forest（0.583 s）** 兼具超高精度與次秒級訓練速度。
   - **Gradient Boosting（54.458 s）** 因採序列建樹（6 類別 × 150 輪迭代 = 900 棵迴歸樹）耗時最長，約為 Random Forest 的 93 倍，適合離線訓練後部署。
4. **右下（Precision vs. Recall 對比）**：
   - 每個模型的藍色（Precision）與紅色（Recall）長條幾乎等高，驗證了分層抽樣與衍生特徵下模型預測具有高度穩定性。

---

## 8. 最佳模型詳細性能分析（實驗二）

### 8.1 Gradient Boosting 分類報告

實驗二最佳模型 **Gradient Boosting** 於測試集（1,573 筆樣本）之逐類別詳細指標如下：

| 故障類別 | Precision | Recall | F1-Score | Support（測試樣本數） |
|---------|:---:|:---:|:---:|---:|
| **Normal** | 1.0000 | 1.0000 | 1.0000 | 473 |
| **LG** | 0.9956 | 1.0000 | 0.9978 | 226 |
| **LL** | 1.0000 | 1.0000 | 1.0000 | 201 |
| **LLG** | 1.0000 | 0.9824 | 0.9911 | 227 |
| **LLL** | 1.0000 | 1.0000 | 1.0000 | 219 |
| **LLLG** | 0.9870 | 1.0000 | 0.9934 | 227 |
| **Macro Avg** | **0.9971** | **0.9971** | **0.9971** | **1,573** |
| **Weighted Avg** | **0.9975** | **0.9975** | **0.9975** | **1,573** |

### 8.2 混淆矩陣與殘餘錯誤分析

**圖 6：最佳模型混淆矩陣（Gradient Boosting — 完整 13 特徵）**

![最佳模型混淆矩陣](outputs/P3_Unit12_Electrical_Fault/figs/confusion_matrix_best_model.png)

**混淆矩陣關鍵解讀**：
1. **五大類別達成 100% 召回率（零漏檢）**：
   - `Normal`（473/473）、`LG`（226/226）、`LL`（201/201）、`LLL`（219/219）與 `LLLG`（227/227）全部正確辨識。
2. **歷史瓶頸 `LLL ↔ LLLG` 徹底清零**：
   - `LLL → LLLG` 從實驗一的 101 筆降至 **0 筆**；`LLLG → LLL` 從實驗一的 97 筆降至 **0 筆**，精準消除了原基線中 100% 的三相混淆錯誤。
3. **全測試集僅存 4 筆殘餘誤判（全數來自 `LLG` 類別）**：
   - `LLG → LG`：1 筆（A-B 雙線對地故障於某相電流過零瞬間，波形特徵暫時近似單相接地 LG）。
   - `LLG → LLLG`：3 筆（A-B 雙線對地故障暫態期間 C 相受耦合擾動，波形近似三相對地 LLLG）。
   - **安全評估**：所有 4 筆誤判均屬於「**故障類型間的細類誤判**」，且皆正確識別為「接地故障」（LG、LLG、LLLG 皆含接地 `G=1`），沒有任何一筆故障被漏判為 `Normal`，亦無任何正常樣本被誤報為故障（對「是否發生故障」的二元檢測準確率高達 **100.00%**）！

### 8.3 各模型在不同故障類型上的 F1-Score 分析

**實驗二各模型逐類別 F1-Score 精確數值表**：

| 模型 | Normal | LG | LL | LLG | LLL | LLLG |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | 0.9884 | 0.5655 | 0.8715 | 0.4920 | 0.4793 | 0.4520 |
| **Support Vector Machine** | 0.9979 | 0.9759 | 0.9797 | 0.9582 | 0.5221 | 0.4317 |
| **Gaussian Naive Bayes** | 0.9780 | 0.7983 | 0.9531 | 0.7126 | 0.9694 | 0.8529 |
| **Decision Tree** | 0.9989 | 0.9825 | 1.0000 | 0.9802 | 1.0000 | 0.9776 |
| **Random Forest** | 1.0000 | 0.9912 | 1.0000 | 0.9911 | 0.9977 | 0.9978 |
| **Gradient Boosting** | 1.0000 | 0.9978 | 1.0000 | 0.9911 | 1.0000 | 0.9934 |

**圖 7：各模型在不同故障類型上的 F1-Score 比較**

![各故障類型F1-Score](outputs/P3_Unit12_Electrical_Fault/figs/f1_per_fault_type.png)

**逐類別診斷分析**：
1. **`Normal`（正常狀態）**：所有 6 種模型 F1-Score 均高於 **0.978**（即使線性的 Logistic Regression 也達 0.9884），原因在於新增 $I_{\mathrm{rms}}$ 與 $V_{\mathrm{rms}}$ 後，低電流／額定電壓的正常運轉區域變得極易以簡單邊界區隔。
2. **`LL`（B-C 相間短路）**：Decision Tree、Random Forest、Gradient Boosting 均達 **1.0000**，SVM（0.9797）、Gaussian NB（0.9531）與 Logistic Regression（0.8715）亦表現不俗。
3. **`LG` 與 `LLG`（不對稱接地故障）**：樹模型與 SVM 均達 0.958 以上；但 Gaussian NB（0.7983 / 0.7126）與 Logistic Regression（0.5655 / 0.4920）在兩者間較容易混淆，反映不對稱接地故障波形具有顯著的相量非線性耦合。
4. **`LLL` 與 `LLLG`（三相故障 — 區分模型能力的試金石）**：
   - **樹模型全面勝出**：Gradient Boosting（1.0000 / 0.9934）、Random Forest（0.9977 / 0.9978）、Decision Tree（1.0000 / 0.9776）皆成功利用 $I_0$ 精準鎖定決策邊界。
   - **Gaussian NB 表現驚艷**：在 `LLL` 達 0.9694、`LLLG` 達 0.8529，因為 `LLL` 的 $I_0$ 變異數極小（ $\sigma \approx 0.019$ A），高斯機率密度函數在該窄區間形成極尖銳的高斯峰，意外賦予它優異的分辨能力！
   - **SVM 明顯落後**：`LLL`（0.5221）與 `LLLG`（0.4317）幾乎退回隨機猜測水準，與圖 7 中間兩根明顯下陷的紫色與黃色長條完全吻合。

---

## 9. 實驗一 vs. 實驗二：特徵工程成效總評

### 9.1 混淆矩陣並排對比

**圖 8：實驗一（原始 6 特徵）與實驗二（完整 13 特徵）最佳模型混淆矩陣並排對比**

![混淆矩陣對比](outputs/P3_Unit12_Electrical_Fault/figs/confusion_matrix_comparison.png)

**視覺化與定量突破摘要**：
- **左圖（實驗一，原始 6 特徵，Gradient Boosting，Accuracy = 87.41%）**：右下角紅框處清晰可見 101 筆 `LLL → LLLG` 與 97 筆 `LLLG → LLL` 嚴重交叉混淆，共計 **198 筆誤判**。
- **右圖（實驗二，完整 13 特徵，Gradient Boosting，Accuracy = 99.75%）**：右下角綠框處雙向誤判皆降為 **0 筆**（`LLL` 219/219、`LLLG` 227/227 全部準確命中），**`LLL ↔ LLLG` 混淆錯誤削減率高達 100.0%（198 → 0）**！

### 9.2 全模型準確率提升對比與演算法機制解析

| 模型 | 實驗一（6 特徵） | 實驗二（13 特徵） | 絕對提升 | 相對提升 | 關鍵成因解析 |
|------|:---:|:---:|:---:|:---:|------|
| **Logistic Regression** | 34.27% | 69.23% | **+34.97%** | **+102.0%** | $I_{\mathrm{rms}}, V_{\mathrm{rms}}, I_{\mathrm{std}}, V_{\mathrm{std}}$ 將二次非線性幅值關係線性化，使準確率翻倍 |
| **Random Forest** | 85.76% | 99.68% | **+13.92%** | +16.2% | 多棵決策樹直接對 $I_0$ 窄區間建立軸對齊切分，從 224 筆誤判驟降至 5 筆 |
| **Decision Tree** | 86.20% | 99.11% | **+12.91%** | +15.0% | 單棵決策樹即可利用 $I_0$ 精確閾值切開 LLL/LLLG，僅 14 筆誤判 |
| **Gradient Boosting** | 87.41% | **99.75%** | **+12.33%** | +14.1% | 序列殘差修正結合 $I_0$ 與功率／幅值特徵，達成最高準確率與 0 筆 LLL/LLLG 混淆 |
| **Gaussian Naive Bayes** | 79.40% | 89.13% | **+9.73%** | +12.2% | 衍生特徵（特別是窄變異數之 $I_0$ ）大幅提升各類條件高斯分布可分性 |
| **Support Vector Machine** | 83.98% | 83.98% | **+0.00%** | 0.0% | 全域等向 RBF 核函數難以解析經標準化後僅寬 $5.67 \times 10^{-4}$ 標準差的 $I_0$ 區間 |
| **六模型平均提升** | **76.17%** | **90.15%** | **+13.98%** | **+18.4%** | 證明領域知識衍生特徵帶來全面且顯著的效能躍升 |

**圖 9：六種分類模型於原始 6 特徵與完整 13 特徵之準確率對比**

![準確率對比](outputs/P3_Unit12_Electrical_Fault/figs/accuracy_comparison_6vs13_features.png)

**深度思考：為什麼唯獨 RBF-SVM 在加入零序特徵後準確率沒有提升？**
這是一個極具價值的機器學習實務洞見！
- 實驗二將全部 13 個特徵經 `StandardScaler` 標準化後輸入 RBF 核函數 $K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2)$ ，其中預設 $\gamma = \frac{1}{d \cdot \mathrm{Var}(X)} = \frac{1}{13}$ 。
- 由於全資料集的 $I_0$ 標準差高達 $\sigma_{I_0} = 118.44$ A，而 `LLL` 類別的關鍵辨識帶寬僅約 $0.7304 - 0.6632 = 0.0672$ A，標準化之後這條決定生死的「窄縫」在 13 維歐氏空間中寬度只有 $0.0672 / 118.44 \approx 5.67 \times 10^{-4}$ 個標準差！
- 對採用**全域等向距離度量**的 RBF-SVM 而言，其他 12 個特徵上的微幅變動遠大於 $5.67 \times 10^{-4}$ ，因此 $I_0$ 的關鍵微差完全被歐氏距離淹沒；相反地，**樹模型（DT/RF/GB）對單一特徵進行局部軸對齊切分**，完全不受其他維度尺度稀釋影響，因而能瞬間鎖定 $[0.6632, 0.7304]$ A 並將準確率推升至 99.11% ～ 99.75%！
- 若希望 SVM 利用此特徵，必須改採非線性壓縮轉換（例如對 $|I_0|$ 取對數 $\log(1 + |I_0|)$ ）並針對 $(C, \gamma)$ 進行精細網格搜尋。

### 9.3 特徵工程的工程與化工教學啟示

1. **領域知識 > 盲目換演算法**：單純更換 6 種演算法在原始特徵下最高僅 87.41%；加入 7 個計算成本近乎為零的物理衍生特徵後，即使最簡單的單棵決策樹也能飆升至 99.11%。
2. **誤差分析指引創新方向**：先從基線混淆矩陣精準定位「198 筆誤判全集中在 LLL/LLLG」，再回推物理機制建構 $I_0$ ，正是標準的資料科學迭代閉環。
3. **化工與程序工程的跨領域類推**：
   - **反應器故障診斷**：與其只餵入原始進出口溫度與濃度，不如加入質量平衡殘差、熱平衡殘差、轉化率與選擇性等物理不變量。
   - **蒸餾塔操作監控**：除了塔板溫度與壓力，可衍生塔頂／塔底壓差（ $\Delta P$ ，泛濫警訊）、回流比與相對揮發度估計值。
   - **旋轉機械與公用工程**：結合振動均方根（RMS）、峰度（Kurtosis）與三相馬達電流不平衡度，與本案例完全相通。

---

## 10. 進階實務：調參、即時性評估與進階技巧

本章提供可延伸應用於專案與工廠實務的進階程式碼範本，作為課後延伸練習參考。

### 10.1 超參數調整與特徵重要性分析（以 Random Forest 為例）

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [20, 30, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)
print(f"最佳參數: {rf_grid.best_params_}")
print(f"5 折交叉驗證最佳準確率: {rf_grid.best_score_:.4f}")

y_pred_tuned = rf_grid.best_estimator_.predict(X_test)
print(f"調參後測試集準確率: {accuracy_score(y_test, y_pred_tuned):.4f}")

# 繪製完整 13 個特徵之重要性排序
best_rf = rf_grid.best_estimator_
feature_importance = best_rf.feature_importances_
sorted_idx = np.argsort(feature_importance)[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(len(features_extended)), feature_importance[sorted_idx], color='teal')
plt.xticks(range(len(features_extended)),
           np.array(features_extended)[sorted_idx], rotation=45, ha='right')
plt.xlabel('Features', fontsize=12)
plt.ylabel('Importance', fontsize=12)
plt.title('Feature Importance (Tuned Random Forest - 13 Features)', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
```

### 10.2 即時性（推論延遲）與模型體積評估

由第 7.2 節實測結果可見，所有 6 種模型的平均單樣本推論時間皆遠低於 1 ms（最快為 Logistic Regression `< 0.0001` ms 與 Decision Tree `0.0006` ms，最佳精度之 Gradient Boosting 亦僅 `0.0213` ms/sample，相當於單核心每秒可處理超過 46,000 筆量測點）。實務上可進一步以不同批次大小（Batch Size）與序列化工法測量實際硬體部署之延遲與磁碟佔用：

```python
import pickle
import os
import time

# 1. 單樣本與批量推論速度測試
batch_sizes = [1, 10, 100, 1000]
for model_name, model in trained_models.items():
    X_eval = X_test_scaled if model_name in models_scaled else X_test
    times_ms = []
    for bs in batch_sizes:
        X_batch = X_eval[:bs]
        t0 = time.perf_counter()
        _ = model.predict(X_batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / bs
        times_ms.append(round(elapsed_ms, 4))
    print(f"{model_name:24s} | ms/sample (bs={batch_sizes}): {times_ms}")

# 2. 序列化模型檔案大小比較
print("\n模型檔案大小比較:")
for model_name, model in trained_models.items():
    size_kb = len(pickle.dumps(model)) / 1024.0
    print(f"  {model_name:24s}: {size_kb:8.2f} KB")
```

### 10.3 工業級部署架構範本

**方案 A：階層式雙層監控架構（兼顧極速與超高精度）**
先以極快的 Gaussian NB（推論 `0.0013` ms/sample）進行初篩，僅當最大類別機率低於信心門檻（如 $0.85$ ）時，才送交第二層的 Random Forest 或 Gradient Boosting 精判：

```python
# 第一層：高速初篩（Gaussian NB，使用標準化特徵）
gnb_proba = trained_models['Gaussian Naive Bayes'].predict_proba(X_test_scaled)
final_pred = gnb_proba.argmax(axis=1)

uncertain_mask = gnb_proba.max(axis=1) < 0.85
if uncertain_mask.any():
    # 第二層：高精度複檢（Gradient Boosting，使用原始尺度特徵）
    final_pred[uncertain_mask] = trained_models['Gradient Boosting'].predict(X_test[uncertain_mask])

print(f"觸發第二層複檢比例: {uncertain_mask.mean()*100:.2f}%")
print(f"階層式系統整體準確率: {accuracy_score(y_test, final_pred):.4f}")
```

**方案 B：軟投票集成架構（注意尺度一致性與機率輸出設定）**
若將需標準化的 SVM 與無須標準化的樹模型整合於同一個 `VotingClassifier`，必須將 SVM 封裝於 `Pipeline` 內並顯式啟用 `probability=True`，方能支援 `voting='soft'`：

```python
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import make_pipeline

voting_clf = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=30,
                                      min_samples_split=5, min_samples_leaf=2, random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                          max_depth=5, min_samples_split=5, random_state=42)),
        ('svc', make_pipeline(StandardScaler(),
                              SVC(kernel='rbf', C=10.0, gamma='scale',
                                  probability=True, random_state=42)))
    ],
    voting='soft',
    weights=[2, 3, 1]
)

# voting_clf.fit(X_train, y_train)
# y_pred_voting = voting_clf.predict(X_test)
```

**方案 C：分級警報與線上增量更新（Gaussian NB `partial_fit`）**

```python
def generate_alerts(preds, probas, fault_names, th_high=0.90, th_low=0.60):
    """依據預測類別與最大後驗機率產出分級工業警報"""
    alerts = []
    for idx, (pred, proba) in enumerate(zip(preds, probas)):
        conf = float(proba.max())
        if pred == 0:
            status, action = 'Normal', 'Continue monitoring'
        elif conf >= th_high:
            status, action = 'High Priority Alert', 'Trigger protection / immediate inspection'
        elif conf >= th_low:
            status, action = 'Medium Priority Alert', 'Schedule inspection within 24 hours'
        else:
            status, action = 'Uncertain Detection', 'Manual engineer verification required'
        alerts.append({
            'Sample': idx, 'Fault Type': fault_names[pred],
            'Status': status, 'Confidence': round(conf, 4), 'Action': action
        })
    return alerts

# 線上增量學習示範（僅支援 partial_fit 的模型，如 GaussianNB）
gnb_online = GaussianNB()
gnb_online.fit(X_train_scaled, y_train)
for start in range(0, 100, 20):
    gnb_online.partial_fit(
        X_test_scaled[start:start+20], y_test[start:start+20], classes=np.arange(6)
    )
```

### 10.4 進階主題：不平衡處理、多輸出預測與閾值調整

1. **極端類別不平衡處理（SMOTE）**：若工廠現場正常樣本遠超故障樣本（例如 99:1），可於**訓練集內部**套用過度取樣（嚴禁對測試集進行重採樣以避免資料洩漏）：

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("重採樣後訓練集類別分布:\n", pd.Series(y_train_res).value_counts().sort_index())
```

2. **多輸出二元分類（直接預測 `[G, C, B, A]` 四元組）**：切分時務必使用原始資料列的索引（而非將類別編號 `y_train` 當作列索引）：

```python
from sklearn.multioutput import MultiOutputClassifier

indices = np.arange(len(data))
idx_train, idx_test = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=y
)

Y_multi = data[['G', 'C', 'B', 'A']].values
multi_rf = MultiOutputClassifier(
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
)
multi_rf.fit(X[idx_train], Y_multi[idx_train])
Y_multi_pred = multi_rf.predict(X[idx_test])

for i, col in enumerate(['G', 'C', 'B', 'A']):
    acc = accuracy_score(Y_multi[idx_test, i], Y_multi_pred[:, i])
    print(f"標籤 {col} 獨立準確率: {acc:.4f}")
```

3. **決策閾值調整以保障高召回率**：對二元任務或單一關鍵故障（例如 `LLLG` 接地故障），在所有滿足 $\mathrm{TPR} \ge \mathrm{target\_recall}$ 的候選閾值中，應挑選**最大閾值**（因為閾值越高、誤報越少、精確率越高）：

```python
from sklearn.metrics import roc_curve

target_cls = 5  # 以 LLLG (Class 5) 為例
y_binary = (y_test == target_cls).astype(int)
best_model = trained_models[best_model_name]
X_eval = X_test_scaled if best_model_name in models_scaled else X_test
y_proba = best_model.predict_proba(X_eval)[:, target_cls]

fpr, tpr, thresholds = roc_curve(y_binary, y_proba)
target_recall = 0.99
valid_mask = (tpr >= target_recall) & np.isfinite(thresholds)

if valid_mask.any():
    # 取滿足目標召回率的「最高閾值」，以同時最大化精確率
    optimal_threshold = thresholds[valid_mask].max()
    y_bin_pred = (y_proba >= optimal_threshold).astype(int)
    prec = precision_score(y_binary, y_bin_pred, zero_division=0)
    rec = recall_score(y_binary, y_bin_pred, zero_division=0)
    print(f"目標召回率 >= {target_recall:.2f} -> 建議閾值: {optimal_threshold:.4f}, "
          f"實測 Recall: {rec:.4f}, Precision: {prec:.4f}")
```

---

## 11. 工業部署建議與總結

### 11.1 場景導向之模型選型策略

綜合實驗二（完整 13 特徵）之準確率、訓練時間、推論延遲與維護需求，建議依部署場景選擇模型：

| 工業應用場景 | 推薦模型 | 實測準確率 | 訓練時間 | 推論速度 (ms/sample) | 選型理由 |
|-------------|---------|:---:|:---:|:---:|------|
| **關鍵設備保護與離線精準診斷** | **Gradient Boosting** | 99.75% | 54.46 s | 0.0213 | 最高精度、LLL/LLLG 零混淆、正常與故障二元檢出率 100% |
| **一般工業監控（平衡最佳）** | **Random Forest** | 99.68% | 0.58 s | 0.0604 | 精度僅差 0.07%，但訓練速度快 **93 倍**，定期重訓練成本極低 |
| **邊緣計算／嵌入式控制器** | **Decision Tree** | 99.11% | 0.07 s | 0.0006 | 模型極輕量、可轉譯為 MCU/PLC `if-else` 規則且完全可解釋 |
| **高頻串流與線上增量更新** | **Gaussian Naive Bayes** | 89.13% | 0.003 s | 0.0013 | 訓練幾乎零延遲，原生支援 `partial_fit()` 適應工況緩慢漂移 |
| **高速初篩 + 精準複檢** | **階層式（GNB + GB/RF）** | > 99.5% | 混合 | 極低平均延遲 | 高信心樣本即時放行，僅不確定樣本交由集成樹複判 |

### 11.2 本案例核心實證結論

1. **嚴格核對標籤是成功建模的第一步**：實際資料中 `Normal`（`[0, 0, 0, 0]`）佔 30.09%（2,365 筆），`LL`（B-C 相間）編碼為 `[0, 1, 1, 0]`（1,004 筆）；任何標籤映射檢查疏忽都會直接導致類別錯位與錯誤結論。
2. **物理特徵工程創造決定性突破**：在嚴格控制變因條件下，加入 7 個非冗餘物理衍生特徵使最佳模型（Gradient Boosting）準確率由 **87.41%** 躍升至 **99.75%**（**+12.33%**），6 種模型平均提升 **+13.98%**，並將基線中全部 **198 筆** `LLL ↔ LLLG` 混淆錯誤 **100.0% 徹底歸零**。
3. **精準理解資料與演算法的交互作用**：
   - 線電壓受 KVL 約束恆有 $V_0 \equiv 0$ （ $\max |V_0| = 1.53 \times 10^{-8}$ ），真正突破點來自零序電流 $I_0$ 與均方根／不平衡度特徵。
   - 軸對齊切分的樹模型能直接鎖定 $I_0$ 的極窄判別區間（ $[0.6632, 0.7304]$ A），而全域等向的 RBF-SVM 在標準化空間下因帶寬僅 $5.67 \times 10^{-4}$ 標準差而無法受惠（維持 83.98%）。
4. **全面滿足工業即時性門檻**：所有模型單樣本推論均小於 0.4 ms（樹模型僅 0.0006 ～ 0.0604 ms），可無縫整合至高頻電力監控與化工公用系統預警平台。

### 11.3 後續改進方向

1. **時序視窗特徵**：針對連續採樣波形加入滑動視窗均值、斜率與快速傅立葉轉換（FFT）諧波特徵，以強化暫態階段 `LLG`（本案僅存之 4 筆誤判）的分辨能力。
2. **特徵尺度最佳化（改善 SVM）**：對 $I_0$ 進行對數壓縮轉換（ $\mathrm{sign}(I_0) \cdot \ln(1 + |I_0|)$ ）或改用非線性尺度轉換後，再配合 $(C, \gamma)$ 網格搜尋評估 RBF-SVM 潛力。
3. **未知故障異常偵測**：結合 Isolation Forest 或 One-Class SVM 建立開集（Open-Set）監控機制，防範訓練集未見過的新型複合故障。
4. **可解釋 AI（XAI）導入**：導入 SHAP（SHapley Additive exPlanations）為每一次警報提供逐樣本特徵貢獻度報告，提升現場儀電工程師對模型的信任度。

### 11.4 關鍵學習要點

完成本單元案例後，你應已掌握：
- **資料核驗能力**：從原始多標籤欄位核對編碼並驗證資料物理合理性（如 KVL 驗證 $V_0 \equiv 0$ ）。
- **幾何診斷能力**：透過相關矩陣與 PCA 軌跡判讀，在建模前預判線性可分性與類別重疊瓶頸。
- **科學實驗設計**：運用控制變因對比實驗（6 特徵 vs. 13 特徵）客觀量化特徵工程價值。
- **演算法機制洞察**：理解線性模型、核方法、貝氏模型與集成樹模型在面對極窄物理閾值時的本質差異。
- **工業部署思維**：在準確率、訓練成本、推論延遲、可解釋性與安全風險間做出工程權衡。

### 11.5 課程練習建議

1. **完整復現與擴展**：下載 `classData.csv` 並執行對應 Notebook，嘗試僅加入單一特徵 $I_0$ （6 → 7 特徵），觀察準確率提升中有多少比例直接歸功於 $I_0$ 。
2. **挽救 SVM 表現**：嘗試將 $I_0$ 套用 $\mathrm{sign}(I_0) \cdot \ln(1 + |I_0|)$ 或分位數轉換（`QuantileTransformer`）後重新訓練 RBF-SVM，驗證準確率是否能突破 95%。
3. **實作階層式監控系統**：調整第 10.3 節階層架構的信心閾值（如 $0.70, 0.85, 0.95$ ），繪製「二次複檢比例 vs. 整體準確率」權衡曲線。
4. **撰寫技術報告**：以化工廠高壓配電室保護為情境，完成一份包含誤差風險評估與模型重訓練觸發規則的部署建議書。

---

## 參考文獻

1. Kaggle Dataset: *Electrical Fault Detection and Classification*  
   https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification/
2. scikit-learn Documentation: *Supervised Learning*  
   https://scikit-learn.org/stable/supervised_learning.html
3. Jamil, M., Sharma, S. K., & Singh, R. (2015). Fault detection and classification in electrical power transmission system using artificial neural network. *SpringerPlus*, 4, 334.  
   https://springerplus.springeropen.com/articles/10.1186/s40064-015-1080-x
4. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
5. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Electrical Fault Detection and Classification 電氣故障檢測與分類
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
