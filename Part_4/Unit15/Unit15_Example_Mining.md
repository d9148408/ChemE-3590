# Unit15_Example | Mining Flotation Process：以 DNN 預測矽石濃度（% Silica Concentrate）

本附錄提供一個「礦業浮選過程品質預測」的真實工業資料案例，讓學生透過完整流程練習以 **DNN（MLP）模型**預測 **矽石濃度（% Silica Concentrate）**。資料來源與背景可參閱 Kaggle：`https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process`。

---

## 1. 案例背景：為什麼要預測矽石濃度？

### 1.1 浮選過程基礎理論（Froth Flotation）

浮選法（Froth Flotation）是礦物加工中最重要的分離技術之一，廣泛應用於鐵礦、銅礦、金礦等金屬礦物的富集過程。其基本原理是利用礦物表面物理化學性質的差異，特別是**疏水性（hydrophobicity）**的不同，在氣泡作用下實現有價礦物與脈石的分離。

#### 1.1.1 浮選基本原理

浮選過程涉及三相系統：固相（礦物顆粒）、液相（礦漿）、氣相（氣泡）。

**Young 方程（Young's Equation）**描述了固-液-氣三相接觸角的力平衡關係：

$$
\gamma_{SG} = \gamma_{SL} + \gamma_{LG} \cos\theta
$$

其中：
- $\gamma_{SG}$ ：固-氣界面張力
- $\gamma_{SL}$ ：固-液界面張力
- $\gamma_{LG}$ ：液-氣界面張力
- $\theta$ ：接觸角

**浮選判據**：
- $\theta < 90^\circ$ ：親水性礦物，不易浮選
- $\theta > 90^\circ$ ：疏水性礦物，易於浮選

#### 1.1.2 浮選藥劑系統

浮選過程需要添加多種藥劑來調控礦物表面性質：

1. **捕收劑（Collector）**：
   - 作用：增強待上浮礦物的疏水性（在鐵礦反浮選中為**矽石脈石** $\mathrm{SiO}_2$ ）
   - 本案例使用：**胺類（Amina）**
   - 機制：選擇性吸附在矽石脈石表面，形成疏水膜，使其附著於氣泡而上浮移除

2. **抑制劑（Depressant）**：
   - 作用：抑制非上浮礦物的浮選（在鐵礦反浮選中為**有價鐵礦物**，如赤鐵礦 $\mathrm{Fe}_2\mathrm{O}_3$ ）
   - 本案例使用：**澱粉（Starch）**
   - 機制：選擇性吸附在鐵礦物表面形成親水膜，防止鐵礦物隨氣泡上浮，使其留在底流成為鐵精礦

3. **pH 調整劑**：
   - 作用：控制礦漿 pH 值，影響藥劑效果
   - 影響：礦物表面電荷、藥劑解離度

#### 1.1.3 鐵礦反浮選工藝

本案例採用**反浮選（Reverse Flotation）**工藝：

- **目標**：浮選出脈石（SiO₂），鐵礦物留在底流
- **優勢**：適合處理高矽低品位鐵礦石
- **關鍵指標**：
  - **鐵精礦品位**：% Iron Concentrate（越高越好）
  - **矽石含量**：% Silica Concentrate（越低越好，本案例預測目標）

### 1.2 工業軟測器的重要性

在實際生產中，矽石濃度的測量面臨以下挑戰：

1. **分析延遲**：實驗室分析通常需要 1-2 小時
2. **採樣頻率低**：通常每小時採樣一次
3. **成本高昂**：需要專業分析設備與人員
4. **滯後控制**：無法即時調整操作參數

因此，建立 **資料驅動的軟測器（Soft Sensor）**可以：

- **即時預測**：每分鐘甚至每 20 秒更新預測值
- **提前預警**：在品質惡化前調整藥劑用量、pH 值等
- **降低成本**：減少實驗室分析頻率
- **環境效益**：降低矽石含量 → 減少尾礦排放 → 提高資源利用率

### 1.3 預測問題定義

本案例為 **監督式回歸問題** ：

$$
\hat{y} = f(\mathbf{x}), \quad \mathbf{x} \in \mathbb{R}^{d}, \quad y \in \mathbb{R}
$$

其中：
- $y$ ：% Silica Concentrate（矽石濃度，目標變數）
- $\mathbf{x}$ ：輸入特徵向量，原始維度 $d = 21$ （進料品質、藥劑流量、礦漿性質與浮選柱操作變數），經 1 小時滯後特徵工程（Lag 1–6）後擴展為 $d = 147$ 維特徵向量
- $f(\cdot)$ ：待學習的映射函數（本案例使用 DNN）

---

## 2. 資料集與欄位

### 2.1 資料來源

資料檔案位於本課程資料夾：

- 資料檔：`Part_4/Unit15/data/mining/MiningProcess_Flotation_Plant_Database.csv`

**資料特性**：
- 時間範圍：2017 年 3 月至 9 月
- 總筆數：737,453 筆
- 採樣頻率：部分變數每 20 秒採樣，部分每小時採樣
- 格式：CSV 檔案，使用**逗號作為小數點**（歐洲格式）

### 2.2 欄位說明

資料共有 24 個欄位（1 個時間戳記 + 21 個輸入特徵 + 2 個精礦品質輸出欄位）：

#### 2.2.1 時間戳記

| 欄位 | 說明 |
|------|------|
| `date` | 日期時間（格式：YYYY-MM-DD HH:MM:SS）|

#### 2.2.2 進料品質（Feed Quality）

| 欄位 | 說明 | 單位 | 物理意義 |
|------|------|------|----------|
| `% Iron Feed` | 進料鐵品位 | % | 原礦中鐵的含量 |
| `% Silica Feed` | 進料矽石含量 | % | 原礦中 SiO₂ 的含量 |

這兩個變數是**最重要的前置指標**，直接反映原礦品質。

#### 2.2.3 藥劑流量（Reagent Flows）

| 欄位 | 說明 | 單位 | 作用 |
|------|------|------|------|
| `Starch Flow` | 澱粉流量 | m³/h | 抑制劑，抑制鐵礦物上浮使其留於底流 |
| `Amina Flow` | 胺類流量 | m³/h | 捕收劑，促進矽石脈石上浮移除（反浮選） |

藥劑用量直接影響浮選效果，是**可控操作變數**。

#### 2.2.4 礦漿性質（Ore Pulp Properties）

| 欄位 | 說明 | 單位 | 物理意義 |
|------|------|------|----------|
| `Ore Pulp Flow` | 礦漿流量 | t/h | 處理量 |
| `Ore Pulp pH` | 礦漿 pH 值 | - | 影響藥劑效果與礦物表面電荷 |
| `Ore Pulp Density` | 礦漿濃度（密度） | g/cm³（或 kg/L） | 固液比（數值介於 1.52–1.85），影響顆粒與氣泡碰撞機率 |

#### 2.2.5 浮選柱操作變數（Flotation Column Variables）

浮選柱共有 7 個（Column 01 ~ Column 07），每個柱有兩個監測變數：

| 變數類型 | 欄位範例 | 說明 | 單位 |
|---------|---------|------|------|
| **液位** | `Flotation Column 01 Level` | 浮選柱液位（數值約 150–860） | mm |
| **氣流** | `Flotation Column 01 Air Flow` | 充氣量 | Nm³/h |

共 14 個欄位（7 柱 × 2 變數）。

**物理意義**：
- **液位**：影響礦漿停留時間與分離效率
- **氣流**：提供氣泡，影響礦化效果

#### 2.2.6 目標變數（Target）

| 欄位 | 角色 | 說明 | 單位 | 目標 |
|------|------|------|------|------|
| `% Iron Concentrate` | 輔助輸出 | 鐵精礦品位 | % | 越高越好 |
| `% Silica Concentrate` | **主要目標** | 矽石濃度（雜質） | % | **越低越好** |

**注意**：
- `% Iron Concentrate` 與 `% Silica Concentrate` 高度負相關
- 本案例以 `% Silica Concentrate` 為預測目標
- 實務上也可建立多目標模型同時預測兩者

### 2.3 資料格式注意事項

> [!IMPORTANT]
> 資料格式的特殊性
> 
> - CSV 使用**逗號 `,`** 作為小數點（歐洲格式）
> - 讀取時需指定 `decimal=','` 參數
> - 部分欄位可能包含缺失值

**資料讀取程式碼片段**：
```python
import pandas as pd

df = pd.read_csv('data/mining/MiningProcess_Flotation_Plant_Database.csv', 
                 decimal=',',  # 歐洲格式：逗號為小數點
                 parse_dates=['date'])
```

### 2.4 資料品質與時間對齊（Data Quality & Resampling）

> [!IMPORTANT]
> 時間戳記重建與降採樣處理
> 
> 本資料集的原始時間欄位與採樣頻率存在以下特性：
> - 原始 CSV 的 `date` 欄位僅精確到**整點小時**（共 4,097 個唯一小時），而每個小時內實際包含 180 筆**每 20 秒**採樣的高頻製程感測器資料
> - 實驗室分析結果（目標變數 `% Silica Concentrate` 與 `% Iron Concentrate`）與進料品位為**每 1 小時**量測一次，並在該小時內的 180 筆紀錄中重複填入相同數值
> 
> 因此 Notebook 採用以下**時間對齊與 10 分鐘降採樣（Resampling）策略**：
> 1. 依據每小時的 20 秒採樣間隔重建精確的 `DatetimeIndex`（`freq='20s'`）
> 2. 使用 `df.resample('10min').mean()` 將所有數據統一降採樣為 10 分鐘間隔（共得 26,490 筆時間網格），平滑高頻感測器雜訊並大幅減少冗餘紀錄
> 3. 針對工廠停機或資料紀錄中斷造成的空白時段（1,908 筆全欄位缺失），先刪除目標變數缺失的樣本（保留 24,582 筆），再對特徵欄位執行前向填充（`ffill`）與均值填補確保無遺漏值

---

## 3. EDA 與特徵直覺

### 3.1 目標變數分佈分析

在進行建模前，先了解目標變數 `% Silica Concentrate` 的分佈特性。

#### 3.1.1 統計特性（Notebook 輸出）

![Target distribution](outputs/P4_Unit15_Example_Mining/figs/target_hist.png)

**基本統計量**：
- 樣本數：24,582
- 平均值：2.327%
- 中位數：2.000%
- 標準差：1.126%
- 最小值：0.600%
- 第一四分位數（Q1）：1.440%
- 第三四分位數（Q3）：3.010%
- 最大值：5.530%
- 分佈特徵：右偏（right-skewed），大部分樣本集中在 1-3% 範圍

**物理解釋**：
- 正常操作下，矽石濃度應控制在 2% 以下
- 高於 3% 表示品質異常，需要調整操作
- 極端值（> 5%）可能來自設備故障或原礦品質劇變

### 3.2 相關性分析（Correlation Analysis）

#### 3.2.1 Pearson 相關係數

使用 Pearson 相關係數快速檢查各特徵與目標的線性關聯：

$$
\rho_{X,Y} = \frac{\mathrm{cov}(X,Y)}{\sigma_X \sigma_Y}
= \frac{\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i-\bar{x})^2}\sqrt{\sum_{i=1}^{n}(y_i-\bar{y})^2}}
$$

其中 $\rho \in [-1,1]$ ；越接近 $1$ 表示正相關越強，越接近 $-1$ 表示負相關越強。

> [!WARNING]
> 相關性的限制
> 
> - Pearson 相關係數僅能捕捉**線性關係**
> - 相關不等於因果（correlation ≠ causation）
> - 可能存在非線性關係但相關係數為零
> - DNN 的優勢正是能捕捉這些非線性與交互作用

![Correlation with target](outputs/P4_Unit15_Example_Mining/figs/corr_bar.png)

**圖表說明**：上圖展示了原始 21 個特徵與目標變數（`% Silica Concentrate`）的 Pearson 相關係數（圖表上方紅色長條為負相關，下方藍色長條為正相關）。條形圖清楚顯示：
- **正相關最強**：`Amina Flow` (+0.161)——在反浮選中理論上增加捕收劑可促進矽石上浮移除，但歷史數據呈現正相關，反映的是**現場回饋控制效應**（當原礦矽石偏高或精礦矽含量超標時，操作員會主動調高胺類流量來補救），這正是「相關不等於因果」的典型工業範例
- **負相關最強**：浮選柱氣流（`Column 01 / 03 Air Flow`，約 -0.219），顯示增加充氣量有助於提升矽石浮選效率、降低精礦矽含量
- **整體相關性偏弱**：絕大多數特徵的相關係數絕對值 < 0.2，這暗示了兩個重要訊息：
  1. 單一特徵的線性關聯難以充分預測目標變數
  2. **需要引入時間滯後特徵**並搭配非線性模型來捕捉系統的動態響應

![Correlation heatmap](outputs/P4_Unit15_Example_Mining/figs/corr_heatmap.png)

**相關性熱力圖分析**：
上圖展示了與目標變數最相關的前 15 個輸入特徵之間的相關性矩陣（不含 `% Iron Concentrate` 與 `% Silica Concentrate` 兩個精礦輸出欄位）。從熱力圖中可以觀察到：

1. **原礦進料品質的強負相關**：
   - **`% Iron Feed` 與 `% Silica Feed`**：高達 **-0.97** 的極強負相關
   - 物理意義：原礦中鐵品位高 → 矽石雜質必然低（成分互補）

2. **同類浮選柱操作變數的高度共線性**：
   - **浮選柱氣流（Air Flow）**：`Column 01 Air Flow` 與 `Column 03 Air Flow` 相關係數高達 **+0.96**，`Column 02 Air Flow` 與兩者亦達 **+0.86 ~ +0.88**；`Column 06` 與 `Column 07 Air Flow` 達 **+0.91**
   - **浮選柱液位（Level）**：`Column 04`、`05`、`06`、`07` 的液位彼此呈現 **+0.64 ~ +0.80** 的中高度正相關
   - **藥劑與礦漿濃度**：`Amina Flow` 與 `Ore Pulp Density` 呈現 **+0.66** 的正相關

3. **實務提醒與建模啟示**：
   - 資料集中未納入的 `% Iron Concentrate` 與目標 `% Silica Concentrate` 在物理上高度負相關，因此本案例在分離特徵時已明確將其剔除，避免資料洩漏（Data Leakage）
   - 輸入特徵之間存在多重共線性，且單一特徵與目標的線性相關性普遍偏弱（ $|\rho| \le 0.22$ ），顯示需進一步引入時間滯後（Lag）特徵並採用具非線性表示能力的深度學習模型

### 3.3 時序特徵工程（Lag Features）

考量到礦業過程具有顯著的**時間滯後（Time Lag）**特性（例如：礦漿從進料口流到浮選柱需要時間，藥劑反應也需要時間），單純使用當前時刻的變數可能無法完全捕捉系統動態。

因此，我們引入了 **Lag Features（滯後特徵）**：

- **方法**：將關鍵變數（包含進料品質、藥劑流量、礦漿性質等所有數值特徵）的歷史值作為輔助特徵。
- **窗口大小**：取過去 1 至 6 個時間步長（Lag 1 ~ Lag 6）。
- **物理意義**：若資料已重取樣為 10 分鐘間隔，Lag 6 代表 1 小時前的狀態。這大約對應於大型浮選槽系統的整體停留時間（Residence Time），能捕捉**反饋延遲（Feedback Delay）**效應。

**程式碼實作概念**：
```python
# 建立 Lag 1 ~ Lag 6 特徵（使用 pd.concat 避免 DataFrame 碎片化）
lag_frames = [X]
for col in X.columns:
    lag_dict = {f'{col}_lag{i}': X[col].shift(i) for i in range(1, 7)}
    lag_frames.append(pd.DataFrame(lag_dict, index=X.index))

X_shift = pd.concat(lag_frames, axis=1).dropna()
```

這將特徵維度從原本的 21 個大幅擴增（21 × 7 = 147 個特徵，包括原始特徵與 Lag 1-6），提供了更豐富的時間動態資訊。

**實際執行結果**：
- 原始特徵數：21 個（移除 date 和兩個目標變數後）
- 加入 Lag 1-6 後：147 個特徵
- 最終樣本數：24,576 筆（移除前 6 個時間步的缺失值）

### 3.4 滯後前後之相關性分析比較

#### 3.4.1 無 Lag 特徵與含 Lag 特徵之相關係數對照

**無 Lag 特徵時的相關性分析**：

從原始 21 個特徵（未加入 Lag）與目標變數的相關性分析中，我們發現（按相關係數強弱排序）：

**正相關特徵（原始 21 個特徵中共有 7 個呈現正相關）**：

| 特徵 | 相關係數 | 物理意義 |
|------|---------|---------|
| `Amina Flow` | +0.161 | 胺類捕收劑流量（反浮選中促進脈石上浮，呈現現場回饋控制的正相關） |
| `% Silica Feed` | +0.073 | 進料矽石含量 |
| `Ore Pulp Density` | +0.048 | 礦漿濃度（密度） |
| `Flotation Column 02 Level` | +0.032 | 浮選柱 02 液位 |
| `Flotation Column 01 Level` | +0.018 | 浮選柱 01 液位 |
| `Flotation Column 03 Level` | +0.015 | 浮選柱 03 液位 |
| `Ore Pulp Flow` | +0.009 | 礦漿流量 |

**Top 10 負相關特徵**：

| 特徵 | 相關係數 | 物理意義 |
|------|---------|---------|
| `Flotation Column 01 Air Flow` | -0.219 | 浮選柱 01 氣流量（最強負相關） |
| `Flotation Column 03 Air Flow` | -0.219 | 浮選柱 03 氣流量 |
| `Flotation Column 05 Level` | -0.183 | 浮選柱 05 液位 |
| `Flotation Column 02 Air Flow` | -0.170 | 浮選柱 02 氣流量 |
| `Flotation Column 04 Level` | -0.167 | 浮選柱 04 液位 |
| `Flotation Column 07 Level` | -0.159 | 浮選柱 07 液位 |
| `Ore Pulp pH` | -0.148 | 礦漿 pH 值 |
| `Flotation Column 06 Level` | -0.119 | 浮選柱 06 液位 |
| `% Iron Feed` | -0.077 | 進料鐵品位（與矽石互補） |
| `Starch Flow` | -0.075 | 澱粉抑制劑流量 |

**關鍵觀察**：
- 原始特徵的相關性普遍較弱（最強僅 ±0.22）
- `% Silica Feed` 的相關性僅 +0.073，遠低於預期
- 這表明**需要時間滯後（Lag）特徵**來捕捉系統動態

---

**加入 Lag 1-6 特徵後的相關性分析**：

引入時間滯後特徵後，相關性模式發生顯著變化：

![Correlation with target (Lag features)](outputs/P4_Unit15_Example_Mining/figs/corr_bar_lag.png)

**圖表說明**：上圖展示了加入 Lag 1-6 特徵後，所有 147 個特徵與目標變數的相關係數。紅色表示負相關，藍色表示正相關。可以清楚看到：
- **浮選柱氣流系列**（特別是 `Column 01 / 03 Air Flow` 的 Lag 特徵）位於圖表**上半部**，呈現最強且一致的負相關（紅條）
- **胺類流量系列**（`Amina Flow` 及其 Lag 1-6）位於圖表**下半部**，呈現最明顯且一致的正相關（藍條）
- 時間滯後特徵保留了製程的歷史動態資訊，後續將驗證其對深度學習模型的預測增益

**Top 10 正相關特徵（含 Lag）**：

| 特徵 | 相關係數 | 變化說明 |
|------|---------|---------|
| `Amina Flow` | +0.161 | 當前時刻最重要 |
| `Amina Flow_lag1` | +0.156 | 10分鐘前 |
| `Amina Flow_lag2` | +0.152 | 20分鐘前 |
| `Amina Flow_lag3` | +0.148 | 30分鐘前 |
| `Amina Flow_lag4` | +0.145 | 40分鐘前 |
| `Amina Flow_lag5` | +0.141 | 50分鐘前 |
| `Amina Flow_lag6` | +0.137 | 60分鐘前（1小時前）|
| `% Silica Feed` | +0.073 | 當前時刻 |
| `% Silica Feed_lag1` | +0.071 | 10分鐘前 |
| `% Silica Feed_lag2` | +0.070 | 20分鐘前 |

**Top 10 負相關特徵（含 Lag）**：

| 特徵 | 相關係數 | 變化說明 |
|------|---------|---------|
| `Flotation Column 01 Air Flow_lag6` | -0.221 | **1小時前的氣流最關鍵** |
| `Flotation Column 01 Air Flow_lag5` | -0.221 | 50分鐘前 |
| `Flotation Column 01 Air Flow_lag4` | -0.221 | 40分鐘前 |
| `Flotation Column 01 Air Flow_lag3` | -0.221 | 30分鐘前 |
| `Flotation Column 01 Air Flow_lag2` | -0.221 | 20分鐘前 |
| `Flotation Column 03 Air Flow_lag6` | -0.221 | Column 03 氣流（1小時前）|
| `Flotation Column 03 Air Flow_lag5` | -0.221 | 50分鐘前 |
| `Flotation Column 03 Air Flow_lag4` | -0.220 | 40分鐘前 |
| `Flotation Column 03 Air Flow_lag3` | -0.220 | 30分鐘前 |
| `Flotation Column 03 Air Flow_lag2` | -0.220 | 20分鐘前 |

**重要發現**：

1. **Amina Flow 的滯後效應明顯**：
   - 從當前到 60 分鐘前的胺類流量都與目標顯著正相關
   - 相關性隨時間遞減（0.161 → 0.137），符合藥劑反應動力學
   - 這顯示藥劑效果需要時間累積

2. **浮選柱氣流的長時滯效應**：
   - **負相關最強的是 Lag 5-6（50-60分鐘前）的氣流量**
   - 這完美對應浮選系統的停留時間（≈1小時）
   - 物理意義：當前出料的品質，主要由1小時前進入系統時的氣流決定

3. **相關性整體仍偏弱**：
   - 即使加入 Lag，最強相關性僅 ±0.22
   - 這證實了**非線性關係與複雜交互作用**的存在
   - 正是 DNN 能夠發揮優勢的地方

**弱相關特徵（ $|\rho| < 0.2$ ）**：

| 特徵類型 | 代表特徵 | 相關係數範圍 | 重要性說明 |
|---------|---------|-------------|-----------|
| 藥劑流量 | `Starch Flow`, `Amina Flow` | ±0.10 ~ 0.15 | **非線性與閾值效應**：弱線性相關 ≠ 不重要。藥劑效果通常呈現 S 型曲線（Sigmoid），存在最佳用量區間。過低無效，過高飽和甚至反效果。此外，澱粉與胺類存在協同作用（synergistic effect），需透過非線性模型（如 DNN）捕捉。 |
| 浮選柱變數 | `Column XX Level/Air Flow` | < 0.15 | **局部優化變數**：這些變數對精細調控重要，但對整體品質的線性貢獻有限。其效果可能透過與其他變數的交互作用體現（例如：液位 × 氣流 → 氣泡尺寸分佈）。 |

#### 3.4.2 相關性熱力圖分析（含 Lag 特徵）

![Correlation heatmap with lag](outputs/P4_Unit15_Example_Mining/figs/corr_heatmap_lag.png)

**熱力圖深度解讀**（加入 Lag 1-6 後的 Top 15 特徵）：

此圖展示了加入時間滯後特徵（Lag 1-6）後，與目標變數相關係數絕對值最強的前 15 個特徵之間的相關性矩陣。從實際執行結果可知，這 15 個特徵全數來自浮選柱氣流與液位變數：

**Top 15 特徵組成**（依 $|\rho|$ 排序）：
- **`Flotation Column 01 Air Flow` 系列**：原值及 `lag1` ~ `lag6`（共 7 個特徵，相關係數約 -0.219 ~ -0.221）
- **`Flotation Column 03 Air Flow` 系列**：原值及 `lag1` ~ `lag6`（共 7 個特徵，相關係數約 -0.219 ~ -0.221）
- **`Flotation Column 05 Level`**：當前時刻液位（1 個特徵，相關係數約 -0.183）

**關鍵觀察**：

1. **浮選柱氣流的強烈時間自相關**：
   - 熱力圖左上角 14 × 14 區塊呈現深紅色（相關係數介於 **0.93 ~ 1.00**），顯示 `Column 01` 與 `Column 03` 的氣流量在相鄰時間步之間高度自相關，且兩根浮選柱的操作高度連動
   - **物理意義**：工業浮選柱的充氣量控制具連續性與操作慣性，不會在短時間內劇烈跳變

2. **浮選柱氣流的長時滯效應**：
   - `Flotation Column 01/03 Air Flow` 的 `lag5`、`lag6`（50–60 分鐘前）與目標的負相關強度略高於當前時刻
   - **物理解釋**：這對應浮選系統約 1 小時的平均停留時間（Residence Time），當前精礦品質反映的是約 1 小時前進入浮選柱時的操作狀態

3. **液位與氣流的獨立性**：
   - `Flotation Column 05 Level`（最右欄／最底列）與 `Column 01/03 Air Flow` 系列的相關係數僅約 **-0.07 ~ -0.10**，彼此幾乎線性獨立，可提供互補的操作資訊

4. **多重共線性（Multicollinearity）的雙面性**：
   - **挑戰**：同一變數的不同 Lag 高度相關（ $\rho > 0.93$ ），對傳統線性迴歸會造成係數估計不穩定
   - **機會**：對 DNN 而言，隱藏層可自動將高維共線的滯後特徵壓縮為低維動態表徵（例如變化率、平滑趨勢），而 Random Forest 則透過隨機特徵抽樣降低共線性影響

**深入解讀**：

**為何藥劑流量線性相關弱，但實際很重要？**

這是浮選化學的典型特徵。藥劑效果遵循 **Langmuir 吸附等溫線** ：

$$
\Gamma = \Gamma_{\max} \frac{KC}{1 + KC}
$$

其中：
- $\Gamma$ ：表面吸附量
- $\Gamma_{\max}$ ：飽和吸附量
- $K$ ：吸附平衡常數
- $C$ ：藥劑濃度

此非線性關係導致：
- **低濃度區**：吸附量與濃度近似線性（ $\Gamma \approx \Gamma_{\max} KC$ ）
- **高濃度區**：吸附飽和，增加用量無效（ $\Gamma \approx \Gamma_{\max}$ ）
- **最佳區間**：通常在曲線拐點附近

因此，Pearson 相關係數（線性指標）無法充分反映藥劑的實際重要性。

**為何 DNN 可能優於線性模型？**

從相關性分析可預期：
1. **非線性關係豐富**：藥劑效果、流量-效率權衡等
2. **交互作用複雜**：pH × 藥劑、液位 × 氣流等
3. **閾值效應明顯**：藥劑用量、處理量等存在最佳區間

這些特性正是 DNN 的優勢所在，我們將在後續建模中驗證。

### 3.5 缺失值分析

> [!NOTE]
> 缺失值檢查與處理策略（Notebook 實測結果）
> 
> 經 10 分鐘重取樣為 26,490 筆規則時間網格後，統計顯示**全部 24 個欄位皆同步出現 1,908 筆缺失值（佔比 7.20%，總計 45,792 個缺失格）**。這代表缺失並非單一感測器隨機漏測，而是工廠停機或資料紀錄中斷造成的整段時間空窗。
> 
> **處理方法**：
> 1. **刪除法**：直接刪除目標變數 `% Silica Concentrate` 缺失的 1,908 個空白時段，保留 24,582 筆有效紀錄（刪除後實際缺失值已歸零）
> 2. **防禦性插補**：為確保部署或不同資料切分下無殘留缺漏，程式碼仍依序對特徵欄位執行前向填充（`ffill`）與均值插補作為防護機制

---

## 4. 建模流程：清理、切分、標準化

### 4.1 資料預處理策略

#### 4.1.1 缺失值處理

**步驟**：
1. 刪除目標變數 `% Silica Concentrate` 缺失的 1,908 個空白時段（保留 24,582 筆）
2. 對特徵變數進行前向填充（Forward Fill）
3. 若仍有殘留缺失，使用均值進行防禦性插補（本案例在步驟 1 刪除空白時段後缺失數已歸零，不影響後續切分獨立性）

#### 4.1.2 資料切分

**切分比例**：70% / 15% / 15%（Train / Valid / Test）

```python
from sklearn.model_selection import train_test_split

# 第一次切分：分離 Train set (70%) 與暫存集 (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X_shift, y2, test_size=0.30, shuffle=True, random_state=SEED
)

# 第二次切分：將剩餘 30% 平分為 Validation (15%) 與 Test (15%)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, shuffle=True, random_state=SEED
)
```

**實際切分結果**：
- 訓練集：17,203 筆（70.0%），形狀：`(17203, 147)`
- 驗證集：3,686 筆（15.0%），形狀：`(3686, 147)`
- 測試集：3,687 筆（15.0%），形狀：`(3687, 147)`

![Split Distribution](outputs/P4_Unit15_Example_Mining/figs/split_dist.png)

由上圖 KDE 密度分佈比較可見，訓練集、驗證集與測試集的目標變數 `% Silica Concentrate` 分佈高度一致，確保評估結果具代表性。

> [!CAUTION]
> Data Leakage 的風險
> 
> **絕對不可**在切分前進行以下操作：
> - 標準化（會洩漏 test set 的統計資訊）
> - 特徵選擇（會根據全部資料選特徵）
> - 任何基於全資料集的轉換

#### 4.1.3 標準化（Standardization）

神經網路對特徵尺度敏感，標準化可加速收斂並提升性能。

**Z-score 標準化**：

$$
x' = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}
$$

**重要原則**： $\mu_{\text{train}}$ 與 $\sigma_{\text{train}}$ **必須只由訓練集估計**，再套用至驗證集與測試集。

**實際標準化結果**（僅在訓練集 `X_train` 上 fit，完全避免資料洩漏）：
- `X_train_scaled` 均值（前 5 個特徵）：均約為 `0`（數值誤差等級 $\sim 10^{-15}$ ）
- `X_train_scaled` 標準差（前 5 個特徵）：`[1.0, 1.0, 1.0, 1.0, 1.0]`
- `y_train` 均值：`2.3235`
- `y_train` 標準差：`1.1237`

**X 特徵標準化**：

```python
from sklearn.preprocessing import StandardScaler

# 只在訓練集上 fit
scaler_X = StandardScaler()
scaler_X.fit(X_train)

# Transform 所有資料集
X_train_scaled = scaler_X.transform(X_train)
X_valid_scaled = scaler_X.transform(X_valid)
X_test_scaled = scaler_X.transform(X_test)
```

**關於目標變數 $y$ 是否需要標準化**：

本案例中 `% Silica Concentrate` 的數值範圍約在 `0.6 ~ 5.5` 之間，尺度適中且接近單位數量級，因此 Notebook 實作中直接以**原始尺度的 `y_train`** 訓練 Random Forest 與 DNN（不需要額外的 `scaler_y`）。

> [!TIP]
> 進階補充：當目標變數數值極大（如數萬至數百萬）或極小時，才建議對 $y$ 進行標準化（`scaler_y.fit(y_train.values.reshape(-1, 1))`），並在推論預測後以 `scaler_y.inverse_transform()` 轉回原始物理單位。

---

## 5. Baseline 模型：Random Forest Regressor

### 5.1 為什麼選擇 Random Forest 作為 Baseline？

相較於線性模型（如 Ridge Regression），Random Forest 具有以下優勢：

1. **非線性建模能力**：可捕捉特徵間的非線性關係
2. **特徵交互作用**：自動學習特徵組合（例如 pH × 藥劑流量）
3. **魯棒性強**：對異常值與缺失值不敏感
4. **無需標準化**：基於樹的模型對特徵尺度不敏感
5. **特徵重要性**：可直接輸出特徵重要性排序

**為何不用 Ridge？**
- 本案例特徵間存在明顯的非線性與交互作用（藥劑配比、pH 效應等）
- Ridge 的線性假設過於簡化，可能無法充分反映 DNN 的優勢
- Random Forest 作為「強 baseline」更能凸顯 DNN 的價值

### 5.2 Random Forest 理論

#### 5.2.1 決策樹回歸（Decision Tree Regression）

單棵決策樹透過遞迴分割特徵空間，最小化節點內的變異數：

**分割準則（MSE Reduction）**：

$$
\text{Gain} = \text{MSE}_{\text{parent}} - \left(\frac{n_{\text{left}}}{n}\text{MSE}_{\text{left}} + \frac{n_{\text{right}}}{n}\text{MSE}_{\text{right}}\right)
$$

**預測值**：葉節點內樣本的平均值

$$
\hat{y}_{\text{leaf}} = \frac{1}{n_{\text{leaf}}}\sum_{i \in \text{leaf}} y_i
$$

#### 5.2.2 Random Forest 集成（Ensemble）

Random Forest 透過 **Bagging（Bootstrap Aggregating）** 與 **隨機特徵選擇** 構建多棵不相關的樹：

**演算法流程**：
1. 從訓練集中有放回抽樣（Bootstrap）生成 $B$ 個子集
2. 對每個子集訓練一棵決策樹
3. 每次分割時，隨機選擇 $m$ 個特徵（ $m \ll d$ ）
4. 最終預測為所有樹的平均值：

$$
\hat{y}_{\text{RF}} = \frac{1}{B}\sum_{b=1}^{B} \hat{y}_b(\mathbf{x})
$$

**優勢**：
- **降低變異數**：多棵樹的平均降低過擬合風險
- **提升泛化**：隨機性使樹之間不相關
- **穩定性**：對資料擾動不敏感

### 5.3 執行結果（Notebook 輸出）

**模型配置**：
- `n_estimators=100`（樹的數量）
- `max_depth=20`（最大深度，防止過擬合）
- `min_samples_split=10`（最小分割樣本數）
- `random_state=42`（可重現性）

**訓練集大小**：
- Training: 17,203 樣本（70.0%）
- Validation: 3,686 樣本（15.0%）
- Test: 3,687 樣本（15.0%）

#### 5.3.1 性能指標詳細分析

**Random Forest 性能**：

| 資料集 | MAE | RMSE | $R^2$ |
|--------|-----|------|----|
| **Training** | 0.2747 | 0.3746 | 0.8889 |
| **Validation** | 0.5253 | 0.7206 | 0.6010 |
| **Test** | 0.5174 | 0.7019 | 0.6067 |
| **All Data** | 0.3487 | 0.5000 | 0.8027 |

**關鍵觀察**：

1. **訓練集與測試集的性能差距**：
   - Training MAE (0.2747) vs Test MAE (0.5174)：差距約 1.88 倍
   - Training $R^2$ (0.8889) vs Test $R^2$ (0.6067)：下降 0.2822
   - **解釋**：Random Forest 在訓練集上表現優異，但在驗證集與測試集上出現明顯的泛化落差
   - Validation 與 Test 性能一致（ $R^2$ 均約 0.60），表示此配置已達到 Random Forest 的泛化瓶頸

2. ** $R^2 = 0.6067$ 的意義**：
   - 模型可解釋目標變異的 **60.7%**
   - 這是中等的表現，表示 Random Forest 捕捉了部分非線性關係，但仍有約 39.3% 的未解釋變異
   - 剩餘未解釋變異可能來自：
     - 測量誤差（實驗室分析精度限制）
     - 未觀測變數（如礦石礦物學特性、設備磨損狀態等）
     - 複雜的高維時序交互關係（Random Forest 難以充分捕捉）
     - 隨機擾動（操作波動、環境因素等）

3. **MAE = 0.5174% 的實務意義**：
   - 平均預測誤差約 0.52 個百分點
   - 考慮到目標變數平均值 2.33%，相對誤差約為 **22.2%**
   - 在工業應用中，這個精度：
     - 可用於初步的品質監控與趨勢判斷
     - 對於精確控制和決策支持仍有不足
     - 顯示需要更強大的模型（如 DNN）來提升精度

4. **RMSE vs MAE 的比較**：
   - RMSE (0.7019) / MAE (0.5174) ≈ 1.36
   - 略高於理想常態誤差分佈的比值 $\sqrt{\pi/2} \approx 1.25$ 
   - 表示存在部分較大誤差（尤其在高濃度異常操作區），整體誤差水平偏高

#### 5.3.2 Random Forest 的優勢與限制

**在本案例中的優勢**：

1. **自動捕捉非線性**：
   - 成功建模藥劑效果的非線性（Langmuir 吸附曲線）
   - 捕捉流量-效率的權衡關係

2. **特徵交互作用**：
   - 自動學習 pH × 藥劑濃度的協同效應
   - 發現液位 × 氣流對氣泡尺寸的影響

3. **魯棒性**：
   - 對異常值不敏感（基於分位數分割）
   - 對缺失值有一定容忍度

**限制**：

1. **外推能力有限**：
   - 樹模型無法預測超出訓練集範圍的值
   - 對於新的操作條件（如新的藥劑配比），預測可能不可靠

2. **高維交互的複雜度**：
   - 雖然可以學習特徵交互，但對於高階交互（三個以上特徵的組合）效率較低
   - DNN 在這方面可能有優勢

3. **平滑性不足**：
   - 預測函數是分段常數（piecewise constant）
   - 在決策邊界處可能出現突變
   - DNN 的連續激活函數提供更平滑的預測

**強 Baseline 的檢驗準則**：

在工業 AI 建模中，以 Random Forest 作為具挑戰性的基準可建立明確的模型升級判據：
- 若 DNN 無法超越 Random Forest，表示資料的非線性已被樹模型充分捕捉，無需引入額外複雜度；
- 若 DNN 顯著超越 Random Forest，則表示存在樹模型難以有效處理的模式（如高維共線滯後特徵的平滑非線性整合），從而客觀證明深度學習的實務價值。

---

## 6. DNN（MLP）回歸：理論與實作

### 6.1 MLP 的數學形式（前向傳播）

對於 $L$ 層的 MLP（最後一層為線性輸出），可寫成：

$$
\begin{aligned}
\mathbf{h}^{(0)} &= \mathbf{x} \\
\mathbf{z}^{(l)} &= \mathbf{W}^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)} \\
\mathbf{h}^{(l)} &= \phi(\mathbf{z}^{(l)}) \quad \text{for } l=1,\ldots,L-1 \\
\hat{y} &= \mathbf{W}^{(L)}\mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}
\end{aligned}
$$

其中 $\phi(\cdot)$ 常用 **ReLU**，而本案例實作中採用更平滑、能避免負半軸梯度完全為零的 **ELU（Exponential Linear Unit）**：

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad
\mathrm{ELU}(z) = \begin{cases} z, & z > 0 \\ \alpha (e^z - 1), & z \le 0 \end{cases} \quad (\text{預設 } \alpha = 1)
$$

### 6.2 損失函數與評估指標

**訓練損失**：均方誤差（MSE）

$$
\mathcal{L} = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

**評估指標**：

**MAE（平均絕對誤差）**

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

**RMSE（均方根誤差）**

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

** $R^2$ （決定係數）**

$$
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

### 6.3 反向傳播與優化

#### 6.3.1 反向傳播（Backpropagation）

透過鏈式法則計算梯度：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \delta^{(l)} (\mathbf{h}^{(l-1)})^{\top}
$$

其中 $\delta^{(l)}$ 為第 $l$ 層的誤差項。

#### 6.3.2 Adam 優化器

Adam（Adaptive Moment Estimation）結合 Momentum 與 RMSprop：

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t \\
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2 \\
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1-\beta_1^t} \\
\hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1-\beta_2^t} \\
\mathbf{w}_{t+1} &= \mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
$$

**超參數**：
- $\beta_1 = 0.9$ （一階動量）
- $\beta_2 = 0.999$ （二階動量）
- $\eta$ ：學習率（learning rate）
- $\epsilon = 10^{-8}$ （數值穩定項）

### 6.4 正則化技術

#### 6.4.1 Dropout

訓練時隨機丟棄神經元：

$$
\mathbf{h}_{\text{dropout}} = \mathbf{h} \odot \mathbf{m}, \quad m_i \sim \text{Bernoulli}(1-p)
$$

直覺：迫使網路不要過度依賴少數神經元，提高泛化能力。

#### 6.4.2 Early Stopping

監控驗證集損失，防止過擬合：

```python
if val_loss < best_val_loss:
    best_val_loss = val_loss
    save_model()
    patience_counter = 0
else:
    patience_counter += 1
    if patience_counter >= patience:
        restore_best_model()
        break
```

#### 6.4.3 Learning Rate Scheduling

**ReduceLROnPlateau**：當驗證損失停止改善時降低學習率

```python
if val_loss_improvement < threshold:
    patience_counter += 1
    if patience_counter >= patience:
        lr = lr * factor
```

### 6.5 模型架構設計

**基礎架構**（Baseline DNN）：

```python
model = Sequential([
    Dense(256, activation='elu', input_shape=(n_features,)),
    Dropout(0.1),
    Dense(128, activation='elu'),
    Dropout(0.1),
    Dense(64, activation='elu'),
    Dropout(0.1),
    Dense(32, activation='elu'),
    Dropout(0.1),
    Dense(1)  # 輸出層（線性激活）
])
```

**實際架構摘要**（從 Notebook 執行結果）：

```
Model: "sequential"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 dense (Dense)               (None, 256)               37,888    
 dropout (Dropout)           (None, 256)               0         
 dense_1 (Dense)             (None, 128)               32,896    
 dropout_1 (Dropout)         (None, 128)               0         
 dense_2 (Dense)             (None, 64)                8,256     
 dropout_2 (Dropout)         (None, 64)                0         
 dense_3 (Dense)             (None, 32)                2,080     
 dropout_3 (Dropout)         (None, 32)                0         
 dense_4 (Dense)             (None, 1)                 33        
=================================================================
Total params: 81,153
Trainable params: 81,153
Non-trainable params: 0
_________________________________________________________________
```

**架構亮點**：
- **輸入維度**：147（21個原始特徵 × 7個時間步）
- **隱藏層**：256 → 128 → 64 → 32（漸進式降維）
- **總參數量**：81,153 個可訓練參數
- **激活函數**：ELU（Exponential Linear Unit，比 ReLU 更平滑）
- **Dropout率**：0.1（較低的 dropout，因為數據量足夠大）

**訓練配置**：
- Optimizer: Adam (lr=0.001)
- Loss: MSE
- Batch size: 32
- Epochs: 500 (with early stopping)
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

### 6.6 執行結果（Notebook 輸出）

#### 6.6.1 學習率調度與損失曲線

![Learning Rate](outputs/P4_Unit15_Example_Mining/figs/learning_rate.png)

![Training curves](outputs/P4_Unit15_Example_Mining/figs/loss_curve.png)

**訓練配置與過程**：
- **動態學習率**：如上圖所示，模型使用了 `ReduceLROnPlateau` 回調函數。當驗證損失（Validation Loss）連續 10 個 epoch 不再下降時，學習率（Learning Rate）會自動減半（由初始 `1e-3` 於約第 90、127、148、170、192、218 epoch 依序階梯式降至 `5e-4`、`2.5e-4`、`1.25e-4` 等），有助於模型在收斂後期進行更精細的權重調整，尋找更優的局部最小值。
- **損失與 MAE 曲線**：左圖（MSE Loss）與右圖（MAE）皆呈現 Train 與 Valid 曲線同步下降，並在約第 90 epoch 首次降學習率時出現明顯階梯式改善；最終於第 **229 epoch** 觸發 `EarlyStopping`（`patience=20`），自動還原第 **209 epoch** 的最佳權重（此時 Valid MSE ≈ 0.203、Valid MAE ≈ 0.302），顯示模型收斂穩定、無嚴重過擬合。
- **補充說明（訓練曲線 vs 評估指標）**：右圖訓練結束時 Train MAE 顯示約 0.286，而下表評估階段的 Training MAE 為 0.1786，這是因為訓練過程中啟用了 `Dropout(0.1)` 隨機丟棄神經元以防過擬合，而在正式評估推論時會自動關閉 Dropout，因此評估階段的訓練誤差更低。

#### 6.6.2 性能比較：Random Forest vs DNN

我們比較了 Random Forest (RF) 與 DNN 在各個數據集上的表現。**結果顯示，在加入時間滯後特徵（Lag 1-6）後，DNN 模型明顯優於 Random Forest**，這驗證了深度學習在捕捉高維時序非線性關係方面的優勢。

| 資料集 | 指標 | Random Forest | DNN | 差異 / 改善 |
|:---|:---|---:|---:|---:|
| **Training** | MAE | 0.2747 | 0.1786 | DNN 優 35.0% |
| | RMSE | 0.3746 | 0.2434 | DNN 優 35.0% |
| | $R^2$ | 0.8889 | 0.9531 | +0.0642 |
| **Validation** | MAE | 0.5253 | 0.3016 | DNN 優 42.6% |
| | RMSE | 0.7206 | 0.4509 | DNN 優 37.4% |
| | $R^2$ | 0.6010 | 0.8437 | +0.2428 |
| **Test** | MAE | **0.5174** | **0.3084** | **DNN 優 40.39%** |
| | RMSE | **0.7019** | **0.4736** | **DNN 優 32.53%** |
| | $R^2$ | **0.6067** | **0.8210** | **+0.2142** |
| **All Data** | MAE | 0.3487 | 0.2166 | DNN 優 37.9% |
| | RMSE | 0.5000 | 0.3250 | DNN 優 35.0% |
| | $R^2$ | 0.8027 | 0.9166 | +0.1140 |

![Model Comparison - All Datasets](outputs/P4_Unit15_Example_Mining/figs/model_comparison_all_datasets.png)

**Test Set 詳細比較**：

$$
\mathrm{MAE\ Improvement} = \frac{0.5174 - 0.3084}{0.5174} \times 100\% = +40.39\%
$$

$$
\mathrm{RMSE\ Improvement} = \frac{0.7019 - 0.4736}{0.7019} \times 100\% = +32.53\%
$$

$$
\Delta R^2 = 0.8210 - 0.6067 = +0.2142
$$

**關鍵發現與深度分析**：

1. **DNN 在所有數據集上明顯優於 Random Forest**：

   從上表可以清楚看到：
   - **Training Set**：DNN 的 MAE (0.1786) 顯著優於 RF (0.2747)， $R^2$ (0.9531) 亦高於 RF (0.8889)
   - **Validation Set**：DNN 的 MAE (0.3016) 遠優於 RF (0.5253)， $R^2$ 達 0.8437（RF 為 0.6010）
   - **Test Set**：DNN 的 MAE (0.3084) 明顯優於 RF (0.5174)，**誤差降低 40.39%**； $R^2$ 達 **0.8210**（RF 為 0.6067，提升 **+0.2142**）
   - **All Data**：DNN 的 MAE (0.2166) 優於 RF (0.3487)， $R^2$ 達 0.9166（RF 為 0.8027）

   **重要觀察**：
   - 在 **Test Set**（最重要的泛化評估指標）上，**DNN 性能大幅領先**
   - DNN 在 Validation 與 Test 上表現高度一致（ $R^2$ 皆超過 0.82），顯示出穩健的泛化能力

2. **為何 DNN 在 Test Set 表現更好？**

   從數據分析可以得出以下結論：

   a) **時序特徵工程發揮關鍵作用**：
      - 引入 Lag 1-6 特徵後，特徵空間從 21 擴展到 147 維
      - 這些時序特徵包含了豐富的**動態資訊與滯留延遲關係**
      - DNN 的深層架構能更有效地整合這些共線且連續變化的滯後特徵
      - Random Forest 僅依賴軸對齊（axis-aligned）的單一特徵切分，在高維共線空間中表達效率較低

   b) **高階非線性交互作用**：
      - 浮選過程涉及複雜的物理化學反應：藥劑吸附、氣泡礦化、流體動力學
      - 這些過程存在**高階非線性交互**，例如：
        - pH × Amina Flow × 時間滯後 → 吸附效率
        - 液位 × 氣流 × 礦漿濃度 → 停留時間分佈
      - DNN 的多層連續激活（ELU）能平滑地近似這類高階交互關係

   c) **特徵空間的表示學習**：
      - 147 維特徵空間包含大量冗餘與高度相關資訊
      - DNN 透過隱藏層進行**自動特徵提取與降維**（256 → 128 → 64 → 32）
      - RF 僅基於原始特徵進行分段常數切割，無法進行線性組合與表徵壓縮

   d) **訓練集與測試集性能的一致性**：
      - DNN 在訓練集（ $R^2 = 0.9531$ ）與測試集（ $R^2 = 0.8210$ ）上皆表現優秀
      - RF 在驗證集與測試集上的 $R^2$ 僅約 0.60，相較訓練集（0.8889）落差明顯較大

3. **不同評估指標的一致結論**：

   在本案例中，**所有指標都指向同一結論：DNN 顯著優於 RF**：
   - **Test Set**：MAE 改善 40.39%、RMSE 改善 32.53%、 $R^2$ 提升 +0.2142
   - **All Data**：MAE 改善 37.9%、RMSE 改善 35.0%、 $R^2$ 提升 +0.1140

   這種**跨指標的一致優勢**（無論對等權重的 MAE、懲罰大誤差的 RMSE 或解釋變異比例的 $R^2$ ），充分證明了 DNN 在此高維動態製程中的優越性。

4. **泛化能力分析**：

   | 模型 | Train MAE | Test MAE | Gap | 泛化能力評估 |
   |------|-----------|----------|-----|-------------|
   | Random Forest | 0.2747 | 0.5174 | 0.2427 | 較弱（Train–Test 落差大）|
   | DNN | 0.1786 | 0.3084 | 0.1298 | 優秀（泛化能力顯著較強）|

   **觀察**：
   - DNN 的 Train–Test MAE gap (`0.1298`) 約僅為 RF (`0.2427`) 的一半
   - RF 在測試集上的 MAE 相較訓練集接近翻倍，而 DNN 在未見資料上仍維持約 0.31% 的高精度

5. **教學價值與模型選擇**：
   
   本案例清楚展示了：
   
   > [!IMPORTANT]
   > **時序特徵工程 + DNN 的成功要素**
   > 
   > 1. **時序特徵工程是關鍵**：引入 Lag 1-6 特徵使 DNN 性能飛躍
   > 2. **實證比較是必須的**：透過實驗驗證模型性能，而非假設
   > 3. **理解數據特性**：時序動態、高階交互、非線性關係 → DNN 優勢明顯
   > 4. **領域知識 + 機器學習**：浮選停留時間（1小時）→ Lag 6 特徵設計
   > 5. **多指標綜合評估**：MAE、RMSE、 $R^2$ 的一致性驗證模型真實性能
   
   這正是工業 AI 的核心理念：**領域知識驅動特徵工程，深度學習提取複雜模式**。

---

## 7. 模型診斷與視覺化分析

### 7.1 Parity Plot（真值 vs 預測值）

![Parity plot](outputs/P4_Unit15_Example_Mining/figs/parity_plot.png)

**圖表解讀**：

Parity plot（也稱為 scatter plot of predicted vs actual）是回歸模型最直觀的診斷工具。理想情況下，所有點應落在 45° 對角線（ $y = \hat{y}$ ）上。

**Random Forest（左圖）觀察**：

1. **整體分佈**：
   - 測試集 $R^2 = 0.6067$ ，點雲明顯較為發散，偏離 45° 對角線的幅度較大
2. **均值回歸偏差（Regression toward the mean）**：
   - **低濃度區（< 1.5%）**：預測值普遍偏高（點多落在對角線上方）
   - **高濃度區（> 3.5%）**：預測值明顯系統性低估（點多落在對角線下方），反映樹模型平均多棵決策樹葉節點時對極端區間的收縮效應

**DNN（右圖）觀察**：

1. **整體緊密收斂**：
   - 測試集 $R^2 = 0.8210$ ，點雲大幅收斂於 45° 對角線（ $y = \hat{y}$ ）兩側，肉眼即可明顯看出其預測精度遠勝左側的 Random Forest
2. **全濃度區間表現均衡**：
   - 在正常操作低濃度區（1–2.5%）預測極為緊密
   - 在高濃度區（3.5–5.5%）亦能準確追蹤上升趨勢，大幅改善 RF 的低估問題，僅少數極端異常點仍有離散

**實務應用建議**：

基於 parity plot 的觀察，建議：

- **正常操作範圍（< 3%）**：DNN 模型預測可信度高，可用於即時軟感測監控
- **異常範圍（> 4%）**：DNN 仍具良好趨勢預警能力，但應結合實驗室分析雙重確認
- **預警閾值設定**：建議設在 3%，超過此值應觸發人工檢查與操作調整

### 7.2 Residual Plot（殘差分析）

![Residual plot](outputs/P4_Unit15_Example_Mining/figs/residual_plot.png)

**殘差定義與意義**：

$$
r_i = y_i - \hat{y}_i
$$

殘差圖用於診斷模型假設的違反情況。理想的殘差圖應呈現：
- **隨機性**：無明顯模式或趨勢
- **零中心**：殘差圍繞 0 線對稱分佈
- **同方差性**：殘差的散布程度在不同預測值下保持一致

**Random Forest（左圖）診斷**：

1. **殘差散佈較寬**：
   - 殘差範圍橫跨約 -2.0% 至 +3.0%，整體離散程度明顯較大
2. **局部系統偏差**：
   - 在預測值 1.5–2.5% 區間可見大量點偏於 0 線下方（略微高估）或上方形成寬帶，反映 RF 對高維滯後特徵的擬合不足

**DNN（右圖）診斷**：

1. **高度集中於零線附近**：
   - 相較於 Random Forest，DNN 的殘差明顯收束於 $y = 0$ 紅虛線周圍（多數樣本落在 $\pm 0.5\%$ 以內），驗證無明顯系統性高估或低估
2. **隨機性與同方差性較佳**：
   - 不同預測濃度區間的殘差中心均維持在 0 附近，無明顯曲線趨勢
3. **極端離群值識別**：
   - 仍存在少數殘差超過 $\pm 1.5\%$ 的點，可能對應設備突發異常、原礦品質劇變或每小時實驗室採樣造成的階躍誤差，實務部署時應搭配離群值告警機制

**統計檢驗（理論補充）** ：

可進一步進行以下統計檢驗：

1. **Shapiro-Wilk 常態性檢驗** ：

$$
H_0: \text{殘差服從常態分佈}
$$

若 p-value > 0.05，則殘差近似常態，模型假設合理。

2. **Breusch-Pagan 同方差性檢驗** ：

$$
H_0: \text{殘差變異數為常數}
$$

用於正式檢驗是否存在異方差性。

3. **Durbin-Watson 自相關檢驗** （若為時序數據）：

$$
DW = \frac{\sum_{t=2}^{n}(r_t - r_{t-1})^2}{\sum_{t=1}^{n}r_t^2}
$$

檢驗殘差是否存在時間相關性。

### 7.3 預測分佈比較

![Distribution comparison](outputs/P4_Unit15_Example_Mining/figs/test_true_vs_pred_dist.png)

**分佈匹配度分析**：

此圖比較測試集真實值（True，粉紅色）與模型預測值（Predicted，黃褐色）的直方圖分佈。良好的模型應使兩個分佈高度重疊。

**Random Forest（左圖）**：

1. **峰值位移與過度收縮**：
   - 真實分佈峰值位於 1.2–1.5% 區間，但 Random Forest 的預測分佈明顯向右收縮並過度集中於 2.0% 附近
2. **雙側尾部嚴重低估**：
   - 在低濃度區（< 1.2%）與高濃度尾部（> 4.0%），預測頻率皆遠低於真實分佈
   - **實務影響**：在異常高矽濃度發生時，RF 容易錯失預警時機

**DNN（右圖）**：

1. **分佈形狀與右尾高度吻合**：
   - DNN 成功重現了真實目標的右偏分佈（right-skewed），主峰位置（約 1.3–1.6%）與高濃度尾部（3.0–5.2%）皆與真實分佈高度重疊
2. **更適合異常預警**：
   - 雖然在主峰處略微平滑集中，但整體分佈匹配度遠優於 Random Forest，能有效捕捉高矽異常事件

**Kolmogorov-Smirnov 距離（理論補充）**：

實務上可進一步計算 KS 統計量來量化預測分佈與真實分佈的差異：

$$
D = \max_x |F_{\text{true}}(x) - F_{\text{pred}}(x)|
$$

其中 $F$ 為累積分佈函數， $D$ 越小表示分佈越接近。

**分佈匹配的重要性**：

在不同應用場景中，分佈匹配的重要性不同：

| 應用場景 | 重要性 | 原因 |
|---------|-------|------|
| 點預測（Point Prediction） | 中 | 主要關注 MAE/RMSE |
| 不確定性量化（Uncertainty Quantification） | 高 | 需要正確的預測分佈 |
| 異常檢測（Anomaly Detection） | 高 | 尾部分佈的準確性至關重要 |
| 過程模擬（Process Simulation） | 高 | 需要複製真實的變異性 |

在本案例中，若目標是**異常預警**，則需要特別關注高濃度尾部的匹配度。

---

## 8. 特徵重要性分析

### 8.1 Permutation Importance 原理

**基本概念**：
1. 在測試集上計算模型的基準性能（例如 MAE）
2. 對每個特徵，隨機打亂（permute）該特徵的值
3. 重新計算性能，觀察性能下降幅度
4. 性能下降越多，表示該特徵越重要

**數學表述**：

對於特徵 $j$ ，其重要性定義為：

$$
\mathrm{Importance}_j = \mathrm{Score}_{\mathrm{original}} - \mathrm{Score}_{\mathrm{permuted}, j}
$$

其中 $\mathrm{Score}$ 可以是 $R^2$ 、負 MAE（`neg_mean_absolute_error`）等「越高越好」的指標。

**為何使用 Permutation Importance？**

相較於其他特徵重要性方法：

| 方法 | 優點 | 缺點 | 適用模型 |
|------|------|------|---------|
| **Permutation Importance** | 模型無關、考慮特徵交互 | 計算成本高 | 所有模型 |
| Gini Importance (RF) | 快速、內建 | 偏向高基數特徵 | 僅樹模型 |
| Coefficient (Linear) | 直觀、有方向性 | 僅限線性模型 | 線性模型 |
| SHAP | 理論嚴謹、局部解釋 | 計算極慢 | 所有模型 |

### 8.2 Random Forest 特徵重要性

![Random Forest Feature Importance](outputs/P4_Unit15_Example_Mining/figs/rf_feature_importance.png)

**Top 15 重要特徵分析**：

基於 Random Forest 的內建特徵重要性（Gini importance），**實際執行結果**顯示：

**Top 15 特徵排名**：

| 排名 | 特徵 | 重要性分數 | 物理意義 |
|:---:|------|--------:|---------|
| 1 | `Amina Flow` | 0.0552 | **當前胺類捕收劑流量最重要** |
| 2 | `Flotation Column 03 Air Flow_lag6` | 0.0234 | **60 分鐘前 Column 03 氣流** |
| 3 | `% Silica Feed_lag6` | 0.0219 | **60 分鐘前進料矽石含量** |
| 4 | `Ore Pulp pH_lag6` | 0.0192 | **60 分鐘前礦漿 pH 值** |
| 5 | `% Iron Feed_lag6` | 0.0186 | **60 分鐘前進料鐵品位** |
| 6 | `Flotation Column 07 Level` | 0.0177 | 當前浮選柱 07 液位 |
| 7 | `Flotation Column 04 Air Flow_lag6` | 0.0157 | 60 分鐘前 Column 04 氣流 |
| 8 | `Flotation Column 04 Air Flow_lag5` | 0.0144 | 50 分鐘前 Column 04 氣流 |
| 9 | `Amina Flow_lag1` | 0.0137 | 10 分鐘前胺類流量 |
| 10 | `% Iron Feed` | 0.0129 | 當前進料鐵品位 |
| 11 | `% Silica Feed` | 0.0129 | 當前進料矽石含量 |
| 12 | `Ore Pulp pH` | 0.0128 | 當前礦漿 pH 值 |
| 13 | `Amina Flow_lag6` | 0.0126 | 60 分鐘前胺類流量 |
| 14 | `Flotation Column 01 Air Flow_lag6` | 0.0119 | 60 分鐘前 Column 01 氣流 |
| 15 | `Flotation Column 03 Level` | 0.0114 | 當前浮選柱 03 液位 |

**第一梯隊（最核心影響因子）**：

1. **`Amina Flow`（重要性 = 0.0552）**：
   - **當前時刻的胺類捕收劑流量高居第一**，重要性分數遠超其餘特徵（超過第二名 2 倍以上）
   - 物理意義：反浮選中，胺類捕收劑直接決定脈石（SiO₂）的疏水化與上浮效率，精確控制胺類添加量是品質控制的首要任務

**第二梯隊（1 小時滯後特徵主導）**：

2–5. **`Flotation Column 03 Air Flow_lag6`、`% Silica Feed_lag6`、`Ore Pulp pH_lag6`、`% Iron Feed_lag6`**：
   - 前五名中第 2 至第 5 名**清一色為 `lag6`（60 分鐘前）特徵**！
   - 同時前 15 名中共有 7 個 `lag6` 與 1 個 `lag5` 特徵
   - **物理解釋**：浮選槽系統的整體滯留時間約 1 小時，1 小時前進入系統的原礦品位（`% Silica Feed_lag6`、`% Iron Feed_lag6`）、礦漿酸鹼度（`Ore Pulp pH_lag6`）與浮選柱充氣量共同決定了當前的精礦品質

**第三梯隊（當前進料與浮選柱操作條件）**：

6–15. **當前進料品質（`% Iron Feed`、`% Silica Feed` 排名第 10、11）與浮選柱液位**：
   - 當前 `% Silica Feed`（0.0129）的重要性明顯低於 1 小時前的 `% Silica Feed_lag6`（0.0219），再次驗證**滯後特徵工程的物理必要性**

**重要性分佈的啟示**：

1. **工藝控制與滯留原礦並重**：`Amina Flow`（可控藥劑流量）位居首位，顯示在實際操作區間內，藥劑調控與 1 小時前的原礦／操作條件共同主導精礦矽石含量
2. **時間結構的關鍵性**：若未加入 Lag 特徵，模型將遺失最核心的 1 小時滯留因果關係

### 8.3 DNN Permutation Importance

![DNN Permutation Importance](outputs/P4_Unit15_Example_Mining/figs/feature_importance.png)

基於測試集上的 Permutation Importance（評分指標為 `neg_mean_absolute_error`，代表打亂該特徵後造成的 MAE 上升量），**實際執行結果**如下：

**DNN Permutation Importance Top 15 排名**：

| 排名 | 特徵 | Permutation Importance | 物理意義 |
|:---:|------|--------:|---------|
| 1 | `Amina Flow` | 0.0976 | **當前胺類捕收劑流量（第一名）** |
| 2 | `% Silica Feed_lag6` | 0.0896 | **60 分鐘前進料矽石含量（第二名）** |
| 3 | `Ore Pulp pH` | 0.0716 | **當前礦漿 pH 值（第三名）** |
| 4 | `Amina Flow_lag6` | 0.0665 | 60 分鐘前胺類流量 |
| 5 | `Ore Pulp pH_lag6` | 0.0608 | 60 分鐘前礦漿 pH 值 |
| 6 | `Ore Pulp Density` | 0.0485 | 當前礦漿濃度 |
| 7 | `Flotation Column 01 Level` | 0.0478 | 當前浮選柱 01 液位 |
| 8 | `% Silica Feed_lag5` | 0.0428 | 50 分鐘前進料矽石含量 |
| 9 | `Amina Flow_lag1` | 0.0417 | 10 分鐘前胺類流量 |
| 10 | `Ore Pulp Density_lag6` | 0.0371 | 60 分鐘前礦漿濃度 |
| 11 | `Amina Flow_lag4` | 0.0326 | 40 分鐘前胺類流量 |
| 12 | `Flotation Column 03 Level_lag6` | 0.0312 | 60 分鐘前浮選柱 03 液位 |
| 13 | `Amina Flow_lag5` | 0.0302 | 50 分鐘前胺類流量 |
| 14 | `% Silica Feed_lag4` | 0.0301 | 40 分鐘前進料矽石含量 |
| 15 | `% Iron Feed` | 0.0300 | 當前進料鐵品位 |

**核心發現：藥劑、礦漿化學條件與滯後進料的高度耦合**

1. **`Amina Flow` 與 `% Silica Feed_lag6` 並列核心**：
   - `Amina Flow`（0.0976）高居第一，`% Silica Feed_lag6`（0.0896）緊追在後
   - **物理意義**：打亂 `Amina Flow` 或 1 小時前的進料矽含量，皆會使測試集 MAE 惡化近 0.09–0.10 個百分點，顯示「藥劑添加」與「1 小時前入料品質」是決定精礦矽含量的兩大核心支柱
2. **礦漿操作條件（`Ore Pulp pH`、`Ore Pulp Density`）重要性顯著提升**：
   - `Ore Pulp pH`（0.0716，第 3 名）、`Ore Pulp pH_lag6`（0.0608，第 5 名）與 `Ore Pulp Density`（0.0485，第 6 名）在 DNN 中名列前茅
   - 這反映 DNN 有效學到了 pH 值與礦漿濃度對胺類捕收劑吸附平衡（Langmuir 吸附非線性效應）的耦合影響
3. **多時間尺度的隱式時序整合**：
   - Top 15 中包含 `Amina Flow` 的原值與 `lag1`、`lag4`、`lag5`、`lag6`，以及 `% Silica Feed` 的 `lag4`、`lag5`、`lag6`
   - 顯示 DNN 正在整合 40–60 分鐘滯留窗口內的動態軌跡來預測當前精礦品質

**與 Random Forest 的對比分析**：

**一致性（跨模型穩健特徵）**：
1. **`Amina Flow` 皆為第一名**：兩種截然不同的模型一致判定胺類捕收劑流量是最關鍵的單一特徵
2. **`_lag6` 一小時滯後特徵主導**：`% Silica Feed_lag6`、`Ore Pulp pH_lag6`、`Amina Flow_lag6` 在兩模型中皆進入前 15 名，跨模型驗證了 1 小時滯留時間的物理機制

**差異性**：
1. **礦漿物化性質的權重**：DNN 更高度依賴 `Ore Pulp pH`、`Ore Pulp Density` 與多個 `Amina Flow` 滯後項，擅長捕捉平滑的非線性交互作用
2. **浮選柱變數偏好**：Random Forest 較偏向 `Flotation Column 03/04 Air Flow_lag6` 等氣流變數，而 DNN 則較倚重 `Column 01/03 Level` 與礦漿條件

**為何兩種模型的特徵重要性不完全一致？**

這是正常現象，原因包括：

1. **模型機制差異**：
   - Random Forest：基於遞迴軸對齊分割（Gini Importance），在高度共線特徵間會分散或偏重單一代表變數
   - DNN：基於梯度優化與連續非線性組合，Permutation Importance 直接衡量特徵對測試集泛化誤差的實質影響
2. **交互作用的捕捉方式**：
   - Random Forest：透過樹的分支結構隱式學習局部切分
   - DNN：透過隱藏層矩陣運算顯式整合高階耦合特徵

**實務建議**：

基於兩種模型的交叉驗證結果，建議：

1. **必須高精度即時監測的核心特徵**（兩模型一致高度重視）：
   - `Amina Flow`（含歷史時序紀錄）
   - `% Silica Feed` 與 `% Iron Feed`（特別需保留 1 小時歷史滑動窗口供 Lag 計算）
   - `Ore Pulp pH` 與 `Ore Pulp Density`
2. **重要輔助監測特徵**：
   - 主要浮選柱的氣流（`Column 01 / 03 / 04 Air Flow`）與液位（`Column 01 / 03 / 07 Level`）
3. **可降低採樣頻率或次要監測特徵**：
   - 在穩定操作下變異極小、且在兩模型中排名均靠後的次要浮選柱變數

### 8.4 特徵重要性的實務應用

**1. 感測器配置優化**：

基於特徵重要性，可以優化感測器與資料採集投資：

| 優先級 | 感測器類型 | 建議配置 | 成本效益 |
|-------|----------|---------|---------|
| **高** | 胺類流量計、進料品質分析儀、礦漿 pH 計 | 高頻率、高精度、完整保存歷史時序 | 極高 |
| **中** | 礦漿濃度計、主要浮選柱氣流與液位計 | 中高頻率、定期校準 | 高 |
| **低** | 次要浮選柱輔助監測點 | 一般頻率監控 | 中 |

**2. 異常診斷策略**：

當預測矽石濃度超過警戒閾值時，可按兩模型共同驗證的重要性順序排查：

```
IF predicted_silica > threshold (e.g., 3.0%):
    1. 檢查當前與近 1 小時 Amina Flow（胺類捕收劑是否過量或不足）
    2. 檢查 1 小時前（Lag 6）% Silica Feed 與 % Iron Feed（原礦品質是否劇變）
    3. 檢查 Ore Pulp pH 與 Ore Pulp Density（礦漿化學環境是否偏離最佳區間）
    4. 檢查主要浮選柱 Air Flow 與 Level（充氣量與液位控制是否異常）
```

**3. 過程優化指導**：

- **短期優化**：調整礦漿流量、pH、藥劑用量（可控變數）
- **中期優化**：改進浮選柱操作策略
- **長期優化**：提升原礦選別品質（根本解決）

**4. 模型簡化可能性**：

基於特徵重要性，可以嘗試：

- **精簡模型**：僅使用前 10 個重要特徵
- **預期效果**：性能下降 < 5%，但模型更簡單、更快
- **適用場景**：邊緣計算、即時預測

**5. 目標相關特徵（`% Iron Concentrate`）的取捨爭議**：
- 實際數據計算顯示，`% Iron Concentrate` 與 `% Silica Concentrate` 呈現高度負相關（Pearson 相關係數 $\rho \approx -0.80$ ）
- 使用它作為輸入特徵可能導致「資料洩漏」（Data Leakage）

**兩種觀點**：

1. **不應使用**（保守派）：
   - 兩者是同時測量的，存在因果混淆
   - 實務部署時，`% Iron Concentrate` 可能也需要預測
   - 模型會過度依賴此特徵，忽略其他物理機制

2. **可以使用**（實用派）：
   - 若 `% Iron Concentrate` 可透過線上分析儀即時獲得
   - 則使用它預測 `% Silica Concentrate` 是合理的
   - 相當於「多感測器融合」（Sensor Fusion）

**建議**：
- 建立兩個模型版本：有/無 `% Iron Concentrate`
- 比較性能差異，評估此特徵的實際價值
- 根據實際部署情境選擇合適版本

---

## 9. 教學重點與練習題

### 9.1 常用設定（本案例實作配置）

- 輸入層：147 個特徵（21 個原始特徵 × 含 Lag 1–6，已於訓練集標準化）
- 隱藏層：4 層 Dense（`256 → 128 → 64 → 32`）
- 激活函數：`ELU`
- 輸出層：1 個神經元（線性激活）
- 損失函數：`MSE`（訓練）；評估指標：MAE / RMSE / $R^2$
- 優化器：`Adam` (`lr=0.001`)
- 正則化與回調：Dropout (`0.1`)、EarlyStopping (`patience=20`)、ReduceLROnPlateau (`factor=0.5, patience=10`)、ModelCheckpoint
- Batch size：`32`
- Epochs：上限 `500`（實際於第 229 epoch 觸發 Early Stopping，並自動還原第 209 epoch 的最佳權重）

### 9.2 你應該觀察什麼？

- **訓練曲線**：train/valid loss 與 MAE 是否同步下降？valid 是否提前惡化（過擬合）？
- **Parity plot**：點是否貼近 $y = \hat{y}$ ？高濃度區是否有系統性低估？
- **Residual plot**：殘差是否呈現結構（分段／漏斗／曲線）？
- **特徵重要性**：哪些特徵與滯後步數（如 `_lag6`）對預測最重要？是否與浮選停留時間的領域知識一致？

### 9.3 練習題（課後）

1. **Baseline 比較**：
   - 嘗試使用 Ridge Regression 作為 Baseline，比較與 Random Forest 及 DNN 的差異
   - 觀察線性模型在高維共線滯後特徵上的表現

2. **時序切分驗證（Time-based Split）**：
   - 本範例採用隨機切分（`shuffle=True`）以利教學示範；試著改為依時間順序切分（前 70% 訓練、中 15% 驗證、後 15% 測試），觀察跨時段外推對 $R^2$ 與 MAE 的影響

3. **架構實驗**：
   - 調整 DNN 層數／神經元數，比較 `ELU` 與 `ReLU`、不同 Dropout 比例的效果

4. **時序深度學習建模**：
   - 本資料集為時間序列，嘗試使用 LSTM / GRU / 1D-CNN 直接處理視窗序列，比較與 MLP + Lag Features 的差異

5. **多目標預測**：
   - 同時預測 `% Iron Concentrate` 與 `% Silica Concentrate`，設計多輸出 DNN 架構

6. **部署考量**：
   - 如何處理線上感測器故障或通訊中斷導致的缺失值與異常值？

### 9.4 對應程式碼（Notebook）

請搭配本案例的程式碼範例執行：

- `Part_4/Unit15/Unit15_Example_Mining.ipynb`

Notebook 內容包含：環境設定、資料下載、時間戳記修正與降採樣、EDA、滯後特徵工程、資料切分與標準化、Random Forest Baseline、DNN 建模與訓練、診斷圖表、特徵重要性分析與模型保存。

---

## 10. 總結與反思

### 10.1 本案例的關鍵學習點

1. **真實工業數據的挑戰**：
   - 歐洲小數點格式、高低頻感測器採樣對齊（20 秒 vs 1 小時）、缺失值與時間滯留延遲，皆需結合化工領域知識進行前處理

2. **領域知識驅動的特徵工程**：
   - 依據浮選槽約 1 小時的滯留時間設計 `lag1`–`lag6` 特徵，使模型得以捕捉入料與藥劑操作的因果延遲

3. **嚴謹避免資料洩漏與建立強 Baseline**：
   - 標準化（`StandardScaler`）必須僅在訓練集擬合，並剔除同時量測的 `% Iron Concentrate`
   - 以 Random Forest（測試集 $R^2 = 0.6067$ ）作為強 Baseline，更能客觀驗證 DNN（測試集 $R^2 = 0.8210$ ，MAE 改善 40.39%）在高維非線性動態製程中的實質優勢

4. **特徵重要性的工程洞察**：
   - 胺類捕收劑流量（`Amina Flow`）、礦漿操作條件（`Ore Pulp pH`、`Ore Pulp Density`）與 1 小時滯後進料品質（`% Silica Feed_lag6`、`% Iron Feed_lag6`）共同主導精礦矽石濃度，印證藥劑非線性吸附與製程滯留效應

5. **模型優化的系統性方法**：
   - 透過學習率衰減（`ReduceLROnPlateau`）、提早停止（`EarlyStopping`）與多維診斷圖（Parity、Residual、分佈比較）確保模型具備良好泛化能力

### 10.2 實務應用考量

在實際礦業生產應用時，還需考慮：

- **資料收集成本**：優先確保 `Amina Flow`、進料品位分析儀與礦漿 pH 計的精度與歷史紀錄完整性
- **模型更新頻率**：原礦礦源與品質漂移（Concept Drift）時需要定期重新訓練
- **可解釋性需求**：透過 Permutation Importance 或 SHAP 協助現場工程師理解異常預警原因
- **整合到 DCS 系統**：需考慮推論延遲、感測器斷訊防護與異常告警機制
- **經濟效益評估**：評估降低精礦矽石含量對冶煉能耗與精礦售價的實質經濟價值

### 10.3 延伸閱讀

- Froth Flotation 基礎理論：[Wikipedia - Froth Flotation](https://en.wikipedia.org/wiki/Froth_flotation)
- 相關研究論文：
  - "Purities prediction in a manufacturing froth flotation plant: the deep learning techniques"
  - "Soft Sensor: Traditional Machine Learning or Deep Learning"
- SHAP（SHapley Additive exPlanations）用於模型解釋
- 時序預測：LSTM / GRU 在程序工業軟感測器的應用

---

**本案例展示了 DNN 在真實礦業過程品質預測中的應用，希望學生能透過完整的建模流程，深入理解深度學習在工業 AI 中的價值與挑戰。**

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit15 - 礦業浮選過程品質預測
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-12-09

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---