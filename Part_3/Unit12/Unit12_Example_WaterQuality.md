# Unit12 範例應用：水質安全分類預測

## 目錄

1. [案例背景](#1-案例背景)
2. [問題定義](#2-問題定義)
3. [數據集介紹](#3-數據集介紹)
4. [數據探索性分析（EDA）](#4-數據探索性分析eda)
5. [數據預處理](#5-數據預處理)
6. [基線模型訓練與評估](#6-基線模型訓練與評估)
7. [模型優化](#7-模型優化)
8. [特徵重要性分析](#8-特徵重要性分析)
9. [ROC 曲線與 AUC 分析](#9-roc-曲線與-auc-分析)
10. [Precision-Recall 曲線分析](#10-precision-recall-曲線分析)
11. [模型解釋性與可信度分析](#11-模型解釋性與可信度分析)
12. [模型部署與實務應用](#12-模型部署與實務應用)
13. [總結與討論](#13-總結與討論)
14. [延伸學習與參考資源](#14-延伸學習與參考資源)
15. [附錄](#附錄)

---

## 1. 案例背景

### 1.1 飲用水安全的重要性

飲用水品質直接關係到公共衛生與人類健康。根據世界衛生組織（WHO）統計，全球約有 **20 億人使用受污染的飲用水源**，每年導致約 **50 萬人**死於腹瀉等水源性疾病。因此，建立快速、準確的水質評估系統對於保障飲用水安全至關重要。

傳統的水質檢測高度依賴實驗室分析與人工判讀，存在以下限制：
- **耗時長**：完整的水質分析需要 24–48 小時
- **成本高**：每次完整檢測費用約新台幣 5,000–10,000 元
- **專業性強**：需要受訓的檢驗技術人員進行儀器分析與判讀
- **難以即時監控**：無法在供水前即時攔截異常水體

**機器學習解決方案**的補充優勢：
- ✅ **即時預測**：基於 9 項關鍵理化水質指標，數秒內完成初步評估
- ✅ **成本低**：結合線上水質感測器數據，大幅減少常規實驗室篩檢負擔
- ✅ **自動化**：可整合至自來水廠監控系統（SCADA），進行 24/7 持續監測
- ✅ **早期預警**：及時發現異常水質並觸發人工複檢，防止不安全水源流入供水系統

### 1.2 水質標準與法規依據

本案例參考國際與國內飲用水標準所列之核心理化指標：

| 機構 | 標準名稱 | 主要管制項目 |
|------|---------|-------------|
| **WHO** | Guidelines for Drinking-water Quality | pH、濁度、總溶解固體量（TDS）、硫酸鹽、導電度 |
| **US EPA** | National Primary Drinking Water Regulations | 三鹵甲烷（THMs）、總有機碳（TOC）、氯胺 |
| **台灣環境部（原環保署）** | 飲用水水質標準 | 與 WHO/EPA 標準接軌，部分項目更為嚴格 |

本案例的 **9 項水質特徵**皆為飲用水品質管理中常見的理化檢測指標。

### 1.3 機器學習在水質管理中的應用

分類模型可作為輔助篩查引擎應用於以下場景：

#### 場景一：自來水廠供水前篩查
```
原水／淨水 → 線上感測器採集數據 → ML 模型機率預測 →
  ├─ 高信心安全（機率達放行標準） → 進入供水系統
  ├─ 邊界不確定（中度風險） → 觸發人工／實驗室複檢
  └─ 高風險不安全 → 觸發警報 → 阻擋供水並回流處理
```

#### 場景二：社區水塔定期監測
- 每日自動採集水塔水質數據
- ML 模型即時評估飲用安全性與風險等級
- 發現異常指標立即通知管理人員進行清洗或複驗

#### 場景三：偏遠地區現場簡易初篩
- 使用攜帶式多參數水質分析儀進行現場量測
- 數據輸入行動端應用程式即時推論，提供初步安全警示

---

## 2. 問題定義

### 2.1 任務類型

本案例屬於**二元分類（Binary Classification）**問題：

- **輸入特徵（ $\mathbf{x} \in \mathbb{R}^9$ ）**：9 項水質理化指標的測定值
- **目標輸出（ $y \in \{0, 1\}$ ）**：水質是否適合飲用（`Potability`）
  - **0（Not Potable，負類 Negative）**：不適合飲用（不安全）
  - **1（Potable，正類 Positive）**：適合飲用（安全）

### 2.2 模型目標與風險不對稱性

建立分類模型時，必須特別注意**正負類編碼與實務風險的對應關係**：

1. 根據 9 項水質指標，盡可能準確區分「可飲用（1）」與「不可飲用（0）」水樣。
2. **嚴格控制偽陽性（False Positive, FP）**：由於本資料集定義 **1 = Potable（可飲用）**、**0 = Not Potable（不可飲用）**，因此：
   - **偽陽性（FP：實際 0 卻預測為 1）** 代表將**不安全的水誤判為可飲用並放行**，會直接危害民眾健康，是供水安全上**最危險的錯誤**。
   - **偽陰性（FN：實際 1 卻預測為 0）** 代表將**安全的水誤判為不可飲用**，會增加人工複檢或處理成本，但不會直接引發公共衛生危害。
3. 提供連續的機率輸出 $P(y = 1 \mid \mathbf{x})$ ，支援多階段風險分級與動態閾值決策。
4. 兼顧訓練效率與推論速度（單筆推論時間 $< 1\ \mathrm{s}$ ），滿足即時監測需求。

> **教學提醒（正類定義與指標對應）**：許多醫療或異常偵測教材習慣將「患病／異常」設為正類 `1`，此時漏報異常為 FN、需提高 Recall。然而本資料集將「**安全可飲用**」設為正類 `1`、「**不安全不可飲用**」設為負類 `0`，因此**「攔截不安全水」的能力對應的是特異度（Specificity, TNR）與精確率（Precision）**，而非針對類別 `1` 的 Recall！實務上亦可在分析時將警報類別反轉定義為 $y_{\mathrm{unsafe}} = 1 - y$ ，其「不安全類召回率」在數學上即完全等價於原編碼的 Specificity。

### 2.3 性能指標

針對本任務，我們全面檢視以下二元分類評估指標：

| 指標 | 數學定義 | 實務意義（在 `1 = Potable` 編碼下） |
|------|----------|--------------------------------------|
| **Accuracy（準確率）** | $\frac{\mathrm{TP} + \mathrm{TN}}{\mathrm{TP} + \mathrm{TN} + \mathrm{FP} + \mathrm{FN}}$ | 整體分類正確比例 |
| **Specificity（特異度 / TNR）** | $\frac{\mathrm{TN}}{\mathrm{TN} + \mathrm{FP}}$ | **安全核心指標**：實際不可飲用的水中，成功被攔截的比例（越高越安全） |
| **Precision（精確率）** | $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$ | **放行可信度**：模型判定為「可飲用」的水樣中，真正安全的比例（直接反映 FP 風險） |
| **Recall（召回率 / Sensitivity / TPR）** | $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$ | 實際可飲用的水中，被成功放行的比例（過低會增加複檢負擔） |
| **F1-Score** | $2 \times \frac{\mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$ | 精確率與召回率的調和平均，衡量對正類預測的綜合平衡性 |
| **AUC-ROC** | ROC 曲線下面積 | 衡量模型跨所有決策閾值的整體排序與區分能力（ $0.5$ 為隨機， $1.0$ 為完美） |
| **AP（Average Precision）** | PR 曲線下面積 | 對類別不平衡更敏感的綜合評估指標 |

**風險控制策略**：
- 在**安全優先**的供水放行場景中，應**提高**判定為「可飲用（1）」的決策閾值（例如由 $0.50$ 提高至 $0.65$ – $0.70$ ），以大幅降低 FP（減少不安全水誤放行），提升 Specificity 與 Precision。
- 若進入**三階段分層決策**，可對高機率（如 $\ge 0.70$ ）直接放行、中機率（如 $0.30$ – $0.70$ ）送人工或實驗室複檢、低機率（ $< 0.30$ ）直接阻擋處理。

### 2.4 數據來源

- **資料集名稱**：Water Potability Dataset
- **來源**：Kaggle (https://www.kaggle.com/datasets/adityakadiwal/water-potability/)
- **本課程使用檔案**：`Part_3/Unit12/data/waterquality/water_potability.csv`
- **樣本數**：3,276 筆水質檢測記錄
- **授權**：CC0 Public Domain（可自由使用於教學與研究）

---

## 3. 數據集介紹

### 3.1 特徵說明

本數據集包含 **9 項數值型水質指標**與 **1 個二元目標變數**：

#### 特徵 1：`ph`（酸鹼值）
- **定義**：衡量水體的酸鹼程度
- **單位**：無因次（0–14）
- **WHO 標準**：6.5–8.5
- **化工意義**：
  - $\mathrm{pH} < 6.5$ ：酸性過強，易腐蝕輸水管線並溶出重金屬
  - $\mathrm{pH} > 8.5$ ：鹼性過強，易產生異味、結垢並降低氯系消毒效率
  - 最佳範圍：7.0–8.0（中性至弱鹼性）

#### 特徵 2：`Hardness`（硬度）
- **定義**：水中鈣（ $\mathrm{Ca^{2+}}$ ）、鎂（ $\mathrm{Mg^{2+}}$ ）等二價陽離子的總濃度
- **單位**：mg/L（以 $\mathrm{CaCO_3}$ 計）
- **典型分級**：
  - $< 60\ \mathrm{mg/L}$ ：軟水
  - $60\text{--}120\ \mathrm{mg/L}$ ：中等硬度
  - $120\text{--}180\ \mathrm{mg/L}$ ：硬水
  - $> 180\ \mathrm{mg/L}$ ：極硬水（易產生水垢並影響口感）

#### 特徵 3：`Solids`（總溶解固體量，TDS）
- **定義**：水中溶解的無機鹽類與少量有機物質總量
- **單位**：ppm（mg/L）
- **WHO 飲用水建議值**： $< 1,000\ \mathrm{ppm}$ （理想口感範圍約 300–600 ppm）
- **數據集尺度說明**：本公開資料集的 `Solids` 數值分布於 0–60,000（中位數約 21,736），遠高於真實飲用水標準（海水總鹽度約 35,000 ppm），屬於該教學資料集特有的數值尺度（可能為未換算單位或合成模擬數據）。在機器學習建模時仍以資料集本身分佈進行學習，但在解讀化工意義時不可將此資料集的數值直接等同於真實自來水 TDS 標準。

#### 特徵 4：`Chloramines`（氯胺）
- **定義**：自來水廠常用消毒劑之殘留濃度
- **單位**：ppm（mg/L）
- **US EPA 標準**： $\le 4.0\ \mathrm{ppm}$
- **化工意義**：
  - 用於抑制管網中細菌與病毒滋生
  - 濃度過低：消毒不完全；濃度過高：產生刺激性異味並具健康風險

#### 特徵 5：`Sulfate`（硫酸鹽）
- **定義**：水中硫酸根離子（ $\mathrm{SO_4^{2-}}$ ）濃度
- **單位**：mg/L
- **WHO 指導值**： $< 500\ \mathrm{mg/L}$ （一般天然淡水多在 3–30 mg/L，部分地下水或礦區較高）
- **化工意義**：過高濃度可能引起腸胃不適與瀉鹽效應

#### 特徵 6：`Conductivity`（導電度）
- **定義**：水體傳導電流的能力，反映水中游離離子總濃度
- **單位**： $\mu\mathrm{S/cm}$ （微西門子／公分）
- **WHO 參考值**：一般飲用水常建議 $< 400\ \mu\mathrm{S/cm}$
- **化工意義**：在真實天然水體中，導電度通常與 TDS 具顯著正相關（經驗上 $\mathrm{TDS} \approx 0.55\text{--}0.70 \times \mathrm{Conductivity}$ ），但仍須以實際資料集檢驗其相關性

#### 特徵 7：`Organic_carbon`（總有機碳，TOC）
- **定義**：水中有機化合物的總碳含量
- **單位**：ppm（mg/L）
- **US EPA 參考值**：處理後飲用水建議 $< 2\ \mathrm{ppm}$ （原水常建議 $< 4\ \mathrm{ppm}$ ）
- **化工意義**：高 TOC 代表有機物（如腐植質、污染物）含量高，為氯消毒副產物（如 THMs）的重要前驅物

#### 特徵 8：`Trihalomethanes`（三鹵甲烷，THMs）
- **定義**：氯消毒過程中與水中有機物反應生成的消毒副產物（如氯仿 $\mathrm{CHCl_3}$ ）
- **單位**： $\mu\mathrm{g/L}$
- **US EPA 標準**： $\le 80\ \mu\mathrm{g/L}$
- **化工意義**：長期攝取具潛在致癌風險，其生成量受 TOC、pH、加氯量與水溫共同影響

#### 特徵 9：`Turbidity`（濁度）
- **定義**：水的混濁程度，反映水中懸浮固體微粒含量
- **單位**：NTU（Nephelometric Turbidity Units）
- **WHO 標準**： $< 5\ \mathrm{NTU}$ （理想處理標準 $< 1\ \mathrm{NTU}$ ）
- **化工意義**：高濁度微粒會遮蔽並保護病原微生物，顯著降低紫外線與化學消毒效率

#### 目標變數：`Potability`（可飲用性）
- **0**：Not Potable（不適合飲用）
- **1**：Potable（適合飲用）

### 3.2 數據集統計摘要

由實際載入資料（ `df.describe()` ）所得之各欄位基本統計量如下：

| 欄位名稱 | 非缺失筆數 | 缺失率 (%) | 平均值 | 標準差 | 最小值 | 中位數 (50%) | 最大值 |
|---------|-----------|-----------|--------|--------|--------|-------------|--------|
| `ph` | 2,377 | 27.44 | 7.03 | 1.47 | 2.14 | 7.03 | 12.89 |
| `Hardness` | 2,446 | 25.34 | 197.85 | 50.21 | 41.16 | 198.26 | 350.00 |
| `Solids` | 2,365 | 27.81 | 22,047.34 | 11,642.67 | 0.00 | 21,735.64 | 60,000.00 |
| `Chloramines` | 2,378 | 27.41 | 6.99 | 1.96 | 0.25 | 6.96 | 13.58 |
| `Sulfate` | 2,473 | 24.51 | 331.89 | 80.70 | 63.64 | 331.54 | 600.00 |
| `Conductivity` | 2,537 | 22.56 | 427.85 | 89.42 | 124.77 | 427.52 | 750.00 |
| `Organic_carbon` | 2,700 | 17.58 | 13.99 | 4.01 | 0.00 | 13.97 | 28.41 |
| `Trihalomethanes` | 2,486 | 24.11 | 65.90 | 15.24 | 10.08 | 66.20 | 116.19 |
| `Turbidity` | 2,696 | 17.70 | 3.96 | 1.49 | 0.00 | 3.98 | 9.54 |
| `Potability` | 3,276 | 0.00 | 0.3901 | 0.4878 | 0 | 0 | 1 |

### 3.3 數據品質注意事項

1. **高比例缺失值（Missing Values）**：本課程資料集的 9 項特徵皆含有 17.58% 至 27.81% 不等的缺失值，必須妥善選擇填補策略（不可直接刪除缺失列）。
2. **特徵尺度差異懸殊**：`ph` 位於 2–13 之間，而 `Solids` 高達 0–60,000，距離型與線性模型（如 SVC、Logistic Regression）必須進行特徵標準化。
3. **類別輕度不平衡**：不可飲用與可飲用比例為 60.99% vs. 39.01%（約 1.56:1），需透過類別權重調整或決策閾值優化處理。
4. **潛在非線性與弱線性相關**：需透過 EDA 驗證各特徵間的共線性以及與目標變數的線性／非線性關係。

---

## 4. 數據探索性分析（EDA）

### 4.1 載入數據

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 讀取數據
df = pd.read_csv('data/waterquality/water_potability.csv')

# 基本資訊
print(f"數據維度: {df.shape}")
print(df.info())
print(df.describe())
```

實際載入結果為 `(3276, 10)` ，共 3,276 筆樣本、9 個數值型特徵（ `float64` ）與 1 個二元整數目標變數（ `int64` ）。

### 4.2 缺失值分析

![缺失值統計](outputs/P3_Unit12_WaterQuality/figs/missing_values.png)

**實際執行結果（由高至低排序）**：
```
資料總筆數: 3276

缺失值統計:
  Solids:             911 筆 (27.81%)
  ph:                 899 筆 (27.44%)
  Chloramines:        898 筆 (27.41%)
  Hardness:           830 筆 (25.34%)
  Sulfate:            803 筆 (24.51%)
  Trihalomethanes:    790 筆 (24.11%)
  Conductivity:       739 筆 (22.56%)
  Turbidity:          580 筆 (17.70%)
  Organic_carbon:     576 筆 (17.58%)
  Potability:           0 筆 (0.00%)

總缺失儲存格: 7,026 格（佔全表 21.45%，佔特徵格 23.83%）
含至少一項缺失值之樣本列: 2,989 筆（91.24%）
```

**圖片與數據分析**：
- 如上圖所示，**全部 9 項特徵皆存在顯著缺失**，缺失率介於 17.6%（ `Organic_carbon` ）至 27.8%（ `Solids` ）之間；唯有目標變數 `Potability` 完全無缺失。
- 若採取直接刪除含缺失值樣本的列刪除法（Listwise Deletion），將會損失高達 **91.24%（2,989 筆）** 的資料，僅剩 287 筆可用，完全無法支撐模型訓練。
- **處理策略**：本案例採用**中位數填補（Median Imputation）**，其對極端值穩健、計算快速且易於部署；進階應用中亦可比較 KNN Imputer 或 Iterative Imputer（MICE），並可考慮增加缺失指示變數（Missing Indicator）。

### 4.3 目標變數分佈

![目標變數類別分佈](outputs/P3_Unit12_WaterQuality/figs/target_distribution.png)

**實際執行結果**：
```
目標變數分佈:
  Not Potable (0): 1998 筆 (60.99%)
  Potable (1):     1278 筆 (39.01%)

不平衡比例: 1.56:1

分層抽樣分割後（80% 訓練 / 20% 測試）:
  訓練集: 2620 筆
    - Not Potable (0): 1598 筆 (61.0%)
    - Potable (1):     1022 筆 (39.0%)
  測試集: 656 筆
    - Not Potable (0):  400 筆 (61.0%)
    - Potable (1):      256 筆 (39.0%)
```

**圖片與數據分析**：
- 左側柱狀圖與右側圓餅圖清楚呈現兩類別呈現 **61.0% vs. 39.0%（1.56:1）的輕度類別不平衡**。
- 由於不平衡程度屬輕度，除了在切分資料時必須使用分層抽樣（ `stratify=y` ）確保訓練集與測試集比例一致外，在建模階段可透過 `class_weight='balanced'` 、 `sample_weight` 以及決策閾值調整來改善少數類與風險控制表現。

### 4.4 特徵分佈分析

![特徵分佈圖](outputs/P3_Unit12_WaterQuality/figs/feature_distributions.png)

**圖片與數據分析**：
此 3×3 直方圖呈現**中位數填補後**各特徵在 `Class 0`（粉紅色）與 `Class 1`（土黃色）的機率密度分佈。最顯著的視覺特徵有二：
1. **中位數尖峰現象**：由於 9 項特徵皆有 17.6%–27.8% 的缺失值統一以中位數填補，每一張直方圖中央皆出現一根極高尖峰。這在教學上是極佳的實例，提醒工程師「單一值填補會壓縮變異數並改變局部密度」。
2. **兩類別高度重疊**：除中位數尖峰之外，其餘數值區間的兩類別分佈呈現近似鐘形且高度重疊。

各特徵實際數值範圍與法規對照：
1. **`ph`（2.14–12.89，中位數 7.03）**：整體對稱集中於中性附近，但兩端存在強酸與強鹼極端樣本。
2. **`Hardness`（41.16–350.00 mg/L，中位數 198.26）**：近似對稱鐘形分佈，多數樣本屬硬水至極硬水區間。
3. **`Solids`（0.00–60,000.00 ppm，中位數 21,735.64）**：尺度跨度極大，且 Class 0 在高數值尾端（ $> 30,000$ ）的密度略高於 Class 1。
4. **`Chloramines`（0.25–13.58 ppm，中位數 6.96）**：多數樣本高於 US EPA 飲用水標準（ $4.0\ \mathrm{ppm}$ ），Class 0 在高濃度區間略偏多。
5. **`Sulfate`（63.64–600.00 mg/L，中位數 331.54）**：大多低於 WHO 指導值（ $500\ \mathrm{mg/L}$ ），但仍有部分樣本超標（最高達 600 mg/L）。
6. **`Conductivity`（124.77–750.00 $\mu\mathrm{S/cm}$ ，中位數 427.52）**：超過半數樣本高於 $400\ \mu\mathrm{S/cm}$ 參考線。
7. **`Organic_carbon`（0.00–28.41 ppm，中位數 13.97）**：絕大多數樣本高於 EPA 處理後飲用水參考值（ $2\ \mathrm{ppm}$ ）。
8. **`Trihalomethanes`（10.08–116.19 $\mu\mathrm{g/L}$ ，中位數 66.20）**：分佈大致對稱，部分樣本超過 EPA 標準（ $80\ \mu\mathrm{g/L}$ ）。
9. **`Turbidity`（0.00–9.54 NTU，中位數 3.98）**：約四分之三樣本低於 WHO 標準（ $5\ \mathrm{NTU}$ ），兩類別分佈幾乎完全重合。

### 4.5 特徵相關性分析

![相關性矩陣](outputs/P3_Unit12_WaterQuality/figs/correlation_matrix.png)

**實際執行結果（與目標變數 `Potability` 的 Pearson 相關係數）**：
```
ph                 +0.0440
Turbidity          +0.0184
Hardness           +0.0074
Organic_carbon     -0.0089
Conductivity       -0.0737
Trihalomethanes    -0.0915
Chloramines        -0.1002
Sulfate            -0.1076
Solids             -0.1338
```

**圖片與數據分析**：
- **特徵之間幾乎無線性共線性**：從下三角熱力圖可明確看出，所有特徵配對之間的 Pearson 相關係數絕對值皆極小（ $|r| \le 0.04$ ）。例如物理化學上預期相關的 `Solids` 與 `Conductivity` 在本資料集中僅為 $r = 0.01$ ， `Organic_carbon` 與 `Trihalomethanes` 僅為 $r = -0.02$ ，最強的特徵配對僅為 `Solids` 與 `Chloramines`（ $r = -0.04$ ）。這代表各特徵幾乎相互線性獨立，**無需因多重共線性進行 PCA 降維或刪除特徵**。
- **與目標變數呈現弱負相關為主**：
  - 相關性相對較明顯者皆為**弱負相關**：`Solids`（ $r = -0.13$ ）、`Sulfate`（ $r = -0.11$ ）、`Chloramines`（ $r = -0.10$ ）、`Trihalomethanes`（ $r = -0.09$ ）與 `Conductivity`（ $r = -0.07$ ），符合「溶解物、硫酸鹽、消毒副產物與離子濃度愈高，愈不易適合飲用」的直覺方向。
  - 其餘四項（ `ph` 、 `Turbidity` 、 `Hardness` 、 `Organic_carbon` ）與 `Potability` 的線性相關性極弱（ $|r| < 0.05$ ）。特別是 `ph` 屬「中間安全、兩端不安全」的非單調關係，線性相關係數無法捕捉此種非線性效應。
- **建模啟示**：單一特徵的線性關聯不足以準確判定水質，必須仰賴**非線性決策邊界與多特徵交互作用**（如 Random Forest、Gradient Boosting 等樹集成模型）。

### 4.6 不同類別的特徵對比

![不同類別的特徵箱型圖](outputs/P3_Unit12_WaterQuality/figs/boxplot_by_class.png)

**圖片與數據分析**：
- 觀察 9 張分類箱型圖（紅色為 `0: Not Potable` ，綠色為 `1: Potable` ）：
  - **高重疊性**：所有特徵的兩類別中位數與四分位距（IQR）皆有高度重疊，且兩類皆存在眾多超出鬚線的極端離群點。
  - **細微位移趨勢**：在 `Solids`、`Sulfate`、`Chloramines`、`Trihalomethanes` 與 `Conductivity` 中，可飲用類別（1）的下四分位數（Q1）與箱體整體區間較不可飲用類別（0）略微下移，這與前述相關係數矩陣中呈現 $-0.07$ 至 $-0.13$ 的弱負相關結果完全呼應。
  - **`ph`、`Hardness`、`Organic_carbon`、`Turbidity`**：兩類別箱體位置幾乎無視覺差異，單憑線性切分難以區隔。
- **結論**：此問題屬於典型的「高重疊、強非線性交互」分類任務，預期線性模型表現有限，而樹狀集成模型將具備明顯優勢。

---

## 5. 數據預處理

### 5.1 缺失值填補

由於本資料集 9 項特徵皆有 17.6%–27.8% 的缺失值，我們使用 `SimpleImputer(strategy='median')` 以各特徵之中位數進行填補，避免極端值偏移填補結果：

```python
from sklearn.impute import SimpleImputer

# 分離特徵與目標變數
X = df.drop('Potability', axis=1)
y = df['Potability']
feature_names = X.columns.tolist()

# 使用中位數填補缺失值
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=feature_names
)

print(f"✓ 缺失值填補完成，剩餘缺失值數量: {X_imputed.isnull().sum().sum()}")
```

**實際填補統計**：

| 特徵名稱 | 填補中位數 | 填補筆數 |
|---------|-----------|---------|
| `ph` | 7.03 | 899 |
| `Hardness` | 198.26 | 830 |
| `Solids` | 21,735.64 | 911 |
| `Chloramines` | 6.96 | 898 |
| `Sulfate` | 331.54 | 803 |
| `Conductivity` | 427.52 | 739 |
| `Organic_carbon` | 13.97 | 576 |
| `Trihalomethanes` | 66.20 | 790 |
| `Turbidity` | 3.98 | 580 |

### 5.2 異常值檢測與處理

實務上可使用四分位距（Interquartile Range, IQR）法檢視極端值。定義 $\mathrm{IQR} = Q_3 - Q_1$ ，以較寬鬆的 $3 \times \mathrm{IQR}$ 準則界定極端離群區間：

$$
\text{Lower Bound} = Q_1 - 3 \times \mathrm{IQR}, \qquad \text{Upper Bound} = Q_3 + 3 \times \mathrm{IQR}
$$

```python
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 3 * IQR
    upper_bound = Q3 + 3 * IQR
    return (data[column] < lower_bound) | (data[column] > upper_bound)

for col in X_imputed.columns:
    outliers = detect_outliers_iqr(X_imputed, col)
    print(f"{col:16s}: {outliers.sum()} 個極端值")
```

**實際檢測結果（填補後資料）**：`ph`（18 筆）、`Chloramines`（18 筆）、`Solids`（12 筆）、`Hardness`（11 筆）、`Trihalomethanes`（8 筆）、`Sulfate`（6 筆）、`Conductivity`（2 筆）、`Turbidity`（1 筆）、`Organic_carbon`（0 筆）。

**處理策略**：
- **保留極端值**：在水質安全監測中，極高或極低的理化數值（如強酸、極高 TDS 或消毒劑超標）往往正是水質污染的真實警訊，不可任意刪除。
- 搭配對異常值不敏感的樹狀集成模型（Random Forest、Gradient Boosting）以兼顧穩健性。

### 5.3 特徵縮放

由於各水質指標的量級差異極大（例如 `ph` 約 2–13，而 `Solids` 達 0–60,000），對於依賴距離或梯度下降的分類器（如 SVC、Logistic Regression），需進行 Z-score 標準化：

$$
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
$$

其中 $\mu_j$ 與 $\sigma_j$ 分別為第 $j$ 項特徵的平均值與標準差。

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
```

**實際標準化前後對比**：

| 特徵名稱 | 填補後均值 | 填補後標準差 | 標準化後均值 | 標準化後標準差 |
|---------|-----------|-------------|-------------|---------------|
| `ph` | 7.0305 | 1.2561 | 0.0000 | 1.0000 |
| `Hardness` | 197.9554 | 43.3868 | 0.0000 | 1.0000 |
| `Solids` | 21,960.6595 | 9,892.6780 | 0.0000 | 1.0000 |
| `Chloramines` | 6.9774 | 1.6662 | 0.0000 | 1.0000 |
| `Sulfate` | 331.8010 | 70.1131 | 0.0000 | 1.0000 |
| `Conductivity` | 427.7765 | 78.6909 | 0.0000 | 1.0000 |
| `Organic_carbon` | 13.9833 | 3.6363 | 0.0000 | 1.0000 |
| `Trihalomethanes` | 65.9753 | 13.2781 | 0.0000 | 1.0000 |
| `Turbidity` | 3.9661 | 1.3491 | 0.0000 | 1.0000 |

### 5.4 訓練集與測試集分割

採用 80% 訓練、20% 測試的分層抽樣（Stratified Split），確保兩集合之類別比例一致：

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"訓練集大小: {X_train.shape}")  # (2620, 9)
print(f"測試集大小: {X_test.shape}")   # (656, 9)
```

> **工程實務提醒（防止資料洩漏 Data Leakage）**：上述 Notebook 範例為求教學流程簡潔並方便於同一張特徵圖表上進行 EDA，係先對整體資料進行 `imputer.fit_transform()` 與 `scaler.fit_transform()` 後再分割資料集。在嚴謹的生產環境或研究發表流程中，應**先執行 `train_test_split`**，再使用 `scikit-learn` 的 `Pipeline` 僅於 `X_train` 上進行 `fit()` 計算中位數、均值與標準差，並以相同參數 `transform()` 測試集，以完全杜絕統計量由測試集洩漏至訓練過程的風險。

---

## 6. 基線模型訓練與評估

### 6.1 模型選擇

本案例比較 **6 種經典監督式分類演算法**，涵蓋線性、核方法、機率、單一決策樹與集成學習：

| 模型 | 核心特性與優勢 | 適用場景 |
|------|---------------|----------|
| **Logistic Regression** | 線性模型、係數具可解釋性、訓練推論極快 | 線性可分問題、基線對照 |
| **SVC（RBF 核）** | 透過核函數建立非線性邊界、泛化能力佳 | 中小型非線性資料集 |
| **Decision Tree** | 規則直覺易讀、不需特徵縮放 | 決策規則提取、快速原型 |
| **Random Forest** | Bagging 樹集成、抗雜訊與防過擬合能力佳 | 高維非線性表格式資料 |
| **Gradient Boosting** | Boosting 序列樹集成、擅長捕捉複雜交互作用 | 追求高分類準確率與 AUC |
| **Gaussian Naive Bayes** | 基於條件獨立與高斯假設、運算速度最快 | 即時推論、特徵獨立場景 |

### 6.2 基線模型訓練

```python
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

RANDOM_STATE = 42

models = {
    'Logistic Regression': LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
        class_weight='balanced'
    ),
    'SVC': SVC(
        random_state=RANDOM_STATE,
        probability=True,
        class_weight='balanced',
        kernel='rbf'
    ),
    'Decision Tree': DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=10,
        class_weight='balanced'
    ),
    'Random Forest': RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_estimators=100,
        max_depth=15,
        class_weight='balanced',
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        random_state=RANDOM_STATE,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5
    ),
    'Gaussian NB': GaussianNB()
}
```

### 6.3 性能比較

![六種分類模型性能比較](outputs/P3_Unit12_WaterQuality/figs/model_comparison_all.png)

#### 6.3.1 實際執行結果

```
訓練模型: Logistic Regression
  Accuracy:  0.5838 | Precision: 0.4730 | Recall: 0.5820 | F1-Score: 0.5219 | AUC: 0.6313 | Time: 0.0226 s

訓練模型: SVC
  Accuracy:  0.6098 | Precision: 0.5000 | Recall: 0.5312 | F1-Score: 0.5152 | AUC: 0.6360 | Time: 2.4782 s

訓練模型: Decision Tree
  Accuracy:  0.6280 | Precision: 0.5205 | Recall: 0.5938 | F1-Score: 0.5547 | AUC: 0.6223 | Time: 0.0308 s

訓練模型: Random Forest
  Accuracy:  0.6662 | Precision: 0.5989 | Recall: 0.4375 | F1-Score: 0.5056 | AUC: 0.7279 | Time: 0.2780 s

訓練模型: Gradient Boosting
  Accuracy:  0.6784 | Precision: 0.6037 | Recall: 0.5117 | F1-Score: 0.5539 | AUC: 0.7490 | Time: 1.4330 s

訓練模型: Gaussian NB
  Accuracy:  0.6372 | Precision: 0.5738 | Recall: 0.2734 | F1-Score: 0.3704 | AUC: 0.6462 | Time: 0.0016 s
```

#### 6.3.2 詳細性能對比表（依 Accuracy 排序）

| 排名 | 模型 | Accuracy | Precision | Recall | F1-Score | AUC | 訓練時間 (秒) |
|------|------|----------|-----------|--------|----------|-----|--------------|
| 🥇 1 | **Gradient Boosting** | **0.6784** | **0.6037** | 0.5117 | 0.5539 | **0.7490** | 1.433 |
| 🥈 2 | **Random Forest** | 0.6662 | 0.5989 | 0.4375 | 0.5056 | 0.7279 | 0.278 |
| 🥉 3 | Gaussian NB | 0.6372 | 0.5738 | 0.2734 | 0.3704 | 0.6462 | **0.002** |
| 4 | Decision Tree | 0.6280 | 0.5205 | **0.5938** | **0.5547** | 0.6223 | 0.031 |
| 5 | SVC | 0.6098 | 0.5000 | 0.5312 | 0.5152 | 0.6360 | 2.478 |
| 6 | Logistic Regression | 0.5838 | 0.4730 | 0.5820 | 0.5219 | 0.6313 | 0.023 |

#### 6.3.3 圖片與關鍵發現解讀

由四格對比圖（Accuracy、Precision/Recall/F1、AUC、Training Time）可得以下結論：
1. **集成樹模型大幅領先**：
   - **Gradient Boosting** 在 Accuracy（ `0.6784` ）、Precision（ `0.6037` ）與 AUC（ `0.7490` ）三項指標皆奪冠，展現最強的非線性決策邊界建模能力。
   - **Random Forest** 居次（Accuracy `0.6662` 、AUC `0.7279` ），且訓練僅需 `0.278 秒`，速度為 Gradient Boosting 的 5 倍以上。
2. **單一決策樹與線性／機率模型的局限**：
   - **Logistic Regression** 準確率最低（ `0.5838` ），印證了特徵與水質安全之間為強非線性關係，線性超平面難以區隔。
   - **Gaussian NB** 訓練最快（ `0.002 秒`），且因未設類別平衡而偏好預測多數類（0），造成 Accuracy 達 `0.6372` 但 Recall 極低（僅 `0.2734` ）、F1-Score 最低（ `0.3704` ）。
   - **Decision Tree** 因使用 `class_weight='balanced'` 偏向提高正類召回率，取得最高 Recall（ `0.5938` ）與略高的 F1-Score（ `0.5547` ），但 AUC 最低（ `0.6223` ），代表整體排序與機率區分能力較弱且容易過擬合。
   - **SVC（RBF 核）** 訓練耗時最長（ `2.478 秒`），但在高重疊、高缺失填補尖峰的資料上表現不如樹集成模型（Accuracy `0.6098` 、AUC `0.6360` ）。
3. **為何整體準確率停留在 58%–68% 區間？**
   - 全部 9 項特徵皆有 17.6%–27.8% 缺失值，單純中位數填補會稀釋真實資訊。
   - 兩類別在特徵空間高度重疊，且缺乏微生物（如大腸桿菌）與重金屬等決定性指標。

### 6.4 混淆矩陣分析

![混淆矩陣 - Gradient Boosting](outputs/P3_Unit12_WaterQuality/figs/confusion_matrix_rf.png)

> *註：圖檔歷史命名為 `confusion_matrix_rf.png` ，圖中實際分析對象為基線階段表現最佳之 **Gradient Boosting** 模型。*

#### 6.4.1 實際混淆矩陣（Gradient Boosting，測試集 656 筆樣本）

```
                      Predicted
                 Not Potable (0)   Potable (1)
Actual Not P (0)     TN = 314        FP = 86     (實際不可飲用共 400 筆)
       Potab (1)     FN = 125        TP = 131    (實際可飲用共 256 筆)
```

#### 6.4.2 詳細指標驗算

| 指標 | 公式 | 實際計算 | 結果 | 實務解讀 |
|------|------|---------|------|----------|
| **Accuracy** | $\frac{\mathrm{TP} + \mathrm{TN}}{\mathrm{Total}}$ | $\frac{131 + 314}{656} = \frac{445}{656}$ | **0.6784** | 整體分類正確率 67.84% |
| **Precision** | $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$ | $\frac{131}{131 + 86} = \frac{131}{217}$ | **0.6037** | 判定為「可飲用」者中，真正安全的比例為 60.37% |
| **Recall (TPR)** | $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$ | $\frac{131}{131 + 125} = \frac{131}{256}$ | **0.5117** | 實際可飲用水中，成功放行 51.17% |
| **Specificity (TNR)** | $\frac{\mathrm{TN}}{\mathrm{TN} + \mathrm{FP}}$ | $\frac{314}{314 + 86} = \frac{314}{400}$ | **0.7850** | 實際不可飲用水中，成功攔截 78.50% |
| **F1-Score** | $2 \times \frac{\mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$ | $2 \times \frac{0.6037 \times 0.5117}{0.6037 + 0.5117}$ | **0.5539** | 精確率與召回率之調和平均 55.39% |
| **FPR（誤放行率）** | $\frac{\mathrm{FP}}{\mathrm{FP} + \mathrm{TN}}$ | $\frac{86}{86 + 314} = \frac{86}{400}$ | **0.2150** | ⚠️ **21.50% 的不可飲用水被誤放行！** |
| **FNR（誤拒率）** | $\frac{\mathrm{FN}}{\mathrm{FN} + \mathrm{TP}}$ | $\frac{125}{125 + 131} = \frac{125}{256}$ | **0.4883** | 48.83% 的可飲用水被保守判定為不可飲用 |

#### 6.4.3 風險評估與閾值調整方向

**正確預測（共 445 / 656 筆，67.84%）**：
- **True Negative（ $\mathrm{TN} = 314$ ）**：成功攔截 314 筆不可飲用水樣。
- **True Positive（ $\mathrm{TP} = 131$ ）**：正確放行 131 筆可飲用水樣。

**預測錯誤（共 211 / 656 筆，32.16%）**：
- **False Positive（ $\mathrm{FP} = 86$ ）⚠️ 極高健康風險**：
  - 將 **86 筆實際不可飲用的水樣誤判為「可飲用」**，佔所有實際不可飲用水樣的 **21.50%**（ $86 / 400$ ）。
  - 若直接依此結果供水，將造成公共衛生風險！
  - **安全優先對策**：應**提高**「可飲用」的判定閾值（如 $\tau = 0.60$ 以上），並要求高信心度才直接放行。
- **False Negative（ $\mathrm{FN} = 125$ ）⚠️ 營運與複檢成本**：
  - 將 **125 筆實際可飲用的水樣誤判為「不可飲用」**，佔所有實際可飲用水樣的 **48.83%**（ $125 / 256$ ）。
  - 雖不會危及健康，但會導致過多合格水體進入複檢或重複處理，增加水廠營運成本。

**Baseline Gradient Boosting 在不同決策閾值下之實測表現**：

| 閾值 $\tau$ | Accuracy | Precision | Recall (TPR) | Specificity (TNR) | FP（誤放行不安全水） | FN（誤拒安全水） | 適用傾向 |
|------------|----------|-----------|--------------|------------------|---------------------|----------------|---------|
| 0.30 | 0.6677 | 0.5511 | 0.8008 | 0.5825 | 167（FPR 41.8%） | 51 | 僅適合寬鬆初篩（誤放行風險高） |
| 0.40 | **0.6860** | 0.5868 | 0.6602 | 0.7025 | 119（FPR 29.8%） | 87 | 整體準確率略升，仍偏寬鬆 |
| **0.50（預設）** | 0.6784 | 0.6037 | 0.5117 | 0.7850 | **86（FPR 21.5%）** | **125** | 標準分類閾值 |
| **0.60（保守安全）** | 0.6799 | **0.6575** | 0.3750 | **0.8750** | **50（FPR 12.5%）** | 160 | **供水安全優先：FP 大幅降低 41.9%** |

---

## 7. 模型優化

針對基線表現最佳的 Gradient Boosting（Accuracy `0.6784` 、AUC `0.7490` 、F1-Score `0.5539` ），本節依序執行四種優化策略：**超參數調優**、**類別平衡處理**、**特徵工程**與**模型集成**，並進行**決策閾值分析**與**5-Fold 交叉驗證穩定性檢驗**。

### 7.1 優化方法 1：超參數調優（RandomizedSearchCV）

使用 `RandomizedSearchCV` 在超參數空間中隨機抽樣 30 組組合，並以 5-Fold 交叉驗證的 `roc_auc` 作為優化目標（共 $30 \times 5 = 150$ 次擬合）：

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

gb_param_dist = {
    'n_estimators': randint(100, 300),
    'learning_rate': uniform(0.01, 0.19),
    'max_depth': randint(3, 8),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'subsample': uniform(0.6, 0.4)
}

gb_random = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_distributions=gb_param_dist,
    n_iter=30,
    cv=5,
    scoring='roc_auc',
    random_state=42,
    n_jobs=-1
)
gb_random.fit(X_train, y_train)
```

**實際執行結果**：
```
【調優 Gradient Boosting】（耗時 25.48 秒）
  最佳參數:
    learning_rate:     0.0641
    max_depth:         3
    min_samples_leaf:  1
    min_samples_split: 3
    n_estimators:      229
    subsample:         0.7644
  最佳 5-Fold CV AUC:  0.7585
  測試集表現: Accuracy = 0.6997 (+2.13 百分點), AUC = 0.7649 (+1.58 百分點), F1 = 0.5835

【調優 Random Forest】（耗時 11.45 秒）
  最佳參數:
    max_depth:         22
    max_features:      'log2'
    min_samples_leaf:  9
    min_samples_split: 7
    n_estimators:      127
  最佳 5-Fold CV AUC:  0.7329
```

**調優機制解析**：
- 調優後的 Gradient Boosting 採用**較淺的樹深（ `max_depth=3` ）、較小的學習率（ `0.0641` ）、較多的樹數（ `229` ）與隨機子抽樣（ `subsample=0.7644` ）**。相較基線（ `max_depth=5`, `lr=0.1`, `n_estimators=100` ），這顯著降低了過擬合並提升了泛化能力，使測試集 AUC 躍升至 `0.7649`。

### 7.2 優化方法 2：類別不平衡處理（SMOTE 與類別／樣本權重平衡）

處理類別不平衡（61.0% vs. 39.0%）的常見方法分為資料層面（如 **SMOTE 合成少數類過取樣**）與演算法層面（**類別／樣本權重調整**）。

在本 Notebook 執行環境（`scikit-learn 1.7.2`）中，`imbalanced-learn` 因內部 `_safe_tags` API 變動無法匯入，程式自動切換至穩健的替代方案——**平衡樣本權重（Balanced Sample Weights）**：

$$
w_c = \frac{N}{2 \cdot N_c}, \qquad c \in \{0, 1\}
$$

其中 $N = 2620$ 為訓練集總樣本數， $N_0 = 1598$ （ $w_0 \approx 0.8198$ ）、 $N_1 = 1022$ （ $w_1 \approx 1.2818$ ）。對 `GradientBoostingClassifier` 於 `fit()` 時傳入 `sample_weight` ，對 `RandomForestClassifier` 則設定 `class_weight='balanced'` 。

```python
# Gradient Boosting 不直接支援 class_weight，改以 sample_weight 實現等價平衡
sample_weights = np.where(
    y_train == 1,
    len(y_train) / (2 * (y_train == 1).sum()),
    len(y_train) / (2 * (y_train == 0).sum())
)
gb_smote = GradientBoostingClassifier(**gb_random.best_params_, random_state=42)
gb_smote.fit(X_train, y_train, sample_weight=sample_weights)
```

**實際執行結果**：
```
⚠️ SMOTE 不可用: cannot import name '_safe_tags' from 'sklearn.utils._tags'
將使用替代方案：調整類別權重 (Gradient Boosting 使用 sample_weight；Random Forest 使用 class_weight='balanced')

原始訓練集類別分佈: Class 0 = 1598 (61.0%), Class 1 = 1022 (39.0%)

Gradient Boosting + 類別權重平衡 (表格簡稱 GB + SMOTE + Tuning):
  Accuracy: 0.7058 | AUC: 0.7615 | F1-Score: 0.6446 | 訓練時間: 1.6571 秒

Random Forest + 類別權重平衡 (表格簡稱 RF + SMOTE + Tuning):
  Accuracy: 0.6723 | AUC: 0.7300 | F1-Score: 0.5825 | 訓練時間: 0.3158 秒
```

> *註：為與 Notebook 輸出圖表（ `optimization_comparison.png` ）及 `optimization_comparison.csv` 之標籤保持一致，下述對比表格仍沿用 `GB + SMOTE + Tuning` 與 `RF + SMOTE + Tuning` 作為此平衡策略之模型名稱，實務上對應的是上述類別／樣本權重平衡方案。*

**關鍵發現**：
- **GB + 類別權重平衡** 達到全場最高的 **F1-Score（ `0.6446` ）**，相較基線（ `0.5539` ）絕對提升 `+0.0907` （相對提升 **+16.37%**），且 Accuracy 同步提升至 `0.7058`。
- 無須額外安裝 `imbalanced-learn` 或合成虛構水質樣本，僅透過樣本權重調整即可對輕度不平衡資料取得極佳改善。

### 7.3 優化方法 3：特徵工程（多項式二階交互特徵）

為了捕捉多項水質指標間的協同效應，選取基線 Gradient Boosting 特徵重要性排名前 5 名之特徵（`Solids`, `Sulfate`, `ph`, `Trihalomethanes`, `Conductivity`），利用 `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)` 生成 $\binom{5}{2} = 10$ 個二階乘積交互特徵，將輸入維度由 9 維擴充至 19 維：

```python
from sklearn.preprocessing import PolynomialFeatures

top_5_features_idx = importance_df.head(5).index.tolist()
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)

X_train_poly = poly.fit_transform(X_train[:, top_5_features_idx])
X_test_poly = poly.transform(X_test[:, top_5_features_idx])

# 合併原始 9 個特徵與新增的 10 個二階交互項
X_train_enhanced = np.hstack([X_train, X_train_poly[:, 5:]])
X_test_enhanced = np.hstack([X_test, X_test_poly[:, 5:]])
```

**實際執行結果**：
```
前 5 個重要特徵: ['Solids', 'Sulfate', 'ph', 'Trihalomethanes', 'Conductivity']
特徵維度: 9 → 19（新增 10 個二階交互項）

Gradient Boosting + 特徵工程 性能:
  Accuracy:  0.7073 (Precision: 0.6495, Recall: 0.5430)
  AUC:       0.7501
  F1-Score:  0.5915
  訓練時間:  3.2629 秒
```

**關鍵發現**：
- 達到所有模型中最高的 **Accuracy（ `0.7073` ）** 與極佳的預設閾值 Precision（ `0.6495` ），較基線提升 `+2.90` 個百分點。
- 然而 AUC（ `0.7501` ）低於未加交互項的 `GB + Tuning`（ `0.7649` ），顯示樹模型本身已能透過多層分裂隱式學習特徵交互，顯式加入大量乘積特徵對整體機率排序能力助益有限，且訓練時間增加約 2 倍。

### 7.4 優化方法 4：模型集成（Voting Classifier）

Notebook 將上述三個 Gradient Boosting 變體組合成軟投票（Soft Voting）集成器，權重設為 `[2, 2, 1]` ：

```python
from sklearn.ensemble import VotingClassifier

voting_clf = VotingClassifier(
    estimators=[
        ('gb_tuned', gb_random.best_estimator_),
        ('gb_smote', gb_smote),
        ('gb_enhanced', gb_enhanced)
    ],
    voting='soft',
    weights=[2, 2, 1],
    n_jobs=-1
)
voting_clf.fit(X_train, y_train)
```

**實際執行結果**：
```
Voting Classifier 性能:
  Accuracy:  0.6997 | Precision: 0.6359 | Recall: 0.5391 | F1-Score: 0.5835 | AUC: 0.7649
  訓練時間:  2.0346 秒
```

> **重要工程洞見（為何 Voting Classifier 與 GB + Tuning 數值完全相同？）**：
> 在 `scikit-learn` 中，呼叫 `voting_clf.fit(X_train, y_train)` 會**複製（clone）所有基學習器的超參數並以同一份原始 9 維未加權的 `X_train` 重新訓練**。由於這三個 estimator 皆使用完全相同的 `gb_random.best_params_` 與 `random_state=42`，且未在 `Pipeline` 中封裝 `PolynomialFeatures` 或 `sample_weight`，因此重訓後三個子模型實際上完全等價，輸出與單一 `GB + Tuning` 一模一樣（Accuracy `0.6997`、AUC `0.7649`）。
> **實務改進作法**：若要真正發揮軟投票的異質多樣性優勢，應將不同演算法（如 `GradientBoosting` + `RandomForest` + `ExtraTrees` / `MLP`）組合，或使用 `ColumnTransformer` / `Pipeline` 將特徵工程與各自預處理步驟封裝進對應子模型中。

### 7.5 優化結果總對比

![優化方法性能對比](outputs/P3_Unit12_WaterQuality/figs/optimization_comparison.png)

#### 7.5.1 完整性能對比表（與 `optimization_comparison.csv` 一致）

| 模型 | Accuracy | AUC | F1-Score | Accuracy 變化（百分點） | AUC 變化（百分點） |
|------|----------|-----|----------|----------------------|-------------------|
| **Baseline GB** | 0.6784 | 0.7490 | 0.5539 | — | — |
| **GB + Tuning** | 0.6997 | **0.7649** | 0.5835 | +2.13% | **+1.58%** |
| **GB + SMOTE + Tuning** *(註：實為類別權重平衡)* | 0.7058 | 0.7615 | **0.6446** | +2.74% | +1.25% |
| RF + SMOTE + Tuning *(註：實為類別權重平衡)* | 0.6723 | 0.7300 | 0.5825 | -0.61% | -1.90% |
| **GB + Feature Engineering** | **0.7073** | 0.7501 | 0.5915 | **+2.90%** | +0.10% |
| **Voting Classifier** | 0.6997 | **0.7649** | 0.5835 | +2.13% | **+1.58%** |

*(註：上表「變化」欄位依 Notebook 定義計算絕對百分點差，即 $(\mathrm{Score}_{\mathrm{opt}} - \mathrm{Score}_{\mathrm{base}}) \times 100\%$ 。)*

#### 7.5.2 關鍵發現總結

1. **最高 AUC**：`GB + Tuning`（ `0.7649` ，較基線 +1.58 個百分點，相對提升 +2.12%）——具備最佳的全域排序與機率區分能力。
2. **最高 Accuracy**：`GB + Feature Engineering`（ `0.7073` ，較基線 +2.90 個百分點，相對提升 +4.27%）——在標準閾值 0.50 下整體答對率最高。
3. **最高 F1-Score**：`GB + SMOTE + Tuning`（類別權重平衡， `0.6446` ，較基線 +9.07 個百分點，相對提升 **+16.37%**）——大幅提升對可飲用類（Class 1）的召回率（由 0.5117 升至 0.6836）同時維持良好精確率（0.6098）。
4. **與基線相比退步之項目**：`RF + SMOTE + Tuning`（Accuracy `0.6723` 、AUC `0.7300` ）雖優於基線 Random Forest（Accuracy `0.6662` 、AUC `0.7279` ），但仍低於基線 Gradient Boosting（ `0.6784` / `0.7490` ），因此圖中以 Baseline GB 為紅虛線基準時呈現負增益。

### 7.6 決策閾值優化分析

#### 7.6.1 Notebook 閾值搜尋結果（以 `GB + 類別權重平衡` 模型針對 Class 1 `Potable` 計算）

在 Notebook 第 9.8 節中，以 `precision_recall_curve` 搜尋 `GB + 類別權重平衡` 模型對正類（ `1 = Potable` ）之最佳 F1-Score 與高 Recall 閾值，實際輸出如下：

```
【預設閾值 0.500 的性能】
  Threshold:  0.5000 | Accuracy: 0.7058 | Precision: 0.6098 | Recall: 0.6836 | F1-Score: 0.6446

【最佳 F1-Score 閾值（針對 Class 1）】
  Threshold:  0.3038 | Precision: 0.5131 | Recall: 0.9180 | F1-Score: 0.6583

【高 Recall 閾值（Recall >= 0.70 且 Precision 最大）】
  Threshold:  0.4839 | Accuracy: 0.7058 | Precision: 0.6061 | Recall: 0.7031 | F1-Score: 0.6510
```

#### 7.6.2 安全優先 vs. 正類 F1 最佳化：完整閾值對照表

延續第 2.2 節的關鍵提醒：因為 `1 = Potable（安全）`、`0 = Not Potable（不安全）`，若將閾值壓低至 `0.3038` ，雖可讓可飲用水的 Recall 達 91.8%，卻會導致 **223 筆不可飲用水被誤放行（FP=223, FPR=55.8%）**！反之，若追求**供水安全（攔截不安全水、最小化 FP）**，則必須**提高放行閾值**（例如 $\tau = 0.65$ 或 $0.70$ ）。

下表呈現 `GB + 類別權重平衡` 模型從低閾值到高閾值的完整實算數據，讓學習者清楚看見不同目標對應的真實取捨：

| 決策閾值 $\tau$ | Accuracy | Precision（放行安全率） | Recall（可飲用放行率） | Specificity（不安全攔截率） | FP（誤放行不安全水） | FN（誤拒安全水） | 實務定位 |
|----------------|----------|----------------------|---------------------|--------------------------|---------------------|----------------|---------|
| `0.3038` | 0.6265 | 0.5120 | **0.9141** | 0.4425 | 223（FPR 55.8%） | 22 | 僅追求正類 F1 極大化（**切勿直接用於直接供水放行**） |
| `0.4839` | 0.7043 | 0.6047 | 0.6992 | 0.7075 | 117（FPR 29.3%） | 77 | 平衡 F1 與較高正類召回率 |
| `0.5000` | 0.7058 | 0.6098 | 0.6836 | 0.7200 | 112（FPR 28.0%） | 81 | 標準預測閾值 |
| `0.6000` | **0.7104** | 0.6557 | 0.5430 | 0.8175 | 73（FPR 18.3%） | 117 | 兼顧最高準確率與較低誤放行 |
| **`0.6500`** | 0.6966 | **0.6629** | 0.4531 | **0.8525** | **59（FPR 14.8%）** | 140 | **社區水塔／較高安全要求** |
| **`0.7000`** | 0.6677 | 0.6484 | 0.3242 | **0.8875** | **45（FPR 11.3%）** | 173 | **自來水廠直接放行門檻**（其餘送複檢或阻擋） |

*(註：上表 `0.3038` 與 `0.4839` 為四捨五入至小數第四位之閾值直接套用 `>=` 運算結果，與 `precision_recall_curve` 未截斷浮點數結果相差 1 筆邊界樣本。)*

### 7.7 交叉驗證穩定性檢驗

使用 5-Fold 交叉驗證評估優化後三個主要模型在訓練集上的性能穩定性，實際執行結果如下：

```
【GB + Tuning】
  Accuracy:  0.7095 ± 0.0098 | AUC: 0.7585 ± 0.0118 | F1: 0.5866 ± 0.0124 | Precision: 0.6598 ± 0.0196 | Recall: 0.5284 ± 0.0124

【GB + SMOTE + Tuning】
  Accuracy:  0.7095 ± 0.0098 | AUC: 0.7585 ± 0.0118 | F1: 0.5866 ± 0.0124 | Precision: 0.6598 ± 0.0196 | Recall: 0.5284 ± 0.0124

【GB + Feature Eng.】
  Accuracy:  0.7103 ± 0.0086 | AUC: 0.7579 ± 0.0101 | F1: 0.5881 ± 0.0120 | Precision: 0.6608 ± 0.0186 | Recall: 0.5303 ± 0.0178

【穩定性排名（基於 AUC 標準差）】
1. GB + Feature Eng.   | AUC: 0.7579 ± 0.0101 [良好]
2. GB + Tuning         | AUC: 0.7585 ± 0.0118 [良好]
3. GB + SMOTE + Tuning | AUC: 0.7585 ± 0.0118 [良好]
```

> **技術註記**：由於 Notebook 在執行 `cross_validate()` 時未將 `sample_weight` 透過 `params` 傳入（且 `X_train_smote` 在無 SMOTE 套件時等同於 `X_train`），故 `GB + SMOTE + Tuning` 的 CV 數值與 `GB + Tuning` 完全一致。實務上可在 `cross_validate(..., params={'sample_weight': sample_weights})` 中傳入樣本權重以取得加權 CV 估計。

**穩定性評估分級標準**：

| 模型 | 5-Fold CV AUC 均值 | AUC 標準差 | 穩定性等級 | 適合生產部署 |
|------|-------------------|-----------|-----------|-------------|
| `GB + Feature Eng.` | 0.7579 | **0.0101** | 良好（接近極佳） | ✅ |
| `GB + Tuning` | **0.7585** | 0.0118 | 良好 | ✅ |
| `GB + SMOTE + Tuning` | **0.7585** | 0.0118 | 良好 | ✅ |

- **極佳**： $\sigma_{\mathrm{AUC}} < 0.01$ ；**良好**： $0.01 \le \sigma_{\mathrm{AUC}} < 0.02$ ；**普通**： $0.02 \le \sigma_{\mathrm{AUC}} < 0.03$ ；**較差**： $\sigma_{\mathrm{AUC}} \ge 0.03$ 。
- 本案例三個優化模型的 AUC 標準差皆介於 `0.0101` 至 `0.0118`（均 $< 0.02$ ），表現高度穩定，具備投入輔助篩查系統的可靠度。

### 7.8 最終模型推薦與實務部署流程

1. **追求最高 AUC 與彈性多閾值決策**：選用 **`GB + Tuning`**（AUC `0.7649` 、Accuracy `0.6997` ），且僅需原始 9 個特徵，部署維護最簡潔。
2. **追求最高預設閾值準確率與穩定性**：選用 **`GB + Feature Engineering`**（Accuracy `0.7073` 、CV AUC std `0.0101` ）。
3. **追求兩類別最平衡的預測（最高 F1-Score）**：選用 **`GB + 類別權重平衡 + Tuning`**（Accuracy `0.7058` 、AUC `0.7615` 、F1 `0.6446` ）。

**實務三區間分層判斷流程**（以模型輸出之可飲用機率 $p = P(y = 1 \mid \mathbf{x})$ 為準）：

```
原水／淨水採樣 → 9 項水質指標感測 → ML 模型輸出可飲用機率 p
  ├─ p ≥ 0.70        → 低風險（高信心可飲用） → 放行供水
  ├─ 0.30 ≤ p < 0.70 → 中風險（邊界不確定）   → 觸發關鍵指標／實驗室複檢
  └─ p < 0.30        → 高風險（高信心不可飲用）→ 立即阻擋供水並啟動水處理
```

---

## 8. 特徵重要性分析

### 8.1 Gradient Boosting 特徵重要性

![Gradient Boosting 特徵重要性與累積貢獻](outputs/P3_Unit12_WaterQuality/figs/feature_importance.png)

> *註：左圖標題因 Notebook 繪圖模板保留原始字串而標示為 `Feature Importance (Random Forest)`，實際上 `best_model` 為基線表現最佳之 **Gradient Boosting** 模型，其數值與下方報表完全一致。*

#### 8.1.1 實際執行結果

| 排名 | 特徵名稱 | 重要性分數 | 佔比 (%) | 累積貢獻 (%) | 達標里程碑 |
|------|---------|-----------|---------|-------------|-----------|
| 1 | **`Solids`** | **0.1600** | 16.00% | 16.00% | 最重要特徵 |
| 2 | **`Sulfate`** | **0.1548** | 15.48% | 31.49% | — |
| 3 | **`ph`** | **0.1545** | 15.45% | 46.94% | 前 3 項近半貢獻 |
| 4 | **`Trihalomethanes`** | **0.1357** | 13.57% | 60.51% | — |
| 5 | **`Conductivity`** | **0.1227** | 12.27% | 72.78% | 前 5 項突破 72% |
| 6 | **`Chloramines`** | **0.0914** | 9.14% | **81.92%** | ⭐ 突破 80% 門檻 |
| 7 | `Turbidity` | 0.0647 | 6.47% | 88.38% | — |
| 8 | `Hardness` | 0.0609 | 6.09% | **94.48%** | ⭐ 突破 90% 門檻 |
| 9 | `Organic_carbon` | 0.0552 | 5.52% | 100.00% | 重要性最低 |

#### 8.1.2 圖片與特徵意義解析

1. **前三名鼎足而立（合計 46.94%）**：
   - **`Solids`（16.00%）**、**`Sulfate`（15.48%）** 與 **`ph`（15.45%）** 三項特徵的權重極為接近，合計即貢獻將近一半的分裂增益。
   - 特別值得注意的是，**`ph`** 在線性相關係數中僅有 $r = +0.044$ ，但在 Gradient Boosting 中卻名列第 3（15.45%）！這正是樹模型能有效捕捉「過酸與過鹼皆不可飲用、僅中性區間較安全」這種**非單調倒 U 型關係**的直接證據。
2. **中段核心指標（第 4–6 名，累積達 81.92%）**：
   - **`Trihalomethanes`（13.57%）**、**`Conductivity`（12.27%）** 與 **`Chloramines`（9.14%）** 皆反映消毒化學與離子負荷，與前述負相關方向一致。
   - 如右圖累積曲線所示，**前 6 項特徵即可達 81.92% 累積重要性**（跨越紅色 80% 門檻線）；**前 8 項特徵達 94.48%**（跨越橘色 90% 門檻線）。
3. **後段指標（第 7–9 名）**：
   - **`Turbidity`（6.47%）**、**`Hardness`（6.09%）** 與 **`Organic_carbon`（5.52%）** 的分裂貢獻相對較低，但皆高於 5%，表示所有 9 項指標均有一定預測資訊量，未出現完全無效的冗餘特徵。

### 8.2 實務監測與成本優化建議

結合特徵重要性與儀器投資成本，水廠可採取**分級監測配置**：

- **日常高頻監測（核心 6 項，覆蓋 81.92% 預測能力）**：
  - `Solids`（攜帶式／線上 TDS 計）、`Sulfate`（離子測試套組或光度計）、`ph`（線上 pH 電極）、`Trihalomethanes`（THMs 快速檢測套組）、`Conductivity`（線上導電度計）與 `Chloramines`（餘氯／氯胺比色計）。
  - 值得注意的是，硬體成本最高的線上 TOC 分析儀（對應 `Organic_carbon`，動輒新台幣 50,000 元以上）在本模型中的相對重要性最低（5.52%），因此於預算受限之日常初篩站點可列為週期性抽驗項目，而非每點必配之即時感測器。
- **定期全檢（完整 9 項 + 微生物與重金屬）**：
  - 針對高敏感場所（醫院、學校、淨水廠主出水口），仍須保留完整 9 項理化分析，並搭配法規要求之大腸桿菌群與重金屬定期檢驗。

### 8.3 延伸概念：Permutation Importance

基於樹節點不純度下降（Impurity-based / Gini Importance）的特徵重要性雖然計算快速，但容易高估高基數（連續數值分佈廣）的特徵，且反映的是**訓練集**的分裂貢獻。若要評估特徵在**測試集**上的真實預測貢獻，實務上建議搭配**置換重要性（Permutation Importance）**：隨機打亂單一特徵 $j$ 的測試集數值，觀察模型評估指標的下降幅度：

$$
\mathrm{PI}_j = S_{\mathrm{orig}} - \frac{1}{K} \sum_{k=1}^{K} S_{j, k}^{\mathrm{perm}}
$$

其中 $S_{\mathrm{orig}}$ 為原始測試集分數， $S_{j, k}^{\mathrm{perm}}$ 為第 $k$ 次打亂特徵 $j$ 後之分數。

```python
from sklearn.inspection import permutation_importance

perm_result = permutation_importance(
    best_model, X_test, y_test,
    n_repeats=10,
    random_state=42,
    scoring='roc_auc'
)

perm_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance_Mean': perm_result.importances_mean,
    'Importance_Std': perm_result.importances_std
}).sort_values('Importance_Mean', ascending=False)
print(perm_df)
```

| 比較項目 | Impurity-based Feature Importance | Permutation Importance |
|---------|-----------------------------------|------------------------|
| **計算依據** | 訓練過程之樹節點不純度下降總和 | 驗證／測試集打亂特徵後之性能衰減 |
| **計算速度** | 極快（訓練完成即內建取得） | 較慢（需重複推論 $K \times p$ 次） |
| **適用模型** | 僅限樹狀模型 | 模型無關（Model-Agnostic） |
| **主要優勢** | 直覺快速、適合初步特徵篩選 | 較不易受過擬合與高基數特徵偏差影響 |

---

## 9. ROC 曲線與 AUC 分析

### 9.1 多模型 ROC 曲線比較（實際執行結果）

![六種分類模型 ROC 曲線比較](outputs/P3_Unit12_WaterQuality/figs/roc_curves.png)

**實際 AUC 分數比較（與上圖及 `model_comparison.csv` 完全一致）**：

| 排名 | 模型 | AUC | 區分能力等級 | 解讀 |
|------|------|-----|-------------|------|
| 🥇 1 | **Gradient Boosting** | **0.7490** | 良好（0.7–0.8） | 曲線全程最靠近左上角，排序區分力最強 |
| 🥈 2 | **Random Forest** | **0.7279** | 良好（0.7–0.8） | 緊追 GB，明顯領先其餘四種非集成模型 |
| 🥉 3 | Gaussian NB | 0.6462 | 中等（0.6–0.7） | 整體機率排序優於線性與單樹模型 |
| 4 | SVC (RBF) | 0.6360 | 中等（0.6–0.7） | 與 Logistic Regression 曲線高度接近 |
| 5 | Logistic Regression | 0.6313 | 中等（0.6–0.7） | 線性分類器之合理基線水準 |
| 6 | Decision Tree | 0.6223 | 中等偏弱（0.6–0.7） | 葉節點機率離散度高、曲線呈明顯折線 |
| — | Random Classifier | 0.5000 | 無區分能力 | 對角虛線基準 |

**圖片深度分析**：
- 圖中清楚分為兩個梯隊：**第一梯隊**為 Gradient Boosting（藍線，AUC `0.7490` ）與 Random Forest（青綠線，AUC `0.7279` ），在 $\mathrm{FPR} \in [0.2, 0.6]$ 區間顯著拉開與其他模型的距離；**第二梯隊**為其餘四個模型（AUC 集中於 `0.622` – `0.646` ）。
- **為何最佳基線 AUC 約落在 0.75？** 主要源於資料集 9 項特徵全面存在 17.6%–27.8% 缺失值、兩類別特徵空間重疊度高，以及未涵蓋微生物與重金屬等關鍵飲水安全項目。在真實世界環境監測中，AUC 達 `0.75–0.76` 已足以作為高效率之**前端輔助初篩工具**。

### 9.2 優化後模型 ROC 性能對比

| 模型 | 測試集 AUC | 絕對變化（百分點） | 相對提升幅度 |
|------|-----------|------------------|-------------|
| Baseline GB | 0.7490 | — | — |
| **GB + Tuning** | **0.7649** | **+1.58%** | **+2.12%** |
| **GB + SMOTE + Tuning** *(類別權重平衡)* | 0.7615 | +1.25% | +1.66% |
| GB + Feature Engineering | 0.7501 | +0.10% | +0.14% |
| **Voting Classifier** | **0.7649** | **+1.58%** | **+2.12%** |

### 9.3 ROC 曲線與 Youden's Index 閾值選擇

在醫學診斷與二元分類中，常以 **Youden's $J$ 統計量**尋找 ROC 曲線上距離隨機對角線最遠的平衡操作點：

$$
J(\tau) = \mathrm{TPR}(\tau) - \mathrm{FPR}(\tau) = \mathrm{Sensitivity}(\tau) + \mathrm{Specificity}(\tau) - 1
$$

```python
from sklearn.metrics import roc_curve
import numpy as np

# 以 AUC 最高的 GB + Tuning 模型計算 ROC 曲線
y_proba_tuned = gb_random.best_estimator_.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba_tuned)

# 計算 Youden's Index
youden_j = tpr - fpr
best_idx = np.argmax(youden_j)

print(f"最佳平衡閾值 (Youden's J): {thresholds[best_idx]:.4f}")
print(f"對應 TPR (Recall):         {tpr[best_idx]:.4f}")
print(f"對應 FPR:                  {fpr[best_idx]:.4f}")
print(f"Youden's J 值:             {youden_j[best_idx]:.4f}")
```

**實際計算結果（`GB + Tuning` 模型）**：
```
最佳平衡閾值 (Youden's J): 0.3900
對應 TPR (Recall):         0.7109
對應 FPR:                  0.2900  (對應 Specificity = 0.7100)
Youden's J 值:             0.4209
```

*(註：Youden's Index 隱含「誤放行 FP 與誤拒 FN 成本相等」之假設；在水質供水安全場景中，因 FP 風險遠高於 FN，實務上應選擇高於 Youden's Index 之放行閾值。)*

### 9.4 TPR / FPR 權衡表與貝氏成本敏感決策

#### 9.4.1 `GB + Tuning` 模型跨閾值實算權衡表

| 閾值 $\tau$ | TPR (Recall) | FPR（誤放行率） | TNR (Specificity) | Precision | F1-Score | 實務定位 |
|------------|--------------|----------------|-------------------|-----------|----------|---------|
| 0.25 | 0.8828 | 0.5225 | 0.4775 | 0.5195 | 0.6541 | 極寬鬆（逾半數不安全水誤放行，不建議直接放行） |
| 0.30 | 0.8125 | 0.4475 | 0.5525 | 0.5375 | 0.6470 | 寬鬆初篩（適合作為「低於 0.30 直接阻擋」的下界） |
| 0.35 | 0.7617 | 0.3575 | 0.6425 | 0.5769 | **0.6566** | 正類 F1 接近峰值 |
| 0.40 | 0.6836 | 0.2850 | 0.7150 | 0.6055 | 0.6422 | 接近 Youden's $J$ 平衡點（0.3900） |
| 0.45 | 0.5859 | 0.2350 | 0.7650 | 0.6148 | 0.6000 | 略偏向控制誤放行 |
| **0.50** | 0.5391 | 0.1975 | 0.8025 | 0.6359 | 0.5835 | 標準預設閾值 |
| 0.60 | 0.3281 | 0.1075 | 0.8925 | 0.6614 | 0.4386 | 高安全標準（FPR 壓低至 10.8%） |
| **0.65** | 0.2656 | 0.0750 | **0.9250** | 0.6939 | 0.3842 | **嚴格供水放行（僅 30/400 筆 FP）** |
| **0.70** | 0.1992 | **0.0475** | **0.9525** | **0.7286** | 0.3129 | **極高安全直接放行門檻（攔截 95.3% 不安全水）** |

#### 9.4.2 貝氏成本敏感決策（Cost-Sensitive Decision Theory）

設不可飲用（ $Y = 0$ ）之先驗機率為 $P(Y = 0)$ ，可飲用（ $Y = 1$ ）之先驗機率為 $P(Y = 1)$ ；令 $C_{\mathrm{FP}}$ 為「將不安全水誤放行」之成本（如公共衛生賠償、停水損失）， $C_{\mathrm{FN}}$ 為「將安全水誤判為不安全而送複檢」之成本（如人工檢驗費用）。

欲最小化期望誤判總成本，ROC 曲線上的最優切點斜率 $m^*$ 與對應的貝氏最優機率閾值 $\tau^*$ 為：

$$
m^* = \frac{\mathrm{d}\,\mathrm{TPR}}{\mathrm{d}\,\mathrm{FPR}} = \frac{P(Y = 0)}{P(Y = 1)} \cdot \frac{C_{\mathrm{FP}}}{C_{\mathrm{FN}}}, \qquad \tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}
$$

**工程實例計算**：
- 假設一次誤放行事件之潛在社會／法律成本 $C_{\mathrm{FP}} = 50,000$ 元，而將可疑水樣送複檢之成本 $C_{\mathrm{FN}} = 500$ 元（成本比 $100:1$ ），代入公式得 $\tau^* = \frac{50000}{50500} \approx 0.99$ ——這從數學上嚴格證明：**當誤放行代價遠大於複檢代價時，絕不應降低放行閾值，反而應大幅提高直接放行門檻，並將大量中低信心樣本導入人工／實驗室複檢流程（即三階段分層決策）！**
- 若情境為次級非飲用回收水監測，假設 $C_{\mathrm{FP}} = 1,500$ 元、 $C_{\mathrm{FN}} = 500$ 元（成本比 $3:1$ ），則 $\tau^* = \frac{1500}{1500 + 500} = 0.75$ ，亦與前述高安全放行門檻（ $0.70$ ）高度一致。

---

## 10. Precision-Recall 曲線分析

### 10.1 為何不平衡分類需要 PR 曲線？

本資料集具有輕度類別不平衡（Not Potable 60.99% vs. Potable 39.01%）。對比 ROC 與 PR 曲線的核心差異：

| 比較面向 | ROC 曲線 | Precision-Recall（PR）曲線 |
|---------|---------|---------------------------|
| **橫軸** | $\mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP} + \mathrm{TN}}$ | $\mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$ |
| **縱軸** | $\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$ | $\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$ |
| **是否受 $\mathrm{TN}$ 數量影響** | 是（分母含大量 $\mathrm{TN}$ 時會稀釋 $\mathrm{FPR}$ ） | 否（完全聚焦於正類預測品質） |
| **隨機分類器基準** | 對角線（ $\mathrm{AUC} = 0.50$ ） | 水平線（ $\mathrm{AP} = \text{正類比例}$ ） |
| **核心優勢** | 評估跨閾值的整體排序能力 | 在少數類預測中直接揭露 $\mathrm{FP}$ 對精確率的衝擊 |

### 10.2 多模型 PR 曲線比較（實際執行結果）

![六種分類模型 Precision-Recall 曲線比較](outputs/P3_Unit12_WaterQuality/figs/pr_curves.png)

**實際 Average Precision（AP）分數比較（與上圖完全一致）**：

| 排名 | 模型 | 實際 AP | 隨機基準 AP | 相對基準提升幅度 | 解讀 |
|------|------|---------|------------|----------------|------|
| 🥇 1 | **Gradient Boosting** | **0.6381** | 0.3902 | **+63.5%** | 在全 Recall 區間幾乎全面領先 |
| 🥈 2 | **Random Forest** | **0.5939** | 0.3902 | +52.2% | 緊隨 GB，中高 Recall 區表現穩健 |
| 🥉 3 | Gaussian NB | 0.5405 | 0.3902 | +38.5% | 在低至中 Recall 區間表現優於線性模型 |
| 4 | SVC (RBF) | 0.5286 | 0.3902 | +35.5% | 與 Logistic Regression 非常接近 |
| 5 | Logistic Regression | 0.5283 | 0.3902 | +35.4% | 線性基準表現 |
| 6 | Decision Tree | 0.4806 | 0.3902 | +23.2% | 機率離散化造成階梯與大幅折降 |

**圖片與基準線解析**：
- 測試集共有 656 筆樣本，其中 `Potable (1)` 為 256 筆，因此隨機猜測基準線為 $\mathrm{Baseline\ AP} = \frac{256}{656} \approx 0.3902$ （圖中黑色水平虛線）。
- **Gradient Boosting** 在極低 Recall（ $< 0.06$ ）的高信心預測區間甚至達到 $\mathrm{Precision} = 1.0$ ，代表模型對極高機率樣本具備高度可信的放行判斷力；即使在 $\mathrm{Recall} \approx 0.85$ 時，Precision 仍維持在 `0.55` 左右，顯著優於隨機基準。

### 10.3 PR 曲線特性與操作點權衡

從 `pr_curves.png` 的 Gradient Boosting 曲線可劃分出三個典型操作區域：
- **高精確率區（左上方， $\mathrm{Recall} < 0.30$ ， $\mathrm{Precision} \approx 0.65\text{--}1.00$ ）**：對應高決策閾值（如 $\tau \ge 0.65$ ），**最適合嚴格控管 FP 的供水直接放行區間**。
- **平衡區（中段， $\mathrm{Recall} \approx 0.50\text{--}0.70$ ， $\mathrm{Precision} \approx 0.58\text{--}0.64$ ）**：對應標準閾值（ $\tau \approx 0.45\text{--}0.55$ ），適合一般品質評估與效能基準對比。
- **高召回率區（右下方， $\mathrm{Recall} > 0.85$ ， $\mathrm{Precision} \approx 0.45\text{--}0.55$ ）**：對應低閾值（ $\tau \le 0.30$ ），幾乎可將所有合格水樣選出，但會夾帶大量不可飲用水樣（高 FP），**僅可作為「排除高風險水樣（機率低於 0.30 直接阻擋）」之下界參考**。

### 10.4 優化後模型 PR 性能（AP）對比

以相同測試集（656 筆）實際計算各優化模型之 Average Precision（AP）：

| 模型 | 測試集 AP | 絕對變化 | 相對基線變化 | 備註 |
|------|----------|---------|-------------|------|
| Baseline GB | 0.6381 | — | — | 基線水準 |
| **GB + Tuning** | **0.6612** | **+0.0231** | **+3.62%** | 最佳 AP，超參數正規化顯著提升機率排序品質 |
| **GB + SMOTE + Tuning** *(類別權重平衡)* | 0.6522 | +0.0141 | +2.21% | 次佳 AP，同時擁有最高 F1-Score（0.6446） |
| GB + Feature Engineering | 0.6295 | -0.0086 | -1.35% | 雖在 0.50 閾值 Accuracy 最高，但全域 PR 面積略降 |
| **Voting Classifier** | **0.6612** | **+0.0231** | **+3.62%** | 與 `GB + Tuning` 等價 |

**關鍵發現**：
- `GB + Tuning` 同時拿下 **最高 AUC（ `0.7649` ）** 與 **最高 AP（ `0.6612` ）**，證實較淺樹深（ `max_depth=3` ）與隨機子抽樣（ `subsample=0.7644` ）能產生校準與排序品質最佳的機率輸出。

### 10.5 F1-Score 最大化與安全優先策略對照

```python
from sklearn.metrics import precision_recall_curve
import numpy as np

# 以 GB + 類別權重平衡模型計算 PR 曲線與各點 F1-Score
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba_gb_smote)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)

best_f1_idx = np.argmax(f1_scores)
print(f"最佳 F1-Score: {f1_scores[best_f1_idx]:.4f}")
print(f"對應閾值:      {thresholds[best_f1_idx]:.4f}")
print(f"Precision:     {precisions[best_f1_idx]:.4f}")
print(f"Recall:        {recalls[best_f1_idx]:.4f}")
```

**實務決策要點**：
- **若追求正類 F1 極大化**（純統計平衡）：閾值 `0.3038` 可得 `F1 = 0.6583`（Precision `0.5131`、Recall `0.9180`），但誤放行率過高。
- **若追求供水安全優先**：應改以 **Precision 與 Specificity** 為主導指標，設定較高放行閾值（如 `0.65` – `0.70` ），並將介於 `0.30` 與 `0.70` 之間的水樣交由複檢處理。

---

## 11. 模型解釋性與可信度分析

### 11.1 為何高風險化工領域需要模型可解釋性？

在飲用水安全、製程安全與醫療監測等高風險應用中，僅有預測分數並不足夠，可解釋性（Explainability）是系統落地的前提：

1. **法規與稽核要求**：公共事業與環境監管機構要求自動化決策具備可追溯依據。
2. **化工領域知識驗證**：工程師需確認模型學到的是合理的物理化學規律，而非資料集中的虛假雜訊。
3. **建立操作員信任**：明確指出「為何這批水被判定為高風險（例如 TDS 或 THMs 過高）」，能協助現場人員迅速對症處理。
4. **錯誤診斷與迭代**：透過剖析 FP 與 FN 樣本，找出感測器偏移或缺失值填補造成的系統性誤差。

### 11.2 全局與局部解釋性工具概覽

| 層級 | 工具名稱 | 核心概念 | 優點 | 限制 |
|------|---------|---------|------|------|
| **全局解釋** | **Feature Importance** | 統計樹分裂不純度下降總量 | 計算極快、內建於樹模型 | 無法顯示正負影響方向 |
| **全局解釋** | **Permutation Importance** | 打亂單一特徵觀察測試分數降幅 | 模型無關、較無過擬合偏差 | 特徵具強共線性時會低估 |
| **全局解釋** | **Partial Dependence Plot (PDP)** | 邊際平均呈現單特徵與預測機率關係 | 直覺揭示非線性曲線形狀 | 忽略特徵間的條件分佈相關性 |
| **局部解釋** | **SHAP（Shapley Values）** | 合作賽局理論公平分配各特徵貢獻 | 同時支援局部與全局、滿足數學公理 | 對非樹模型計算成本較高 |
| **局部解釋** | **LIME** | 在單一樣本鄰域擬合可解釋線性代理模型 | 模型無關、易於理解 | 局部抽樣具隨機不穩定性 |
| **局部解釋** | **ICE Plots** | 繪製每筆樣本的個別條件期望曲線 | 可揭露樣本間異質交互效應 | 樣本多時圖面較擁擠 |

### 11.3 特徵重要性回顧

綜合第 8 章的實測結果，本案例 Gradient Boosting 模型最倚重的前六項特徵依序為：`Solids`（16.00%）、`Sulfate`（15.48%）、`ph`（15.45%）、`Trihalomethanes`（13.57%）、`Conductivity`（12.27%）與 `Chloramines`（9.14%），合計佔比達 **81.92%**，說明溶解鹽分、酸鹼平衡與消毒化學指標是影響模型判斷的三大主軸。

### 11.4 部分依賴圖（PDP）理論與化工意義

**部分依賴函數（Partial Dependence Function）**衡量目標特徵子集合 $x_S$ 在對其餘特徵 $X_C$ 取邊際期望後，對模型預測函數 $\hat{f}$ 的平均影響：

$$
\hat{f}_S(x_S) = \mathbb{E}_{X_C}\left[\hat{f}(x_S, X_C)\right] \approx \frac{1}{n} \sum_{i=1}^{n} \hat{f}\left(x_S, x_C^{(i)}\right)
$$

在 `scikit-learn` 中可直接以 `PartialDependenceDisplay.from_estimator(best_model, X_test, features=[0, 2, 4])` 繪製。依據飲用水化學原理與本資料集分佈，主要特徵的預期效應如下：
1. **`ph`**：呈**倒 U 型關係**——在 WHO 安全範圍（6.5–8.5）內可飲用機率較高，過酸（ $< 6.0$ ）或過鹼（ $> 9.0$ ）時機率顯著下降。
2. **`Solids`（TDS）**：與 `Potability` 呈弱負相關（ $r = -0.13$ ），當 `Solids` 過高（如超過 30,000）時可飲用機率明顯下降。*(提醒：本資料集 `Solids` 數值量級為 0–60,000，與真實自來水 WHO $< 1,000\ \mathrm{ppm}$ 標準不同，檢視 PDP 橫軸時須以資料集實際尺度解讀。)*
3. **`Sulfate` 與 `Trihalomethanes`**：隨濃度升高，可飲用機率整體呈現下降趨勢，反映高硫酸鹽與消毒副產物對水質安全的負面衝擊。

### 11.5 SHAP 值加性解釋理論（進階延伸）

**SHAP（SHapley Additive exPlanations）** 源自合作賽局理論中的 Shapley 值，能將任意單筆樣本 $\mathbf{x}$ 的模型預測值精確拆解為「基線期望值」與「各特徵貢獻值」之和：

$$
f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j(\mathbf{x})
$$

其中 $\phi_0 = \mathbb{E}[f(\mathbf{X})]$ 為背景資料集的平均預測輸出（本案例約對應 0.39 之可飲用基準機率，在 TreeSHAP 預設下常於對數勝算 log-odds 空間進行加總）， $\phi_j(\mathbf{x})$ 為第 $j$ 項水質特徵對該樣本的邊際貢獻值，且嚴格滿足**局部精確性（Local Accuracy）、缺失性（Missingness）與一致性（Consistency）**三大公理。

**單一樣本解讀概念示範**（以機率空間示意）：
```
基線平均可飲用機率 φ₀ : 0.39
各特徵邊際貢獻 φⱼ :
  + ph = 7.20（中性安全）            → +0.14
  + Solids = 18,000（低於中位數）    → +0.11
  + Sulfate = 250 mg/L（偏低）       → +0.08
  + Chloramines = 3.5 ppm（達標）    → +0.06
  - Trihalomethanes = 60 μg/L        → -0.02
  - 其他特徵淨效果                    → +0.04
────────────────────────────────────────────
模型最終預測可飲用機率               = 0.80（低風險，可放行）
```

在實務上，對於 `GradientBoostingClassifier` 可直接呼叫高效率的 `shap.TreeExplainer(best_model)` 產生 **Summary Beeswarm Plot**（全局分佈與方向）與 **Waterfall Plot**（單筆警報歸因報告）。

### 11.6 模型可信度綜合評估

| 評估維度 | 評級（滿分 10 分） | 說明 |
|---------|------------------|------|
| **特徵物理意義透明度** | 9 / 10 | 9 項輸入皆為標準化理化水質參數，具明確化學定義 |
| **模型決策可追蹤性** | 7 / 10 | 樹集成模型可透過特徵重要性、PDP 與 TreeSHAP 解釋 |
| **預測可驗證性** | 9 / 10 | 可隨時透過實驗室儀器分析進行盲測驗證與回饋校正 |
| **資料完整性限制** | 5 / 10 | 本公開資料集缺失率高且缺少微生物／重金屬指標，限制單獨部署上限 |
| **綜合工程定位** | **輔助篩查等級（7.5 / 10）** | **適合做為前端即時初篩與風險預警引擎，須搭配複檢機制** |

---

## 12. 模型部署與實務應用

### 12.1 模型選擇與部署方案比較

依據不同水廠與監測場景的實務需求，可從本案例實測表現中選取最合適之部署方案：

| 方案 | 推薦模型 | Accuracy | AUC | AP | F1-Score | 訓練時間 | 適用場景 |
|------|---------|----------|-----|----|----------|---------|---------|
| **方案一（最高準確率）** | `GB + Feature Engineering` | **0.7073** | 0.7501 | 0.6295 | 0.5915 | 3.26 s | 需最高標準閾值準確率與極佳 CV 穩定性 |
| **方案二（最高 AUC / AP）** | `GB + Tuning` | 0.6997 | **0.7649** | **0.6612** | 0.5835 | ~1.5 s *(單次擬合)* | **風險評估、多閾值三階段分層決策（綜合推薦）** |
| **方案三（最高 F1 平衡）** | `GB + 類別權重平衡 + Tuning` | 0.7058 | 0.7615 | 0.6522 | **0.6446** | 1.66 s | 類別不平衡敏感、希望均衡兩類預測 |
| **方案四（極速推論）** | `Gaussian NB` / `Logistic Regression` | 0.6372 / 0.5838 | 0.6462 / 0.6313 | 0.5405 / 0.5283 | 0.3704 / 0.5219 | **0.002 s / 0.023 s** | 資源極度受限之邊緣裝置快速初篩 |

**選型建議**：
1. **供水廠三階段分層決策**：首選 **方案二（`GB + Tuning`）**，其具備最高 AUC（ `0.7649` ）與最高 AP（ `0.6612` ），且僅需原始 9 項特徵，預處理管線最精簡不易出錯。
2. **標準分類準確率導向**：選用 **方案一（`GB + Feature Engineering`）**，搭配 `Pipeline` 封裝 Top 5 二階交互特徵轉換器以確保線上推論一致性。
3. **平衡兩類預測**：選用 **方案三（`GB + 類別權重平衡 + Tuning`）**，F1-Score 最高（ `0.6446` ）。

### 12.2 模型儲存、載入與預測實作

在配套 Notebook（第 8 節）中，系統會將基線最佳模型（`Gradient Boosting`）及其預處理物件完整序列化至 `outputs/P3_Unit12_WaterQuality/models/`：

```python
import joblib
import json
from pathlib import Path

# ========================================
# 1. 儲存模型、預處理器與中繼資料
# ========================================
joblib.dump(best_model, MODEL_DIR / f'{best_model_name.replace(" ", "_")}_model.pkl')
joblib.dump(scaler, MODEL_DIR / 'scaler.pkl')
joblib.dump(imputer, MODEL_DIR / 'imputer.pkl')

with open(MODEL_DIR / 'feature_names.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(feature_names))

model_info = {
    'model_name': best_model_name,
    'accuracy': float(results_df.iloc[0]['Accuracy']),
    'precision': float(results_df.iloc[0]['Precision']),
    'recall': float(results_df.iloc[0]['Recall']),
    'f1_score': float(results_df.iloc[0]['F1-Score']),
    'auc': float(results_df.iloc[0]['AUC']),
    'training_time': float(results_df.iloc[0]['Training Time (s)']),
    'feature_names': feature_names,
    'n_samples_train': len(X_train),
    'n_samples_test': len(X_test)
}

with open(MODEL_DIR / 'model_info.json', 'w', encoding='utf-8') as f:
    json.dump(model_info, f, indent=2)
```

**實際輸出檔案清單**：
```
outputs/P3_Unit12_WaterQuality/models/
  - Gradient_Boosting_model.pkl
  - imputer.pkl
  - scaler.pkl
  - feature_names.txt
  - model_info.json
```

**載入模型與線上推論函數**：

```python
def load_model(models_dir):
    """依據 model_info.json 動態載入已訓練模型與預處理器"""
    models_dir = Path(models_dir)
    with open(models_dir / 'model_info.json', 'r', encoding='utf-8') as f:
        info = json.load(f)

    model_file = f"{info['model_name'].replace(' ', '_')}_model.pkl"
    model = joblib.load(models_dir / model_file)
    scaler = joblib.load(models_dir / 'scaler.pkl')
    imputer = joblib.load(models_dir / 'imputer.pkl')

    with open(models_dir / 'feature_names.txt', 'r', encoding='utf-8') as f:
        feature_names = f.read().strip().split('\n')

    return model, scaler, imputer, feature_names

def predict_water_quality(sample_data, model, scaler, imputer, feature_names, threshold=0.50):
    """輸入 9 項水質指標字典，回傳預測類別、可飲用機率與四級風險判定"""
    df_new = pd.DataFrame([sample_data])[feature_names]
    df_imputed = imputer.transform(df_new)
    df_scaled = scaler.transform(df_imputed)

    probability = float(model.predict_proba(df_scaled)[0, 1])
    prediction = int(probability >= threshold)

    if probability >= 0.70:
        risk_level = "Low Risk (高信心可飲用)"
    elif probability >= 0.50:
        risk_level = "Medium Risk (建議複檢確認)"
    elif probability >= 0.30:
        risk_level = "High Risk (不建議飲用，需複檢處理)"
    else:
        risk_level = "Very High Risk (高信心不可飲用，嚴禁放行)"

    return prediction, probability, risk_level
```

**Notebook 實際測試樣本推論結果**：
- **測試樣本 1（理想水質：`ph=7.2, Hardness=150, Solids=18000, Chloramines=3.5, Sulfate=250, Conductivity=350, Organic_carbon=10, Trihalomethanes=60, Turbidity=3.5`）**：
  - 預測結果：**可飲用（1）**
  - 可飲用機率：**91.25%**
  - 風險等級：**Low Risk（可直接飲用）**
- **測試樣本 2（高污染水質：`ph=6.0, Hardness=250, Solids=45000, Chloramines=5.5, Sulfate=400, Conductivity=600, Organic_carbon=18, Trihalomethanes=90, Turbidity=5.5`）**：
  - 預測結果：**不可飲用（0）**
  - 可飲用機率：**10.17%**
  - 風險等級：**Very High Risk（嚴禁飲用）**

### 12.3 實務系統架構與部署選項

#### 線上監控決策架構

```
┌────────────────────────┐
│   線上水質感測器陣列    │ → 即時量測 pH, TDS, Conductivity, Turbidity 等指標
└───────────┬────────────┘
            ↓
┌────────────────────────┐
│ 數據採集與預處理管線    │ → 缺失值填補 (imputer) → 標準化 (scaler)
└───────────┬────────────┘
            ↓
┌────────────────────────┐
│   ML 模型推論引擎       │ → 輸出可飲用機率 p = P(Potable = 1 | x)
└───────────┬────────────┘
            ├──→ [p ≥ 0.70]        → ✅ 低風險 → 允許進入供水系統
            ├──→ [0.30 ≤ p < 0.70] → ⚠️ 中度不確定 → 觸發人工／實驗室複檢
            └──→ [p < 0.30]        → ❌ 高風險 → 觸發警報、阻擋放行並回流處理
```

#### 部署平台比較

| 部署模式 | 代表技術棧 | 優點 | 限制 |
|---------|-----------|------|------|
| **雲端微服務 API** | FastAPI + Docker + 雲端伺服器 | 易於集中管理版本與跨廠擴展 | 依賴網路連線、具網路延遲 |
| **廠區邊緣運算** | 工業電腦 / Raspberry Pi + Python / ONNX | 即時低延遲、斷網仍可運作、資料不出廠 | 需維護現場硬體設備 |
| **嵌入式微控制器** | STM32 / ESP32 + 輕量化樹模型（如 m2cgen） | 硬體成本與功耗極低 | 模型樹數與記憶體受限 |

### 12.4 線上性能監控與更新策略

水源水質會隨季節、降雨量與上游污染源產生**資料飄移（Data Drift）**與**概念飄移（Concept Drift）**，部署後需建立閉環監控：

```python
from datetime import datetime
import pandas as pd

def log_prediction(input_data, prediction, probability, actual=None, log_path='logs/predictions.csv'):
    """記錄每次推論輸入與輸出，供後續實驗室結果回填與飄移監控"""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'prediction': prediction,
        'probability': probability,
        'actual': actual,
        **input_data
    }
    log_df = pd.DataFrame([log_entry])
    header = not Path(log_path).exists()
    log_df.to_csv(log_path, mode='a', header=header, index=False)
    return log_entry
```

**定期更新流程**：
1. **持續回饋蒐集**：將人工與實驗室複檢之真實標籤回填至日誌資料庫。
2. **週期性效能稽核**：每週計算最新驗證批之 Specificity（不安全攔截率）、Precision 與 AUC。
3. **觸發重新訓練**：若 Specificity 或 AUC 相較基準下降逾 5 個百分點，或累積達 500 筆以上新標註水樣，即啟動模型重訓。
4. **影子模式／A/B 驗證**：新舊模型並行推論 1–2 週，確認新模型安全指標達標後再正式切換上線。

### 12.5 成本效益估算（中型水廠示意）

#### 傳統檢測 vs. ML 輔助監控比較

| 比較項目 | 傳統實驗室全檢 | ML 輔助篩查系統 |
|---------|---------------|----------------|
| **單次篩檢成本** | 新台幣 5,000–10,000 元 | 新台幣 10–50 元（線上感測器耗材攤提） |
| **判定回應時間** | 24–48 小時 | $< 1\ \mathrm{s}$ |
| **人力需求** | 2–3 名檢驗人員常駐 | 自動化初篩，人力集中於高風險與邊界複檢 |
| **監控覆蓋率** | 抽樣檢驗 | 24/7 全時段連續監測 |

#### 年度成本估算範例（假設每日 3 批次，實驗室複檢單價新台幣 7,000 元）

- **傳統純實驗室方案**：
  - 檢驗費： $3 \times 365 \times 7,000 = 7,665,000$ 元／年
  - 人力成本： $3 \times 600,000 = 1,800,000$ 元／年
  - **年度總成本**：**新台幣 9,465,000 元／年**
- **ML 輔助分層篩查方案**：
  - 硬體建置（感測器與邊緣主機，一次性）：新台幣 500,000 元
  - 軟體開發與系統整合（一次性）：新台幣 800,000 元
  - 年度耗材校正與維護：新台幣 200,000 元／年
  - 邊界／異常樣本實驗室複檢（假設佔 10%）：新台幣 766,500 元／年
  - **首年總投入**：新台幣 **2,266,500 元**（ $500,000 + 800,000 + 200,000 + 766,500$ ）
  - **次年起年度成本**：新台幣 **966,500 元／年**（ $200,000 + 766,500$ ）
- **投資回報估算**：
  - 首年淨節省：新台幣 **7,198,500 元**（ $9,465,000 - 2,266,500$ ，降低 76.05%）
  - 次年起每年節省：新台幣 **8,498,500 元**（ $9,465,000 - 966,500$ ）
  - 5 年累計節省：新台幣 **41,192,500 元**（ $7,198,500 + 4 \times 8,498,500$ ）
  - 一次性投資（130 萬元）回收期：約 **2 個月**

*(註：實際導入仍須符合當地飲用水法定定期實驗室抽檢規範，ML 系統定位為加密監測與早期預警之輔助工具，而非完全取代法定檢驗。)*

---

## 13. 總結與討論

### 13.1 完整執行結果總結

本案例以 3,276 筆水質樣本（訓練集 2,620 筆、測試集 656 筆，Not Potable 60.99% vs. Potable 39.01%）完成了從資料探索、預處理、六種基線模型評比到四大優化與穩定性檢驗的完整機器學習工作流程：

1. **基線模型評比（6 種演算法）**：
   - 樹狀集成模型顯著優於線性、核方法與單樹模型：**Gradient Boosting** 以 Accuracy `0.6784`、AUC `0.7490`、AP `0.6381` 拔得頭籌；**Random Forest** 居次（Accuracy `0.6662`、AUC `0.7279`、AP `0.5939`）。
2. **四大優化成果比較**：
   - **超參數調優（`GB + Tuning`）**：獲得最高 **AUC（ `0.7649` ，+1.58 百分點）** 與最高 **AP（ `0.6612` ，+3.62% 相對提升）**。
   - **類別權重平衡（`GB + SMOTE + Tuning` 替代方案）**：獲得最高 **F1-Score（ `0.6446` ，較基線相對提升 +16.37%）**，Accuracy 達 `0.7058`、AUC `0.7615`。
   - **特徵工程（`GB + Feature Engineering`）**：新增 Top 5 之 10 個二階交互特徵後，獲得最高 **Accuracy（ `0.7073` ，+2.90 百分點）** 與最穩定的 5-Fold CV（AUC std `0.0101`）。
   - **模型集成（`Voting Classifier`）**：與 `GB + Tuning` 表現一致（Accuracy `0.6997`、AUC `0.7649`），同時揭示了同質重訓未封裝預處理管線時的實作陷阱。
3. **特徵重要性關鍵洞見**：
   - 前 6 項特徵——`Solids`（16.00%）、`Sulfate`（15.48%）、`ph`（15.45%）、`Trihalomethanes`（13.57%）、`Conductivity`（12.27%）與 `Chloramines`（9.14%）——合計貢獻 **81.92%** 預測能力；`Organic_carbon` 重要性最低（5.52%）。

### 13.2 模型性能受限原因與改進方向

#### 13.2.1 為何分類準確率約落在 68%–71%？

1. **全面性高缺失率**：9 項特徵皆有 17.6%–27.8% 缺失值，91.24% 的樣本列含有至少一項缺失，單純中位數填補會在分佈中心產生大量尖峰，損失個別樣本的真實資訊。
2. **特徵與目標僅呈弱線性相關且兩類高度重疊**：最強線性相關僅為 `Solids`（ $r = -0.13$ ），箱型圖顯示兩類四分位區間大面積重合。
3. **缺乏關鍵飲用水致病指標**：資料集僅含 9 項理化指標，未涵蓋大腸桿菌群、總菌落數、重金屬（鉛、汞、砷、鎘）與農藥殘留等決定飲水安全的關鍵欄位。

#### 13.2.2 後續進階改進策略

1. **擴充領域特徵**：導入微生物快篩數值、重金屬感測值、水源季節與水溫等時空環境特徵。
2. **進階缺失值處理**：改用 `IterativeImputer`（MICE）或原生支援缺失值分裂的梯度提升框架（**LightGBM**、**XGBoost**、**CatBoost**、`HistGradientBoostingClassifier`），並搭配 `MissingIndicator` 保留「是否缺測」本身攜帶的訊息。
3. **領域知識特徵工程**：建構具物理意義的衍生變數，例如酸鹼偏離中性程度 $|\mathrm{pH} - 7.0|$ 、法規超標指標旗標（如 $\mathbb{I}(\mathrm{THMs} > 80)$ ）與對數轉換特徵 $\log(1 + \mathrm{Solids})$ 。
4. **真正的異質集成與機率校準**：利用 `Pipeline` 封裝各自的特徵轉換與類別權重，組合 **LightGBM + XGBoost + CatBoost + Random Forest** 進行 Stacking，並套用 `CalibratedClassifierCV`（Isotonic / Sigmoid）提升機率校準精度。

### 13.3 實務分層決策與風險管控建議

#### 13.3.1 三階段分層決策流程

```
階段一：ML 快速初篩（GB + Tuning）
  ├─ [p ≥ 0.70]        → ✅ 低風險（高信心可飲用）→ 直接放行
  ├─ [0.30 ≤ p < 0.70] → ⚠️ 不確定區間 → 進入階段二
  └─ [p < 0.30]        → ❌ 高風險（高信心不可飲用）→ 阻擋並啟動水處理

階段二：關鍵理化指標法規複檢（自動化規則引擎）
  ├─ 逐項核對 pH、Sulfate、THMs、Turbidity、Chloramines 是否符合 WHO/EPA 法規限值
  ├─ 全部合規且感測器狀態正常 → 放行並記錄
  └─ 任一指標逼近或超標 → ⚠️ 進入階段三

階段三：實驗室全面檢測（人工與法定分析）
  └─ 執行微生物、重金屬與完整水質項目檢驗 → 最終放行或處置決策
```

#### 13.3.2 五級風險分級處理表

| 風險等級 | 可飲用機率區間 $p$ | 處置 SOP |
|---------|------------------|----------|
| **極低風險** | $p \ge 0.80$ 且關鍵指標全數合規 | 自動放行供水 |
| **低風險** | $0.70 \le p < 0.80$ | 放行並排入常規抽驗 |
| **中風險** | $0.45 \le p < 0.70$ | 暫緩自動放行，啟動人工複檢與加密監測 |
| **高風險** | $0.30 \le p < 0.45$ | 停止供水並送交實驗室檢測 |
| **極高風險** | $p < 0.30$ | 立即切斷供水閥門、啟動異常處置與水源追溯預案 |

### 13.4 與其他化工分類案例比較與選型指南

#### 13.4.1 水質安全分類 vs. 電力故障檢測案例

| 比較維度 | 電力故障檢測（Unit12 範例一） | 水質安全分類（本案例） |
|---------|-----------------------------|----------------------|
| **任務類型** | 多元分類（6 類故障型態） | 二元分類（可飲用 / 不可飲用） |
| **特徵線性相關性** | 中等（三相電流／電壓物理耦合強） | 弱相關（最高 $\lvert r \rvert = 0.13$ ），特徵彼此近獨立 |
| **最佳模型家族** | 樹集成（Random Forest / Gradient Boosting） | 樹集成（Gradient Boosting） |
| **核心風險指標** | 兼顧各類故障之 Macro-F1 | 在 `1 = Potable` 下嚴控 **FP**（高 Specificity 與 Precision） |

#### 13.4.2 化工分類模型選型速查表

| 應用情境 | 資料特性 | 推薦模型 | 選型理由 |
|---------|---------|---------|---------|
| **水質／環境監測** | 高重疊、非線性交互、含缺失值 | Gradient Boosting、LightGBM、Random Forest | 強非線性切分能力、對特徵尺度不敏感 |
| **化工製程故障診斷** | 高維感測時序統計量、類別不平衡 | XGBoost、Random Forest、SVC | 抗雜訊、具特徵重要性利於根因分析 |
| **高維光譜／化學計量** | 特徵數遠大於樣本數、高度共線 | Logistic Regression (L1/L2)、PLS-DA、Linear SVC | 正則化可防止過擬合、係數具光譜意義 |
| **邊緣即時硬體監控** | 嚴格延遲限制（ $< 1\ \mathrm{ms}$ ） | Decision Tree、Logistic Regression、Gaussian NB | 模型體積極小、推論速度極快 |

### 13.5 化工領域品質控制啟示

將機器學習導入傳統化工品質管理（QC），並非取代標準作業程序（SOP）與精密儀器分析，而是實現四大升級：
1. **從「事後抽檢」轉為「事中即時預警」**：在異常產品或受污染水體出廠前即時攔截。
2. **從「少量抽樣」轉為「100% 連續監控」**：彌補實驗室檢驗週期長所造成的監控空窗。
3. **從「單指標閾值」轉為「多參數協同研判」**：捕捉多項理化參數同時偏離時的複合風險。
4. **從「靜態規則」轉為「數據閉環自適應」**：隨檢驗數據累積持續迭代校準，提升廠區智慧化水準。

---

## 14. 延伸學習與參考資源

### 14.1 進階技術程式範例

#### 14.1.1 進階不平衡處理（`imbalanced-learn` 相容環境適用）

```python
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

# 注意：任何過取樣／重採樣步驟僅能套用於「訓練集」，嚴禁對測試集重採樣！
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# 結合欠取樣清理邊界重疊雜訊
smote_tomek = SMOTETomek(random_state=42)
X_train_st, y_train_st = smote_tomek.fit_resample(X_train, y_train)
```

#### 14.1.2 機率校準（Probability Calibration）

在採用動態閾值與三階段風險分級前，可透過 `CalibratedClassifierCV` 確保模型輸出機率貼近真實事件發生率：

```python
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

calibrated_gb = CalibratedClassifierCV(
    gb_random.best_estimator_,
    method='isotonic',  # 樣本數足夠時可用 isotonic，樣本少時改用 sigmoid (Platt Scaling)
    cv=5
)
calibrated_gb.fit(X_train, y_train)

prob_true, prob_pred = calibration_curve(
    y_test,
    calibrated_gb.predict_proba(X_test)[:, 1],
    n_bins=10
)
```

#### 14.1.3 基於模型的特徵選擇與 RFE

```python
from sklearn.feature_selection import SelectFromModel, RFE

# 1. 保留重要性高於中位數之特徵
selector = SelectFromModel(gb_random.best_estimator_, threshold='median', prefit=True)
selected_cols = [f for f, keep in zip(feature_names, selector.get_support()) if keep]
print("SelectFromModel 選取特徵:", selected_cols)

# 2. 遞迴特徵消除（RFE）精選前 6 項特徵
rfe = RFE(estimator=GradientBoostingClassifier(random_state=42), n_features_to_select=6)
rfe.fit(X_train, y_train)
print("RFE 精選前 6 特徵:", [f for f, keep in zip(feature_names, rfe.support_) if keep])
```

### 14.2 相關資料集與工具資源

- **公開水質與環境資料集**：
  - Kaggle：Water Potability Dataset、Drinking Water Quality Analysis
  - UCI Machine Learning Repository：Water Treatment Plant Dataset
- **進階樹模型與自動化機器學習框架**：
  - 原生支援缺失值分裂之梯度提升套件：**LightGBM**、**XGBoost**、**CatBoost**、`sklearn.ensemble.HistGradientBoostingClassifier`
  - AutoML 工具：**PyCaret**、**AutoGluon**、**FLAML**
- **模型診斷與可解釋性套件**：
  - **SHAP**（`shap.TreeExplainer`）、**Scikit-learn Inspection**（`permutation_importance`、`PartialDependenceDisplay`）、**Yellowbrick**

### 14.3 學習檢核表

完成本案例與配套 Notebook 演練後，您應具備以下能力：

- [ ] 能清楚界定二元分類的正負類編碼，並正確辨識 FP 與 FN 在化工安全上的風險差異
- [ ] 能執行完整 EDA（缺失值、類別不平衡、分佈、相關係數矩陣、分類箱型圖）並解讀數據現象
- [ ] 掌握中位數填補、IQR 異常值檢視、Z-score 標準化與分層抽樣，並理解如何避免資料洩漏
- [ ] 能系統性訓練並比較 6 種分類演算法之 Accuracy、Precision、Recall、Specificity、F1、AUC 與 AP
- [ ] 能運用 `RandomizedSearchCV`、樣本權重平衡、特徵交互工程與 5-Fold CV 優化並驗證模型穩定性
- [ ] 能結合 ROC、PR 曲線與貝氏成本理論設定正確方向的決策閾值與三階段分層放行機制
- [ ] 能運用特徵重要性、PDP 與 SHAP 概念向化工專家解釋模型決策依據並設計部署監控流程

### 14.4 進階挑戰練習

1. **無洩漏 Pipeline 重構**：將 `SimpleImputer`、`StandardScaler` 與 `HistGradientBoostingClassifier` 封裝於單一 `Pipeline`，比較先分割再填補與原生缺失值分裂對 AUC 與 AP 的影響。
2. **異質 Stacking 集成**：結合 `LightGBM`、`CatBoost`、`RandomForestClassifier` 與 `MLPClassifier` 建立 `StackingClassifier`，測試能否將測試集 AUC 突破 `0.78`。
3. **不安全類反轉評估**：將目標標籤反轉為 `y_unsafe = 1 - Potability`，重新繪製 PR 曲線並尋找使「不安全水召回率 $\ge 90\%$ 」之最高精確率操作點。
4. **互動式水質預警 Web App**：利用 `Streamlit` 或 `Gradio` 載入本案例儲存之 `.pkl` 模型，打造可即時輸入 9 項水質參數並顯示風險分級與 SHAP 歸因的網頁介面。

### 14.5 參考文獻

1. World Health Organization (WHO), *Guidelines for Drinking-water Quality*, 4th Edition incorporating the first and second addenda, 2022.
2. US Environmental Protection Agency (US EPA), *National Primary Drinking Water Regulations*, 2023.
3. Pedregosa, F. et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825–2830, 2011.
4. Friedman, J. H., "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*, 29(5), 1189–1232, 2001.
5. Lundberg, S. M. & Lee, S.-I., "A Unified Approach to Interpreting Model Predictions", *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
6. Chawla, N. V. et al., "SMOTE: Synthetic Minority Over-sampling Technique", *Journal of Artificial Intelligence Research (JAIR)*, 16, 321–357, 2002.
7. Saito, T. & Rehmsmeier, M., "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets", *PLOS ONE*, 10(3), e0118432, 2015.

---

## 附錄

### A. 完整程式碼

本講義所有實驗數據、圖表與模型儲存流程均對應以下可執行 Jupyter Notebook：
- **配套演練檔案**：`Part_3/Unit12/Unit12_Example_WaterQuality.ipynb`
- **輸出結果目錄**：`Part_3/Unit12/outputs/P3_Unit12_WaterQuality/`（含 `figs/`、`models/`、`model_comparison.csv`、`optimization_comparison.csv`）

### B. 數據字典

| 欄位名稱 | 中文名稱 | 單位 | 資料型態 | 本資料集實測範圍 | 國際法規參考標準 |
|---------|---------|------|---------|-----------------|----------------|
| `ph` | 酸鹼值 | 無因次 | float64 | 2.14–12.89 | 6.5–8.5（WHO） |
| `Hardness` | 硬度 | mg/L（以 $\mathrm{CaCO_3}$ 計） | float64 | 41.16–350.00 | $< 180$ （軟水至硬水） |
| `Solids` | 總溶解固體量（TDS） | ppm | float64 | 0.00–60,000.00 | $< 1,000$ （WHO）*(註：本資料集尺度偏高)* |
| `Chloramines` | 氯胺 | ppm | float64 | 0.25–13.58 | $\le 4.0$ （US EPA） |
| `Sulfate` | 硫酸鹽 | mg/L | float64 | 63.64–600.00 | $< 500$ （WHO） |
| `Conductivity` | 導電度 | $\mu\mathrm{S/cm}$ | float64 | 124.77–750.00 | $< 400$ （WHO 參考） |
| `Organic_carbon` | 總有機碳（TOC） | ppm | float64 | 0.00–28.41 | $< 2.0$ （US EPA 飲用水） |
| `Trihalomethanes` | 三鹵甲烷（THMs） | $\mu\mathrm{g/L}$ | float64 | 10.08–116.19 | $\le 80$ （US EPA） |
| `Turbidity` | 濁度 | NTU | float64 | 0.00–9.54 | $< 5.0$ （WHO） |
| `Potability` | 可飲用性（目標變數） | — | int64 | 0 或 1 | 0 = 不可飲用，1 = 可飲用 |

### C. 常見問題（FAQ）

**Q1：為什麼所有模型的準確率都只有約 58%–71%？**
A：主要原因包含三點：(1) 本資料集 9 項特徵皆有 17.6%–27.8% 的高比例缺失值；(2) 各特徵與目標變數的線性相關性偏弱（最強僅 `Solids` 之 $r = -0.13$ ），兩類別在特徵空間高度重疊；(3) 缺少微生物（大腸桿菌）與重金屬等飲用水安全關鍵項目。

**Q2：為了確保供水安全、避免把不安全的水放行，應該調「高」還是調「低」決策閾值？**
A：在本資料集 `1 = Potable（可飲用）`、`0 = Not Potable（不可飲用）` 的編碼下，把不安全的水誤判為可飲用屬於 **False Positive（FP）**。因此必須**調高**放行閾值（例如由 `0.50` 提高至 `0.65` – `0.70` ），僅對高信心度水樣放行，並將中低機率水樣導向複檢或阻擋。若反過來將閾值調低至 `0.30` ，反而會讓超過半數的不可飲用水誤放行，造成嚴重公共衛生風險！

**Q3：SMOTE 是否總是優於 `class_weight` / `sample_weight`？**
A：不一定。SMOTE 在極度不平衡（例如 10:1 以上）且特徵分佈界線明確時較具優勢；但在本案例這種輕度不平衡（1.56:1）且類別高度重疊、高缺失填補的資料上，使用 `sample_weight` / `class_weight='balanced'` 不僅免於合成失真樣本，實測更能將 Gradient Boosting 的 F1-Score 由 `0.5539` 顯著提升至 `0.6446`（+16.37%）。

**Q4：Random Forest 與 Gradient Boosting 實務上該如何選擇？**
A：本案例中 Gradient Boosting 在準確率（0.6784 → 0.7073）與 AUC（0.7490 → 0.7649）皆明顯領先 Random Forest（0.6662 / 0.7279），但對超參數（學習率、樹深、子抽樣比例）較敏感且訓練較耗時。實務建議先以 Random Forest 快速建立穩健基線，再以調優後的 Gradient Boosting（或 LightGBM）追求最佳上線效能。

**Q5：線上收到新水質樣本出現極端值或感測器缺測時該如何處理？**
A：先進行物理合理範圍檢核（例如 `ph` 必須位於 0–14、濃度不得為負值）以排除感測器故障；若為真實超標極端值則應保留並立即觸發法規警報規則；若為單項感測器短暫缺測，可由已儲存之 `imputer.pkl` 填補並標記「含填補值，需優先複檢」。

### D. 致謝

- **資料集來源**：Kaggle — Water Potability Dataset（CC0 Public Domain）
- **法規標準參考**：WHO 飲用水品質指導方針、US EPA 國家主要飲用水法規、台灣環境部飲用水水質標準
- **開源軟體生態**：Scikit-learn、Pandas、NumPy、Matplotlib、Seaborn

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 Water Quality Safety Classification 水質安全分類預測
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
