# ML-Guided FeCoCrMnCu LDH OER Catalyst Design — 論文復現與範例演練講義

> **對應論文**：Machine Learning-Guided Design of High-Entropy FeCoCrMnCu Layered Double Hydroxides for Efficient Oxygen Evolution in Alkaline Media
> **期刊與 DOI**：*ACS Catalysis* (2026), DOI: `10.1021/acscatal.5c07303`
> **對應 Notebook**：`paper1_ML_OER.ipynb`
> **對應單元**：Part 3 / Unit 13 整合學習 — 高熵電催化劑機器學習設計實作案例

---

## 學習目標

本範例演練完整復現論文中所有機器學習建模、驗證、可解釋性分析與組成空間搜尋程式碼及 13 張核心圖表，學習目標包含：

1. **高熵電催化劑數據集建構**：理解五元高熵層狀雙氫氧化物（HE-LDHs, FeCoCrMnCu）在鹼性析氧反應（OER）中的組成-性能數據結構與摩爾守恆約束
2. **多項式交互特徵工程**：將 5 個原始元素摩爾分率展開為 51 維高階交互與冪次特徵（2–5 階），捕捉多金屬協同效應與非線性行為
3. **Pearson 相關性分析**：量化特徵與 OER 過電位之間的線性關聯，並識別多重共線性結構
4. **XGBoost 端到端 Pipeline 建置**：整合 Yeo-Johnson 偏態校正轉換 + `SelectKBest`（F-score）過濾式特徵選擇 + 深度為 1（Decision Stump）之正則化 XGBoost 回歸模型
5. **小樣本模型評估與診斷**：執行 Hold-out（80/20）與 5-Fold 交叉驗證，結合散點圖、殘差圖、誤差分佈與箱型圖診斷泛化能力
6. **Gain vs SHAP 雙重視角可解釋性分析**：區分決策樹結構層面增益（Gain）與合作博弈論邊際貢獻（SHAP）的物理意義與差異
7. **全組成空間窮舉搜尋與實證驗證**：對 $C_{24}^{4} = 10{,}626$ 種五元組成進行預測篩選，並以論文實驗最佳配方及 Table S2 獨立樣本驗證模型外推可靠性

## 復現圖表與產物總覽

| 圖號 | 檔案名稱 | 說明 | 分析階段 |
|------|----------|------|----------|
| Figure S1 | `FigureS1_element_distribution.png` | 五種元素摩爾分率分佈直方圖 | 資料探索（EDA） |
| Figure S3 | `FigureS3_overpotential_distribution.png` | 過電位分佈直方圖與常態擬合曲線 | 資料探索（EDA） |
| Figure 3 | `Figure3_pearson_correlation.png` | Top 9 強相關特徵與過電位下三角 Pearson 熱圖 | 特徵相關性分析 |
| Figure 4 | `Figure4_feature_importance.png` | XGBoost Top 15 特徵重要性（Gain，對全 25 特徵歸一化） | 結構層面解釋 |
| Figure 5 | `Figure5_predicted_vs_actual.png` | 訓練集與測試集預測值 vs 實際值散點圖（Parity Plot） | 模型精度評估 |
| Figure S4 | `FigureS4_residual_plot.png` | 預測過電位 vs 殘差散點診斷圖 | 模型殘差診斷 |
| Figure S5 | `FigureS5_error_distribution.png` | 訓練集與測試集預測誤差密度直方圖與常態擬合 | 模型誤差診斷 |
| Figure S6 | `FigureS6_box_plot.png` | 實際值與預測值四組箱型圖對照 | 分佈一致性檢驗 |
| Figure 6 | `Figure6_SHAP_beeswarm.png` | Top 20 特徵 SHAP 蜂群圖（含正負方向與特徵值大小） | 預測層面局部解釋 |
| Figure S7 | `FigureS7_SHAP_bar.png` | Top 20 特徵平均絕對 SHAP 值長條圖 | 預測層面全局解釋 |
| Figure S8 | `FigureS8_predicted_distribution.png` | 10,626 種候選組成之預測過電位分佈與最優標記 | 組成空間窮舉搜尋 |
| Figure 7 | `Figure7_literature_comparison.png` | 與原論文 9 種近期 ML 設計 OER 催化劑（及無 ML 基準）過電位對比 | 文獻性能定位 |
| Figure 15 | `Figure15_efficiency_comparison.png` | 傳統窮舉法 vs ML 引導法實驗工作量對數比較 | 研發效率效益 |

> **註記**：原論文 Figure 8–14（XRD、FE-SEM、HR-TEM、XPS、BET、ICP-OES、LSV 與 72 h 穩定性量測）屬於實體合成與儀器表徵實驗，無法僅透過計算程式碼復現；但本講義會在關鍵處結合論文表徵結果（如 XPS 氧空位與混價態）進行跨尺度機理解讀。

---

## 研究背景與電化學問題定義

電化學水分解是綠氫製備的核心途徑，其中陽極的**析氧反應（Oxygen Evolution Reaction, OER）**涉及四電子-四質子耦合轉移，動力學能障顯著高於陰極析氫反應（HER）：

$$
4\,\mathrm{OH^-} \longrightarrow \mathrm{O_2} + 2\,\mathrm{H_2O} + 4e^- \qquad (E^{\circ} = 1.23\ \mathrm{V\ vs.\ RHE})
$$

在實際鹼性電解槽（1.0 M KOH）中，需施加高於熱力學平衡電位 $1.23\ \mathrm{V}$ 的額外電位，即**過電位（Overpotential, $\eta$ ）**（通常以達到基準電流密度 $10\ \mathrm{mA\ cm^{-2}}$ 所需之 $\eta_{10}$ 作為催化活性指標，數值愈低代表催化性能愈優異）。

相較於昂貴且儲量稀缺的貴金屬氧化物（ $\mathrm{IrO_2}$ 、 $\mathrm{RuO_2}$ ），**高熵層狀雙氫氧化物（High-Entropy LDHs）**透過將五種非貴金屬過渡元素（Fe、Co、Cr、Mn、Cu）整合至同一水滑石晶格中，藉由高構型熵穩定單相結構、產生豐富氧空位與多價態電子協同效應，展現極佳的無貴金屬 OER 潛力。然而，若以摩爾分率步長 $\Delta x = 0.05$ 探索五元組成單純形（Simplex）：

$$
\sum_{k=1}^{5} x_k = 1, \quad x_k \in \{0.00,\ 0.05,\ 0.10,\ \ldots,\ 1.00\}
$$

依重複組合公式，所有合法組成總數為：

$$
N_{\mathrm{total}} = \binom{20 + 5 - 1}{5 - 1} = \binom{24}{4} = \frac{24 \times 23 \times 22 \times 21}{4 \times 3 \times 2 \times 1} = 10{,}626
$$

傳統「一次合成測試一組」的試錯法無法在合理時間與成本內遍歷 10,626 種配方。本論文提出以 **70 組實驗資料 + XGBoost 整合學習框架**，精準定位低過電位組成谷地，將實驗工作量大幅縮減 **99.3%**。

---

## 0. 環境設定

### 程式碼說明

本節建立兼具 Google Colab 雲端與本地（Local）執行相容性的工作目錄架構，自動建立結果輸出資料夾 `outputs/paper1_FeCoCrMnCu_ML_OER/` 及子目錄 `figs/` 與 `models/`。

### 執行輸出

```text
✓ 偵測到 Local 環境

✓ Notebook 工作目錄: d:\MyGit\ChemE-3590\Part_3\Unit13\paper1
✓ 結果輸出目錄:       d:\MyGit\ChemE-3590\Part_3\Unit13\paper1\outputs\paper1_FeCoCrMnCu_ML_OER
✓ 圖檔輸出目錄:       d:\MyGit\ChemE-3590\Part_3\Unit13\paper1\outputs\paper1_FeCoCrMnCu_ML_OER\figs
✓ 模型輸出目錄:       d:\MyGit\ChemE-3590\Part_3\Unit13\paper1\outputs\paper1_FeCoCrMnCu_ML_OER\models
```

### 架構重點

- **`UNIT_OUTPUT_DIR`**：統一指定為 `'paper1_FeCoCrMnCu_ML_OER'`，將圖表（`figs/`）、序列化模型（`models/`）與評估摘要 CSV 集中管理。
- **跨平台路徑安全**：全面採用 `pathlib.Path` 處理檔案路徑，並使用 `mkdir(parents=True, exist_ok=True)` 確保重複執行不報錯。
- **Colab 自動掛載**：在 Colab 環境下會自動掛載 Google Drive，並將符號連結指向 `/content/ChemE-3590/Part_3/Unit13/paper1`。

---

## 1. 載入套件

### 執行輸出

```text
✓ 所有套件載入完成
  numpy       版本: 1.26.4
  scipy       版本: 1.15.2
  pandas      版本: 2.3.3
  matplotlib  版本: 3.10.8
  scikit-learn 版本: 1.7.2
  xgboost     版本: 1.7.6
  shap        版本: 0.48.0
```

### 核心套件用途

| 套件／模組 | 核心功能 |
|------------|----------|
| `xgboost` | 梯度提升決策樹回歸模型（`XGBRegressor`） |
| `shap` | 基於 Shapley 值的樹模型可解釋性分析（`TreeExplainer`） |
| `sklearn.pipeline.Pipeline` | 封裝前處理、特徵篩選與模型訓練，杜絕資料洩漏（Data Leakage） |
| `sklearn.preprocessing.PowerTransformer` | Yeo-Johnson 冪次轉換，校正偏態並穩定數值分佈 |
| `sklearn.feature_selection.SelectKBest` | 結合 `f_regression` F 統計量篩選最具線性關聯之 Top $K$ 特徵 |
| `sklearn.model_selection.KFold` | 5 折交叉驗證（`cross_val_predict`）評估小樣本泛化能力 |
| `scipy.stats.norm` | 最大概似常態分佈擬合（用於直方圖密度疊加） |
| `joblib` | 序列化儲存與載入訓練完成的 `Pipeline` 模型 |

- **可重現性控制**：全域固定隨機種子 `RANDOM_STATE = 42`，且繪圖參數開啟 `'axes.unicode_minus': False` 與 120 DPI，所有圖表標籤嚴格採用英文以確保跨作業系統字型相容。

---

## 2. 實驗數據集（Table S1）

### 程式碼說明

本節載入原論文 Supporting Information Table S1 所收錄之 70 組 FeCoCrMnCu HE-LDHs 實驗組成與對應之 OER 過電位（於 $10\ \mathrm{mA\ cm^{-2}}$ 下量測），執行摩爾分率總和守恆驗證（ $\sum x_k = 1.0000$ ），並檢視基本描述統計量。該內嵌資料經檢驗與同目錄下之 `dataset_with_selected_25_features.xlsx` 完全一致（零差異）。

### 執行輸出

```text
✓ 數據集形狀: (70, 6)
✓ 摩爾分率總和檢查 - Min: 1.0000, Max: 1.0000
✓ 過電位範圍: 286.0 ~ 408.0 mV (跨度 122.0 mV)
✓ 過電位均值: 349.22 mV，樣本標準差: 29.03 mV，母體標準差: 28.82 mV，偏態係數: -0.243
✓ 最低過電位樣本 (#38): Fe=0.30, Co=0.20, Cr=0.40, Mn=0.00, Cu=0.10 -> 286.0 mV
✓ 最高過電位樣本 (#15): Fe=1.00, Co=0.00, Cr=0.00, Mn=0.00, Cu=0.00 -> 408.0 mV

各元素摩爾分率統計 (70 樣本)：
  Co: min=0.00, max=1.00, mean=0.205, 0 含量=21 個, <=0.20=46 個
  Cr: min=0.00, max=1.00, mean=0.199, 0 含量=17 個, <=0.20=48 個
  Cu: min=0.00, max=1.00, mean=0.197, 0 含量=23 個, <=0.20=46 個
  Fe: min=0.00, max=1.00, mean=0.186, 0 含量=24 個, <=0.20=49 個
  Mn: min=0.00, max=1.00, mean=0.213, 0 含量=22 個, <=0.20=46 個
```

**前 5 筆數據（`df.head(5)`）**：

| 索引 | Fe | Co | Cr | Mn | Cu | Overpotential (mV) |
|------|----|----|----|----|----|--------------------|
| 0 | 0.1 | 0.1 | 0.6 | 0.1 | 0.1 | 301.0 |
| 1 | 0.5 | 0.5 | 0.0 | 0.0 | 0.0 | 365.0 |
| 2 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 370.0 |
| 3 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 379.0 |
| 4 | 0.2 | 0.0 | 0.5 | 0.1 | 0.2 | 311.0 |

### 數據集物理與統計特性

- **完整涵蓋純金屬至五元體系**：70 組實驗包含 5 種單一元素基準（純 Fe 為 408 mV、純 Cu 為 396 mV、純 Mn 為 379 mV、純 Co 為 370 mV、純 Cr 為 364 mV），以及二元、三元、四元與五元多元複合配方，使每一元素的覆蓋範圍皆橫跨 $[0.00,\ 1.00]$ 。
- **極端活性差距顯著**：初始實驗集中表現最佳者為樣本 #38（ $\mathrm{Fe_{0.30}Co_{0.20}Cr_{0.40}Mn_{0.00}Cu_{0.10}}$ ， $\eta = 286.0\ \mathrm{mV}$ ），最差者為樣本 #15（純 Fe， $\eta = 408.0\ \mathrm{mV}$ ），跨度高達 **122.0 mV**，證實元素組成對 OER 活性具備高度敏感性。
- **標準差與偏態註記**：70 筆樣本之無偏樣本標準差為 $s = 29.03\ \mathrm{mV}$ （ `ddof=1` ），而 `scipy.stats.norm.fit` 採最大概似估計（ `ddof=0` ）得到母體標準差 $\sigma = 28.82\ \mathrm{mV}$ 。樣本偏態係數為 $\mathrm{skew} = -0.243$ ，整體近似對稱並略偏向高過電位主體區間（340–380 mV 樣本密集，低於 300 mV 之高活性樣本稀少）。

---

## 3. 資料探索分析（EDA）

### Figure S1：五種元素摩爾分率分佈直方圖

![Figure S1: Histogram of Elemental Distribution](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS1_element_distribution.png)

**圖形與統計解讀**：五個子圖依字母序展示 Co、Cr、Cu、Fe、Mn 在 70 種實驗配方中的摩爾分率分佈。

| 元素 | 均值 | 0 含量樣本數 | $\le 0.20$ 樣本數（佔比） | 分佈特徵與設計意義 |
|------|------|-------------|--------------------------|-------------------|
| **Co** | 0.205 | 21 | 46（65.7%） | 高度右偏；廣泛探索低至中 Co 含量與零 Co 對照組 |
| **Cr** | 0.199 | 17 | 48（68.6%） | 0 含量最少（僅 17 組），0.10 附近峰值最明顯，反映對 Cr 之重點取樣 |
| **Cu** | 0.197 | 23 | 46（65.7%） | 強右偏且零值多，涵蓋大量不含 Cu 之四元以下配方 |
| **Fe** | 0.186 | 24 | 49（70.0%） | 零值最多（24 組），均值最低，提供對照無 Fe 時之催化基準 |
| **Mn** | 0.213 | 22 | 46（65.7%） | 均值最高，涵蓋從 0.00 至 0.80 及純 Mn 端點之寬域取樣 |

**關鍵洞見**：因摩爾分率受限於單純形守恆 $\sum_{k=1}^{5} x_k = 1$ ，五種元素均值自然落在 $0.20$ 上下，且約有三分之二的樣本單一元素摩爾分率 $\le 0.20$ 。此外，所有元素皆具大量零值（17–24 組）及明顯右偏，這正是後續必須採用 **Yeo-Johnson 轉換**（而非無法處理零值的 Box-Cox 或無法修正偏態的 Z-score）的核心原因。

---

### Figure S3：過電位分佈直方圖與常態擬合

![Figure S3: Histogram of Overpotential Distribution](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS3_overpotential_distribution.png)

**數值結果**：
- 最大概似常態擬合：均值 $\mu = 349.2\ \mathrm{mV}$ ，標準差 $\sigma = 28.8\ \mathrm{mV}$ （圖例置於右上留白區，無遮擋柱體）。
- 過電位全距：286.0–408.0 mV（跨度 122.0 mV），樣本偏態係數 $\mathrm{skew} = -0.243$ 。

**分佈特性與建模啟示**：
- **高過電位區集中、低過電位區稀疏**：主要樣本集中於 335–385 mV 區間，而在 300–320 mV 存在次峰，低於 300 mV 的樣本僅有 2 個（286 mV 與 294 mV）。
- **對樹模型之意義**：足夠的目標變異（ $s = 29.03\ \mathrm{mV}$ ）為 XGBoost 提供充沛的梯度學習訊號；樹模型不依賴目標常態假設，但低過電位區域樣本稀少，意味著模型在預測超低過電位（< 280 mV）時仍需透過嚴格正則化與實驗合成加以驗證。

---

## 4. 特徵工程（多項式交互特徵展開）

### 理論動機與展開映射

單純將五種元素摩爾分率線性輸入樹樁模型（ `max_depth=1` ）無法直接表示多金屬共存時的乘積協同效應。論文透過多項式展開映射 $\Phi(X)$ 顯式構造 2 至 5 階交互項與單元素冪次項：

$$
\Phi(X) = [\mathrm{Co},\ \mathrm{Cr},\ \mathrm{Cu},\ \mathrm{Fe},\ \mathrm{Mn},\ \mathrm{Co*Cr},\ \mathrm{Co*Cu},\ \ldots,\ \mathrm{Co*Cr*Cu*Fe*Mn},\ \ldots,\ \mathrm{Mn}^5]
$$

### 執行輸出

```text
✓ 原始特徵數: 5
✓ 展開後特徵總數: 51（理論值: 5 + 26 + 20 = 51）

前 10 個特徵名稱範例：
['Co', 'Cr', 'Cu', 'Fe', 'Mn', 'Co*Cr', 'Co*Cu', 'Co*Fe', 'Co*Mn', 'Cr*Cu']
```

### 51 維特徵結構統計

| 特徵類型 | 組合數學公式 | 特徵數量 | 代表範例 | 物理化學意義 |
|----------|-------------|---------|---------|-------------|
| 一階原始特徵 | $C_5^1 = 5$ | 5 | `Co`, `Cr`, `Fe` | 單一元素摩爾分率主效應 |
| 二階交互項 | $C_5^2 = 10$ | 10 | `Co*Cr`, `Co*Fe`, `Cr*Fe` | 雙金屬電子轉移與能帶調節協同 |
| 三階交互項 | $C_5^3 = 10$ | 10 | `Co*Cr*Fe`, `Cr*Cu*Fe` | 三元局部配位與活性位點協同 |
| 四階交互項 | $C_5^4 = 5$ | 5 | `Cr*Cu*Fe*Mn`, `Co*Cr*Fe*Mn` | 四元高熵晶格應力與多價態交互 |
| 五階全交互項 | $C_5^5 = 1$ | 1 | `Co*Cr*Cu*Fe*Mn` | 五元完整高熵效應（任一元素為 0 即歸零） |
| 單元素冪次項（2–5 次方） | $5 \times 4 = 20$ | 20 | `Cr^2`, `Cu^2`, `Cu^3` | 單元素含量過高時之飽和或毒化非線性效應 |
| **總計** | $5 + 26 + 20$ | **51** | — | 後續交由 `SelectKBest` 篩選至 $K = 25$ 維 |

> **命名一致性原則**：所有交互特徵先依字母排序（ `Co, Cr, Cu, Fe, Mn` ）再以 `*` 連接，確保不會產生 `Fe*Co` 與 `Co*Fe` 重複欄位。

---

## 5. Pearson 相關性分析（Figure 3）

### 數學定義

Pearson 線性相關係數衡量特徵 $x$ 與目標過電位 $y$ 的共變程度：

$$
r = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
$$

其中 $r \in [-1,\ 1]$ ；在 OER 催化劑設計中，**負相關（ $r < 0$ ）代表該特徵數值愈大、過電位愈低（催化活性愈佳）**。

### 執行輸出

```text
Top 9 features by absolute correlation with Overpotential:
   1. Co*Cr*Fe                        r = -0.5412
   2. Cr*Cu*Fe                        r = -0.4932
   3. Cr*Fe*Mn                        r = -0.4906
   4. Cr*Fe                           r = -0.4702
   5. Cr*Cu*Fe*Mn                     r = -0.4052
   6. Co*Cr*Cu*Fe                     r = -0.3888
   7. Cu^2                            r = +0.3129
   8. Cu*Fe*Mn                        r = -0.3119
   9. Co*Cr*Fe*Mn                     r = -0.2821
```

### Figure 3：Pearson 相關係數下三角熱圖

![Figure 3: Pearson Correlation Heatmap](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure3_pearson_correlation.png)

### 機理與統計解讀

1. **三元協同 `Co*Cr*Fe` 相關性最強（ $r = -0.5412$ ）**：
   - 在全部 51 個特徵中，單獨元素與過電位的線性相關度皆不如多元乘積項，證明高熵 OER 活性高度仰賴多金屬協同。
   - 結合論文 XPS 分析（Figure 11）：高自旋 $\mathrm{Fe^{3+}}$ 提供核心催化位點， $\mathrm{Cr^{2+}/Cr^{3+}}$ 調控鄰近金屬電子結構與促進 $\mathrm{OH^-}$ 吸附， $\mathrm{Co^{2+}/Co^{3+}}$ 混合價態則加速界面電荷轉移。
2. **Cr 與 Fe 構成降電位核心骨幹**：
   - 前 6 名強負相關特徵（ $r = -0.39$ 至 $-0.54$ ）**全部同時包含 `Cr` 與 `Fe`**，突顯 Cr-Fe 協同對形成高比例氧空位（論文 XPS 顯示氧空位 $\mathrm{O_V}$ 高達 72%，誘導晶格氧機制 LOM）的關鍵角色。
3. **高銅含量呈現正相關抑制（ `Cu^2` ， $r = +0.3129$ ）**：
   - 過量 Cu 傾向拉高過電位（降低活性），但適量 Cu 參與多元交互時（如 `Cr*Cu*Fe` ， $r = -0.4932$ ）仍可協助穩定含氧中間體，顯示 Cu 存在顯著的非線性最適視窗。
4. **特徵間高度多重共線性**：
   - 熱圖中可見 `Cu*Fe*Mn` 與 `Cr*Cu*Fe*Mn` （ $r = 0.66$ ）、 `Cr*Fe*Mn` 與 `Cr*Cu*Fe*Mn` （ $r = 0.65$ ）、 `Co*Cr*Fe` 與 `Co*Cr*Cu*Fe` （ $r = 0.60$ ）存在中高度共線性，因此後續 Pipeline 必須搭配特徵過濾（ `SelectKBest` ）與 L1/L2 正則化以維持泛化穩定性。

---

## 6. 訓練/測試集分割與 XGBoost Pipeline 訓練

### Pipeline 理論基礎與防洩漏設計

為避免資料洩漏（Data Leakage），所有特徵縮放與篩選參數均僅在訓練集（56 筆）上 `fit`，再套用至測試集（14 筆）：

```text
輸入 51 維多項式特徵
    ↓
1. PowerTransformer (Yeo-Johnson)  → 針對含零值之右偏特徵進行非線性冪次轉換並標準化
    ↓
2. SelectKBest (f_regression, k=25) → 計算單變量 F 統計量，保留最具統計顯著性之前 25 維特徵
    ↓
3. XGBRegressor (max_depth=1, 1300 trees) → 強正則化加性決策樹樁集成，預測過電位 (mV)
```

1. **Yeo-Johnson 轉換**：對任意實數（含 $x = 0$ ）藉由最大概似估計 $\lambda$ 修正偏態：

$$
\psi(x,\lambda) =
\begin{cases}
\dfrac{(x+1)^\lambda - 1}{\lambda}, & \lambda \neq 0,\ x \ge 0 \\
\ln(x+1), & \lambda = 0,\ x \ge 0
\end{cases}
$$

2. **單變量 F 檢定（ `f_regression` ）**：依各特徵與過電位的線性相關係數 $r_j$ 排序：

$$
F_j = \frac{r_j^2}{1 - r_j^2} \cdot (n - 2)
$$

3. **XGBoost 正則化目標函數**：透過 `max_depth=1` （每棵樹僅 1 次分裂，即 Decision Stump）、 `subsample=0.2` 、 `colsample_bytree=0.3` 搭配 L1（ $\alpha = 0.14$ ）與 L2（ $\lambda = 0.8$ ）權重懲罰，嚴格壓抑 56 筆小樣本下的過擬合風險：

$$
\mathcal{L}^{(t)} = \sum_{i=1}^{n} \left(y_i - \hat{y}_i^{(t)}\right)^2 + \sum_{k=1}^{t} \left( \gamma T_k + \alpha \sum_{j=1}^{T_k} |w_{kj}| + \frac{1}{2}\lambda \sum_{j=1}^{T_k} w_{kj}^2 \right)
$$

### 論文網格搜尋最佳超參數

| 超參數 | 設定值 | 防過擬合／調控機制 |
|--------|--------|-------------------|
| `SelectKBest (K)` | `25` | 由 51 維精簡至 25 維高相關特徵 |
| `n_estimators` | `1300` | 大量弱樹樁逐步累積精細非線性邊界 |
| `learning_rate` | `0.2` | 搭配極低樣本/特徵抽樣率加速收斂 |
| `max_depth` | `1` | 限制為決策樹樁（高階交互已於特徵工程顯式構造） |
| `min_child_weight` | `5` | 葉節點最小樣本權重和門檻，防止擬合單一雜訊點 |
| `subsample` | `0.2` | 每棵樹僅隨機抽取 20% 訓練樣本（約 11 筆），類似隨機梯度提升 |
| `colsample_bytree` | `0.3` | 每棵樹僅隨機取 30% 特徵（約 7–8 個），打散多重共線性 |
| `reg_alpha` / `reg_lambda` | `0.14` / `0.8` | L1 稀疏化 + L2 權重平滑正則化 |

### 執行輸出

```text
✓ 訓練集大小: 56 樣本
✓ 測試集大小: 14 樣本

✓ Pipeline 訓練完成
✓ 已保存分割模型至: xgb_pipeline_split.joblib

────────────────────────────────────────
Metric                    Train       Test
────────────────────────────────────────
R²                       0.9466     0.8588
RMSE (mV)                  6.87       9.34
────────────────────────────────────────

論文目標 → Train R²: 0.967, Test R²: 0.84, Test RMSE: 9.95 mV

✓ SelectKBest 選出 25 個特徵：
['Cr', 'Fe', 'Co*Cr', 'Co*Fe', 'Cr*Fe', 'Cu*Fe', 'Fe*Mn', 'Co*Cr*Cu', 'Co*Cr*Fe',
 'Co*Cu*Fe', 'Co*Fe*Mn', 'Cr*Cu*Fe', 'Cr*Fe*Mn', 'Cu*Fe*Mn', 'Co*Cr*Cu*Fe',
 'Co*Cr*Fe*Mn', 'Co*Cu*Fe*Mn', 'Cr*Cu*Fe*Mn', 'Co*Cr*Cu*Fe*Mn',
 'Cr^2', 'Cr^3', 'Cu^2', 'Cu^3', 'Cu^4', 'Cu^5']
```

### 模型性能對照與特徵篩選觀察

| 指標 | 本次復現結果 | 原論文報告結果 | 比較解讀 |
|------|-------------|---------------|----------|
| Train $R^2$ | `0.9466` | `0.967` | 訓練擬合略保守，有利減少小樣本記憶化 |
| Train RMSE | `6.87 mV` | `5.41 mV` | 平均訓練誤差低於 7 mV |
| Test $R^2$ | **`0.8588`** | **`0.84`** | 泛化解釋力與論文一致且略佳 |
| Test RMSE | **`9.34 mV`** | **`9.95 mV`** | 未見樣本預測誤差低於 10 mV |

- **入選 25 維特徵結構**：除 `Cu^2` – `Cu^5` 四項高次冪外，其餘 21 個特徵全數包含 `Cr` 或 `Fe`（或兩者共存）； `Co` 與 `Mn` 的一階項未單獨入選，而是完全透過二元至五元交互項發揮影響力，印證兩者屬於「協同調控型」元素。
- **與論文細微差異來源**：70 筆樣本之 80/20 劃分（僅 14 筆測試點）對隨機種子高度敏感，加上 XGBoost 套件版本差異，能穩定重現 Test $R^2 \approx 0.86$ 、 RMSE $\approx 9.34\ \mathrm{mV}$ 已高度驗證論文方法之可重現性。

---

## 7. 特徵重要性（Figure 4）與預測散點圖（Figure 5）

### Figure 4：XGBoost 特徵重要性長條圖（Gain Metric）

![Figure 4: Feature Importance (Gain)](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure4_feature_importance.png)

**Gain 定義與歸一化規範**：Gain 衡量某特徵在所有 1,300 棵樹樁中被選為分裂節點時，對目標均方誤差（MSE）降低的平均增益貢獻。本實作將各特徵 Gain 除以**全部 25 個活躍入選特徵的總 Gain**（總和 100%，與 `model_xgb.feature_importances_` 定義完全一致），再繪製前 15 名（合計佔總 Gain 之 **70.6%**）。

**執行輸出與 Top 15 特徵 Gain 統計表**：

```text
Top 15 Features by Normalized Gain (out of 25 active features, Top 15 sum = 70.6%):
   1. Co*Cr*Cu*Fe*Mn      Gain =  393.51  (7.79%)
   2. Co*Cr*Fe            Gain =  326.90  (6.47%)
   3. Cr*Cu*Fe*Mn         Gain =  274.87  (5.44%)
   4. Cr*Fe               Gain =  268.64  (5.32%)
   5. Co*Cr*Fe*Mn         Gain =  252.67  (5.00%)
   6. Co*Fe               Gain =  243.26  (4.81%)
   7. Cr*Cu*Fe            Gain =  228.08  (4.51%)
   8. Cr^2                Gain =  223.14  (4.42%)
   9. Co*Cr               Gain =  203.45  (4.03%)
  10. Co*Cu*Fe*Mn         Gain =  201.25  (3.98%)
  11. Co*Cu*Fe            Gain =  197.03  (3.90%)
  12. Cr                  Gain =  193.39  (3.83%)
  13. Cu*Fe*Mn            Gain =  190.08  (3.76%)
  14. Fe*Mn               Gain =  187.02  (3.70%)
  15. Co*Fe*Mn            Gain =  184.13  (3.64%)
```

| 排名 | 特徵 | 原始平均 Gain | 相對重要性（佔全 25 特徵 %） | 特徵階數類別 |
|------|------|--------------|----------------------------|-------------|
| 1 | `Co*Cr*Cu*Fe*Mn` | 393.51 | **7.79%** | 五元全交互項 |
| 2 | `Co*Cr*Fe` | 326.90 | **6.47%** | 三元交互項 |
| 3 | `Cr*Cu*Fe*Mn` | 274.87 | **5.44%** | 四元交互項 |
| 4 | `Cr*Fe` | 268.64 | **5.32%** | 二元交互項 |
| 5 | `Co*Cr*Fe*Mn` | 252.67 | **5.00%** | 四元交互項 |
| 6 | `Co*Fe` | 243.26 | **4.81%** | 二元交互項 |
| 7 | `Cr*Cu*Fe` | 228.08 | **4.51%** | 三元交互項 |
| 8 | `Cr^2` | 223.14 | **4.42%** | 冪次項 |
| 9 | `Co*Cr` | 203.45 | **4.03%** | 二元交互項 |
| 10 | `Co*Cu*Fe*Mn` | 201.25 | **3.98%** | 四元交互項 |
| 11 | `Co*Cu*Fe` | 197.03 | **3.90%** | 三元交互項 |
| 12 | `Cr` | 193.39 | **3.83%** | 一階原始特徵 |
| 13 | `Cu*Fe*Mn` | 190.08 | **3.76%** | 三元交互項 |
| 14 | `Fe*Mn` | 187.02 | **3.70%** | 二元交互項 |
| 15 | `Co*Fe*Mn` | 184.13 | **3.64%** | 三元交互項 |

**關鍵解讀**：
1. **高階多元交互項主導單次分裂增益**：排名前 7 的特徵全數為多元交互項，其中五元全交互項 `Co*Cr*Cu*Fe*Mn`（7.79%）與三元項 `Co*Cr*Fe`（6.47%）分居冠亞軍，反映在樹樁分裂時，高熵多元素共存特徵能一次性切分出顯著的過電位差距。
2. **Cr 與 Fe 廣泛滲透於高增益節點**：前 10 名特徵中有 8 個包含 `Cr` 、9 個包含 `Fe` ；單元素 `Cr` 與二次項 `Cr^2` 亦名列前 12，與原論文（單項 `Cr` 居首、其次為 `Co*Cr*Cu` 與 `Co*Fe`）共同指向 Cr-Fe-Co 為核心催化骨幹。
3. **與原論文排名差異的原因**：在高度共線的特徵群中（例如 `Cr` 、 `Cr^2` 、 `Cr*Fe` 、 `Co*Cr*Fe` ），由於 `colsample_bytree=0.3` 隨機抽樣特徵且不同隨機種子造成資料切割略異，各共線特徵之間會分攤 Gain 權重，但核心主導元素群保持高度一致。

---

### Figure 5：預測值 vs 實際值散點圖（Parity Plot）

![Figure 5: Predicted vs Actual Overpotential](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure5_predicted_vs_actual.png)

**圖形與評估解讀**：
- **藍色圓點（訓練集， $n = 56$ ）**：緊密分佈於 1:1 理想對角線（ $y = x$ ）兩側， $R^2 = 0.947$ 、 $\mathrm{RMSE} = 6.87\ \mathrm{mV}$ ，表示模型已充分擷取組成與過電位間的非線性關係。
- **紅色菱形（測試集， $n = 14$ ）**：橫跨 301–378 mV 區間， $R^2 = 0.859$ 、 $\mathrm{RMSE} = 9.34\ \mathrm{mV}$ ，絕大多數測試點落於對角線 $\pm 15\ \mathrm{mV}$ 帶狀區域內，無系統性高估或低估傾角。
- **極端端點觀察**：右上角實際值 408 mV（純 Fe）預測約 389 mV、左下角實際值 286 mV 預測約 301 mV，呈現樹模型在資料邊界處常見的「向均值微幅收斂（Regression to the Mean）」特性，這也是小樣本邊界預測誤差的主要來源。

---

## 8. 5-Fold 交叉驗證與模型診斷（Figure S4、S5、S6）

### 評估指標定義

$$
\mathrm{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^{m}\left(\hat{\eta}_i - \eta_i\right)^2}, \qquad
R^2 = 1 - \frac{\sum_{i=1}^{m}\left(\hat{\eta}_i - \eta_i\right)^2}{\sum_{i=1}^{m}\left(\bar{\eta} - \eta_i\right)^2}
$$

其中 $\eta_i$ 為實測過電位， $\hat{\eta}_i$ 為模型預測值， $\bar{\eta}$ 為樣本均值， $m$ 為評估樣本數。

### 執行輸出

```text
5-Fold CV on Training Set:
  R²   = 0.7566   （論文: 0.83）
  RMSE = 14.67 mV  （論文: 10.77 mV）

箱型圖五數摘要（mV）：
          Group    Min    Q25  Median    Q75    Max
   Train Actual 286.00 332.75  351.00 369.25 408.00
Train Predicted 295.89 330.90  347.04 377.32 394.66
    Test Actual 301.00 332.00  360.50 367.50 378.00
 Test Predicted 296.31 339.66  356.28 364.81 375.45
```

### 交叉驗證與 Hold-out 對照分析

| 評估方式 | 實測 $R^2$ | 實測 RMSE | 論文 $R^2$ | 論文 RMSE | 工程解讀 |
|----------|-----------|----------|-----------|----------|----------|
| 訓練集（Train, 56 筆） | `0.9466` | `6.87 mV` | `0.967` | `5.41 mV` | 訓練擬合精良且保留適當正則餘裕 |
| 測試集（Hold-out, 14 筆） | **`0.8588`** | **`9.34 mV`** | **`0.84`** | **`9.95 mV`** | 獨立保留集泛化表現略優於論文基準 |
| **5-Fold CV（訓練集內）** | **`0.7566`** | **`14.67 mV`** | **`0.83`** | **`10.77 mV`** | 小樣本交叉驗證下更保守之泛化下界 |

**為何 5-Fold CV RMSE（14.67 mV）高於 Hold-out Test RMSE（9.34 mV）？**
1. **每折可用訓練樣本驟減**：對 56 筆訓練集執行 5 折交叉驗證時，每折僅用約 44–45 筆樣本同時擬合 `PowerTransformer` 、 `SelectKBest` 與 XGBoost（搭配 `subsample=0.2` 每棵樹僅抽約 9 筆），模型學習資訊量顯著減少。
2. **無洩漏管線嚴格評估**：本實作直接將完整 `Pipeline` 傳入 `cross_val_predict` ，確保每折特徵選擇與標準化皆完全隔離驗證折，避免任何資訊洩漏所造成的樂觀估計。
3. **小樣本折間變異**：極端端點樣本（例如純 Fe = 408 mV 或最低過電位 286 mV）落入驗證折時容易拉高該折平方誤差，提醒工程師在小數據材料建模中須同時參考 CV 與獨立合成驗證。

---

### Figure S4：殘差圖（Residual Plot）

![Figure S4: Residual Plot](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS4_residual_plot.png)

**診斷解讀**：
- **零均值隨機散佈**：殘差（ $\eta_{\mathrm{actual}} - \eta_{\mathrm{pred}}$ ）均勻分佈於 $y = 0$ 虛線上下，未呈現明顯曲線趨勢，確認多項式交互特徵已有效捕捉非線性結構。
- **無明顯異方差性（Homoscedasticity）**：橫跨 295–395 mV 預測區間，殘差帶寬維持穩定，大多數點集中於 $\pm 12\ \mathrm{mV}$ 之內。
- **最大離群殘差檢視**：訓練集最大正殘差約 $+19\ \mathrm{mV}$ （對應高過電位純 Fe 端點），測試集最大負殘差約 $-19\ \mathrm{mV}$ ，皆屬小樣本高維組成邊界點之合理誤差。

---

### Figure S5：預測誤差分佈圖

![Figure S5: Error Distribution](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS5_error_distribution.png)

**診斷解讀**：
- **全體殘差常態擬合**： $\mu = -0.39\ \mathrm{mV}$ ， $\sigma = 7.42\ \mathrm{mV}$ 。均值極度逼近零（偏差 < 0.4 mV），證實模型無系統性高估或低估傾角。
- **訓練與測試誤差型態對照**：訓練集誤差緊密聚集於零點附近（多數落在 $-10$ 至 $+10\ \mathrm{mV}$ ），符合 Train RMSE = 6.87 mV；測試集因樣本數僅 14 筆，直方圖在 $-19\ \mathrm{mV}$ 與 $+13\ \mathrm{mV}$ 處呈現離散尾部，整體仍與黑色常態曲線包絡相容。

---

### Figure S6：預測值 vs 實際值箱型圖

![Figure S6: Box Plot](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS6_box_plot.png)

**四組五數摘要精確對照（單位：mV）**：

| 統計量 | Train Actual | Train Predicted | Test Actual | Test Predicted |
|--------|-------------|-----------------|-------------|----------------|
| **Min** | 286.00 | 295.89 | 301.00 | 296.31 |
| **Q25（25%）** | 332.75 | 330.90 | 332.00 | 339.66 |
| **Median（中位數）** | **351.00** | **347.04** | **360.50** | **356.28** |
| **Q75（75%）** | 369.25 | 377.32 | 367.50 | 364.81 |
| **Max** | 408.00 | 394.66 | 378.00 | 375.45 |

**診斷解讀**：
- **中心趨勢高度吻合**：訓練集中位數差異僅 3.96 mV（351.00 vs 347.04 mV），測試集中位數差異僅 4.22 mV（360.50 vs 356.28 mV），確認模型對兩個資料集皆能準確掌握中心水準。
- **邊界收縮與測試離群點**：訓練集預測上下鬚線（295.89–394.66 mV）較實際值（286.00–408.00 mV）略微內縮，體現正則化樹樁模型的平滑效應；測試集預測箱體（IQR：339.66–364.81 mV）略緊於實際箱體（332.00–367.50 mV），且下方出現 1 個單獨低值點（296.31 mV，對應測試集中實際最低的 301.00 mV 樣本，預測誤差僅 $-4.69\ \mathrm{mV}$ ），整體分佈一致性優良。

---

## 9. SHAP 可解釋性分析（Figure 6 & Figure S7）

### Gain vs SHAP 雙重視角比較

| 比較維度 | XGBoost Gain 指標 | SHAP（Shapley Additive exPlanations） |
|----------|------------------|--------------------------------------|
| **數學基礎** | 決策樹分裂節點之平均損失降幅 | 合作博弈論 Shapley 值（滿足局部準確性與一致性公理） |
| **解釋層面** | 模型訓練結構層面（每次分裂切分能力） | 模型預測輸出層面（每個特徵對單筆預測的實際 mV 邊際貢獻） |
| **方向性資訊** | 僅有正值大小，無法判斷升高或降低過電位 | 同時提供正負方向（ $\mathrm{SHAP} < 0$ 降低過電位、 $\mathrm{SHAP} > 0$ 升高過電位） |

Shapley 邊際貢獻公式如下：

$$
\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!} \left[ f_{S \cup \{j\}}(x_{S \cup \{j\}}) - f_S(x_S) \right]
$$

其中 $F$ 為入選之 25 維特徵集合， $f_S$ 為僅使用子集合 $S$ 特徵之模型期望輸出，且所有特徵之 $\phi_j$ 與基準期望值 $\phi_0$ 相加嚴格等於該樣本預測過電位 $\hat{\eta}(x) = \phi_0 + \sum_{j=1}^{25}\phi_j$ 。

### 執行輸出

```text
✓ SHAP 計算完成，shap_values shape: (56, 25)

Top 15 Features by Mean |SHAP|:
           Feature  Mean |SHAP| (mV)
1            Co*Fe         10.485013
2            Cu*Fe         10.231790
3            Fe*Mn          7.860054
4            Cr*Fe          5.193962
5             Cu^2          4.809330
6               Fe          4.534464
7             Cu^3          3.897433
8            Co*Cr          3.820053
9      Cr*Cu*Fe*Mn          3.443310
10            Cu^4          3.391199
11     Co*Cr*Fe*Mn          3.369434
12  Co*Cr*Cu*Fe*Mn          2.644997
13        Cr*Cu*Fe          2.582144
14            Cu^5          2.348752
15            Cr^3          2.282597
```

---

### Figure 6：SHAP 蜂群圖（Top 20 特徵）

![Figure 6: SHAP Beeswarm Plot](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure6_SHAP_beeswarm.png)

#### 蜂群圖判讀指南

- **縱軸（Y 軸）**：依 $\mathrm{mean(|SHAP|)}$ 由上而下排序前 20 名特徵，愈上方對預測輸出之平均影響幅度愈大。
- **橫軸（X 軸）**：單一樣本的 SHAP 邊際貢獻（單位：mV）：
  - $\mathrm{SHAP} < 0$ （左側）：該特徵將此樣本之預測過電位**往下拉低（促進 OER 催化）**。
  - $\mathrm{SHAP} > 0$ （右側）：該特徵將此樣本之預測過電位**往上推升（抑制 OER 催化）**。
  - $\mathrm{SHAP} = 0$ （中央灰線）：對預測值幾乎無淨貢獻。
- **點顏色編碼**：洋紅／紅色代表該樣本的該特徵值**高**；淺藍／藍色代表該特徵值**低**（多數交互項低值即為 0）。每條水平散佈帶包含全部 56 個訓練樣本，相近數值自動垂直堆疊（jitter）呈現樣本密度。

```text
特徵 Co*Fe 讀圖示意（X 軸 SHAP 值，單位 mV）：
←   -20 mV    -10 mV     0 mV    +10 mV   →
高 Co*Fe 樣本（紅／紫點）：集中於左側負區間（約 -8 至 -20 mV，顯著降低過電位）
低 Co*Fe 樣本（藍點，含 0 值）：集中於右側正區間（約 +9 mV，缺少 Co-Fe 協同導致過電位升高）
```

#### 核心特徵逐一物理解讀

1. **`Co*Fe`（第 1 名， $\mathrm{mean(|SHAP|)} = 10.49\ \mathrm{mV}$ ）**：
   - 顏色分離清晰：中高 `Co*Fe` 值（紅／紫點）落於左側負區間（ $-8$ 至 $-20\ \mathrm{mV}$ ），而低／零 `Co*Fe` 樣本（藍點）集中於右側約 $+9\ \mathrm{mV}$ 。
   - **電化學機理**： $\mathrm{Co^{2+}/Co^{3+}}$ 混合價態與高自旋 $\mathrm{Fe^{3+}}$ 之間的快速電荷轉移協同，是壓低整體過電位的頭號預測驅動力，與論文 SHAP 排名第 1 完全一致。
2. **`Cu*Fe`（第 2 名， $\mathrm{mean(|SHAP|)} = 10.23\ \mathrm{mV}$ ）與 `Fe*Mn`（第 3 名， $7.86\ \mathrm{mV}$ ）及 `Cr*Fe`（第 4 名， $5.19\ \mathrm{mV}$ ）**：
   - 前 4 名**全數是以 `Fe` 為核心的二元交互項**，且皆呈現「高交互值 → 負 SHAP（降過電位）、低交互值 → 正 SHAP（升過電位）」的一貫模式。
   - **電化學機理**：單純 `Fe` 活性極差（純 Fe 過電位高達 408 mV），但當 `Fe` 與 Co、Cu、Mn、Cr 形成二元至多元配位時，鄰近過渡金屬（如 $\mathrm{Mn^{2+}/Mn^{3+}}$ 、 $\mathrm{Cr^{2+}/Cr^{3+}}$ 、 $\mathrm{Cu^{2+}}$ ）可顯著調控 $\mathrm{Fe^{3+}}$ 活性位點的電子密度與含氧中間體（ $\mathrm{^*O}$ 、 $\mathrm{^*OOH}$ ）吸附自由能。
3. **`Cu^2`（第 5 名， $4.81\ \mathrm{mV}$ ）與高次冪項（ `Cu^3` 、 `Cu^4` 、 `Cu^5` ）**：
   - 觀察 `Cu^2` 顏色方向**與二元交互項完全相反**：低 `Cu^2`（藍點）位於左側負區間（約 $-7\ \mathrm{mV}$ ），而高 `Cu^2`（紅點）落於右側正區間（約 $+5$ 至 $+9\ \mathrm{mV}$ ）。
   - **非線性平衡機制**：此現象結合第 2 名 `Cu*Fe` 構成精妙的「**適量促進、過量抑制**」雙重效應——模型以 `Cu*Fe` 捕捉中低 Cu 與 Fe 共存的協同增益，並以 `Cu^2` – `Cu^5` 懲罰高 Cu 含量導致活性位點稀釋或導電網路劣化的負面影響（與 Pearson 分析 `Cu^2` 呈正相關 $r = +0.31$ 相互印證）。
4. **`Fe` 一階項（第 6 名， $4.53\ \mathrm{mV}$ ）**：
   - 高 `Fe` 紅點反而落在右側（約 $+5.5\ \mathrm{mV}$ ），中等 `Fe` 紫點落在左側（約 $-6$ 至 $-8\ \mathrm{mV}$ ），低 `Fe` 藍點在 $-2\ \mathrm{mV}$ 附近，展現典型**非單調最適視窗（中等 Fe 約 0.10–0.30 最佳，純 Fe 過高反大幅拉升過電位）**。

---

### Figure S7：平均絕對 SHAP 值長條圖

![Figure S7: Mean Absolute SHAP Values](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS7_SHAP_bar.png)

**Top 12 特徵平均絕對 SHAP 值與 Gain 排名對照**：

| SHAP 排名 | 特徵 | $\mathrm{mean(|SHAP|)}$ (mV) | Gain 排名（佔比） | 類別 |
|-----------|------|------------------------------|------------------|------|
| 1 | `Co*Fe` | **10.49** | 第 6（4.81%） | 二元交互 |
| 2 | `Cu*Fe` | **10.23** | Top 15 外 | 二元交互 |
| 3 | `Fe*Mn` | **7.86** | 第 14（3.70%） | 二元交互 |
| 4 | `Cr*Fe` | **5.19** | 第 4（5.32%） | 二元交互 |
| 5 | `Cu^2` | 4.81 | Top 15 外 | 冪次項 |
| 6 | `Fe` | 4.53 | Top 15 外 | 一階特徵 |
| 7 | `Cu^3` | 3.90 | Top 15 外 | 冪次項 |
| 8 | `Co*Cr` | 3.82 | 第 9（4.03%） | 二元交互 |
| 9 | `Cr*Cu*Fe*Mn` | 3.44 | 第 3（5.44%） | 四元交互 |
| 10 | `Cu^4` | 3.39 | Top 15 外 | 冪次項 |
| 11 | `Co*Cr*Fe*Mn` | 3.37 | 第 5（5.00%） | 四元交互 |
| 12 | `Co*Cr*Cu*Fe*Mn` | **2.64** | **第 1（7.79%）** | 五元全交互 |

**為何 Gain 第 1 的五元全交互項 `Co*Cr*Cu*Fe*Mn` 在 SHAP 僅列第 12 名？**
- **數學本質差異**：Gain 是「**該特徵被選中分裂時**的平均 MSE 降幅」。當某棵樹樁以 `Co*Cr*Cu*Fe*Mn` 分裂時，能一次區分「五元全共存高活性組」與「缺元素組」，因此單次平均 Gain 高居第 1（7.79%）。
- **覆蓋樣本比例效應**：然而在 56 筆訓練樣本中，多數樣本至少有一種元素摩爾分率為 0，使得 `Co*Cr*Cu*Fe*Mn` 在絕大多數樣本中取零值；相較之下，二元項 `Co*Fe` 與 `Cu*Fe` 在更多樣本間呈現連續變化且直接調整每筆預測值超過 10 mV，因此在全局平均邊際影響力 $\mathrm{mean(|SHAP|)}$ 中穩居前二，而五元交互項位列第 12 名（2.64 mV）。這正突顯了實務上**必須同時檢視 Gain 與 SHAP** 才能全面理解模型決策機理！

---

## 10. 最佳組成搜尋（Figure S8）與 Table S2 獨立驗證

### 搜尋設計與插值域約束

完成模型診斷與驗證後，使用全部 70 筆實驗數據重新擬合 `pipeline_full`（並序列化保存為 `xgb_pipeline_full.joblib`），對所有步長 0.05、總和為 1.0 的 $C_{24}^{4} = 10{,}626$ 種五元組成進行窮舉預測，並套用單元素訓練域 min-max 約束（由於 70 組訓練資料涵蓋 5 種純元素，各元素區間均為 $[0.00,\ 1.00]$ ，故全部 10,626 組均位於單元素插值邊界內）。同時輸出前 20 名候選配方至 `top20_candidate_compositions.csv`。

### 執行輸出

```text
✓ 已保存全資料搜尋模型至: xgb_pipeline_full.joblib
Total compositions generated: 10626 (expected: 10626)
Compositions after domain constraint: 10626 (5 elements span [0.0, 1.0] in training data)
✓ 已輸出 Top 20 候選配方至: top20_candidate_compositions.csv

10,626 種候選組成預測過電位分佈統計：
  < 270 mV    :    18 ( 0.17%)
  270 ~ 300 mV:  1012 ( 9.52%)
  300 ~ 360 mV:  7541 (70.97%)
  > 360 mV    :  2055 (19.34%)
  Min=260.83, Median=333.30, Mean=335.31, Max=409.14 mV

Best composition found by full-data model:
Fe                              0.100000
Co                              0.050000
Cr                              0.600000
Mn                              0.050000
Cu                              0.200000
Predicted_Overpotential_mV    260.831116

論文實驗配方 (Fe0.15 Co0.10 Cr0.30 Mn0.30 Cu0.15) 於本模型預測值: 275.99 mV (論文實驗值: 270.0 mV，相對誤差: 2.22%)
```

### Figure S8：10,626 種可能組成的預測過電位分佈圖

![Figure S8: Distribution of Predicted Overpotential](outputs/paper1_FeCoCrMnCu_ML_OER/figs/FigureS8_predicted_distribution.png)

**全組成空間分佈精確統計**：

| 預測過電位區間 | 配方數量 | 佔比 | 研發搜尋意義 |
|---------------|---------|------|-------------|
| **< 270 mV** | **18** | **0.17%** | 極稀缺的高活性黃金谷地（千分之二機率），盲目試錯幾乎不可能命中 |
| **270–300 mV** | **1,012** | **9.52%** | 優良性能候選帶（包含論文實證配方 275.99 mV） |
| **300–360 mV** | **7,541** | **70.97%** | 主體中等活性區間（全空間中位數 333.30 mV、均值 335.31 mV） |
| **> 360 mV** | **2,055** | **19.34%** | 低活性區間（最高達 409.14 mV，多為單一或富 Fe/Cu 組成） |
| **合計** | **10,626** | **100.00%** | 完整覆蓋 0.05 步長五元單純形空間 |

### 雙基準最佳組成對照分析

本實作同時比較「全資料模型搜尋之全域最低點」與「論文合成驗證之最佳配方」：

$$
\text{本次全域搜尋最低點：}\ \mathrm{Fe_{0.10}Co_{0.05}Cr_{0.60}Mn_{0.05}Cu_{0.20}},\quad \eta_{\mathrm{pred}} = 260.83\ \mathrm{mV}
$$

$$
\text{論文實驗驗證配方：}\ \mathrm{Fe_{0.15}Co_{0.10}Cr_{0.30}Mn_{0.30}Cu_{0.15}},\quad \eta_{\mathrm{pred}} = 275.99\ \mathrm{mV}\ \text{vs.}\ \eta_{\mathrm{exp}} = 270.0\ \mathrm{mV}\ (\text{誤差}\ 2.22\%)
$$

**Top 5 候選配方與論文最佳配方對照表**（來源：`top20_candidate_compositions.csv`）：

| 候選項目 | Fe | Co | Cr | Mn | Cu | 本模型預測 $\eta$ (mV) | 備註 |
|----------|----|----|----|----|----|-----------------------|------|
| **Rank 1（全域最低）** | 0.10 | 0.05 | 0.60 | 0.05 | 0.20 | **260.83** | 高 Cr 主導低電位極值點 |
| Rank 2 | 0.10 | 0.30 | 0.40 | 0.00 | 0.20 | 262.65 | 四元高 Cr-Co 配方 |
| Rank 3 | 0.15 | 0.20 | 0.25 | 0.20 | 0.20 | 263.40 | 近等摩爾高熵五元配方 |
| Rank 4 | 0.25 | 0.10 | 0.35 | 0.20 | 0.10 | 264.33 | 富 Cr-Fe-Mn 高熵五元配方 |
| Rank 5 | 0.25 | 0.10 | 0.30 | 0.25 | 0.10 | 264.44 | 接近論文高 Cr-Mn 比例區 |
| **論文實證最佳配方** | **0.15** | **0.10** | **0.30** | **0.30** | **0.15** | **275.99** | **論文預測 261.3 mV / 實測 270.0 mV（同配方相對誤差 2.22%）** |

**關鍵洞見**：
1. **低過電位「組成谷地」的物理一致性**：雖然本次全資料模型因訓練分割與隨機子採樣差異，全域最低點落在高 Cr 配方（ `Cr=0.60` ，260.83 mV），與論文搜尋點（ `Cr=0.30, Mn=0.30` ，論文預測 261.3 mV）存在偏移，但兩者最低預測值極為接近（260.83 vs 261.3 mV），且 Top 5 中已出現多組高 Cr（0.25–0.40）+ 中等 Fe/Co/Mn/Cu 的五元均衡配方。
2. **嚴謹同配方驗證**：以本模型直接預測論文實際合成的 $\mathrm{Fe_{0.15}Co_{0.10}Cr_{0.30}Mn_{0.30}Cu_{0.15}}$ ，得到 **275.99 mV**，相較實測值 **270.0 mV** 誤差僅 **+5.99 mV（相對誤差 2.22%）**，充分證明模型在未見最佳配方的外推精度相當穩健！此外，工程實務上亦須考量高 Cr（0.60）可能引發相分離或結構不穩定，而論文選擇較均衡的五元比例（高構型熵）能經 XRD 與 ICP-OES 確認維持純單相 LDH 結構。

---

### Table S2：獨立合成驗證樣本測試

為進一步檢驗模型在訓練集之外的泛化與排序能力，代入論文 Table S2 之 3 組額外獨立實驗樣本：

| 樣品編號 | Fe | Co | Cr | Mn | Cu | 實驗過電位 (mV) | 本模型預測 (mV) | 本模型誤差 (%) | 論文模型誤差 (%) |
|----------|----|----|----|----|----|----------------|----------------|---------------|----------------|
| 1（五元等摩爾） | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | 307.07 | 280.89 | 8.52% | 3.60% |
| 2（高 Fe-Cu） | 0.50 | 0.00 | 0.10 | 0.15 | 0.25 | 345.01 | 328.46 | 4.80% | 2.97% |
| 3（富 Fe 主導） | 0.75 | 0.15 | 0.05 | 0.05 | 0.00 | 365.20 | 342.52 | 6.21% | 3.27% |

**分析與討論**：
- **單調排序 100% 正確**：本模型預測順序（280.89 < 328.46 < 342.52 mV）與實驗量測順序（307.07 < 345.01 < 365.20 mV）完全一致（Spearman 秩相關 $\rho = 1.0$ ），能可靠區分優劣配方。
- **系統性偏低幅度分析**：三組樣本預測值均較實驗值低約 16–26 mV（相對誤差 4.80%–8.52%），略高於論文模型（2.97%–3.60%），反映全資料重訓後特徵篩選邊界與 XGBoost 1.7.6 樹樁分裂門檻之版本/種子差異，但在高通量初篩情境下仍具備優異的候選排序實用性。

---

## 11. 與近年機器學習設計催化劑性能比較（Figure 7）

### Figure 7：與原論文所列 9 種近期 ML 設計 OER 電催化劑之過電位對照

![Figure 7: Literature Comparison](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure7_literature_comparison.png)

**近期 ML 設計 OER 催化劑於 $10\ \mathrm{mA\ cm^{-2}}$ 之性能比較表**（文獻 Ref. 35, 38–45 數值係自原論文 Figure 7 p. 4508 讀取之近似值，並附同研究組先前無 ML 基準 Ref. 36 作同體系對照）：

| 催化劑 | 論文引文 | 過電位 $\eta_{10}$ (mV) | 類別與特點 |
|--------|---------|------------------------|-----------|
| **`Fe0.15Co0.10Cr0.30Mn0.30Cu0.15 LDHs`（This work）** | **本研究** | **270（全圖最低）** | **ML 引導設計、純非貴金屬、一步水熱法、72 h 穩定** |
| `Cr0.05-doped Ce0.95O2` | [43] | 約 280 | 近期 ML 設計氧化鈰摻雜催化劑 |
| `MoAg2O4` | [40] | 約 284 | 近期 ML 設計尖晶石氧化物催化劑 |
| `alpha-Fe2O3/C@g-C3N4` | [41] | 約 292 | 近期 ML 設計三元複合氧化物催化劑 |
| `FeCoCrMnCu-LDHs`（Previous work, no ML） | [36] | **295** | 同研究組先前等摩爾比基準（未使用 ML 優化） |
| `FeCo-Sq MOF` | [45] | 約 310 | 近期 ML 設計雙金屬 MOF 催化劑 |
| `Pr0.1Sr0.9Co0.5Fe0.3Mn0.2O3` | [39] | 約 319 | 近期遷移學習引導鈣鈦礦氧化物 |
| `CNO/CA-PA@NF` | [35] | 約 326 | 近期 ML 設計雙金屬氧化物奈米結構 |
| `3% Zr-Doped CeO2` | [38] | 約 380 | 近期 ML 優化 Zr 摻雜氧化鈰 |
| `Ca0.8Pr0.2Co0.8Fe0.2O3-delta` | [42] | 約 390 | 近期主動學習引導四元鈣鈦礦氧化物 |
| `Cs0.4La0.6NiO3` | [44] | 約 410 | 近期多任務符號迴歸引導鈣鈦礦催化劑 |

**工程策略定位分析**：
1. **在同基準 ML 設計 OER 催化劑中居冠（270 mV）**：於統一的 $10\ \mathrm{mA\ cm^{-2}}$ 測試基準下，本研究優化之高熵 FeCoCrMnCu LDHs 表現優於原論文 Figure 7 中全部 9 種近期 ML 引導氧化物／鈣鈦礦／MOF 催化劑（約 280–410 mV）。
2. **同體系顯著躍進（降低 25 mV）**：在不改變一步水熱合成工藝、不引入貴金屬的前提下，僅透過 ML 優化五元摩爾比，即將過電位由先前等摩爾比基準（295 mV [36]）壓低至 **270 mV**（降幅 **8.5%**），且維持 72 h 鹼性穩定性與 $\mathrm{TOF} = 0.225\ \mathrm{s^{-1}}$ 。
3. **與緒論非 ML 高熵 LDH（Ref. 24–26）之區分**：原論文緒論（p. 4503）另提及其他非 ML 設計之高熵 LDH，如 `AuSA-MnFeCoNiCu LDHs`（213 mV @ $10\ \mathrm{mA\ cm^{-2}}$ [24]，需貴金屬金單原子裝飾）、`FeAlNiCoMn-HE-LDHs/CNT`（243 mV @ $10\ \mathrm{mA\ cm^{-2}}$ [26]，需碳奈米管導電載體）與 `CuO@FeCoNiCrMn LDHs`（**251 mV @ $100\ \mathrm{mA\ cm^{-2}}$** [25]，需異質結構電沉積）；相較之下，本研究的核心價值在於證明**僅需 70 組實驗資料與無貴金屬一步水熱法**，即可建立高數據效率且可遷移的催化劑發現框架。

---

## 12. 機器學習效率比較與最終總結（Figure 15）

### Figure 15：傳統窮舉法 vs ML 引導法效率比較

![Figure 15: Efficiency Comparison](outputs/paper1_FeCoCrMnCu_ML_OER/figs/Figure15_efficiency_comparison.png)

### 實驗工作量縮減計算

$$
\text{實驗工作量縮減比例} = \left(1 - \frac{70}{10{,}626}\right) \times 100\% = 99.34\% \approx 99.3\%
$$

| 開發模式 | 須實測配方數 | 相對實驗與時間成本 | 空間探索覆蓋率 |
|----------|-------------|-------------------|---------------|
| 傳統試錯窮舉法 | 10,626 組 | 100.0%（實務上不可行） | 逐點耗時測試 |
| **ML 引導設計法** | **70 組** | **0.66%（縮減 99.3%）** | **虛擬遍歷 100% 空間，同配方預測誤差 2.22%** |

### 最終執行輸出摘要

```text
Final key outputs
- Best composition (full-data search): Fe0.10 Co0.05 Cr0.60 Mn0.05 Cu0.20
- Predicted minimum overpotential: 260.83 mV (Paper search min: 261.3 mV)
- Paper optimal composition (Fe0.15 Co0.10 Cr0.30 Mn0.30 Cu0.15):
    Model predicted = 275.99 mV | Paper experimental = 270.0 mV | Rel. error = 2.22%
- Metrics summary CSV: model_metrics_summary.csv
- Total generated figures path: d:\MyGit\ChemE-3590\Part_3\Unit13\paper1\outputs\paper1_FeCoCrMnCu_ML_OER\figs
```

### 完整實作成果與輸出檔案總覽

1. **模型量化績效總表**（同步輸出至 `outputs/paper1_FeCoCrMnCu_ML_OER/model_metrics_summary.csv`）：

| 評估資料集 | 本次復現 $R^2$ | 本次復現 RMSE | 原論文 $R^2$ | 原論文 RMSE |
|------------|---------------|--------------|-------------|------------|
| Train（56 筆） | `0.9466` | `6.87 mV` | `0.967` | `5.41 mV` |
| **Test（14 筆）** | **`0.8588`** | **`9.34 mV`** | **`0.840`** | **`9.95 mV`** |
| 5-Fold CV（56 筆） | `0.7566` | `14.67 mV` | `0.830` | `10.77 mV` |

2. **多維度可解釋性共識（Pearson + Gain + SHAP + 論文 XPS）**：
   - **Pearson 相關性**：三元交互 `Co*Cr*Fe`（ $r = -0.5412$ ）居冠，前 6 名全數包含 `Cr` 與 `Fe` ； `Cu^2` 呈正相關（ $r = +0.3129$ ）。
   - **XGBoost Gain**：五元全交互 `Co*Cr*Cu*Fe*Mn`（7.79%）與三元 `Co*Cr*Fe`（6.47%）領先，凸顯高熵多元交互於節點切分之結構優勢。
   - **SHAP 邊際貢獻**：前 4 名全為 `Fe` 二元協同項（ `Co*Fe` 10.49 mV、 `Cu*Fe` 10.23 mV、 `Fe*Mn` 7.86 mV、 `Cr*Fe` 5.19 mV）， `Cu^2`（4.81 mV）揭示高銅抑制效應，五元項列第 12 名（2.64 mV）。
   - **跨尺度物理解釋**：ML 挖掘出之「適度 Fe-Co-Cr-Mn-Cu 共存、避免單金屬過量與高銅毒化」規律，與論文 XPS 觀測到之多金屬混合價態及高達 72% 氧空位（誘導晶格氧機制 LOM）高度吻合。

3. **產出檔案清單**（皆位於 `outputs/paper1_FeCoCrMnCu_ML_OER/`）：
   - **圖表（`figs/`，共 13 張全英文高解析 PNG）**：`FigureS1`, `FigureS3`, `Figure3`, `Figure4`, `Figure5`, `FigureS4`, `FigureS5`, `FigureS6`, `Figure6`, `FigureS7`, `FigureS8`, `Figure7`, `Figure15`
   - **序列化模型（`models/`，共 2 個）**：`xgb_pipeline_split.joblib`（80/20 評估模型）、`xgb_pipeline_full.joblib`（70 筆全資料組成搜尋模型）
   - **數據摘要表（共 2 個 CSV）**：`model_metrics_summary.csv`、`top20_candidate_compositions.csv`

---

## 附錄：Notebook 程式碼架構總覽

```text
paper1_ML_OER.ipynb (共 27 Cells：14 Markdown + 13 Code，執行序號 1..13)
├── Cell 0–2   : 課程單元介紹與環境設定（自動建置 outputs / figs / models）
├── Cell 3–4   : 套件載入、隨機種子 (42) 與版本輸出（numpy, scipy, xgboost, shap 等）
├── Cell 5–6   : 實驗數據集載入（Table S1，70 筆）與摩爾守恆／分佈描述統計
├── Cell 7–8   : 資料探索分析 EDA（Figure S1 元素分佈、Figure S3 過電位常態擬合）
├── Cell 9–10  : 多項式特徵工程（generate_interactions()：5 → 51 維特徵）
├── Cell 11–12 : Pearson 相關性分析（Figure 3：10×10 下三角熱圖）
├── Cell 13–14 : 80/20 劃分與 XGBoost Pipeline 訓練、評估並儲存 xgb_pipeline_split.joblib
├── Cell 15–16 : 全 25 特徵歸一化 Gain 重要性（Figure 4）與 Parity Plot（Figure 5）
├── Cell 17–18 : 5-Fold 交叉驗證與模型診斷（Figure S4 殘差、Figure S5 誤差、Figure S6 箱型圖）
├── Cell 19–20 : TreeExplainer SHAP 可解釋性分析（Figure 6 蜂群圖、Figure S7 長條圖）
├── Cell 21–22 : 全資料模型重訓（xgb_pipeline_full.joblib）、10,626 組成窮舉（Figure S8）、
│                Top 20 CSV 匯出、論文最佳配方同組驗證與 Table S2 獨立樣本驗證
├── Cell 23–24 : 與原論文 9 種近期 ML 設計 OER 催化劑（及無 ML 基準）過電位比較（Figure 7）
└── Cell 25–26 : 傳統法 vs ML 效率對數比較（Figure 15）、指標 CSV 匯出與最終總結
```

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit 13 整合學習 — 論文實作案例 (Paper 1: ML-Guided High-Entropy FeCoCrMnCu LDH OER Catalyst Design)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-27

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
