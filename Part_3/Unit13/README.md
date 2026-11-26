# Unit13 集成學習方法 (Ensemble Learning Methods)

## 📚 單元簡介

在前三個單元中，我們學習了各種單一模型：線性模型 (Unit10)、非線性模型 (Unit11) 與分類模型 (Unit12)。每個單一模型都有其優勢與限制。集成學習 (Ensemble Learning) 是機器學習中最強大且廣泛應用的技術之一，其核心思想是「三個臭皮匠，勝過一個諸葛亮」——透過組合多個基礎學習器的預測結果，在偏差 (Bias) 與變異數 (Variance) 之間取得更佳平衡，顯著提升預測準確性與穩健性。

在實務應用中，集成模型（如 Random Forest、XGBoost、LightGBM、CatBoost 與 Stacking）是表格型資料分析、機器學習競賽以及化工智慧製造專案的首選方法。

本單元涵蓋三大類集成學習方法、五大代表演算法以及一篇頂尖期刊論文之完整重現案例：
- **Bagging 方法**：Random Forest（隨機森林）
- **Boosting 方法**：XGBoost、LightGBM、CatBoost（三大主流梯度提升框架）
- **Stacking 方法**：堆疊集成（Stacking Ensemble，跨異質模型兩層融合）
- **延伸論文重現案例 (`paper1/`)**：機器學習引導高熵 FeCoCrMnCu 層狀雙氫氧化物析氧 (OER) 催化劑設計（*ACS Catalysis*, 2026）

透過系統性學習這些方法並演練大規模回歸與極度不平衡多分類實戰，學員將掌握工業界最實用的機器學習建模技術，為後續的模型評估與選擇 (Unit14) 建立堅實基礎。

---

## 🎯 學習目標

完成本單元後，您將能夠：

1. **理解集成學習的核心理論**：掌握偏差-變異數分解 (Bias-Variance Decomposition)、多樣性原則與模型組合策略
2. **掌握三大集成學習典範**：深入理解 Bagging、Boosting（GBDT 三巨頭）與 Stacking 的演算法原理與核心差異
3. **處理大規模與工業級資料挑戰**：熟練應對十萬筆等級時間序列、類別特徵、缺失值、異常值與 70:1 極度不平衡多類別分類問題
4. **實作與調優高性能集成模型**：使用 scikit-learn、XGBoost、LightGBM、CatBoost 建立、比較、解釋（特徵重要性 / SHAP）與持久化部署模型
5. **應用於化工與材料領域**：解決製程能源預測、設備故障診斷、反應產率優化、產品品檢與高熵催化劑配方設計等實際工程問題

---

## 📖 單元內容架構

### 1️⃣ 總覽篇：集成學習基礎 ⭐

**檔案**：
- 投影片檔案：[Unit13_Ensemble_Learning_Overview.pdf](Unit13_Ensemble_Learning_Overview.pdf)
- 講義檔案：[Unit13_Ensemble_Learning_Overview.md](Unit13_Ensemble_Learning_Overview.md)
- 程式範例：[Unit13_Ensemble_Learning_Overview.ipynb](Unit13_Ensemble_Learning_Overview.ipynb)

**內容重點**：
- 集成學習的定義、核心優勢與工業地位
- 理論基礎：
  - 偏差-變異數分解 (Bias-Variance Decomposition)
  - 多樣性原則 (Diversity Principle)
- 集成學習三大類別：
  - **Bagging**：降低變異數，並行訓練，代表算法 Random Forest
  - **Boosting**：降低偏差，序列訓練，代表算法 XGBoost / LightGBM / CatBoost
  - **Stacking**：全面提升，兩層訓練，透過 Out-of-Fold (OOF) 交叉驗證結合異質模型
- **綜合橫向實作**：以 10,000 筆模擬複雜非線性化工反應器數據，同場實測比較 Random Forest、XGBoost、LightGBM、CatBoost 與 Stacking 的預測表現與 Parity Plot
- 化工領域應用場景與選型決策心法

**適合讀者**：所有學員，**建議最先閱讀**以建立整體概念

---

### 2️⃣ Random Forest（隨機森林）⭐

**檔案**：
- 投影片檔案：[Unit13_Random_Forest.pdf](Unit13_Random_Forest.pdf)
- 詳解投影片：[Unit13_Random_Forest_detail.pdf](Unit13_Random_Forest_detail.pdf)
- 講義檔案：[Unit13_Random_Forest.md](Unit13_Random_Forest.md)
- 回歸範例：[Unit13_Random_Forest_Regression.ipynb](Unit13_Random_Forest_Regression.ipynb)
- 分類範例：[Unit13_Random_Forest_Classifier.ipynb](Unit13_Random_Forest_Classifier.ipynb)
- 互動式教學：[Random_Forest_Tutorial.html](Tutorial_HTML/Random_Forest_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - Bagging (Bootstrap Aggregating) + 隨機特徵子空間選擇（去相關化機制）
  - 並行訓練多棵決策樹：回歸採平均預測值，分類採多數投票或機率平均
  - Out-of-Bag (OOB) 無需額外驗證集之袋外誤差估計
  - 基於不純度下降 (MDI) 與置換重要性 (Permutation Importance) 的特徵排序
  
- **實作技術**：
  - scikit-learn `RandomForestRegressor` / `RandomForestClassifier` 完整 API 與平行訓練 (`n_jobs=-1`)
  - 關鍵超參數：`n_estimators`、`max_depth`、`max_features`、`min_samples_split`、`min_samples_leaf`、`bootstrap`
  - 樹數量對 OOB 分數與訓練時間之收斂分析、`GridSearchCV` 調優與學習曲線診斷
  - 利用樹間預測變異量化 95% 預測不確定性區間
  
- **化工應用案例**：
  - **催化反應器產率預測與 3D 響應面最佳化（回歸範例）**：1,000 筆模擬實驗樣本（溫度、壓力、催化劑用量），對比單棵決策樹、量化預測區間並搜尋最佳操作條件
  - **化工催化反應成功預測（分類範例）**：2,000 筆模擬反應批次數據，以 Accuracy、ROC-AUC、5-Fold CV 穩定性與 OOB 驗證客觀比較隨機森林與單一決策樹
  
- **演算法特性**：
  - ✅ 優點：抗過擬合能力強、無需特徵標準化、並行訓練快速、內建 OOB 評估、可估計預測不確定性與特徵重要性
  - ❌ 缺點：模型體積較大、推論速度較單樹慢、外推能力受限（無法超越訓練資料值域）、scikit-learn 實作不原生處理缺失值

**適合場景**：追求穩健高精度、資料含雜訊、需要特徵篩選或基準集成模型

---

### 3️⃣ XGBoost (eXtreme Gradient Boosting) ⭐

**檔案**：
- 投影片檔案：[Unit13_XGBoost.pdf](Unit13_XGBoost.pdf)
- 詳解投影片：[Unit13_XGBoost_detail.pdf](Unit13_XGBoost_detail.pdf)
- 講義檔案：[Unit13_XGBoost.md](Unit13_XGBoost.md)
- 回歸範例：[Unit13_XGBoost_Regression.ipynb](Unit13_XGBoost_Regression.ipynb)
- 分類範例：[Unit13_XGBoost_Classification.ipynb](Unit13_XGBoost_Classification.ipynb)
- 互動式教學：[XGBoost_Tutorial.html](Tutorial_HTML/XGBoost_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 梯度提升樹 (GBDT) 的二階優化實現：以二階泰勒展開（一階梯度 $g_i$ 與二階海森矩陣 $h_i$ ）近似任意可微損失函數
  - 目標函數顯式納入葉節點數懲罰 $\gamma T$ 與葉權重 L2 正則化 $\frac{1}{2}\lambda \sum w_j^2$
  - 精確貪婪與近似直方圖分裂演算法 (`tree_method='hist'`) 及稀疏感知 (Sparsity-Aware) 預設方向學習
  
- **實作技術**：
  - `xgboost` 套件使用：`XGBRegressor` / `XGBClassifier` 與 GPU 加速訓練
  - 關鍵超參數：`n_estimators`、`learning_rate`、`max_depth`、`min_child_weight`、`gamma`、`subsample`、`colsample_bytree`、`reg_alpha`、`reg_lambda`
  - Early Stopping 早停機制、學習曲線與數據規模擴展性 (Scaling) 分析
  - 原生缺失值處理（相較傳統基線模型需於切分後僅以訓練集擬合填補器以杜絕資料洩漏）
  - 多維特徵重要性分析（Gain、Weight、Cover）
  
- **化工應用案例**：
  - **化工廠能源消耗預測（進階回歸範例）**：100,000 筆每小時時間序列數據（27 個基礎、衍生與類別特徵），在缺失值與異常值干擾下對比 Linear Regression、Random Forest、sklearn GBDT 與 XGBoost
  - **化工設備多類別故障診斷（進階分類範例）**：150,000 筆監測數據與 7 類設備狀態（70% 正常運行 vs. 1% 緊急停機極度不平衡），結合 Macro/Weighted F1、ROC-AUC、PR-AUC 評估 5 種分類模型
  
- **演算法特性**：
  - ✅ 優點：表格資料預測精度極高、完善的正則化與早停控制、原生處理缺失值、支援 GPU 加速、開源生態最成熟
  - ❌ 缺點：超參數組合繁多需系統調優、大規模資料下 CPU 訓練速度略慢於 LightGBM、記憶體占用較高

**適合場景**：追求極致精度、複雜非線性交互建模、結構化大數據與工業競賽基準

---

### 4️⃣ LightGBM (Light Gradient Boosting Machine)

**檔案**：
- 投影片檔案：[Unit13_LightGBM.pdf](Unit13_LightGBM.pdf)
- 詳解投影片：[Unit13_LightGBM_detail.pdf](Unit13_LightGBM_detail.pdf)
- 講義檔案：[Unit13_LightGBM.md](Unit13_LightGBM.md)
- 回歸範例：[Unit13_LightGBM_Regression.ipynb](Unit13_LightGBM_Regression.ipynb)
- 分類範例：[Unit13_LightGBM_Classification.ipynb](Unit13_LightGBM_Classification.ipynb)
- 互動式教學：[LightGBM_Tutorial.html](Tutorial_HTML/LightGBM_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 基於直方圖 (Histogram-based) 的決策樹建構與父子節點直方圖差分加速
  - Leaf-wise (Best-first) 最佳優先葉節點分裂策略（搭配 `max_depth` 防止過擬合）
  - GOSS (Gradient-based One-Side Sampling) 依梯度大小篩選樣本加速訓練
  - EFB (Exclusive Feature Bundling) 捆綁互斥稀疏特徵以降低維度
  - 原生類別特徵最優分割（無需 One-Hot Encoding）
  
- **實作技術**：
  - `lightgbm` 套件使用：`LGBMRegressor` / `LGBMClassifier`
  - 關鍵超參數：`num_leaves`、`max_depth`、`min_child_samples`、`learning_rate`、`subsample` (`bagging_fraction`)、`colsample_bytree` (`feature_fraction`)、`class_weight`
  - pandas `category` 型別與 `categorical_feature` 原生類別支援
  - 比較 Gain 與 Split 兩種特徵重要性指標之差異，並實測數據規模擴展效益
  
- **化工應用案例**：
  - **化工廠能源消耗預測（進階回歸範例）**：100,000 筆樣本、27 個特徵，系統比較標準 LightGBM、GOSS 加速版、原生類別特徵版本與傳統機器學習模型之速度與精度權衡
  - **化工設備多類別故障診斷（進階分類範例）**：150,000 筆樣本、30 個特徵、70:1 極度不平衡 7 類診斷，對照 `LightGBM (Unweighted)` 與 `LightGBM (Balanced)` 權重策略對少數緊急故障召回率的改善幅度
  
- **演算法特性**：
  - ✅ 優點：訓練與推論速度極快、記憶體占用極低、原生支援類別特徵與缺失值、高精度與 XGBoost 並駕齊驅
  - ❌ 缺點：Leaf-wise 策略於小樣本資料易過擬合，需謹慎約束 `num_leaves` 與 `min_child_samples`

**適合場景**：十萬至百萬級大規模數據、即時訓練或線上推論、高維特徵與含類別變數之製程系統

---

### 5️⃣ CatBoost (Categorical Boosting)

**檔案**：
- 投影片檔案：[Unit13_CatBoost.pdf](Unit13_CatBoost.pdf)
- 詳解投影片：[Unit13_CatBoost_detail.pdf](Unit13_CatBoost_detail.pdf)
- 講義檔案：[Unit13_CatBoost.md](Unit13_CatBoost.md)
- 回歸範例：[Unit13_CatBoost_Regression.ipynb](Unit13_CatBoost_Regression.ipynb)
- 分類範例：[Unit13_CatBoost_Classification.ipynb](Unit13_CatBoost_Classification.ipynb)
- 互動式教學：[CatBoost_Tutorial.html](Tutorial_HTML/CatBoost_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - Ordered Target Statistics (OTS)：以隨機排列模擬在線順序編碼類別特徵，根除傳統目標編碼的目標洩漏 (Target Leakage)
  - 自動高階類別特徵組合 (Feature Combinations)
  - Ordered Boosting：無偏梯度估計，消除傳統 GBDT 的預測偏移 (Prediction Shift)
  - 對稱樹 (Oblivious / Symmetric Trees)：同層所有節點共用相同分裂條件，具天然結構正則化與極快推論速度
  
- **實作技術**：
  - `catboost` 套件使用：`CatBoostRegressor` / `CatBoostClassifier` 與 `Pool` 物件
  - 關鍵超參數：`iterations`、`learning_rate`、`depth`、`l2_leaf_reg`、`auto_class_weights`、`early_stopping_rounds`
  - 原生類別特徵自動處理 (`cat_features`) 與缺失值魯棒性驗證
  - 消融實驗量化原生類別處理與對稱樹深度對模型收斂與泛化之影響
  
- **化工應用案例**：
  - **化工廠能源消耗預測（進階回歸範例）**：100,000 筆小時級時間序列（含滾動統計、滯後與週期特徵），驗證在 5% 缺失值與 10% 異常值干擾下對稱樹與 OTS 的穩健表現
  - **化工設備多類別故障診斷（進階分類範例）**：150,000 筆數據、30 個特徵（含設備型號、操作員、班次等類別變數），針對 71:1 失衡 7 類故障結合 `auto_class_weights='Balanced'` 與 ROC-AUC / PR-AUC 剖析少數類診斷瓶頸
  
- **演算法特性**：
  - ✅ 優點：類別特徵處理能力最強、預設超參數表現優異、對稱樹天然抗過擬合且推論速度極快
  - ❌ 缺點：CPU 訓練時間通常慢於 LightGBM、高基數類別組合時記憶體需求會增加

**適合場景**：含多個重要類別特徵（催化劑種類、設備型號、班次、反應路徑）、希望降低調參負擔、注重模型穩定與線上推論延遲

---

### 6️⃣ Stacking（堆疊集成）

**檔案**：
- 投影片檔案：[Unit13_Stacking.pdf](Unit13_Stacking.pdf)
- 詳解投影片：[Unit13_Stacking_detail.pdf](Unit13_Stacking_detail.pdf)
- 講義檔案：[Unit13_Stacking.md](Unit13_Stacking.md)
- 回歸範例：[Unit13_Stacking_Regression.ipynb](Unit13_Stacking_Regression.ipynb)
- 分類範例：[Unit13_Stacking_Classification.ipynb](Unit13_Stacking_Classification.ipynb)
- 互動式教學：[Stacking_Tutorial.html](Tutorial_HTML/Stacking_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 兩層異質集成架構（Level-0 基礎學習器 + Level-1 元學習器 Meta-learner）
  - Out-of-Fold (OOF) 交叉驗證生成元特徵矩陣，徹底避免元學習器對基礎模型訓練預測產生資訊洩漏
  - 基礎模型多樣性與預測殘差互補性分析（線性模型、樹狀模型、核方法跨家族整合）
  
- **實作技術**：
  - scikit-learn `StackingRegressor` / `StackingClassifier` 與 `Pipeline` 標準化防洩漏封裝
  - 基礎學習器挑選、正則化元學習器設計（如 `Ridge`、`LogisticRegression`）與權重 (`final_estimator_.coef_`) 物理意義解讀
  - `stack_method='predict_proba'` 機率融合、`StratifiedKFold` 分層驗證與 `passthrough` 消融實驗
  - 模型持久化儲存與部署推論流程驗證
  
- **化工應用案例**：
  - **反應器出口溫度預測（回歸範例）**：1,000 筆模擬反應器操作數據，整合 Ridge、Random Forest、GBDT、SVR 四種異質基礎模型，分析預測相關性、`passthrough` 效果與殘差診斷
  - **化工產品品質檢測（分類範例）**：1,000 筆 4:1 不平衡品檢數據（具最佳操作視窗非線性特徵如 pH 7.0 與溫度 75 °C），深入對比「標準元學習器（避免雙重加權）」與「平衡加權元學習器（提升不良品檢出率）」的混淆矩陣權衡
  
- **演算法特性**：
  - ✅ 優點：充分結合異質模型優勢、理論預測精度上限最高、架構設計靈活性極強
  - ❌ 缺點：訓練與推論計算成本最高、系統複雜度與維運成本高、小樣本下元學習器仍有過擬合風險

**適合場景**：追求極致精度、已有數個具互補性的異質候選模型、資料量與計算資源充足

---

### 7️⃣ 延伸論文重現案例：高熵 FeCoCrMnCu LDH 析氧催化劑設計 (`paper1/`) ⭐

**檔案**：
- 論文詳細導讀報告：[paper1_report.md](paper1/paper1_report.md)
- 範例演練講義：[paper1_ML_OER.md](paper1/paper1_ML_OER.md)
- 程式範例：[paper1_ML_OER.ipynb](paper1/paper1_ML_OER.ipynb)
- 參考文獻與資料：
  - 原始論文：[ACS Catalysis (2026) PDF](paper1/machine-learning-guided-design-of-high-entropy-fecocrmncu-layered-double-hydroxides-for-efficient-oxygen-evolution-in.pdf)
  - 補充資料：[Supporting Information PDF](paper1/cs5c07303_si_001.pdf)
  - 特徵資料表：[dataset_with_selected_25_features.xlsx](paper1/dataset_with_selected_25_features.xlsx)

**內容重點**：
- **論文出處**：Pitchai, Huang et al., *Machine Learning-Guided Design of High-Entropy FeCoCrMnCu Layered Double Hydroxides for Efficient Oxygen Evolution in Alkaline Media*, **ACS Catalysis** (2026), DOI: `10.1021/acscatal.5c07303`
- **真實小樣本材料設計任務**：以 70 組五元素 FeCoCrMnCu LDHs 實驗組成與過電位 (Overpotential, 286–408 mV) 數據集（Table S1）建立預測模型
- **完整復現流程（涵蓋論文 13 張核心圖表）**：
  - 2–5 階多項式交互特徵工程（5 個元素摩爾分率擴展為 51 個交互特徵）與 Pearson 相關性分析
  - 建構 `Yeo-Johnson PowerTransformer` + `SelectKBest` + `XGBoost` 完整 Pipeline 與 5-Fold 交叉驗證（論文精度 $R^2 = 0.84$ 、RMSE = 9.95 mV）
  - SHAP (`TreeExplainer`) 蜂群圖與平均絕對 SHAP 值可解釋性分析
  - 對 10,626 種可能五元組成空間進行窮舉預測（縮減 99.3% 實驗探索空間），鎖定最佳催化劑配方 $\mathrm{Fe_{0.15}Co_{0.10}Cr_{0.30}Mn_{0.30}Cu_{0.15}}$ （預測過電位 261.3 mV vs. 實驗驗證 270 mV，誤差約 3%）
- **化工與材料價值**：展示集成學習 (XGBoost) 結合特徵工程與 SHAP 如何真正落實「小樣本數據驅動材料逆向設計」

---

### 8️⃣ 實作練習

**檔案**：[Unit13_Ensemble_Learning_Homework.ipynb](Unit13_Ensemble_Learning_Homework.ipynb)

**練習內容**：
- **核心任務（GBDT 三巨頭超大規模回歸對決）**：
  - 生成並探索 100,000+ 筆複雜化工製程模擬數據，進行資料切分與前處理
  - 依序建立並訓練 **XGBoost**、**LightGBM** 與 **CatBoost** 三大梯度提升模型
  - 於訓練集、驗證集與測試集全面比較 MAE、RMSE、 $R^2$ 與訓練耗時，製作綜合比較表與視覺化圖表
- **三項進階加分實驗**：
  - **實驗 1**：三模型超參數調整實驗（系統比較多組參數組合對泛化與速度之影響）
  - **實驗 2**：特徵重要性排名橫向比較實驗
  - **實驗 3**：數據規模擴展性影響實驗（分析不同樣本數下的訓練效率與精度變化）
- **實務思考題**：深入比較 GBDT 三巨頭之演算法差異、化工實務選型準則與過擬合防範策略

---

## 📊 數據集與輸出說明

### 1. 各演算法內建模擬化工數據（無需額外下載外部檔案）
本單元所有核心演算法與作業 Notebook 皆在程式內以固定隨機種子自動生成具物理意義之模擬化工製程數據：
- **Overview 總覽練習**（`Unit13_Ensemble_Learning_Overview.ipynb`）：10,000 筆模擬複雜非線性化工反應器系統數據
- **Random Forest 回歸 / 分類**：1,000 筆模擬催化反應器產率數據 / 2,000 筆模擬催化反應成功批次數據
- **XGBoost、LightGBM、CatBoost 回歸（統一進階基準）**：100,000 筆每小時化工廠綜合能源消耗時間序列數據（含 27+ 基礎、時間週期、滾動／滯後與類別特徵，並注入缺失值與異常值測試魯棒性）
- **XGBoost、LightGBM、CatBoost 分類（統一進階基準）**：150,000 筆化工設備監測數據（30 個感測器、設備參數與衍生特徵，7 類設備狀態，最高 70:1–71:1 極度類別不平衡）
- **Stacking 回歸 / 分類**：1,000 筆模擬反應器出口溫度數據 / 1,000 筆 4:1 不平衡產品品質檢測數據
- **課堂作業**（`Unit13_Ensemble_Learning_Homework.ipynb`）：自動生成 100,000+ 筆超大規模化工製程模擬數據

### 2. 真實實驗材料數據 (`paper1/`)
- **FeCoCrMnCu LDH OER 數據集**：收錄於 `paper1/paper1_ML_OER.ipynb`（70 筆論文 Table S1 實驗組成與過電位數據）與 `paper1/dataset_with_selected_25_features.xlsx`（經篩選之 25 個交互特徵資料表）

> 各 Notebook 的訓練模型、視覺化圖檔與評估報表 CSV 儲存於 `outputs/P3_Unit13_*/`（含 `figs/`、`models/`）；論文重現案例輸出儲存於 `paper1/outputs/paper1_FeCoCrMnCu_ML_OER/`。

---

## 🌐 互動式教學網頁 (`Tutorial_HTML/`)

提供可於瀏覽器直接開啟的逐步互動式教學網頁，搭配互動視覺化圖表、數學推導與化工雙案例程式碼導覽，協助快速掌握五大集成學習演算法：
- [Random_Forest_Tutorial.html](Tutorial_HTML/Random_Forest_Tutorial.html) — 隨機森林原理、Bagging 去相關化、OOB 評估與化工雙案例實戰
- [XGBoost_Tutorial.html](Tutorial_HTML/XGBoost_Tutorial.html) — XGBoost 二階泰勒優化、正則化、原生缺失值處理與化工雙案例實戰
- [LightGBM_Tutorial.html](Tutorial_HTML/LightGBM_Tutorial.html) — LightGBM 直方圖加速、Leaf-wise、GOSS / EFB 與化工雙案例實戰
- [CatBoost_Tutorial.html](Tutorial_HTML/CatBoost_Tutorial.html) — CatBoost 對稱樹、Ordered Target Statistics、無洩漏類別提升與化工實戰
- [Stacking_Tutorial.html](Tutorial_HTML/Stacking_Tutorial.html) — Stacking 兩層異質集成、OOF 防洩漏交叉驗證與化工雙案例實戰

---

## 🎓 集成模型比較與選擇指南

| 模型 | 精度 | 訓練速度 | 預測速度 | 原生類別特徵 | 原生缺失值 | 調參難度 | 記憶體占用 | 適用場景 |
|------|------|---------|---------|-------------|-----------|---------|-----------|----------|
| **Random Forest** | 高 | 快（可並行） | 中-快 | ❌ | ❌（需填補） | 低 | 中-大 | 穩健基線、特徵選擇、不確定性估計 |
| **XGBoost** | 極高 | 中-快（`hist`/GPU） | 快 | ⚠️（需設定） | ✅ | 高 | 中 | 追求極致精度、複雜非線性、工業競賽 |
| **LightGBM** | 極高 | 極快 | 極快 | ✅ | ✅ | 中 | 小 | 超大規模數據、即時推論、速度優先 |
| **CatBoost** | 極高 | 中-慢 | 極快（對稱樹） | ✅✅ | ✅ | 低 | 小-中 | 多類別特徵、少調參即高性能、穩健防過擬合 |
| **Stacking** | 最高 | 慢 | 慢 | 視基礎模型 | 視基礎模型 | 極高 | 大 | 融合異質模型追求最高精度上限 |

**選擇建議**：
1. **建立穩健基線或需要樹間不確定性估計** → Random Forest
2. **追求極致精度且願意投入系統化調參** → XGBoost
3. **十萬至百萬級大數據、要求極快訓練與低記憶體** → LightGBM
4. **含多個關鍵類別特徵（設備型號、催化劑、班次）且希望減少調參** → CatBoost
5. **跨家族異質模型互補、追求絕對最高精度且資源充足** → Stacking（如 Ridge + Random Forest + GBDT + SVR 或組合 GBDT 三巨頭）
6. **不確定時的通用首選** → LightGBM（速度與精度兼備）或 XGBoost（生態最完善）

**快速決策流程圖**：
```text
資料是否含大量關鍵類別特徵？
├─ 是 → CatBoost（首選）或 LightGBM（category 型別）
└─ 否 → 資料規模是否龐大（>10 萬筆）或對訓練速度敏感？
         ├─ 是 → LightGBM 或 XGBoost（hist / GPU）
         └─ 否 → 追求最高精度 → XGBoost / Stacking（異質模型融合）
                 追求穩健與快速基線 → Random Forest
```

---

## 💻 實作環境需求

### 必要套件
```python
numpy >= 1.21.0
pandas >= 1.3.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
scikit-learn >= 1.0.0
scipy >= 1.7.0
```

### 集成學習專用套件
```python
xgboost >= 1.5.0           # XGBoost
lightgbm >= 3.3.0          # LightGBM
catboost >= 1.0.0          # CatBoost
```

### 選用套件（論文重現與進階調優）
```python
shap >= 0.40.0             # 模型可解釋性工具（TreeExplainer，paper1 必備）
openpyxl >= 3.0.0          # 讀取 Excel 資料檔（paper1 選用）
optuna >= 3.0.0            # 貝氏超參數自動優化
joblib >= 1.0.0            # 模型與 Pipeline 儲存與載入
```

---

## 📈 學習路徑建議

### 第一階段：基礎概念建立
1. 閱讀：
   - 投影片：[Unit13_Ensemble_Learning_Overview.pdf](Unit13_Ensemble_Learning_Overview.pdf)
   - 講義：[Unit13_Ensemble_Learning_Overview.md](Unit13_Ensemble_Learning_Overview.md)
2. 執行：[Unit13_Ensemble_Learning_Overview.ipynb](Unit13_Ensemble_Learning_Overview.ipynb)，體驗五種集成模型在同一化工反應器數據上的表現差異
3. 理解偏差-變異數分解、多樣性原則以及 Bagging、Boosting、Stacking 的本質區別

### 第二階段：五大集成演算法學習與實作
1. **Random Forest**（建議最先學習，概念直觀）
   - 投影片：[Unit13_Random_Forest.pdf](Unit13_Random_Forest.pdf) / [詳解版](Unit13_Random_Forest_detail.pdf)
   - 講義：[Unit13_Random_Forest.md](Unit13_Random_Forest.md) / [互動式教學](Tutorial_HTML/Random_Forest_Tutorial.html)
   - 執行：[回歸範例](Unit13_Random_Forest_Regression.ipynb) / [分類範例](Unit13_Random_Forest_Classifier.ipynb)
   - 重點掌握：Bagging 去相關機制、OOB Score、特徵重要性與 95% 預測不確定性區間

2. **XGBoost**（最重要，工業與學術界核心主力）
   - 投影片：[Unit13_XGBoost.pdf](Unit13_XGBoost.pdf) / [詳解版](Unit13_XGBoost_detail.pdf)
   - 講義：[Unit13_XGBoost.md](Unit13_XGBoost.md) / [互動式教學](Tutorial_HTML/XGBoost_Tutorial.html)
   - 執行：[回歸範例](Unit13_XGBoost_Regression.ipynb) / [分類範例](Unit13_XGBoost_Classification.ipynb)
   - 重點掌握：二階泰勒展開與正則化、原生缺失值處理、Early Stopping 與極度不平衡多分類評估

3. **LightGBM**（大規模資料與速度優勢）
   - 投影片：[Unit13_LightGBM.pdf](Unit13_LightGBM.pdf) / [詳解版](Unit13_LightGBM_detail.pdf)
   - 講義：[Unit13_LightGBM.md](Unit13_LightGBM.md) / [互動式教學](Tutorial_HTML/LightGBM_Tutorial.html)
   - 執行：[回歸範例](Unit13_LightGBM_Regression.ipynb) / [分類範例](Unit13_LightGBM_Classification.ipynb)
   - 重點掌握：Histogram + Leaf-wise、GOSS / EFB、原生類別特徵與 `class_weight='balanced'` 權衡

4. **CatBoost**（類別特徵與對稱樹專家）
   - 投影片：[Unit13_CatBoost.pdf](Unit13_CatBoost.pdf) / [詳解版](Unit13_CatBoost_detail.pdf)
   - 講義：[Unit13_CatBoost.md](Unit13_CatBoost.md) / [互動式教學](Tutorial_HTML/CatBoost_Tutorial.html)
   - 執行：[回歸範例](Unit13_CatBoost_Regression.ipynb) / [分類範例](Unit13_CatBoost_Classification.ipynb)
   - 重點掌握：Ordered Target Statistics、Ordered Boosting、對稱樹結構與消融實驗分析

5. **Stacking**（進階：跨異質模型兩層融合）
   - 投影片：[Unit13_Stacking.pdf](Unit13_Stacking.pdf) / [詳解版](Unit13_Stacking_detail.pdf)
   - 講義：[Unit13_Stacking.md](Unit13_Stacking.md) / [互動式教學](Tutorial_HTML/Stacking_Tutorial.html)
   - 執行：[回歸範例](Unit13_Stacking_Regression.ipynb) / [分類範例](Unit13_Stacking_Classification.ipynb)
   - 重點掌握：OOF 防洩漏驗證、異質基礎模型多樣性、元學習器權重解讀與 `passthrough` 取捨

### 第三階段：真實期刊論文重現案例
1. 閱讀論文導讀報告 [paper1_report.md](paper1/paper1_report.md) 與演練講義 [paper1_ML_OER.md](paper1/paper1_ML_OER.md)
2. 執行 [paper1_ML_OER.ipynb](paper1/paper1_ML_OER.ipynb)，完整重現多項式交互特徵工程、XGBoost Pipeline、SHAP 可解釋性分析與 10,626 種高熵催化劑組成空間搜尋

### 第四階段：綜合應用與課堂作業
1. 完成 [Unit13_Ensemble_Learning_Homework.ipynb](Unit13_Ensemble_Learning_Homework.ipynb)
2. 於十萬筆規模化工數據上實測比較 XGBoost、LightGBM 與 CatBoost 的精度、速度與特徵重要性
3. 選作超參數調整、特徵排序比較與數據規模擴展三項加分實驗，並撰寫實務選型思考題

---

## 🔍 化工領域核心應用

### 1. 化工廠能源消耗與高精度品質預測 ⭐
- **目標**：建立大規模時間序列能源消耗或產品品質軟感測器 (Soft Sensor)
- **模型建議**：XGBoost、LightGBM 或 CatBoost（兼顧精度、魯棒性與類別特徵）
- **關鍵技術**：
  - 時間週期、滯後 (Lag) 與滾動統計特徵工程
  - 原生缺失值與異常值抗干擾建模
  - Early Stopping 與時間切分防資料洩漏驗證

### 2. 化工設備極度不平衡多類別故障診斷 ⭐
- **目標**：從數十萬筆感測器與設備運行紀錄中即時辨識多種故障狀態（特別是 1% 以下之罕見緊急停機）
- **模型建議**：LightGBM / CatBoost（原生類別特徵 + 類別平衡權重）或 XGBoost
- **關鍵技術**：
  - 類別權重調整 (`class_weight='balanced'`、`auto_class_weights='Balanced'`)
  - Macro F1、Per-Class Recall、ROC-AUC 與 PR-AUC 綜合診斷
  - 誤報率與漏報緊急事故風險之成本權衡

### 3. 高熵材料與催化劑逆向設計 ⭐
- **目標**：在小樣本高維組成空間中預測催化活性（如 OER 過電位）並搜尋最佳配方
- **模型建議**：XGBoost Pipeline（搭配 `PowerTransformer` + `SelectKBest`）或 Random Forest
- **關鍵技術**：
  - 物理與高階組成交互特徵工程
  - K-Fold 交叉驗證防止小樣本過擬合
  - SHAP 可解釋性分析揭示關鍵活性元素協同效應，搭配大規模虛擬空間篩選

### 4. 反應器操作視窗最佳化與品檢決策
- **目標**：捕捉具最佳操作點（非單調拋物線／視窗型）的製程特徵並提升品質判定精度
- **模型建議**：Random Forest（3D 響應面 + 95% 預測不確定性）或 Stacking（整合線性、樹狀與核模型）
- **關鍵技術**：
  - 異質基礎模型預測互補與機率融合 (`predict_proba`)
  - 避免雙重類別加權對精確率與召回率平衡之影響
  - Pipeline 持久化與線上部署推論驗證

---

## 📝 評估指標總結

### 回歸任務
- **誤差與決定係數**：RMSE、MAE、 $R^2$ （與 Unit10–11 相同）
- **訓練與推論效率**：訓練耗時（秒）、單筆推論延遲（毫秒）與規模擴展曲線
- **不確定性與殘差診斷**：Parity Plot、殘差分佈與 Random Forest 95% 預測區間覆蓋率

### 分類任務（含極度不平衡多分類）
- **Accuracy、Macro F1、Weighted F1**：避免多數類主導而掩蓋少數故障表現
- **ROC-AUC 與 PR-AUC**：不平衡情境下 PR-AUC 對少數類診斷能力更為敏感
- **混淆矩陣與 Per-Class Recall**：重點監控高風險故障類別之漏報率

### 集成學習特殊評估
- **過擬合程度**：訓練集、驗證集與測試集性能差距及 Early Stopping 迭代曲線
- **特徵重要性一致性**：比較 MDI、Gain、Split、Permutation Importance 與 SHAP 排序
- **消融與組合收益**：原生類別處理、`passthrough`、類別權重與 Stacking 相較單一最佳基礎模型之提升幅度

---

## 🚀 進階學習方向

完成本單元後，可以進一步探索：

1. **模型評估與超參數自動優化**：交叉驗證進階策略、Optuna 與貝氏優化 (Unit14)
2. **模型可解釋性 (XAI)**：SHAP（TreeExplainer / KernelExplainer）、LIME、Partial Dependence Plots (PDP)
3. **深度學習與混合集成**：多層感知器 (MLP)、TabNet、神經網路與 GBDT 堆疊集成 (Part_4)
4. **AutoML 框架**：AutoGluon、FLAML、H2O AutoML 自動化模型選擇與多層堆疊
5. **模型壓縮與工業部署**：ONNX Runtime、Treelite 加速推論與模型監控 (MLOps)

---

## 📚 參考資源

### 教科書
1. *The Elements of Statistical Learning* by Hastie, Tibshirani, Friedman (第 15, 16 章)
2. *Introduction to Machine Learning with Python* by Müller & Guido (第 2 章 Ensemble Methods)

### 官方文件
- [scikit-learn Ensemble Methods 官方文件](https://scikit-learn.org/stable/modules/ensemble.html)
- [XGBoost 官方文件](https://xgboost.readthedocs.io/)
- [LightGBM 官方文件](https://lightgbm.readthedocs.io/)
- [CatBoost 官方文件](https://catboost.ai/docs/)
- [SHAP 官方文件](https://shap.readthedocs.io/)

### 化工與材料代表論文
- Pitchai, C., Huang, C.-F., Lo, T.-Y., Li, H.-C., Yang, M.-D., & Chen, C.-M. (2026). *Machine Learning-Guided Design of High-Entropy FeCoCrMnCu Layered Double Hydroxides for Efficient Oxygen Evolution in Alkaline Media*. **ACS Catalysis**, DOI: `10.1021/acscatal.5c07303`

---

## ✍️ 課後習題提示

1. **GBDT 三巨頭對決**：在十萬筆化工製程數據上實測比較 XGBoost、LightGBM、CatBoost 的 MAE、RMSE、 $R^2$ 與訓練時間
2. **超參數與正則化調優**：針對學習率、樹深度／葉節點數與正則化參數進行系統對比實驗
3. **特徵重要性交叉驗證**：對照三種模型輸出的特徵重要性排序，辨識最具物理意義的關鍵操作變數
4. **規模擴展性實測**：觀察樣本數倍增時各演算法的訓練耗時與測試誤差變化趨勢
5. **論文方法遷移**：嘗試將 `paper1/` 中的多項式交互特徵 + XGBoost Pipeline + SHAP 工作流程遷移至自己的化工實驗數據

---

## 📞 技術支援

如有疑問或需要協助，歡迎透過以下方式聯繫：
- 課程討論區
- 指導教授 Office Hour
- 課程助教

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit13 集成學習方法 (Ensemble Learning Methods)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-25

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
