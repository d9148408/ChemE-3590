# Unit12 分類模型 (Classification Models)

## 📚 單元簡介

在前兩個單元中，我們學習了回歸模型用於預測連續數值（Unit10 線性模型、Unit11 非線性模型）。然而，化學工程領域中有許多決策問題需要預測**離散的類別標籤**，例如：產品良品／不良品判定、安全／危險狀態識別、反應成功／失敗預測、設備故障類型分類等。

分類 (Classification) 是監督式學習的另一個核心任務，其目標是根據特徵變數預測樣本所屬的類別。分類模型不僅能給出明確的決策結果，還能提供屬於各類別的機率，支援風險管理、決策閾值調整與成本最佳化。

本單元涵蓋五種重要的分類方法以及兩個真實資料應用案例：
- **邏輯迴歸 (Logistic Regression)**：最基礎的機率分類模型
- **決策樹分類器 (Decision Tree Classifier)**：基於規則的可解釋分類
- **支持向量分類 (Support Vector Classification, SVC)**：大間隔與核技巧分類器
- **高斯樸素貝氏 (Gaussian Naive Bayes)**：基於貝氏機率的極速與增量學習分類器
- **梯度提升分類器 (Gradient Boosting Classifier)**：高精度序列化集成分類方法
- **實際案例 1：水質安全分類預測 (Water Quality)**：飲用水可飲用性二元分類與不對稱風險閾值控制
- **實際案例 2：電氣設備故障診斷與分類 (Electrical Fault Detection)**：三相電力系統六類故障診斷與物理特徵工程對比實驗

透過系統性學習這些方法，學員將能夠處理化工領域中的分類決策問題，為後續的集成學習 (Unit13) 和模型評估 (Unit14) 建立堅實基礎。

---

## 🎯 學習目標

完成本單元後，您將能夠：

1. **理解分類問題的核心概念**：從回歸到分類的轉換、激活函數 (Sigmoid、Softmax)、決策邊界與分類／分群差異
2. **掌握多種分類方法**：理解機率模型、樹狀模型、核方法與集成方法的分類原理與適用情境
3. **選擇合適的分類模型**：根據資料特性（樣本數、類別平衡、特徵類型、即時性需求）做出最佳選擇
4. **實作分類模型與調優**：使用 scikit-learn 建立、訓練、評估、校準機率與最佳化分類模型
5. **應用於化工領域**：解決品質檢測、安全監控、故障診斷、水質評估等實際工程問題

---

## 📖 單元內容架構

### 1️⃣ 總覽篇：分類模型基礎 ⭐

**投影片檔案**：[Unit12_Classification_Models_Overview.pdf](Unit12_Classification_Models_Overview.pdf)
**講義檔案**：[Unit12_Classification_Models_Overview.md](Unit12_Classification_Models_Overview.md)

**內容重點**：
- 分類問題的定義與類型：二元分類、多元分類、多標籤分類
- 從回歸到分類：為什麼回歸模型也可以做分類？
  - 機率預測： $P(y=1|\mathbf{x})$
  - 激活函數：Sigmoid、Softmax
- 分類模型的基本假設與要求
- 分類 vs. 分群：監督式學習與非監督式學習之本質釐清
- 化工領域應用場景：
  - 品質檢測與分級
  - 安全監控與預警
  - 設備故障診斷
  - 製程狀態識別
- sklearn 中的五種核心分類模型介紹與比較
- 分類評估指標：Accuracy、Precision、Recall、F1-Score、ROC-AUC、PR-AUC

**適合讀者**：所有學員，**建議最先閱讀**以建立整體概念

---

### 2️⃣ 邏輯迴歸 (Logistic Regression) ⭐

**檔案**：
- 投影片檔案：[Unit12_Logistic_Regression.pdf](Unit12_Logistic_Regression.pdf)
- 詳解投影片：[Unit12_Logistic_Regression_detail.pdf](Unit12_Logistic_Regression_detail.pdf)
- 講義檔案：[Unit12_Logistic_Regression.md](Unit12_Logistic_Regression.md)
- 程式範例：[Unit12_Logistic_Regression.ipynb](Unit12_Logistic_Regression.ipynb)
- 互動式教學：[Logistic_Regression_Tutorial.html](Tutorial_HTML/Logistic_Regression_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - Sigmoid 激活函數： $\sigma(z) = \frac{1}{1 + e^{-z}}$
  - 對數勝算比 (Log-Odds) 與勝算比 (Odds Ratio) 物理解讀
  - 對數損失函數 (Log Loss / Cross-Entropy) 與最大似然估計 (MLE)
  - 決策邊界與機率解讀
  
- **實作技術**：
  - scikit-learn `LogisticRegression` 類別使用與特徵標準化 (`StandardScaler`)
  - 關鍵超參數：`penalty` (L1 / L2 正則化)、`C` (正則化強度倒數)、`solver` (優化算法)
  - 正則化路徑分析與 `GridSearchCV` 超參數搜尋
  - 多元分類策略：One-vs-Rest (OvR)、Multinomial
  - 機率校準評估（Log Loss、Brier Score）與不對稱誤判成本之決策閾值掃描
  
- **化工應用案例**：
  - **催化反應成功預測（Notebook 實作）**：500 筆模擬催化反應批次數據，解讀各操作變數對成功機率的勝算比並進行成本導向閾值最佳化
  - **產品品質分類**：根據製程參數判定產品是否合格
  - **安全狀態監控**：判定製程是否處於安全操作範圍
  
- **演算法特性**：
  - ✅ 優點：簡單高效、收斂穩定、提供良好校準之機率輸出、係數具物理可解釋性、支援正則化
  - ❌ 缺點：假設線性決策邊界、對特徵尺度敏感、處理複雜非線性關係能力有限

**適合場景**：線性可分、需要機率輸出與係數解釋、特徵數量適中、二元或多元分類

---

### 3️⃣ 決策樹分類器 (Decision Tree Classifier)

**檔案**：
- 投影片檔案：[Unit12_Decision_Tree_Classifier.pdf](Unit12_Decision_Tree_Classifier.pdf)
- 詳解投影片：[Unit12_Decision_Tree_Classifier_detail.pdf](Unit12_Decision_Tree_Classifier_detail.pdf)
- 講義檔案：[Unit12_Decision_Tree_Classifier.md](Unit12_Decision_Tree_Classifier.md)
- 程式範例：[Unit12_Decision_Tree_Classifier.ipynb](Unit12_Decision_Tree_Classifier.ipynb)
- 互動式教學：[Decision_Tree_Classifier_Tutorial.html](Tutorial_HTML/Decision_Tree_Classifier_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 基於樹狀結構的遞迴分割 (Recursive Partitioning, CART)
  - 分裂準則：Gini Impurity、Entropy (Information Gain)
  - 葉節點預測：區域內樣本的多數類別與類別機率
  - 樹的生長與剪枝策略（預剪枝與成本複雜度後剪枝 `ccp_alpha`）
  
- **實作技術**：
  - scikit-learn `DecisionTreeClassifier` 類別使用
  - 關鍵超參數：`criterion`、`max_depth`、`min_samples_split`、`min_samples_leaf`、`class_weight`、`ccp_alpha`
  - 多種複雜度配置對照（Simple、Moderate、Full、Balanced）與過擬合診斷
  - 樹結構視覺化 (`plot_tree`)、文字規則匯出 (`export_text`) 與單一樣本決策路徑追蹤
  - 特徵重要性分析、`GridSearchCV` 與 5-Fold 交叉驗證
  
- **化工應用案例**：
  - **化學反應成功規則萃取（Notebook 實作）**：2,000 筆規則與機率混合模擬反應數據，自動發掘「溫度、壓力、催化劑濃度等條件組合」之可解釋操作規則
  - **操作決策支援**：提供現場工程師可追溯的決策路徑
  - **新手培訓工具**：將歷史操作數據轉化為結構化決策樹規則
  
- **演算法特性**：
  - ✅ 優點：極高可解釋性、自動特徵選擇、處理非線性與交互作用、無需特徵標準化
  - ❌ 缺點：容易過擬合、對資料微幅變化敏感（高變異性）、決策邊界僅限軸對齊、泛化能力不及集成方法

**適合場景**：需要明確規則解釋、資料有明顯分段特徵、決策透明度要求高

---

### 4️⃣ 支持向量分類 (Support Vector Classification)

**檔案**：
- 投影片檔案：[Unit12_Support_Vector_Classification.pdf](Unit12_Support_Vector_Classification.pdf)
- 詳解投影片：[Unit12_Support_Vector_Classification_detail.pdf](Unit12_Support_Vector_Classification_detail.pdf)
- 講義檔案：[Unit12_Support_Vector_Classification.md](Unit12_Support_Vector_Classification.md)
- 程式範例：[Unit12_Support_Vector_Classification.ipynb](Unit12_Support_Vector_Classification.ipynb)
- 互動式教學：[Support_Vector_Classification_Tutorial.html](Tutorial_HTML/Support_Vector_Classification_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 結構風險最小化與大間隔分類器 (Maximum Margin Classifier)
  - 核技巧 (Kernel Trick)：Linear、RBF、Polynomial
  - 支持向量 (Support Vectors)：決定決策邊界的關鍵樣本
  - 軟間隔 (Soft Margin) 與緩衝帶（ $|f(\mathbf{x})| \le 1$ ）處理不完全可分資料
  
- **實作技術**：
  - scikit-learn `SVC` 類別使用與特徵標準化的必要性
  - 關鍵超參數：`kernel`、`C` (懲罰參數)、`gamma` (RBF 核的寬度)、`class_weight`
  - 不同核函數對比與 2D 特徵切面決策邊界／支持向量視覺化
  - 類別不平衡處理 (`class_weight='balanced'`)、決策函數間隔區分析與機率輸出 (`probability=True`) 閾值調整
  - `GridSearchCV` 超參數最佳化（ $C$ 與 $\gamma$ ）
  
- **化工應用案例**：
  - **非線性化學反應條件分類（Notebook 實作）**：500 筆具非線性交互作用與類別不平衡（73% : 27%）之模擬批次反應數據，提升少數失敗案例之召回率
  - **高維小樣本分類**：實驗數據有限但特徵維度較高的情境
  - **穩健分類**：對離群點較不敏感的非線性邊界分隔
  
- **演算法特性**：
  - ✅ 優點：中小樣本表現優異、對異常值穩健、理論基礎完善、適合高維非線性資料
  - ❌ 缺點：大數據計算成本高、超參數敏感且調參耗時、缺乏原生機率輸出、可解釋性低

**適合場景**：中小樣本、高維資料、需要穩健分類與複雜非線性邊界

---

### 5️⃣ 高斯樸素貝氏 (Gaussian Naive Bayes)

**檔案**：
- 投影片檔案：[Unit12_Gaussian_Naive_Bayes.pdf](Unit12_Gaussian_Naive_Bayes.pdf)
- 詳解投影片：[Unit12_Gaussian_Naive_Bayes_detail.pdf](Unit12_Gaussian_Naive_Bayes_detail.pdf)
- 講義檔案：[Unit12_Gaussian_Naive_Bayes.md](Unit12_Gaussian_Naive_Bayes.md)
- 程式範例：[Unit12_Gaussian_Naive_Bayes.ipynb](Unit12_Gaussian_Naive_Bayes.ipynb)
- 互動式教學：[Gaussian_Naive_Bayes_Tutorial.html](Tutorial_HTML/Gaussian_Naive_Bayes_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - 貝氏定理： $P(y|\mathbf{x}) = \frac{P(\mathbf{x}|y)P(y)}{P(\mathbf{x})}$
  - 條件獨立假設 (Naive Assumption) 與假設違反時的實證表現
  - 高斯分佈假設： $P(x_i|y) \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$
  - 最大後驗機率 (MAP) 決策與二次判別邊界
  
- **實作技術**：
  - scikit-learn `GaussianNB` 類別使用與多模型（DT / RF / GB）精度及毫秒級訓練速度對比
  - 關鍵參數：`var_smoothing` (變異數平滑參數)、`priors` (先驗機率敏感度分析)
  - 機率輸出診斷、決策閾值掃描、機率校準曲線與 Brier Score 改善
  - 特徵分佈檢查與高斯擬合曲線驗證
  - 線上增量學習 (`partial_fit()`) 示範：無需保留歷史樣本即可數學精確收斂
  
- **化工應用案例**：
  - **化工反應成功率極速預測與串流更新（Notebook 實作）**：1,000 筆模擬化學反應數據，展示毫秒級訓練、極低記憶體占用與分批增量更新能力
  - **快速篩選基線模型**：作為複雜模型開發前的基準對照
  - **即時邊緣監控系統**：計算資源與記憶體嚴格受限的線上分類
  
- **演算法特性**：
  - ✅ 優點：訓練與推論速度極快（毫秒級）、記憶體占用極小、原生支援 `partial_fit()` 增量學習、適合多類別與高維資料
  - ❌ 缺點：條件獨立與高斯分佈假設較強、對特徵高度相關或分段非線性互動敏感、機率輸出容易過於極端而需校準

**適合場景**：計算資源受限、串流資料增量更新、需要極速基線模型、多類別分類

---

### 6️⃣ 梯度提升分類器 (Gradient Boosting Classifier)

**檔案**：
- 投影片檔案：[Unit12_Gradient_Boosting_Classifier.pdf](Unit12_Gradient_Boosting_Classifier.pdf)
- 詳解投影片：[Unit12_Gradient_Boosting_Classifier_detail.pdf](Unit12_Gradient_Boosting_Classifier_detail.pdf)
- 講義檔案：[Unit12_Gradient_Boosting_Classifier.md](Unit12_Gradient_Boosting_Classifier.md)
- 程式範例：[Unit12_Gradient_Boosting_Classifier.ipynb](Unit12_Gradient_Boosting_Classifier.ipynb)
- 互動式教學：[Gradient_Boosting_Classifier_Tutorial.html](Tutorial_HTML/Gradient_Boosting_Classifier_Tutorial.html)

**內容重點**：
- **演算法原理**：
  - Boosting vs. Bagging 思想對照：序列訓練多棵弱學習器，每棵樹修正前一棵的負梯度殘差
  - 對數損失函數於函數空間中的梯度下降
  - 學習率縮減 (Shrinkage) 與隨機子採樣 (`subsample`) 正則化
  - 二元對數勝算更新與多元 Softmax 機率轉換
  
- **實作技術**：
  - scikit-learn `GradientBoostingClassifier` 類別使用
  - 關鍵超參數：`n_estimators`、`learning_rate`、`max_depth`、`subsample`、`min_samples_leaf`
  - 使用 `staged_predict` 與 `staged_predict_proba` 監控訓練／測試誤差與過擬合曲線
  - 學習率權衡、Early Stopping 機制與 `GridSearchCV` 調參
  - 特徵重要性比較（MDI vs. Permutation Importance）與 1D / 2D 製程部分依賴圖 (PDP)
  
- **化工應用案例**：
  - **催化反應產率達標預測與操作曲面分析（Notebook 實作）**：2,000 筆模擬催化反應數據（v4.0），比較 DT / RF / GB 效能、探討貝葉斯理論準確率上限並繪製 2D PDP 操作視窗
  - **高精度品質分類**：追求最高分類準確度與 ROC-AUC
  - **複雜多變數決策系統**：自動捕捉操作變數間高階交互作用
  
- **演算法特性**：
  - ✅ 優點：表格型資料分類精度極高、自動特徵選擇、擅長捕捉複雜非線性交互作用、支援機率輸出
  - ❌ 缺點：序列訓練難以並行而耗時較長、樹數過多易過擬合、超參數較多、黑箱特性需搭配 PDP / Permutation / SHAP 解釋

**適合場景**：追求最高分類精度、資料量充足、願意投入調參與過擬合診斷

---

### 7️⃣ 實際案例 1：水質安全分類預測 (Water Quality)

**檔案**：
- 投影片檔案：[Unit12_Example_WaterQuality.pdf](Unit12_Example_WaterQuality.pdf)
- 講義檔案：[Unit12_Example_WaterQuality.md](Unit12_Example_WaterQuality.md)
- 程式範例：[Unit12_Example_WaterQuality.ipynb](Unit12_Example_WaterQuality.ipynb)

**內容重點**：
- **問題背景**：依據 9 項理化水質指標（pH、硬度、總溶解固體、氯胺、硫酸鹽、導電度、有機碳、三鹵甲烷、濁度）判定飲用水是否適合飲用（`Potability`: 0 = 不可飲用, 1 = 可飲用）
- **資料特性**：Kaggle Water Potability 真實水質數據集（3,276 筆樣本、3 個欄位含缺失值、類別不平衡約 61% : 39%）
- **模型比較**：系統性比較 **6 種分類模型**（Logistic Regression、Decision Tree、Random Forest、Gradient Boosting、SVC、Gaussian NB）於準確率、F1-Score、ROC-AUC、PR 曲線與訓練時間的表現
- **關鍵技術**：
  - 缺失值插補、標準化與 EDA 探索分析
  - 四階段優化策略：超參數調優、SMOTE 類別不平衡處理、軟投票模型集成 (`VotingClassifier`) 與 5-Fold 交叉驗證穩定性檢驗
  - 不對稱公共衛生風險與決策閾值優化（在 `1 = Potable` 編碼下，透過提高閾值嚴格控制偽陽性 FP，提升 Specificity 與 Precision）
  - 特徵重要性分析與模型儲存／部署推論函數實作
- **化工相關性**：水處理工程、環境監測、自來水廠 SCADA 供水前篩查與品質控制

---

### 8️⃣ 實際案例 2：電氣設備故障診斷與分類 (Electrical Fault Detection)

**檔案**：
- 投影片檔案：[Unit12_Example_Electrical_Fault_detection_and_classification.pdf](Unit12_Example_Electrical_Fault_detection_and_classification.pdf)
- 講義檔案：[Unit12_Example_Electrical_Fault_detection_and_classification.md](Unit12_Example_Electrical_Fault_detection_and_classification.md)
- 程式範例：[Unit12_Example_Electrical_Fault_detection_and_classification.ipynb](Unit12_Example_Electrical_Fault_detection_and_classification.ipynb)

**內容重點**：
- **問題背景**：三相電力傳輸系統之即時故障檢測與多類別故障診斷
- **資料特性**：Kaggle Electrical Fault Detection and Classification 資料集（`classData.csv`，7,861 筆樣本、無缺失值，含三相電流 $I_a, I_b, I_c$ 與三相電壓 $V_a, V_b, V_c$ 等 6 個原始量測特徵）
- **多標籤轉六類多分類建模**：將四元組二元狀態標籤 `[G, C, B, A]` 映射為 6 種實際故障類別（`Normal`, `LG`, `LL`, `LLG`, `LLL`, `LLLG`）
- **領域知識驅動之特徵工程對比實驗**：
  - **實驗一**：僅使用原始 6 個電氣量測特徵，診斷 `LLL` 與 `LLLG` 易混淆之物理瓶頸
  - **實驗二**：結合電力系統理論建構 7 個非冗餘物理衍生特徵（特別是零序電流 $I_0$ 等，共 13 個特徵），嚴格控制變因驗證準確率與混淆矩陣改善成效
- **模型評估與工業部署**：比較 6 種分類模型之整體準確率、各故障類別 F1-Score、訓練耗時與毫秒級單筆推論延遲，提供高精度雲端診斷與輕量邊緣裝置之部署建議
- **化工相關性**：化工廠公用工程電力保護、製程安全監控、旋轉／電氣設備故障診斷與預測性維護

---

### 9️⃣ 實作練習

**檔案**：[Unit12_Classification_Models_Homework.ipynb](Unit12_Classification_Models_Homework.ipynb)

**練習內容**：
- **核心任務（紅酒品質分類預測）**：載入 Wine Quality 數據集進行 EDA、70% / 30% 資料分割與標準化
- **五模型綜合比較**：建立並訓練 Logistic Regression、Decision Tree、Gradient Boosting、SVC 與 Gaussian NB，製作多指標比較表與視覺化長條圖、混淆矩陣並保存最佳模型 (`joblib` / `pickle`)
- **四項進階加分實驗**：超參數調整、類別不平衡處理 (`class_weight='balanced'` 等)、特徵工程與特徵重要性篩選、硬投票／軟投票集成學習 (`VotingClassifier`)
- **實務思考題**：10 道涵蓋 Precision vs. Recall 權衡、SVM 計算成本限制、跨領域泛化與效能改善策略的工程討論題

---

## 📊 數據集說明

### 1. 水質安全數據 (`data/waterquality/`)
- 來源：Kaggle — Water Potability Dataset
- 檔案：`water_potability.csv`（3,276 筆樣本、9 項水質理化指標與 `Potability` 二元標籤），附 `download_data.py` 與 `generate_sample_data.py`
- 供 `Unit12_Example_WaterQuality.ipynb` 進行完整水質安全二元分類實作

### 2. 電力系統故障數據 (`data/electrical_fault/`)
- 來源：Kaggle — Electrical Fault Detection and Classification (`electrical-fault-detection-and-classification.zip`)
- 檔案：`classData.csv`（7,861 筆樣本、6 個三相電流／電壓特徵與 `[G, C, B, A]` 四元組故障標籤）與 `detect_dataset.csv`
- 供 `Unit12_Example_Electrical_Fault_detection_and_classification.ipynb` 進行 6 類故障診斷與物理特徵工程對比實驗

### 3. 各演算法內建模擬化工數據
- 五份核心分類演算法 Notebook 皆於程式內自動生成對應的模擬化工催化反應數據（無需額外下載外部檔案）：
  - **Logistic Regression**：500 筆模擬催化反應批次操作數據（5 項操作變數）
  - **Decision Tree Classifier**：2,000 筆 v2.0 規則與機率混合模擬反應數據
  - **Support Vector Classification**：500 筆具非線性交互作用與類別不平衡（73% : 27%）之模擬反應數據（同步輸出至 `outputs/P3_Unit12_Support_Vector_Classification/simulated_reaction_data.csv`）
  - **Gaussian Naive Bayes**：1,000 筆 v4.0 模擬化學反應數據
  - **Gradient Boosting Classifier**：2,000 筆 v4.0 模擬催化反應數據

### 4. 課堂作業數據 (`data/winequality/`)
- 作業 Notebook (`Unit12_Classification_Models_Homework.ipynb`) 執行時自動下載紅酒品質分類資料集進行五模型綜合練習

> 各 Notebook 的輸出（訓練模型、視覺化圖檔、比較報表 CSV 與摘要 JSON）儲存於 `outputs/P3_Unit12_*/`（含 `figs/`、`models/`）。

---

## 🌐 互動式教學網頁 (`Tutorial_HTML/`)

提供可於瀏覽器直接開啟的逐步互動式教學網頁，搭配互動圖表、數學推導與程式碼導覽，協助快速理解五大分類演算法：
- [Logistic_Regression_Tutorial.html](Tutorial_HTML/Logistic_Regression_Tutorial.html) — 邏輯迴歸原理、勝算比與決策閾值成本實戰
- [Decision_Tree_Classifier_Tutorial.html](Tutorial_HTML/Decision_Tree_Classifier_Tutorial.html) — 決策樹分類原理、不純度分裂與剪枝實戰
- [Support_Vector_Classification_Tutorial.html](Tutorial_HTML/Support_Vector_Classification_Tutorial.html) — 支持向量分類、核函數與軟間隔實戰
- [Gaussian_Naive_Bayes_Tutorial.html](Tutorial_HTML/Gaussian_Naive_Bayes_Tutorial.html) — 高斯樸素貝氏、機率校準與增量學習實戰
- [Gradient_Boosting_Classifier_Tutorial.html](Tutorial_HTML/Gradient_Boosting_Classifier_Tutorial.html) — 梯度提升分類、過擬合診斷與部分依賴圖實戰

---

## 🎓 分類模型比較與選擇指南

| 模型 | 複雜度 | 可解釋性 | 機率輸出 | 小樣本 | 大數據 | 計算成本 | 適用場景 |
|------|--------|---------|---------|--------|--------|---------|----------|
| **Logistic Regression** | 低 | 極高 | ✅ | ⚠️ | ✅ | 低 | 線性可分、需機率校準與係數解釋 |
| **Decision Tree** | 中 | 極高 | ⚠️ | ⚠️ | ✅ | 低 | 規則萃取、決策透明、邊緣快速推論 |
| **SVC** | 高 | 低 | ⚠️ | ✅ | ❌ | 高 | 中小樣本、高維非線性穩健分類 |
| **Gaussian NB** | 低 | 中 | ✅ | ✅ | ✅ | 極低 | 極速訓練、串流增量學習、多類別基線 |
| **Gradient Boosting** | 極高 | 低 | ✅ | ⚠️ | ✅ | 高 | 追求最高精度與複雜特徵交互建模 |

**選擇建議**：
1. **線性可分且需要係數與機率解釋** → Logistic Regression
2. **需要明確可追溯的決策規則** → Decision Tree Classifier
3. **中小樣本且需要非線性穩健分類** → Support Vector Classification
4. **計算資源受限、需要毫秒級訓練或串流增量更新** → Gaussian Naive Bayes
5. **追求最高分類精度且資料充足** → Gradient Boosting Classifier
6. **不確定時的通用選擇** → Gradient Boosting Classifier (表格型資料通常表現最佳)

**回歸 vs. 分類模型對照**：
| 回歸模型 (Unit10–11) | 對應分類模型 (Unit12) |
|---------------------|---------------------|
| Linear Regression | Logistic Regression |
| Decision Tree Regressor | Decision Tree Classifier |
| SVR | SVC |
| Gradient Boosting Regressor | Gradient Boosting Classifier |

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

### 選用套件
```python
imbalanced-learn >= 0.8.0  # 處理不平衡資料 (SMOTE)
graphviz >= 0.16           # 決策樹視覺化
joblib >= 1.0.0            # 模型儲存與載入
shap >= 0.40.0             # 模型解釋工具
```

---

## 📈 學習路徑建議

### 第一階段：基礎概念建立
1. 閱讀
   - 投影片：[Unit12_Classification_Models_Overview.pdf](Unit12_Classification_Models_Overview.pdf)
   - 講義：[Unit12_Classification_Models_Overview.md](Unit12_Classification_Models_Overview.md)
2. 理解從回歸到分類的轉換邏輯與分類／分群差異
3. 熟悉分類評估指標 (Accuracy、Precision、Recall、Specificity、F1、ROC-AUC、PR-AUC)

### 第二階段：演算法學習與實作
1. **Logistic Regression**（建議最先學習，最基礎）
   - 投影片：[Unit12_Logistic_Regression.pdf](Unit12_Logistic_Regression.pdf) / [詳解版](Unit12_Logistic_Regression_detail.pdf)
   - 講義：[Unit12_Logistic_Regression.md](Unit12_Logistic_Regression.md) / [互動式教學](Tutorial_HTML/Logistic_Regression_Tutorial.html)
   - 執行：[Unit12_Logistic_Regression.ipynb](Unit12_Logistic_Regression.ipynb)
   - 重點掌握：Sigmoid 函數、勝算比解讀、L1/L2 正則化路徑與成本導向決策閾值
   
2. **Decision Tree Classifier**（學習規則型分類）
   - 投影片：[Unit12_Decision_Tree_Classifier.pdf](Unit12_Decision_Tree_Classifier.pdf) / [詳解版](Unit12_Decision_Tree_Classifier_detail.pdf)
   - 講義：[Unit12_Decision_Tree_Classifier.md](Unit12_Decision_Tree_Classifier.md) / [互動式教學](Tutorial_HTML/Decision_Tree_Classifier_Tutorial.html)
   - 執行：[Unit12_Decision_Tree_Classifier.ipynb](Unit12_Decision_Tree_Classifier.ipynb)
   - 重點掌握：Gini / Entropy 分裂準則、預剪枝與 `ccp_alpha` 後剪枝、決策規則萃取與路徑追蹤
   
3. **Gradient Boosting Classifier**（最實用的高精度模型）
   - 投影片：[Unit12_Gradient_Boosting_Classifier.pdf](Unit12_Gradient_Boosting_Classifier.pdf) / [詳解版](Unit12_Gradient_Boosting_Classifier_detail.pdf)
   - 講義：[Unit12_Gradient_Boosting_Classifier.md](Unit12_Gradient_Boosting_Classifier.md) / [互動式教學](Tutorial_HTML/Gradient_Boosting_Classifier_Tutorial.html)
   - 執行：[Unit12_Gradient_Boosting_Classifier.ipynb](Unit12_Gradient_Boosting_Classifier.ipynb)
   - 重點掌握：Boosting 原理、`staged_predict` 過擬合診斷、Early Stopping 與 PDP 解釋
   
4. **Support Vector Classification**（進階：核方法）
   - 投影片：[Unit12_Support_Vector_Classification.pdf](Unit12_Support_Vector_Classification.pdf) / [詳解版](Unit12_Support_Vector_Classification_detail.pdf)
   - 講義：[Unit12_Support_Vector_Classification.md](Unit12_Support_Vector_Classification.md) / [互動式教學](Tutorial_HTML/Support_Vector_Classification_Tutorial.html)
   - 執行：[Unit12_Support_Vector_Classification.ipynb](Unit12_Support_Vector_Classification.ipynb)
   - 重點掌握：大間隔與軟間隔、核函數對比、 $C$ 與 $\gamma$ 調優及 `class_weight='balanced'`
   
5. **Gaussian Naive Bayes**（極速與增量學習分類器）
   - 投影片：[Unit12_Gaussian_Naive_Bayes.pdf](Unit12_Gaussian_Naive_Bayes.pdf) / [詳解版](Unit12_Gaussian_Naive_Bayes_detail.pdf)
   - 講義：[Unit12_Gaussian_Naive_Bayes.md](Unit12_Gaussian_Naive_Bayes.md) / [互動式教學](Tutorial_HTML/Gaussian_Naive_Bayes_Tutorial.html)
   - 執行：[Unit12_Gaussian_Naive_Bayes.ipynb](Unit12_Gaussian_Naive_Bayes.ipynb)
   - 重點掌握：貝氏定理、機率校準、 `var_smoothing` / `priors` 調整與 `partial_fit()` 增量學習

### 第三階段：實際案例學習
1. **水質安全分類預測案例**
   - 投影片：[Unit12_Example_WaterQuality.pdf](Unit12_Example_WaterQuality.pdf)
   - 講義：[Unit12_Example_WaterQuality.md](Unit12_Example_WaterQuality.md)
   - 執行：[Unit12_Example_WaterQuality.ipynb](Unit12_Example_WaterQuality.ipynb)
   - 學習缺失值處理、6 模型比較、SMOTE、Voting 集成與安全導向閾值調整
   
2. **電氣設備故障診斷與分類案例**
   - 投影片：[Unit12_Example_Electrical_Fault_detection_and_classification.pdf](Unit12_Example_Electrical_Fault_detection_and_classification.pdf)
   - 講義：[Unit12_Example_Electrical_Fault_detection_and_classification.md](Unit12_Example_Electrical_Fault_detection_and_classification.md)
   - 執行：[Unit12_Example_Electrical_Fault_detection_and_classification.ipynb](Unit12_Example_Electrical_Fault_detection_and_classification.ipynb)
   - 學習多標籤轉 6 類多分類、物理衍生特徵工程對比實驗、混淆矩陣與即時推論權衡

### 第四階段：綜合應用與練習
1. 完成 [Unit12_Classification_Models_Homework.ipynb](Unit12_Classification_Models_Homework.ipynb)
2. 比較五種分類模型在紅酒品質數據集上的表現與訓練時間
3. 練習超參數調整、類別不平衡處理、特徵工程與投票集成學習
4. 嘗試將分類模型與決策閾值設計應用於自己的化工數據

---

## 🔍 化工領域核心應用

### 1. 產品品質檢測與分級 ⭐
- **目標**：根據製程參數或產品檢測結果判定是否合格或分級（A / B / C / D）
- **模型建議**：
  - 簡單線性決策 → Logistic Regression
  - 需要可解釋規則 → Decision Tree Classifier
  - 追求最高精度 → Gradient Boosting Classifier
- **關鍵技術**：
  - 誤判成本考量（Type I vs. Type II Error）
  - 閾值調整 (Threshold Tuning)
  - 線上部署與即時檢測

### 2. 製程安全監控與預警
- **目標**：即時識別製程是否處於安全／警告／危險狀態
- **模型建議**：Decision Tree (可解釋) 或 Gradient Boosting (精度)
- **關鍵技術**：
  - 多類別分類（正常／警告／危險）
  - 高召回率或高特異度優先（依正類編碼避免漏報危險狀態）
  - 誤報代價與漏報代價權衡

### 3. 設備故障診斷與類型識別 ⭐
- **目標**：根據電氣與製程感測器數據識別設備是否故障及具體故障類型
- **模型建議**：
  - 結合領域物理特徵之多類別分類
  - Decision Tree / Gaussian NB (邊緣毫秒級推論) 或 Gradient Boosting / Random Forest (高精度)
- **關鍵技術**：
  - 領域知識驅動之物理特徵工程（如三相系統零序電流與不平衡度）
  - 多類別混淆矩陣分析
  - 預測性維護策略

### 4. 反應成功率預測與操作建議
- **目標**：預測給定操作條件下反應成功的機率
- **模型建議**：Logistic Regression (提供機率與勝算比解釋) 或 Gradient Boosting (搭配 PDP 分析操作視窗)
- **關鍵技術**：
  - 機率校準 (Probability Calibration)
  - 特徵係數與部分依賴圖解讀
  - 操作條件最佳化建議

### 5. 化學品危害分類
- **目標**：根據化學結構或性質預測危害類別（易燃、腐蝕、毒性等）
- **模型建議**：Gradient Boosting (多標籤分類)
- **關鍵技術**：
  - 分子特徵工程 (Molecular Fingerprints)
  - 多標籤分類框架
  - QSAR (Quantitative Structure-Activity Relationship) 建模

---

## 📝 評估指標總結

### 二元分類指標
- **準確率 (Accuracy)**： $\frac{\mathrm{TP} + \mathrm{TN}}{\mathrm{TP} + \mathrm{TN} + \mathrm{FP} + \mathrm{FN}}$ ，所有預測正確的比例
- **精確率 (Precision)**： $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$ ，預測為正類中真正為正類的比例
- **召回率 (Recall / Sensitivity)**： $\frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}$ ，真實正類中被正確預測的比例
- **特異度 (Specificity / TNR)**： $\frac{\mathrm{TN}}{\mathrm{TN} + \mathrm{FP}}$ ，真實負類中被正確攔截的比例
- **F1-Score**： $2 \times \frac{\mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$ ，精確率與召回率的調和平均
- **ROC-AUC / PR-AUC**：分別衡量跨閾值排序區分能力與不平衡場景下的精確-召回表現
- **Log Loss / Brier Score**：衡量預測機率的校準品質與不確定性準確度

### 多類別分類指標
- **Macro-average**：每個類別單獨計算指標後平均（類別等權）
- **Micro-average**：合併所有類別後統一計算（樣本等權）
- **Weighted-average**：按類別樣本數加權平均

### 化工實務評估考量
- **誤判成本**：Type I Error (False Positive) vs. Type II Error (False Negative) 的相對成本
- **決策閾值調整**：根據正類編碼與風險成本調整分類閾值（如安全優先或降低漏報）
- **模型可解釋性**：監管合規要求或現場操作人員理解需求
- **即時性**：線上保護繼電器與即時監控系統的毫秒級響應要求

---

## 🚀 進階學習方向

完成本單元後，可以進一步探索：

1. **集成學習進階**：Random Forest、XGBoost、LightGBM、CatBoost (Unit13)
2. **深度學習分類**：多層神經網絡 (MLP)、卷積神經網絡 (CNN)
3. **不平衡學習**：SMOTE、ADASYN、Cost-Sensitive Learning
4. **多標籤分類**：One-vs-Rest、Classifier Chains
5. **異常檢測**：One-Class SVM、Isolation Forest (Part_2)
6. **模型解釋工具**：SHAP、LIME、Partial Dependence Plots (PDP)

---

## 📚 參考資源

### 教科書
1. *An Introduction to Statistical Learning* by James, Witten, Hastie, Tibshirani (第 4 章)
2. *The Elements of Statistical Learning* by Hastie, Tibshirani, Friedman (第 4, 12 章)
3. *Pattern Recognition and Machine Learning* by Christopher Bishop (第 4 章)

### 線上資源
- [scikit-learn Classification 官方文件](https://scikit-learn.org/stable/supervised_learning.html#supervised-learning)
- [Confusion Matrix, Precision, Recall 完全解析](https://towardsdatascience.com/)
- [Handling Imbalanced Datasets](https://www.analyticsvidhya.com/)

### 化工領域應用論文
- 製程故障診斷的機器學習方法
- 產品品質分類的智慧系統
- 安全監控的預警模型

---

## ✍️ 課後習題提示

1. **模型比較**：在同一數據集上比較五種分類模型的 Accuracy、F1、ROC-AUC 與訓練時間
2. **混淆矩陣分析**：繪製並解讀混淆矩陣，識別模型最常混淆的類別與弱點
3. **閾值調整**：嘗試調整分類閾值以平衡精確率、召回率與誤判總成本
4. **不平衡處理**：使用 SMOTE 或 `class_weight='balanced'` 處理類別不平衡問題
5. **化工應用**：將分類模型應用於實際化工數據，解讀特徵重要性、勝算比與決策規則

---

## 📞 技術支援

如有疑問或需要協助，歡迎透過以下方式聯繫：
- 課程討論區
- 指導教授 Office Hour
- 課程助教

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit12 分類模型 (Classification Models)
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-24

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
