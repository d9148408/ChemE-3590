# Unit 11: 高斯過程回歸 (Gaussian Process Regression)

**課程名稱**：AI 在化工上之應用 (ChemE 3590)  
**課程代碼**：ChemE 3590  
**授課教師**：莊曜禎 助理教授  
**單元主題**：高斯過程回歸模型  
**適用對象**：化學工程學系學生  

---

## 學習目標

完成本單元後，學生將能夠：

1. 理解高斯過程 (Gaussian Process) 的基本概念與數學原理
2. 掌握核函數 (Kernel Functions) 在高斯過程中的關鍵作用
3. 使用 `sklearn.gaussian_process.GaussianProcessRegressor` 建立預測模型
4. 理解並應用 GPR 的不確定性量化 (Uncertainty Quantification) 能力
5. 學習 GPR 的超參數優化方法
6. 應用 GPR 於化工製程優化與小樣本學習問題
7. 比較 GPR 與其他回歸模型的優劣勢

---

## 1. 高斯過程回歸簡介

### 1.1 什麼是高斯過程回歸？

**高斯過程回歸 (Gaussian Process Regression, GPR)** 是一種基於貝葉斯理論的非參數回歸方法。與傳統回歸模型不同，GPR 不假設函數的具體形式，而是**直接對函數本身建立機率分佈**。

**核心概念**：
- **高斯過程**：函數的機率分佈，任意有限點的函數值服從聯合高斯分佈
- **先驗分佈**：透過均值函數和核函數定義對函數的初始信念
- **後驗分佈**：結合觀測資料更新對函數的信念
- **不確定性量化**：提供預測值及其信賴區間

**工作原理**：
```
高斯過程定義：
f(x) ~ GP(m(x), k(x, x'))

其中：
- m(x)：均值函數（通常設為 0）
- k(x, x')：核函數（協方差函數）

給定訓練資料 D = {(xᵢ, yᵢ)}：
- 先驗：p(f)
- 似然：p(y|f)
- 後驗：p(f|y) ∝ p(y|f) × p(f)

預測新點 x*：
- 預測均值：μ(x*)
- 預測方差：σ²(x*) → 提供不確定性資訊
```

### 1.2 為什麼需要 GPR？

**傳統回歸方法的限制**：
- **固定函數形式**：需要事先假設模型結構（線性、多項式等）
- **缺乏不確定性量化**：只提供點估計，無法評估預測可信度
- **小樣本性能差**：資料稀少時容易過擬合或欠擬合
- **難以結合先驗知識**：無法有效利用領域專家經驗

**GPR 的優勢**：
- **非參數方法 (Non-parametric)**：自動學習函數形狀，無需指定形式
- **不確定性量化 (Uncertainty Quantification)**：提供預測信賴區間
- **小樣本友善 (Small Data Efficiency)**：少量資料即可有效建模
- **靈活的先驗設定**：透過核函數編碼領域知識
- **貝葉斯框架**：自然地結合先驗與觀測資料

### 1.3 GPR vs 其他回歸模型

| 特性 | 線性回歸 | SVR | 隨機森林 | GPR |
|------|---------|-----|---------|-----|
| **非線性建模** | ✗ | ✓ | ✓ | ✓ |
| **不確定性量化** | △ (需額外計算) | ✗ | △ (基於預測分散) | ✓ (天然支援) |
| **小樣本性能** | ○ | ✓ | △ | ✓✓✓ |
| **外推能力** | ○ | ✗ | ✗ | ○ (取決於核函數) |
| **訓練速度** | 快 | 慢 | 快 | 極慢 (O(N³)) |
| **可解釋性** | 高 | 低 | 中 | 中 (透過核函數) |
| **超參數調整** | 簡單 | 複雜 | 中等 | 中等 |
| **適用資料規模** | 大 | 中 | 大 | 小到中 (N < 10,000) |

**註**：✓ = 優秀，○ = 良好，△ = 一般，✗ = 較差

### 1.4 化工領域應用案例

| 應用領域 | 預測目標 | 為何選擇 GPR |
|---------|---------|-------------|
| **製程優化** | 最佳操作條件 | 小樣本、不確定性量化、主動學習 |
| **配方設計** | 材料性質 | 高維空間、昂貴實驗、序貫優化 |
| **反應動力學** | 反應速率常數 | 稀疏資料、物理約束整合 |
| **品質預測** | 產品性質變異 | 信賴區間、風險評估 |
| **故障診斷** | 異常偵測 | 不確定性量化、決策支援 |
| **感測器校正** | 修正量測誤差 | 小樣本、平滑插值 |

**典型化工應用場景**：
- **昂貴實驗**：每個資料點成本高（時間、金錢、資源）
- **黑箱系統**：物理機制不明確或過於複雜
- **需要信賴區間**：用於決策支援和風險管理
- **序貫優化**：透過不確定性指導下一步實驗

---

## 2. 高斯過程的數學原理

### 2.1 高斯過程定義

**定義**：高斯過程是函數的機率分佈，使得任意有限點的函數值服從聯合高斯分佈。

$$
f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))
$$

其中：
- $m(\mathbf{x}) = \mathbb{E}[f(\mathbf{x})]$ ：均值函數
- $k(\mathbf{x}, \mathbf{x}') = \mathbb{E}[(f(\mathbf{x}) - m(\mathbf{x}))(f(\mathbf{x}') - m(\mathbf{x}'))]$ ：核函數（協方差函數）

**直觀理解**：
- 高斯過程是無限維的高斯分佈
- 可以想像成「函數的分佈」而非「參數的分佈」
- 核函數定義函數值之間的相關性

**有限維邊際分佈**：
對於任意有限點集 $\mathbf{X} = [\mathbf{x}_1, \ldots, \mathbf{x}_N]^T$ ，函數值向量 $\mathbf{f} = [f(\mathbf{x}_1), \ldots, f(\mathbf{x}_N)]^T$ 服從多變量高斯分佈：

$$
\mathbf{f} \sim \mathcal{N}(\mathbf{m}, \mathbf{K})
$$

其中：
- $\mathbf{m} = [m(\mathbf{x}_1), \ldots, m(\mathbf{x}_N)]^T$
- $\mathbf{K}_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$ （協方差矩陣）

### 2.2 從先驗到後驗

**先驗分佈**：
在觀測資料前，對函數的初始信念：

$$
f(\mathbf{x}) \sim \mathcal{GP}(0, k(\mathbf{x}, \mathbf{x}'))
$$

通常假設 $m(\mathbf{x}) = 0$ （零均值先驗），因為均值可被資料學習。

**觀測模型**：
實際觀測包含噪聲：

$$
y = f(\mathbf{x}) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_n^2)
$$

**聯合分佈**：
訓練點 $\mathbf{X}$ 和測試點 $\mathbf{X}_*$ 的聯合先驗分佈：

$$
\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\left(\mathbf{0}, \begin{bmatrix} \mathbf{K} + \sigma_n^2\mathbf{I} & \mathbf{K}_* \\ \mathbf{K}_*^T & \mathbf{K}_{**} \end{bmatrix}\right)
$$

其中：
- $\mathbf{K} = k(\mathbf{X}, \mathbf{X})$ ：訓練點自協方差
- $\mathbf{K}_* = k(\mathbf{X}, \mathbf{X}_*)$ ：訓練點與測試點協方差
- $\mathbf{K}_{**} = k(\mathbf{X}_*, \mathbf{X}_*)$ ：測試點自協方差

**後驗預測分佈**：
條件於觀測資料 $\mathbf{y}$ ，測試點 $\mathbf{f}_*$ 的後驗分佈：

$$
\mathbf{f}_* | \mathbf{X}, \mathbf{y}, \mathbf{X}_* \sim \mathcal{N}(\boldsymbol{\mu}_*, \boldsymbol{\Sigma}_*)
$$

**預測均值**：

$$
\boldsymbol{\mu}_* = \mathbf{K}_*^T (\mathbf{K} + \sigma_n^2\mathbf{I})^{-1} \mathbf{y}
$$

**預測方差**：

$$
\boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{K}_*^T (\mathbf{K} + \sigma_n^2\mathbf{I})^{-1} \mathbf{K}_*
$$

**關鍵洞察**：
- 預測均值是訓練標籤的加權組合
- 預測方差反映預測的不確定性
- 離訓練點越遠，不確定性越高

### 2.3 核函數 (Kernel Functions)

核函數是 GPR 的核心，定義函數的平滑性、週期性等特性。

**1. 平方指數核 (Squared Exponential / RBF Kernel)**

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\ell^2}\right)
$$

- **特性**：無限可微、極度平滑
- **參數**：
  - $\sigma_f^2$ ：訊號方差（輸出尺度）
  - $\ell$ ：長度尺度（影響範圍）
- **適用**：大多數平滑函數

**2. Matérn 核**

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \frac{2^{1-\nu}}{\Gamma(\nu)} \left(\sqrt{2\nu}\frac{r}{\ell}\right)^\nu K_\nu\left(\sqrt{2\nu}\frac{r}{\ell}\right)
$$

其中 $r = \|\mathbf{x} - \mathbf{x}'\|$ ， $K_\nu$ 是修正貝塞爾函數。

- **特性**：可調控平滑度
- **參數**： $\nu$ 控制可微階數
  - $\nu = 1/2$ ：不可微（絕對指數）
  - $\nu = 3/2$ ：一次可微
  - $\nu = 5/2$ ：二次可微
  - $\nu \to \infty$ ：等同 RBF
- **適用**：真實系統（通常非完全平滑）

**3. 有理二次核 (Rational Quadratic Kernel)**

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \left(1 + \frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\alpha\ell^2}\right)^{-\alpha}
$$

- **特性**：不同尺度 RBF 核的混合
- **參數**： $\alpha$ 控制尺度混合權重
- **適用**：多尺度現象

**4. 週期核 (Periodic Kernel)**

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{2\sin^2(\pi|\mathbf{x} - \mathbf{x}'|/p)}{\ell^2}\right)
$$

- **特性**：捕捉週期性
- **參數**： $p$ 是週期
- **適用**：季節性、循環過程

**5. 核函數組合**

核函數可透過加法和乘法組合：

**加法**：捕捉多種特性的疊加

$$
k(\mathbf{x}, \mathbf{x}') = k_1(\mathbf{x}, \mathbf{x}') + k_2(\mathbf{x}, \mathbf{x}')
$$

例：平滑趨勢 + 週期波動

**乘法**：捕捉特性的調變

$$
k(\mathbf{x}, \mathbf{x}') = k_1(\mathbf{x}, \mathbf{x}') \times k_2(\mathbf{x}, \mathbf{x}')
$$

例：局部週期性

**6. 各向異性 ARD 核 (Automatic Relevance Determination) 與白雜訊核**

在多變數化工製程中，溫度、壓力與觸媒用量對轉化率的敏感度差異極大。**ARD 核**為每個輸入維度 $d$ 獨立配置專屬長度尺度 $\ell_d$ ：

$$
k_{\mathrm{ARD}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{1}{2} \sum_{d=1}^{D} \frac{(x_d - x'_d)^2}{\ell_d^2}\right) + \sigma_n^2 \delta(\mathbf{x}, \mathbf{x}')
$$

- **ARD 物理意義**：長度尺度 $\ell_d$ 越小，表示該變數微小變化即造成輸出顯著變動（敏感度高）； $\ell_d$ 越大則表示該變數在廣大區間內影響平緩或已達飽和。
- **顯式白雜訊核 (`WhiteKernel`)**：透過 $\sigma_n^2 \delta(\mathbf{x}, \mathbf{x}')$ 讓邊際似然自動學習真實量測雜訊方差，取代人工猜測固定 `alpha` 值。

### 2.4 超參數優化

**邊際似然 (Marginal Likelihood)**

GPR 的超參數 $\boldsymbol{\theta}$ （包含核函數參數和噪聲方差）透過最大化邊際似然來優化：

$$
\log p(\mathbf{y}|\mathbf{X}, \boldsymbol{\theta}) = -\frac{1}{2}\mathbf{y}^T\mathbf{K}_y^{-1}\mathbf{y} - \frac{1}{2}\log|\mathbf{K}_y| - \frac{N}{2}\log(2\pi)
$$

其中 $\mathbf{K}_y = \mathbf{K} + \sigma_n^2\mathbf{I}$

**三個項的解釋**：
1. **資料擬合項**： $-\frac{1}{2}\mathbf{y}^T\mathbf{K}_y^{-1}\mathbf{y}$ （懲罰與資料不符的模型）
2. **複雜度懲罰**： $-\frac{1}{2}\log|\mathbf{K}_y|$ （偏好簡單模型）
3. **常數項**： $-\frac{N}{2}\log(2\pi)$

**優化方法**：
- **梯度下降**：計算 $\frac{\partial \log p(\mathbf{y}|\mathbf{X}, \boldsymbol{\theta})}{\partial \boldsymbol{\theta}}$
- **L-BFGS-B**：有界優化（常用於 sklearn）
- **多次隨機初始化**：避免局部最優

---

## 3. GPR 的關鍵特性

### 3.1 不確定性量化

**預測區間的意義**：

GPR 提供兩種不確定性：

**1. 認知不確定性 (Epistemic Uncertainty)**
- 來源：資料不足
- 特徵：可透過增加資料減少
- 表現：訓練點附近低，遠離訓練點時高

**2. 隨機不確定性 (Aleatoric Uncertainty)**
- 來源：固有噪聲 $\sigma_n^2$
- 特徵：無法透過增加資料消除
- 表現：恆定的噪聲水平

**信賴區間**：

95% 信賴區間：

$$
[\mu(\mathbf{x}_*) - 1.96\sigma(\mathbf{x}_*), \mu(\mathbf{x}_*) + 1.96\sigma(\mathbf{x}_*)]
$$

**化工應用**：
- **製程優化**：選擇高預測值且低不確定性的操作條件
- **風險評估**：評估最壞情況
- **主動學習**：在高不確定性區域增加實驗

### 3.2 小樣本學習能力

**為何 GPR 適合小樣本？**

1. **貝葉斯框架**：
   - 透過先驗正則化，避免過擬合
   - 自動平衡資料擬合與模型複雜度

2. **核技巧**：
   - 隱式高維映射
   - 無需大量資料估計大量參數

3. **邊際似然優化**：
   - 自動調整模型複雜度
   - 防止過度擬合小樣本

**實驗設計應用**：
- **初始樣本**：僅需 5-10 個點即可建立初步模型
- **序貫優化**：根據不確定性指導新實驗
- **預算限制**：最大化有限實驗的資訊增益

### 3.3 核函數的選擇與解釋

**核函數選擇策略**：

1. **初步探索**：
   - 預設使用 **RBF 核**（最通用）
   - 或 **Matérn 3/2 核**（更真實）

2. **領域知識整合**：
   - **週期性系統**：使用週期核或加法組合
   - **多尺度現象**：使用有理二次核
   - **已知平滑度**：選擇適當的 Matérn $\nu$

3. **模型比較**：
   - 比較不同核函數的邊際似然
   - 使用交叉驗證評估預測性能

**核函數參數的物理意義**：

| 參數 | 符號 | 物理意義 | 化工例子 |
|------|------|---------|---------|
| **長度尺度** | $\ell$ | 輸入變化多少導致輸出顯著變化 | 溫度變化 10°C 對產率的影響範圍 |
| **訊號方差** | $\sigma_f^2$ | 函數值的典型變異幅度 | 產率可能的變動範圍 |
| **噪聲方差** | $\sigma_n^2$ | 量測誤差的大小 | 分析儀器的精度 |

---

## 4. 使用 scikit-learn 實作 GPR

### 4.1 基本使用流程

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import numpy as np

# 1. 資料準備
X_train = np.array([[1.0], [3.0], [5.0], [6.0], [8.0]])
y_train = np.array([3.0, 1.5, 4.0, 3.5, 5.0])
X_test = np.linspace(0, 10, 100).reshape(-1, 1)

# 2. 定義核函數
kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))

# 3. 建立 GPR 模型
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=10,  # 多次隨機初始化
    alpha=1e-6,               # 噪聲水平（或正則化）
    normalize_y=True          # 標準化目標變數
)

# 4. 訓練模型
gpr.fit(X_train, y_train)

# 5. 預測（包含不確定性）
y_pred, y_std = gpr.predict(X_test, return_std=True)

# 6. 檢視優化後的超參數
print("優化後核函數:", gpr.kernel_)
print("對數邊際似然:", gpr.log_marginal_likelihood(gpr.kernel_.theta))

# 7. 95% 信賴區間
y_lower = y_pred - 1.96 * y_std
y_upper = y_pred + 1.96 * y_std
```

### 4.2 核函數定義與組合

**常用核函數**：

```python
from sklearn.gaussian_process.kernels import (
    RBF, Matern, RationalQuadratic, ExpSineSquared,
    ConstantKernel as C, WhiteKernel
)

# 1. RBF 核 (預設推薦)
kernel_rbf = C(1.0) * RBF(length_scale=1.0)

# 2. Matérn 核 (更真實的假設)
kernel_matern = C(1.0) * Matern(length_scale=1.0, nu=2.5)

# 3. 有理二次核 (多尺度)
kernel_rq = C(1.0) * RationalQuadratic(length_scale=1.0, alpha=1.0)

# 4. 週期核
kernel_periodic = C(1.0) * ExpSineSquared(
    length_scale=1.0, 
    periodicity=1.0
)

# 5. 加入白噪聲核（顯式噪聲建模）
kernel_with_noise = C(1.0) * RBF(1.0) + WhiteKernel(noise_level=1.0)
```

**核函數組合**：

```python
# 1. 加法：趨勢 + 週期
kernel_trend_periodic = (
    C(1.0) * RBF(10.0) +          # 長期趨勢
    C(1.0) * ExpSineSquared(1.0, periodicity=1.0)  # 週期波動
)

# 2. 乘法：局部週期
kernel_local_periodic = (
    C(1.0) * RBF(10.0) *          # 包絡函數
    ExpSineSquared(1.0, periodicity=1.0)  # 週期性
)

# 3. 多維各向異性核
from sklearn.gaussian_process.kernels import RBF
kernel_anisotropic = C(1.0) * RBF(length_scale=[1.0, 2.0, 0.5])
```

**超參數邊界設定**：

```python
# 設定搜尋範圍
kernel = C(
    constant_value=1.0,
    constant_value_bounds=(1e-3, 1e3)  # 訊號方差範圍
) * RBF(
    length_scale=1.0,
    length_scale_bounds=(1e-2, 1e2)    # 長度尺度範圍
)
```

### 4.3 重要參數設定

**`GaussianProcessRegressor` 關鍵參數**：

| 參數 | 預設值 | 說明 | 建議設定 |
|------|--------|------|---------|
| `kernel` | `RBF()` | 核函數 | 根據問題選擇 |
| `alpha` | `1e-10` | 噪聲水平或正則化 | 已知噪聲：設為 $\sigma_n^2$ <br> 數值穩定：`1e-6` 到 `1e-3` |
| `n_restarts_optimizer` | `0` | 優化器重啟次數 | 設為 `10` 以上 |
| `normalize_y` | `False` | 是否標準化目標變數 | 建議 `True` |
| `optimizer` | `'fmin_l_bfgs_b'` | 優化方法 | 通常保持預設 |

**`alpha` 參數詳解**：

```python
# 1. 顯式噪聲建模（推薦）
kernel = C(1.0) * RBF(1.0) + WhiteKernel(noise_level=0.1)
gpr = GaussianProcessRegressor(kernel=kernel, alpha=0)

# 2. 使用 alpha 作為固定噪聲
gpr = GaussianProcessRegressor(
    kernel=C(1.0) * RBF(1.0),
    alpha=0.1  # 相當於 σ_n^2 = 0.1
)

# 3. 僅用於數值穩定（無噪聲假設）
gpr = GaussianProcessRegressor(
    kernel=C(1.0) * RBF(1.0),
    alpha=1e-10  # 極小值防止矩陣奇異
)
```

### 4.4 模型評估與診斷

**1. 評估指標**：

```python
from sklearn.metrics import (
    mean_squared_error, r2_score, 
    mean_absolute_error
)

y_pred, y_std = gpr.predict(X_test, return_std=True)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'RMSE: {rmse:.4f}')
print(f'MAE: {mae:.4f}')
print(f'R²: {r2:.4f}')
```

**2. 標準化預測誤差 (Standardized Residuals)**：

```python
# 計算標準化殘差
residuals = y_test - y_pred
standardized_residuals = residuals / y_std

# 檢查是否符合 N(0, 1)
print(f'標準化殘差均值: {np.mean(standardized_residuals):.3f} (應接近 0)')
print(f'標準化殘差標準差: {np.std(standardized_residuals):.3f} (應接近 1)')
```

**3. 不確定性校準 (Uncertainty Calibration)**：

```python
# 計算實際落在信賴區間內的比例
in_interval = np.sum(
    (y_test >= y_pred - 1.96*y_std) & 
    (y_test <= y_pred + 1.96*y_std)
) / len(y_test)

print(f'95% 信賴區間涵蓋率: {in_interval*100:.1f}% (理論值 95%)')
```

**4. 對數邊際似然**：

```python
# 不同核函數的比較
kernels = {
    'RBF': C(1.0) * RBF(1.0),
    'Matérn 3/2': C(1.0) * Matern(1.0, nu=1.5),
    'Matérn 5/2': C(1.0) * Matern(1.0, nu=2.5)
}

for name, kernel in kernels.items():
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
    gpr.fit(X_train, y_train)
    lml = gpr.log_marginal_likelihood_value_
    print(f'{name:15s} - LML: {lml:.2f}')
```

### 4.5 視覺化技巧

**1. 基本預測圖**：

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

# 訓練點
plt.scatter(X_train, y_train, c='red', s=50, zorder=10, label='Training data')

# 預測均值
plt.plot(X_test, y_pred, 'b-', label='Prediction')

# 95% 信賴區間
plt.fill_between(
    X_test.ravel(), 
    y_pred - 1.96*y_std, 
    y_pred + 1.96*y_std,
    alpha=0.3, label='95% confidence'
)

plt.xlabel('Input')
plt.ylabel('Output')
plt.legend()
plt.title('Gaussian Process Regression')
plt.show()
```

**2. 不確定性演化圖**：

```python
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# 預測均值與信賴區間
ax1.scatter(X_train, y_train, c='red', s=50, zorder=10)
ax1.plot(X_test, y_pred, 'b-')
ax1.fill_between(X_test.ravel(), 
                 y_pred - 1.96*y_std, 
                 y_pred + 1.96*y_std, alpha=0.3)
ax1.set_ylabel('Prediction')
ax1.legend(['Training data', 'Mean', '95% CI'])

# 預測標準差
ax2.plot(X_test, y_std, 'g-')
ax2.axvline(X_train.min(), color='r', linestyle='--', alpha=0.5)
ax2.axvline(X_train.max(), color='r', linestyle='--', alpha=0.5)
ax2.fill_between(X_test.ravel(), 0, y_std, alpha=0.3)
ax2.set_xlabel('Input')
ax2.set_ylabel('Std Dev')
ax2.legend(['Uncertainty', 'Data range'])

plt.tight_layout()
plt.show()
```

**3. 核函數視覺化**：

```python
# 顯示核函數矩陣
from sklearn.gaussian_process.kernels import RBF

kernel = RBF(length_scale=1.0)
X_demo = np.linspace(0, 5, 50).reshape(-1, 1)
K = kernel(X_demo)

plt.figure(figsize=(8, 6))
plt.imshow(K, cmap='viridis', interpolation='nearest')
plt.colorbar(label='Covariance')
plt.title('Kernel Matrix Visualization')
plt.xlabel('Sample index')
plt.ylabel('Sample index')
plt.show()
```

---

## 5. 化工領域完整案例：觸媒反應優化

### 5.1 問題描述

**背景**：某新型觸媒的反應活性測試實驗成本高昂（每個實驗需 2 天及 NT$ 10,000）。我們希望使用 GPR 建立反應活性預測模型，並利用不確定性量化指導後續實驗，以最少實驗次數找到最佳操作條件。

**實驗變數**：
- `Temperature`：反應溫度 (°C), 範圍 [100, 300]
- `Pressure`：反應壓力 (bar), 範圍 [1, 50]
- `Catalyst_Loading`：觸媒用量 (wt%), 範圍 [0.5, 5.0]

**目標變數**：
- `Conversion`：轉化率 (%), 範圍 [0, 100]

**物理背景**：
- 溫度影響反應速率（Arrhenius 關係）
- 壓力影響平衡轉化率
- 觸媒用量影響活性位點數量
- 存在最佳操作視窗（過高溫度可能導致觸媒失活）

**優化目標**：
1. 用最少實驗建立準確預測模型
2. 提供預測的信賴區間
3. 識別高轉化率且低不確定性的操作條件
4. 指導下一步實驗設計

### 5.2 資料生成與探索

#### 5.2.1 實驗設計

使用**拉丁超立方採樣 (Latin Hypercube Sampling, LHS)** 在三維參數空間中生成 100 個實驗點，確保樣本均勻覆蓋整個參數範圍：

- `Temperature`: [100, 300] °C
- `Pressure`: [1, 50] bar
- `Catalyst_Loading`: [0.5, 5.0] wt%

LHS 相較於隨機採樣的優勢：
- 確保每個維度都有均勻的分層覆蓋
- 避免樣本聚集，提高空間填充效率
- 減少所需樣本數即可獲得良好的參數空間表徵

#### 5.2.2 資料統計

**轉化率統計摘要**：

| 統計量 | 數值 (%) |
|--------|----------|
| 樣本數 | 100 |
| 平均值 | 71.89 |
| 標準差 | 14.31 |
| 最小值 | 38.86 |
| 25% 分位數 | 60.27 |
| 50% 分位數 (中位數) | 71.27 |
| 75% 分位數 | 84.99 |
| 最大值 | 98.20 |

**資料特性**：
- 轉化率範圍：38.86% - 98.20%，無資料截斷問題
- 分佈相對均勻，標準差 14.31% 顯示適度變異性
- 中位數 (71.27%) 與平均值 (71.89%) 接近，顯示分佈對稱

**樣本示例**（前 10 筆資料）：

| Temperature (°C) | Pressure (bar) | Catalyst_Loading (wt%) | Conversion (%) |
|------------------|----------------|------------------------|----------------|
| 196.5 | 41.0 | 3.16 | 91.73 |
| 242.6 | 20.6 | 1.27 | 83.18 |
| 214.5 | 36.9 | 4.09 | 95.88 |
| 183.1 | 25.3 | 3.38 | 88.48 |
| 176.7 | 6.5 | 3.09 | 68.79 |
| 115.5 | 46.8 | 1.26 | 56.37 |
| 124.3 | 10.5 | 1.32 | 56.74 |
| 211.3 | 30.4 | 3.79 | 95.13 |
| 246.4 | 49.4 | 3.76 | 88.93 |
| 147.9 | 8.3 | 1.01 | 55.98 |

#### 5.2.3 視覺化探索

**圖 1：特徵分佈直方圖**

![特徵分佈](outputs/P3_Unit11_Gaussian_Process_Regression/figs/01_feature_distributions.png)

*圖 1. 四個變數的分佈直方圖。LHS 確保 `Temperature`、 `Pressure` 與 `Catalyst_Loading` 三個輸入特徵均勻分佈； `Conversion` 呈現自然的反應活性分佈（均值 $71.89\%$ 、標準差 $14.31\%$ ），範圍涵蓋 $38.86\%$ – $98.20\%$ 。*

**圖 2：變數關係散點矩陣**

![散點矩陣](outputs/P3_Unit11_Gaussian_Process_Regression/figs/02_scatter_matrix.png)

*圖 2. 變數間的兩兩關係散點圖與對角線核密度估計 (KDE)。關鍵物理觀察：(1) `Temperature` 與 `Conversion` 呈現**明顯的倒 U 型非線性峰值**（在約 $215$ – $225\ ^\circ\mathrm{C}$ 達最大活性，超過 $275\ ^\circ\mathrm{C}$ 後因觸媒高溫失活而轉化率驟降）；(2) `Pressure` 與 `Conversion` 呈正相關遞減飽和趨勢；(3) `Catalyst_Loading` 在低用量區提升顯著，高用量區逐漸飽和。*

**完整程式碼實作請參考 Jupyter Notebook 檔案 `Unit11_Gaussian_Process_Regression.ipynb`。**

### 5.3 GPR 模型建立與雜訊正則化分析

#### 5.3.1 資料切分與標準化

- **訓練集 / 測試集切分比例**：75% / 25%（訓練集 75 筆、測試集 25 筆，`random_state = 42`）
- **特徵與目標標準化**：僅以訓練集擬合 `StandardScaler` 分別標準化輸入特徵 $\mathbf{X}$ 與目標變數 $y$ （避免資料洩漏），故 GPR 中設 `normalize_y = False`
- **理論標準化雜訊方差**：訓練集轉化率標準差為 $\sigma_y = 14.52\%$ ，對應真實量測誤差 $\sigma_n = 3.50\%$ 之標準化方差為：

$$
\sigma_{n,\mathrm{scaled}}^2 = \left(\frac{3.50}{14.52}\right)^2 \approx 0.0581
$$

#### 5.3.2 雜訊建模策略比較（無雜訊 vs. 固定 `alpha` vs. `WhiteKernel`）

在相同各向同性 RBF 核與 `n_restarts_optimizer = 15` 設定下，比較三種雜訊處理策略之實測結果：

| 雜訊建模策略 | 優化後核函數 | Train $R^2$ | Test $R^2$ | 泛化差 ($\Delta R^2$) | Test RMSE (%) | LML | 95% CI 涵蓋率 | 標準化殘差 SD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 無雜訊假設 (`alpha=1e-6`) | $0.972^2 \cdot \mathrm{RBF}(0.468)$ | 1.0000 | 0.5660 | 0.4340 | 8.66 | -88.67 | 100.0% | 0.803 |
| 固定正則化 (`alpha=0.32`) | $1.54^2 \cdot \mathrm{RBF}(1.85)$ | 0.9098 | 0.7170 | 0.1928 | 7.00 | -67.01 | 88.0% | 1.314 |
| **顯式雜訊核 (`RBF + WhiteKernel`)** | **$2.12^2 \cdot \mathrm{RBF}(1.93) + \mathrm{White}(0.0739)$** | **0.9512** | **0.8557** | **0.0955** | **5.00** | **-51.23** | **96.0%** | **0.926** |

**關鍵洞見**：
1. **`alpha = 1e-6` 嚴重過擬合**：模型強迫曲線嚴格穿過含雜訊的 75 個訓練點（Train $R^2 = 1.0000$ ），長度尺度被迫縮短至 $0.468$ ，導致測試集崩跌至 $R^2 = 0.5660$ 。
2. **人工固定 `alpha = 0.32` 過度正則化**：雜訊假設高出真實方差 5.5 倍，壓抑過度造成欠擬合與過度自信（Test $R^2 = 0.7170$ 、標準化殘差 SD $= 1.314$ ）。
3. **`WhiteKernel` 自動精準反推實驗雜訊**：透過最大化 LML，學得 `noise_level = 0.0739`（極接近理論值 $0.0581$ ），換算回原始尺度為 $\hat{\sigma}_n = \sqrt{0.0739} \times 14.52\% = 3.95\%$ （貼近真實設定 $3.50\%$ ），Test $R^2$ 大幅躍升至 **$0.8557$** ，95% CI 涵蓋率達 **$96.0\%$** ！

### 5.4 實際執行結果與深度分析

#### 5.4.1 基礎模型 (`RBF + WhiteKernel`) 性能與 5-Fold 交叉驗證

**基礎模型性能指標**：
- **訓練集**： $R^2 = 0.9512$ 、RMSE $= 3.21\%$ 、MAE $= 2.57\%$
- **測試集**： $R^2 = 0.8557$ 、RMSE $= 5.00\%$ 、MAE $= 3.66\%$
- **泛化差檢查**： $\Delta R^2 = 0.0955$ （ $< 0.10$ ，僅輕微過擬合）
- **不確定性校準**：95% 信賴區間涵蓋率 $= 96.0\%$ （理論 $95\%$ ）、標準化殘差均值 $= 0.031 \approx 0$ 、標準差 $= 0.926 \approx 1$

**5-Fold 交叉驗證穩定性**（於訓練集執行）：

| Fold | 1 | 2 | 3 | 4 | 5 | 平均 $R^2$ | 標準差 (SD) | 95% CI |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$R^2$ Score** | 0.8037 | 0.8814 | 0.9160 | 0.8895 | 0.8424 | **0.8666** | **0.0393** | [0.7895, 0.9437] |

- 標準差 $0.0393 < 0.05$ ，且五折表現均逾 $0.80$ ，證實模型對資料切分高度穩定。

#### 5.4.2 基礎模型預測視覺化

**圖 3：基礎模型 (`RBF + WhiteKernel`) 訓練集與測試集預測對角線圖**

![GPR 預測結果](outputs/P3_Unit11_Gaussian_Process_Regression/figs/03_basic_gpr_predictions.png)

*圖 3. 基礎 `RBF + WhiteKernel` 模型之實際值 vs. 預測值對角線圖。左圖為訓練集（藍色圓點與 95% CI 垂直誤差棒， $R^2 = 0.9512$ 、RMSE $= 3.21\%$ ）；右圖為測試集（橘色圓點與 95% CI 垂直誤差棒， $R^2 = 0.8557$ 、95% CI 涵蓋率 $= 96.0\%$ ）。絕大多數測試點之 95% 誤差棒皆可靠覆蓋紅色理想對角線。*

#### 5.4.3 多核函數與 ARD 各向異性核系統性比較

在相同 `WhiteKernel` 顯式雜訊學習下，系統性比較 **3 種 ARD 各向異性核**與 **4 種 Isotropic 各向同性核**（共 7 組模型）：

| 核函數配置 | Train $R^2$ | Test $R^2$ | 泛化差 | Test RMSE (%) | Test MAE (%) | LML | 5-Fold CV $R^2$ | 95% CI 涵蓋率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Matérn 3/2 (ARD)** | 0.9429 | **0.8804** | 0.0625 | **4.548** | **3.252** | -38.65 | $0.8730 \pm 0.0122$ | 92.0% |
| **Matérn 5/2 (ARD)** | 0.9325 | 0.8740 | **0.0585** | 4.668 | 3.306 | -38.13 | $0.8722 \pm 0.0130$ | 92.0% |
| Rational Quadratic (Iso) | 0.9534 | 0.8649 | 0.0886 | 4.835 | 3.564 | -50.90 | $0.8651 \pm 0.0392$ | 96.0% |
| **RBF (ARD)** | 0.9222 | 0.8633 | 0.0589 | 4.862 | 3.500 | **-37.75** | **$0.8740 \pm 0.0255$** | 92.0% |
| RBF (Iso) | 0.9512 | 0.8557 | 0.0955 | 4.996 | 3.664 | -51.23 | $0.8666 \pm 0.0393$ | 96.0% |
| Matérn 5/2 (Iso) | 0.9570 | 0.8516 | 0.1054 | 5.067 | 3.677 | -52.17 | $0.8704 \pm 0.0433$ | 96.0% |
| Matérn 3/2 (Iso) | 0.9661 | 0.8358 | 0.1303 | 5.330 | 3.805 | -53.97 | $0.8638 \pm 0.0525$ | 96.0% |

**圖 4：多核函數測試集精度 ( $R^2$ 、RMSE) 與對數邊際似然 (LML) 比較**

![核函數比較](outputs/P3_Unit11_Gaussian_Process_Regression/figs/04_kernel_comparison.png)

*圖 4. 七種核函數配置之 Test $R^2$ 、Test RMSE 與 Log Marginal Likelihood (LML) 比較（深色條為 ARD 各向異性核，淺色條為 Isotropic 各向同性核）。ARD 核在 LML 上一致領先各向同性核達 12–16 個對數單位，且 **Matérn 3/2 (ARD)** 取得最高測試精度（ $R^2 = 0.8804$ 、RMSE $= 4.548\%$ ）與最低交叉驗證波動（SD $= 0.0122$ ）。*

**核函數深入分析**：
1. **為何 ARD 全面勝出？**：各向同性核強迫三個物理特性迥異的操作變數共用單一長度尺度，LML 僅停留在 $-50.9$ 至 $-54.0$ ；啟用 ARD 後 LML 劇烈躍升至 $-37.75$ 至 $-38.65$ ，泛化差也從 $0.09$ – $0.13$ 大幅縮小至 $0.058$ – $0.062$ ，且 5-Fold CV 標準差壓低至驚人的 $0.012$ – $0.025$ 。
2. **為何 Matérn 3/2 (ARD) 與 Matérn 5/2 (ARD) 測試集精度最佳？**：本反應系統在 $T > 275\ ^\circ\mathrm{C}$ 存在分段啟動的高溫失活懲罰（二階導數於 $275\ ^\circ\mathrm{C}$ 處不連續），有限可微的 Matérn 核（ $\nu = 3/2$ 或 $5/2$ ）比無限平滑的 RBF 核更能貼合真實化工轉折機制。

#### 5.4.4 優化後超參數與 ARD 物理敏感度詮釋

**最佳模型 `Matérn 3/2 (ARD)` 優化後核函數**：

$$
k(\mathbf{x}, \mathbf{x}') = 3.87^2 \cdot \mathrm{Mat\acute{e}rn}_{\nu=3/2}\big(\boldsymbol{\ell} = [4.29,\ 10.11,\ 74.31]\big) + 0.0772\,\delta(\mathbf{x}, \mathbf{x}')
$$

三組 ARD 核所學得之標準化長度尺度 $\ell_d$ 與反推雜訊標準差 $\hat{\sigma}_n$ 彙整如下：

| ARD 核函數 | $\ell_{\mathrm{Temperature}}$ | $\ell_{\mathrm{Pressure}}$ | $\ell_{\mathrm{Catalyst}}$ | 反推 $\hat{\sigma}_n$ (%) | LML |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Matérn 3/2 (ARD)** | **4.29** (最敏感) | 10.11 | 74.31 (最平緩) | 4.03% | -38.65 |
| **Matérn 5/2 (ARD)** | **2.79** (最敏感) | 6.15 | 50.96 (最平緩) | 4.21% | -38.13 |
| **RBF (ARD)** | **1.65** (最敏感) | 3.89 | 31.49 (最平緩) | 4.39% | -37.75 |

**化工物理詮釋**：
- 無論採用哪種基底核，ARD 均一致給出嚴格相同的敏感度排序：**Temperature ($\ell$ 最小) > Pressure > Catalyst_Loading ($\ell$ 最大)**。
- `Temperature` 決定倒 U 型活性峰與高溫熱失活，微幅變動即改變轉化率，故需要最短的長度尺度；`Catalyst_Loading` 在超過 $1.5$ – $2.0\ \mathrm{wt\%}$ 後迅速飽和（活性位點過剩），因此在整個操作域內呈現極長之相關長度尺度。
- 反推雜訊標準差 $\hat{\sigma}_n = 4.03\%$ – $4.39\%$ 貼近真實模擬雜訊 $3.50\%$ （微幅高出部分吸收了有限樣本之微細逼近殘差）。

#### 5.4.5 1D 物理切面不確定性演化與殘差校準診斷

**圖 5：1D 溫度掃描不確定性演化（含外推區警訊）與標準化殘差校準**

![1D 切面與殘差校準](outputs/P3_Unit11_Gaussian_Process_Regression/figs/05_1d_uncertainty_and_calibration.png)

*圖 5. 左圖為固定 $P = 35\ \mathrm{bar}$ 、 $\mathrm{Cat} = 3.5\ \mathrm{wt\%}$ 時 `Matérn 3/2 (ARD)` 沿溫度的預測均值、95% 信賴區間與真實無雜訊物理曲線對照（粉紅底色標示設計域外推區 $T < 100\ ^\circ\mathrm{C}$ 與 $T > 300\ ^\circ\mathrm{C}$ ）；右圖為測試集標準化殘差直方圖與理想 $\mathcal{N}(0, 1)$ 曲線比對。*

**關鍵診斷數據**：
- **插值中心 ($T = 220\ ^\circ\mathrm{C}$)**：預測轉化率 $93.59\% \pm 8.56\%$ （ $\sigma = 4.37\%$ ），預測均值幾乎完全重合真實物理曲線。
- **高溫外推邊界 ($T = 340\ ^\circ\mathrm{C}$)**：預測轉化率 $28.01\% \pm 24.85\%$ （ $\sigma = 12.68\%$ ）——不確定性自動擴大近 **3 倍**，清晰提醒操作人員切勿在無數據支持的高溫失活區盲目外推！
- **殘差校準檢驗**：測試集 95% 信賴區間實測涵蓋率為 $92.0\%$ （23 / 25 測試點落入區間內），標準化殘差均值 $-0.12$ 、標準差 $0.92$ ，與理想 $\mathcal{N}(0, 1)$ 高度吻合。

### 5.5 主動學習與貝葉斯優化實測應用

#### 5.5.1 最佳操作條件識別與採集函數對照

利用最佳 `Matérn 3/2 (ARD)` 模型於三維設計空間（ $41 \times 25 \times 19 = 19,475$ 個候選工況點）計算四種決策準則（已知訓練集最高觀測值 $y_{\mathrm{best}} = 98.20\%$ ）：

| 決策策略 | 目標公式 | 建議溫度 (°C) | 建議壓力 (bar) | 建議觸媒 (wt%) | GPR 預測 $\mu \pm \sigma$ (%) | 真實無噪轉化率 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Max Mean (純利用)** | $\arg\max \mu(\mathbf{x})$ | 215.0 | 31.62 | 5.00 | $95.48 \pm 4.48$ | 93.09 |
| **UCB ($\kappa = 2.0$)** | $\arg\max [\mu(\mathbf{x}) + 2\sigma(\mathbf{x})]$ | 215.0 | 31.62 | 5.00 | $95.48 \pm 4.48$ | 93.09 |
| **Expected Improvement (EI)** | $\arg\max \mathbb{E}[\max(f - y^+ - \xi, 0)]$ | 215.0 | 31.62 | 5.00 | $95.48 \pm 4.48$ | 93.09 |
| **Max Uncertainty (純探索)** | $\arg\max \sigma(\mathbf{x})$ | 300.0 | 50.00 | 0.50 | $55.83 \pm 8.65$ | 39.32 |
| *參考：真實物理全域極值* | *無雜訊物理模型最大值* | *220.0* | *50.00* | *5.00* | *$93.49 \pm 4.88$* | *94.93* |

**圖 6：貝葉斯優化 2D 回應曲面均值、不確定性 $\sigma$ 與 UCB 採集函數等高線**

![2D 回應曲面與採集函數](outputs/P3_Unit11_Gaussian_Process_Regression/figs/06_2d_response_and_acquisition.png)

*圖 6. 固定 $\mathrm{Catalyst\_Loading} = 5.0\ \mathrm{wt\%}$ 之 2D (`Temperature`, `Pressure`) 等高線圖。左圖為後驗預測均值 $\mu(\mathbf{x})$ （橘色星號標示最佳操作點）；中圖為後驗標準差 $\sigma(\mathbf{x})$ （邊角無樣本處不確定性明顯升高至 $> 8\%$ ）；右圖為 UCB ($\kappa = 2.0$) 採集函數曲面（綠色菱形標示下輪推薦實驗點）。*

**化工工程洞見**：
- **精準鎖定高產率節能操作視窗**：僅憑 75 筆含雜訊訓練數據，Max Mean、UCB 與 EI 均鎖定 $(215.0\ ^\circ\mathrm{C},\ 31.62\ \mathrm{bar},\ 5.0\ \mathrm{wt\%})$ ，其實際無雜訊轉化率達 $93.09\%$ ，距理論全域極值 $(220\ ^\circ\mathrm{C},\ 50\ \mathrm{bar},\ 5.0\ \mathrm{wt\%} \to 94.93\%)$ 僅差 $1.84\%$ ，卻**節省逾 36% 的反應壓力與壓縮能耗**！
- **純探索 vs. 貝葉斯優化之差異**：若僅依最大不確定性 (`Max σ`) 選點，會被導向缺乏樣本但高溫失活的角落 $(300\ ^\circ\mathrm{C},\ 50\ \mathrm{bar},\ 0.5\ \mathrm{wt\%},\ \sigma = 8.65\%)$ ，造成實驗資源浪費；使用 UCB 或 EI 則能精準兼顧高產率與資訊增益。

#### 5.5.2 序貫實驗設計流程與實務停機準則

**主動學習迭代流程**：
1. **初始階段（已完成）**：以 LHS 建立基礎實驗點並訓練 `Matérn 3/2 (ARD) + WhiteKernel` 代理模型。
2. **序貫迭代**：於操作約束內最大化 UCB 或 EI 採集函數 $\to$ 執行新實驗量測 $\to$ 將新數據併入訓練集重新擬合 GPR $\to$ 重複直到收斂。
3. **停機準則**：
   - 目標操作視窗內之預測標準差降至實驗雜訊水準附近（如 $\sigma < 4.5\%$ ）
   - 連續數輪實驗之最大預期改善量 $\mathrm{EI} < 0.5\%$
   - 達到實驗預算上限或找到滿足工業目標之操作條件（如轉化率 $> 93\%$ 且兼顧耐壓與觸媒成本約束）

### 5.6 與其他回歸模型實測基準比較

於**完全相同之訓練集 ($N=75$) 與測試集 ($N=25$)** 上實測六種模型：

| 模型 | Train $R^2$ | Test $R^2$ | 泛化差 ($\Delta R^2$) | Test RMSE (%) | Test MAE (%) | 訓練時間 (s) | 不確定性量化能力 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Gradient Boosting | 0.9968 | **0.8908** | 0.1060 | **4.35** | 3.42 | 0.065 | ✗ 無內建 |
| SVR (RBF) | 0.9633 | 0.8871 | 0.0762 | 4.42 | **2.99** | 0.002 | ✗ 無內建 |
| **GPR (Matérn 3/2 ARD)** | 0.9429 | **0.8804** | **0.0625** | **4.55** | 3.25 | 1.776 | **✓ 嚴謹貝葉斯信賴區間** |
| GPR (RBF Iso + White) | 0.9512 | 0.8557 | 0.0955 | 5.00 | 3.66 | 0.857 | ✓ 嚴謹貝葉斯信賴區間 |
| Random Forest | 0.9762 | 0.8168 | 0.1593 | 5.63 | 4.52 | 0.277 | △ 啟發式（樹間變異） |
| Linear Regression | 0.3970 | -0.1833 | 0.5803 | 14.31 | 10.69 | 0.002 | △ 僅線性假設區間 |

**圖 7：多回歸模型測試集 RMSE 與訓練／測試泛化差異基準比較**

![多模型基準比較](outputs/P3_Unit11_Gaussian_Process_Regression/figs/07_model_benchmark.png)

*圖 7. 相同 75 / 25 切分下之六種模型基準比較。左圖顯示測試集 RMSE；右圖比較五種非線性模型的 Train vs. Test $R^2$ 泛化差距。*

**實測比較結論**：
- **線性回歸完全失效**（Test $R^2 = -0.1833$ 、RMSE $= 14.31\%$ ）：線性超平面完全無法描述溫度的倒 U 型峰值與高溫失活。
- **隨機森林小樣本過擬合顯著**（ $\Delta R^2 = 0.1593$ 、RMSE $= 5.63\%$ ）：階梯狀分割難以平滑逼近連續化學反應曲面。
- **GPR (Matérn 3/2 ARD) 兼具頂尖精度與最小泛化差**：Test RMSE ($4.55\%$) 緊追 Gradient Boosting ($4.35\%$) 與 SVR ($4.42\%$)，泛化差 $\Delta R^2 = 0.0625$ 為所有非線性模型中**最小**，且是唯一提供**精準校準貝葉斯信賴區間、ARD 物理敏感度與主動學習採集函數**的模型！

### 5.7 本單元實作產物總覽

所有於 `Unit11_Gaussian_Process_Regression.ipynb` 執行產出之成果皆存於 `outputs/P3_Unit11_Gaussian_Process_Regression/`：
- **視覺化圖表 (`figs/`)**：`01_feature_distributions.png`、`02_scatter_matrix.png`、`03_basic_gpr_predictions.png`、`04_kernel_comparison.png`、`05_1d_uncertainty_and_calibration.png`、`06_2d_response_and_acquisition.png`、`07_model_benchmark.png`
- **已訓練模型 (`models/`)**：`gpr_best_model.pkl`（Matérn 3/2 ARD）、`gpr_rbf_model.pkl`（RBF Iso + WhiteKernel）、`scaler_X.pkl`、`scaler_y.pkl`
- **量化報表 (CSV)**：`noise_strategy_comparison.csv`、`kernel_comparison.csv`、`model_comparison.csv`、`optimal_conditions.csv`、`catalyst_dataset.csv`

---

## 6. GPR 的優勢與限制

### 6.1 優勢

1. **不確定性量化**：
   - 提供預測的完整機率分佈
   - 信賴區間支援決策與風險評估
   - 可區分認知與隨機不確定性

2. **小樣本學習**：
   - 10-50 個樣本即可建立有效模型
   - 貝葉斯框架自然正則化
   - 適用於昂貴實驗或模擬

3. **非參數靈活性**：
   - 無需假設函數形式
   - 透過核函數編碼先驗知識
   - 可處理複雜非線性關係

4. **理論嚴謹**：
   - 基於堅實的貝葉斯機率理論
   - 邊際似然提供模型選擇準則
   - 可解釋的超參數物理意義

5. **主動學習支援**：
   - 不確定性指導最有價值的實驗
   - 自然支援序貫優化
   - 最大化資訊增益

### 6.2 限制

1. **計算複雜度高**：
   - 訓練時間： $O(N^3)$ （矩陣求逆）
   - 預測時間： $O(N)$ 
   - 記憶體需求： $O(N^2)$ （協方差矩陣）
   - **實務限制**：N < 10,000

2. **超參數優化困難**：
   - 邊際似然可能有多個局部最優
   - 需要多次隨機初始化
   - 高維參數空間（多個長度尺度）

3. **核函數選擇挑戰**：
   - 需要領域知識指導
   - 不當選擇導致外推性能差
   - 複雜核函數增加計算負擔

4. **外推能力有限**：
   - 遠離訓練資料時不確定性快速增加
   - RBF 核外推回歸至均值
   - 不適合長期預測

5. **假設限制**：
   - 假設高斯噪聲（實際可能非高斯）
   - 平穩性假設（核函數平移不變）
   - 對極端異常值敏感

### 6.3 適用場景建議

**強烈推薦使用 GPR 的情況**：
- ✓✓✓ **昂貴實驗/模擬**：資料取得成本高
- ✓✓✓ **需要不確定性**：決策支援、風險評估
- ✓✓✓ **小樣本學習**：N < 500
- ✓✓ **序貫優化**：貝葉斯優化、主動學習
- ✓✓ **平滑非線性函數**：化學反應動力學、材料性質

**不建議使用 GPR 的情況**：
- ✗ **大規模資料**：N > 10,000
- ✗ **即時預測**：對延遲極度敏感
- ✗ **不連續函數**：決策邊界、階躍變化
- ✗ **高維輸入空間**：D > 20（維度災難）
- ✗ **不需要不確定性**：僅要點估計

**替代方案**：
- **大資料集**：隨機森林、梯度提升、神經網路、稀疏 GPR
- **速度優先**：決策樹、線性模型
- **不連續函數**：決策樹、隨機森林
- **高維空間**：降維 + GPR、深度學習

---

## 7. 進階主題

### 7.1 稀疏高斯過程 (Sparse GP)

**動機**：標準 GPR 的 $O(N^3)$ 複雜度限制其應用於大資料集。

**核心思想**：使用 $M$ 個「誘導點」(inducing points) 近似完整 GP，其中 $M \ll N$ 。

**常用方法**：

1. **子集資料法 (Subset of Data, SoD)**：
   - 隨機選擇 M 個訓練點
   - 最簡單但效能有限

2. **FITC (Fully Independent Training Conditional)**：
   - 假設訓練點在給定誘導點時條件獨立
   - 複雜度： $O(NM^2)$

3. **SVGP (Stochastic Variational GP)**：
   - 使用變分推論近似後驗
   - 支援隨機梯度下降
   - 可處理百萬級資料

**sklearn 實現（近似）**：

```python
# sklearn 不直接支援稀疏 GP，但可用 GPyTorch 或 GPflow
# 這裡展示概念性方法

# 1. 子集採樣
from sklearn.utils import resample
X_subset, y_subset = resample(X_train, y_train, 
                               n_samples=1000, random_state=42)
gpr = GaussianProcessRegressor(kernel=kernel)
gpr.fit(X_subset, y_subset)

# 2. 使用其他套件
# pip install gpytorch
import gpytorch

class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
```

### 7.2 多輸出高斯過程 (Multi-output GP)

**應用場景**：同時預測多個相關輸出（如多個產品性質）。

**方法 1：獨立 GP**

```python
from sklearn.multioutput import MultiOutputRegressor

# 為每個輸出建立獨立 GP
gpr_multi = MultiOutputRegressor(
    GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
)
gpr_multi.fit(X_train, y_train_multi)  # y_train_multi: shape (N, D_out)
```

**方法 2：協方差區域化 (Coregionalization)**

使用特殊核函數建模輸出之間的相關性：

$$
k\left((\mathbf{x}, i), (\mathbf{x}', j)\right) = k_{\text{data}}(\mathbf{x}, \mathbf{x}') \times B_{ij}
$$

其中 $B$ 是輸出協方差矩陣， $i, j$ 是輸出索引。

（需要使用 GPy 或 GPflow 套件實現）

### 7.3 貝葉斯優化 (Bayesian Optimization)

**目標**：最小化昂貴黑箱函數 $f(\mathbf{x})$ ，例如尋找最佳反應條件。

**核心流程**：

1. **建立代理模型**：使用 GPR 近似目標函數
2. **定義 Acquisition Function**：平衡探索與利用
3. **優化 Acquisition**：找到最有價值的下一個查詢點
4. **評估目標函數**：進行實驗
5. **更新代理模型**：重複 2-4 直到收斂

**常用 Acquisition Functions**：

**1. 期望改善 (Expected Improvement, EI)**

$$
\text{EI}(\mathbf{x}) = \mathbb{E}\left[\max(f(\mathbf{x}) - f(\mathbf{x}^+), 0)\right]
$$

其中 $f(\mathbf{x}^+)$ 是目前最佳值。

**2. 上信賴界 (Upper Confidence Bound, UCB)**

$$
\text{UCB}(\mathbf{x}) = \mu(\mathbf{x}) + \kappa \sigma(\mathbf{x})
$$

參數 $\kappa$ 控制探索程度。

**3. 機率改善 (Probability of Improvement, PI)**

$$
\text{PI}(\mathbf{x}) = P(f(\mathbf{x}) > f(\mathbf{x}^+))
$$

**實作範例**：

```python
from scipy.optimize import minimize
from scipy.stats import norm

def expected_improvement(X, gpr, y_best, xi=0.01):
    """計算期望改善"""
    mu, sigma = gpr.predict(X, return_std=True)
    sigma = sigma.reshape(-1, 1)
    
    with np.errstate(divide='warn'):
        imp = mu - y_best - xi
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma == 0.0] = 0.0
    
    return ei

# 找到最大期望改善的點
def propose_location(acquisition, gpr, y_best, bounds):
    """建議下一個實驗點"""
    min_val = 1
    min_x = None
    
    # 多次隨機初始化
    for x0 in np.random.uniform(bounds[:, 0], bounds[:, 1], 
                                 size=(25, bounds.shape[0])):
        res = minimize(
            lambda x: -acquisition(x.reshape(-1, bounds.shape[0]), 
                                   gpr, y_best),
            x0, bounds=bounds, method='L-BFGS-B'
        )
        if res.fun < min_val:
            min_val = res.fun
            min_x = res.x
    
    return min_x
```

**完整貝葉斯優化流程**：

```python
# 初始化
n_init = 5
X_init = np.random.uniform(bounds[:, 0], bounds[:, 1], 
                           size=(n_init, bounds.shape[0]))
y_init = objective_function(X_init)

X_sample = X_init
y_sample = y_init

# 序貫優化
n_iter = 20
for i in range(n_iter):
    # 1. 建立 GPR 模型
    gpr.fit(X_sample, y_sample)
    
    # 2. 找到下一個查詢點
    X_next = propose_location(expected_improvement, gpr, 
                               y_sample.max(), bounds)
    
    # 3. 評估目標函數
    y_next = objective_function(X_next.reshape(-1, bounds.shape[0]))
    
    # 4. 更新資料集
    X_sample = np.vstack((X_sample, X_next))
    y_sample = np.append(y_sample, y_next)
    
    print(f'Iteration {i+1}: Best = {y_sample.max():.4f}')

# 最佳解
best_idx = y_sample.argmax()
X_best = X_sample[best_idx]
y_best = y_sample[best_idx]
```

### 7.4 深度高斯過程 (Deep GP)

**動機**：結合 GP 的不確定性量化與深度學習的表示學習能力。

**架構**：

```
輸入 → GP 層 1 → GP 層 2 → ... → GP 層 L → 輸出
```

每層使用 GP 進行非線性轉換。

**特點**：
- 更強的表示能力
- 保留不確定性傳播
- 訓練更複雜（需變分推論）

（實作需要專門套件如 GPflow 或 GPyTorch）

### 7.5 與物理模型結合

**物理資訊高斯過程 (Physics-Informed GP)**：

將已知物理定律（如微分方程）整合到 GP 先驗中。

**範例**：質量守恆約束

$$
\nabla \cdot \mathbf{v}(\mathbf{x}) = 0
$$

可透過特殊核函數構造滿足此約束的 GP。

**應用**：
- 反應工程：結合反應動力學方程
- 熱傳遞：整合傳熱方程
- 流體力學：滿足 Navier-Stokes 方程

---

## 8. 實務技巧與注意事項

### 8.1 資料預處理建議

**1. 特徵標準化**：

```python
from sklearn.preprocessing import StandardScaler

# 標準化輸入特徵
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# GPR 內建目標變數標準化
gpr = GaussianProcessRegressor(
    kernel=kernel,
    normalize_y=True  # 自動標準化 y
)
```

**為何標準化？**
- 核函數基於歐氏距離
- 不同尺度特徵會主導距離計算
- 標準化後超參數更容易設定

**2. 異常值處理**：

```python
from scipy.stats import zscore

# 識別異常值
z_scores = np.abs(zscore(y_train))
outliers = z_scores > 3

# 選項 1：移除
X_train_clean = X_train[~outliers]
y_train_clean = y_train[~outliers]

# 選項 2：增加噪聲（更穩健）
alpha_adaptive = np.ones_like(y_train) * 1e-6
alpha_adaptive[outliers] = 1e-2  # 給異常值更大噪聲
gpr = GaussianProcessRegressor(kernel=kernel, alpha=alpha_adaptive)
```

**3. 資料增強（適用於對稱性）**：

```python
# 例：系統對某變數具有對稱性
X_augmented = np.vstack([X_train, X_train_symmetric])
y_augmented = np.hstack([y_train, y_train])
```

### 8.2 超參數調整策略

**策略 1：多次隨機重啟**

```python
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=10,  # 至少 10 次
    random_state=42
)
```

**策略 2：手動設定初始值**

```python
# 根據領域知識設定初始長度尺度
length_scale_init = np.array([10.0, 5.0, 2.0])  # 不同特徵不同尺度

kernel = C(1.0) * RBF(length_scale=length_scale_init)
```

**策略 3：交叉驗證比較**

```python
from sklearn.model_selection import cross_val_score

kernels = [
    C(1.0) * RBF(1.0),
    C(1.0) * Matern(1.0, nu=1.5),
    C(1.0) * Matern(1.0, nu=2.5),
    C(1.0) * RationalQuadratic(1.0)
]

for kernel in kernels:
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
    scores = cross_val_score(gpr, X_train, y_train, 
                             cv=5, scoring='neg_mean_squared_error')
    print(f'{kernel}: RMSE = {np.sqrt(-scores.mean()):.4f} ± {np.sqrt(scores.std()):.4f}')
```

### 8.3 常見問題與解決方案

**問題 1：協方差矩陣奇異 (Singular Matrix)**

**症狀**：
```
LinAlgError: Matrix is singular
```

**原因**：
- 長度尺度過小導致數值不穩定
- 訓練點過於接近
- `alpha` 過小

**解決方案**：
```python
# 方案 1：增加 alpha（數值穩定性）
gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-5)

# 方案 2：設定長度尺度下界
kernel = C(1.0) * RBF(length_scale=1.0, 
                      length_scale_bounds=(1e-1, 1e2))  # 避免過小

# 方案 3：移除重複點
X_train_unique, unique_idx = np.unique(X_train, axis=0, return_index=True)
y_train_unique = y_train[unique_idx]
```

**問題 2：訓練時間過長**

**症狀**：
- fit() 執行超過數分鐘

**原因**：
- 資料量過大 (N > 5000)
- 多次重啟次數過多
- 核函數過於複雜

**解決方案**：
```python
# 方案 1：子集採樣
X_subset, y_subset = resample(X_train, y_train, n_samples=2000)

# 方案 2：減少重啟次數
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3)

# 方案 3：固定超參數（不優化）
kernel_fixed = C(1.0, constant_value_bounds="fixed") * \
               RBF(1.0, length_scale_bounds="fixed")
gpr = GaussianProcessRegressor(kernel=kernel_fixed, optimizer=None)
```

**問題 3：外推性能差**

**症狀**：
- 測試資料遠離訓練範圍時預測不佳
- 預測回歸至零均值

**原因**：
- RBF 核在遠處相關性趨近零
- 缺乏外推區域的資料

**解決方案**：
```python
# 方案 1：使用線性趨勢 + RBF
from sklearn.gaussian_process.kernels import DotProduct

kernel = C(1.0) * RBF(1.0) + DotProduct()  # 加入線性項

# 方案 2：使用 Matérn 核（更真實假設）
kernel = C(1.0) * Matern(1.0, nu=1.5)

# 方案 3：擴展訓練範圍
# 在邊界附近增加樣本點
```

**問題 4：不確定性過度自信或過於保守**

**症狀**：
- 信賴區間涵蓋率遠低於 95%（過度自信）
- 信賴區間過寬（過於保守）

**原因**：
- 噪聲水平設定不當
- 核函數不匹配真實過程

**解決方案**：
```python
# 方案 1：調整噪聲（使用 WhiteKernel）
kernel = C(1.0) * RBF(1.0) + WhiteKernel(noise_level=1.0)

# 方案 2：校準檢查
y_pred, y_std = gpr.predict(X_test, return_std=True)
coverage = np.mean(
    (y_test >= y_pred - 1.96*y_std) & 
    (y_test <= y_pred + 1.96*y_std)
)
print(f'95% CI coverage: {coverage*100:.1f}%')

# 若 coverage < 90%：增加 alpha 或 WhiteKernel
# 若 coverage > 98%：減少 alpha
```

### 8.4 模型部署建議

**儲存與載入**：

```python
import joblib

# 儲存模型和預處理器
joblib.dump(gpr, 'gpr_model.pkl')
joblib.dump(scaler_X, 'scaler_X.pkl')

# 載入模型
gpr_loaded = joblib.load('gpr_model.pkl')
scaler_X_loaded = joblib.load('scaler_X.pkl')

# 預測新資料
X_new_scaled = scaler_X_loaded.transform(X_new)
y_pred, y_std = gpr_loaded.predict(X_new_scaled, return_std=True)
```

**部署檢查清單**：
- [ ] 儲存所有預處理器 (scaler)
- [ ] 記錄核函數配置
- [ ] 記錄訓練資料範圍（用於外推警告）
- [ ] 設定不確定性閾值（高不確定性時警告）
- [ ] 驗證預測信賴區間

**線上更新策略**：

```python
def update_gpr(gpr_old, X_new, y_new):
    """增量更新 GPR 模型"""
    # 合併資料
    X_all = np.vstack([gpr_old.X_train_, X_new])
    y_all = np.hstack([gpr_old.y_train_, y_new])
    
    # 重新訓練（使用舊超參數作為初始值）
    kernel_init = gpr_old.kernel_
    gpr_new = GaussianProcessRegressor(
        kernel=kernel_init,
        n_restarts_optimizer=3
    )
    gpr_new.fit(X_all, y_all)
    
    return gpr_new
```

---

## 9. 總結

### 9.1 關鍵要點

1. **GPR 的核心優勢**（本案例已驗證）：
   - **不確定性量化**：提供精準校準之預測信賴區間（最佳 ARD 模型 95% CI 涵蓋率 $92.0\%$ 、RBF Iso 達 $96.0\%$ ，標準化殘差 SD $= 0.92$ – $0.99$ ）
   - **小樣本學習**：僅 75 筆訓練樣本即達測試集 $R^2 = 0.8804$ 、RMSE $= 4.55\%$
   - **非參數靈活性與物理敏感度辨識**：ARD 各向異性核自動排序變數敏感度（`Temperature` > `Pressure` > `Catalyst_Loading`）
   - **主動學習與貝葉斯優化**：UCB / EI 鎖定 $215\ ^\circ\mathrm{C}$ 、 $31.62\ \mathrm{bar}$ 高產率節能操作視窗（真實轉化率 $93.09\%$ ）

2. **關鍵概念**：
   - **顯式雜訊核 (`WhiteKernel`)**：由邊際似然自動反推實驗誤差（ $\hat{\sigma}_n \approx 3.95\%$ – $4.03\%$ vs. 真實 $3.50\%$ ），表現遠勝無雜訊過擬合或人工固定 `alpha`
   - **核函數與 ARD**：`Matérn 3/2 (ARD)` 與 `Matérn 5/2 (ARD)` 較能貼合具高溫失活轉折之真實反應系統，LML 較各向同性核大幅提升 12–16 個對數單位
   - **外推安全警訊**：脫離設計域後預測標準差自動擴張近 3 倍（ $4.37\% \to 12.68\%$ ）

3. **使用要點**（實證經驗）：
   - 化工多變量系統優先採用 `ConstantKernel * Matern(ARD) + WhiteKernel`
   - 設定 `n_restarts_optimizer >= 10`（本案例使用 15）避免局部最優
   - 務必以訓練集擬合 `StandardScaler` 進行特徵標準化
   - 驗證 95% CI 涵蓋率與標準化殘差 SD（應接近 1.0）

4. **適用場景**（本案例驗證）：
   - ✓✓✓ 昂貴實驗、小樣本（ $N < 500$ ）、需要不確定性量化
   - ✓✓ 序貫優化、主動學習（觸媒反應與配方設計）
   - ✗ 大規模資料（ $N > 10,000$ ）、超低延遲即時推論

5. **實際性能基準**（觸媒反應案例，`Matérn 3/2 (ARD) + WhiteKernel`）：
   - 測試集 $R^2 = 0.8804$ 、RMSE $= 4.55\%$ 、MAE $= 3.25\%$
   - 泛化差 $\Delta R^2 = 0.0625$ （所有非線性基準模型中最小）
   - 5-Fold 交叉驗證穩定性： $0.8730 \pm 0.0122$ （SD $< 0.05$ ，非常穩定）
   - 訓練時間：約 1.8 秒（基礎 RBF Iso $< 0.9$ 秒）
   - 不確定性校準：95% CI 涵蓋率 $92.0\%$ （標準化殘差 SD $= 0.92$ ）

### 9.2 與其他非線性模型的比較

| 模型 | 小樣本 | 不確定性 | 外推 | 訓練速度 | 可解釋性 | 最佳應用 |
|------|--------|---------|------|---------|---------|---------|
| **GPR** | ✓✓✓ | ✓✓✓ | ○ | ✗ | ○ | 昂貴實驗、序貫優化 |
| 多項式回歸 | ✓ | △ | ✗ | ✓✓✓ | ✓✓✓ | 簡單非線性、已知形式 |
| 決策樹 | ○ | ✗ | ✗ | ✓✓✓ | ✓✓✓ | 可解釋性優先 |
| 隨機森林 | ✓ | △ | ✗ | ✓✓ | ✓✓ | 中大資料、魯棒預測 |
| 梯度提升 | ✓✓ | △ | ✗ | ✓ | ✓ | 競賽、最高精度 |
| SVR | ✓✓ | ✗ | ○ | ✗ | ○ | 高維、魯棒預測 |

### 9.3 選擇決策樹

```
需要不確定性量化？
├─ 是 → 資料量 < 5,000？
│      ├─ 是 → GPR ✓
│      └─ 否 → 深度學習 + Dropout / 隨機森林
└─ 否 → 資料量 < 5,000？
       ├─ 是 → 昂貴實驗？
       │      ├─ 是 → GPR（主動學習）
       │      └─ 否 → 隨機森林 / 梯度提升
       └─ 否 → 隨機森林 / 梯度提升 / 深度學習
```

### 9.4 延伸學習

**深入理論**：
- 高斯過程與機器學習 (Rasmussen & Williams, 2006)
- 貝葉斯優化理論
- 核方法 (Kernel Methods)

**相關主題**：
- 高斯過程分類 (Gaussian Process Classification, GPC)
- 學生 t 過程 (Student-t Process)：更魯棒
- 沃伯格過程 (Warped GP)：非高斯輸出
- 頻譜混合核 (Spectral Mixture Kernels)

**工具與資源**：
- scikit-learn 官方文件
- GPy：更完整的 GP 工具箱
- GPyTorch：支援 GPU 加速
- GPflow：基於 TensorFlow

**化工應用文獻**：
- Bradford, E., et al. (2018). Efficient multiobjective optimization employing Gaussian processes, spectral sampling and a genetic algorithm. *Journal of Global Optimization*.
- Schweidtmann, A. M., & Mitsos, A. (2019). Deterministic global optimization with Gaussian processes embedded. *Mathematical Programming Computation*.

---

## 10. 參考資料

1. **經典教材**：
   - Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. [免費線上版](http://www.gaussianprocess.org/gpml/)

2. **scikit-learn 文件**：
   - [GaussianProcessRegressor Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)
   - [Gaussian Processes User Guide](https://scikit-learn.org/stable/modules/gaussian_process.html)

3. **貝葉斯優化**：
   - Shahriari, B., et al. (2016). Taking the human out of the loop: A review of Bayesian optimization. *Proceedings of the IEEE*, 104(1), 148-175.
   - Frazier, P. I. (2018). A tutorial on Bayesian optimization. *arXiv preprint arXiv:1807.02811*.

4. **化工應用**：
   - Boukouvala, F., et al. (2016). Global optimization advances in Mixed-Integer Nonlinear Programming, MINLP, and Constrained Derivative-Free Optimization, CDFO. *European Journal of Operational Research*, 252(3), 701-727.
   - McBride, K., & Sundmacher, K. (2019). Overview of surrogate modeling in chemical process engineering. *Chemie Ingenieur Technik*, 91(3), 228-239.

5. **線上資源**：
   - [Distill.pub: A Visual Exploration of Gaussian Processes](https://distill.pub/2019/visual-exploration-gaussian-processes/)
   - [Martin Krasser's GP Tutorial](http://krasserm.github.io/2018/03/19/gaussian-processes/)

---

**下一步**：
- 📝 完成 Jupyter Notebook 實作：`Unit11_Gaussian_Process_Regression.ipynb`
- 🏋️ 練習作業：`Unit11_NonLinear_Models_Homework.ipynb`（整合所有非線性模型比較）
- 📚 進階學習：探索貝葉斯優化與主動學習

**課程進度**：Part 3 - Unit 11（非線性模型回歸）✓ Gaussian Process Regression

---

**課程資訊**
- 課程名稱：AI在化工上之應用 (ChemE 3590)
- 課程單元：Unit11 Gaussian Process Regression 高斯過程回歸
- 課程製作：逢甲大學 化工系 智慧程序系統工程實驗室
- 授課教師：莊曜禎 助理教授
- 更新日期：2026-11-22

**課程授權 [CC BY-NC-SA 4.0]**
 - 本教材遵循 [創用CC 姓名標示-非商業性-相同方式分享 4.0 國際 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh) 授權。

---
