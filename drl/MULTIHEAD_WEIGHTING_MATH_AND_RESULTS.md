# Physics-Informed Multi-Head PPO: Mathematical Formulation, Hyperparameters & Empirical Results

---

## 1. Problem Formulation & State/Action Spaces

- **Classes ($C = 2$):**
  - $y = 0$: Underwater Vessel
  - $y = 1$: Surface Vessel
- **Action Space:** Discrete $\mathcal{A} = \{0, 1\}$ parameterized by a Categorical policy $\pi_\theta(a_t \mid s_t) = \text{softmax}(\ell_\theta(s_t))$, where $\ell_\theta(s_t) \in \mathbb{R}^2$.
- **Observation Vector ($s_t \in \mathbb{R}^7$):**
  1. $\mu_{\text{TiB}}$: Multiscale mean Time-in-Band across $[2, 60]\text{ s}$ windows (step $2\text{ s}$)
  2. $J_{\text{TiB}}$: Jain's fairness index across window scales
  3. $\Delta_{\text{TiB}}$: TiB scale drift
  4. $\sigma_{\text{TiB}}$: Multiscale TiB standard deviation
  5. $\text{BW}_{\text{mean}}$: Mean $0.5\text{ s}$ watershed bandwidth ($\text{Hz}$)
  6. $\text{SNR}_{\text{peak}}$: Peak local SNR ($\text{dB}$)
  7. $\text{BW}_{\text{ped}}$: Mean pedestal bandwidth ($\text{Hz}$)

---

## 2. 9-D Multi-Objective Physics-Informed Vector Reward

At each step $t$, the environment produces a 9-D reward vector $r_t \in [-1, 1]^9$.

### 2.1 Continuous Regime Affinity Score
For a physical feature $x$, threshold $\tau$, and signed scale $\sigma$:
$$z = \frac{x - \tau}{\sigma}, \qquad u(x; \tau, \sigma) = \varphi(z) \in (-1, 1)$$
- If $\sigma > 0$: $x > \tau \implies u > 0$ (favors Underwater).
- If $\sigma < 0$: $x < \tau \implies u > 0$ (favors Underwater).
- Symmetric raw score:
  $$r_{\text{sym}}(a_t, x) = \begin{cases} +u(x; \tau, \sigma) & a_t = 0\text{ (Underwater)} \\ -u(x; \tau, \sigma) & a_t = 1\text{ (Surface)} \end{cases}$$

### 2.2 Physical Regime Thresholds & Scales

| Feature | Threshold $\tau$ | Signed Scale $\sigma$ | Direction Favoring Underwater |
|---|---:|---:|---|
| Mean TiB ($\mu_{\text{TiB}}$) | `0.70` | `+0.15` | High mean TiB ($\mu_{\text{TiB}} > 0.70$) |
| TiB Std ($\sigma_{\text{TiB}}$) | `0.06` | `-0.03` | Low TiB dispersion ($\sigma_{\text{TiB}} < 0.06$) |
| Jain's Fairness ($J_{\text{TiB}}$) | `0.94` | `+0.04` | High scale uniformity ($J_{\text{TiB}} > 0.94$) |
| TiB Scale Drift ($\Delta_{\text{TiB}}$) | `-0.15` | `+0.10` | Non-negative scale drift ($\Delta_{\text{TiB}} > -0.15$) |
| Watershed Bandwidth ($\text{BW}_{\text{mean}}$) | `65.0 Hz` | `-25.0 Hz` | Narrowband ($\text{BW}_{\text{mean}} < 65\text{ Hz}$) |
| Pedestal Bandwidth ($\text{BW}_{\text{ped}}$) | `90.0 Hz` | `-30.0 Hz` | Narrow pedestal ($\text{BW}_{\text{ped}} < 90\text{ Hz}$) |
| PLL Phase-Locking ($r_{\text{PLV}}$) | `0.50` | `+0.20` | High PLL phase-locking ($r_{\text{PLV}} > 0.50$) |
| Instantaneous Freq. Std ($\sigma_f$) | `6.0 Hz` | `-3.0 Hz` | Low frequency jitter ($\sigma_f < 6\text{ Hz}$) |
| Amplitude Slope Dispersion ($\text{MASD}$) | `0.008` | `-0.004` | Low amplitude slope dispersion |
| Low-to-Mid Spectral Tilt | `0.0 dB` | `-6.0 dB` | Low/mid tilt (gated if $\text{SNR}_{\text{peak}} < 6.0\text{ dB}$) |

### 2.3 The 9 Reward Heads & Base Weights

| Index $k$ | Head | Definition | Base Weight $w_k$ |
|---:|---|---|---:|
| `0` | Classification | $+1$ if $a_t = y$ else $-1$ (only label-dependent head) | `0.01` |
| `1` | Mean TiB | $r_{\text{sym}}(a_t, \mu_{\text{TiB}})$ *(disabled; enforced via Soft-AND)* | `0.00` |
| `2` | TiB Std | $r_{\text{sym}}(a_t, \sigma_{\text{TiB}})$ | `0.15` |
| `3` | Jain's Fairness | $r_{\text{sym}}(a_t, J_{\text{TiB}})$ (with $0.25\times$ penalty attenuation when $a_t=1$ and $r < 0$) | `0.20` |
| `4` | TiB Drift | $r_{\text{sym}}(a_t, \Delta_{\text{TiB}})$ (span-normalized to $58\text{ s}$ reference) | `0.20` |
| `5` | Bandwidth Regime | $\frac{1}{2}\big[r_{\text{sym}}(a_t, \text{BW}_{\text{mean}}) + r_{\text{sym}}(a_t, \text{BW}_{\text{ped}})\big]$ | `0.35` |
| `6` | PLL Coherence | $\frac{1}{3}\big[r_{\text{sym}}(a_t, r_{\text{PLV}}) + r_{\text{sym}}(a_t, \sigma_f) + r_{\text{sym}}(a_t, \text{MASD})\big]$ (with $0.25\times$ penalty attenuation when $a_t=1$ and $r < 0$) | `0.25` |
| `7` | Spectral Tilt | $r_{\text{sym}}(a_t, \text{tilt})$ if $\text{SNR}_{\text{peak}} \ge 6.0\text{ dB}$, else $0.0$ *(disabled via LOO ablation)* | `0.00` |
| `8` | Soft-AND Conjunction | Let $u_{\text{conj}} = \min(u_{\text{bw}}, u_{\text{pll}}, u_{\text{mean\_tib}})$; $+u_{\text{conj}}$ if $a_t=0$, $-u_{\text{conj}}$ if $a_t=1$ | `0.30` |

**Selective Asymmetry & Conjunction Rationale:**
- When predicting Surface ($a_t = 1$), tonal-prone features (Jain's fairness, PLL coherence) can occasionally appear narrowband/coherent on surface vessels; attenuating negative rewards by $0.25\times$ prevents pushing surface predictions into Underwater.
- The Soft-AND conjunction head prevents additive compensation: an Underwater prediction ($a_t = 0$) only receives a positive conjunction score if narrowband bandwidth, PLL coherence, and mean TiB all hold simultaneously.

### 2.4 Core Regime Activation Functions $\varphi(z)$

| Activation | Formula / Rule | Behavior & Motivation |
|---|---|---|
| **Tanh (Baseline)** | $\varphi(z) = \tanh(z)$ | Smooth, symmetric S-curve; zero-centered at $\tau$ ($\varphi(0) = 0$); $\pm 0.76$ at $z = \pm 1$, $\pm 0.96$ at $z = \pm 2$. |
| **Exp Potential Well** | $\varphi(z) = 2e^{\min(z, 0)} - 1$ | Non-sigmoidal contrast: flat $+1$ plateau for $z \ge 0$ and exponential penalty for $z < 0$ (illustrates why uncentered plateaus drop Surface accuracy). |
| **Asymmetric Piecewise** | $a_t = 0:\; \tanh(3z)$<br>$a_t = 1:\; -\tanh(z)$ if $z < 0$, else $-0.25\tanh(z)$ | Steep $3z$ enforcement for Underwater; attenuates Surface tonal false-positive penalties to $0.25\times$ when $z \ge 0$. |

**What Makes Each Activation Method Suitable (or Unsuitable):**
- **Tanh (Best Symmetric Baseline & `nAP`):** Bounds heterogeneous physical units (`Hz`, `dB`, dimensionless TiB/PLV indices) into `(-1, 1)`, is zero-centered at the threshold ($\varphi(0) = 0$) so both classes receive balanced rewards/penalties, and keeps smooth gradients across $z \in [-1, 1]$ instead of saturating prematurely—producing strong Precision–Recall ranking (`0.9619` BH `nAP`, `0.8875` Real `nAP`).
- **Asymmetric Piecewise (Best for Real Held-Out & Surface Accuracy):** Captures real-world acoustic asymmetry: an Underwater prediction ($a_t = 0$) must strictly satisfy narrowband/coherent physics ($\tanh(3z)$), whereas real Surface vessels ($a_t = 1$) can occasionally emit narrowband propeller/generator tones ($z \ge 0$). Damping that Surface false-positive penalty to $0.25\times$ prevents misclassifying tonal surface ships as Underwater, lifting `HearMyShip` Surface accuracy (`78.2% → 83.8%` Fixed; `86.8%` with Lagrangian/Uncertainty) and `Real Held-Out Test` (`91.64% → 92.29%` Fixed; `92.73%` / `0.8926` `nAP` with Uncertainty).
- **Exp Potential Well (Non-Sigmoidal Contrast):** Rewards Underwater-like values ($z \ge 0$) with a flat `+1` plateau while shifting the zero-crossing into $z < 0$ ($\varphi(z) = 0$ at $z = -\ln 2 \approx -0.69$). That favors Underwater recall (`93.6%` AUV), but rewards borderline Surface samples (`-0.69 < z < 0`) as Underwater and degrades `HearMyShip` Surface accuracy (`75.1%`) and Real `nAP` (`0.8839`).

---

## 3. Multi-Head PPO Optimization & Core Weighting Methods

### 3.1 Discounted Vector Returns, Advantages & PPO Clipped Surrogate
- Discounted return per head $k \in \{0, \dots, 8\}$ with $\gamma = 0.99$:
  $$G_{t,k} = \sum_{j=0}^{T-t-1} \gamma^j \, r_{t+j, k}$$
- Per-head batch-normalized advantage:
  $$A_{t,k} = G_{t,k} - V_{\phi, k}(s_t), \qquad \hat{A}_{t,k} = \frac{A_{t,k} - \mu_k(A)}{\sigma_k(A) + 10^{-8}}$$
- Probability ratio $\rho_t(\theta) = \exp\!\big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\big)$ and clipped surrogate ($\epsilon = 0.2$):
  $$L^{\text{clip}}_{t,k}(\theta) = \min\!\Big(\rho_t(\theta)\,\hat{A}_{t,k},\; \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\,\hat{A}_{t,k}\Big)$$
- Total loss per update step (`8` update iterations, learning rate `8e-4`, weight decay `1e-3`, entropy coefficient `0.01`, gradient norm clip `0.5`, hidden dimension `64`, `45` epochs, `1200` steps/epoch, seed `42`):
  $$\mathcal{L} = \mathcal{L}_{\text{actor}} + \mathcal{L}_{\text{critic}} - 0.01 \, \mathbb{E}_t[\mathcal{H}(\pi_\theta(\cdot \mid s_t))]$$

### 3.2 Core Weighting Formulations

1. **Fixed Weights (Static Baseline):**
   Uses static domain priors $w_k$ (emphasizing bandwidth `0.35`, conjunction `0.30`, and PLL coherence `0.25`, with a small `0.01` classification anchor):
   $$\mathcal{L}_{\text{actor}} = -\sum_{k=0}^{8} w_k \, \mathbb{E}_t[L^{\text{clip}}_{t,k}], \qquad \mathcal{L}_{\text{critic}} = \frac{1}{2}\sum_{k=0}^{8} \mathbb{E}_t\big[(V_{\phi,k}(s_t) - G_{t,k})^2\big]$$

2. **PPO-Lagrangian (Constraint-Driven Dual Ascent, $w_{\text{class}} = 0.0$):**
   Runs purely on physics constraints ($\lambda_0 = 0.0$), updating each physical multiplier $\lambda_k \in [0.0, 0.5]$ toward a batch-mean target reward of $\tau = 0.25$ ($\bar{r}_k \ge 0.25$). Easy/redundant heads ($\bar{r}_k > 0.25$) decay toward `0.0`, while under-satisfied heads ($\bar{r}_k < 0.25$) rise toward `0.5`:
   $$\lambda_k \leftarrow \text{clip}\!\big(\lambda_k + 0.08 \cdot (0.25 - \bar{r}_k),\; 0.0,\; 0.5\big)$$
   **Observed final learned multipliers (Epoch 45, `tanh`):** Classification `0.0000`, Spectral Tilt `0.5000`, Bandwidth Regime `0.2968`, Conjunction `0.2477`, Mean TiB `0.2080`, TiB Drift `0.1865`, TiB Std `0.1802`, PLL Coherence `0.1273`, Jain's Fairness `0.0051`.

3. **Homoscedastic Uncertainty Weighting ($1/\sigma_k^2$):**
   Treats each head's critic error as having task-dependent Gaussian noise $\sigma_k^2$. More consistent heads (lower critic MSE) automatically receive higher inverse-variance weight $e^{-s_k}$ without manual tuning, while $\frac{1}{2} s_k$ prevents $\sigma_k \to \infty$:
   $$s_k = \log \sigma_k^2 \in [-4, 4], \quad \mathcal{L}_{\text{critic}} = \sum_{k=0}^{8} \left(\frac{1}{2} e^{-s_k}\,\text{MSE}_k + \frac{1}{2} s_k\right), \quad w_k^{\text{eff}} = \text{stopgrad}\!\left(\frac{e^{-s_k}}{\sum_j e^{-s_j}} \sum_j w_j^{\text{base}}\right)$$
   $$\mathcal{L}_{\text{actor}} = -\sum_{k=0}^{8} w_k^{\text{eff}} \, \mathbb{E}_t[L^{\text{clip}}_{t,k}]$$
   **Observed final normalized weights (Epoch 45, `tanh`):** `0.1877` (Spectral Tilt) to `0.2072` (PLL Coherence).

> *Footnote — Physics Only ($w_{\text{class}} = 0$):*
> Sets $w_0 = 0.0$ while keeping the remaining 8 physics weights identical to Fixed Weights, serving as a label-free ablation reference (`91.83%` Real Test with `tanh`, `92.75%` with `asymmetric_piecewise`).

---

## 4. Datasets & Zero-Shot Sim-to-Real Splits (50/50 Balanced Real Parity)

- **Episode & Step Resolution:** Nominal episode = **`1` minute** (`60.0 s` at `4800 Hz` = `288,000` audio samples, `120` steps of `0.5 s` = `2,400` samples/step). Because `HearMyShip` clips are `~20.1 s` CPA recordings, `OfflineFeatureExtractor` evaluates TiB causally up to `min(60.0, t)` and normalizes `delta_tib` to a `58 s` reference span.
- **Training (`0` min real data):** Synthetic BELLHOP Underwater & Surface (`150` eps/class = **`300.00` min**, `36,000` steps; SNR $\in [-10, 20]\text{ dB}$). All gradient updates occur strictly on synthetic data.
- **Synthetic Test:** `25` eps/class × `6` SNRs $\{-10, -5, 0, +5, +10, +15\}\text{ dB}$ = **`300.00` min** (`36,000` steps).
- **Zero-Shot Sim-to-Real Validation & Test (`466.17` min unseen real data across all valid WAVs, `0` gradient updates):**

| Real Dataset (Class) | Validation / Monitor | Held-Out Test | Total Real |
|---|---:|---:|---:|
| `HearMyShip` (Surface, `~20 s` CPA) | **`166.78` min** (`501` eps, `20,014` steps) | **`66.53` min** (`199` eps, `7,984` steps) | **`233.32` min** |
| `ScooterClean` (Underwater, all `7` WAVs) | **`45.00` min** (`45` eps, `5,400` steps) | **`30.00` min** (`30` eps, `3,600` steps) | **`75.00` min** |
| `AUV` (Underwater, all `66` WAVs) | **`121.75` min** (`132` eps, `14,610` steps) | **`36.10` min** (`43` eps, `4,332` steps) | **`157.85` min** |
| **Total Real (50/50 Surf vs. UW)** | **`333.53` min** (`40,024` steps: `20,014` S / `20,010` U) | **`132.63` min** (`15,916` steps: `7,984` S / `7,932` U) | **`466.17` min** (`55,940` steps) |

---

## 5. Observed Experimental Results

`nAP` is the area under the **50/50 class-balanced Precision-Recall curve** for Underwater Vessel ($y = 0$).

### 5.1 Core Weighting Comparison (`tanh` Activation, 7 Active Heads)

| Weighting Method | BH Test | BH nAP | Real Val (333.5m) | Real Test (132.6m) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Weights (Baseline)** | 88.65% | 0.9477 | 79.34% | **80.65%** | 0.8229 | **0.826** | 69.3% | 95.2% | 89.4% |
| **PPO-Lagrangian ($w_{\text{class}} = 0$)** | 88.57% | 0.9408 | **79.51%** | 80.64% | **0.8393** | **0.826** | 69.2% | 95.4% | 89.4% |
| **Uncertainty Weighting ($1/\sigma_k^2$)** | 88.61% | 0.9465 | 79.04% | 80.43% | 0.8253 | 0.825 | 68.7% | **95.6%** | **89.5%** |
| *Physics Only ($w_{\text{class}} = 0$, footnote)* | *88.67%* | *0.9483* | *79.50%* | *80.69%* | *0.8218* | *0.826* | *69.5%* | *95.1%* | *89.4%* |

### 5.2 Core Weighting Comparison (`asymmetric_piecewise` Activation, 7 Active Heads)

| Weighting Method | BH Test | BH nAP | Real Val (333.5m) | Real Test (132.6m) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Weights (Baseline)** | 88.86% | 0.9626 | 77.97% | 79.75% | 0.7786 | 0.820 | 67.2% | 95.7% | 89.5% |
| **PPO-Lagrangian ($w_{\text{class}} = 0$)** | 65.81% | 0.9158 | **83.98%** | 84.31% | **0.9178** | 0.838 | **86.9%** | 75.9% | 86.4% |
| **Uncertainty Weighting ($1/\sigma_k^2$)** | 87.55% | 0.9239 | 82.43% | **85.02%** | 0.8974 | **0.858** | 79.3% | 92.9% | 88.9% |
| *Physics Only ($w_{\text{class}} = 0$, footnote)* | *88.97%* | *0.9639* | *77.25%* | *79.53%* | *0.7659* | *0.819* | *66.2%* | *96.3%* | *90.3%* |

> *Note on `asymmetric_piecewise` vs. `tanh`:* On the full `199`-clip `HearMyShip` test set (`23.1%` narrowband `< 65 Hz`, `49.7%` `plv_r > 0.50` over `20 s` CPA), **Uncertainty Weighting + `asymmetric_piecewise`** achieves the best balanced operating point (**`85.02%` Real Test**, **`0.8974` Real nAP**, **`0.858` F1**, **`79.3%` HMS**, **`92.9%` Scooter**, **`88.9%` AUV**, **`87.55%` BELLHOP**).

### 5.3 SNR-Stratified `nAP` (`asymmetric_piecewise`)

- **BELLHOP Multi-SNR Test:**

| Method | $-10\text{ dB}$ | $-5\text{ dB}$ | $0\text{ dB}$ | $+5\text{ dB}$ | $+10\text{ dB}$ | $+15\text{ dB}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed Weights** | 0.9838 | 0.8756 | 0.9436 | **0.9831** | **1.0000** | **0.9990** |
| **PPO-Lagrangian ($w_{\text{class}} = 0$)** | 0.9803 | 0.7873 | 0.9306 | 0.9820 | **1.0000** | 0.9986 |
| **Uncertainty** | 0.9811 | 0.8155 | 0.9345 | 0.9822 | **1.0000** | 0.9987 |
| *Physics Only (footnote)* | *0.9842* | *0.8800* | *0.9438* | *0.9831* | *1.0000* | *0.9989* |

- **Real Held-Out Test (Binned SNR):**
  - Mean bin `4.7 dB`: **1.0000** across all methods.
  - Mean bin `7.8 dB`: **0.9966** (Fixed), **0.9967** (Physics Only), **0.9949** (Uncertainty), **0.9942** (PPO-Lagrangian).
  - Mean bin `19.9 dB`: **0.8817** (PPO-Lagrangian), **0.8694** (Uncertainty), **0.7980** (Fixed), **0.7866** (Physics Only).

### 5.4 Regime Activation Comparison (Fixed Weights)

| Activation | BH Test | BH nAP | Real Monitor (60%) | Real Held-Out Test (40%) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tanh ($\alpha=1$, Baseline)** | 88.81% | 0.9619 | 93.55% | 91.64% | 0.8875 | 0.945 | 78.2% | 100.0% | 91.9% |
| **Exp Potential Well** | 88.74% | **0.9636** | 93.23% | 91.40% | 0.8839 | 0.944 | 75.1% | 100.0% | **93.6%** |
| **Asymmetric Piecewise** | **88.96%** | 0.9480 | 92.80% | **92.29%** | 0.8855 | **0.948** | **83.8%** | 100.0% | 89.5% |
| *Classification Only (No Phys)* | *88.81%* | *0.9627* | *93.79%* | *91.60%* | *0.8885* | *0.945* | *76.8%* | *100.0%* | *92.8%* |

### 5.5 Precision–Recall & Method-Comparison Plots (Updated Runs)

![Multi-Head PPO Weighting Comparison & Precision-Recall (tanh)](output/drl_weighting_methods_comparison.png)

![SNR-Stratified nAP Comparison (tanh)](output/drl_weighting_nap_vs_snr.png)

![Multi-Head PPO Weighting Comparison & Precision-Recall (Asymmetric Piecewise)](output/drl_weighting_methods_comparison_asymmetric_piecewise.png)

![SNR-Stratified nAP Comparison (Asymmetric Piecewise)](output/drl_weighting_nap_vs_snr_asymmetric_piecewise.png)

![Regime Activation Ablation & Precision-Recall](output/drl_activation_comparison.png)

![Per-Component Reward Grid Across Activations](output/drl_activation_reward_components.png)
