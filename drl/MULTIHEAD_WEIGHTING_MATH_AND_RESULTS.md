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
  - *When Pareto conditioning is active:* $s_t^{\text{obs}} = [s_t,\; 10\,w] \in \mathbb{R}^{7 + 9} = \mathbb{R}^{16}$.

---

## 2. 9-D Multi-Objective Physics-Informed Vector Reward

At each step $t$, the environment produces a 9-D reward vector $r_t \in [-1, 1]^9$.

### 2.1 Continuous Regime Affinity Score
For a physical feature $x$, threshold $\tau$, and signed scale $\sigma$:
$$z = \frac{x - \tau}{\sigma}, \qquad u(x; \tau, \sigma) = \tanh(z) \in (-1, 1)$$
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
| `1` | Mean TiB | $r_{\text{sym}}(a_t, \mu_{\text{TiB}})$ | `0.15` |
| `2` | TiB Std | $r_{\text{sym}}(a_t, \sigma_{\text{TiB}})$ | `0.15` |
| `3` | Jain's Fairness | $r_{\text{sym}}(a_t, J_{\text{TiB}})$ (with $0.25\times$ penalty attenuation when $a_t=1$ and $r < 0$) | `0.20` |
| `4` | TiB Drift | $r_{\text{sym}}(a_t, \Delta_{\text{TiB}})$ | `0.20` |
| `5` | Bandwidth Regime | $\frac{1}{2}\big[r_{\text{sym}}(a_t, \text{BW}_{\text{mean}}) + r_{\text{sym}}(a_t, \text{BW}_{\text{ped}})\big]$ | `0.35` |
| `6` | PLL Coherence | $\frac{1}{3}\big[r_{\text{sym}}(a_t, r_{\text{PLV}}) + r_{\text{sym}}(a_t, \sigma_f) + r_{\text{sym}}(a_t, \text{MASD})\big]$ (with $0.25\times$ penalty attenuation when $a_t=1$ and $r < 0$) | `0.25` |
| `7` | Spectral Tilt | $r_{\text{sym}}(a_t, \text{tilt})$ if $\text{SNR}_{\text{peak}} \ge 6.0\text{ dB}$, else $0.0$ | `0.20` |
| `8` | Soft-AND Conjunction | Let $u_{\text{conj}} = \min(u_{\text{bw}}, u_{\text{pll}}, u_{\text{mean\_tib}})$; $+u_{\text{conj}}$ if $a_t=0$, $-u_{\text{conj}}$ if $a_t=1$ | `0.30` |

**Selective Asymmetry & Conjunction Rationale:**
- When predicting Surface ($a_t = 1$), tonal-prone features (Jain's fairness, PLL coherence) can occasionally appear narrowband/coherent on surface vessels; attenuating negative rewards by $0.25\times$ prevents pushing surface predictions into Underwater.
- The Soft-AND conjunction head prevents additive compensation: an Underwater prediction ($a_t = 0$) only receives a positive conjunction score if narrowband bandwidth, PLL coherence, and mean TiB all hold simultaneously.

### 2.4 Regime Activation Functions $\varphi(z)$
Each physical feature $x$ is first standardized relative to its regime threshold $\tau$ and signed scale $\sigma$ via $z = (x - \tau)/\sigma$, and then mapped into $(-1, 1)$ by an activation function $\varphi(z)$. `tanh(z)` is the default baseline because it bounds every heterogeneous feature (Hz, dB, dimensionless indices) to the same $[-1, 1]$ range, is zero-centered at the threshold ($z = 0 \implies \varphi(0) = 0$), and provides smooth gradients near the boundary instead of a discontinuous step.

| Activation | Formula / Rule | Behavior & Motivation |
|---|---|---|
| **Tanh (Baseline)** | $\varphi(z) = \tanh(z)$ | Smooth, symmetric S-curve; $\pm 0.76$ at $z = \pm 1$, $\pm 0.96$ at $z = \pm 2$. |
| **Sharp Tanh** | $\varphi(z) = \tanh(4z)$ | Steep soft-step around $z = 0$; approaches a binary $\pm 1$ switch while remaining differentiable. |
| **Gauss Error (`erf`)** | $\varphi(z) = \text{erf}(z)$ | Gaussian CDF shape; slightly steeper at $z = 0$ and faster saturation than $\tanh(z)$. |
| **Exp Potential Well** | $\varphi(z) = 2e^{\min(z, 0)} - 1$ | Flat $+1$ plateau for $z \ge 0$ (no extra reward beyond threshold) and exponential penalty for $z < 0$. |
| **Gaussian Potential Well** | $\varphi(z) = 2e^{-\min(z, 0)^2} - 1$ | Flat $+1$ plateau for $z \ge 0$ with a sharper quadratic-Gaussian drop-off for $z < 0$. |
| **Log-Ratio** | $\varphi = \tanh\!\big(2\,\text{sign}(\sigma)\ln(x/\tau)\big)$ | Evaluates multiplicative ratios ($x/\tau$) instead of linear differences; suited to positive, right-skewed features such as bandwidth. |
| **Asymmetric Piecewise** | $a_t = 0:\; \tanh(3z)$<br>$a_t = 1:\; -\tanh(z)$ if $z < 0$, else $-0.25\tanh(z)$ | Steep $3z$ enforcement for Underwater; attenuates Surface tonal false-positive penalties to $0.25\times$ when $z \ge 0$. |

---

## 3. Multi-Head PPO Optimization & Weighting Methods

### 3.1 Discounted Vector Returns, Advantages & PPO Clipped Surrogate
- Discounted return per head $k \in \{0, \dots, 8\}$ with $\gamma = 0.99$:
  $$G_{t,k} = \sum_{j=0}^{T-t-1} \gamma^j \, r_{t+j, k}$$
- Per-head batch-normalized advantage:
  $$A_{t,k} = G_{t,k} - V_{\phi, k}(s_t), \qquad \hat{A}_{t,k} = \frac{A_{t,k} - \mu_k(A)}{\sigma_k(A) + 10^{-8}}$$
- Probability ratio $\rho_t(\theta) = \exp\!\big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\big)$ and clipped surrogate ($\epsilon = 0.2$):
  $$L^{\text{clip}}_{t,k}(\theta) = \min\!\Big(\rho_t(\theta)\,\hat{A}_{t,k},\; \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\,\hat{A}_{t,k}\Big)$$
- Total loss per update step (`8` update iterations, learning rate `8e-4`, weight decay `1e-3`, entropy coefficient `0.01`, gradient norm clip `0.5`, hidden dimension `64`, `45` epochs, `1200` steps/epoch, seed `42`):
  $$\mathcal{L} = \mathcal{L}_{\text{actor}} + \mathcal{L}_{\text{critic}} - 0.01 \, \mathbb{E}_t[\mathcal{H}(\pi_\theta(\cdot \mid s_t))]$$

### 3.2 The 5 Weighting Formulations (Theory & Intuition)

1. **Fixed Weights (Static Baseline):**
   *Intuition:* Uses hand-tuned domain priors $w_k$ (emphasizing bandwidth `0.35`, conjunction `0.30`, and PLL coherence `0.25`, with a small `0.01` classification anchor). Simple and stable, but cannot adapt if some physical heads are already satisfied or noisy.
   $$\mathcal{L}_{\text{actor}} = -\sum_{k=0}^{8} w_k \, \mathbb{E}_t[L^{\text{clip}}_{t,k}], \qquad \mathcal{L}_{\text{critic}} = \frac{1}{2}\sum_{k=0}^{8} \mathbb{E}_t\big[(V_{\phi,k}(s_t) - G_{t,k})^2\big]$$

2. **Physics Only ($w_{\text{class}} = 0$):**
   *Intuition:* Removes ground-truth class labels completely ($w_0 = 0.0$) to measure how much classification accuracy emerges purely from physical consistency rewards alone.

3. **PPO-Lagrangian (Constraint-Driven Dual Ascent):**
   *Intuition:* Maximizes classification accuracy ($\lambda_0 = 1.0$) subject to the constraint that every physical head achieves a batch-mean reward of at least $\tau = 0.25$ ($\bar{r}_k \ge 0.25$). Easy/redundant heads ($\bar{r}_k > 0.25$) automatically decay toward `0.0`, while harder/under-satisfied heads ($\bar{r}_k < 0.25$) rise toward `0.5`:
   $$\lambda_k \leftarrow \text{clip}\!\big(\lambda_k + 0.08 \cdot (0.25 - \bar{r}_k),\; 0.0,\; 0.5\big)$$
   **Observed final learned multipliers (Epoch 45, `tanh`):**
   Classification `1.0000`, Spectral Tilt `0.5000`, Bandwidth Regime `0.1951`, Conjunction `0.1484`, Mean TiB `0.1100`, TiB Drift `0.0904`, TiB Std `0.0844`, PLL Coherence `0.0781`, Jain's Fairness `0.0000`.

4. **Homoscedastic Uncertainty Weighting ($1/\sigma_k^2$):**
   *Intuition:* Treats each head's critic prediction error as having task-dependent Gaussian noise $\sigma_k^2$. Heads with lower residual variance (more predictable/consistent heads) automatically receive higher inverse-variance weight $e^{-s_k}$ without manual tuning, while the $\frac{1}{2} s_k$ regularizer prevents $\sigma_k \to \infty$:
   $$s_k = \log \sigma_k^2 \in [-4, 4], \quad \mathcal{L}_{\text{critic}} = \sum_{k=0}^{8} \left(\frac{1}{2} e^{-s_k}\,\text{MSE}_k + \frac{1}{2} s_k\right), \quad w_k^{\text{eff}} = \text{stopgrad}\!\left(\frac{e^{-s_k}}{\sum_j e^{-s_j}} \sum_j w_j^{\text{base}}\right)$$
   $$\mathcal{L}_{\text{actor}} = -\sum_{k=0}^{8} w_k^{\text{eff}} \, \mathbb{E}_t[L^{\text{clip}}_{t,k}]$$
   **Observed final normalized weights (Epoch 45, `tanh`):** `0.1877` (Spectral Tilt) to `0.2072` (PLL Coherence).

5. **Pareto FiLM Conditioning:**
   *Intuition:* Instead of learning a single fixed trade-off, conditions the actor network directly on the preference vector $w$ via Feature-wise Linear Modulation (FiLM) so one model can be steered at inference time without retraining.
   - **Training sampling:** $\alpha \sim 0.3 + 0.7 \cdot \text{Beta}(0.2, 0.2) \in [0.3, 1.0]$, with $w = [\alpha,\; (1-\alpha)\,\hat{w}_{\text{phys}}]$ where $\hat{w}_{\text{phys}} = w_{1:8} / \sum_{j=1}^8 w_j$.
   - **FiLM Actor Architecture:** Splits $[s_t, 10w]$ into $s_{\text{phys}} \in \mathbb{R}^7$ and $w \in \mathbb{R}^9$:
     $$h_1 = \tanh\!\big(\gamma_1(w) \odot (W_1 s_{\text{phys}} + b_1) + \beta_1(w)\big), \qquad h_2 = \tanh\!\big(\gamma_2(w) \odot (W_2 h_1 + b_2) + \beta_2(w)\big)$$
     initialized near identity ($\gamma_i$ weights $\mathcal{N}(0, 0.01^2)$, bias $1$; $\beta_i$ weights $\mathcal{N}(0, 0.01^2)$, bias $0$).
   - **Sample-wise policy loss:** $\mathcal{L}_{\text{actor}} = -\mathbb{E}_t\big[\sum_{k=0}^{8} w_{t,k}\, L^{\text{clip}}_{t,k}\big]$.

---

## 4. Datasets & Zero-Shot Sim-to-Real Splits (40% Held-Out File Fraction)

- **Training:** Synthetic BELLHOP Underwater & Surface (`150` episodes/class, SNR $\in [-10, 20]\text{ dB}$). All gradient updates occur strictly on synthetic data (`0%` real recordings).
- **Synthetic Test:** `25` episodes/class per SNR across $\{-10, -5, 0, +5, +10, +15\}\text{ dB}$.
- **Zero-Shot Sim-to-Real Evaluation (no gradient updates on real data):**
  - `HearMyShip` (Surface, excl. Sail Boat): `570` monitor WAVs (`48` eps) | `378` held-out test WAVs (`32` eps)
  - `ScooterClean` (Underwater, incl. 2 Eilat buoy WAVs): `5` monitor WAVs (`30` eps) | `4` held-out test WAVs (`20` eps)
  - `AUV` (Underwater): `40` monitor WAVs (`24` eps) | `26` held-out test WAVs (`16` eps)
  - **Total Real (Unseen During Training):** `102` Sim-to-Real Monitor episodes (**60.0%**) | `68` Sim-to-Real Held-Out Test episodes (**40.0%**).

---

## 5. Observed Experimental Results

`nAP` is the area under the **50/50 class-balanced Precision-Recall curve** for Underwater Vessel ($y = 0$).

| Weighting Method | BH Test | BH nAP | Real Monitor (60%) | Real Held-Out Test (40%) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Weights (Baseline)** | **88.81%** | **0.9619** | 93.55% | 91.64% | **0.8875** | 0.945 | 78.2% | 100.0% | 91.9% |
| **PPO-Lagrangian (Dynamic $\lambda_k$)** | 88.63% | 0.9461 | 93.56% | 92.61% | 0.8855 | 0.951 | **82.7%** | 100.0% | 91.3% |
| **Uncertainty Weighting ($1/\sigma_k^2$)** | 88.62% | 0.9469 | 93.58% | 92.59% | 0.8855 | 0.951 | 82.4% | 100.0% | 91.5% |
| **Pareto FiLM $[s_t, w]$** | 87.95% | 0.9450 | **93.63%** | **92.81%** | 0.8852 | **0.954** | 73.5% | 100.0% | **99.0%** |
| **Physics Only ($w_{\text{class}} = 0$)** | 88.79% | 0.9605 | 93.42% | 91.83% | 0.8872 | 0.946 | 79.1% | 100.0% | 91.8% |

### SNR-Stratified `nAP`

- **BELLHOP Multi-SNR Test:**

| Method | $-10\text{ dB}$ | $-5\text{ dB}$ | $0\text{ dB}$ | $+5\text{ dB}$ | $+10\text{ dB}$ | $+15\text{ dB}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed Weights** | **0.9836** | **0.8739** | **0.9434** | **0.9831** | **1.0000** | 0.9990 |
| **PPO-Lagrangian** | 0.9824 | 0.8547 | 0.9404 | 0.9828 | **1.0000** | 0.9990 |
| **Uncertainty** | 0.9824 | 0.8553 | 0.9405 | 0.9827 | **1.0000** | 0.9989 |
| **Pareto FiLM** | 0.9823 | 0.8535 | 0.9408 | 0.9829 | **1.0000** | **0.9991** |
| **Physics Only** | 0.9834 | 0.8714 | 0.9428 | 0.9830 | **1.0000** | 0.9989 |

- **Real Held-Out Test (Binned SNR):**
  - Mean bin `7.8 dB`: **1.0000** across all 5 methods.
  - Mean bin `17.0 dB`: **0.8997** (Fixed), **0.8989** (Physics Only), **0.8931** (Uncertainty), **0.8929** (PPO-Lagrangian), **0.8922** (Pareto FiLM).

![Multi-Head PPO Weighting Comparison (Tanh)](output/drl_weighting_methods_comparison.png)

![Pareto Front Inference Sweep (Tanh)](output/drl_pareto_front_sweep.png)

![SNR-Stratified nAP Comparison (Tanh)](output/drl_weighting_nap_vs_snr.png)

### 5.2 Regime Activation Ablation (Fixed Weights)

| Activation | BH Test | BH nAP | Real Monitor (60%) | Real Held-Out Test (40%) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tanh ($\alpha=1$, Baseline)** | 88.81% | 0.9619 | 93.55% | 91.64% | 0.8875 | 0.945 | 78.2% | 100.0% | 91.9% |
| **Sharp Tanh ($\alpha=4$)** | 88.81% | 0.9622 | 93.52% | 91.54% | 0.8869 | 0.944 | 77.8% | 100.0% | 91.9% |
| **Gauss Error (`erf`)** | 88.77% | 0.9605 | 93.37% | 91.87% | 0.8871 | 0.946 | 79.2% | 100.0% | 91.8% |
| **Exp Potential Well** | 88.74% | **0.9636** | 93.23% | 91.40% | 0.8839 | 0.944 | 75.1% | 100.0% | **93.6%** |
| **Gaussian Potential Well** | 88.75% | 0.9634 | 93.68% | 91.52% | 0.8839 | 0.944 | 76.4% | 100.0% | 93.0% |
| **Log-Ratio** | 88.72% | 0.9574 | 93.10% | 92.19% | 0.8867 | **0.948** | 80.8% | 100.0% | 91.5% |
| **Asymmetric Piecewise** | **88.96%** | 0.9480 | 92.80% | **92.29%** | 0.8855 | **0.948** | **83.8%** | 100.0% | 89.5% |
| **Classification Only (No Phys)** | 88.81% | 0.9627 | **93.79%** | 91.60% | **0.8885** | 0.945 | 76.8% | 100.0% | 92.8% |

![Regime Activation Ablation Comparison](output/drl_activation_comparison.png)

![Per-Component Reward Grid Across Activations](output/drl_activation_reward_components.png)

### 5.3 Weighting Methods with `Asymmetric Piecewise` Activation

| Weighting Method | BH Test | Real Monitor (60%) | Real Held-Out Test (40%) | Real nAP | Real F1 | HMS | Scooter | AUV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed Weights (Baseline)** | **88.96%** | **92.80%** | 92.29% | 0.8855 | 0.948 | 83.8% | 100.0% | 89.5% |
| **PPO-Lagrangian (Dynamic $\lambda_k$)** | 86.91% | 91.23% | 92.51% | 0.8871 | 0.949 | **86.8%** | 100.0% | 87.8% |
| **Uncertainty Weighting ($1/\sigma_k^2$)** | 86.92% | 91.86% | 92.73% | **0.8926** | **0.951** | **86.8%** | 100.0% | 88.5% |
| **Pareto FiLM $[s_t, w]$** | 61.62% | 79.78% | 76.38% | 0.8837 | 0.862 | 9.0% | 100.0% | **100.0%** |
| **Physics Only ($w_{\text{class}} = 0$)** | 88.84% | 92.37% | **92.75%** | 0.8830 | **0.951** | 86.5% | 100.0% | 88.8% |

![Multi-Head PPO Weighting Comparison (Asymmetric Piecewise)](output/drl_weighting_methods_comparison_asymmetric_piecewise.png)
