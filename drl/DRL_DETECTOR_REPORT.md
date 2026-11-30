# 2-Class Physics-Informed DRL Acoustic Vessel Classifier — Technical Report

**Pipeline:** `BELLHOP` Synthetic Pre-Training $\rightarrow$ Zero-Shot Sim-to-Real Validation & Held-Out Testing on Clean Real Hydrophone Datasets  
**Classes:** `0: Underwater Vessel` (Scooter / AUV) vs. `1: Surface Vessel` (Motorized Ship / Boat)  
**Agent:** Physics-Informed Multi-Head Vector-Reward PPO (`PIMLActorCritic`)

---

## 1. System Architecture & Data Flow

The pipeline separates **synthetic training** from **real-world transfer validation and testing**:

- **Training (`train_env`)**: Purely **BELLHOP** acoustic ray-tracing synthetic data (`bellhop.exe` via `arlpy.uwapm` + Pierson-Moskowitz sea surface waves + Wenz-Knudsen $1/f$ ocean noise across `SNR ∈ [-10, +20] dB`). No real recordings are ever used to update model weights.
- **Validation (`val_env`) & Held-Out Test (`test_env`)**: Strict file-level disjoint splits (`75%` Validation / `25%` Held-Out Test) from clean real hydrophone datasets:
  - **Surface / Broadband (`CLASS_SURFACE = 1`)**: `HearMyShip` (`D:\RoyStudies\Recordings\hear_my_ship\V1`, excluding unmotorized `Sail Boat` files).
  - **Underwater / Narrowband (`CLASS_UNDERWATER = 0`)**: `ScooterClean` (`D:\RoyStudies\Recordings\scooter_clean`) and `AUV` (`D:\RoyStudies\Recordings\AUVExp_1_26`).
- **Modular RL Separation (`drl/rl/`)**:
  - `types.py`: Separates **Functional/Runtime Datatypes** (`StateContext`, `ActionDecision`, `StepOutcome`, `RolloutBatch`) from **Metrics/Statistics Datatypes** (`StepStats`, `TrainingHistory`, `DatasetEvalStats`, `BinaryPRStats`, `SNREvalStats`).
  - `env.py`: `AcousticPIMLEnv.step` separates `_build_state_context()`, `_process_agent_input()`, `_compute_step_outcome()`, `_advance_step()`, and `_build_step_stats()`.
  - `agent.py`: `PIMLActorCritic` + modular PPO rollout, vector advantage normalization, and per-head clipped surrogate updates.

---

## 2. BELLHOP Acoustic Signal Simulation (Frequency & Bandwidth)

Synthetic episodes (`60 s` at `fs = 4800 Hz`) are generated in `drl/data/loader.py` by combining **BELLHOP** eigenray propagation (`bellhop.exe` via `arlpy.uwapm`) with **Pierson-Moskowitz** sea-surface dynamics:

### 2.1 BELLHOP Eigenray Propagation (`generate_bellhop_multipath_rays`)
For each episode, a 2-D underwater acoustic environment is randomized:
- **Geometry**: water depth `max_depth ∈ [35, 220] m`, hydrophone depth `rx_depth ∈ [10, max_depth - 8] m`, horizontal range `rx_range ∈ [150, 3000] m`.
- **Oceanography & Seabed**: randomly selected sound speed profile (`thermocline`, `isovelocity`, or `surface_duct`) and sediment bottom (`bottom_soundspeed ∈ [1520, 1850] m/s`, density `1500–2100 kg/m³`, absorption `0.1–1.0 dB/λ`).
- **Ray Tracing**: `nbeams = 200` across `[-80°, +80°]` at center frequency `f0`, keeping up to the 32 strongest eigenray arrivals $(\tau_i, A_i, n_{\text{surf}, i}, n_{\text{bot}, i}, \theta_{g,i})$.

### 2.2 Carrier Frequency & Analysis Band (`f0`, `[f_low, f_high]`)
- **Surface Vessel** (`tx_depth ∈ [0.3, 3.5] m`): `f0 ∈ [60, 480] Hz`, features extracted in `[20, 1000] Hz`.
- **Underwater Vessel** (`tx_depth ∈ [8.0, max_depth - 8] m`): `f0 ∈ [250, 1100] Hz`, features extracted in `[200, 1600] Hz`.
- Both classes deliberately overlap in `[250, 480] Hz` so the policy cannot rely on carrier frequency alone and must learn bandwidth, TiB fairness, and phase-coherence physics.

### 2.3 How Bandwidth Broadening vs. Narrowband Coherence is Synthesized
Each eigenray $i$ is summed as $p_{\text{rx}}(t) = f_{\text{env}}(t)\sum_i |A_i|\cos\big(2\pi f_0 (t - \tau_i) + \phi_{\text{FM}}(t) + \phi_{\text{surf}, i}(t) + \angle A_i\big)$:

- **Surface Vessel (Broadband / Dispersed, `BW ≈ 235 Hz`, `ΔTiB ≈ -0.362`)**:
  1. *Wave-driven FM smearing*: instantaneous frequency deviation `3.5 * v_wave + 2.0 * N(0, 1)` (smoothed over `0.15 s`) driven by Pierson-Moskowitz orbital velocity `v_wave` (`wind_speed ∈ [2.5, 14.0] m/s`).
  2. *Air-water cavity AM fading*: multiplicative envelope `f_env(t) = clip(1.0 + 0.7 * h_t + 0.4 * N(0, 1), 0.05, 2.5)` (smoothed over `0.08 s`), generating amplitude-modulation sidebands that broaden the watershed bandwidth.
  3. *Surface-bounce phase modulation*: shallow rays undergo surface reflections with wave-height Doppler `n_surf * (4π f0 / c) * h_t * sin(θ_g)` plus random-walk micro-scattering (`cumsum(N(0, 0.08))`).
- **Underwater Vessel (Narrowband / Phase-Locked, `BW ≈ 47 Hz`, `PLL R ≈ 0.976`, `ΔTiB ≈ -0.077`)**:
  1. *Stable electric propulsion*: minimal FM jitter `0.15 * sin(2π * 0.05 * t)` Hz and constant envelope `f_env(t) = 1.0`.
  2. *Rayleigh scattering attenuation*: steeper grazing angles $\theta_g$ on deep-source surface bounces yield large Rayleigh roughness $g = 2 k \sigma_h \sin\theta_g$, attenuating surface-reflected rays by `0.25 * exp(-0.5 * (n_surf * g)^2)` so direct and bottom paths dominate.

### 2.4 Controlled Ocean Noise Injection (`add_ocean_noise_at_snr`)
Clean signals are normalized to zero-mean unit-variance and summed with Wenz-Knudsen $1/f$ marine noise (high-passed above `40 Hz` + pink filter) scaled by $10^{-\text{SNR}_{\text{dB}}/20}$ (`[-10, +20] dB` in training; `{-10, -5, 0, +5, +10, +15} dB` in BELLHOP testing).

---

## 3. Dataset Sizes & Feature Distributions

Each step corresponds to a `0.5 s` sliding-window acoustic state vector.

| Split | Dataset | Episodes | 0.5s Step Samples | Audio Duration |
| :--- | :--- | :---: | :---: | :---: |
| **Train (BELLHOP Synthetic)** | `BELLHOP_Underwater` | 150 | 18,000 | 150.0 mins |
| | `BELLHOP_Surface` | 150 | 18,000 | 150.0 mins |
| | **Total Train** | **300** | **36,000** | **300.0 mins** |
| **Validation (Real Transfer)** | `HearMyShip` *(Surface, ~20s/file)* | 60 | 2,380 | 19.8 mins |
| | `ScooterClean` *(Underwater)* | 30 | 3,600 | 30.0 mins |
| | `AUV` *(Underwater)* | 30 | 3,264 | 27.2 mins |
| | **Total Validation** | **120** | **9,244** | **77.0 mins** |
| **Test (Real Held-Out)** | `HearMyShip` *(Surface, ~20s/file)* | 20 | 800 | 6.7 mins |
| | `ScooterClean` *(Underwater)* | 10 | 1,200 | 10.0 mins |
| | `AUV` *(Underwater)* | 10 | 1,110 | 9.2 mins |
| | **Total Real Test** | **40** | **3,110** | **25.9 mins** |
| **Test (BELLHOP Multi-SNR)** | `BELLHOP_Underwater` *(6 SNRs × 25)* | 150 | 18,000 | 150.0 mins |
| | `BELLHOP_Surface` *(6 SNRs × 25)* | 150 | 18,000 | 150.0 mins |
| | **Total BELLHOP Test** | **300** | **36,000** | **300.0 mins** |

### Extracted Acoustic Feature Means

| Dataset | Class | `f_dom` (Hz) | `BW` (Hz) | `PLL R` | `SNR` (dB) | `MeanTiB` | `JainFair` | `ΔTiB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BELLHOP_Underwater` | Underwater | 702.0 | 47.1 | 0.976 | 28.6 | 0.92 | 0.991 | -0.077 |
| `BELLHOP_Surface` | Surface | 256.7 | 235.3 | 0.578 | 26.1 | 0.50 | 0.939 | -0.362 |
| `HearMyShip` | Surface | 176.7 | 123.0 | 0.387 | 17.1 | 0.52 | 0.817 | -0.449 |
| `ScooterClean` | Underwater | 585.6 | 29.8 | 0.521 | 18.1 | 0.95 | 0.999 | -0.058 |
| `AUV` | Underwater | 770.7 | 29.6 | 0.418 | 9.7 | 0.96 | 0.996 | -0.044 |

---

## 4. Observation, Action, and Policy Mathematics

### 4.1 Observation Space ($s_t \in \mathbb{R}^7$)
Defined by `STABLE_STATE_INDICES = (0, 1, 2, 3, 4, 8, 9)` in `drl/config.py`:
$$s_t = \big[\mu_{\mathrm{TiB}},\; J_{\mathrm{TiB}},\; \Delta\mathrm{TiB},\; \sigma_{\mathrm{TiB}},\; \mathrm{BW}_{\text{mean}},\; \mathrm{SNR}_{\text{peak}},\; \mathrm{BW}_{\text{pedestal}}\big]$$

### 4.2 Function-Based Action Decoding (`default_action_fn` + `state_action_hooks`)
The actor network outputs a 2-D continuous Gaussian policy $\pi_\theta(a_t \mid s_t) = \mathcal{N}(\mu_\theta(s_t), \operatorname{diag}(\sigma^2))$ over raw class logits $a_t \in \mathbb{R}^2$.  
In `env._process_agent_input(action, state_context)`:
1. Logits are clipped to $[-5, 5]$: $z = \operatorname{clip}(a_t, -5, 5) = [z_0, z_1]$.
2. Class probabilities are computed via softmax:
   $$p_c = \frac{\exp(z_c - \max_j z_j)}{\sum_{j=0}^{1} \exp(z_j - \max_j z_j)}, \quad c \in \{0, 1\}$$
3. Predicted class is $\hat{y} = \arg\max_c z_c$, with decision logit margin $|z_1 - z_0|$.
4. Optional `state_action_hooks` `(ActionDecision, StateContext) -> ActionDecision` can inject custom state-dependent logic before reward evaluation.

### 4.3 Vector-Reward PPO Policy Update
Instead of collapsing the reward vector to a scalar before optimization, `PIMLActorCritic` maintains an 8-head critic $V_\phi(s_t) \in \mathbb{R}^8$ and optimizes each reward head independently:
1. **Discounted Vector Returns**: $G_{t,k} = \sum_{l \ge 0} \gamma^l r_{t+l, k}$ ($\gamma = 0.99$) for each component $k \in \{0,\dots,7\}$.
2. **Per-Component Advantage Normalization**:
   $$A_{t,k} = \frac{(G_{t,k} - V_{\phi,k}(s_t)) - \mu_k}{\sigma_k + 10^{-8}}$$
3. **Per-Component Clipped PPO Surrogate Loss**:
   $$L_k^{\mathrm{CLIP}}(\theta) = -\mathbb{E}_t\Big[\min\big(\rho_t(\theta) A_{t,k},\; \operatorname{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon) A_{t,k}\big)\Big], \quad \rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$
4. **Total Objective** (`update_iters = 8`, `clip_eps = 0.2`, `entropy_coef = 0.01`):
   $$\mathcal{L}(\theta, \phi) = \sum_{k=0}^{7} w_k L_k^{\mathrm{CLIP}}(\theta) + \frac{1}{2}\sum_{k=0}^{7}\mathbb{E}_t\big[(V_{\phi,k}(s_t) - G_{t,k})^2\big] - 0.01\,\mathcal{H}(\pi_\theta(\cdot \mid s_t))$$

---

## 5. 8-D Physics-Informed Vector Reward Mathematics

Defined in `compute_state_reward_vector` (`drl/rl/env.py`) using `PHYSICS_REGIME_PARAMS` and `REWARD_WEIGHTS` (`drl/config.py`):

### 5.1 Classification Head ($k = 0$, label-dependent)
$$r_{\text{class}} = \mathbb{I}[\hat{y} = y] - \mathbb{I}[\hat{y} \neq y] + 0.5\tanh(z_y - z_{1-y})$$
- **Meaning of the `tanh` term**: `margin` $= z_y - z_{1-y}$ is the logit separation between the ground-truth class $y$ and the competing class $1 - y$. Adding $0.5\tanh(\text{margin}) \in [-0.5, +0.5]$ provides smooth, bounded confidence shaping on top of the discrete $\pm 1.0$ accuracy signal:
  - Confident correct predictions ($\text{margin} \gg 0$) earn up to $+1.5$, while borderline correct predictions ($\text{margin} \approx 0$) earn $+1.0$.
  - Overconfident wrong predictions ($\text{margin} \ll 0$) are penalized down to $-1.5$, while borderline mistakes receive $-1.0$.
  - $\tanh$ saturates extreme logit differences so reward magnitudes remain bounded and training stays stable.

### 5.2 Continuous Physical Consistency Heads ($k = 1,\dots,7$, label-independent)
For each acoustic feature $x$ with physics-informed `(threshold, signed_scale)` $= (\tau, s)$:
$$\text{uw\_affinity}(x; \tau, s) = \tanh\!\left(\frac{x - \tau}{s}\right), \qquad r_{\text{phys}}(\hat{y}, x) = \begin{cases} +\text{uw\_affinity}(x), & \hat{y} = 0\text{ (Underwater)} \\ -\text{uw\_affinity}(x), & \hat{y} = 1\text{ (Surface)} \end{cases}$$
- **Sign of $s$**: $s > 0$ means values **above** $\tau$ favor Underwater; $s < 0$ means values **below** $\tau$ favor Underwater.
- **Magnitude $|s|$**: Transition width in physical units ($|x - \tau| = |s| \implies \pm 0.76$; $|x - \tau| = 2|s| \implies \pm 0.96$).

| Index | Component | Weight $w_k$ | Feature(s) | $(\tau, s)$ Parameters | Purpose / Physical Role |
| :---: | :--- | :---: | :--- | :--- | :--- |
| `0` | `class` | `1.00` | Logits $z_0, z_1$, label $y$ | Accuracy $\pm 1.0 + 0.5\tanh(z_y - z_{1-y})$ | Ground-truth supervision: enforces correct class prediction with bounded logit-margin confidence shaping. |
| `1` | `mean_tib` | `0.15` | `minute_mean_tib` ($\mu_{\mathrm{TiB}}$) | `(0.70, +0.15)` | Rewards sustained Time-in-Band ($\mu_{\mathrm{TiB}} > 0.70$) for Underwater predictions, capturing persistent tonal presence. |
| `2` | `std_tib` | `0.15` | `minute_std_tib` ($\sigma_{\mathrm{TiB}}$) | `(0.06, -0.03)` | Rewards low TiB variability ($\sigma_{\mathrm{TiB}} < 0.06$) for Underwater predictions, favoring temporally steady signals over fluctuating surface noise. |
| `3` | `jain_tib` | `0.20` | `minute_fair_tib` ($J_{\mathrm{TiB}}$) | `(0.94, +0.04)` | Rewards high Jain fairness ($J_{\mathrm{TiB}} > 0.94$) for Underwater predictions, ensuring uniform presence across sub-windows of the minute. |
| `4` | `delta_tib` | `0.20` | `minute_delta_tib` ($\Delta\mathrm{TiB}$) | `(-0.15, +0.10)` | Penalizes sharp TiB drops ($\Delta\mathrm{TiB} < -0.15$) on Underwater predictions, separating steady sub-surface tonals from transient bursts. |
| `5` | `bw_regime` | `0.35` | `bw_mean`, `pedestal_bw_mean` | `0.5 * [score(65.0, -25.0) + score(90.0, -30.0)]` | Rewards narrower `-3 dB` and pedestal bandwidths (`< 65 Hz`, `< 90 Hz`) for Underwater predictions, distinguishing narrowband tonals from broadband surface cavitation. |
| `6` | `pll_coherence` | `0.25` | `plv_r`, `inst_freq_std`, `masd` | Mean of `(0.50, +0.20)`, `(6.0, -3.0)`, `(0.008, -0.004)` | Rewards phase-locked coherence (`plv_r > 0.50`) and low frequency/spectral jitter (`inst_freq_std < 6.0`, `masd < 0.008`) for Underwater predictions. |
| `7` | `spectral_tilt` | `0.20` | `low_mid_ratio_db` (if `snr_peak >= 6 dB`) | `(0.0, -6.0)`, else `0.0` | Rewards non-low-mid-dominated spectral balance (`low_mid_ratio_db < 0 dB`) for Underwater predictions when `snr_peak >= 6 dB`; neutral (`0.0`) at low SNR. |

### 5.3 Diagnostic Cost Metric (`cost`)
`cost` $\in \{0.0, 1.0\}$ is logged as an observability metric (not used in PPO gradients) when a prediction strongly contradicts segment physics:
- $\hat{y} = \text{Surface}$ when $\mathrm{BW} < 25\text{ Hz}$, $\Delta\mathrm{TiB} > -0.05$, and $J_{\mathrm{TiB}} \ge 0.98$; or
- $\hat{y} = \text{Underwater}$ when $\mathrm{BW} > 80\text{ Hz}$ and $\Delta\mathrm{TiB} < -0.30$.

---

## 6. Experimental Results (45 Epochs, Pure Synthetic Training)

### 6.1 Train / Validation / Held-Out Test Summary

| Split | Acc (%) | Precision | Recall | F1 | P(True) | Margin | Cost | Mean Reward | TP / FP / TN / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (BELLHOP)** | 90.12% | 0.906 | 0.895 | 0.901 | 0.653 | 0.740 | 0.012 | +2.020 | 16118 / 1674 / 16326 / 1882 |
| **Validation (Real)** | 89.44% | 0.858 | 0.707 | 0.775 | 0.626 | 0.616 | 0.008 | +1.797 | 1683 / 279 / 6585 / 697 |
| **Held-Out Test (Real)** | **92.41%** | **0.877** | **0.820** | **0.848** | **0.634** | **0.601** | **0.010** | **+1.830** | **656 / 92 / 2218 / 144** |

### 6.2 Per-Dataset Held-Out Real Test Breakdown
- `HearMyShip` (Surface Vessel): **82.0%** (`Cost = 0.022`, `Reward = +1.760`)
- `ScooterClean` (Underwater Vessel): **98.3%** (`Cost = 0.000`, `Reward = +1.901`)
- `AUV` (Underwater Vessel): **93.5%** (`Cost = 0.013`, `Reward = +1.804`)
- **Aggregate Class Accuracy**: Underwater Vessel = **96.0%**, Surface Vessel = **82.0%**

### 6.3 8-D Reward Component Means

| Component | Train Mean | Validation Mean | Held-Out Test Mean |
| :--- | :---: | :---: | :---: |
| `class` | +1.0649 | +1.0135 | +1.0888 |
| `mean_tib` | +0.1225 | +0.1227 | +0.1208 |
| `std_tib` | +0.1169 | +0.1118 | +0.1174 |
| `jain_tib` | +0.0879 | +0.1554 | +0.1533 |
| `delta_tib` | +0.1612 | +0.1382 | +0.1389 |
| `bw_regime` | +0.2933 | +0.3034 | +0.2885 |
| `pll_coherence` | +0.1186 | +0.0474 | +0.0196 |
| `spectral_tilt` | +0.0544 | -0.0957 | -0.0973 |

### 6.4 Precision-Recall Across SNR Levels

**BELLHOP Multi-SNR Held-Out Test:**

| SNR (dB) | Accuracy | Surface P / R / AP | Underwater P / R / AP |
| :---: | :---: | :---: | :---: |
| `-10.0` | 89.6% | 0.954 / 0.832 / 0.9763 | 0.851 / 0.960 / 0.9846 |
| `-5.0` | 71.4% | 0.735 / 0.669 / 0.8013 | 0.696 / 0.759 / 0.8820 |
| `+0.0` | 81.7% | 0.832 / 0.795 / 0.9056 | 0.804 / 0.840 / 0.9436 |
| `+5.0` | 92.0% | 0.957 / 0.880 / 0.9715 | 0.889 / 0.960 / 0.9831 |
| `+10.0` | 100.0% | 1.000 / 0.999 / 1.0000 | 0.999 / 1.000 / 1.0000 |
| `+15.0` | 98.0% | 0.962 / 1.000 / 0.9989 | 1.000 / 0.960 / 0.9989 |

**Real Hydrophone Held-Out Test (SNR-Binned):**

| Mean SNR (dB) | Accuracy | Surface P / R / AP | Underwater P / R / AP |
| :---: | :---: | :---: | :---: |
| `+3.8` | 100.0% | N/A *(0 pos)* | 1.000 / 1.000 / 1.0000 |
| `+7.8` | 100.0% | N/A *(0 pos)* | 1.000 / 1.000 / 1.0000 |
| `+16.7` | 90.9% | 0.877 / 0.820 / 0.9383 | 0.922 / 0.949 / 0.9710 |

---

## 7. Generated Plots

### Live Training & Sim-to-Real Verification Dashboard
![Live Training & Verification Dashboard](output/drl_live_training_verification.png)

### Train vs. Validation Accuracy
![Train vs. Validation Accuracy](output/drl_train_vs_val_accuracy.png)

### 8-D Reward Components & Policy Dynamics
![Reward Components Analysis](output/drl_reward_components_analysis.png)

### Action Results & Decision Effect
![Action Results & Decision Effect](output/drl_action_results_and_effect.png)

### Precision-Recall Across SNR Levels (BELLHOP & Real Hydrophone)
![BELLHOP Precision-Recall vs. SNR](output/drl_precision_recall_snr.png)
![Real Hydrophone Precision-Recall vs. SNR](output/drl_real_precision_recall_snr.png)
