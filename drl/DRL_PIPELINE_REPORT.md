# Physics-Informed DRL Pipeline Report: State Vector, Reward Vector, Synthetic & Real Results

This report documents the current 2-Class (**Underwater Vessel** vs. **Surface Vessel**) Physics-Informed Deep Reinforcement Learning (DRL) pipeline in `drl/`, detailing **every feature in the state vector `s_t`**, **every variable and weight in the 2-D reward vector**, and the latest verified results (`task-1425`).

---

## 1. RL State Vector (`s_t` — Extracted Features & `STABLE_STATE_INDICES`)

For every 60-second recording (`4800 Hz`, `0.5 s` steps = `120` steps/episode), [`OfflineFeatureExtractor`](file:///c:/Users/Roy/dev/research/drl/dsp/feature_extractor.py#L423-L435) computes **11 normalized features** (`s_t[0..10]`).

[`config.py`](file:///c:/Users/Roy/dev/research/drl/config.py#L140-L143) selects a **7-D subset** (`STABLE_STATE_INDICES = (0, 1, 2, 3, 4, 8, 9)`) as the input observation to `PIMLActorCritic`:

| Raw Index | Feature Name | Used in RL State? | Exact Normalization in `feature_extractor.py` | Physical Meaning & Role |
| :---: | :--- | :---: | :--- | :--- |
| **`s_t[0]`** | `mean_tib_multiscale` | **Yes (`obs[0]`)** | `(mu_tib - 0.78) * 4.5` | Mean Time-in-Band across `[2s..60s]` windows (`±10 Hz`). High (`~0.9–1.0`) for locked scooters; lower (`~0.4–0.7`) for cavitating vessels. |
| **`s_t[1]`** | `jain_tib_fairness` | **Yes (`obs[1]`)** | `(jain_tib - 0.96) * 22.0` | Jain's Fairness Index of TiB across `[2s..60s]` scales (`1.0` = scale-invariant). |
| **`s_t[2]`** | `delta_tib_multiscale` | **Yes (`obs[2]`)** | `(delta_tib + 0.18) * 4.5` | Scale drift `TiB(60s) - TiB(2s)`. Near `0` for scooters; strongly negative (`-0.2` to `-0.4`) for surface vessels. |
| **`s_t[3]`** | `std_tib_multiscale` | **Yes (`obs[3]`)** | `(std_tib - 0.065) * 18.0` | Standard deviation (dispersion) of TiB across `[2s..60s]` windows. |
| **`s_t[4]`** | `bw_mean` (`-6 dB` lobe) | **Yes (`obs[4]`)** | `(bw_mean - 55.0) / 35.0` | Smoothed `-6 dB` watershed main-lobe bandwidth (Hz). Narrow (`~20–35 Hz`) for scooters; wide (`~90–220 Hz`) for surface vessels. |
| `s_t[5]` | `masd` | No (excluded) | `(masd - 0.15) * 8.0` | Mean absolute slope difference of Hilbert envelope; excluded due to `0.5 s` short-window jitter. |
| `s_t[6]` | `plv_r` | No (excluded) | `(plv_mean - 0.36) * 5.0` | Digital PLL phase-locking value; excluded because `HearMyShip` (`0.523`) exceeded `Croatia`/`AUV` (`0.344–0.382`) on real data. |
| `s_t[7]` | `inst_freq_std` | No (excluded) | `(fstd_mean - 11.5) / 3.5` | Short-window instantaneous frequency std (Hz); excluded due to `0.5 s` jitter. |
| **`s_t[8]`** | `snr_peak_db` | **Yes (`obs[5]`)** | `(snr_peak_db - 8.0) / 6.0` | Dominant macro-lobe peak PSD minus `15th`-percentile ocean floor (`dB`). |
| **`s_t[9]`** | `ped_bw_mean` (`+3 dB` pedestal) | **Yes (`obs[6]`)** | `(ped_bw_mean - 55.0) / 35.0` | Smoothed `+3 dB` pedestal watershed bandwidth above slice noise floor; helps distinguish narrow scooter peaks from broad cavitation skirts. |
| `s_t[10]` | `low_mid_ratio_db` | No (excluded) | `low_mid_ratio_db / 10.0` | `20–250 Hz` vs `300–1200 Hz` power ratio; excluded because it reflects hydrophone low-frequency rolloff across recording setups. |

### Additional Non-State Diagnostic Feature (`snr_band_db`)
[`segment_macro_lobes()`](file:///c:/Users/Roy/dev/research/drl/dsp/watershed_tracker.py#L192-L199) also computes **`snr_band_db`** (integrated excess lobe power above `ocean_floor_smooth` divided by total band floor power), used for SNR-binned Precision-Recall evaluation (`-13.4` to `+15.5 dB` on real recordings).

---

## 2. Action Space & 2-D Reward Vector (`[class, tib_fair]`)

### 2.1 Action Space (`action_dim = 2`)
`PIMLActorCritic` (`7 -> 64 -> 64` `Tanh` MLP trunk) outputs a 2-D Gaussian binary-classification action clipped to `[-5, 5]`:
- **`action[:2]` (`class_logits`):** `[logit_underwater, logit_surface]`, with `probs = softmax(class_logits)` and `pred_class = argmax(class_logits)`.

### 2.2 Reward Vector Components, Data Used, and Weights

Configured in [`config.py`](file:///c:/Users/Roy/dev/research/drl/config.py#L145-L157) and computed in [`AcousticPIMLEnv.step()`](file:///c:/Users/Roy/dev/research/drl/rl/env.py#L89-L138):

| Index | Name | Weight | Range | Inputs Used | Exact Formula & Meaning |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **`0`** | **`class`** | **`1.00`** | `[-1.5, +1.5]` | `action[:2]`, `target_class` | `(1.0 if pred == target else -1.0) + 0.5 * tanh(z_target - z_other)`<br>Primary classification accuracy and logit margin. |
| **`1`** | **`tib_fair`** | **`0.45`** | `[-0.5, +1.0]` | `pred_class`, `minute_fair_tib` (`jain_tib`), `minute_delta_tib` (`delta_tib`) | `+1.0` if `(pred == UW) == (jain_tib >= 0.94 and delta_tib > -0.15)` else `-0.5`.<br>TiB fairness & scale-drift consistency. |

### 2.3 Multi-Head Critic, PPO Update & Constraint Cost ([`agent.py`](file:///c:/Users/Roy/dev/research/drl/rl/agent.py))
- **2-Head `reward_critic`:** Outputs $V_R(s_t) \in \mathbb{R}^2$, learning separate baselines for `class` and `tib_fair`.
- **Independent Advantage Normalization:** Each $A_k$ is normalized along `dim=0` (`mean=0, std=1`) before combining:
  - `adv_cls = 1.00 * A_class + 0.45 * A_tib_fair`
- **Auxiliary Supervised Loss:** `0.60 * CrossEntropyLoss(logits, target_class)`.
- **Coherence Cost (`cost`):** `1.0` on class-level physical coherence violations (`Surface` predicted when `bw < 25 Hz, dTiB > -0.05, Jain >= 0.98`, or `Underwater` predicted when `bw > 80 Hz, dTiB < -0.30`), weighted by fixed `lam = 0.05` in PPO mode (`--with-cpo` optional).

---

## 3. Verified Real-Data Results (`task-1425`)

Split: `77` Real Train episodes (quiet no-boat `HaifaBay`/`HearMyShip` and sparse `Croatia`/`AUV` `snr_band < -7.5 dB` segments filtered), `31` disjoint Real Validation episodes (`best_val_acc = 76.8%`), and `42` untouched Held-Out Test episodes:

| Dataset (`42` Held-Out Test Eps) | Train Acc | Test Acc | Test Cost | Fairness $R_f$ |
| :--- | :---: | :---: | :---: | :---: |
| **`HaifaBay`** (Surface) | `83.2%` | **`81.9%`** | `0.000` | `+0.853` |
| **`Croatia`** (Underwater) | `100.0%` | **`100.0%`** | `0.000` | `+1.000` |
| **`AUV`** (Underwater) | `89.4%` | **`85.0%`** | `0.000` | `+0.918` |
| **`HearMyShip`** (Surface) | `95.0%` | **`58.8%`** | `0.000` | `+0.912` |
| **Aggregate (2-Class)** | — | **UW `90.7%` / Surf `76.1%`** | — | — |

### Real Held-Out Precision-Recall by `snr_band_db` (`task-1425`)

| Bin Mean `snr_band_db` | Acc | Surf `P / R / AP` | UW `P / R / AP` |
| :---: | :---: | :---: | :---: |
| **`-9.1 dB`** (`n=10`, UW only) | `88.2%` | `N/A (0 pos)` | `1.000 / 0.882 / 1.0000` |
| **`-2.5 dB`** (`n=18`, mixed) | **`84.7%`** | `0.905 / 0.739 / 0.9234` | `0.812 / 0.936 / 0.9526` |
| **`+1.8 dB`** (`n=10`, Surf only) | `77.3%` | `1.000 / 0.773 / 1.0000` | `N/A (0 pos)` |
| **`+5.5 dB`** (`n=2`, Surf only) | `100.0%` | `1.000 / 1.000 / 1.0000` | `N/A (0 pos)` |
| **`+13.3 dB`** (`n=2`, Surf only) | `33.8%` | `1.000 / 0.338 / 1.0000` | `N/A (0 pos)` |

---

## 4. Generated Plots (`drl/output/`)

![Train vs. Validation Accuracy](output/drl_transfer_train_vs_val_accuracy.png)

![Real Precision-Recall vs. SNR](output/drl_transfer_real_pr_snr.png)

![TiB Fairness Reward Results](output/drl_tib_fairness_reward_results.png)

![Per-Minute TiB Fairness Histograms](output/drl_minute_tib_fairness_histograms.png)

![Per-Minute TiB Change Comparison](output/drl_minute_tib_change_comparison.png)
