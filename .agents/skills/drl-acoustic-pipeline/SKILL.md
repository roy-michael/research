---
name: drl-acoustic-pipeline
description: >-
  Run, evaluate, and tune the 2-class Physics-Informed DRL (PPO) acoustic vessel
  classification pipeline (`drl/`), including Discrete(2) Categorical policy inference,
  multi-head physics rewards, regime activations, dynamic weighting modes
  (fixed, lagrangian, uncertainty, pareto), and low-SNR scooter/real WAV evaluation.
---

# 2-Class Physics-Informed DRL Acoustic Pipeline

Use this skill when working on `drl/` training, ablation scripts, weighting/activation tuning, or evaluating/fine-tuning on new real or synthetic underwater acoustic WAV datasets (e.g., low-SNR Scooter, HearMyShip, AUV, Croatia, Eilat).

## 1. Environment & Execution Rules

- **Python interpreter (Windows):** Always use `.venv\Scripts\python.exe -u` (never the WindowsApps `python` stub). Use `-u` for unbuffered live logs.
- **Git repository:** `.git` points outside the workspace (`C:/Users/Roy/research.git`), so `git` commands require `BypassSandbox: true`.
- **MATLAB:** If invoking MATLAB scripts, always use `C:\Program Files\MATLAB\R2026a\bin\matlab.exe`.
- **Data leakage rule:** Always split real recordings **by recording file**, never by 1-minute slice.

## 2. Core Architecture (`drl/`)

- **Classes:** `0 = Underwater Vessel` (`CLASS_UNDERWATER`), `1 = Surface Vessel` (`CLASS_SURFACE`).
- **Policy (`drl/rl/agent.py`, `drl/rl/env.py`):**
  - `PIMLActorCritic` uses a **`Discrete(2)` `Categorical(logits=...)`** policy (`actor_logits` + `get_logits(state)`), with no `[-5, +5]` logit clipping.
  - Reward head `r_class` is `1.0 if is_correct else -1.0`.
  - Policy entropy is differential-free and bounded in `[0, ln(2) ≈ 0.693]`.
  - Use `model.get_logits(s_tensor)` + `torch.softmax(..., dim=-1)` for Precision–Recall curves and margins.
- **Observation (`STABLE_STATE_INDICES` in `drl/config.py`):**
  - 7-D subset `(0, 1, 2, 3, 4, 8, 9)`: `[mu_tib, jain_tib, delta_tib, std_tib, bw_mean, snr_peak, ped_bw_mean]`.
  - `low_mid_ratio_db` (`spectral_tilt`) is **not** in `s_t`.
- **8-D Multi-Head Reward (`REWARD_COMPONENT_NAMES`):**
  - `[class, mean_tib, std_tib, jain_tib, delta_tib, bw_regime, pll_coherence, spectral_tilt]`
  - Default `REWARD_WEIGHTS = (0.01, 0.15, 0.15, 0.20, 0.20, 0.35, 0.25, 0.20)`.
  - `AcousticPIMLEnv` filters recordings below `min_signal_snr_db = -10.0`, and `spectral_tilt` is gated off below `snr_peak = 6.0 dB`.

## 3. Validated Findings (Activations & Weighting Modes)

- **Regime Activations (`drl/scripts/compare_regime_activations.py --no-class`):**
  - **Use zero-centered sigmoids** (`tanh`, `erf`, `sharp_tanh`, `asymmetric_piecewise`): ~89.0% Bellhop Test, ~92.3% Real Held-Out Test, `0.930–0.931` nAP even with `class = 0.0`.
  - **Avoid `exp_decay` and `gaussian_decay`:** Their shifted zero-crossings (`z < 0`) and flat `+1.0` saturation for `z >= 0` bias strongly toward Underwater (HearMyShip Surface drops to `67.8%` / `55.6%`).
  - **Avoid `log_ratio` on bounded `[0, 1]` TiB metrics:** Flattens `jain_tib` rewards (`+0.0289` vs. `+0.15–+0.17`).
  - **`spectral_tilt` warning:** Consistently negative on real data (`-0.0905` to `-0.1226`); consider setting its weight to `0.0` in `REWARD_WEIGHTS` for real-data training.
- **Weighting Modes (`TrainConfig.weighting_mode` in `drl/config.py`, `drl/scripts/compare_weighting_methods.py`):**
  - `fixed`: Static `REWARD_WEIGHTS` (`89.07%` BH, `92.32%` Real Test, `0.9305` nAP).
  - `lagrangian`: Anchors `lagrangian_class_weight = 1.0` and bounds physics multipliers `λ_k ∈ [0.0, 0.5]` (`88.93%` BH, `92.25%` Real Test, `0.9305` nAP). *Never normalize down `w_class` or let `λ_k` grow unbounded.*
  - `uncertainty`: Learns homoscedastic `1/σ_k²` from per-head critic MSE (`88.85%` BH, `92.22%` Real Test, `0.9309` nAP); automatically down-weights noisy heads (`spectral_tilt` $\to 0.1788$). Recommended for noisy/low-SNR regimes.
  - `pareto`: Conditions on `[s_t, 10.0 * w]` (`89.69%` Real Val, `93.50%` Real Test, `0.9322` nAP, `99.2%` Scooter, `97.8%` AUV); supports inference-time trade-off sweeps without retraining.

## 4. Workflows

### A. Run Bellhop Training or Ablations
- Bellhop-only PPO training & SNR PR evaluation:
  `.venv\Scripts\python.exe -u drl/main.py --bellhop-only --no-gui`
- Compare regime activations without classification reward:
  `.venv\Scripts\python.exe -u drl/scripts/compare_regime_activations.py --no-class`
- Compare `fixed`, `lagrangian`, `uncertainty`, and `pareto` (+ 10-point Pareto sweep):
  `.venv\Scripts\python.exe -u drl/scripts/compare_weighting_methods.py`

### B. Evaluate & Fine-Tune on New Low-SNR Scooter (or Real WAV) Data
1. **Inspect audio & SNR:** Verify `fs`, channels, and local `snr_band_db` / `snr_peak` via `OfflineFeatureExtractor` (`drl/dsp/feature_extractor.py`).
2. **Zero-shot evaluation:** Run `drl/scripts/classify_croatia_2026_drl.py` (or generalize `--input-dir` / `--out-dir`) using `drl/output/ppo_model.pt`, and check SNR-bucketed recall via `evaluate_precision_recall_by_snr` / `group_real_dataset_by_snr_bins` in `drl/rl/agent.py`.
3. **Operating-point / noise robustness check:** Test `uncertainty` weighting and `pareto` `[s_t, 10.0 * w]` preference sweeps if low-SNR recall needs boosting.
4. **Transfer fine-tuning (if needed):** Add file-split low-SNR Scooter WAVs (`target_class = 0`) to `TRANSFER_DATASET_CONFIGS` in `drl/config.py`, rebuild the real feature cache, and run `.venv\Scripts\python.exe -u drl/scripts/transfer_train_real.py` to produce `drl/output/ppo_best_val_model.pt`.

## 5. Verification Checklist
- Confirm `Final Epoch Policy Entropy <= 0.693` (and trending down from `0.693`).
- Confirm no `[-5, +5]` logit clipping remains in inference scripts.
- Inspect generated plots in `drl/output/` (`drl_weighting_methods_comparison.png`, `drl_pareto_front_sweep.png`, `drl_activation_comparison_no_class.png`, `drl_activation_reward_components_no_class.png`) for axis clipping or legend overlap.
