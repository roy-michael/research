"""
Gymnasium Reinforcement Learning environment (`drl.rl.env.AcousticPIMLEnv`) with
physics-informed Multiscale TiB & Jain's Fairness rewards and Constrained Policy Optimization (CPO) costs.
"""

from typing import List, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import (
    CLASS_UNDERWATER,
    CLASS_SURFACE,
    CLASS_NAMES,
    NUM_CLASSES,
    STABLE_STATE_INDICES,
)


class AcousticPIMLEnv(gym.Env):
    r"""
    Gymnasium RL Environment operating on pre-extracted DSP, Multiscale TiB Scale-Uniformity Fairness,
    and Net SNR feature vectors s_t for 2-Class acoustic classification:
      - Class 0: Underwater Vessel (narrow motor harmonic, phase locked, scale invariant TiB)
      - Class 1: Surface Vessel (cavitation, multipath spreading, negative TiB drift)

    Observation Space (default 6-D stable subset):
      [mu_tib, jain_tib, delta_tib, std_tib, bw_norm, snr_norm]

    Action Space (2-D):
      [logit_underwater, logit_surface]
    """

    def __init__(
        self,
        dataset: List[Dict[str, Any]],
        balanced_sampling: bool = True,
        reward_mode: str = "tib_fairness",
        state_indices=None,
    ):
        super().__init__()
        self.dataset = dataset
        self.balanced_sampling = balanced_sampling
        self.reward_mode = reward_mode
        self.state_indices = list(STABLE_STATE_INDICES if state_indices is None else state_indices)

        self.class_indices = {
            c: [i for i, d in enumerate(dataset) if d["metadata"]["target_class"] == c]
            for c in range(NUM_CLASSES)
        }
        self.available_classes = [c for c, idxs in self.class_indices.items() if len(idxs) > 0]

        self.current_rec = None
        self.step_idx = 0

        # Action: [logit_underwater, logit_surface]
        self.action_space = spaces.Box(
            low=np.array([-5.0, -5.0], dtype=np.float32),
            high=np.array([5.0, 5.0], dtype=np.float32),
        )

        # Observation: continuous physical features (default 6-D stable subset)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.state_indices),), dtype=np.float32
        )

    def _select_state(self, raw_s_t: np.ndarray) -> np.ndarray:
        return np.asarray(raw_s_t, dtype=np.float32)[self.state_indices]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "rec_idx" in options:
            idx = options["rec_idx"]
        elif self.balanced_sampling and len(self.available_classes) > 1:
            chosen_cls = int(np.random.choice(self.available_classes))
            idx = int(np.random.choice(self.class_indices[chosen_cls]))
        else:
            idx = np.random.randint(0, len(self.dataset))

        self.current_rec = self.dataset[idx]
        self.step_idx = 0
        return self._select_state(self.current_rec["steps"][0]["s_t"]), {}

    def step(self, action):
        step_data = self.current_rec["steps"][self.step_idx]
        meta = self.current_rec["metadata"]
        s_t = step_data["s_t"]

        class_logits = np.clip(np.array(action[:NUM_CLASSES], dtype=np.float32), -5.0, 5.0)
        pred_class = int(np.argmax(class_logits))
        target_class = int(meta["target_class"])
        is_correct = int(pred_class == target_class)

        # Softmax probabilities over the 2 classes
        shift_logits = class_logits - np.max(class_logits)
        exp_l = np.exp(shift_logits)
        probs = exp_l / (np.sum(exp_l) + 1e-8)
        p_target = float(probs[target_class])

        plv_r = float(step_data["plv_r"])
        sigma_f_hz = float(step_data["inst_freq_std"])
        bw_sliding_hz = float(step_data["bw_mean"])
        tib_val = float(step_data["tib"])

        mu_tib = float(step_data["minute_mean_tib"])
        sigma_tib = float(step_data["minute_std_tib"])
        jain_tib = float(step_data["minute_fair_tib"])
        delta_tib = float(step_data["minute_delta_tib"])
        snr_peak_db = float(step_data.get("snr_peak", 10.0))

        # Simple 2-class accuracy + logit margin reward
        margin = float(class_logits[target_class] - class_logits[1 - target_class])
        class_reward = (1.0 if is_correct else -1.0) + 0.5 * float(np.tanh(margin))

        # Simple TiB fairness & scale-drift consistency reward
        uw_phys_ok = (jain_tib >= 0.94) and (delta_tib > -0.15)
        r_tib_fair = 1.0 if ((pred_class == CLASS_UNDERWATER) == uw_phys_ok) else -0.5

        fairness_regime_reward = r_tib_fair

        # 2-D Vector Reward: [class, tib_fair]
        reward_vec = np.array(
            [class_reward, r_tib_fair],
            dtype=np.float32,
        )
        reward_scalar = float(np.sum(reward_vec))

        coherence_violation = 1.0 if (
            (pred_class == CLASS_SURFACE and bw_sliding_hz < 25.0 and delta_tib > -0.05 and jain_tib >= 0.98)
            or (pred_class == CLASS_UNDERWATER and bw_sliding_hz > 80.0 and delta_tib < -0.30)
        ) else 0.0

        cost = float(coherence_violation)

        self.step_idx += 1
        terminated = self.step_idx >= len(self.current_rec["steps"])
        next_state = (
            self._select_state(self.current_rec["steps"][self.step_idx]["s_t"])
            if not terminated else np.zeros(len(self.state_indices), dtype=np.float32)
        )

        info = {
            "cost": cost,
            "reward_vec": reward_vec,
            "reward_scalar": reward_scalar,
            "correct": is_correct,
            "pred_class": pred_class,
            "target_class": target_class,
            "pred_class_name": CLASS_NAMES[pred_class],
            "target_class_name": meta["target_class_name"],
            "p_target": p_target,
            "probs": probs,
            "dataset_name": meta["dataset_name"],
            "bw_action_hz": bw_sliding_hz,
            "target_bw_hz": bw_sliding_hz,
            "bw_fit_reward": 0.0,
            "fairness_regime_reward": fairness_regime_reward,
            "r_tib_fair": r_tib_fair,
            "class_reward": class_reward,
            "plv_r": plv_r,
            "tib": tib_val,
            "minute_mean_tib": mu_tib,
            "minute_std_tib": sigma_tib,
            "minute_fair_tib": jain_tib,
            "minute_delta_tib": delta_tib,
            "snr_peak": snr_peak_db,
            "snr_band_db": float(meta.get("snr_band_db", step_data.get("snr_band_db", snr_peak_db))),
            "freq_verif_err": float(step_data["freq_verif_err"]),
        }
        return next_state, reward_vec, terminated, False, info

