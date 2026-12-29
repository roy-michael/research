"""
Gymnasium Reinforcement Learning environment (`drl.rl.env.AcousticPIMLEnv`) with
decoupled physics-informed rewards (Multiscale TiB, Jain's Fairness, Narrowband Regime,
PLL Coherence) and Constrained Policy Optimization (CPO) costs.
"""

from functools import partial
import math
from typing import List, Dict, Any, Callable, Optional, Tuple, Sequence
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import (
    CLASS_UNDERWATER,
    CLASS_SURFACE,
    CLASS_NAMES,
    NUM_CLASSES,
    STABLE_STATE_INDICES,
    NUM_REWARD_COMPONENTS,
    REWARD_COMPONENT_NAMES,
    REWARD_WEIGHTS,
    PHYSICS_REGIME_PARAMS,
)
from rl.types import StateContext, ActionDecision, StepOutcome, StepStats


ActionFn = Callable[[np.ndarray, StateContext], ActionDecision]
StateActionHook = Callable[[ActionDecision, StateContext], ActionDecision]
RewardFn = Callable[[ActionDecision, StateContext, Sequence[float]], Tuple[np.ndarray, Dict[str, float]]]


REGIME_ACTIVATIONS: Dict[str, Callable[[float], float]] = {
    "tanh": lambda z: float(np.tanh(z)),
    "sharp_tanh": lambda z: float(np.tanh(4.0 * z)),
    "erf": lambda z: float(math.erf(z)),
    "exp_decay": lambda z: float(2.0 * np.exp(min(z, 0.0)) - 1.0),
    "gaussian_decay": lambda z: float(2.0 * np.exp(-(min(z, 0.0) ** 2)) - 1.0),
    "log_ratio": lambda z: float(np.tanh(z)),
    "asymmetric_piecewise": lambda z: float(np.tanh(3.0 * z)),
}


def _continuous_regime_score(
    pred_class: int,
    feature_val: float,
    threshold: float,
    scale: float,
    activation: str = "tanh",
) -> float:
    """
    Computes a bounded physical-consistency reward in [-1, 1] from `z = (feature_val - threshold) / scale`
    using the selected `activation` in `REGIME_ACTIVATIONS`:
      - `tanh`:                 tanh(z)
      - `sharp_tanh`:           tanh(4.0 * z)  (calibrated steep soft-step, alpha=4)
      - `erf`:                  erf(z)         (Gaussian CDF-shaped boundary)
      - `exp_decay`:            2*exp(min(z, 0)) - 1   (shifted exponential potential well)
      - `gaussian_decay`:       2*exp(-min(z, 0)^2) - 1 (shifted Gaussian potential well)
      - `log_ratio`:            tanh(2.0 * sign(scale) * ln(x / tau)) when x, tau > 0, else tanh(z)
      - `asymmetric_piecewise`: steep tanh(3*z) for Underwater; mild 0.25x penalty on Surface tonal FPs
    """
    if activation not in REGIME_ACTIVATIONS:
        raise ValueError(f"Unknown regime_activation={activation!r}; expected one of {tuple(REGIME_ACTIVATIONS)}")

    z = (feature_val - threshold) / scale
    if activation == "log_ratio" and feature_val > 0.0 and threshold > 0.0:
        uw_affinity = float(np.tanh(2.0 * np.sign(scale) * np.log(feature_val / threshold)))
    elif activation == "asymmetric_piecewise":
        if pred_class == CLASS_UNDERWATER:
            return float(np.tanh(3.0 * z))
        # Surface prediction: full reward when z < 0 (broadband/chaotic), mild 0.25x penalty when tonal (z >= 0)
        return -float(np.tanh(z)) if z < 0.0 else -0.25 * float(np.tanh(z))
    else:
        uw_affinity = REGIME_ACTIVATIONS[activation](z)

    return uw_affinity if pred_class == CLASS_UNDERWATER else -uw_affinity


def compute_state_reward_vector(
    action_out: ActionDecision,
    state_context: StateContext,
    reward_weights: Sequence[float] = REWARD_WEIGHTS,
    regime_params: Dict[str, tuple] = PHYSICS_REGIME_PARAMS,
    regime_activation: str = "tanh",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Computes the 8-D multi-objective vector reward using `PHYSICS_REGIME_PARAMS`:
      - [0] `class`:         Supervised classification accuracy + logit margin (label-dependent)
      - [1] `mean_tib`:      Continuous multiscale mean TiB affinity (label-independent)
      - [2] `std_tib`:       Continuous multiscale TiB dispersion affinity (label-independent)
      - [3] `jain_tib`:      Continuous Jain's scale-uniformity fairness affinity (label-independent)
      - [4] `delta_tib`:     Continuous TiB scale drift affinity (label-independent)
      - [5] `bw_regime`:     Continuous narrowband vs. broadband regime affinity (label-independent)
      - [6] `pll_coherence`: Continuous Digital PLL phase-lock & envelope affinity (label-independent)
      - [7] `spectral_tilt`: Continuous low-to-mid spectral tilt affinity (label-independent)
    """
    step_data = state_context.step_data
    meta = state_context.meta

    pred_class = int(action_out.pred_class)
    target_class = int(meta["target_class"])
    is_correct = int(pred_class == target_class)

    # 0. Classification accuracy reward (the ONLY head tied to ground-truth labels)
    r_class = 1.0 if is_correct else -1.0

    # 1-4. Continuous Multiscale TiB Fairness & Scale-Drift components
    r_mean_tib = _continuous_regime_score(pred_class, float(step_data["minute_mean_tib"]), *regime_params["mean_tib"], activation=regime_activation)
    r_std_tib = _continuous_regime_score(pred_class, float(step_data["minute_std_tib"]), *regime_params["std_tib"], activation=regime_activation)
    r_jain_tib = _continuous_regime_score(pred_class, float(step_data["minute_fair_tib"]), *regime_params["jain_tib"], activation=regime_activation)
    r_delta_tib = _continuous_regime_score(pred_class, float(step_data["minute_delta_tib"]), *regime_params["delta_tib"], activation=regime_activation)

    # 5. Narrowband vs. Broadband regime (watershed & pedestal bandwidth)
    bw_mean = float(step_data["bw_mean"])
    ped_bw_mean = float(step_data.get("pedestal_bw_mean", bw_mean))
    r_bw_main = _continuous_regime_score(pred_class, bw_mean, *regime_params["bw_mean"], activation=regime_activation)
    r_bw_ped = _continuous_regime_score(pred_class, ped_bw_mean, *regime_params["pedestal_bw_mean"], activation=regime_activation)
    r_bw_regime = 0.5 * (r_bw_main + r_bw_ped)

    # 6. Digital PLL phase-lock & Hilbert envelope coherence
    r_plv = _continuous_regime_score(pred_class, float(step_data["plv_r"]), *regime_params["plv_r"], activation=regime_activation)
    r_freq = _continuous_regime_score(pred_class, float(step_data["inst_freq_std"]), *regime_params["inst_freq_std"], activation=regime_activation)
    r_masd = _continuous_regime_score(pred_class, float(step_data.get("masd", 0.0)), *regime_params["masd"], activation=regime_activation)
    r_pll_coherence = (r_plv + r_freq + r_masd) / 3.0

    # 7. Low-to-mid spectral tilt (gated by SNR so background noise floor does not dominate)
    snr_peak = float(step_data.get("snr_peak", 10.0))
    min_snr_db = float(regime_params["spectral_tilt_min_snr_db"][0])
    if snr_peak >= min_snr_db:
        r_spectral_tilt = _continuous_regime_score(
            pred_class, float(step_data.get("low_mid_ratio_db", 0.0)), *regime_params["low_mid_ratio_db"], activation=regime_activation
        )
    else:
        r_spectral_tilt = 0.0

    # 8. Soft-AND / Min conjunction across (bw_regime, pll_coherence, mean_tib) BEFORE asymmetry:
    # prevents additive compensation when a surface vessel has tonal coherence but wide bandwidth
    sign_uw = 1.0 if pred_class == CLASS_UNDERWATER else -1.0
    uw_conj = min(sign_uw * r_bw_regime, sign_uw * r_pll_coherence, sign_uw * r_mean_tib)
    r_conjunction = uw_conj if pred_class == CLASS_UNDERWATER else -uw_conj

    # Selective asymmetric penalty for Surface predictions on tonal-prone features (jain_tib, pll_coherence)
    if pred_class == CLASS_SURFACE:
        if r_jain_tib < 0.0:
            r_jain_tib *= 0.25
        if r_pll_coherence < 0.0:
            r_pll_coherence *= 0.25

    raw_values = (
        r_class,
        r_mean_tib,
        r_std_tib,
        r_jain_tib,
        r_delta_tib,
        r_bw_regime,
        r_pll_coherence,
        r_spectral_tilt,
        r_conjunction,
    )
    weights = [float(w) for w in reward_weights[:len(REWARD_COMPONENT_NAMES)]]
    weighted_vec = np.array([w * r for w, r in zip(weights, raw_values)], dtype=np.float32)
    component_rewards = {
        name: float(w * r) for name, w, r in zip(REWARD_COMPONENT_NAMES, weights, raw_values)
    }
    return weighted_vec, component_rewards


def default_action_fn(action: Any, state_context: StateContext) -> ActionDecision:
    """
    Default function-based action decoder mapping a discrete class index (or raw logits)
    to `ActionDecision`.
    """
    act_arr = np.asarray(action)
    if act_arr.ndim == 0 or act_arr.size == 1:
        pred_class = int(act_arr.item())
        probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        probs[pred_class] = 1.0
        class_logits = np.zeros(NUM_CLASSES, dtype=np.float32)
    else:
        class_logits = np.asarray(act_arr[:NUM_CLASSES], dtype=np.float32)
        shift_logits = class_logits - np.max(class_logits)
        exp_l = np.exp(shift_logits)
        probs = exp_l / (np.sum(exp_l) + 1e-8)
        pred_class = int(np.argmax(class_logits))
    return ActionDecision(
        class_logits=class_logits,
        probs=probs,
        pred_class=pred_class,
    )


class AcousticPIMLEnv(gym.Env):
    r"""
    Gymnasium RL Environment operating as a pure 2-Class Classifier (assuming upstream detection)
    on pre-extracted DSP, Multiscale TiB Scale-Uniformity Fairness, and Net SNR feature vectors:
      - Class 0: Underwater Vessel (narrowband motor harmonic, phase locked, scale-invariant TiB)
      - Class 1: Surface Vessel (broadband cavitation, multipath spreading, negative TiB drift)
    """

    def __init__(
        self,
        dataset: List[Dict[str, Any]],
        balanced_sampling: bool = True,
        reward_mode: str = "tib_fairness",
        state_indices=None,
        action_fn: Optional[ActionFn] = None,
        state_action_hooks: Optional[List[StateActionHook]] = None,
        reward_fn: Optional[RewardFn] = None,
        reward_weights: Sequence[float] = REWARD_WEIGHTS,
        regime_activation: str = "tanh",
        filter_noise_only: bool = True,
        min_signal_snr_db: float = -10.0,
        pareto_conditioning: bool = False,
        pareto_alpha: float = 1.0,
        pareto_eval_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.balanced_sampling = balanced_sampling
        self.reward_mode = reward_mode
        self.regime_activation = regime_activation
        self.state_indices = list(STABLE_STATE_INDICES if state_indices is None else state_indices)
        self.action_fn: ActionFn = action_fn if action_fn is not None else default_action_fn
        self.state_action_hooks: List[StateActionHook] = list(state_action_hooks) if state_action_hooks else []
        self.reward_fn: RewardFn = (
            reward_fn if reward_fn is not None else partial(compute_state_reward_vector, regime_activation=regime_activation)
        )
        self.reward_weights: Tuple[float, ...] = tuple(float(w) for w in reward_weights)
        self.pareto_conditioning = bool(pareto_conditioning)
        self.pareto_alpha = float(pareto_alpha)
        if pareto_eval_weights is not None:
            w_ev = np.asarray(pareto_eval_weights, dtype=np.float32)
            self.pareto_eval_weights = w_ev / max(1e-8, float(np.sum(w_ev)))
        else:
            self.pareto_eval_weights = None
        self.current_pareto_w = np.full(NUM_REWARD_COMPONENTS, 1.0 / NUM_REWARD_COMPONENTS, dtype=np.float32)

        # Enforce Classifier-only assumption by filtering out empty or pure ambient noise recordings
        if filter_noise_only:
            filtered = []
            for rec in dataset:
                if not rec.get("steps"):
                    continue
                meta = rec.get("metadata", {})
                if meta.get("is_noise_only", False):
                    continue
                rec_snr = float(meta.get("snr_band_db", meta.get("snr_peak", 10.0)))
                if rec_snr >= min_signal_snr_db:
                    filtered.append(rec)
            self.dataset = filtered if filtered else dataset
        else:
            self.dataset = dataset

        self.class_indices = {
            c: [i for i, d in enumerate(self.dataset) if d["metadata"]["target_class"] == c]
            for c in range(NUM_CLASSES)
        }
        self.available_classes = [c for c, idxs in self.class_indices.items() if len(idxs) > 0]

        self.current_rec = None
        self.step_idx = 0

        # Action: discrete class index (0: Underwater, 1: Surface)
        self.action_space = spaces.Discrete(NUM_CLASSES)

        # Observation: continuous physical features (plus Pareto preference vector if enabled)
        obs_dim = len(self.state_indices) + (NUM_REWARD_COMPONENTS if self.pareto_conditioning else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

    def _select_state(self, raw_s_t: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_s_t, dtype=np.float32)[self.state_indices]
        if self.pareto_conditioning:
            # Scale preference vector into the same numeric range as physical features so the MLP attends to it
            return np.concatenate([s, 10.0 * self.current_pareto_w], axis=0)
        return s

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.pareto_conditioning:
            if options and "pareto_weights" in options and options["pareto_weights"] is not None:
                w = np.asarray(options["pareto_weights"], dtype=np.float32)
                self.current_pareto_w = w / max(1e-8, float(np.sum(w)))
            elif self.pareto_eval_weights is not None:
                self.current_pareto_w = self.pareto_eval_weights.copy()
            else:
                # Sample w_class in [0.3, 1.0] from Beta(0.2, 0.2) to avoid single-class collapse
                alpha = float(0.3 + 0.7 * np.random.beta(0.2, 0.2))
                phys_base = np.array(REWARD_WEIGHTS[1:NUM_REWARD_COMPONENTS], dtype=np.float32)
                phys_base = phys_base / max(1e-8, float(np.sum(phys_base)))
                w = np.concatenate([[alpha], (1.0 - alpha) * phys_base]).astype(np.float32)
                self.current_pareto_w = w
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

    def register_action_hook(self, hook: StateActionHook) -> None:
        """Registers a state-dependent hook `(ActionDecision, StateContext) -> ActionDecision`."""
        self.state_action_hooks.append(hook)

    def _build_state_context(self) -> StateContext:
        """Collects the current step's functional `StateContext`."""
        step_data = self.current_rec["steps"][self.step_idx]
        meta = self.current_rec["metadata"]
        raw_s_t = step_data["s_t"]
        return StateContext(
            state=self._select_state(raw_s_t),
            raw_s_t=raw_s_t,
            step_data=step_data,
            meta=meta,
        )

    def _process_agent_input(
        self,
        action: np.ndarray,
        state_context: StateContext,
    ) -> ActionDecision:
        """Input stage: decodes raw agent action via `action_fn` and applies state-based hooks."""
        action_out = self.action_fn(action, state_context)
        for hook in self.state_action_hooks:
            action_out = hook(action_out, state_context)
        return action_out

    def _compute_step_outcome(
        self,
        action_out: ActionDecision,
        state_context: StateContext,
    ) -> StepOutcome:
        """Computes the functional RL `StepOutcome` (vector reward, physical constraint cost, correctness)."""
        step_data = state_context.step_data
        meta = state_context.meta

        probs = action_out.probs
        pred_class = int(action_out.pred_class)
        target_class = int(meta["target_class"])
        is_correct = int(pred_class == target_class)
        p_target = float(probs[target_class])

        reward_vec, component_rewards = self.reward_fn(action_out, state_context, self.reward_weights)

        bw_sliding_hz = float(step_data["bw_mean"])
        jain_tib = float(step_data["minute_fair_tib"])
        delta_tib = float(step_data["minute_delta_tib"])
        coherence_violation = 1.0 if (
            (pred_class == CLASS_SURFACE and bw_sliding_hz < 25.0 and delta_tib > -0.05 and jain_tib >= 0.98)
            or (pred_class == CLASS_UNDERWATER and bw_sliding_hz > 80.0 and delta_tib < -0.30)
        ) else 0.0

        return StepOutcome(
            reward_vec=reward_vec,
            cost=float(coherence_violation),
            target_class=target_class,
            is_correct=is_correct,
            p_target=p_target,
            component_rewards=component_rewards,
        )

    def _advance_step(self) -> Tuple[np.ndarray, bool]:
        """Advances episode index and returns `(next_state, terminated)`."""
        self.step_idx += 1
        terminated = self.step_idx >= len(self.current_rec["steps"])
        next_state = (
            self._select_state(self.current_rec["steps"][self.step_idx]["s_t"])
            if not terminated else np.zeros(len(self.state_indices), dtype=np.float32)
        )
        return next_state, terminated

    def _build_step_stats(
        self,
        action_out: ActionDecision,
        state_context: StateContext,
        outcome: StepOutcome,
    ) -> StepStats:
        """Output stage: builds `StepStats` observability metrics separate from `StepOutcome`."""
        step_data = state_context.step_data
        meta = state_context.meta
        pred_class = int(action_out.pred_class)
        bw_sliding_hz = float(step_data["bw_mean"])
        snr_peak_db = float(step_data.get("snr_peak", 10.0))

        return StepStats(
            dataset_name=meta["dataset_name"],
            pred_class_name=CLASS_NAMES[pred_class],
            target_class_name=meta["target_class_name"],
            bw_action_hz=float(action_out.extras.get("bw_action_hz", bw_sliding_hz)),
            target_bw_hz=bw_sliding_hz,
            bw_regime_reward=outcome.component_rewards.get("bw_regime", 0.0),
            fairness_regime_reward=sum(
                outcome.component_rewards.get(k, 0.0)
                for k in ("mean_tib", "std_tib", "jain_tib", "delta_tib")
            ),
            plv_r=float(step_data["plv_r"]),
            tib=float(step_data["tib"]),
            minute_mean_tib=float(step_data["minute_mean_tib"]),
            minute_std_tib=float(step_data["minute_std_tib"]),
            minute_fair_tib=float(step_data["minute_fair_tib"]),
            minute_delta_tib=float(step_data["minute_delta_tib"]),
            snr_peak=snr_peak_db,
            snr_band_db=float(meta.get("snr_band_db", step_data.get("snr_band_db", snr_peak_db))),
            freq_verif_err=float(step_data["freq_verif_err"]),
        )

    def step(self, action):
        state_context = self._build_state_context()
        action_out = self._process_agent_input(action, state_context)
        outcome = self._compute_step_outcome(action_out, state_context)
        next_state, terminated = self._advance_step()
        stats = self._build_step_stats(action_out, state_context, outcome)
        info = stats.to_info_dict(action_out, outcome)
        if self.pareto_conditioning:
            info["pareto_w"] = self.current_pareto_w.copy()
        return next_state, outcome.reward_vec, terminated, False, info