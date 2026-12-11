"""
Typed data structures for `drl.rl`, cleanly separated into:
  1. Functional / Runtime Datatypes: state, action, reward/cost, and rollout buffers
     used by `AcousticPIMLEnv` and PPO updates.
  2. Metrics & Statistics Datatypes: telemetry, training history, dataset evaluation,
     and Precision-Recall statistics used for logging and visualization.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


# ==============================================================================
# 1. Functional / Runtime Datatypes
# ==============================================================================

@dataclass
class StateContext:
    """Inputs observed at a single environment step prior to action decoding."""
    state: np.ndarray
    raw_s_t: np.ndarray
    step_data: Dict[str, Any]
    meta: Dict[str, Any]


@dataclass
class ActionDecision:
    """Decoded agent action produced by `action_fn` and optional `state_action_hooks`."""
    class_logits: np.ndarray
    probs: np.ndarray
    pred_class: int
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StepOutcome:
    """Core RL transition outcome (vector reward, constraint cost, classification target/hit)."""
    reward_vec: np.ndarray
    cost: float
    target_class: int
    is_correct: int
    p_target: float
    component_rewards: Dict[str, float] = field(default_factory=dict)


@dataclass
class RolloutBatch:
    """On-policy rollout buffer collected during a single PPO epoch."""
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    rewards: List[np.ndarray] = field(default_factory=list)
    costs: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    accs: List[int] = field(default_factory=list)
    targets: List[int] = field(default_factory=list)
    pred_classes: List[int] = field(default_factory=list)
    p_targets: List[float] = field(default_factory=list)
    margins: List[float] = field(default_factory=list)
    pareto_weights: List[np.ndarray] = field(default_factory=list)
    ds_rollout_accs: Dict[str, List[int]] = field(default_factory=dict)


# ==============================================================================
# 2. Metrics & Statistics Datatypes
# ==============================================================================

@dataclass
class StepStats:
    """Non-functional observability metrics emitted in `env.step` `info`."""
    dataset_name: str
    pred_class_name: str
    target_class_name: str
    bw_action_hz: float
    target_bw_hz: float
    bw_regime_reward: float
    fairness_regime_reward: float
    plv_r: float
    tib: float
    minute_mean_tib: float
    minute_std_tib: float
    minute_fair_tib: float
    minute_delta_tib: float
    snr_peak: float
    snr_band_db: float
    freq_verif_err: float

    def to_info_dict(self, action_out: ActionDecision, outcome: StepOutcome) -> Dict[str, Any]:
        """Merges functional outcome and observability stats into Gymnasium's `info` dict."""
        # Separate classification reward from pure physics-informed rewards
        class_reward = outcome.component_rewards.get("class", 0.0)
        physics_reward = sum(
            v for k, v in outcome.component_rewards.items() if k != "class"
        )
        r_tib_fair = sum(
            outcome.component_rewards.get(k, 0.0)
            for k in ("mean_tib", "std_tib", "jain_tib", "delta_tib")
        )

        return {
            # Functional fields
            "cost": outcome.cost,
            "reward_vec": outcome.reward_vec,
            "correct": outcome.is_correct,
            "pred_class": action_out.pred_class,
            "target_class": outcome.target_class,
            "p_target": outcome.p_target,
            "probs": action_out.probs,
            "class_logits": action_out.class_logits,
            "component_rewards": outcome.component_rewards,
            "class_reward": class_reward,
            "physics_reward": physics_reward,
            "r_tib_fair": r_tib_fair,
            "bw_regime_reward": outcome.component_rewards.get("bw_regime", 0.0),
            "pll_coherence_reward": outcome.component_rewards.get("pll_coherence", 0.0),
            # Metrics / statistics fields
            "dataset_name": self.dataset_name,
            "pred_class_name": self.pred_class_name,
            "target_class_name": self.target_class_name,
            "bw_action_hz": self.bw_action_hz,
            "target_bw_hz": self.target_bw_hz,
            "bw_regime_reward_stat": self.bw_regime_reward,
            "fairness_regime_reward": self.fairness_regime_reward,
            "plv_r": self.plv_r,
            "tib": self.tib,
            "minute_mean_tib": self.minute_mean_tib,
            "minute_std_tib": self.minute_std_tib,
            "minute_fair_tib": self.minute_fair_tib,
            "minute_delta_tib": self.minute_delta_tib,
            "snr_peak": self.snr_peak,
            "snr_band_db": self.snr_band_db,
            "freq_verif_err": self.freq_verif_err,
        }


@dataclass
class TrainingHistory:
    """Per-epoch training and validation metrics tracked across PPO training."""
    reward: List[float] = field(default_factory=list)
    cost: List[float] = field(default_factory=list)
    accuracy: List[float] = field(default_factory=list)
    train_overall_acc: List[float] = field(default_factory=list)
    val_overall_acc: List[float] = field(default_factory=list)
    lam: List[float] = field(default_factory=list)
    entropy: List[float] = field(default_factory=list)
    action_margin: List[float] = field(default_factory=list)
    val_action_margin: List[float] = field(default_factory=list)
    p_target_mean: List[float] = field(default_factory=list)
    val_p_target_mean: List[float] = field(default_factory=list)
    pred_surface_rate: List[float] = field(default_factory=list)
    val_pred_surface_rate: List[float] = field(default_factory=list)
    reward_components: Dict[str, List[float]] = field(default_factory=dict)
    val_reward_components: Dict[str, List[float]] = field(default_factory=dict)
    learned_weights: Dict[str, List[float]] = field(default_factory=dict)
    train_ds_acc: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_acc: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_cost: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_reward: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_bw_gate: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_target_bw: Dict[str, List[float]] = field(default_factory=dict)
    test_ds_snr: Dict[str, List[float]] = field(default_factory=dict)

    @classmethod
    def create(cls, ds_names: List[str], reward_names: List[str] = None) -> "TrainingHistory":
        r_names = list(reward_names) if reward_names is not None else []
        return cls(
            reward_components={r: [] for r in r_names},
            val_reward_components={r: [] for r in r_names},
            learned_weights={r: [] for r in r_names},
            train_ds_acc={n: [] for n in ds_names},
            test_ds_acc={n: [] for n in ds_names},
            test_ds_cost={n: [] for n in ds_names},
            test_ds_reward={n: [] for n in ds_names},
            test_ds_bw_gate={n: [] for n in ds_names},
            test_ds_target_bw={n: [] for n in ds_names},
            test_ds_snr={n: [] for n in ds_names},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reward": self.reward,
            "cost": self.cost,
            "accuracy": self.accuracy,
            "train_overall_acc": self.train_overall_acc,
            "val_overall_acc": self.val_overall_acc,
            "lambda": self.lam,
            "entropy": self.entropy,
            "action_margin": self.action_margin,
            "val_action_margin": self.val_action_margin,
            "p_target_mean": self.p_target_mean,
            "val_p_target_mean": self.val_p_target_mean,
            "pred_surface_rate": self.pred_surface_rate,
            "val_pred_surface_rate": self.val_pred_surface_rate,
            "reward_components": self.reward_components,
            "val_reward_components": self.val_reward_components,
            "learned_weights": self.learned_weights,
            "train_ds_acc": self.train_ds_acc,
            "test_ds_acc": self.test_ds_acc,
            "test_ds_cost": self.test_ds_cost,
            "test_ds_reward": self.test_ds_reward,
            "test_ds_bw_gate": self.test_ds_bw_gate,
            "test_ds_target_bw": self.test_ds_target_bw,
            "test_ds_snr": self.test_ds_snr,
        }


@dataclass
class DatasetEvalStats:
    """Aggregated evaluation statistics for a single dataset."""
    accuracy: float
    cost: float
    reward: float
    bw_gate_hz: float
    target_bw_hz: float
    bw_fit_reward: float
    fairness_regime_reward: float
    minute_mean_tib: float
    minute_std_tib: float
    minute_fair_tib: float
    minute_delta_tib: float
    snr_peak: float
    p_target_mean: float = 0.0
    action_margin_mean: float = 0.0
    pred_surface_rate: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    reward_components: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "cost": self.cost,
            "reward": self.reward,
            "bw_gate_hz": self.bw_gate_hz,
            "target_bw_hz": self.target_bw_hz,
            "bw_fit_reward": self.bw_fit_reward,
            "fairness_regime_reward": self.fairness_regime_reward,
            "minute_mean_tib": self.minute_mean_tib,
            "minute_std_tib": self.minute_std_tib,
            "minute_fair_tib": self.minute_fair_tib,
            "minute_delta_tib": self.minute_delta_tib,
            "snr_peak": self.snr_peak,
            "p_target_mean": self.p_target_mean,
            "action_margin_mean": self.action_margin_mean,
            "pred_surface_rate": self.pred_surface_rate,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "reward_components": self.reward_components,
        }


@dataclass
class BinaryPRStats:
    """Precision-Recall curve and summary metrics for a single binary class."""
    precision_curve: np.ndarray
    recall_curve: np.ndarray
    average_precision: float
    precision: float
    recall: float
    f1: float
    n_pos: int
    norm_precision_curve: Optional[np.ndarray] = None
    norm_average_precision: float = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "precision_curve": self.precision_curve,
            "recall_curve": self.recall_curve,
            "average_precision": self.average_precision,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "n_pos": self.n_pos,
            "norm_average_precision": self.norm_average_precision,
        }
        if self.norm_precision_curve is not None:
            out["norm_precision_curve"] = self.norm_precision_curve
        return out


@dataclass
class SNREvalStats:
    """Multi-class Precision-Recall and accuracy statistics for a single SNR bucket or scenario."""
    primary: BinaryPRStats
    accuracy: float
    n_samples: int
    by_class: Dict[int, BinaryPRStats]

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.primary.to_dict(),
            "accuracy": self.accuracy,
            "n_samples": self.n_samples,
            "by_class": {c: stats.to_dict() for c, stats in self.by_class.items()},
        }