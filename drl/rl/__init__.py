"""
Reinforcement Learning package (`drl.rl`):
  - `env`:   Gymnasium RL environment (`AcousticPIMLEnv`) with Multiscale TiB & Jain's Fairness rewards
    and CPO physical/coherence constraints.
  - `agent`: Dual-critic Actor-Critic network (`PIMLActorCritic`), PPO/CPO trainer (`train_piml_agent`),
    and deterministic per-dataset evaluator (`evaluate_agent_by_dataset`).
"""

from rl.env import AcousticPIMLEnv, default_action_fn, compute_state_reward_vector
from rl.types import (
    StateContext,
    ActionDecision,
    StepOutcome,
    RolloutBatch,
    StepStats,
    TrainingHistory,
    DatasetEvalStats,
    BinaryPRStats,
    SNREvalStats,
)
from rl.agent import (
    PIMLActorCritic,
    train_piml_agent,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_by_snr,
    evaluate_precision_recall_on_dataset,
    group_real_dataset_by_snr_bins,
)

__all__ = [
    "AcousticPIMLEnv",
    "default_action_fn",
    "compute_state_reward_vector",
    "StateContext",
    "ActionDecision",
    "StepOutcome",
    "RolloutBatch",
    "StepStats",
    "TrainingHistory",
    "DatasetEvalStats",
    "BinaryPRStats",
    "SNREvalStats",
    "PIMLActorCritic",
    "train_piml_agent",
    "evaluate_agent_by_dataset",
    "evaluate_precision_recall_by_snr",
    "evaluate_precision_recall_on_dataset",
    "group_real_dataset_by_snr_bins",
]

