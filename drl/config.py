"""
Centralized configuration for the Physics-Informed Deep Reinforcement Learning (DRL)
pipeline on the real HaifaBay, Croatia, and AUV acoustic datasets.
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# DEFAULT_RECORDINGS_DIR = r"D:\RoyStudies\Recordings"
DEFAULT_RECORDINGS_DIR = r"C:\Users\Roy\Recordings"
OUTPUT_PLOT_PATH = os.path.join(OUTPUT_DIR, "drl_real_datasets_results.png")
OUTPUT_FAIRNESS_PLOT_PATH = os.path.join(OUTPUT_DIR, "drl_tib_fairness_reward_results.png")
OUTPUT_FAIRNESS_HIST_PATH = os.path.join(OUTPUT_DIR, "drl_minute_tib_fairness_histograms.png")
OUTPUT_FAIRNESS_CHANGE_PATH = os.path.join(OUTPUT_DIR, "drl_minute_tib_change_comparison.png")
OUTPUT_LIVE_DASHBOARD_PATH = os.path.join(OUTPUT_DIR, "drl_live_training_verification.png")
OUTPUT_PR_SNR_PLOT_PATH = os.path.join(OUTPUT_DIR, "drl_precision_recall_snr.png")
OUTPUT_REAL_PR_SNR_PLOT_PATH = os.path.join(OUTPUT_DIR, "drl_real_precision_recall_snr.png")
OUTPUT_TRAIN_VAL_ACC_PATH = os.path.join(OUTPUT_DIR, "drl_train_vs_val_accuracy.png")
FEATURE_CACHE_PATH = os.path.join(OUTPUT_DIR, "bellhop_2class_features_cache.pkl")
REAL_FEATURE_CACHE_PATH = os.path.join(OUTPUT_DIR, "real_2class_features_cache.pkl")
PPO_MODEL_PATH = os.path.join(OUTPUT_DIR, "ppo_model.pt")
BEST_PPO_MODEL_PATH = os.path.join(OUTPUT_DIR, "ppo_best_val_model.pt")
CPO_MODEL_PATH = os.path.join(OUTPUT_DIR, "cpo_model.pt")
CROATIA_2026_NC_DIR = os.path.join(DEFAULT_RECORDINGS_DIR, "croatia_2026_nc")

# 2-Class Classification Constants (Underwater Vessel vs. Surface Vessel)
CLASS_UNDERWATER = 0
CLASS_SURFACE = 1
CLASS_NAMES = ["Underwater Vessel", "Surface Vessel"]
NUM_CLASSES = 2

EVAL_SNR_LEVELS_DB: List[float] = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]

BELLHOP_DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "BELLHOP_Underwater",
        "default_class": CLASS_UNDERWATER,
        "dataset_id": 0,
        "f_low": 300.0,
        "f_high": 1600.0,
        "theta_g": float(np.deg2rad(12.0)),
        "max_vz": 0.35,
        "fw_est": 0.12,
    },
    {
        "name": "BELLHOP_Surface",
        "default_class": CLASS_SURFACE,
        "dataset_id": 1,
        "f_low": 20.0,
        "f_high": 1000.0,
        "theta_g": float(np.deg2rad(2.5)),
        "max_vz": 1.85,
        "fw_est": 0.22,
    },
]

REAL_DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "HaifaBay",
        "rel_path": r"20250805_Haifa_bay_LME",
        "recursive": False,
        "train_eps": 36,
        "test_eps": 12,
        "default_class": CLASS_SURFACE,
        "dataset_id": 0,
        "f_low": 20.0,
        "f_high": 1000.0,
        "theta_g": float(np.deg2rad(2.5)),
        "max_vz": 1.85,
        "fw_est": 0.22,
    },
    {
        "name": "Croatia",
        "rel_path": r"Croatia\wav\merged",
        "default_class": CLASS_UNDERWATER,
        "dataset_id": 1,
        "f_low": 400.0,
        "f_high": 1600.0,
        "theta_g": float(np.deg2rad(12.0)),
        "max_vz": 0.35,
        "fw_est": 0.15,
    },
    {
        "name": "AUV",
        "rel_path": r"AUVExp_1_26",
        "default_class": CLASS_UNDERWATER,
        "dataset_id": 2,
        "f_low": 300.0,
        "f_high": 1400.0,
        "theta_g": float(np.deg2rad(14.0)),
        "max_vz": 0.25,
        "fw_est": 0.12,
        "train_eps": 36,
        "test_eps": 12,
    },
    {
        "name": "HearMyShip",
        "rel_path": r"hear_my_ship\V1",
        "default_class": CLASS_SURFACE,
        "dataset_id": 4,
        "f_low": 20.0,
        "f_high": 1200.0,
        "theta_g": float(np.deg2rad(4.0)),
        "max_vz": 1.50,
        "fw_est": 0.20,
        "train_eps": 36,
        "test_eps": 12,
    },
]


@dataclass
class DSPConfig:
    """Parameters for 60s (1-minute) segment loading, 0.5s watershed slicing, multiscale TiB Fairness, and Digital PLL."""
    base_dir: str = DEFAULT_RECORDINGS_DIR
    target_fs: float = 4800.0
    segment_duration_sec: float = 60.0
    buffer_sec: float = 0.5
    tib_tolerance_hz: float = 10.0
    tib_min_win_sec: float = 2.0
    tib_max_win_sec: float = 60.0
    tib_win_step_sec: float = 2.0
    pll_bandpass_margin_hz: float = 80.0
    pll_loop_bw_hz: float = 18.0
    pll_damping_zeta: float = 0.707
    pll_max_freq_dev_hz: float = 60.0
    train_eps_per_dataset: int = 18
    test_eps_per_dataset: int = 6
    test_file_fraction: float = 0.25
    use_cache: bool = True
    num_workers: int = max(4, (os.cpu_count() or 8) - 2)
    use_bellhop_synthetic: bool = True
    bellhop_train_eps_per_class: int = 150
    bellhop_test_eps_per_class: int = 25
    bellhop_train_snr_range_db: tuple = (-10.0, 20.0)
    eval_snr_levels_db: List[float] = field(default_factory=lambda: list(EVAL_SNR_LEVELS_DB))


# Stable 7-D subset of the 11-D extracted feature vector s_t:
#   [0: mu_tib, 1: jain_tib, 2: delta_tib, 3: std_tib, 4: bw_mean, 8: snr_peak, 9: ped_bw_mean]
STABLE_STATE_INDICES = (0, 1, 2, 3, 4, 8, 9)

# Multi-objective 2-D vector reward components:
#   [0: class, 1: tib_fair]
REWARD_COMPONENT_NAMES = ("class", "tib_fair")
NUM_REWARD_COMPONENTS = len(REWARD_COMPONENT_NAMES)
REWARD_WEIGHTS = (1.0, 0.45)


@dataclass
class TrainConfig:
    """Hyperparameters for 2-Class Physics-Informed PPO and CPO agent training."""
    reward_mode: str = "tib_fairness"  # "tib_fairness" or "pll_watershed"
    state_indices: tuple = STABLE_STATE_INDICES
    state_dim: int = len(STABLE_STATE_INDICES)  # [mu_tib, jain_tib, delta_tib, std_tib, bw_mean, snr_peak, ped_bw_mean]
    action_dim: int = 2  # [logit_underwater, logit_surface]
    reward_dim: int = NUM_REWARD_COMPONENTS
    reward_weights: tuple = REWARD_WEIGHTS
    num_classes: int = NUM_CLASSES
    hidden_dim: int = 64
    epochs: int = 45
    steps_per_epoch: int = 1200
    update_iters: int = 8
    lr_actor_critic: float = 8e-4
    lr_lambda: float = 8e-2
    gamma: float = 0.99
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    cost_limit: float = 0.05
    ppo_soft_lambda: float = 0.05
    eval_interval: int = 1
    seed: int = 42
    dataset_configs: List[Dict[str, Any]] = field(default_factory=lambda: BELLHOP_DATASET_CONFIGS)
