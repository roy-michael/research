"""
Sim-to-Real Transfer Learning & Unseen-Site Verification (`drl/scripts/transfer_train_real.py`):
  1. Loads the BELLHOP synthetic pre-trained PPO checkpoint (`ppo_model.pt`).
  2. Partitions `real_train_dataset` strictly at the `source_file` level into:
       - Real Fine-Tune Train (~70% of files, filtering out quiet no-boat HaifaBay/HearMyShip segments)
       - Real Validation (~30% of files, evaluated every epoch to save `ppo_best_val_model.pt`)
  3. Keeps `real_test_dataset` (25% disjoint held-out WAVs) + `croatia_2026_nc` completely untouched
     until final held-out evaluation.
"""

import argparse
import glob
import os
import pickle
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BEST_PPO_MODEL_PATH,
    CLASS_SURFACE,
    CROATIA_2026_NC_DIR,
    DSPConfig,
    OUTPUT_DIR,
    OUTPUT_FAIRNESS_PLOT_PATH,
    PPO_MODEL_PATH,
    REAL_DATASET_CONFIGS,
    REAL_FEATURE_CACHE_PATH,
    STABLE_STATE_INDICES,
    TrainConfig,
)
from dsp.feature_extractor import OfflineFeatureExtractor
from rl import (
    AcousticPIMLEnv,
    PIMLActorCritic,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_by_snr,
    group_real_dataset_by_snr_bins,
    train_piml_agent,
)
from scripts.classify_croatia_2026_drl import classify_file_with_drl
from visualization import (
    plot_precision_recall_vs_snr,
    plot_train_vs_val_accuracy,
    plot_training_and_eval_results,
    print_evaluation_summary,
    print_snr_pr_summary,
)


def _is_active_episode(rec) -> bool:
    """Filters out quiet no-boat Surface segments and sparse/noise-only Underwater segments."""
    m = rec["metadata"]
    if m["dataset_name"] in ("HaifaBay", "HearMyShip") and m["target_class"] == CLASS_SURFACE:
        dtib = float(m["minute_tib_stats"]["delta_tib"])
        if float(m["bw_mean"]) < 48.0 and dtib >= -0.15:
            return False
    elif m["dataset_name"] in ("Croatia", "AUV"):
        if float(m.get("snr_band_db", 0.0)) < -7.5:
            return False
    return True


def split_real_train_val_by_file(real_train_dataset, val_fraction: float = 0.30):
    """Partitions `real_train_dataset` strictly by `(dataset_name, source_file)` with consistent active-target filtering."""
    by_ds_files = {}
    for rec in real_train_dataset:
        m = rec["metadata"]
        key = (m["dataset_name"], m["source_file"])
        by_ds_files.setdefault(m["dataset_name"], set()).add(key)

    rng = np.random.default_rng(42)
    val_keys = set()
    for ds_name, keys in by_ds_files.items():
        sorted_keys = sorted(keys)
        n_val = max(1, int(round(len(sorted_keys) * val_fraction)))
        if len(sorted_keys) <= 1:
            continue
        n_val = min(n_val, len(sorted_keys) - 1)
        perm = rng.permutation(len(sorted_keys))
        for idx in perm[:n_val]:
            val_keys.add(sorted_keys[int(idx)])

    ft_train, ft_val = [], []
    for rec in real_train_dataset:
        if not _is_active_episode(rec):
            continue
        m = rec["metadata"]
        if (m["dataset_name"], m["source_file"]) in val_keys:
            ft_val.append(rec)
        else:
            ft_train.append(rec)
    return ft_train, ft_val


def main():
    parser = argparse.ArgumentParser(description="Sim-to-Real Transfer Learning + croatia_2026_nc Evaluation")
    parser.add_argument("--epochs", type=int, default=15, help="Fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Fine-tuning learning rate")
    parser.add_argument("--skip-nc", action="store_true", help="Skip croatia_2026_nc WAV inference")
    args = parser.parse_args()

    if not os.path.exists(REAL_FEATURE_CACHE_PATH):
        raise FileNotFoundError(f"Real feature cache not found: {REAL_FEATURE_CACHE_PATH}")

    with open(REAL_FEATURE_CACHE_PATH, "rb") as f:
        cached = pickle.load(f)
    real_train_raw = cached["train_dataset"]
    real_test_raw = cached["test_dataset"]
    real_test_dataset = [r for r in real_test_raw if _is_active_episode(r)]

    ft_train, ft_val = split_real_train_val_by_file(real_train_raw, val_fraction=0.30)
    print("=" * 110)
    print("SIM-TO-REAL TRANSFER LEARNING (BELLHOP Pre-Trained -> Real Fine-Tune -> Held-Out Test + croatia_2026_nc)")
    print("=" * 110)
    print(f"  Real Fine-Tune Train : {len(ft_train)} active episodes")
    print(f"  Real Validation      : {len(ft_val)} active episodes (disjoint files, per-epoch checkpoint selection)")
    print(f"  Real Held-Out Test   : {len(real_test_dataset)} active episodes (from {len(real_test_raw)} untouched 25% WAV split)")

    state_indices = STABLE_STATE_INDICES
    cfg_default = TrainConfig()
    model = PIMLActorCritic(
        state_dim=cfg_default.state_dim,
        action_dim=cfg_default.action_dim,
        hidden_dim=cfg_default.hidden_dim,
        reward_dim=cfg_default.reward_dim,
    )
    if os.path.exists(PPO_MODEL_PATH):
        ckpt = torch.load(PPO_MODEL_PATH, map_location="cpu")
        if (
            tuple(ckpt.get("state_indices", ())) == tuple(state_indices)
            and int(ckpt.get("reward_dim", -1)) == int(cfg_default.reward_dim)
            and int(ckpt.get("action_dim", -1)) == int(cfg_default.action_dim)
        ):
            model.load_state_dict(ckpt["state_dict"])
            print(f"  [Transfer Init] Loaded matching BELLHOP weights from {PPO_MODEL_PATH}")
        else:
            print(f"  [Fresh Init] Checkpoint shape differs from current ({cfg_default.state_dim}-D state, {cfg_default.reward_dim}-D reward); training fresh.")

    train_cfg = replace(
        TrainConfig(),
        epochs=int(args.epochs),
        steps_per_epoch=720,
        update_iters=6,
        eval_interval=1,
        dataset_configs=REAL_DATASET_CONFIGS,
    )
    ft_train_env = AcousticPIMLEnv(ft_train, balanced_sampling=True, state_indices=state_indices)
    ft_val_env = AcousticPIMLEnv(ft_val, balanced_sampling=False, state_indices=state_indices)
    test_env = AcousticPIMLEnv(real_test_dataset, balanced_sampling=False, state_indices=state_indices)

    _, ft_hist = train_piml_agent(
        ft_train_env,
        mode="PPO",
        train_cfg=train_cfg,
        eval_env=ft_val_env,
        init_model=model,
        lr_override=args.lr,
        best_ckpt_path=BEST_PPO_MODEL_PATH,
    )

    best_ckpt = torch.load(BEST_PPO_MODEL_PATH, map_location="cpu")
    best_model = PIMLActorCritic(
        state_dim=int(best_ckpt["state_dim"]),
        action_dim=int(best_ckpt["action_dim"]),
        hidden_dim=int(best_ckpt["hidden_dim"]),
        reward_dim=int(best_ckpt["reward_dim"]),
    )
    best_model.load_state_dict(best_ckpt["state_dict"])
    best_model.eval()
    print(f"\n[Loaded Best-Val Checkpoint] {BEST_PPO_MODEL_PATH} (best_val_acc={best_ckpt.get('best_val_acc', 0.0):.1f}%)")

    tr_eval = evaluate_agent_by_dataset(ft_train_env, best_model)
    te_eval = evaluate_agent_by_dataset(test_env, best_model)
    print_evaluation_summary(tr_eval, {}, te_eval, {}, REAL_DATASET_CONFIGS)

    real_by_snr = group_real_dataset_by_snr_bins(real_test_dataset)
    pr_snr = evaluate_precision_recall_by_snr(real_by_snr, best_model, state_indices=state_indices)
    pr_overall = evaluate_precision_recall_by_snr({0.0: real_test_dataset}, best_model, state_indices=state_indices)[0.0]
    print_snr_pr_summary(
        pr_snr, {}, title_prefix="TRANSFER-LEARNED REAL HELD-OUT (SNR-BAND BINNED)", ppo_overall=pr_overall
    )

    out_tv = os.path.join(OUTPUT_DIR, "drl_transfer_train_vs_val_accuracy.png")
    out_pr = os.path.join(OUTPUT_DIR, "drl_transfer_real_pr_snr.png")
    plot_train_vs_val_accuracy(ft_hist, {}, REAL_DATASET_CONFIGS, out_fig_path=out_tv)
    plot_precision_recall_vs_snr(
        pr_snr, {}, out_fig_path=out_pr, title_prefix="Transfer-Learned Real Held-Out (SNR-Band)", ppo_overall=pr_overall
    )
    plot_training_and_eval_results(
        ft_hist,
        {},
        te_eval,
        {},
        cost_limit=train_cfg.cost_limit,
        dataset_configs=REAL_DATASET_CONFIGS,
        out_fig_path=OUTPUT_FAIRNESS_PLOT_PATH,
        train_dataset=ft_train,
        test_dataset=real_test_dataset,
    )

    if not args.skip_nc:
        nc_wavs = sorted(glob.glob(os.path.join(CROATIA_2026_NC_DIR, "*.wav")))
        nc_out_dir = os.path.join(OUTPUT_DIR, "croatia_2026_nc_drl_detection")
        os.makedirs(nc_out_dir, exist_ok=True)
        dsp_cfg = DSPConfig()
        extractor = OfflineFeatureExtractor(dsp_cfg)
        for wf in nc_wavs:
            classify_file_with_drl(
                wf,
                model=best_model,
                state_indices=list(state_indices),
                extractor=extractor,
                dsp_cfg=dsp_cfg,
                f_low=20.0,
                f_high=1600.0,
                out_dir=nc_out_dir,
            )


if __name__ == "__main__":
    main()
