"""
Main entry point for the Physics-Informed Deep Reinforcement Learning (DRL) pipeline
on the real HaifaBay, Croatia, and AUV hydrophone datasets.

Package structure organized by module and real usage:
  - `config.py`:                    Dataset definitions, DSP/PLL parameters, and RL training hyperparameters.
  - `data/loader.py`:               Memory-mapped WAV segment loading and disjoint file-level Train/Test splitting.
  - `dsp/watershed_tracker.py`:     Welch PSD, macro-lobe segmentation, and 0.5s topographic watershed bandwidth tracker.
  - `dsp/feature_extractor.py`:     Multiscale TiB & Jain's Fairness [2s..60s], Hilbert envelope, and 0.5s Digital PLL extractor.
  - `rl/env.py`:                    Gymnasium RL environment (`AcousticPIMLEnv`) with PIML rewards and CPO constraints.
  - `rl/agent.py`:                  Dual-critic Actor-Critic network (`PIMLActorCritic`), PPO/CPO trainer, and evaluator.
  - `visualization/live_dashboard.py`: Real-time 6-panel Matplotlib dashboard (`LiveTrainingDashboard`) over all datasets.
  - `visualization/reporting.py`:   Console statistical tables and static figure generation into `output/`.
"""

import argparse
import warnings
import torch

from config import (
    DSPConfig,
    TrainConfig,
    CLASS_NAMES,
    BELLHOP_DATASET_CONFIGS,
    REAL_DATASET_CONFIGS,
    OUTPUT_FAIRNESS_PLOT_PATH,
    OUTPUT_LIVE_DASHBOARD_PATH,
    OUTPUT_PR_SNR_PLOT_PATH,
    OUTPUT_REAL_PR_SNR_PLOT_PATH,
    OUTPUT_TRAIN_VAL_ACC_PATH,
    PPO_MODEL_PATH,
    CPO_MODEL_PATH,
)
from data import build_bellhop_train_test_datasets, build_train_test_real_datasets
from rl import (
    AcousticPIMLEnv,
    train_piml_agent,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_by_snr,
    group_real_dataset_by_snr_bins,
)
from visualization import (
    LiveTrainingDashboard,
    print_feature_summary,
    print_evaluation_summary,
    print_snr_pr_summary,
    plot_training_and_eval_results,
    plot_precision_recall_vs_snr,
    plot_train_vs_val_accuracy,
)

warnings.filterwarnings("ignore")


def main(
    reward_mode: str = "tib_fairness",
    epochs: int = None,
    eval_interval: int = None,
    no_cache: bool = False,
    no_bellhop: bool = False,
    verify_real: bool = False,
    with_cpo: bool = False,
    live_plot: bool = True,
    enable_gui: bool = True,
    block_on_finish: bool = False,
):
    dsp_cfg = DSPConfig(use_cache=not no_cache, use_bellhop_synthetic=not no_bellhop)
    train_cfg = TrainConfig(reward_mode=reward_mode)
    if epochs is not None:
        train_cfg.epochs = int(epochs)
    if eval_interval is not None:
        train_cfg.eval_interval = int(eval_interval)

    print("=" * 118)
    eval_target_label = "REAL HYDROPHONE VERIFICATION" if verify_real else "BELLHOP MULTI-SNR TEST"
    print(
        f"2-CLASS PHYSICS-INFORMED DRL PIPELINE (TRAIN: BELLHOP SYNTHETIC | EVAL: {eval_target_label} | "
        f"REWARD: {train_cfg.reward_mode.upper()})"
    )
    print("=" * 118)
    print(
        "[1/4] Building BELLHOP 2-Class Synthetic Training Set & Multi-SNR Held-Out Test Sets "
        "(Watershed + Multiscale TiB Fairness [2s..60s] + Digital PLL)..."
    )

    train_dataset, test_datasets_by_snr = build_bellhop_train_test_datasets(dsp_cfg)
    bellhop_test_dataset = [rec for snr in sorted(test_datasets_by_snr.keys()) for rec in test_datasets_by_snr[snr]]
    if verify_real:
        print(
            "[1b/4] Loading Real Hydrophone Datasets (HaifaBay, Croatia, AUV, HearMyShip): "
            "disjoint Validation split for per-epoch validation & Held-Out Test split for final eval..."
        )
        from dataclasses import replace as _dc_replace
        real_dsp_cfg = _dc_replace(dsp_cfg, use_bellhop_synthetic=False)
        real_val_dataset, real_test_dataset = build_train_test_real_datasets(
            real_dsp_cfg, dataset_configs=REAL_DATASET_CONFIGS
        )
        val_dataset = bellhop_test_dataset + real_val_dataset
        test_dataset = bellhop_test_dataset + real_test_dataset
        train_cfg.dataset_configs = BELLHOP_DATASET_CONFIGS + REAL_DATASET_CONFIGS
    else:
        real_test_dataset = []
        val_dataset = bellhop_test_dataset
        test_dataset = bellhop_test_dataset

    print_feature_summary(train_dataset, test_dataset, train_cfg.dataset_configs)

    train_env = AcousticPIMLEnv(
        train_dataset,
        balanced_sampling=True,
        reward_mode=train_cfg.reward_mode,
        state_indices=train_cfg.state_indices,
    )
    val_env = AcousticPIMLEnv(
        val_dataset,
        balanced_sampling=False,
        reward_mode=train_cfg.reward_mode,
        state_indices=train_cfg.state_indices,
    )
    test_env = AcousticPIMLEnv(
        test_dataset,
        balanced_sampling=False,
        reward_mode=train_cfg.reward_mode,
        state_indices=train_cfg.state_indices,
    )

    dashboard = None
    if live_plot:
        dashboard = LiveTrainingDashboard(
            epochs=train_cfg.epochs,
            cost_limit=train_cfg.cost_limit,
            dataset_configs=train_cfg.dataset_configs,
            out_path=OUTPUT_LIVE_DASHBOARD_PATH,
            enable_gui=enable_gui,
        )

    print(
        f"\n[2/4] Training Physics-Informed PPO Agent ({train_cfg.reward_mode} reward, Soft Constraints) "
        f"with Live Per-Dataset Verification..."
    )
    ppo_model, ppo_hist = train_piml_agent(
        train_env,
        mode="PPO",
        train_cfg=train_cfg,
        eval_env=val_env,
        epoch_callback=dashboard.on_epoch_end if dashboard else None,
    )

    cpo_model, cpo_hist = None, {}
    if with_cpo:
        print(
            f"\n[3/4] Training Physics-Informed CPO Agent ({train_cfg.reward_mode} reward, Hard Constraints C(pi) <= d) "
            f"with Live Per-Dataset Verification..."
        )
        cpo_model, cpo_hist = train_piml_agent(
            train_env,
            mode="CPO",
            train_cfg=train_cfg,
            eval_env=val_env,
            epoch_callback=dashboard.on_epoch_end if dashboard else None,
        )
    else:
        print("\n[3/4] CPO Training disabled (pass --with-cpo to enable).")

    if dashboard is not None:
        dashboard.finalize(block=block_on_finish)

    save_pairs = [(PPO_MODEL_PATH, ppo_model)]
    if cpo_model is not None:
        save_pairs.append((CPO_MODEL_PATH, cpo_model))
    for path, model in save_pairs:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "state_indices": tuple(train_cfg.state_indices),
                "state_dim": int(train_cfg.state_dim),
                "action_dim": int(train_cfg.action_dim),
                "reward_dim": int(train_cfg.reward_dim),
                "hidden_dim": int(train_cfg.hidden_dim),
                "reward_mode": train_cfg.reward_mode,
                "class_names": list(CLASS_NAMES),
            },
            path,
        )
        print(f"  [Saved] Trained model checkpoint -> {path}")

    print("\n[4/4] Evaluating Final Trained Policies Across SNR Levels (Precision-Recall Curves)...")
    ppo_train_eval = evaluate_agent_by_dataset(train_env, ppo_model)
    ppo_test_eval = evaluate_agent_by_dataset(test_env, ppo_model)
    cpo_train_eval = evaluate_agent_by_dataset(train_env, cpo_model) if cpo_model is not None else {}
    cpo_test_eval = evaluate_agent_by_dataset(test_env, cpo_model) if cpo_model is not None else {}

    print_evaluation_summary(
        ppo_train_eval, cpo_train_eval, ppo_test_eval, cpo_test_eval, train_cfg.dataset_configs
    )

    ppo_pr_by_snr = evaluate_precision_recall_by_snr(
        test_datasets_by_snr,
        ppo_model,
        state_indices=train_cfg.state_indices,
        reward_mode=train_cfg.reward_mode,
    )
    cpo_pr_by_snr = (
        evaluate_precision_recall_by_snr(
            test_datasets_by_snr,
            cpo_model,
            state_indices=train_cfg.state_indices,
            reward_mode=train_cfg.reward_mode,
        )
        if cpo_model is not None
        else {}
    )
    print_snr_pr_summary(ppo_pr_by_snr, cpo_pr_by_snr)
    plot_precision_recall_vs_snr(ppo_pr_by_snr, cpo_pr_by_snr, out_fig_path=OUTPUT_PR_SNR_PLOT_PATH)

    if verify_real and real_test_dataset:
        real_by_snr = group_real_dataset_by_snr_bins(real_test_dataset)
        ppo_real_pr = evaluate_precision_recall_by_snr(
            real_by_snr,
            ppo_model,
            state_indices=train_cfg.state_indices,
            reward_mode=train_cfg.reward_mode,
        )
        cpo_real_pr = (
            evaluate_precision_recall_by_snr(
                real_by_snr,
                cpo_model,
                state_indices=train_cfg.state_indices,
                reward_mode=train_cfg.reward_mode,
            )
            if cpo_model is not None
            else {}
        )
        print_snr_pr_summary(ppo_real_pr, cpo_real_pr, title_prefix="REAL HYDROPHONE HELD-OUT (SNR-BINNED)")
        plot_precision_recall_vs_snr(
            ppo_real_pr,
            cpo_real_pr,
            out_fig_path=OUTPUT_REAL_PR_SNR_PLOT_PATH,
            title_prefix="Real Hydrophone Held-Out (SNR-Binned)",
        )
    plot_train_vs_val_accuracy(
        ppo_hist,
        cpo_hist,
        dataset_configs=train_cfg.dataset_configs,
        out_fig_path=OUTPUT_TRAIN_VAL_ACC_PATH,
    )

    plot_training_and_eval_results(
        ppo_hist,
        cpo_hist,
        ppo_test_eval,
        cpo_test_eval,
        cost_limit=train_cfg.cost_limit,
        dataset_configs=train_cfg.dataset_configs,
        out_fig_path=OUTPUT_FAIRNESS_PLOT_PATH,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physics-Informed DRL Pipeline with Live Training & Verification Plot")
    parser.add_argument("--reward-mode", type=str, default="tib_fairness", choices=["tib_fairness", "pll_watershed"])
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--eval-interval", type=int, default=None, help="Evaluation interval in epochs (default: 2)")
    parser.add_argument("--no-cache", action="store_true", help="Force recomputing extracted features without reading disk cache")
    parser.add_argument("--no-bellhop", action="store_true", help="Disable BELLHOP synthetic physics augmentation in training")
    parser.add_argument("--verify-real", action="store_true", help="Verify/evaluate on real hydrophone datasets while training on BELLHOP synthetic data")
    parser.add_argument("--with-cpo", action="store_true", help="Enable CPO agent training alongside PPO (disabled by default)")
    parser.add_argument("--no-gui", action="store_true", help="Disable interactive GUI window while still streaming live plot snapshots")
    parser.add_argument("--block", action="store_true", help="Keep the interactive live dashboard window open after completion")
    args = parser.parse_args()
    main(
        reward_mode=args.reward_mode,
        epochs=args.epochs,
        eval_interval=args.eval_interval,
        no_cache=args.no_cache,
        no_bellhop=args.no_bellhop,
        verify_real=args.verify_real,
        with_cpo=args.with_cpo,
        live_plot=True,
        enable_gui=not args.no_gui,
        block_on_finish=args.block,
    )
