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
import os
import warnings
import torch

from config import (
    DSPConfig,
    TrainConfig,
    CLASS_NAMES,
    BELLHOP_DATASET_CONFIGS,
    REAL_DATASET_CONFIGS,
    TRANSFER_DATASET_CONFIGS,
    OUTPUT_FAIRNESS_PLOT_PATH,
    OUTPUT_LIVE_DASHBOARD_PATH,
    OUTPUT_PR_SNR_PLOT_PATH,
    OUTPUT_REAL_PR_SNR_PLOT_PATH,
    OUTPUT_TRAIN_VAL_ACC_PATH,
    OUTPUT_TRANSFER_PLOT_PATH,
    OUTPUT_TRANSFER_PR_PATH,
    OUTPUT_REWARD_COMPONENTS_PATH,
    OUTPUT_ACTION_EFFECT_PATH,
    OUTPUT_TRANSFER_REWARD_COMPONENTS_PATH,
    OUTPUT_TRANSFER_ACTION_EFFECT_PATH,
    PPO_MODEL_PATH,
    PPO_TRANSFER_MODEL_PATH,
)
from data import (
    build_bellhop_train_test_datasets,
    build_train_test_real_datasets,
    build_real_transfer_datasets,
)
from rl import (
    AcousticPIMLEnv,
    PIMLActorCritic,
    train_piml_agent,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_by_snr,
    evaluate_precision_recall_on_dataset,
    group_real_dataset_by_snr_bins,
)
from visualization import (
    LiveTrainingDashboard,
    print_feature_summary,
    print_evaluation_summary,
    print_snr_pr_summary,
    print_detailed_training_and_action_stats,
    plot_training_and_eval_results,
    plot_precision_recall_vs_snr,
    plot_train_vs_val_accuracy,
    plot_reward_components_analysis,
    plot_action_results_and_effect,
)

warnings.filterwarnings("ignore")


def main(
    reward_mode: str = "tib_fairness",
    epochs: int = None,
    eval_interval: int = None,
    no_cache: bool = False,
    no_bellhop: bool = False,
    verify_real: bool = True,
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
    eval_target_label = "TRANSFER REAL (HearMyShip vs. ScooterClean + AUV)" if verify_real else "BELLHOP MULTI-SNR TEST"
    print(
        f"2-CLASS PHYSICS-INFORMED DRL PIPELINE (TRAIN: BELLHOP SYNTHETIC ONLY | VAL/TEST: {eval_target_label} | "
        f"REWARD: {train_cfg.reward_mode.upper()})"
    )
    print("=" * 118)
    print(
        "[1/3] Building BELLHOP 2-Class Synthetic Training Set & Multi-SNR Held-Out Test Sets "
        "(Watershed + Multiscale TiB Fairness [2s..60s] + Digital PLL)..."
    )

    train_dataset, test_datasets_by_snr = build_bellhop_train_test_datasets(dsp_cfg)
    bellhop_test_dataset = [rec for snr in sorted(test_datasets_by_snr.keys()) for rec in test_datasets_by_snr[snr]]
    if verify_real:
        print(
            "[1b/3] Loading Clean Real Hydrophone Datasets for Transfer Validation & Test "
            "(HearMyShip [Surface] vs. ScooterClean + AUV [Underwater])..."
        )
        from dataclasses import replace as _dc_replace
        real_dsp_cfg = _dc_replace(dsp_cfg, use_bellhop_synthetic=False)
        real_val_dataset, real_test_dataset = build_real_transfer_datasets(
            real_dsp_cfg, dataset_configs=TRANSFER_DATASET_CONFIGS
        )
        val_dataset = real_val_dataset
        test_dataset = real_test_dataset
        train_cfg.dataset_configs = BELLHOP_DATASET_CONFIGS + TRANSFER_DATASET_CONFIGS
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
        f"\n[2/3] Training Physics-Informed PPO Agent ({train_cfg.reward_mode} reward) "
        f"with Live Per-Dataset Verification..."
    )
    ppo_model, ppo_hist = train_piml_agent(
        train_env,
        train_cfg=train_cfg,
        eval_env=val_env,
        epoch_callback=dashboard.on_epoch_end if dashboard else None,
    )

    if dashboard is not None:
        dashboard.finalize(block=block_on_finish)

    torch.save(
        {
            "state_dict": ppo_model.state_dict(),
            "state_indices": tuple(train_cfg.state_indices),
            "state_dim": int(train_cfg.state_dim),
            "action_dim": int(train_cfg.action_dim),
            "reward_dim": int(train_cfg.reward_dim),
            "hidden_dim": int(train_cfg.hidden_dim),
            "reward_mode": train_cfg.reward_mode,
            "class_names": list(CLASS_NAMES),
        },
        PPO_MODEL_PATH,
    )
    print(f"  [Saved] Trained model checkpoint -> {PPO_MODEL_PATH}")

    print("\n[3/3] Evaluating Final Trained Policy Across SNR Levels (Precision-Recall Curves)...")
    ppo_train_eval = evaluate_agent_by_dataset(train_env, ppo_model)
    ppo_val_eval = evaluate_agent_by_dataset(val_env, ppo_model)
    ppo_test_eval = evaluate_agent_by_dataset(test_env, ppo_model)

    print_evaluation_summary(
        ppo_train_eval, {}, ppo_test_eval, {}, train_cfg.dataset_configs
    )
    print_detailed_training_and_action_stats(
        ppo_train_eval, ppo_val_eval, ppo_test_eval, ppo_hist, title_prefix="BELLHOP 2-CLASS"
    )
    plot_reward_components_analysis(
        ppo_hist, ppo_train_eval, ppo_val_eval, ppo_test_eval,
        out_fig_path=OUTPUT_REWARD_COMPONENTS_PATH, title_prefix="BELLHOP 2-CLASS",
    )
    plot_action_results_and_effect(
        ppo_train_eval, ppo_val_eval, ppo_test_eval,
        out_fig_path=OUTPUT_ACTION_EFFECT_PATH, title_prefix="BELLHOP 2-CLASS",
    )

    ppo_pr_by_snr = evaluate_precision_recall_by_snr(
        test_datasets_by_snr,
        ppo_model,
        state_indices=train_cfg.state_indices,
        reward_mode=train_cfg.reward_mode,
    )
    print_snr_pr_summary(ppo_pr_by_snr, {})
    plot_precision_recall_vs_snr(ppo_pr_by_snr, {}, out_fig_path=OUTPUT_PR_SNR_PLOT_PATH)

    if verify_real and real_test_dataset:
        real_by_snr = group_real_dataset_by_snr_bins(real_test_dataset)
        ppo_real_pr = evaluate_precision_recall_by_snr(
            real_by_snr,
            ppo_model,
            state_indices=train_cfg.state_indices,
            reward_mode=train_cfg.reward_mode,
        )
        print_snr_pr_summary(ppo_real_pr, {}, title_prefix="REAL HYDROPHONE HELD-OUT (SNR-BINNED)")
        plot_precision_recall_vs_snr(
            ppo_real_pr,
            {},
            out_fig_path=OUTPUT_REAL_PR_SNR_PLOT_PATH,
            title_prefix="Real Hydrophone Held-Out (SNR-Binned)",
        )
    plot_train_vs_val_accuracy(
        ppo_hist,
        {},
        dataset_configs=train_cfg.dataset_configs,
        out_fig_path=OUTPUT_TRAIN_VAL_ACC_PATH,
    )

    plot_training_and_eval_results(
        ppo_hist,
        {},
        ppo_test_eval,
        {},
        cost_limit=train_cfg.cost_limit,
        dataset_configs=train_cfg.dataset_configs,
        out_fig_path=OUTPUT_FAIRNESS_PLOT_PATH,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
    )


def _load_pretrained_checkpoint(ckpt_path: str, train_cfg: TrainConfig) -> PIMLActorCritic:
    """Loads a pre-trained BELLHOP PIMLActorCritic checkpoint for transfer learning."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PIMLActorCritic(
        state_dim=int(ckpt.get("state_dim", train_cfg.state_dim)),
        action_dim=int(ckpt.get("action_dim", train_cfg.action_dim)),
        hidden_dim=int(ckpt.get("hidden_dim", train_cfg.hidden_dim)),
        reward_dim=int(ckpt.get("reward_dim", train_cfg.reward_dim)),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model


def run_transfer_learning(
    reward_mode: str = "tib_fairness",
    transfer_epochs: int = 25,
    transfer_lr: float = 3e-4,
    eval_interval: int = None,
    no_cache: bool = False,
    live_plot: bool = True,
    enable_gui: bool = True,
    block_on_finish: bool = False,
):
    """
    Stage 2 Transfer Learning:
      Loads BELLHOP pre-trained PPO checkpoint (`ppo_model.pt`)
      and fine-tunes on clean real hydrophone datasets:
        - Surface / Broadband (Class 1): `HearMyShip` (`hear_my_ship/V1`)
        - Underwater / Narrowband (Class 0): `ScooterClean` (`scooter_clean`) & `AUV` (`AUVExp_1_26`)
    """
    dsp_cfg = DSPConfig(use_cache=not no_cache, use_bellhop_synthetic=False)
    train_cfg = TrainConfig(
        reward_mode=reward_mode,
        epochs=int(transfer_epochs),
        dataset_configs=TRANSFER_DATASET_CONFIGS,
    )
    if eval_interval is not None:
        train_cfg.eval_interval = int(eval_interval)

    need_pretrain = not os.path.exists(PPO_MODEL_PATH)
    if not need_pretrain:
        ckpt_meta = torch.load(PPO_MODEL_PATH, map_location="cpu", weights_only=False)
        if (
            int(ckpt_meta.get("state_dim", -1)) != int(train_cfg.state_dim)
            or int(ckpt_meta.get("action_dim", -1)) != int(train_cfg.action_dim)
            or int(ckpt_meta.get("reward_dim", -1)) != int(train_cfg.reward_dim)
        ):
            print(
                f"[Transfer] Existing BELLHOP checkpoint {PPO_MODEL_PATH} has incompatible dims "
                f"(state_dim={ckpt_meta.get('state_dim')}, reward_dim={ckpt_meta.get('reward_dim')}); "
                f"re-running Stage 1 BELLHOP pre-training..."
            )
            need_pretrain = True

    if need_pretrain:
        main(
            reward_mode=reward_mode,
            no_cache=no_cache,
            live_plot=False,
            enable_gui=False,
        )

    print("=" * 118)
    print(
        f"2-CLASS TRANSFER LEARNING: BELLHOP PRE-TRAINED -> CLEAN REAL HYDROPHONE DATASETS "
        f"(HearMyShip [Surface] vs. ScooterClean + AUV [Underwater])"
    )
    print("=" * 118)
    print("[1/4] Building Disjoint File-Level Train (75%) & Held-Out Test (25%) Clean Real Datasets...")
    train_dataset, test_dataset = build_real_transfer_datasets(dsp_cfg, TRANSFER_DATASET_CONFIGS)
    print_feature_summary(train_dataset, test_dataset, TRANSFER_DATASET_CONFIGS)

    train_env = AcousticPIMLEnv(
        train_dataset,
        balanced_sampling=True,
        reward_mode=train_cfg.reward_mode,
        state_indices=train_cfg.state_indices,
    )
    test_env = AcousticPIMLEnv(
        test_dataset,
        balanced_sampling=False,
        reward_mode=train_cfg.reward_mode,
        state_indices=train_cfg.state_indices,
    )

    pretrained_ppo = _load_pretrained_checkpoint(PPO_MODEL_PATH, train_cfg)
    print("\n[Zero-Shot Baseline] Evaluating BELLHOP pre-trained PPO on unseen Held-Out Real Test Split...")
    zs_ppo_eval = evaluate_agent_by_dataset(test_env, pretrained_ppo)
    zs_ppo_pr = evaluate_precision_recall_on_dataset(
        test_dataset, pretrained_ppo, state_indices=train_cfg.state_indices, reward_mode=train_cfg.reward_mode
    )
    print(
        f"  -> Zero-Shot PPO: Accuracy={zs_ppo_pr['accuracy']:.1f}% | "
        f"Precision={zs_ppo_pr['precision']:.3f} | Recall={zs_ppo_pr['recall']:.3f} | "
        f"F1={zs_ppo_pr['f1']:.3f} | AP={zs_ppo_pr['average_precision']:.4f}"
    )

    dashboard = None
    if live_plot:
        dashboard = LiveTrainingDashboard(
            epochs=train_cfg.epochs,
            cost_limit=train_cfg.cost_limit,
            dataset_configs=TRANSFER_DATASET_CONFIGS,
            out_path=OUTPUT_LIVE_DASHBOARD_PATH,
            enable_gui=enable_gui,
        )

    print(f"\n[2/3] Fine-Tuning PPO on Clean Real Datasets (epochs={train_cfg.epochs}, lr={transfer_lr})...")
    ppo_model, ppo_hist = train_piml_agent(
        train_env,
        train_cfg=train_cfg,
        eval_env=test_env,
        epoch_callback=dashboard.on_epoch_end if dashboard else None,
        init_model=pretrained_ppo,
        lr_override=transfer_lr,
        best_ckpt_path=PPO_TRANSFER_MODEL_PATH,
    )

    if dashboard is not None:
        dashboard.finalize(block=block_on_finish)

    torch.save(
        {
            "state_dict": ppo_model.state_dict(),
            "state_indices": tuple(train_cfg.state_indices),
            "state_dim": int(train_cfg.state_dim),
            "action_dim": int(train_cfg.action_dim),
            "reward_dim": int(train_cfg.reward_dim),
            "hidden_dim": int(train_cfg.hidden_dim),
            "reward_mode": train_cfg.reward_mode,
            "class_names": list(CLASS_NAMES),
        },
        PPO_TRANSFER_MODEL_PATH,
    )
    print(f"  [Saved] Transfer-learned checkpoint -> {PPO_TRANSFER_MODEL_PATH}")

    print("\n[3/3] Evaluating Transfer-Learned Policy on Held-Out Real Test Split...")
    ppo_train_eval = evaluate_agent_by_dataset(train_env, ppo_model)
    ppo_test_eval = evaluate_agent_by_dataset(test_env, ppo_model)

    print_evaluation_summary(
        ppo_train_eval, {}, ppo_test_eval, {}, TRANSFER_DATASET_CONFIGS
    )
    print_detailed_training_and_action_stats(
        ppo_train_eval, ppo_test_eval, ppo_test_eval, ppo_hist, title_prefix="TRANSFER LEARNING"
    )
    plot_reward_components_analysis(
        ppo_hist, ppo_train_eval, ppo_test_eval, ppo_test_eval,
        out_fig_path=OUTPUT_TRANSFER_REWARD_COMPONENTS_PATH, title_prefix="TRANSFER LEARNING",
    )
    plot_action_results_and_effect(
        ppo_train_eval, ppo_test_eval, ppo_test_eval,
        out_fig_path=OUTPUT_TRANSFER_ACTION_EFFECT_PATH, title_prefix="TRANSFER LEARNING",
    )

    real_by_snr = group_real_dataset_by_snr_bins(test_dataset)
    ppo_real_pr = evaluate_precision_recall_by_snr(
        real_by_snr,
        ppo_model,
        state_indices=train_cfg.state_indices,
        reward_mode=train_cfg.reward_mode,
    )
    print_snr_pr_summary(ppo_real_pr, {}, title_prefix="TRANSFER-LEARNED REAL HELD-OUT (SNR-BINNED)")
    plot_precision_recall_vs_snr(
        ppo_real_pr,
        {},
        out_fig_path=OUTPUT_TRANSFER_PR_PATH,
        title_prefix="Transfer-Learned Real Hydrophone Held-Out (HearMyShip vs. ScooterClean + AUV)",
    )
    plot_training_and_eval_results(
        ppo_hist,
        {},
        ppo_test_eval,
        {},
        cost_limit=train_cfg.cost_limit,
        dataset_configs=TRANSFER_DATASET_CONFIGS,
        out_fig_path=OUTPUT_TRANSFER_PLOT_PATH,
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
    parser.add_argument("--bellhop-only", action="store_true", help="Validate/test on BELLHOP synthetic data only (skip real transfer validation)")
    parser.add_argument("--finetune-real", action="store_true", help="Fine-tune BELLHOP pre-trained model on real datasets (HearMyShip, ScooterClean, AUV)")
    parser.add_argument("--transfer-epochs", type=int, default=25, help="Number of fine-tuning epochs when --finetune-real is set")
    parser.add_argument("--transfer-lr", type=float, default=3e-4, help="Learning rate when --finetune-real is set")
    parser.add_argument("--no-gui", action="store_true", help="Disable interactive GUI window while still streaming live plot snapshots")
    parser.add_argument("--block", action="store_true", help="Keep the interactive live dashboard window open after completion")
    args = parser.parse_args()
    if args.finetune_real:
        run_transfer_learning(
            reward_mode=args.reward_mode,
            transfer_epochs=args.transfer_epochs,
            transfer_lr=args.transfer_lr,
            eval_interval=args.eval_interval,
            no_cache=args.no_cache,
            live_plot=True,
            enable_gui=not args.no_gui,
            block_on_finish=args.block,
        )
    else:
        main(
            reward_mode=args.reward_mode,
            epochs=args.epochs,
            eval_interval=args.eval_interval,
            no_cache=args.no_cache,
            no_bellhop=args.no_bellhop,
            verify_real=not args.bellhop_only,
            live_plot=True,
            enable_gui=not args.no_gui,
            block_on_finish=args.block,
        )
