"""
Leave-One-Out (LOO) Reward Feature Ablation for 2-Class Physics-Informed PPO.

Runs the full baseline (all 9 reward heads active) plus 9 LOO runs where each
reward component in `REWARD_COMPONENT_NAMES` is zeroed out one at a time
(keeping all other weights unchanged), evaluating zero-shot Sim-to-Real
performance on `Real Monitor (60%)` and `Real Held-Out Test (40%)`.
"""

import argparse
import os
import sys
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import torch
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRL_DIR = os.path.dirname(SCRIPT_DIR)
if DRL_DIR not in sys.path:
    sys.path.insert(0, DRL_DIR)

from config import (  # noqa: E402
    BELLHOP_DATASET_CONFIGS,
    DSPConfig,
    OUTPUT_DIR,
    REWARD_COMPONENT_NAMES,
    TRANSFER_DATASET_CONFIGS,
    TrainConfig,
)
from data import build_bellhop_train_test_datasets, build_real_transfer_datasets  # noqa: E402
from rl import (  # noqa: E402
    AcousticPIMLEnv,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_on_dataset,
    train_piml_agent,
)


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_single_ablation(task_args):
    drop_idx, run_key, run_label, regime_activation, weighting_mode, bellhop_train, bellhop_test, real_val, real_test = task_args
    torch.set_num_threads(1)

    base_cfg = TrainConfig()
    _set_seeds(base_cfg.seed)

    eff_weights = list(float(w) for w in base_cfg.reward_weights)
    if drop_idx is not None:
        eff_weights[drop_idx] = 0.0
    eff_weights_t = tuple(eff_weights)

    is_dynamic = weighting_mode in ("lagrangian", "uncertainty")
    env_weights = tuple(
        0.0 if (drop_idx is not None and i == drop_idx) else 1.0
        for i in range(len(REWARD_COMPONENT_NAMES))
    ) if is_dynamic else eff_weights_t

    cfg = replace(
        base_cfg,
        regime_activation=regime_activation,
        weighting_mode=weighting_mode,
        reward_weights=eff_weights_t,
        eval_interval=5,
        dataset_configs=BELLHOP_DATASET_CONFIGS + TRANSFER_DATASET_CONFIGS,
    )

    train_env = AcousticPIMLEnv(
        bellhop_train,
        balanced_sampling=True,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
    )
    val_env = AcousticPIMLEnv(
        real_val,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
    )
    bh_test_env = AcousticPIMLEnv(
        bellhop_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
    )
    real_test_env = AcousticPIMLEnv(
        real_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
    )

    model, _ = train_piml_agent(train_env, train_cfg=cfg, eval_env=val_env)

    bh_eval = evaluate_agent_by_dataset(bh_test_env, model)
    real_val_eval = evaluate_agent_by_dataset(val_env, model)
    real_te_eval = evaluate_agent_by_dataset(real_test_env, model)

    bh_pr = evaluate_precision_recall_on_dataset(
        bellhop_test, model, state_indices=cfg.state_indices, pos_class=0
    )
    real_pr = evaluate_precision_recall_on_dataset(
        real_test, model, state_indices=cfg.state_indices, pos_class=0
    )

    return {
        "key": run_key,
        "label": run_label,
        "drop_idx": drop_idx,
        "bh_acc": float(bh_eval["_overall_acc"]),
        "bh_nap": float(bh_pr.get("norm_average_precision", bh_pr["average_precision"])),
        "real_val_acc": float(real_val_eval["_overall_acc"]),
        "real_test_acc": float(real_te_eval["_overall_acc"]),
        "real_nap": float(real_pr.get("norm_average_precision", real_pr["average_precision"])),
        "real_f1": float(real_pr["f1"]),
        "hms_acc": float(real_te_eval["HearMyShip"]["accuracy"]),
        "sc_acc": float(real_te_eval["ScooterClean"]["accuracy"]),
        "auv_acc": float(real_te_eval["AUV"]["accuracy"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-One-Out reward component ablation.")
    parser.add_argument("--activation", type=str, default="tanh", help="Regime activation function")
    parser.add_argument("--weighting", type=str, default="fixed", help="Weighting mode: fixed, lagrangian, uncertainty")
    args = parser.parse_args()

    dsp_cfg = DSPConfig(use_bellhop_synthetic=True)
    bellhop_train, bellhop_test_by_snr = build_bellhop_train_test_datasets(dsp_cfg)
    bellhop_test = [rec for snr_recs in bellhop_test_by_snr.values() for rec in snr_recs]

    real_dsp_cfg = replace(dsp_cfg, use_bellhop_synthetic=False)
    real_val, real_test = build_real_transfer_datasets(real_dsp_cfg, dataset_configs=TRANSFER_DATASET_CONFIGS)

    base_weights = TrainConfig().reward_weights
    active_count = sum(1 for w in base_weights if float(w) > 0.0)
    runs = [(None, "baseline", f"Full Baseline ({active_count} Active)")] + [
        (idx, f"no_{name}", f"w/o {name}")
        for idx, name in enumerate(REWARD_COMPONENT_NAMES)
        if float(base_weights[idx]) > 0.0
    ]
    tasks = [
        (drop_idx, key, label, args.activation, args.weighting, bellhop_train, bellhop_test, real_val, real_test)
        for drop_idx, key, label in runs
    ]
    n_workers = min(len(tasks), max(2, os.cpu_count() or 4))
    print(
        f"[LOO Reward Ablation | activation={args.activation} | weighting={args.weighting}] "
        f"Launching {len(tasks)} runs across {n_workers} workers...",
        flush=True,
    )

    results_by_key = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_map = {pool.submit(_run_single_ablation, t): t[1] for t in tasks}
        for fut in as_completed(future_map):
            res = fut.result()
            results_by_key[res["key"]] = res
            print(
                f"  [Done] {res['label']:<24} | BH={res['bh_acc']:.2f}% | "
                f"RealVal={res['real_val_acc']:.2f}% | RealTest={res['real_test_acc']:.2f}% | nAP={res['real_nap']:.4f}",
                flush=True,
            )

    results = [results_by_key[k] for _, k, _ in runs]
    base = results_by_key["baseline"]

    print("\n" + "=" * 124)
    print(
        f"{'Variant':<24} | {'BH Test':>8} | {'Real Val':>8} | {'Real Test':>9} | {'Δ Real':>7} | "
        f"{'Real nAP':>8} | {'Δ nAP':>8} | {'F1':>6} | {'HMS':>6} | {'Scooter':>7} | {'AUV':>6}"
    )
    print("-" * 124)
    for r in results:
        d_acc = r["real_test_acc"] - base["real_test_acc"]
        d_nap = r["real_nap"] - base["real_nap"]
        print(
            f"{r['label']:<24} | {r['bh_acc']:7.2f}% | {r['real_val_acc']:7.2f}% | {r['real_test_acc']:8.2f}% | "
            f"{d_acc:+6.2f}% | {r['real_nap']:8.4f} | {d_nap:+8.4f} | {r['real_f1']:6.3f} | "
            f"{r['hms_acc']:5.1f}% | {r['sc_acc']:6.1f}% | {r['auv_acc']:5.1f}%"
        )
    print("=" * 124)

    # Plot 2x2 Leave-One-Out summary
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6))
    x = np.arange(len(results))
    labels = [r["label"] for r in results]

    # (0, 0) Overall Accuracy (BH Test & Real Held-Out Test)
    ax00 = axes[0, 0]
    w = 0.35
    bh_vals = [r["bh_acc"] for r in results]
    rt_vals = [r["real_test_acc"] for r in results]
    ax00.bar(x - w / 2, bh_vals, width=w, color="#60a5fa", label="BELLHOP Test")
    ax00.bar(x + w / 2, rt_vals, width=w, color="#f59e0b", label="Real Held-Out Test")
    ax00.axhline(base["real_test_acc"], color="#b45309", ls="--", lw=1.2, label=f"Baseline Real ({base['real_test_acc']:.2f}%)")
    y_min00 = max(0.0, float(np.floor(min(bh_vals + rt_vals) / 5.0) * 5.0 - 5.0))
    ax00.set_xticks(x)
    ax00.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax00.set_ylim(y_min00, 100.0)
    ax00.set_ylabel("Accuracy (%)")
    ax00.set_title("Leave-One-Out Accuracy (BELLHOP vs. Real Test)", fontweight="bold")
    ax00.grid(axis="y", alpha=0.3)
    ax00.legend(loc="lower right", fontsize=8.2)

    # (0, 1) Delta Real Test Accuracy vs Baseline (only LOO runs)
    ax01 = axes[0, 1]
    loo_res = results[1:]
    d_accs = [r["real_test_acc"] - base["real_test_acc"] for r in loo_res]
    d_cols = ["#16a34a" if v > 0 else "#dc2626" for v in d_accs]
    x_loo = np.arange(len(loo_res))
    ax01.bar(x_loo, d_accs, color=d_cols, alpha=0.88)
    ax01.axhline(0.0, color="#111827", lw=1.0)
    ax01.set_xticks(x_loo)
    ax01.set_xticklabels([r["label"] for r in loo_res], rotation=28, ha="right", fontsize=8.5)
    ax01.set_ylabel("Δ Real Test Accuracy (%)")
    ax01.set_title("Impact of Removing Each Reward Head (Real Test Δ)", fontweight="bold")
    ax01.grid(axis="y", alpha=0.3)

    # (1, 0) Delta Real nAP vs Baseline
    ax10 = axes[1, 0]
    d_naps = [r["real_nap"] - base["real_nap"] for r in loo_res]
    n_cols = ["#16a34a" if v > 0 else "#dc2626" for v in d_naps]
    ax10.bar(x_loo, d_naps, color=n_cols, alpha=0.88)
    ax10.axhline(0.0, color="#111827", lw=1.0)
    ax10.set_xticks(x_loo)
    ax10.set_xticklabels([r["label"] for r in loo_res], rotation=28, ha="right", fontsize=8.5)
    ax10.set_ylabel("Δ Real nAP (50/50 PR AUC)")
    ax10.set_title("Impact of Removing Each Reward Head (Real nAP Δ)", fontweight="bold")
    ax10.grid(axis="y", alpha=0.3)

    # (1, 1) Per-Dataset Real Held-Out Breakdown
    ax11 = axes[1, 1]
    w3 = 0.25
    hms_v = [r["hms_acc"] for r in results]
    sc_v = [r["sc_acc"] for r in results]
    auv_v = [r["auv_acc"] for r in results]
    ax11.bar(x - w3, hms_v, width=w3, color="#2563eb", label="HearMyShip (Surf)")
    ax11.bar(x, sc_v, width=w3, color="#ea580c", label="ScooterClean (UW)")
    ax11.bar(x + w3, auv_v, width=w3, color="#16a34a", label="AUV (UW)")
    y_min11 = max(0.0, float(np.floor(min(hms_v + sc_v + auv_v) / 5.0) * 5.0 - 5.0))
    ax11.set_xticks(x)
    ax11.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax11.set_ylim(y_min11, 108.0)
    ax11.set_ylabel("Accuracy (%)")
    ax11.set_title("Real Held-Out Per-Dataset Breakdown", fontweight="bold")
    ax11.grid(axis="y", alpha=0.3)
    ax11.legend(loc="upper center", ncol=3, fontsize=8.2, framealpha=0.92)

    fig.suptitle(
        f"Leave-One-Out Reward Component Ablation (activation={args.activation}, weighting={args.weighting})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(OUTPUT_DIR, "drl_reward_loo_ablation.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] Leave-One-Out Reward Ablation -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
