"""
Controlled parallel ablation of physics-informed regime activation functions in `AcousticPIMLEnv`:
  - tanh                 : tanh(z)
  - sharp_tanh           : tanh(4.0 * z)
  - erf                  : erf(z)
  - exp_decay            : 2 * exp(min(z, 0)) - 1
  - gaussian_decay       : 2 * exp(-min(z, 0)^2) - 1
  - log_ratio            : tanh(2.0 * sign(scale) * ln(x / tau))
  - asymmetric_piecewise : sharp tanh(3*z) for Underwater; damped 0.25x penalty on Surface tonal FPs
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
from rl.env import REGIME_ACTIVATIONS  # noqa: E402


ACTIVATIONS_TO_TEST = (
    ("tanh", "Tanh (α=1, Baseline)", "#2563eb"),
    ("sharp_tanh", "Sharp Tanh (α=4)", "#059669"),
    ("erf", "Gauss Error (erf)", "#0891b2"),
    ("exp_decay", "Exp Potential Well", "#ea580c"),
    ("gaussian_decay", "Gaussian Potential Well", "#dc2626"),
    ("log_ratio", "Log-Ratio tanh(2 ln T/x)", "#7c3aed"),
    ("asymmetric_piecewise", "Asymmetric Piecewise", "#d97706"),
    ("classification_only", "Classification Only (No Phys)", "#111827"),
)


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_single_activation(task_args):
    act_key, act_label, color, no_class, bellhop_train, bellhop_test, real_val, real_test = task_args
    torch.set_num_threads(1)

    base_cfg = TrainConfig()
    _set_seeds(base_cfg.seed)
    is_cls_only = act_key == "classification_only"
    eff_activation = "tanh" if is_cls_only else act_key
    if is_cls_only:
        eff_weights = (1.0,) + (0.0,) * (len(base_cfg.reward_weights) - 1)
    elif no_class:
        eff_weights = (0.0,) + tuple(base_cfg.reward_weights[1:])
    else:
        eff_weights = base_cfg.reward_weights
    cfg = replace(
        base_cfg,
        regime_activation=eff_activation,
        reward_weights=eff_weights,
        eval_interval=5,
        dataset_configs=BELLHOP_DATASET_CONFIGS + TRANSFER_DATASET_CONFIGS,
    )

    train_env = AcousticPIMLEnv(
        bellhop_train,
        balanced_sampling=True,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=eff_weights,
        regime_activation=eff_activation,
    )
    val_env = AcousticPIMLEnv(
        real_val,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=eff_weights,
        regime_activation=eff_activation,
    )
    bh_test_env = AcousticPIMLEnv(
        bellhop_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=eff_weights,
        regime_activation=eff_activation,
    )
    real_test_env = AcousticPIMLEnv(
        real_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=eff_weights,
        regime_activation=eff_activation,
    )

    model, hist = train_piml_agent(train_env, train_cfg=cfg, eval_env=val_env)

    bh_eval = evaluate_agent_by_dataset(bh_test_env, model)
    real_val_eval = evaluate_agent_by_dataset(val_env, model)
    real_te_eval = evaluate_agent_by_dataset(real_test_env, model)

    bh_pr = evaluate_precision_recall_on_dataset(bellhop_test, model, state_indices=cfg.state_indices, pos_class=0)
    real_pr = evaluate_precision_recall_on_dataset(real_test, model, state_indices=cfg.state_indices, pos_class=0)

    return {
        "key": act_key,
        "label": act_label,
        "color": color,
        "val_curve": hist["val_overall_acc"],
        "bh_acc": float(bh_eval["_overall_acc"]),
        "bh_nap": float(bh_pr.get("norm_average_precision", bh_pr["average_precision"])),
        "bh_f1": float(bh_pr["f1"]),
        "real_val_acc": float(real_val_eval["_overall_acc"]),
        "real_test_acc": float(real_te_eval["_overall_acc"]),
        "real_nap": float(real_pr.get("norm_average_precision", real_pr["average_precision"])),
        "real_f1": float(real_pr["f1"]),
        "real_recall_curve": np.asarray(real_pr["recall_curve"], dtype=np.float64),
        "real_norm_prec_curve": np.asarray(real_pr.get("norm_precision_curve", real_pr["precision_curve"]), dtype=np.float64),
        "hms_acc": float(real_te_eval["HearMyShip"]["accuracy"]),
        "sc_acc": float(real_te_eval["ScooterClean"]["accuracy"]),
        "auv_acc": float(real_te_eval["AUV"]["accuracy"]),
        "reward_history": {
            k: list(hist.get("reward_components", {}).get(k, []))
            for k in REWARD_COMPONENT_NAMES
        },
        "total_reward_history": list(hist.get("reward", [])),
        "bh_reward_components": dict(bh_eval.get("_reward_components", {})),
        "real_reward_components": dict(real_te_eval.get("_reward_components", {})),
    }


def _plot_reward_components_grid(results, no_class: bool, out_path: str) -> None:
    """Plots a 2x4 grid: one subplot per physics reward component + Total Reward across all activations."""
    phys_components = [c for c in REWARD_COMPONENT_NAMES if c != "class"]
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2))
    axes_flat = axes.flatten()

    for idx, comp in enumerate(phys_components):
        ax = axes_flat[idx]
        for r in results:
            vals = r["reward_history"].get(comp, [])
            if not vals:
                continue
            ep = np.arange(1, len(vals) + 1)
            ax.plot(ep, vals, color=r["color"], lw=1.8, label=r["label"])
        ax.axhline(0.0, color="#9ca3af", lw=0.8, ls="--")
        ax.set_title(f"Reward Component: {comp}", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Weighted Reward")
        ax.grid(alpha=0.3)

    # Panel 8: Total Reward over epochs
    ax_tot = axes_flat[7]
    for r in results:
        vals = r.get("total_reward_history", [])
        if not vals:
            continue
        ep = np.arange(1, len(vals) + 1)
        ax_tot.plot(ep, vals, color=r["color"], lw=1.8, label=r["label"])
    ax_tot.axhline(0.0, color="#9ca3af", lw=0.8, ls="--")
    ax_tot.set_title("Total Reward (Sum of Components)", fontweight="bold", fontsize=10.5)
    ax_tot.set_xlabel("Epoch")
    ax_tot.set_ylabel("Mean Total Reward")
    ax_tot.grid(alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=min(4, len(labels)),
        fontsize=8.5,
        framealpha=0.92,
    )
    mode_tag = "No Classification Reward (class weight = 0.0)" if no_class else "With Classification Reward"
    fig.suptitle(
        f"Per-Component Physics Reward Trajectories by Activation Function ({mode_tag})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Per-Component Reward Grid -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare physics-informed regime activation functions.")
    parser.add_argument(
        "--no-class",
        action="store_true",
        help="Disable the supervised `class` reward component (weight=0.0) while keeping all physics weights unchanged.",
    )
    args = parser.parse_args()
    no_class = bool(args.no_class)

    activations = (
        tuple(a for a in ACTIVATIONS_TO_TEST if a[0] != "classification_only")
        if no_class
        else ACTIVATIONS_TO_TEST
    )

    dsp_cfg = DSPConfig(use_bellhop_synthetic=True)
    bellhop_train, bellhop_test_by_snr = build_bellhop_train_test_datasets(dsp_cfg)
    bellhop_test = [rec for snr_recs in bellhop_test_by_snr.values() for rec in snr_recs]

    real_dsp_cfg = replace(dsp_cfg, use_bellhop_synthetic=False)
    real_val, real_test = build_real_transfer_datasets(real_dsp_cfg, dataset_configs=TRANSFER_DATASET_CONFIGS)

    tasks = [
        (act_key, act_label, color, no_class, bellhop_train, bellhop_test, real_val, real_test)
        for act_key, act_label, color in activations
    ]
    n_workers = min(len(tasks), max(2, os.cpu_count() or 4))
    mode_desc = "NO-CLASS (class_w=0.0)" if no_class else "STANDARD"
    print(f"[Parallel Ablation | {mode_desc}] Launching {len(tasks)} activation runs across {n_workers} workers...", flush=True)

    results_by_key = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_map = {pool.submit(_run_single_activation, t): t[0] for t in tasks}
        for fut in as_completed(future_map):
            res = fut.result()
            results_by_key[res["key"]] = res
            print(
                f"  [Done] {res['label']:<24} | BH Test={res['bh_acc']:.2f}% | "
                f"Real Val={res['real_val_acc']:.2f}% | Real Test={res['real_test_acc']:.2f}% | nAP={res['real_nap']:.4f}",
                flush=True,
            )

    results = [results_by_key[k] for k, _, _ in activations]

    print("\n" + "=" * 122)
    print(
        f"{'Activation':<30} | {'BH Test':>8} | {'BH nAP':>7} | {'Real Val':>8} | "
        f"{'Real Test':>9} | {'Real nAP':>8} | {'Real F1':>7} | {'HMS':>6} | {'Scooter':>7} | {'AUV':>6}"
    )
    print("-" * 122)
    for r in results:
        print(
            f"{r['label']:<30} | {r['bh_acc']:7.2f}% | {r['bh_nap']:7.4f} | {r['real_val_acc']:7.2f}% | "
            f"{r['real_test_acc']:8.2f}% | {r['real_nap']:8.4f} | {r['real_f1']:7.3f} | "
            f"{r['hms_acc']:5.1f}% | {r['sc_acc']:6.1f}% | {r['auv_acc']:5.1f}%"
        )
    print("=" * 122)

    phys_comps = [c for c in REWARD_COMPONENT_NAMES if c != "class"]
    print("\nREAL HELD-OUT MEAN WEIGHTED REWARD PER COMPONENT:")
    print(f"{'Activation':<28} | " + " | ".join(f"{c:>10}" for c in phys_comps))
    print("-" * (31 + 13 * len(phys_comps)))
    for r in results:
        rc = r.get("real_reward_components", {})
        print(f"{r['label']:<28} | " + " | ".join(f"{rc.get(c, 0.0):+10.4f}" for c in phys_comps))
    print("-" * (31 + 13 * len(phys_comps)))

    # Plot 2x2 comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))

    # (0, 0) Activation curve shapes (with reference log-ratio shown for T=65, s=-25)
    ax00 = axes[0, 0]
    zs = np.linspace(-3.0, 3.0, 400)
    for r in results:
        if r["key"] == "classification_only":
            continue
        if r["key"] == "log_ratio":
            # Illustrate log-ratio curve for bw_mean (tau=65, s=-25)
            ys = np.array([float(np.tanh(2.0 * (-1.0) * np.log(max(1.0, 65.0 - 25.0 * z) / 65.0))) for z in zs])
        else:
            fn = REGIME_ACTIVATIONS[r["key"]]
            ys = np.array([fn(float(z)) for z in zs])
        ax00.plot(zs, ys, color=r["color"], lw=2.1, label=r["label"])
    ax00.axhline(0.0, color="#9ca3af", lw=0.8, ls="--")
    ax00.axvline(0.0, color="#9ca3af", lw=0.8, ls="--")
    ax00.set_title("Regime Activation Curves  φ((x - τ) / s)", fontweight="bold")
    ax00.set_xlabel("Normalized Deviation  z = (x - τ) / s  (>0 favors Underwater)")
    ax00.set_ylabel("uw_affinity  φ(z)")
    ax00.set_ylim(-1.08, 1.08)
    ax00.grid(alpha=0.3)
    ax00.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # (0, 1) Precision-Recall curves on Real Held-Out Test (Underwater vs. Surface)
    ax01 = axes[0, 1]
    ax01.axhline(0.5, color="#9ca3af", ls="-.", lw=1.0, alpha=0.75, label="50/50 Baseline (0.50)")
    for r in results:
        ax01.plot(
            r["real_recall_curve"],
            r["real_norm_prec_curve"],
            color=r["color"],
            ls="--" if r["key"] == "classification_only" else "-",
            lw=2.3 if r["key"] == "classification_only" else 2.0,
            label=f"{r['label']} (nAP={r['real_nap']:.4f})",
        )
    ax01.set_title("Real Held-Out Precision-Recall (Underwater vs. Surface)", fontweight="bold")
    ax01.set_xlabel("Recall (Underwater TPR)")
    ax01.set_ylabel("Class-Normalized Precision (50/50 Prior)")
    ax01.set_xlim(0.0, 1.02)
    ax01.set_ylim(0.45, 1.03)
    ax01.grid(alpha=0.3)
    ax01.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # (1, 0) Overall Accuracy comparison across splits
    ax10 = axes[1, 0]
    x_idx = np.arange(len(results))
    w = 0.26
    ax10.bar(x_idx - w, [r["bh_acc"] for r in results], width=w, color="#60a5fa", label="BELLHOP Test")
    ax10.bar(x_idx, [r["real_val_acc"] for r in results], width=w, color="#34d399", label="Real Validation")
    ax10.bar(x_idx + w, [r["real_test_acc"] for r in results], width=w, color="#f59e0b", label="Real Held-Out Test")
    ax10.set_xticks(x_idx)
    ax10.set_xticklabels([r["key"] for r in results], rotation=20, ha="right")
    ax10.set_ylim(60.0, 103.0)
    ax10.set_ylabel("Accuracy (%)")
    ax10.set_title("Final Accuracy by Regime Activation", fontweight="bold")
    ax10.grid(axis="y", alpha=0.3)
    ax10.legend(loc="lower right", fontsize=8.5)

    # (1, 1) Real Held-Out per-dataset breakdown
    ax11 = axes[1, 1]
    ax11.bar(x_idx - w, [r["hms_acc"] for r in results], width=w, color="#2563eb", label="HearMyShip (Surf)")
    ax11.bar(x_idx, [r["sc_acc"] for r in results], width=w, color="#ea580c", label="ScooterClean (UW)")
    ax11.bar(x_idx + w, [r["auv_acc"] for r in results], width=w, color="#16a34a", label="AUV (UW)")
    ax11.set_xticks(x_idx)
    ax11.set_xticklabels([r["key"] for r in results], rotation=20, ha="right")
    ax11.set_ylim(50.0, 105.0)
    ax11.set_ylabel("Real Held-Out Accuracy (%)")
    ax11.set_title("Real Held-Out Per-Dataset Breakdown", fontweight="bold")
    ax11.grid(axis="y", alpha=0.3)
    ax11.legend(loc="lower right", fontsize=8.5)

    mode_title = " (No Class Reward)" if no_class else ""
    fig.suptitle(
        f"Physics-Informed Regime Activation Ablation{mode_title} (45 Epochs, Seed 42)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    suffix = "_no_class" if no_class else ""
    out_path = os.path.join(OUTPUT_DIR, f"drl_activation_comparison{suffix}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] Activation Comparison Figure -> {out_path}", flush=True)

    rc_out_path = os.path.join(OUTPUT_DIR, f"drl_activation_reward_components{suffix}.png")
    _plot_reward_components_grid(results, no_class=no_class, out_path=rc_out_path)


if __name__ == "__main__":
    main()
