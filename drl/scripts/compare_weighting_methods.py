"""
Parallel comparison of Multi-Head PPO reward-weighting methods:
  1. `fixed`       : Static physics-group weights (`REWARD_WEIGHTS`)
  2. `lagrangian`  : Dynamic PPO-Lagrangian multipliers (dual ascent on per-head targets)
  3. `uncertainty` : Homoscedastic Uncertainty Weighting (learned inverse-variance per head)
  4. `pareto`      : Pareto Front Conditioning ([s_t, w] with Dirichlet-sampled preferences)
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
    REWARD_WEIGHTS,
    TRANSFER_DATASET_CONFIGS,
    TrainConfig,
)
from data import build_bellhop_train_test_datasets, build_real_transfer_datasets  # noqa: E402
from rl import (  # noqa: E402
    AcousticPIMLEnv,
    evaluate_agent_by_dataset,
    evaluate_precision_recall_by_snr,
    evaluate_precision_recall_on_dataset,
    group_real_dataset_by_snr_bins,
    train_piml_agent,
)


METHODS_TO_TEST = (
    ("fixed", "Fixed Weights (Baseline)", "#2563eb"),
    ("lagrangian", "PPO-Lagrangian (Dynamic λ_k)", "#ea580c"),
    ("uncertainty", "Uncertainty Weighting (1/σ_k²)", "#059669"),
    ("pareto", "Pareto FiLM [s_t, w]", "#7c3aed"),
    ("physics_only", "Physics Only (w_class = 0)", "#64748b"),
)


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_single_method(task_args):
    mode, label, color, regime_activation, bellhop_train, bellhop_test, bellhop_test_by_snr, real_val, real_test, real_test_by_snr = task_args
    torch.set_num_threads(1)

    base_cfg = TrainConfig()
    _set_seeds(base_cfg.seed)

    is_dynamic = mode in ("lagrangian", "uncertainty", "pareto")
    is_pareto = mode == "pareto"
    is_phys_only = mode == "physics_only"
    phys_only_weights = tuple(0.0 if i == 0 else float(w) for i, w in enumerate(base_cfg.reward_weights))
    # Dynamic/Pareto methods consume unweighted [-1, 1] rewards from env so critic/multipliers see true scales
    if is_dynamic:
        env_weights = tuple(1.0 for _ in REWARD_COMPONENT_NAMES)
    elif is_phys_only:
        env_weights = phys_only_weights
    else:
        env_weights = base_cfg.reward_weights
    phys_base = np.array(base_cfg.reward_weights[1:], dtype=np.float32)
    phys_base = phys_base / max(1e-8, float(np.sum(phys_base)))
    pareto_eval_w = tuple(float(x) for x in np.concatenate([[0.5], 0.5 * phys_base]))

    cfg = replace(
        base_cfg,
        regime_activation=regime_activation,
        weighting_mode="fixed" if is_phys_only else mode,
        reward_weights=phys_only_weights if is_phys_only else base_cfg.reward_weights,
        eval_interval=5,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
        dataset_configs=BELLHOP_DATASET_CONFIGS + TRANSFER_DATASET_CONFIGS,
    )

    train_env = AcousticPIMLEnv(
        bellhop_train,
        balanced_sampling=True,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
        pareto_conditioning=is_pareto,
        pareto_alpha=cfg.pareto_alpha,
    )
    val_env = AcousticPIMLEnv(
        real_val,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
        pareto_conditioning=is_pareto,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )
    bh_test_env = AcousticPIMLEnv(
        bellhop_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
        pareto_conditioning=is_pareto,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )
    real_test_env = AcousticPIMLEnv(
        real_test,
        balanced_sampling=False,
        reward_mode=cfg.reward_mode,
        state_indices=cfg.state_indices,
        reward_weights=env_weights,
        regime_activation=cfg.regime_activation,
        pareto_conditioning=is_pareto,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )

    model, hist = train_piml_agent(train_env, train_cfg=cfg, eval_env=val_env)

    bh_eval = evaluate_agent_by_dataset(bh_test_env, model)
    real_val_eval = evaluate_agent_by_dataset(val_env, model)
    real_te_eval = evaluate_agent_by_dataset(real_test_env, model)

    bh_pr = evaluate_precision_recall_on_dataset(
        bellhop_test, model, state_indices=cfg.state_indices, pos_class=0,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )
    real_pr = evaluate_precision_recall_on_dataset(
        real_test, model, state_indices=cfg.state_indices, pos_class=0,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )
    bh_snr_pr = evaluate_precision_recall_by_snr(
        bellhop_test_by_snr, model, state_indices=cfg.state_indices, pos_class=0,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )
    real_snr_pr = evaluate_precision_recall_by_snr(
        real_test_by_snr, model, state_indices=cfg.state_indices, pos_class=0,
        pareto_eval_weights=pareto_eval_w if is_pareto else None,
    )

    # For Pareto-conditioned policy, sweep 10 preference vectors across w_class in [0.3, 1.0]
    pareto_sweep = []
    if is_pareto:
        for alpha in np.linspace(0.3, 1.0, 10):
            alpha_f = float(alpha)
            s_w = tuple(float(x) for x in np.concatenate([[alpha_f], (1.0 - alpha_f) * phys_base]))
            sw_env = AcousticPIMLEnv(
                real_test,
                balanced_sampling=False,
                reward_mode=cfg.reward_mode,
                state_indices=cfg.state_indices,
                reward_weights=env_weights,
                regime_activation=cfg.regime_activation,
                pareto_conditioning=True,
                pareto_eval_weights=s_w,
            )
            sw_eval = evaluate_agent_by_dataset(sw_env, model)
            sw_pr = evaluate_precision_recall_on_dataset(
                real_test, model, state_indices=cfg.state_indices, pos_class=0,
                pareto_eval_weights=s_w,
            )
            pareto_sweep.append({
                "name": f"w_cls={alpha_f:.2f}",
                "alpha": alpha_f,
                "acc": float(sw_eval["_overall_acc"]),
                "prec": float(sw_pr["precision"]),
                "rec": float(sw_pr["recall"]),
                "nap": float(sw_pr.get("norm_average_precision", sw_pr["average_precision"])),
                "hms_acc": float(sw_eval["HearMyShip"]["accuracy"]),
                "sc_acc": float(sw_eval["ScooterClean"]["accuracy"]),
                "auv_acc": float(sw_eval["AUV"]["accuracy"]),
            })

    return {
        "mode": mode,
        "label": label,
        "color": color,
        "learned_weights": hist.get("learned_weights", {}),
        "bh_acc": float(bh_eval["_overall_acc"]),
        "bh_nap": float(bh_pr.get("norm_average_precision", bh_pr["average_precision"])),
        "real_val_acc": float(real_val_eval["_overall_acc"]),
        "real_test_acc": float(real_te_eval["_overall_acc"]),
        "real_nap": float(real_pr.get("norm_average_precision", real_pr["average_precision"])),
        "real_f1": float(real_pr["f1"]),
        "real_recall_curve": np.asarray(real_pr["recall_curve"], dtype=np.float64),
        "real_norm_prec_curve": np.asarray(real_pr.get("norm_precision_curve", real_pr["precision_curve"]), dtype=np.float64),
        "hms_acc": float(real_te_eval["HearMyShip"]["accuracy"]),
        "sc_acc": float(real_te_eval["ScooterClean"]["accuracy"]),
        "auv_acc": float(real_te_eval["AUV"]["accuracy"]),
        "bh_snr_nap": {float(k): float(v.get("norm_average_precision", v["average_precision"])) for k, v in bh_snr_pr.items()},
        "real_snr_nap": {float(k): float(v.get("norm_average_precision", v["average_precision"])) for k, v in real_snr_pr.items()},
        "pareto_sweep": pareto_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-head PPO weighting comparison")
    parser.add_argument("--activation", type=str, default="tanh", help="Regime activation function")
    args = parser.parse_args()
    regime_activation = args.activation
    suffix = f"_{regime_activation}" if regime_activation != "tanh" else ""

    dsp_cfg = DSPConfig(use_bellhop_synthetic=True)
    bellhop_train, bellhop_test_by_snr = build_bellhop_train_test_datasets(dsp_cfg)
    bellhop_test = [rec for snr_recs in bellhop_test_by_snr.values() for rec in snr_recs]

    real_dsp_cfg = replace(dsp_cfg, use_bellhop_synthetic=False)
    real_val, real_test = build_real_transfer_datasets(real_dsp_cfg, dataset_configs=TRANSFER_DATASET_CONFIGS)
    real_test_by_snr = group_real_dataset_by_snr_bins(real_test, bin_edges=(-5.0, 0.0, 5.0, 10.0))

    tasks = [
        (mode, label, color, regime_activation, bellhop_train, bellhop_test, bellhop_test_by_snr, real_val, real_test, real_test_by_snr)
        for mode, label, color in METHODS_TO_TEST
    ]
    n_workers = min(len(tasks), max(2, os.cpu_count() or 4))
    print(f"[Weighting Ablation | activation={regime_activation}] Launching {len(tasks)} methods across {n_workers} workers...", flush=True)

    results_by_mode = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_map = {pool.submit(_run_single_method, t): t[0] for t in tasks}
        for fut in as_completed(future_map):
            res = fut.result()
            results_by_mode[res["mode"]] = res
            print(
                f"  [Done] {res['label']:<30} | BH={res['bh_acc']:.2f}% | "
                f"RealVal={res['real_val_acc']:.2f}% | RealTest={res['real_test_acc']:.2f}% | nAP={res['real_nap']:.4f}",
                flush=True,
            )

    results = [results_by_mode[m] for m, _, _ in METHODS_TO_TEST]

    print("\n" + "=" * 116)
    print(
        f"{'Weighting Method':<30} | {'BH Test':>8} | {'BH nAP':>7} | {'Real Val':>8} | "
        f"{'Real Test':>9} | {'Real nAP':>8} | {'Real F1':>7} | {'HMS':>6} | {'Scooter':>7} | {'AUV':>6}"
    )
    print("-" * 116)
    for r in results:
        print(
            f"{r['label']:<30} | {r['bh_acc']:7.2f}% | {r['bh_nap']:7.4f} | {r['real_val_acc']:7.2f}% | "
            f"{r['real_test_acc']:8.2f}% | {r['real_nap']:8.4f} | {r['real_f1']:7.3f} | "
            f"{r['hms_acc']:5.1f}% | {r['sc_acc']:6.1f}% | {r['auv_acc']:5.1f}%"
        )
    print("=" * 116)

    for mode_key in ("lagrangian", "uncertainty"):
        lw = results_by_mode[mode_key]["learned_weights"]
        print(f"\nFinal Learned Weights ({mode_key}):")
        for c in REWARD_COMPONENT_NAMES:
            vals = lw.get(c, [])
            if vals:
                print(f"  {c:<15}: {vals[-1]:.4f}")

    pareto_res = results_by_mode.get("pareto", {})
    if pareto_res.get("pareto_sweep"):
        print("\nPareto Conditioning 10-Point Preference Sweep (w_class vs. w_phys on Real Held-Out Test):")
        for sw in pareto_res["pareto_sweep"]:
            print(
                f"  {sw['name']:<12}: Acc={sw['acc']:5.2f}% | Prec={sw['prec']:.3f} | Rec={sw['rec']:.3f} | "
                f"nAP={sw['nap']:.4f} | HMS={sw['hms_acc']:5.1f}% | Scooter={sw['sc_acc']:5.1f}% | AUV={sw['auv_acc']:5.1f}%"
            )

    # Plot 2x2 summary
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    comp_colors = plt.cm.tab10(np.linspace(0, 0.9, len(REWARD_COMPONENT_NAMES)))

    # (0, 0) Lagrangian learned weights
    ax00 = axes[0, 0]
    lw_lag = results_by_mode["lagrangian"]["learned_weights"]
    for c_idx, c_name in enumerate(REWARD_COMPONENT_NAMES):
        vals = lw_lag.get(c_name, [])
        if vals:
            ax00.plot(np.arange(1, len(vals) + 1), vals, lw=1.8, color=comp_colors[c_idx], label=c_name)
    ax00.set_title("PPO-Lagrangian: Dynamic Multipliers λ_k Over Epochs", fontweight="bold")
    ax00.set_xlabel("Epoch")
    ax00.set_ylabel("Normalized Weight")
    ax00.grid(alpha=0.3)
    ax00.legend(loc="upper right", ncol=2, fontsize=7.8)

    # (0, 1) Uncertainty learned weights
    ax01 = axes[0, 1]
    lw_unc = results_by_mode["uncertainty"]["learned_weights"]
    for c_idx, c_name in enumerate(REWARD_COMPONENT_NAMES):
        vals = lw_unc.get(c_name, [])
        if vals:
            ax01.plot(np.arange(1, len(vals) + 1), vals, lw=1.8, color=comp_colors[c_idx], label=c_name)
    ax01.set_title("Uncertainty Weighting: Learned Inverse-Variance Weights", fontweight="bold")
    ax01.set_xlabel("Epoch")
    ax01.set_ylabel("Normalized Weight")
    ax01.grid(alpha=0.3)
    ax01.legend(loc="upper right", ncol=2, fontsize=7.8)

    # (1, 0) Real Held-Out Precision-Recall
    ax10 = axes[1, 0]
    ax10.axhline(0.5, color="#9ca3af", ls="-.", lw=1.0, alpha=0.75, label="50/50 Baseline (0.50)")
    for r in results:
        ax10.plot(
            r["real_recall_curve"],
            r["real_norm_prec_curve"],
            color=r["color"],
            lw=2.1,
            label=f"{r['label']} (nAP={r['real_nap']:.4f})",
        )
    ax10.set_title("Real Held-Out Precision-Recall (Underwater vs. Surface)", fontweight="bold")
    ax10.set_xlabel("Recall (Underwater TPR)")
    ax10.set_ylabel("Class-Normalized Precision (50/50 Prior)")
    ax10.set_xlim(0.0, 1.02)
    ax10.set_ylim(0.45, 1.03)
    ax10.grid(alpha=0.3)
    ax10.legend(loc="lower left", fontsize=8.2)

    # (1, 1) Accuracy comparison + Real dataset breakdown
    ax11 = axes[1, 1]
    x_idx = np.arange(len(results))
    w = 0.16
    bh_vals = [r["bh_acc"] for r in results]
    rt_vals = [r["real_test_acc"] for r in results]
    hms_vals = [r["hms_acc"] for r in results]
    sc_vals = [r["sc_acc"] for r in results]
    auv_vals = [r["auv_acc"] for r in results]
    ax11.bar(x_idx - 2.0 * w, bh_vals, width=w, color="#60a5fa", label="BELLHOP Test")
    ax11.bar(x_idx - 1.0 * w, rt_vals, width=w, color="#f59e0b", label="Real Test")
    ax11.bar(x_idx + 0.0 * w, hms_vals, width=w, color="#2563eb", label="HearMyShip (Surf)")
    ax11.bar(x_idx + 1.0 * w, sc_vals, width=w, color="#ea580c", label="ScooterClean (UW)")
    ax11.bar(x_idx + 2.0 * w, auv_vals, width=w, color="#16a34a", label="AUV (UW)")
    min_bar = min(bh_vals + rt_vals + hms_vals + sc_vals + auv_vals)
    y_min = max(0.0, float(np.floor(min_bar / 5.0) * 5.0 - 10.0))
    ax11.set_xticks(x_idx)
    ax11.set_xticklabels([r["mode"] for r in results], rotation=12, ha="right")
    ax11.set_ylim(y_min, 112.0)
    ax11.set_ylabel("Accuracy (%)")
    ax11.set_title("Accuracy Comparison Across Weighting Methods", fontweight="bold")
    ax11.grid(axis="y", alpha=0.3)
    ax11.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Multi-Head PPO Weighting Comparison: Fixed vs. Lagrangian vs. Uncertainty vs. Pareto",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(OUTPUT_DIR, f"drl_weighting_methods_comparison{suffix}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] Weighting Methods Comparison -> {out_path}", flush=True)

    # Dedicated 10-point Pareto Front Sweep plot (w_class vs. w_phys at inference)
    sweep_pts = pareto_res.get("pareto_sweep", [])
    if sweep_pts:
        fig_p, (ax_pr, ax_acc) = plt.subplots(1, 2, figsize=(14.0, 5.6))
        alphas = np.array([p["alpha"] for p in sweep_pts])
        recs = np.array([p["rec"] for p in sweep_pts])
        precs = np.array([p["prec"] for p in sweep_pts])

        ax_pr.plot(recs, precs, color="#7c3aed", lw=1.8, alpha=0.65, zorder=1)
        sc = ax_pr.scatter(recs, precs, c=alphas, cmap="viridis", s=95, edgecolors="#111827", zorder=2)
        for idx_p, p in enumerate(sweep_pts):
            if idx_p in (0, 3, 6, 9):
                ax_pr.annotate(
                    f"w_cls={p['alpha']:.2f}",
                    (p["rec"], p["prec"]),
                    textcoords="offset points",
                    xytext=(6, 6 if idx_p % 2 == 0 else -11),
                    fontsize=8.0,
                )
        cbar = fig_p.colorbar(sc, ax=ax_pr)
        cbar.set_label("w_class  (0 = Pure Physics, 1 = Pure Class)")
        ax_pr.set_title("Pareto Operating Trajectory (Precision vs. Recall)", fontweight="bold")
        ax_pr.set_xlabel("Recall (Underwater TPR)")
        ax_pr.set_ylabel("Precision (Underwater)")
        ax_pr.grid(alpha=0.3)

        ax_acc.plot(alphas, [p["acc"] for p in sweep_pts], "o-", color="#111827", lw=2.0, label="Real Held-Out Overall")
        ax_acc.plot(alphas, [p["hms_acc"] for p in sweep_pts], "s--", color="#2563eb", lw=1.8, label="HearMyShip (Surf)")
        ax_acc.plot(alphas, [p["sc_acc"] for p in sweep_pts], "^:", color="#ea580c", lw=1.8, label="ScooterClean (UW)")
        ax_acc.plot(alphas, [p["auv_acc"] for p in sweep_pts], "d:", color="#16a34a", lw=1.8, label="AUV (UW)")
        ax_acc.set_title("Accuracy Trade-Off Across 10 (w_class, w_phys) Vectors", fontweight="bold")
        ax_acc.set_xlabel("w_class  (w_phys = 1 - w_class)")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(alpha=0.3)
        ax_acc.legend(loc="best", fontsize=8.5)

        fig_p.suptitle(
            "Pareto Front Inference Sweep (No Retraining): Moving Operating Point via [s_t, w]",
            fontsize=13.0,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p_out_path = os.path.join(OUTPUT_DIR, f"drl_pareto_front_sweep{suffix}.png")
        plt.savefig(p_out_path, dpi=300)
        plt.close(fig_p)
        print(f"[Saved] Pareto Front Sweep -> {p_out_path}", flush=True)

    # Binned nAP vs. SNR summary & plot (BELLHOP + Real Held-Out)
    bh_snrs = sorted(bellhop_test_by_snr.keys())
    real_snrs = sorted(real_test_by_snr.keys())
    print("\nBinned nAP vs. SNR (BELLHOP Test):")
    print("  " + f"{'Method':<30} | " + " | ".join(f"{s:>6.1f}" for s in bh_snrs))
    for r in results:
        print("  " + f"{r['label']:<30} | " + " | ".join(f"{r['bh_snr_nap'].get(s, float('nan')):6.4f}" for s in bh_snrs))

    print("\nBinned nAP vs. SNR (Real Held-Out Test):")
    print("  " + f"{'Method':<30} | " + " | ".join(f"{s:>6.1f}" for s in real_snrs))
    for r in results:
        print("  " + f"{r['label']:<30} | " + " | ".join(f"{r['real_snr_nap'].get(s, float('nan')):6.4f}" for s in real_snrs))

    fig_snr, (ax_bh, ax_rl) = plt.subplots(1, 2, figsize=(14.5, 5.5), sharey=True)
    for r in results:
        ax_bh.plot(
            bh_snrs, [r["bh_snr_nap"].get(s, float("nan")) for s in bh_snrs],
            "o-", color=r["color"], lw=2.0, label=r["label"],
        )
        ax_rl.plot(
            real_snrs, [r["real_snr_nap"].get(s, float("nan")) for s in real_snrs],
            "o-", color=r["color"], lw=2.0, label=r["label"],
        )
    ax_bh.axhline(0.5, color="#9ca3af", ls="-.", lw=1.0, alpha=0.75)
    ax_rl.axhline(0.5, color="#9ca3af", ls="-.", lw=1.0, alpha=0.75)
    ax_bh.set_title("BELLHOP Multi-SNR Test: nAP vs. SNR", fontweight="bold")
    ax_bh.set_xlabel("SNR (dB)")
    ax_bh.set_ylabel("Class-Normalized Average Precision (nAP)")
    ax_bh.set_ylim(0.45, 1.03)
    ax_bh.grid(alpha=0.3)
    ax_bh.legend(loc="lower right", fontsize=8.2)

    ax_rl.set_title("Real Held-Out Test: nAP vs. Binned SNR", fontweight="bold")
    ax_rl.set_xlabel("Mean Bin SNR (dB)")
    ax_rl.grid(alpha=0.3)
    ax_rl.legend(loc="lower right", fontsize=8.2)

    fig_snr.suptitle(
        "SNR-Stratified Normalized Average Precision (nAP) Across Weighting Methods",
        fontsize=13.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    snr_out_path = os.path.join(OUTPUT_DIR, f"drl_weighting_nap_vs_snr{suffix}.png")
    plt.savefig(snr_out_path, dpi=300)
    plt.close(fig_snr)
    print(f"[Saved] nAP vs. SNR Comparison -> {snr_out_path}", flush=True)


if __name__ == "__main__":
    main()
