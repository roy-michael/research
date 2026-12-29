"""
Uniform 20-second episode duration experiment (`segment_duration_sec = 20.0`,
`tib_max_win_sec = 20.0`) across BELLHOP synthetic and all real datasets
(`HearMyShip`, `ScooterClean`, `AUV`), eliminating the 20s vs 60s TiB scale mismatch
while keeping 50/50 Surface-Underwater parity in both episodes and steps.
"""

import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRL_DIR = os.path.dirname(SCRIPT_DIR)
if DRL_DIR not in sys.path:
    sys.path.insert(0, DRL_DIR)

import data.loader as loader_mod  # noqa: E402
from config import (  # noqa: E402
    DSPConfig,
    OUTPUT_DIR,
    REWARD_COMPONENT_NAMES,
    TRANSFER_DATASET_CONFIGS,
)
from scripts.compare_weighting_methods import (  # noqa: E402
    METHODS_TO_TEST,
    _run_single_method,
)


CACHE_BH_20S = os.path.join(OUTPUT_DIR, "bellhop_2class_features_20s_cache.pkl")
CACHE_REAL_20S = os.path.join(OUTPUT_DIR, "real_transfer_2class_20s_cache.pkl")


def _build_20s_datasets():
    dsp_20 = DSPConfig(
        segment_duration_sec=20.0,
        tib_max_win_sec=20.0,
        use_bellhop_synthetic=True,
        use_cache=False,
    )

    if os.path.exists(CACHE_BH_20S):
        print(f"  [Cache Hit] {CACHE_BH_20S}", flush=True)
        with open(CACHE_BH_20S, "rb") as f:
            bh_cached = pickle.load(f)
        bellhop_train = bh_cached["train_dataset"]
        bellhop_test_by_snr = bh_cached["test_datasets_by_snr"]
    else:
        print("  [Building] 20s BELLHOP synthetic datasets...", flush=True)
        bellhop_train, bellhop_test_by_snr = loader_mod.build_bellhop_train_test_datasets(dsp_20)
        tmp = CACHE_BH_20S + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(
                {"train_dataset": bellhop_train, "test_datasets_by_snr": bellhop_test_by_snr},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(tmp, CACHE_BH_20S)

    bellhop_test = [rec for snr_recs in bellhop_test_by_snr.values() for rec in snr_recs]

    if os.path.exists(CACHE_REAL_20S):
        print(f"  [Cache Hit] {CACHE_REAL_20S}", flush=True)
        with open(CACHE_REAL_20S, "rb") as f:
            rl_cached = pickle.load(f)
        real_val = rl_cached["train_dataset"]
        real_test = rl_cached["test_dataset"]
    else:
        print("  [Building] 20s balanced real datasets...", flush=True)
        cfgs_20 = []
        for c in TRANSFER_DATASET_CONFIGS:
            c2 = dict(c)
            if c2["name"] == "ScooterClean":
                c2["train_eps"] = 135
                c2["test_eps"] = 90
            elif c2["name"] == "AUV":
                c2["train_eps"] = 365
                c2["test_eps"] = 110
            cfgs_20.append(c2)

        real_dsp_20 = replace(dsp_20, use_bellhop_synthetic=False, use_cache=False)
        real_val, real_test = loader_mod.build_real_transfer_datasets(real_dsp_20, dataset_configs=cfgs_20)
        tmp = CACHE_REAL_20S + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"train_dataset": real_val, "test_dataset": real_test}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, CACHE_REAL_20S)

    tr_s = sum(len(r["steps"]) for r in real_val if r["metadata"]["target_class"] == 1)
    tr_u = sum(len(r["steps"]) for r in real_val if r["metadata"]["target_class"] == 0)
    te_s = sum(len(r["steps"]) for r in real_test if r["metadata"]["target_class"] == 1)
    te_u = sum(len(r["steps"]) for r in real_test if r["metadata"]["target_class"] == 0)
    print(f"  [20s Balance] Val Surf={tr_s} UW={tr_u} | Test Surf={te_s} UW={te_u}", flush=True)

    return bellhop_train, bellhop_test, bellhop_test_by_snr, real_val, real_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20s uniform-duration weighting comparison.")
    parser.add_argument("--activation", type=str, default="tanh", help="Regime activation function")
    args = parser.parse_args()

    bellhop_train, bellhop_test, bellhop_test_by_snr, real_val, real_test = _build_20s_datasets()
    real_test_by_snr = loader_mod.group_real_dataset_by_snr_bins(real_test) if hasattr(loader_mod, "group_real_dataset_by_snr_bins") else {}
    if not real_test_by_snr:
        from rl import group_real_dataset_by_snr_bins
        real_test_by_snr = group_real_dataset_by_snr_bins(real_test)

    tasks = [
        (mode, label, color, args.activation, bellhop_train, bellhop_test, bellhop_test_by_snr, real_val, real_test, real_test_by_snr)
        for mode, label, color in METHODS_TO_TEST
    ]
    n_workers = min(len(tasks), max(2, os.cpu_count() or 4))
    print(f"[20s Uniform Ablation | activation={args.activation}] Launching {len(tasks)} methods across {n_workers} workers...", flush=True)

    results_by_mode = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_map = {pool.submit(_run_single_method, t): t[0] for t in tasks}
        for fut in as_completed(future_map):
            res = fut.result()
            results_by_mode[res["mode"]] = res
            print(
                f"  [Done] {res['label']:<34} | BH={res['bh_acc']:.2f}% | "
                f"RealVal={res['real_val_acc']:.2f}% | RealTest={res['real_test_acc']:.2f}% | nAP={res['real_nap']:.4f}",
                flush=True,
            )

    results = [results_by_mode[m] for m, _, _ in METHODS_TO_TEST]
    print("\n" + "=" * 120)
    print(
        f"{'Weighting Method (20s)':<34} | {'BH Test':>8} | {'BH nAP':>7} | {'Real Val':>8} | "
        f"{'Real Test':>9} | {'Real nAP':>8} | {'Real F1':>7} | {'HMS':>6} | {'Scooter':>7} | {'AUV':>6}"
    )
    print("-" * 120)
    for r in results:
        print(
            f"{r['label']:<34} | {r['bh_acc']:7.2f}% | {r['bh_nap']:7.4f} | {r['real_val_acc']:7.2f}% | "
            f"{r['real_test_acc']:8.2f}% | {r['real_nap']:8.4f} | {r['real_f1']:7.3f} | "
            f"{r['hms_acc']:5.1f}% | {r['sc_acc']:6.1f}% | {r['auv_acc']:5.1f}%"
        )
    print("=" * 120)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    comp_colors = plt.cm.tab10(np.linspace(0, 0.9, len(REWARD_COMPONENT_NAMES)))

    ax00 = axes[0, 0]
    lw_lag = results_by_mode["lagrangian"]["learned_weights"]
    for c_idx, c_name in enumerate(REWARD_COMPONENT_NAMES):
        vals = lw_lag.get(c_name, [])
        if vals:
            ax00.plot(np.arange(1, len(vals) + 1), vals, lw=1.8, color=comp_colors[c_idx], label=c_name)
    ax00.set_title("PPO-Lagrangian: Dynamic Multipliers λ_k (20s)", fontweight="bold")
    ax00.set_xlabel("Epoch")
    ax00.set_ylabel("Normalized Weight")
    ax00.grid(alpha=0.3)
    ax00.legend(loc="upper right", ncol=2, fontsize=7.8)

    ax01 = axes[0, 1]
    lw_unc = results_by_mode["uncertainty"]["learned_weights"]
    for c_idx, c_name in enumerate(REWARD_COMPONENT_NAMES):
        vals = lw_unc.get(c_name, [])
        if vals:
            ax01.plot(np.arange(1, len(vals) + 1), vals, lw=1.8, color=comp_colors[c_idx], label=c_name)
    ax01.set_title("Uncertainty Weighting: Learned 1/σ_k² Weights (20s)", fontweight="bold")
    ax01.set_xlabel("Epoch")
    ax01.set_ylabel("Normalized Weight")
    ax01.grid(alpha=0.3)
    ax01.legend(loc="upper right", ncol=2, fontsize=7.8)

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
    ax10.set_title("Real Held-Out Precision-Recall (20s Uniform)", fontweight="bold")
    ax10.set_xlabel("Recall (Underwater TPR)")
    ax10.set_ylabel("Class-Normalized Precision (50/50 Prior)")
    ax10.set_xlim(0.0, 1.02)
    ax10.set_ylim(0.45, 1.03)
    ax10.grid(alpha=0.3)
    ax10.legend(loc="lower left", fontsize=8.2)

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
    ax11.set_title("Accuracy Comparison (20s Uniform Duration)", fontweight="bold")
    ax11.grid(axis="y", alpha=0.3)
    ax11.legend(loc="upper center", ncol=3, fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        f"20s Uniform-Duration Weighting Comparison (activation={args.activation})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(OUTPUT_DIR, f"drl_weighting_methods_comparison_20s_{args.activation}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] 20s Weighting Comparison -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
