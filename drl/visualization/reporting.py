"""
Console statistical reporting and static figure generation (`drl.visualization.reporting`).
"""

from typing import List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt

from config import (
    BELLHOP_DATASET_CONFIGS,
    REAL_DATASET_CONFIGS,
    OUTPUT_PLOT_PATH,
    OUTPUT_FAIRNESS_PLOT_PATH,
    OUTPUT_FAIRNESS_HIST_PATH,
    OUTPUT_FAIRNESS_CHANGE_PATH,
    OUTPUT_PR_SNR_PLOT_PATH,
    CLASS_UNDERWATER,
    CLASS_SURFACE,
    CLASS_NAMES,
    NUM_CLASSES,
)


def print_feature_summary(
    train_dataset: List[Dict[str, Any]],
    test_dataset: List[Dict[str, Any]],
    dataset_configs: List[Dict[str, Any]] = None,
) -> None:
    """
    Prints the extracted DSP, Watershed Bandwidth, 0.5s Digital PLL, and
    Per-Minute Multiscale TiB & Scale-Uniformity Fairness summary across all datasets and physical classes.
    """
    if dataset_configs is None:
        dataset_configs = REAL_DATASET_CONFIGS

    n_tr_eps = len(train_dataset)
    n_te_eps = len(test_dataset)
    n_slices_tr = sum(len(d["steps"]) for d in train_dataset)
    n_slices_te = sum(len(d["steps"]) for d in test_dataset)

    print("\n" + "-" * 122)
    print(
        f"EXTRACTED REAL DATASET FEATURE & MULTISCALE TiB FAIRNESS SUMMARY "
        f"(TRAIN: {n_tr_eps} mins [{n_slices_tr} sl] | TEST: {n_te_eps} mins [{n_slices_te} sl])"
    )
    print("-" * 122)
    for cfg in dataset_configs:
        ds_name = cfg["name"]
        tr_recs = [d for d in train_dataset if d["metadata"]["dataset_name"] == ds_name]
        te_recs = [d for d in test_dataset if d["metadata"]["dataset_name"] == ds_name]
        all_recs = tr_recs + te_recs
        if not all_recs:
            continue
        all_steps = [s for d in all_recs for s in d["steps"]]

        f_dom_m = np.mean([s["f_dom"] for s in all_steps])
        bw_m = np.mean([s["bw_measured"] for s in all_steps])
        plv_m = np.mean([s["plv_r"] for s in all_steps])
        snr_m = np.mean([d["metadata"].get("snr_band_db", d["metadata"].get("snr_peak", 10.0)) for d in all_recs])

        # Physical class counts
        classes_present = [d["metadata"]["target_class_name"] for d in all_recs]
        cls_summary = ", ".join(f"{c}: {classes_present.count(c)}" for c in sorted(set(classes_present)))

        min_mean_tib = np.mean([d["metadata"]["minute_tib_stats"]["minute_mean_tib"] for d in all_recs])
        min_std_tib = np.mean([d["metadata"]["minute_tib_stats"]["minute_std_tib"] for d in all_recs])
        min_fair_tib = np.mean([d["metadata"]["minute_tib_stats"]["minute_fair_tib"] for d in all_recs])
        min_delta_tib = np.mean([d["metadata"]["minute_tib_stats"]["delta_tib"] for d in all_recs])

        print(
            f"  {ds_name:<11} (Tr={len(tr_recs):2d}m, Te={len(te_recs):2d}m | {cls_summary}):\n"
            f"    -> f_dom={f_dom_m:5.1f} Hz | BW={bw_m:5.1f} Hz | PLL R={plv_m:.3f} | SNR={snr_m:4.1f} dB | "
            f"MeanTiB={min_mean_tib:.2f} | JainFair={min_fair_tib:.3f} | dTiB={min_delta_tib:+.3f}"
        )
    print("-" * 122)


def print_evaluation_summary(
    ppo_train_eval: Dict[str, Dict[str, Any]],
    cpo_train_eval: Dict[str, Dict[str, Any]],
    ppo_test_eval: Dict[str, Dict[str, Any]],
    cpo_test_eval: Dict[str, Dict[str, Any]],
    dataset_configs: List[Dict[str, Any]] = None,
) -> None:
    """Prints the disjoint Train vs. Held-Out Test evaluation comparison table with 3-Class breakdown."""
    if dataset_configs is None:
        dataset_configs = REAL_DATASET_CONFIGS

    print("\n" + "=" * 122)
    print("DISJOINT TRAIN vs. HELD-OUT TEST EVALUATION RESULTS (2-CLASS ACOUSTIC VERIFICATION)")
    print("=" * 122)
    print(
        f"{'Dataset':<12} | {'Policy':<8} | {'Train Acc':<10} | {'Test Acc':<10} | "
        f"{'Test Cost':<10} | {'Test Reward':<11} | {'Fairness R_f':<12} | {'BW Gate':<10} | {'Target BW':<10}"
    )
    print("-" * 122)
    has_cpo = bool(cpo_test_eval)
    for cfg in dataset_configs:
        ds_name = cfg["name"]
        if ds_name not in ppo_test_eval or (has_cpo and ds_name not in cpo_test_eval):
            continue
        p_te = ppo_test_eval[ds_name]
        p_tr_acc = f"{ppo_train_eval[ds_name]['accuracy']:9.1f}%" if ds_name in ppo_train_eval else "      N/A "
        print(
            f"{ds_name:<12} | {'PIML-PPO':<8} | {p_tr_acc} | {p_te['accuracy']:9.1f}% | "
            f"{p_te['cost']:10.3f} | {p_te['reward']:+11.3f} | {p_te['fairness_regime_reward']:+12.3f} | "
            f"{p_te['bw_gate_hz']:7.1f} Hz | {p_te['target_bw_hz']:7.1f} Hz"
        )
        if has_cpo:
            c_te = cpo_test_eval[ds_name]
            c_tr_acc = f"{cpo_train_eval[ds_name]['accuracy']:9.1f}%" if ds_name in cpo_train_eval else "      N/A "
            print(
                f"{ds_name:<12} | {'PIML-CPO':<8} | {c_tr_acc} | {c_te['accuracy']:9.1f}% | "
                f"{c_te['cost']:10.3f} | {c_te['reward']:+11.3f} | {c_te['fairness_regime_reward']:+12.3f} | "
                f"{c_te['bw_gate_hz']:7.1f} Hz | {c_te['target_bw_hz']:7.1f} Hz"
            )
        print("-" * 122)

    # 2-Class aggregate verification accuracy
    if "_classes" in ppo_test_eval:
        print("  HELD-OUT 2-CLASS CLASSIFICATION ACCURACY BREAKDOWN:")
        for cls_name in CLASS_NAMES:
            p_cls = ppo_test_eval["_classes"].get(cls_name, 0.0)
            if has_cpo and "_classes" in cpo_test_eval:
                c_cls = cpo_test_eval["_classes"].get(cls_name, 0.0)
                print(f"    • {cls_name:<20}: PIML-PPO = {p_cls:5.1f}% | PIML-CPO = {c_cls:5.1f}%")
            else:
                print(f"    • {cls_name:<20}: PIML-PPO = {p_cls:5.1f}%")
        print("=" * 122)


def print_snr_pr_summary(
    ppo_pr_by_snr: Dict[float, Dict[str, Any]],
    cpo_pr_by_snr: Dict[float, Dict[str, Any]],
    title_prefix: str = "2-CLASS BELLHOP HELD-OUT",
    ppo_overall: Dict[str, Any] = None,
) -> None:
    """Prints Precision, Recall, F1, Accuracy, and Average Precision (AP) for both classes across SNR levels."""
    has_cpo = bool(cpo_pr_by_snr)
    print("\n" + "=" * 124)
    print(f"{title_prefix} PRECISION-RECALL EVALUATION ACROSS SNR LEVELS (Surface & Underwater)")
    print("=" * 124)
    print(
        f"{'SNR (dB)':>8} | {'Policy':<8} | {'Acc':>6} | "
        f"{'Surf P/R/AP':>21} | {'UW P/R/AP':>21}"
    )
    print("-" * 124)
    for snr_db in sorted(ppo_pr_by_snr.keys()):
        pairs = [("PIML-PPO", ppo_pr_by_snr[snr_db])]
        if has_cpo and snr_db in cpo_pr_by_snr:
            pairs.append(("PIML-CPO", cpo_pr_by_snr[snr_db]))
        for label, d in pairs:
            bc = d.get("by_class", {})
            surf = bc.get(1, d)
            uw = bc.get(0, d)
            def _fmt(m: Dict[str, Any]) -> str:
                if m.get("n_pos", 1) == 0 or np.isnan(m.get("average_precision", 0.0)):
                    return "N/A (0 pos)"
                return f"{m['precision']:.3f}/{m['recall']:.3f}/{m['average_precision']:.4f}"
            print(f"{snr_db:>+8.1f} | {label:<8} | {d['accuracy']:5.1f}% | {_fmt(surf):>21} | {_fmt(uw):>21}")
        print("-" * 124)
    if ppo_overall is not None:
        bc = ppo_overall.get("by_class", {})
        surf = bc.get(1, ppo_overall)
        uw = bc.get(0, ppo_overall)
        s_str = f"{surf['precision']:.3f}/{surf['recall']:.3f}/{surf['average_precision']:.4f}"
        u_str = f"{uw['precision']:.3f}/{uw['recall']:.3f}/{uw['average_precision']:.4f}"
        print(f"{'ALL-SNR':>8} | {'PIML-PPO':<8} | {ppo_overall['accuracy']:5.1f}% | {s_str:>21} | {u_str:>21}")
        print("-" * 124)


def plot_precision_recall_vs_snr(
    ppo_pr_by_snr: Dict[float, Dict[str, Any]],
    cpo_pr_by_snr: Dict[float, Dict[str, Any]],
    out_fig_path: str = OUTPUT_PR_SNR_PLOT_PATH,
    title_prefix: str = "2-Class BELLHOP Acoustic Classification",
    ppo_overall: Dict[str, Any] = None,
) -> str:
    """
    Plots Precision-Recall curves across SNR levels AND Metrics vs. SNR (dB) on a single figure
    for PIML-PPO (and PIML-CPO if provided):
      - Row 0: Surface Vessel Precision-Recall curves by SNR
      - Row 1: Underwater Vessel Precision-Recall curves by SNR
      - Row 2: Precision, Recall, AP, and Accuracy vs. SNR (dB)
    """
    snr_levels = sorted(ppo_pr_by_snr.keys())
    cmap = plt.cm.viridis(np.linspace(0.08, 0.95, len(snr_levels)))
    has_cpo = bool(cpo_pr_by_snr)
    ncols = 2 if has_cpo else 1

    fig, axes = plt.subplots(3, ncols, figsize=(7.8 * ncols, 15.0), squeeze=False)
    rows = [
        (0, 1, "Surface Vessel"),
        (1, 0, "Underwater Vessel"),
    ]

    # Iso-F1 reference curves on PR panels
    f_recall = np.linspace(0.05, 1.0, 200)
    for r_idx, cls_idx, cls_label in rows:
        row_axes = axes[r_idx]
        for f1_val in (0.4, 0.6, 0.8):
            f_prec = (f1_val * f_recall) / (2.0 * f_recall - f1_val + 1e-12)
            valid = (f_prec >= 0.0) & (f_prec <= 1.0) & (2.0 * f_recall > f1_val)
            for ax in row_axes:
                ax.plot(f_recall[valid], f_prec[valid], color="gray", ls=":", lw=0.9, alpha=0.55)
                if np.any(valid):
                    idx_lbl = np.where(valid)[0][-1]
                    ax.text(0.98, min(0.98, f_prec[idx_lbl] + 0.015), f"F1={f1_val:.1f}",
                            fontsize=7.5, color="gray", ha="right", alpha=0.75)

        panel_specs = [(row_axes[0], f"PIML-PPO — {cls_label}", ppo_pr_by_snr)]
        if has_cpo:
            panel_specs.append((row_axes[1], f"PIML-CPO — {cls_label}", cpo_pr_by_snr))

        for ax, title, pr_dict in panel_specs:
            for color, snr_db in zip(cmap, snr_levels):
                res = pr_dict[snr_db].get("by_class", {}).get(cls_idx, pr_dict[snr_db])
                if res.get("n_pos", 1) == 0 or np.isnan(res.get("average_precision", 0.0)):
                    continue
                ax.plot(
                    res["recall_curve"],
                    res["precision_curve"],
                    color=color,
                    lw=2.1,
                    label=f"SNR={snr_db:+.1f} dB (AP={res['average_precision']:.3f}, F1={res['f1']:.2f})",
                )
            if ppo_overall is not None and pr_dict is ppo_pr_by_snr:
                ov = ppo_overall.get("by_class", {}).get(cls_idx, ppo_overall)
                ax.plot(
                    ov["recall_curve"],
                    ov["precision_curve"],
                    color="#111827",
                    ls="--",
                    lw=2.5,
                    label=f"ALL Combined (AP={ov['average_precision']:.3f}, F1={ov['f1']:.2f})",
                )
            ax.set_title(title, fontweight="bold", fontsize=11.0)
            ax.set_xlabel(f"Recall ({cls_label})", fontsize=10.0)
            ax.set_xlim(0.0, 1.02)
            ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.3)
            ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

        row_axes[0].set_ylabel(f"Precision ({cls_label})", fontsize=10.0)

    # Row 2: Precision, Recall, AP, and Accuracy vs. SNR (dB) on a single diagram per policy
    snr_panels = [(axes[2, 0], "PIML-PPO — Metrics vs. SNR (dB)", ppo_pr_by_snr)]
    if has_cpo:
        snr_panels.append((axes[2, 1], "PIML-CPO — Metrics vs. SNR (dB)", cpo_pr_by_snr))

    for ax, title, pr_dict in snr_panels:
        xs = np.array(snr_levels, dtype=np.float64)
        surf_p = [pr_dict[s].get("by_class", {}).get(1, pr_dict[s])["precision"] for s in snr_levels]
        surf_r = [pr_dict[s].get("by_class", {}).get(1, pr_dict[s])["recall"] for s in snr_levels]
        surf_ap = [pr_dict[s].get("by_class", {}).get(1, pr_dict[s])["average_precision"] for s in snr_levels]
        uw_p = [pr_dict[s].get("by_class", {}).get(0, pr_dict[s])["precision"] for s in snr_levels]
        uw_r = [pr_dict[s].get("by_class", {}).get(0, pr_dict[s])["recall"] for s in snr_levels]
        uw_ap = [pr_dict[s].get("by_class", {}).get(0, pr_dict[s])["average_precision"] for s in snr_levels]
        acc_n = [pr_dict[s]["accuracy"] / 100.0 for s in snr_levels]

        ax.plot(xs, surf_p, color="#2563eb", marker="o", ls="-", lw=2.0, label="Surf Precision")
        ax.plot(xs, surf_r, color="#2563eb", marker="s", ls="--", lw=2.0, label="Surf Recall")
        ax.plot(xs, surf_ap, color="#1d4ed8", marker="^", ls=":", lw=1.8, label="Surf AP")
        ax.plot(xs, uw_p, color="#ea580c", marker="o", ls="-", lw=2.0, label="UW Precision")
        ax.plot(xs, uw_r, color="#ea580c", marker="s", ls="--", lw=2.0, label="UW Recall")
        ax.plot(xs, uw_ap, color="#c2410c", marker="^", ls=":", lw=1.8, label="UW AP")
        ax.plot(xs, acc_n, color="#16a34a", marker="D", ls="-", lw=2.2, label="Overall Acc")

        ax.set_title(title, fontweight="bold", fontsize=11.0)
        ax.set_xlabel("SNR (dB)", fontsize=10.0)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.92)

    axes[2, 0].set_ylabel("Score (0.0 – 1.0)", fontsize=10.0)

    fig.suptitle(
        f"{title_prefix}: Precision-Recall Curves & Metrics by SNR Level",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_fig_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Precision-Recall vs. SNR Graph: {out_fig_path}")
    return out_fig_path


def plot_training_and_eval_results(
    ppo_hist: Dict[str, list],
    cpo_hist: Dict[str, list],
    ppo_test_eval: Dict[str, Dict[str, float]],
    cpo_test_eval: Dict[str, Dict[str, float]],
    cost_limit: float = 0.05,
    dataset_configs: List[Dict[str, Any]] = None,
    out_fig_path: str = OUTPUT_FAIRNESS_PLOT_PATH,
    train_dataset: List[Dict[str, Any]] = None,
    test_dataset: List[Dict[str, Any]] = None,
) -> str:
    """
    Renders and saves the 4-panel training and held-out test evaluation figure,
    plus the 2 diagnostic figures matching `comparison_minute_tib_histograms.png`
    and `comparison_minute_tib_change.png`.
    """
    if dataset_configs is None:
        dataset_configs = REAL_DATASET_CONFIGS

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    has_cpo = bool(cpo_hist and cpo_test_eval)
    axes[0, 0].plot(ppo_hist["reward"], label="PIML-PPO (TiB-Fairness Reward)", color="royalblue", lw=2)
    if has_cpo:
        axes[0, 0].plot(cpo_hist["reward"], label="PIML-CPO (TiB-Fairness Reward)", color="darkorange", lw=2)
    axes[0, 0].set_title(
        "Multiscale TiB & Jain's Fairness Reward ($R_t$) on Train Split", fontweight="bold"
    )
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Mean Step Reward ($R_{\\mathrm{Class}} + R_{\\mathrm{TiB\\_Fair}}$)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(ppo_hist["cost"], label="PIML-PPO Violations", color="royalblue", lw=2)
    if has_cpo:
        axes[0, 1].plot(cpo_hist["cost"], label="PIML-CPO Violations", color="darkorange", lw=2)
    axes[0, 1].axhline(cost_limit, color="crimson", linestyle="--", label=f"Hard Constraint Limit ($d={cost_limit}$)")
    axes[0, 1].set_title("Physical Constraint Violations ($C_t$) — TiB Scale Coherence", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Violation Frequency")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(ppo_hist["accuracy"], label="PIML-PPO (Train)", color="royalblue", lw=2)
    if has_cpo:
        axes[1, 0].plot(cpo_hist["accuracy"], label="PIML-CPO (Train)", color="darkorange", lw=2)
    axes[1, 0].set_title("2-Class Acoustic Training Accuracy (%)", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Classification Accuracy (%)")
    axes[1, 0].set_ylim(40, 105)
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    valid_ds = [c for c in dataset_configs if c["name"] in ppo_test_eval and (not has_cpo or c["name"] in cpo_test_eval)]
    ds_names = [c["name"] for c in valid_ds]
    x = np.arange(len(ds_names))
    width = 0.34 if has_cpo else 0.50
    ppo_te_accs = [ppo_test_eval[n]["accuracy"] for n in ds_names]
    bars1 = axes[1, 1].bar(
        x - width / 2 if has_cpo else x,
        ppo_te_accs,
        width,
        label="PIML-PPO Held-Out Test (%)",
        color="royalblue",
        alpha=0.85,
    )
    bars2 = []
    if has_cpo:
        cpo_te_accs = [cpo_test_eval[n]["accuracy"] for n in ds_names]
        bars2 = axes[1, 1].bar(x + width / 2, cpo_te_accs, width, label="PIML-CPO Held-Out Test (%)", color="darkorange", alpha=0.85)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([
        f"{n}\n(SNR={ppo_test_eval[n].get('snr_peak', 0.0):.1f} dB, J={ppo_test_eval[n]['minute_fair_tib']:.3f}, dTiB={ppo_test_eval[n]['minute_delta_tib']:+.2f})"
        for n in ds_names
    ])
    axes[1, 1].set_ylim(0, 115)
    axes[1, 1].set_ylabel("Held-Out Test Accuracy (%)")
    axes[1, 1].set_title("Held-Out 2-Class Test Accuracy & TiB Fairness", fontweight="bold")
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        axes[1, 1].annotate(
            f"{h:.1f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1, 1].legend(loc="lower right")
    axes[1, 1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_fig_path, dpi=300)
    if out_fig_path != OUTPUT_PLOT_PATH:
        plt.savefig(OUTPUT_PLOT_PATH, dpi=300)
    plt.close(fig)
    print(f"\n[Saved] DRL Multiscale TiB Fairness Train/Test Plot: {out_fig_path}")

    if train_dataset is not None and test_dataset is not None:
        plot_minute_tib_fairness_diagnostics(
            train_dataset + test_dataset,
            dataset_configs=dataset_configs,
            out_hist_path=OUTPUT_FAIRNESS_HIST_PATH,
            out_change_path=OUTPUT_FAIRNESS_CHANGE_PATH,
        )

    return out_fig_path


def plot_minute_tib_fairness_diagnostics(
    all_recordings: List[Dict[str, Any]],
    dataset_configs: List[Dict[str, Any]] = None,
    out_hist_path: str = OUTPUT_FAIRNESS_HIST_PATH,
    out_change_path: str = OUTPUT_FAIRNESS_CHANGE_PATH,
) -> None:
    r"""
    Renders the DRL pipeline's extracted per-minute Multiscale TiB & Scale-Uniformity
    Fairness distributions in the exact 3-panel and 4-panel formats of:
      - `comparison_minute_tib_histograms.png` (Mean TiB, Std TiB, Jain's Fairness Index)
      - `comparison_minute_tib_change.png` (\DeltaTiB = TiB(60s) - TiB(2s) KDE, Trajectory, 2s vs 60s Scatter, Summary Bar)
    """
    if dataset_configs is None:
        dataset_configs = REAL_DATASET_CONFIGS

    colors = {
        "HaifaBay": "#00b4d8",
        "Croatia": "#f77f00",
        "AUV": "#a855f7",
        "BELLHOP_Underwater": "#f77f00",
        "BELLHOP_Surface": "#00b4d8",
    }

    fig_h, axes_h = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for cfg in dataset_configs:
        ds_name = cfg["name"]
        c = colors.get(ds_name, "steelblue")
        recs = [r for r in all_recordings if r["metadata"]["dataset_name"] == ds_name]
        if not recs:
            continue
        means = np.array([r["metadata"]["minute_tib_stats"]["minute_mean_tib"] for r in recs])
        stds = np.array([r["metadata"]["minute_tib_stats"]["minute_std_tib"] for r in recs])
        fairs = np.array([r["metadata"]["minute_tib_stats"]["minute_fair_tib"] for r in recs])
        mean_snr = float(np.mean([r["metadata"].get("snr_band_db", r["metadata"].get("snr_peak", 10.0)) for r in recs]))

        axes_h[0].hist(
            means, bins=10, density=True, alpha=0.40, color=c, edgecolor=c, lw=1.2,
            label=f"{ds_name} (SNR={mean_snr:.1f} dB, $\\mu$: {np.mean(means):.2f}, $\\sigma$: {np.std(means):.2f})"
        )
        axes_h[0].axvline(np.mean(means), color=c, ls="--", lw=1.5)

        axes_h[1].hist(
            stds, bins=10, density=True, alpha=0.40, color=c, edgecolor=c, lw=1.2,
            label=f"{ds_name} ($\\mu$: {np.mean(stds):.3f}, $\\sigma$: {np.std(stds):.3f})"
        )
        axes_h[1].axvline(np.mean(stds), color=c, ls="--", lw=1.5)

        axes_h[2].hist(
            fairs, bins=10, density=True, alpha=0.40, color=c, edgecolor=c, lw=1.2,
            label=f"{ds_name} ($\\mu$: {np.mean(fairs):.3f}, $\\sigma$: {np.std(fairs):.3f})"
        )
        axes_h[2].axvline(np.mean(fairs), color=c, ls="--", lw=1.5)

    axes_h[0].set_title("Per-Minute Mean TiB Distribution (2s to 60s)", fontweight="bold")
    axes_h[0].set_xlabel("Mean TiB per Minute")
    axes_h[0].set_ylabel("Probability Density")
    axes_h[0].set_xlim(0.0, 1.05)
    axes_h[0].legend(fontsize=8.5)
    axes_h[0].grid(alpha=0.3)

    axes_h[1].set_title("Per-Minute TiB Std Distribution (Scale Dispersion)", fontweight="bold")
    axes_h[1].set_xlabel("Std TiB per Minute ($\\sigma_{\\mathrm{TiB}}$)")
    axes_h[1].set_ylabel("Probability Density")
    axes_h[1].legend(fontsize=8.5)
    axes_h[1].grid(alpha=0.3)

    axes_h[2].set_title("Per-Minute Jain's Fairness Index (Scale Uniformity)", fontweight="bold")
    axes_h[2].set_xlabel("Jain's Fairness Index per Minute ($\\mathcal{J}_{\\mathrm{TiB}}$)")
    axes_h[2].set_ylabel("Probability Density")
    axes_h[2].set_xlim(0.70, 1.02)
    axes_h[2].legend(fontsize=8.5)
    axes_h[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_hist_path, dpi=300)
    plt.close(fig_h)
    print(f"[Saved] DRL Per-Minute TiB Fairness Histograms: {out_hist_path}")

    fig_c, axes_c = plt.subplots(2, 2, figsize=(14.5, 8.8))
    axes_c[0, 0].axvline(0.0, color="gray", ls="--", lw=1.2, label="Zero Change ($\\Delta = 0$)")
    axes_c[0, 1].axhline(0.0, color="gray", ls="--", lw=1.2, label="Zero Drift ($\\Delta = 0$)")
    axes_c[1, 0].plot([0, 1], [0, 1], color="gray", ls="--", lw=1.2, label="Identity Line (No Drift)")
    axes_c[1, 1].axhline(0.0, color="gray", ls="--", lw=1.2)

    ds_names = [c["name"] for c in dataset_configs]
    for k, cfg in enumerate(dataset_configs):
        ds_name = cfg["name"]
        c = colors.get(ds_name, "steelblue")
        recs = [r for r in all_recordings if r["metadata"]["dataset_name"] == ds_name]
        if not recs:
            continue
        deltas = np.array([r["metadata"]["minute_tib_stats"]["delta_tib"] for r in recs])
        starts = np.array([r["metadata"]["minute_tib_stats"]["tib_2s"] for r in recs])
        ends = np.array([r["metadata"]["minute_tib_stats"]["tib_end"] for r in recs])
        t_idx = np.arange(1, len(deltas) + 1)

        m_d = float(np.mean(deltas))
        s_d = float(np.std(deltas))

        axes_c[0, 0].hist(
            deltas, bins=10, density=True, alpha=0.35, color=c, edgecolor=c, lw=1.4,
            label=f"{ds_name} ($\\mu$: {m_d:+.2f}, $\\sigma$: {s_d:.2f})"
        )
        axes_c[0, 0].axvline(m_d, color=c, ls=":", lw=1.5)

        axes_c[0, 1].plot(t_idx, deltas, ".-", color=c, lw=1.4, markersize=7, label=ds_name)
        axes_c[1, 0].scatter(starts, ends, s=42, color=c, alpha=0.70, label=f"{ds_name} (N={len(deltas)})")

        axes_c[1, 1].bar(k, m_d, width=0.52, color=c, edgecolor=c, alpha=0.75, label=ds_name)
        axes_c[1, 1].errorbar(k, m_d, yerr=s_d, color="black", lw=1.5, capsize=8)
        offset = (0.04 + s_d) if m_d >= 0 else -(0.06 + s_d)
        axes_c[1, 1].text(
            k, m_d + offset, f"{m_d:+.3f}\n$\\pm${s_d:.3f}",
            ha="center", va="bottom" if m_d >= 0 else "top", fontsize=8.5, fontweight="bold"
        )

    axes_c[0, 0].set_title("Distribution of Per-Minute $\\Delta\\mathrm{TiB}$ (60s - 2s)", fontweight="bold")
    axes_c[0, 0].set_xlabel("$\\Delta\\mathrm{TiB} = \\mathrm{TiB}(60\\mathrm{s}) - \\mathrm{TiB}(2\\mathrm{s})$")
    axes_c[0, 0].set_ylabel("Probability Density")
    axes_c[0, 0].legend(fontsize=8.5)
    axes_c[0, 0].grid(alpha=0.3)

    axes_c[0, 1].set_title("Per-Minute $\\Delta\\mathrm{TiB}$ Trajectory Across Episodes", fontweight="bold")
    axes_c[0, 1].set_xlabel("Episode Index (1-Minute Segments)")
    axes_c[0, 1].set_ylabel("$\\Delta\\mathrm{TiB}$ (Change in TiB)")
    axes_c[0, 1].legend(fontsize=8.5)
    axes_c[0, 1].grid(alpha=0.3)

    axes_c[1, 0].set_title("Start (2s) vs End (60s) TiB Scale Drift", fontweight="bold")
    axes_c[1, 0].set_xlabel("Start TiB (Window $W = 2$ s)")
    axes_c[1, 0].set_ylabel("End TiB (Window $W = 60$ s)")
    axes_c[1, 0].set_xlim(0.0, 1.05)
    axes_c[1, 0].set_ylim(0.0, 1.05)
    axes_c[1, 0].legend(fontsize=8.5)
    axes_c[1, 0].grid(alpha=0.3)

    axes_c[1, 1].set_title("Dataset Scale Stability Summary (Mean $\\Delta\\mathrm{TiB} \\pm$ SD)", fontweight="bold")
    axes_c[1, 1].set_xticks(range(len(ds_names)))
    axes_c[1, 1].set_xticklabels(ds_names)
    axes_c[1, 1].set_ylabel("Mean $\\Delta\\mathrm{TiB} \\pm$ SD")
    axes_c[1, 1].set_ylim(-0.85, 0.35)
    axes_c[1, 1].legend(fontsize=8.5)
    axes_c[1, 1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_change_path, dpi=300)
    plt.close(fig_c)


def plot_train_vs_val_accuracy(
    ppo_hist: Dict[str, Any],
    cpo_hist: Dict[str, Any],
    dataset_configs: List[Dict[str, Any]] = None,
    out_fig_path: str = "drl_train_vs_val_accuracy.png",
):
    """
    Plots Train vs. Validation accuracy over training iterations (epochs) for both PPO and CPO:
      - Left: Overall deterministic Train Accuracy vs. Validation Accuracy over epochs.
      - Right: Per-dataset Validation Accuracy over epochs.
    """
    if dataset_configs is None:
        dataset_configs = REAL_DATASET_CONFIGS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.suptitle(
        "Iterative Training vs. Validation Accuracy Over Epochs (PPO & CPO)",
        fontsize=13, fontweight="bold",
    )

    ep_p = np.arange(1, len(ppo_hist.get("train_overall_acc", [])) + 1)
    ep_c = np.arange(1, len(cpo_hist.get("train_overall_acc", [])) + 1)

    if len(ep_p) > 0:
        ax1.plot(ep_p, ppo_hist["train_overall_acc"], color="#38bdf8", ls="-", lw=2.0, label="PIML-PPO Train")
        if ppo_hist.get("val_overall_acc"):
            ax1.plot(ep_p, ppo_hist["val_overall_acc"], color="#38bdf8", ls="--", lw=2.0, label="PIML-PPO Validation")
    if len(ep_c) > 0:
        ax1.plot(ep_c, cpo_hist["train_overall_acc"], color="#4ade80", ls="-", lw=2.3, label="PIML-CPO Train")
        if cpo_hist.get("val_overall_acc"):
            ax1.plot(ep_c, cpo_hist["val_overall_acc"], color="#4ade80", ls="--", lw=2.3, label="PIML-CPO Validation")

    ax1.set_title("Overall Train vs. Validation Accuracy", fontweight="bold")
    ax1.set_xlabel("Iteration (Epoch)")
    ax1.set_ylabel("Classification Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=9)

    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]
    for idx, cfg in enumerate(dataset_configs):
        ds = cfg["name"]
        c = palette[idx % len(palette)]
        val_c = cpo_hist.get("test_ds_acc", {}).get(ds, [])
        val_p = ppo_hist.get("test_ds_acc", {}).get(ds, [])
        snr_seq = ppo_hist.get("test_ds_snr", {}).get(ds, []) or cpo_hist.get("test_ds_snr", {}).get(ds, [])
        snr_tag = f", SNR={snr_seq[-1]:.1f} dB" if snr_seq else ""
        if val_c:
            ax2.plot(np.arange(1, len(val_c) + 1), val_c, color=c, ls="-", lw=2.1, label=f"{ds}{snr_tag} (CPO Val)")
        if val_p:
            ax2.plot(np.arange(1, len(val_p) + 1), val_p, color=c, ls=":", lw=1.4, alpha=0.8, label=f"{ds}{snr_tag} (PPO Val)")

    ax2.set_title("Per-Dataset Validation Accuracy Over Epochs", fontweight="bold")
    ax2.set_xlabel("Iteration (Epoch)")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(out_fig_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Train vs. Validation Accuracy Graph: {out_fig_path}")

