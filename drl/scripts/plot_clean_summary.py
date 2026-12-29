"""
Generates a clean 2x2 summary comparison figure (`drl/output/drl_clean_summary_comparison.png`)
for the reduced core set (`Fixed`, `PPO-Lagrangian`, `Uncertainty`, plus `Physics Only` reference)
across `tanh` and `asymmetric_piecewise` directly from the observed metrics in
`drl/MULTIHEAD_WEIGHTING_MATH_AND_RESULTS.md` (no retraining required).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DRL_DIR = os.path.dirname(SCRIPT_DIR)
if DRL_DIR not in sys.path:
    sys.path.insert(0, DRL_DIR)

from config import OUTPUT_DIR  # noqa: E402


METHODS = ["Fixed", "PPO-Lagrangian", "Uncertainty", "Physics Only\n(footnote)"]
COLORS = ["#2563eb", "#ea580c", "#059669", "#6b7280"]

# Observed metrics from MULTIHEAD_WEIGHTING_MATH_AND_RESULTS.md (Sections 5.1 - 5.3)
TANH_METRICS = {
    "BH Test": [88.81, 88.63, 88.62, 88.79],
    "Real Test (40%)": [91.64, 92.61, 92.59, 91.83],
    "HearMyShip (Surf)": [78.2, 82.7, 82.4, 79.1],
    "AUV (UW)": [91.9, 91.3, 91.5, 91.8],
}

ASYM_METRICS = {
    "BH Test": [88.96, 86.91, 86.92, 88.84],
    "Real Test (40%)": [92.29, 92.51, 92.73, 92.75],
    "HearMyShip (Surf)": [83.8, 86.8, 86.8, 86.5],
    "AUV (UW)": [89.5, 87.8, 88.5, 88.8],
}

REAL_NAP = {
    "tanh": [0.8875, 0.8855, 0.8855, 0.8872],
    "asym": [0.8855, 0.8871, 0.8926, 0.8830],
}

REAL_F1 = {
    "tanh": [0.945, 0.951, 0.951, 0.946],
    "asym": [0.948, 0.949, 0.951, 0.951],
}

SNR_LEVELS = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
BELLHOP_NAP_BY_SNR = {
    "Fixed": [0.9836, 0.8739, 0.9434, 0.9831, 1.0000, 0.9990],
    "PPO-Lagrangian": [0.9824, 0.8547, 0.9404, 0.9828, 1.0000, 0.9990],
    "Uncertainty": [0.9824, 0.8553, 0.9405, 0.9827, 1.0000, 0.9989],
    "Physics Only (footnote)": [0.9834, 0.8714, 0.9428, 0.9830, 1.0000, 0.9989],
}


def _plot_grouped_bars(ax, metrics_dict, title: str) -> None:
    x = np.arange(len(METHODS))
    w = 0.19
    bar_colors = ["#60a5fa", "#f59e0b", "#2563eb", "#16a34a"]
    all_vals = []
    for i, (label, vals) in enumerate(metrics_dict.items()):
        all_vals.extend(vals)
        offset = (i - 1.5) * w
        ax.bar(x + offset, vals, width=w, color=bar_colors[i], label=label)
    y_min = max(0.0, float(np.floor(min(all_vals) / 5.0) * 5.0 - 10.0))
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, fontsize=9.0)
    ax.set_ylim(y_min, 106.0)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.2))

    # (0, 0) Tanh weighting comparison
    _plot_grouped_bars(axes[0, 0], TANH_METRICS, "Core Weighting Methods (tanh Activation)")

    # (0, 1) Asymmetric Piecewise weighting comparison
    _plot_grouped_bars(axes[0, 1], ASYM_METRICS, "Core Weighting Methods (Asymmetric Piecewise)")

    # (0, 2) Real Held-Out Precision-Recall nAP & F1 Comparison
    ax02 = axes[0, 2]
    x = np.arange(len(METHODS))
    w = 0.19
    ax02.bar(x - 1.5 * w, REAL_NAP["tanh"], width=w, color="#93c5fd", label="Real nAP (tanh)")
    ax02.bar(x - 0.5 * w, REAL_NAP["asym"], width=w, color="#2563eb", label="Real nAP (asym)")
    ax02.bar(x + 0.5 * w, REAL_F1["tanh"], width=w, color="#6ee7b7", label="Real F1 (tanh)")
    ax02.bar(x + 1.5 * w, REAL_F1["asym"], width=w, color="#059669", label="Real F1 (asym)")
    ax02.set_xticks(x)
    ax02.set_xticklabels(METHODS, fontsize=9.0)
    ax02.set_ylim(0.84, 0.99)
    ax02.set_ylabel("Score")
    ax02.set_title("Real Held-Out Precision-Recall (nAP & F1)", fontweight="bold")
    ax02.grid(axis="y", alpha=0.3)
    ax02.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    # (1, 0) BELLHOP SNR-Stratified nAP
    ax10 = axes[1, 0]
    styles = ["o-", "s-", "^-", "d--"]
    for (name, vals), col, st in zip(BELLHOP_NAP_BY_SNR.items(), COLORS, styles):
        ax10.plot(SNR_LEVELS, vals, st, color=col, lw=2.0, markersize=5.5, label=name)
    ax10.set_title("BELLHOP Multi-SNR nAP (tanh)", fontweight="bold")
    ax10.set_xlabel("SNR (dB)")
    ax10.set_ylabel("Class-Normalized AP (50/50 Prior)")
    ax10.set_ylim(0.83, 1.015)
    ax10.set_xticks(SNR_LEVELS)
    ax10.grid(alpha=0.3)
    ax10.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # (1, 1) Tanh vs Asymmetric Piecewise across core methods (Real Test & HMS)
    ax11 = axes[1, 1]
    ax11.bar(x - 1.5 * w, TANH_METRICS["Real Test (40%)"], width=w, color="#93c5fd", label="Real Test (tanh)")
    ax11.bar(x - 0.5 * w, ASYM_METRICS["Real Test (40%)"], width=w, color="#2563eb", label="Real Test (asym)")
    ax11.bar(x + 0.5 * w, TANH_METRICS["HearMyShip (Surf)"], width=w, color="#fdba74", label="HMS Surf (tanh)")
    ax11.bar(x + 1.5 * w, ASYM_METRICS["HearMyShip (Surf)"], width=w, color="#ea580c", label="HMS Surf (asym)")
    all_v = (
        TANH_METRICS["Real Test (40%)"]
        + ASYM_METRICS["Real Test (40%)"]
        + TANH_METRICS["HearMyShip (Surf)"]
        + ASYM_METRICS["HearMyShip (Surf)"]
    )
    y_min = max(0.0, float(np.floor(min(all_v) / 5.0) * 5.0 - 10.0))
    ax11.set_xticks(x)
    ax11.set_xticklabels(METHODS, fontsize=9.0)
    ax11.set_ylim(y_min, 104.0)
    ax11.set_ylabel("Accuracy (%)")
    ax11.set_title("Activation Effect: tanh vs. Asymmetric Piecewise", fontweight="bold")
    ax11.grid(axis="y", alpha=0.3)
    ax11.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    # (1, 2) Overall Real Held-Out Test vs BH Test Summary (tanh vs asym)
    ax12 = axes[1, 2]
    ax12.bar(x - 1.5 * w, TANH_METRICS["BH Test"], width=w, color="#cbd5e1", label="BH Test (tanh)")
    ax12.bar(x - 0.5 * w, ASYM_METRICS["BH Test"], width=w, color="#64748b", label="BH Test (asym)")
    ax12.bar(x + 0.5 * w, TANH_METRICS["Real Test (40%)"], width=w, color="#93c5fd", label="Real Test (tanh)")
    ax12.bar(x + 1.5 * w, ASYM_METRICS["Real Test (40%)"], width=w, color="#2563eb", label="Real Test (asym)")
    ax12.set_xticks(x)
    ax12.set_xticklabels(METHODS, fontsize=9.0)
    ax12.set_ylim(82.0, 96.5)
    ax12.set_ylabel("Accuracy (%)")
    ax12.set_title("Sim-to-Real Gap: BELLHOP vs. Real Held-Out", fontweight="bold")
    ax12.grid(axis="y", alpha=0.3)
    ax12.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Streamlined Multi-Head PPO Summary (Core Methods + Physics-Only Reference)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(OUTPUT_DIR, "drl_clean_summary_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] Clean Summary Comparison -> {out_path}")


if __name__ == "__main__":
    main()
