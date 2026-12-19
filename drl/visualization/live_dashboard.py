"""
Live interactive & streaming Matplotlib dashboard (`drl.visualization.live_dashboard`) for real-time
monitoring of the 2-Class Physics-Informed PPO training, validation, and held-out verification process.
"""

from typing import Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import BELLHOP_DATASET_CONFIGS, OUTPUT_LIVE_DASHBOARD_PATH, CLASS_NAMES

THEME = {
    "bg_fig": "#0b0f17",
    "bg_panel": "#131b2e",
    "border": "#263554",
    "text_primary": "#e2e8f0",
    "text_muted": "#94a3b8",
    "ppo": "#38bdf8",
    "val": "#10b981",
    "margin": "#a855f7",
    "entropy": "#fb7185",
    "HaifaBay": "#00b4d8",
    "Croatia": "#f77f00",
    "AUV": "#a855f7",
    "BELLHOP_Underwater": "#f77f00",
    "BELLHOP_Surface": "#00b4d8",
    "ScooterClean": "#22c55e",
    "EilatScooter": "#14b8a6",
    "HearMyShip": "#ec4899",
    "target": "#38e08c",
}


class LiveTrainingDashboard:
    """
    Real-time 6-panel (2x3) Matplotlib dashboard for 2-Class Physics-Informed PPO:
      - Panel 1 (Top-Left):    Training Total Reward & Key Component Trajectories
      - Panel 2 (Top-Mid):     Action Confidence (P(True), Logit Margin) & Policy Entropy
      - Panel 3 (Top-Right):   Per-Dataset Training Accuracy Curves
      - Panel 4 (Bot-Left):    Per-Dataset Held-Out Validation Accuracy Curves
      - Panel 5 (Bot-Mid):     Overall Train vs. Validation Accuracy & Coherence Violation Rate
      - Panel 6 (Bot-Right):   Held-Out Verification Summary Bar Chart (PPO)
    """

    def __init__(
        self,
        epochs: int = 45,
        cost_limit: float = 0.05,
        dataset_configs: List[Dict[str, Any]] = None,
        out_path: str = OUTPUT_LIVE_DASHBOARD_PATH,
        enable_gui: bool = True,
    ):
        self.epochs = epochs
        self.cost_limit = cost_limit
        self.dataset_configs = dataset_configs or BELLHOP_DATASET_CONFIGS
        self.ds_names = [c["name"] for c in self.dataset_configs]
        self.out_path = out_path
        self.enable_gui = enable_gui

        self.ppo_hist: Dict[str, Any] = None

        if self.enable_gui:
            try:
                plt.ion()
            except Exception:
                self.enable_gui = False

        self.fig = plt.figure(
            "DRL Live Training & Held-Out Verification Dashboard (2-Class: Surface vs. Underwater)",
            figsize=(17.5, 9.8),
            facecolor=THEME["bg_fig"],
        )
        gs = GridSpec(
            2, 3, figure=self.fig,
            left=0.055, right=0.98, top=0.89, bottom=0.08,
            hspace=0.34, wspace=0.24,
        )

        self.title_text = self.fig.text(
            0.055, 0.955,
            "LIVE DRL TRAINING & VERIFICATION DASHBOARD  •  2-CLASS PHYSICS-INFORMED PPO (SURFACE vs. UNDERWATER)",
            fontsize=12.0, fontweight="bold", color=THEME["text_primary"],
        )
        self.status_text = self.fig.text(
            0.055, 0.925,
            "Status: Initializing Train & Held-Out Verification Datasets...",
            fontsize=10.0, fontweight="bold", color=THEME["ppo"],
        )

        self.ax_reward = self.fig.add_subplot(gs[0, 0])
        self.ax_conf = self.fig.add_subplot(gs[0, 1])
        self.ax_tr_ds = self.fig.add_subplot(gs[0, 2])
        self.ax_te_ds = self.fig.add_subplot(gs[1, 0])
        self.ax_gen = self.fig.add_subplot(gs[1, 1])
        self.ax_bars = self.fig.add_subplot(gs[1, 2])

        self._init_axes()
        self._flush_canvas()

    def _style_ax(self, ax, title: str, xlabel: str, ylabel: str):
        ax.set_facecolor(THEME["bg_panel"])
        for spine in ax.spines.values():
            spine.set_color(THEME["border"])
        ax.set_title(title, fontsize=10.0, fontweight="bold", color=THEME["text_primary"], pad=8)
        ax.set_xlabel(xlabel, fontsize=9.0, color=THEME["text_muted"])
        ax.set_ylabel(ylabel, fontsize=9.0, color=THEME["text_muted"])
        ax.tick_params(colors=THEME["text_muted"], labelsize=8.5)
        ax.grid(True, color="#1e293b", linestyle="--", alpha=0.65)

    def _init_axes(self):
        # 1. Total Reward & Key Components
        self._style_ax(self.ax_reward, "1. Training Vector Reward & Key Components", "Epoch", "Mean Step Reward")
        self.ax_reward.set_xlim(1, self.epochs)
        self.ax_reward.set_ylim(-1.0, 3.0)
        (self.line_r_total,) = self.ax_reward.plot([], [], color=THEME["ppo"], lw=2.3, label="Total Reward")
        (self.line_r_cls,) = self.ax_reward.plot([], [], color="#f59e0b", lw=1.7, ls="--", label="Class Reward")
        (self.line_r_bw,) = self.ax_reward.plot([], [], color="#22c55e", lw=1.6, ls=":", label="BW Regime")
        self.ax_reward.legend(loc="lower right", facecolor=THEME["bg_fig"], edgecolor=THEME["border"], labelcolor=THEME["text_primary"], fontsize=8.0)

        # 2. Action Confidence & Entropy
        self._style_ax(self.ax_conf, "2. Action Confidence & Policy Entropy", "Epoch", "P(True Class) / Margin")
        self.ax_conf.set_xlim(1, self.epochs)
        self.ax_conf.set_ylim(0.0, 3.0)
        (self.line_p_tr,) = self.ax_conf.plot([], [], color=THEME["ppo"], lw=2.0, label="Train P(True)")
        (self.line_p_va,) = self.ax_conf.plot([], [], color=THEME["val"], lw=2.0, ls="--", label="Val P(True)")
        (self.line_margin,) = self.ax_conf.plot([], [], color=THEME["margin"], lw=1.8, label="Action Margin")
        (self.line_ent,) = self.ax_conf.plot([], [], color=THEME["entropy"], lw=1.6, ls=":", label="Policy Entropy")
        self.ax_conf.legend(loc="upper right", ncol=2, facecolor=THEME["bg_fig"], edgecolor=THEME["border"], labelcolor=THEME["text_primary"], fontsize=7.8)

        # 3. Per-Dataset Training Accuracy
        self._style_ax(self.ax_tr_ds, "3. Per-Dataset Training Accuracy (%)", "Epoch", "Train Accuracy (%)")
        self.ax_tr_ds.set_xlim(1, self.epochs)
        self.ax_tr_ds.set_ylim(25, 105)
        self.lines_tr_ppo = {}
        for ds in self.ds_names:
            c = THEME.get(ds, "#38bdf8")
            (l_ppo,) = self.ax_tr_ds.plot([], [], color=c, ls="-", lw=2.1, label=ds)
            self.lines_tr_ppo[ds] = l_ppo
        self.ax_tr_ds.legend(loc="lower right", facecolor=THEME["bg_fig"], edgecolor=THEME["border"], labelcolor=THEME["text_primary"], fontsize=8.0)

        # 4. Per-Dataset Held-Out Validation Accuracy
        self._style_ax(self.ax_te_ds, "4. Per-Dataset Validation Accuracy (%)", "Epoch", "Validation Accuracy (%)")
        self.ax_te_ds.set_xlim(1, self.epochs)
        self.ax_te_ds.set_ylim(25, 105)
        self.lines_te_ppo = {}
        for ds in self.ds_names:
            c = THEME.get(ds, "#38bdf8")
            (l_ppo,) = self.ax_te_ds.plot([], [], color=c, ls="-", lw=2.2, label=ds)
            self.lines_te_ppo[ds] = l_ppo
        self.ax_te_ds.legend(loc="lower right", facecolor=THEME["bg_fig"], edgecolor=THEME["border"], labelcolor=THEME["text_primary"], fontsize=8.0)

        # 5. Overall Train vs. Validation Accuracy & Coherence Violation Rate
        self._style_ax(self.ax_gen, "5. Overall Train vs. Val Accuracy & Violation Rate", "Epoch", "Accuracy (%)")
        self.ax_gen.set_xlim(1, self.epochs)
        self.ax_gen.set_ylim(25, 105)
        (self.line_acc_tr,) = self.ax_gen.plot([], [], color=THEME["ppo"], lw=2.2, label="Train Overall (%)")
        (self.line_acc_va,) = self.ax_gen.plot([], [], color=THEME["val"], lw=2.2, ls="--", label="Val Overall (%)")
        (self.line_cost_pct,) = self.ax_gen.plot([], [], color=THEME["entropy"], lw=1.6, ls=":", label="Violation Rate (%)")
        self.ax_gen.legend(loc="center right", facecolor=THEME["bg_fig"], edgecolor=THEME["border"], labelcolor=THEME["text_primary"], fontsize=8.0)

        # 6. Held-Out Verification Summary Bar Chart
        self._style_ax(self.ax_bars, "6. Held-Out Verification Summary (PIML-PPO)", "Dataset", "Verification Accuracy (%)")
        self.x_bars = np.arange(len(self.ds_names))
        self.bar_width = 0.52
        bar_colors = [THEME.get(ds, THEME["ppo"]) for ds in self.ds_names]
        self.bars_ppo = self.ax_bars.bar(
            self.x_bars, [0.0] * len(self.ds_names),
            self.bar_width, color=bar_colors, alpha=0.88,
        )
        self.ax_bars.set_xticks(self.x_bars)
        self.ax_bars.set_xticklabels([
            f"{c['name']}\n({CLASS_NAMES[c['default_class']] if 'default_class' in c else 'Vessel'})"
            for c in self.dataset_configs
        ])
        self.ax_bars.set_ylim(0, 118)
        self.bar_texts_ppo = [
            self.ax_bars.text(
                b.get_x() + b.get_width() / 2, 2.0, "0.0%",
                ha="center", va="bottom", color=THEME["text_primary"], fontsize=9.0, fontweight="bold",
            )
            for b in self.bars_ppo
        ]

    def _flush_canvas(self):
        try:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            if self.enable_gui:
                plt.pause(0.01)
        except Exception:
            pass

    def on_epoch_end(self, epoch: int, mode: str, history: Dict[str, Any]):
        """Callback invoked at the end of every PPO training epoch."""
        self.ppo_hist = history
        ep_p = np.arange(1, len(history["reward"]) + 1)

        self.line_r_total.set_data(ep_p, history["reward"])
        rc = history.get("reward_components", {})
        if rc.get("class"):
            self.line_r_cls.set_data(np.arange(1, len(rc["class"]) + 1), rc["class"])
        if rc.get("bw_regime"):
            self.line_r_bw.set_data(np.arange(1, len(rc["bw_regime"]) + 1), rc["bw_regime"])

        if history.get("p_target_mean"):
            self.line_p_tr.set_data(ep_p, history["p_target_mean"])
        if history.get("val_p_target_mean"):
            self.line_p_va.set_data(np.arange(1, len(history["val_p_target_mean"]) + 1), history["val_p_target_mean"])
        if history.get("action_margin"):
            self.line_margin.set_data(ep_p, history["action_margin"])
        if history.get("entropy"):
            self.line_ent.set_data(ep_p, history["entropy"])

        if history.get("train_overall_acc"):
            self.line_acc_tr.set_data(np.arange(1, len(history["train_overall_acc"]) + 1), history["train_overall_acc"])
        if history.get("val_overall_acc"):
            self.line_acc_va.set_data(np.arange(1, len(history["val_overall_acc"]) + 1), history["val_overall_acc"])
        self.line_cost_pct.set_data(ep_p, [c * 100.0 for c in history["cost"]])

        for i, ds in enumerate(self.ds_names):
            tr_seq = history["train_ds_acc"].get(ds, [])
            te_seq = history["test_ds_acc"].get(ds, [])
            if tr_seq:
                self.lines_tr_ppo[ds].set_data(np.arange(1, len(tr_seq) + 1), tr_seq)
            if te_seq:
                self.lines_te_ppo[ds].set_data(np.arange(1, len(te_seq) + 1), te_seq)
                val_p = te_seq[-1]
                self.bars_ppo[i].set_height(val_p)
                self.bar_texts_ppo[i].set_position((self.bars_ppo[i].get_x() + self.bars_ppo[i].get_width() / 2, val_p + 1.5))
                self.bar_texts_ppo[i].set_text(f"{val_p:.1f}%")

        ds_te_str = "  |  ".join([
            f"{ds} Test: {history['test_ds_acc'][ds][-1]:.1f}%"
            for ds in self.ds_names if history["test_ds_acc"].get(ds)
        ])
        self.status_text.set_color(THEME["ppo"])
        self.status_text.set_text(
            f"[PPO Epoch {epoch:02d}/{self.epochs:02d}]  "
            f"Train R={history['reward'][-1]:+.2f}  •  Cost C={history['cost'][-1]:.3f}  •  "
            f"Train Acc={history['accuracy'][-1]:.1f}%   ||   {ds_te_str}"
        )

        if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
            print(
                f"    [PPO Ep {epoch:02d}/{self.epochs:02d}] "
                f"R={history['reward'][-1]:+.3f} | Cost={history['cost'][-1]:.3f} | "
                f"TrainAcc={history['accuracy'][-1]:5.1f}% || {ds_te_str}"
            )

        self._flush_canvas()
        if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
            self.fig.savefig(self.out_path, dpi=220, facecolor=THEME["bg_fig"])

    def finalize(self, block: bool = False):
        """Saves the final high-resolution dashboard figure and optionally blocks the GUI window."""
        self.status_text.set_color(THEME["target"])
        self.status_text.set_text(self.status_text.get_text() + "   [COMPLETED]")
        self.fig.savefig(self.out_path, dpi=300, facecolor=THEME["bg_fig"])
        print(f"[Saved] Live Training & Verification Dashboard: {self.out_path}")
        if self.enable_gui and block:
            plt.ioff()
            plt.show()
        else:
            plt.close(self.fig)
