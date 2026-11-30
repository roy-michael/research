"""
Visualization & reporting package (`drl.visualization`):
  - `live_dashboard`: Real-time 6-panel Matplotlib dashboard (`LiveTrainingDashboard`) streaming
    epoch-by-epoch training and held-out verification across `HaifaBay`, `Croatia`, and `AUV`.
  - `reporting`: Console statistical tables and publication-grade figures (`print_feature_summary`,
    `print_evaluation_summary`, `plot_training_and_eval_results`, `plot_minute_tib_fairness_diagnostics`).
"""

from visualization.live_dashboard import LiveTrainingDashboard
from visualization.reporting import (
    print_feature_summary,
    print_evaluation_summary,
    print_snr_pr_summary,
    print_detailed_training_and_action_stats,
    plot_training_and_eval_results,
    plot_minute_tib_fairness_diagnostics,
    plot_precision_recall_vs_snr,
    plot_train_vs_val_accuracy,
    plot_reward_components_analysis,
    plot_action_results_and_effect,
)

__all__ = [
    "LiveTrainingDashboard",
    "print_feature_summary",
    "print_evaluation_summary",
    "print_snr_pr_summary",
    "print_detailed_training_and_action_stats",
    "plot_training_and_eval_results",
    "plot_minute_tib_fairness_diagnostics",
    "plot_precision_recall_vs_snr",
    "plot_train_vs_val_accuracy",
    "plot_reward_components_analysis",
    "plot_action_results_and_effect",
]

