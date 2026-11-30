"""
Neural network architecture (`PIMLActorCritic`), PPO / primal-dual Lagrangian CPO
training loop (`train_piml_agent`), and deterministic dataset evaluator (`evaluate_agent_by_dataset`).
"""

from typing import Dict, Any, Tuple, Callable, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from config import TrainConfig, CLASS_NAMES, NUM_CLASSES, NUM_REWARD_COMPONENTS, REWARD_WEIGHTS
from rl.env import AcousticPIMLEnv


class PIMLActorCritic(nn.Module):
    """
    Actor-Critic network with Multi-Head Vector Reward Critic & Cost Critic for 2-Class Physics-Informed RL:
    - Actor outputs mean action mu(s_t) of size action_dim (2: [logit_underwater, logit_surface])
    - Reward Critic estimates V_R(s_t) in R^{reward_dim} for [class, tib_fair]
    - Cost Critic estimates V_C(s_t) for CPO constraint enforcement
    """

    def __init__(self, state_dim: int = 7, action_dim: int = 2, hidden_dim: int = 64,
                 reward_dim: int = NUM_REWARD_COMPONENTS):
        super().__init__()
        self.reward_dim = reward_dim
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_mu = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.actor_mu.bias)
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim) - 0.35)

        self.reward_critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, reward_dim),
        )
        self.cost_critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_action_and_values(self, state: torch.Tensor, action: torch.Tensor = None,
                              deterministic: bool = False):
        features = self.shared(state)
        mu = self.actor_mu(features)
        std = torch.exp(self.actor_log_std)
        dist = Normal(mu, std)

        if action is None:
            action = mu if deterministic else dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        v_r = self.reward_critic(state)
        v_c = self.cost_critic(state).squeeze(-1)
        return action, log_prob, entropy, v_r, v_c

    def get_per_dim_log_probs(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Returns per-action-dimension log probabilities of shape (batch, action_dim)."""
        features = self.shared(state)
        mu = self.actor_mu(features)
        std = torch.exp(self.actor_log_std)
        return Normal(mu, std).log_prob(action)


def train_piml_agent(
    env: AcousticPIMLEnv,
    mode: str = "CPO",
    train_cfg: TrainConfig = None,
    eval_env: Optional[AcousticPIMLEnv] = None,
    epoch_callback: Optional[Callable[[int, str, Dict[str, Any]], None]] = None,
    init_model: Optional[PIMLActorCritic] = None,
    lr_override: Optional[float] = None,
    best_ckpt_path: Optional[str] = None,
) -> Tuple[PIMLActorCritic, Dict[str, list]]:
    """
    Trains the agent using either:
    - 'PPO': Fixed soft penalty weight on physical constraint violations.
    - 'CPO': Constrained Policy Optimization via primal-dual Lagrangian multiplier optimization.

    If `eval_env` or `epoch_callback` is provided, evaluates per-dataset verification metrics
    at the end of each epoch and streams live telemetry to `epoch_callback`.
    """
    if train_cfg is None:
        train_cfg = TrainConfig()

    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    reward_dim = int(getattr(train_cfg, "reward_dim", NUM_REWARD_COMPONENTS))
    reward_weights = getattr(train_cfg, "reward_weights", REWARD_WEIGHTS)
    w_cls, w_tib = [float(w) for w in reward_weights[:2]]

    if init_model is not None:
        model = init_model
    else:
        model = PIMLActorCritic(
            state_dim=train_cfg.state_dim,
            action_dim=train_cfg.action_dim,
            hidden_dim=train_cfg.hidden_dim,
            reward_dim=reward_dim,
        )
    lr = float(lr_override) if lr_override is not None else train_cfg.lr_actor_critic
    weight_decay = float(getattr(train_cfg, "weight_decay", 1e-3))
    aux_cls_coef = float(getattr(train_cfg, "aux_cls_coef", 0.25))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_acc = -1.0

    log_lambda = torch.tensor(-0.5, requires_grad=True)
    lambda_optimizer = optim.Adam([log_lambda], lr=train_cfg.lr_lambda)

    ds_names = [c["name"] for c in train_cfg.dataset_configs]
    history = {
        "reward": [],
        "cost": [],
        "accuracy": [],
        "train_overall_acc": [],
        "val_overall_acc": [],
        "lambda": [],
        "train_ds_acc": {n: [] for n in ds_names},
        "test_ds_acc": {n: [] for n in ds_names},
        "test_ds_cost": {n: [] for n in ds_names},
        "test_ds_reward": {n: [] for n in ds_names},
        "test_ds_bw_gate": {n: [] for n in ds_names},
        "test_ds_target_bw": {n: [] for n in ds_names},
        "test_ds_snr": {n: [] for n in ds_names},
    }

    for epoch_idx in range(train_cfg.epochs):
        states, actions, log_probs, rewards, costs, dones, accs, targets = [], [], [], [], [], [], [], []
        ds_rollout_accs: Dict[str, list] = {n: [] for n in ds_names}
        state, _ = env.reset()

        for _ in range(train_cfg.steps_per_epoch):
            s_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, _, _, _ = model.get_action_and_values(s_tensor)

            act_np = action.squeeze(0).numpy()
            next_state, reward, terminated, truncated, info = env.step(act_np)
            done = terminated or truncated

            states.append(state)
            actions.append(act_np)
            log_probs.append(log_prob.item())
            rewards.append(reward)
            costs.append(info["cost"])
            dones.append(done)
            accs.append(info["correct"])
            targets.append(info["target_class"])
            if info["dataset_name"] in ds_rollout_accs:
                ds_rollout_accs[info["dataset_name"]].append(info["correct"])

            state = next_state if not done else env.reset()[0]

        returns_r, returns_c = [], []
        r_acc = np.zeros(reward_dim, dtype=np.float32)
        c_acc = 0.0
        for r, c, d in zip(reversed(rewards), reversed(costs), reversed(dones)):
            if d:
                r_acc = np.zeros(reward_dim, dtype=np.float32)
                c_acc = 0.0
            r_acc = np.asarray(r, dtype=np.float32) + train_cfg.gamma * r_acc
            c_acc = c + train_cfg.gamma * c_acc
            returns_r.insert(0, r_acc)
            returns_c.insert(0, c_acc)

        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.FloatTensor(np.array(actions))
        old_log_probs_t = torch.FloatTensor(np.array(log_probs))
        returns_r_t = torch.FloatTensor(np.array(returns_r))
        returns_c_t = torch.FloatTensor(returns_c)
        targets_t = torch.LongTensor(targets)

        with torch.no_grad():
            _, _, _, v_r_old, v_c_old = model.get_action_and_values(states_t, actions_t)
            old_per_dim_lp_t = model.get_per_dim_log_probs(states_t, actions_t)

            # Independent per-component advantage normalization
            adv_r_vec = returns_r_t - v_r_old
            adv_r_vec = (adv_r_vec - adv_r_vec.mean(dim=0, keepdim=True)) / (adv_r_vec.std(dim=0, keepdim=True) + 1e-8)

            adv_cls = w_cls * adv_r_vec[:, 0] + w_tib * adv_r_vec[:, 1]

            adv_c = returns_c_t - v_c_old
            adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)

        avg_ep_cost = float(np.mean(costs))

        if mode.upper() == "CPO":
            lambda_loss = -log_lambda.exp() * (avg_ep_cost - train_cfg.cost_limit)
            lambda_optimizer.zero_grad()
            lambda_loss.backward()
            lambda_optimizer.step()
            with torch.no_grad():
                log_lambda.clamp_(-4.0, 3.0)
            lam = float(log_lambda.exp().item())
        else:
            lam = train_cfg.ppo_soft_lambda

        ce_loss_fn = nn.CrossEntropyLoss(weight=torch.ones(NUM_CLASSES, dtype=torch.float32))
        for _ in range(train_cfg.update_iters):
            act_pred, new_log_probs, entropy, v_r_pred, v_c_pred = model.get_action_and_values(states_t, actions_t)
            ratio_total = torch.exp(new_log_probs - old_log_probs_t)

            surr1_r = ratio_total * adv_cls
            surr2_r = torch.clamp(ratio_total, 1.0 - train_cfg.clip_eps, 1.0 + train_cfg.clip_eps) * adv_cls
            policy_reward_loss = -torch.min(surr1_r, surr2_r).mean()

            policy_cost_loss = (ratio_total * adv_c).mean()

            # Auxiliary physics-guided classification loss on the actor's action logits [:NUM_CLASSES]
            cls_logits_pred = model.actor_mu(model.shared(states_t))[:, :NUM_CLASSES]
            aux_cls_loss = ce_loss_fn(cls_logits_pred, targets_t)

            actor_loss = (policy_reward_loss + lam * policy_cost_loss) / (1.0 + lam) + aux_cls_coef * aux_cls_loss
            critic_loss = 0.5 * ((v_r_pred - returns_r_t) ** 2).mean() + 0.5 * ((v_c_pred - returns_c_t) ** 2).mean()
            total_loss = actor_loss + critic_loss - train_cfg.entropy_coef * entropy.mean()

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
            optimizer.step()

        history["reward"].append(float(np.mean(np.sum(np.asarray(rewards), axis=-1))))
        history["cost"].append(avg_ep_cost)
        history["accuracy"].append(float(np.mean(accs) * 100.0))
        history["lambda"].append(lam)

        eval_interval = getattr(train_cfg, "eval_interval", 1)
        should_eval = (eval_env is not None) and (
            (epoch_idx + 1) % eval_interval == 0
            or (epoch_idx + 1) == train_cfg.epochs
            or epoch_idx == 0
        )

        if should_eval:
            train_eval_epoch = evaluate_agent_by_dataset(env, model)
            test_eval_epoch = evaluate_agent_by_dataset(eval_env, model)
            val_acc_epoch = test_eval_epoch.get("_overall_acc", 0.0)
            history["train_overall_acc"].append(train_eval_epoch.get("_overall_acc", float(np.mean(accs) * 100.0)))
            history["val_overall_acc"].append(val_acc_epoch)
            if best_ckpt_path is not None and val_acc_epoch > best_val_acc:
                best_val_acc = val_acc_epoch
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
                        "best_val_acc": float(best_val_acc),
                    },
                    best_ckpt_path,
                )
            for n in ds_names:
                if n in train_eval_epoch:
                    history["train_ds_acc"][n].append(train_eval_epoch[n]["accuracy"])
                if n in test_eval_epoch:
                    history["test_ds_acc"][n].append(test_eval_epoch[n]["accuracy"])
                    history["test_ds_cost"][n].append(test_eval_epoch[n]["cost"])
                    history["test_ds_reward"][n].append(test_eval_epoch[n]["reward"])
                    history["test_ds_bw_gate"][n].append(test_eval_epoch[n]["bw_gate_hz"])
                    history["test_ds_target_bw"][n].append(test_eval_epoch[n]["target_bw_hz"])
                    history["test_ds_snr"][n].append(test_eval_epoch[n]["snr_peak"])
        elif eval_env is not None and len(history["test_ds_acc"][ds_names[0]]) > 0:
            # Propagate last evaluated value to maintain uniform array lengths for live plotting
            history["train_overall_acc"].append(history["train_overall_acc"][-1])
            history["val_overall_acc"].append(history["val_overall_acc"][-1])
            for n in ds_names:
                history["train_ds_acc"][n].append(history["train_ds_acc"][n][-1])
                history["test_ds_acc"][n].append(history["test_ds_acc"][n][-1])
                history["test_ds_cost"][n].append(history["test_ds_cost"][n][-1])
                history["test_ds_reward"][n].append(history["test_ds_reward"][n][-1])
                history["test_ds_bw_gate"][n].append(history["test_ds_bw_gate"][n][-1])
                history["test_ds_target_bw"][n].append(history["test_ds_target_bw"][n][-1])
                history["test_ds_snr"][n].append(history["test_ds_snr"][n][-1])
        else:
            history["train_overall_acc"].append(float(np.mean(accs) * 100.0))
            for n in ds_names:
                tr_acc_n = float(np.mean(ds_rollout_accs[n]) * 100.0) if ds_rollout_accs[n] else 0.0
                history["train_ds_acc"][n].append(tr_acc_n)

        if epoch_callback is not None:
            epoch_callback(epoch_idx + 1, mode.upper(), history)

    return model, history


def evaluate_agent_by_dataset(env: AcousticPIMLEnv, model: PIMLActorCritic) -> Dict[str, Dict[str, Any]]:
    """Evaluates a trained policy deterministically across every recording in `env`."""
    per_ds: Dict[str, Dict[str, list]] = {}
    class_correct: Dict[int, list] = {c: [] for c in range(NUM_CLASSES)}

    for rec_idx, rec in enumerate(env.dataset):
        ds_name = rec["metadata"]["dataset_name"]
        if ds_name not in per_ds:
            per_ds[ds_name] = {
                "correct": [],
                "cost": [],
                "reward": [],
                "bw_gate_hz": [],
                "target_bw_hz": [],
                "bw_fit_reward": [],
                "fairness_regime_reward": [],
                "minute_mean_tib": [],
                "minute_std_tib": [],
                "minute_fair_tib": [],
                "minute_delta_tib": [],
                "snr_peak": [],
                "pred_classes": [],
                "target_classes": [],
            }

        state, _ = env.reset(options={"rec_idx": rec_idx})
        done = False
        while not done:
            s_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _, _ = model.get_action_and_values(s_tensor, deterministic=True)
            act_np = action.squeeze(0).numpy()
            state, reward, terminated, truncated, info = env.step(act_np)
            done = terminated or truncated

            per_ds[ds_name]["correct"].append(info["correct"])
            per_ds[ds_name]["cost"].append(info["cost"])
            per_ds[ds_name]["reward"].append(info.get("reward_scalar", float(np.sum(reward))))
            per_ds[ds_name]["bw_gate_hz"].append(info["bw_action_hz"])
            per_ds[ds_name]["target_bw_hz"].append(info["target_bw_hz"])
            per_ds[ds_name]["bw_fit_reward"].append(info["bw_fit_reward"])
            per_ds[ds_name]["fairness_regime_reward"].append(info["fairness_regime_reward"])
            per_ds[ds_name]["minute_mean_tib"].append(info["minute_mean_tib"])
            per_ds[ds_name]["minute_std_tib"].append(info["minute_std_tib"])
            per_ds[ds_name]["minute_fair_tib"].append(info["minute_fair_tib"])
            per_ds[ds_name]["minute_delta_tib"].append(info["minute_delta_tib"])
            per_ds[ds_name]["snr_peak"].append(info.get("snr_band_db", info["snr_peak"]))
            per_ds[ds_name]["pred_classes"].append(info["pred_class"])
            per_ds[ds_name]["target_classes"].append(info["target_class"])
            class_correct[info["target_class"]].append(info["correct"])

    summary: Dict[str, Dict[str, Any]] = {}
    for ds_name, vals in per_ds.items():
        summary[ds_name] = {
            "accuracy": float(np.mean(vals["correct"]) * 100.0),
            "cost": float(np.mean(vals["cost"])),
            "reward": float(np.mean(vals["reward"])),
            "bw_gate_hz": float(np.mean(vals["bw_gate_hz"])),
            "target_bw_hz": float(np.mean(vals["target_bw_hz"])),
            "bw_fit_reward": float(np.mean(vals["bw_fit_reward"])),
            "fairness_regime_reward": float(np.mean(vals["fairness_regime_reward"])),
            "minute_mean_tib": float(np.mean(vals["minute_mean_tib"])),
            "minute_std_tib": float(np.mean(vals["minute_std_tib"])),
            "minute_fair_tib": float(np.mean(vals["minute_fair_tib"])),
            "minute_delta_tib": float(np.mean(vals["minute_delta_tib"])),
            "snr_peak": float(np.mean(vals["snr_peak"])),
        }

    # Also compute aggregate 2-class accuracies and overall accuracy across all steps
    all_correct = [c for vals in per_ds.values() for c in vals["correct"]]
    summary["_overall_acc"] = float(np.mean(all_correct) * 100.0) if all_correct else 0.0
    summary["_classes"] = {
        CLASS_NAMES[c]: float(np.mean(class_correct[c]) * 100.0) if len(class_correct[c]) > 0 else 0.0
        for c in range(NUM_CLASSES)
    }
    return summary


def compute_precision_recall_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes binary Precision-Recall curve and Average Precision (AP / AUC-PR)
    without external dependencies.
    Returns (precision, recall, average_precision).
    """
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    total_pos = int(np.sum(y_t == 1))
    if total_pos == 0 or len(y_t) == 0:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0

    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tp = np.cumsum(y_sorted == 1, dtype=np.float64)
    fp = np.cumsum(y_sorted == 0, dtype=np.float64)

    recall_pts = tp / float(total_pos)
    precision_pts = tp / np.maximum(tp + fp, 1.0)

    precision = np.concatenate([[1.0], precision_pts])
    recall = np.concatenate([[0.0], recall_pts])
    ap = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
    return precision, recall, ap


def evaluate_precision_recall_by_snr(
    test_datasets_by_snr: Dict[float, list],
    model: PIMLActorCritic,
    state_indices=None,
    reward_mode: str = "tib_fairness",
    pos_class: int = 1,
) -> Dict[float, Dict[str, Any]]:
    """
    Evaluates a trained 2-class policy across each SNR level in `test_datasets_by_snr`,
    computing Precision-Recall curves, Average Precision (AP), Precision, Recall, F1, and Accuracy.
    """
    results: Dict[float, Dict[str, Any]] = {}
    for snr_db in sorted(test_datasets_by_snr.keys()):
        ds = test_datasets_by_snr[snr_db]
        env = AcousticPIMLEnv(
            ds,
            balanced_sampling=False,
            reward_mode=reward_mode,
            state_indices=state_indices,
        )
        target_list = []
        pred_list = []
        probs_list = []

        for rec_idx in range(len(env.dataset)):
            state, _ = env.reset(options={"rec_idx": rec_idx})
            done = False
            while not done:
                s_tensor = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    action, _, _, _, _ = model.get_action_and_values(s_tensor, deterministic=True)
                act_np = action.squeeze(0).numpy()
                state, _, terminated, truncated, info = env.step(act_np)
                done = terminated or truncated

                target_list.append(int(info["target_class"]))
                pred_list.append(int(info["pred_class"]))
                probs_list.append(np.asarray(info["probs"], dtype=np.float64))

        targets_arr = np.asarray(target_list, dtype=np.int32)
        preds_arr = np.asarray(pred_list, dtype=np.int32)
        probs_mat = np.asarray(probs_list, dtype=np.float64)
        acc_val = float(np.mean(targets_arr == preds_arr) * 100.0) if len(targets_arr) > 0 else 0.0

        def _binary_metrics(c_idx: int) -> Dict[str, Any]:
            y_t = (targets_arr == c_idx).astype(np.int32)
            y_p = (preds_arr == c_idx).astype(np.int32)
            y_s = probs_mat[:, c_idx] if probs_mat.ndim == 2 and probs_mat.shape[1] > c_idx else np.zeros(len(y_t))
            tp = int(np.sum((y_t == 1) & (y_p == 1)))
            fp = int(np.sum((y_t == 0) & (y_p == 1)))
            fn = int(np.sum((y_t == 1) & (y_p == 0)))
            p_val = tp / max(1, tp + fp)
            r_val = tp / max(1, tp + fn)
            f1_val = (2.0 * p_val * r_val) / max(1e-12, p_val + r_val)
            p_curve, r_curve, ap_val = compute_precision_recall_curve(y_t, y_s)
            n_pos = int(np.sum(y_t == 1))
            return {
                "precision_curve": p_curve,
                "recall_curve": r_curve,
                "average_precision": ap_val if n_pos > 0 else float("nan"),
                "precision": float(p_val) if n_pos > 0 else float("nan"),
                "recall": float(r_val) if n_pos > 0 else float("nan"),
                "f1": float(f1_val) if n_pos > 0 else float("nan"),
                "n_pos": n_pos,
            }

        by_class = {c: _binary_metrics(c) for c in range(NUM_CLASSES)}
        primary = by_class[pos_class]
        results[float(snr_db)] = {
            **primary,
            "accuracy": acc_val,
            "n_samples": int(len(targets_arr)),
            "by_class": by_class,
        }
    return results


def group_real_dataset_by_snr_bins(
    real_dataset: list,
    bin_edges: tuple = (-5.0, 0.0, 5.0, 10.0),
) -> Dict[float, list]:
    """
    Groups real-world episodes into SNR buckets using each recording's local integrated
    `snr_band_db` (or `snr_peak` fallback) and keys each non-empty bucket by its mean SNR (dB).
    """
    buckets: Dict[int, list] = {i: [] for i in range(len(bin_edges) + 1)}
    for rec in real_dataset:
        snr_val = float(rec["metadata"].get("snr_band_db", rec["metadata"].get("snr_peak", 10.0)))
        b_idx = len(bin_edges)
        for i, edge in enumerate(bin_edges):
            if snr_val < edge:
                b_idx = i
                break
        buckets[b_idx].append(rec)

    grouped: Dict[float, list] = {}
    for recs in buckets.values():
        if not recs:
            continue
        mean_snr = round(float(np.mean([
            r["metadata"].get("snr_band_db", r["metadata"].get("snr_peak", 10.0)) for r in recs
        ])), 1)
        while mean_snr in grouped:
            mean_snr = round(mean_snr + 0.1, 1)
        grouped[mean_snr] = recs
    return dict(sorted(grouped.items()))

