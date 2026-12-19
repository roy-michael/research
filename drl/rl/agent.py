"""
Neural network architecture (`PIMLActorCritic`), PPO training loop (`train_piml_agent`),
and deterministic dataset/SNR evaluators (`evaluate_agent_by_dataset`,
`evaluate_precision_recall_by_snr`, `evaluate_precision_recall_on_dataset`).
"""

from typing import Dict, Any, Tuple, Callable, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from config import (
    TrainConfig,
    CLASS_NAMES,
    NUM_CLASSES,
    NUM_REWARD_COMPONENTS,
    REWARD_COMPONENT_NAMES,
    REWARD_WEIGHTS,
)
from rl.env import AcousticPIMLEnv
from rl.types import (
    RolloutBatch,
    TrainingHistory,
    DatasetEvalStats,
    BinaryPRStats,
    SNREvalStats,
)


class PIMLActorCritic(nn.Module):
    """
    Actor-Critic network with Multi-Head Vector Reward Critic for 2-Class Physics-Informed PPO:
    - Actor outputs unbounded class logits of size action_dim (2: [Underwater, Surface])
      parameterizing a Categorical policy (no logit range clipping required)
    - Reward Critic estimates V_R(s_t) in R^{reward_dim} across all 8 reward heads:
      [class, mean_tib, std_tib, jain_tib, delta_tib, bw_regime, pll_coherence, spectral_tilt]
    """

    def __init__(self, state_dim: int = 7, action_dim: int = 2, hidden_dim: int = 64,
                 reward_dim: int = NUM_REWARD_COMPONENTS, pareto_dim: int = 0):
        super().__init__()
        self.reward_dim = reward_dim
        self.pareto_dim = int(pareto_dim)
        self.phys_dim = state_dim - self.pareto_dim

        if self.pareto_dim > 0:
            # FiLM conditioning: w modulates hidden activations h' = gamma(w) * h + beta(w)
            self.actor_fc1 = nn.Linear(self.phys_dim, hidden_dim)
            self.actor_fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.film_gamma1 = nn.Linear(self.pareto_dim, hidden_dim)
            self.film_beta1 = nn.Linear(self.pareto_dim, hidden_dim)
            self.film_gamma2 = nn.Linear(self.pareto_dim, hidden_dim)
            self.film_beta2 = nn.Linear(self.pareto_dim, hidden_dim)
            nn.init.normal_(self.film_gamma1.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.film_gamma2.weight, mean=0.0, std=0.01)
            nn.init.ones_(self.film_gamma1.bias)
            nn.init.ones_(self.film_gamma2.bias)
            nn.init.normal_(self.film_beta1.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.film_beta2.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.film_beta1.bias)
            nn.init.zeros_(self.film_beta2.bias)
        else:
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
        self.actor_logits = nn.Linear(hidden_dim, action_dim)
        nn.init.zeros_(self.actor_logits.bias)

        self.reward_critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, reward_dim),
        )

    def get_logits(self, state: torch.Tensor) -> torch.Tensor:
        if self.pareto_dim > 0:
            s_phys = state[..., :self.phys_dim]
            w_cond = state[..., self.phys_dim:] / 10.0
            h1 = torch.tanh(self.film_gamma1(w_cond) * self.actor_fc1(s_phys) + self.film_beta1(w_cond))
            h2 = torch.tanh(self.film_gamma2(w_cond) * self.actor_fc2(h1) + self.film_beta2(w_cond))
            return self.actor_logits(h2)
        return self.actor_logits(self.shared(state))

    def get_action_and_values(self, state: torch.Tensor, action: torch.Tensor = None,
                              deterministic: bool = False):
        logits = self.get_logits(state)
        dist = Categorical(logits=logits)

        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        else:
            action = action.long()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        v_r = self.reward_critic(state)
        return action, log_prob, entropy, v_r


def _collect_rollout(
    env: AcousticPIMLEnv,
    model: PIMLActorCritic,
    steps_per_epoch: int,
    ds_names: list,
) -> RolloutBatch:
    """Collects `steps_per_epoch` transitions from `env` into a functional `RolloutBatch`."""
    batch = RolloutBatch(ds_rollout_accs={n: [] for n in ds_names})
    state, _ = env.reset()

    for _ in range(steps_per_epoch):
        s_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, entropy, _ = model.get_action_and_values(s_tensor)
            logits_t = model.get_logits(s_tensor)
            probs_np = torch.softmax(logits_t, dim=-1).squeeze(0).numpy()
            logits_np = logits_t.squeeze(0).numpy()

        act_int = int(action.item())
        next_state, reward, terminated, truncated, info = env.step(act_int)
        done = terminated or truncated

        margin = float(abs(logits_np[1] - logits_np[0])) if len(logits_np) >= 2 else 0.0
        p_target = float(probs_np[info["target_class"]])

        batch.states.append(state)
        batch.actions.append(act_int)
        batch.log_probs.append(log_prob.item())
        batch.entropies.append(float(entropy.item()))
        batch.rewards.append(reward)
        batch.costs.append(info["cost"])
        batch.dones.append(done)
        batch.accs.append(info["correct"])
        batch.targets.append(info["target_class"])
        batch.pred_classes.append(info["pred_class"])
        batch.p_targets.append(p_target)
        batch.margins.append(margin)
        if "pareto_w" in info:
            batch.pareto_weights.append(np.asarray(info["pareto_w"], dtype=np.float32))
        if info["dataset_name"] in batch.ds_rollout_accs:
            batch.ds_rollout_accs[info["dataset_name"]].append(info["correct"])

        state = next_state if not done else env.reset()[0]

    return batch


def _compute_discounted_returns(
    rewards: list,
    dones: list,
    gamma: float,
    reward_dim: int,
) -> np.ndarray:
    """Computes discounted vector reward returns."""
    returns_r = []
    r_acc = np.zeros(reward_dim, dtype=np.float32)
    for r, d in zip(reversed(rewards), reversed(dones)):
        if d:
            r_acc = np.zeros(reward_dim, dtype=np.float32)
        r_acc = np.asarray(r, dtype=np.float32) + gamma * r_acc
        returns_r.insert(0, r_acc)
    return np.array(returns_r)


def _compute_advantages(
    model: PIMLActorCritic,
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    returns_r_t: torch.Tensor,
) -> torch.Tensor:
    """Computes normalized per-component vector reward advantages `(batch, reward_dim)`."""
    with torch.no_grad():
        _, _, _, v_r_old = model.get_action_and_values(states_t, actions_t)
        adv_r_vec = returns_r_t - v_r_old
        adv_r_vec = (adv_r_vec - adv_r_vec.mean(dim=0, keepdim=True)) / (adv_r_vec.std(dim=0, keepdim=True) + 1e-8)
    return adv_r_vec


def _ppo_update_step(
    model: PIMLActorCritic,
    optimizer: optim.Optimizer,
    ce_loss_fn: nn.Module,
    states_t: torch.Tensor,
    actions_t: torch.Tensor,
    old_log_probs_t: torch.Tensor,
    returns_r_t: torch.Tensor,
    targets_t: torch.Tensor,
    adv_r_vec: torch.Tensor,
    reward_weights_t: torch.Tensor,
    aux_cls_coef: float,
    train_cfg: TrainConfig,
    pareto_w_t: Optional[torch.Tensor] = None,
    log_vars_param: Optional[nn.Parameter] = None,
    active_mask_t: Optional[torch.Tensor] = None,
    base_weights_sum: float = 1.0,
) -> Optional[torch.Tensor]:
    """
    Runs `train_cfg.update_iters` clipped PPO updates using the Multi-Head Vector Critic:
    each reward head `k` has its own normalized advantage `adv_r_vec[:, k]` and critic `v_r_pred[:, k]`.
    Supports fixed/Lagrangian vector weights, Pareto sample-wise weights, and Homoscedastic Uncertainty weighting.
    """
    eff_weights_out = None
    for _ in range(train_cfg.update_iters):
        _, new_log_probs, entropy, v_r_pred = model.get_action_and_values(states_t, actions_t)
        ratio_total = torch.exp(new_log_probs - old_log_probs_t).unsqueeze(-1)  # (batch, 1)

        surr1_vec = ratio_total * adv_r_vec
        surr2_vec = torch.clamp(ratio_total, 1.0 - train_cfg.clip_eps, 1.0 + train_cfg.clip_eps) * adv_r_vec
        clipped_surr = torch.min(surr1_vec, surr2_vec)

        if pareto_w_t is not None:
            policy_reward_loss = -(clipped_surr * pareto_w_t).sum(dim=-1).mean()
            critic_loss = 0.5 * ((v_r_pred - returns_r_t) ** 2).mean(dim=0).sum()
        elif log_vars_param is not None:
            s_k = torch.clamp(log_vars_param, -4.0, 4.0)
            precision_vec = torch.exp(-s_k)
            mask = active_mask_t if active_mask_t is not None else torch.ones_like(precision_vec)
            raw_w = precision_vec.detach() * mask
            eff_w = raw_w * (base_weights_sum / torch.clamp(raw_w.sum(), min=1e-8))
            policy_loss_vec = -clipped_surr.mean(dim=0)
            policy_reward_loss = (eff_w * policy_loss_vec).sum()
            critic_mse_vec = 0.5 * ((v_r_pred - returns_r_t) ** 2).mean(dim=0)
            critic_loss = (0.5 * precision_vec * critic_mse_vec + 0.5 * s_k).sum()
            eff_weights_out = eff_w.detach().clone()
        else:
            policy_loss_vec = -clipped_surr.mean(dim=0)  # (reward_dim,)
            policy_reward_loss = (reward_weights_t * policy_loss_vec).sum()
            critic_loss = 0.5 * ((v_r_pred - returns_r_t) ** 2).mean(dim=0).sum()

        actor_loss = policy_reward_loss
        if aux_cls_coef > 0.0:
            cls_logits_pred = model.get_logits(states_t)[:, :NUM_CLASSES]
            actor_loss = actor_loss + aux_cls_coef * ce_loss_fn(cls_logits_pred, targets_t)

        total_loss = actor_loss + critic_loss - train_cfg.entropy_coef * entropy.mean()

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
        optimizer.step()
    return eff_weights_out


def _save_best_checkpoint(
    model: PIMLActorCritic,
    train_cfg: TrainConfig,
    best_val_acc: float,
    best_ckpt_path: str,
) -> None:
    """Persists the best-validation model checkpoint to disk."""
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


def _record_epoch_evaluation(
    epoch_idx: int,
    env: AcousticPIMLEnv,
    eval_env: Optional[AcousticPIMLEnv],
    model: PIMLActorCritic,
    train_cfg: TrainConfig,
    history: TrainingHistory,
    ds_names: list,
    batch: RolloutBatch,
    best_val_acc: float,
    best_ckpt_path: Optional[str],
) -> float:
    """Evaluates train/val splits on eval epochs (or propagates previous metrics) and saves best checkpoint."""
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
        history.train_overall_acc.append(train_eval_epoch.get("_overall_acc", float(np.mean(batch.accs) * 100.0)))
        history.val_overall_acc.append(val_acc_epoch)
        val_action = test_eval_epoch.get("_action_stats", {})
        history.val_action_margin.append(float(val_action.get("action_margin_mean", 0.0)))
        history.val_p_target_mean.append(float(val_action.get("p_target_mean", 0.0)))
        history.val_pred_surface_rate.append(float(val_action.get("pred_surface_rate", 0.0)))
        val_rc = test_eval_epoch.get("_reward_components", {})
        for r_name in history.val_reward_components:
            history.val_reward_components[r_name].append(float(val_rc.get(r_name, 0.0)))

        if best_ckpt_path is not None and val_acc_epoch > best_val_acc:
            best_val_acc = val_acc_epoch
            _save_best_checkpoint(model, train_cfg, best_val_acc, best_ckpt_path)
        for n in ds_names:
            if n in train_eval_epoch:
                history.train_ds_acc[n].append(train_eval_epoch[n]["accuracy"])
            if n in test_eval_epoch:
                history.test_ds_acc[n].append(test_eval_epoch[n]["accuracy"])
                history.test_ds_cost[n].append(test_eval_epoch[n]["cost"])
                history.test_ds_reward[n].append(test_eval_epoch[n]["reward"])
                history.test_ds_bw_gate[n].append(test_eval_epoch[n]["bw_gate_hz"])
                history.test_ds_target_bw[n].append(test_eval_epoch[n]["target_bw_hz"])
                history.test_ds_snr[n].append(test_eval_epoch[n]["snr_peak"])
    elif eval_env is not None and len(history.test_ds_acc[ds_names[0]]) > 0:
        history.train_overall_acc.append(history.train_overall_acc[-1])
        history.val_overall_acc.append(history.val_overall_acc[-1])
        history.val_action_margin.append(history.val_action_margin[-1])
        history.val_p_target_mean.append(history.val_p_target_mean[-1])
        history.val_pred_surface_rate.append(history.val_pred_surface_rate[-1])
        for r_name in history.val_reward_components:
            history.val_reward_components[r_name].append(history.val_reward_components[r_name][-1])
        for n in ds_names:
            history.train_ds_acc[n].append(history.train_ds_acc[n][-1])
            history.test_ds_acc[n].append(history.test_ds_acc[n][-1])
            history.test_ds_cost[n].append(history.test_ds_cost[n][-1])
            history.test_ds_reward[n].append(history.test_ds_reward[n][-1])
            history.test_ds_bw_gate[n].append(history.test_ds_bw_gate[n][-1])
            history.test_ds_target_bw[n].append(history.test_ds_target_bw[n][-1])
            history.test_ds_snr[n].append(history.test_ds_snr[n][-1])
    else:
        history.train_overall_acc.append(float(np.mean(batch.accs) * 100.0))
        for n in ds_names:
            tr_acc_n = float(np.mean(batch.ds_rollout_accs[n]) * 100.0) if batch.ds_rollout_accs[n] else 0.0
            history.train_ds_acc[n].append(tr_acc_n)

    return best_val_acc


def train_piml_agent(
    env: AcousticPIMLEnv,
    train_cfg: TrainConfig = None,
    eval_env: Optional[AcousticPIMLEnv] = None,
    epoch_callback: Optional[Callable[[int, str, Dict[str, Any]], None]] = None,
    init_model: Optional[PIMLActorCritic] = None,
    lr_override: Optional[float] = None,
    best_ckpt_path: Optional[str] = None,
) -> Tuple[PIMLActorCritic, Dict[str, list]]:
    """
    Trains the Physics-Informed PPO agent.
    Supports optional `init_model` for transfer learning, `lr_override`, and `best_ckpt_path`.
    """
    if train_cfg is None:
        train_cfg = TrainConfig()

    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    reward_dim = int(getattr(train_cfg, "reward_dim", NUM_REWARD_COMPONENTS))
    reward_weights = getattr(train_cfg, "reward_weights", REWARD_WEIGHTS)
    weighting_mode = str(getattr(train_cfg, "weighting_mode", "fixed")).lower()
    base_weights = np.array([float(w) for w in reward_weights[:reward_dim]], dtype=np.float32)
    active_mask = (base_weights > 0.0).astype(np.float32)
    base_weights_sum = float(np.sum(base_weights)) if float(np.sum(base_weights)) > 0.0 else 1.0
    reward_weights_t = torch.tensor(base_weights, dtype=torch.float32)
    active_mask_t = torch.tensor(active_mask, dtype=torch.float32)

    obs_dim = int(env.observation_space.shape[0]) if env.observation_space.shape else int(train_cfg.state_dim)
    pareto_dim = reward_dim if (weighting_mode == "pareto" and obs_dim > len(train_cfg.state_indices)) else 0
    model = init_model if init_model is not None else PIMLActorCritic(
        state_dim=obs_dim,
        action_dim=train_cfg.action_dim,
        hidden_dim=train_cfg.hidden_dim,
        reward_dim=reward_dim,
        pareto_dim=pareto_dim,
    )
    lr = float(lr_override) if lr_override is not None else train_cfg.lr_actor_critic
    weight_decay = float(getattr(train_cfg, "weight_decay", 1e-3))
    # Default to 0.0 so policy updates are driven purely by the Multi-Head RL rewards
    aux_cls_coef = float(getattr(train_cfg, "aux_cls_coef", 0.0))

    log_vars_param = nn.Parameter(torch.zeros(reward_dim)) if weighting_mode == "uncertainty" else None
    param_groups = [{"params": list(model.parameters()), "weight_decay": weight_decay}]
    if log_vars_param is not None:
        param_groups.append({"params": [log_vars_param], "weight_decay": 0.0})
    optimizer = optim.Adam(param_groups, lr=lr)

    lambdas = base_weights.copy()
    lag_class_w = float(getattr(train_cfg, "lagrangian_class_weight", 1.0))
    lag_lr = float(getattr(train_cfg, "lagrangian_lr", 0.08))
    lag_target = float(getattr(train_cfg, "lagrangian_target_score", 0.25))
    lag_max = float(getattr(train_cfg, "lagrangian_max_lambda", 0.5))
    if weighting_mode == "lagrangian":
        lambdas[0] = lag_class_w
        for k in range(1, reward_dim):
            if active_mask[k] > 0.0:
                lambdas[k] = float(np.clip(lambdas[k], 0.0, lag_max))

    ce_loss_fn = nn.CrossEntropyLoss(weight=torch.ones(NUM_CLASSES, dtype=torch.float32))

    reward_names = list(REWARD_COMPONENT_NAMES[:reward_dim])
    ds_names = [c["name"] for c in train_cfg.dataset_configs]
    history = TrainingHistory.create(ds_names, reward_names=reward_names)
    best_val_acc = -1.0

    for epoch_idx in range(train_cfg.epochs):
        batch = _collect_rollout(env, model, train_cfg.steps_per_epoch, ds_names)
        returns_r = _compute_discounted_returns(
            batch.rewards, batch.dones, train_cfg.gamma, reward_dim
        )

        states_t = torch.FloatTensor(np.array(batch.states))
        actions_t = torch.LongTensor(np.array(batch.actions))
        old_log_probs_t = torch.FloatTensor(np.array(batch.log_probs))
        returns_r_t = torch.FloatTensor(returns_r)
        targets_t = torch.LongTensor(batch.targets)

        adv_r_vec = _compute_advantages(model, states_t, actions_t, returns_r_t)
        avg_ep_cost = float(np.mean(batch.costs))

        rewards_mat = np.asarray(batch.rewards, dtype=np.float32)
        pareto_w_t = None
        if weighting_mode == "pareto" and len(batch.pareto_weights) == len(batch.states):
            pareto_w_t = torch.FloatTensor(np.array(batch.pareto_weights))
            epoch_weights_np = np.mean(np.array(batch.pareto_weights), axis=0)
        elif weighting_mode == "lagrangian":
            lambdas[0] = lag_class_w
            for k in range(1, reward_dim):
                if active_mask[k] > 0.0:
                    violation = lag_target - float(np.mean(rewards_mat[:, k]))
                    lambdas[k] = float(np.clip(lambdas[k] + lag_lr * violation, 0.0, lag_max))
            eff_l = lambdas * active_mask
            eff_l[0] = lag_class_w
            reward_weights_t = torch.tensor(eff_l, dtype=torch.float32)
            epoch_weights_np = eff_l.copy()
        else:
            epoch_weights_np = base_weights

        eff_uncert_w = _ppo_update_step(
            model, optimizer, ce_loss_fn,
            states_t, actions_t, old_log_probs_t, returns_r_t, targets_t,
            adv_r_vec, reward_weights_t, aux_cls_coef, train_cfg,
            pareto_w_t=pareto_w_t,
            log_vars_param=log_vars_param,
            active_mask_t=active_mask_t,
            base_weights_sum=base_weights_sum,
        )
        if eff_uncert_w is not None:
            epoch_weights_np = eff_uncert_w.cpu().numpy()

        history.reward.append(float(np.mean(np.sum(rewards_mat, axis=-1))))
        history.cost.append(avg_ep_cost)
        history.accuracy.append(float(np.mean(batch.accs) * 100.0))
        history.lam.append(float(train_cfg.ppo_soft_lambda))
        history.entropy.append(float(np.mean(batch.entropies)))
        history.action_margin.append(float(np.mean(batch.margins)))
        history.p_target_mean.append(float(np.mean(batch.p_targets)))
        history.pred_surface_rate.append(float(np.mean([p == 1 for p in batch.pred_classes]) * 100.0))
        for k, r_name in enumerate(reward_names):
            history.reward_components[r_name].append(float(np.mean(rewards_mat[:, k])))
            history.learned_weights[r_name].append(float(epoch_weights_np[k]))

        best_val_acc = _record_epoch_evaluation(
            epoch_idx, env, eval_env, model, train_cfg, history, ds_names,
            batch, best_val_acc, best_ckpt_path,
        )
        if epoch_callback is not None:
            epoch_callback(epoch_idx + 1, "PPO", history.to_dict())

    return model, history.to_dict()


def _rollout_deterministic_episode(
    env: AcousticPIMLEnv,
    model: PIMLActorCritic,
    rec_idx: int,
) -> list:
    """Runs a single episode deterministically and returns per-step `(reward, info)` pairs."""
    state, _ = env.reset(options={"rec_idx": rec_idx})
    done = False
    step_records = []
    while not done:
        s_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, _, _, _ = model.get_action_and_values(s_tensor, deterministic=True)
            logits_t = model.get_logits(s_tensor)
            probs_np = torch.softmax(logits_t, dim=-1).squeeze(0).numpy()
            logits_np = logits_t.squeeze(0).numpy()
        state, reward, terminated, truncated, info = env.step(int(action.item()))
        done = terminated or truncated
        info = dict(info)
        info["class_logits"] = logits_np
        info["probs"] = probs_np
        info["p_target"] = float(probs_np[info["target_class"]])
        step_records.append((reward, info))
    return step_records


def evaluate_agent_by_dataset(env: AcousticPIMLEnv, model: PIMLActorCritic) -> Dict[str, Any]:
    """Evaluates a trained policy deterministically across every recording in `env`."""
    per_ds: Dict[str, Dict[str, list]] = {}
    class_correct: Dict[int, list] = {c: [] for c in range(NUM_CLASSES)}
    all_targets, all_preds, all_p_surf, all_p_target, all_margins, all_costs, all_rewards = [], [], [], [], [], [], []
    all_rc: Dict[str, list] = {k: [] for k in REWARD_COMPONENT_NAMES}

    for rec_idx, rec in enumerate(env.dataset):
        ds_name = rec["metadata"]["dataset_name"]
        if ds_name not in per_ds:
            per_ds[ds_name] = {
                "correct": [],
                "cost": [],
                "reward": [],
                "bw_gate_hz": [],
                "target_bw_hz": [],
                "bw_regime_reward": [],
                "fairness_regime_reward": [],
                "minute_mean_tib": [],
                "minute_std_tib": [],
                "minute_fair_tib": [],
                "minute_delta_tib": [],
                "snr_peak": [],
                "pred_classes": [],
                "target_classes": [],
                "p_targets": [],
                "margins": [],
                "reward_components": {k: [] for k in REWARD_COMPONENT_NAMES},
            }

        for reward, info in _rollout_deterministic_episode(env, model, rec_idx):
            logits = np.asarray(info.get("class_logits", [0.0, 0.0]), dtype=np.float32)
            margin = float(abs(logits[1] - logits[0])) if len(logits) >= 2 else 0.0
            probs = np.asarray(info["probs"], dtype=np.float64)
            p_surf = float(probs[1]) if len(probs) > 1 else 0.0
            rc = info.get("component_rewards", {})

            per_ds[ds_name]["correct"].append(info["correct"])
            per_ds[ds_name]["cost"].append(info["cost"])
            per_ds[ds_name]["reward"].append(float(np.sum(reward)))
            per_ds[ds_name]["bw_gate_hz"].append(info["bw_action_hz"])
            per_ds[ds_name]["target_bw_hz"].append(info["target_bw_hz"])
            per_ds[ds_name]["bw_regime_reward"].append(info.get("bw_regime_reward", rc.get("bw_regime", 0.0)))
            per_ds[ds_name]["fairness_regime_reward"].append(info["fairness_regime_reward"])
            per_ds[ds_name]["minute_mean_tib"].append(info["minute_mean_tib"])
            per_ds[ds_name]["minute_std_tib"].append(info["minute_std_tib"])
            per_ds[ds_name]["minute_fair_tib"].append(info["minute_fair_tib"])
            per_ds[ds_name]["minute_delta_tib"].append(info["minute_delta_tib"])
            per_ds[ds_name]["snr_peak"].append(info.get("snr_band_db", info["snr_peak"]))
            per_ds[ds_name]["pred_classes"].append(info["pred_class"])
            per_ds[ds_name]["target_classes"].append(info["target_class"])
            per_ds[ds_name]["p_targets"].append(float(info["p_target"]))
            per_ds[ds_name]["margins"].append(margin)
            for k in REWARD_COMPONENT_NAMES:
                val_k = float(rc.get(k, 0.0))
                per_ds[ds_name]["reward_components"][k].append(val_k)
                all_rc[k].append(val_k)

            class_correct[info["target_class"]].append(info["correct"])
            all_targets.append(int(info["target_class"]))
            all_preds.append(int(info["pred_class"]))
            all_p_surf.append(p_surf)
            all_p_target.append(float(info["p_target"]))
            all_margins.append(margin)
            all_costs.append(float(info["cost"]))
            all_rewards.append(float(np.sum(reward)))

    summary: Dict[str, Any] = {}
    for ds_name, vals in per_ds.items():
        yt = np.asarray(vals["target_classes"], dtype=np.int32)
        yp = np.asarray(vals["pred_classes"], dtype=np.int32)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        prec = tp / max(1, tp + fp)
        rec_v = tp / max(1, tp + fn)
        f1_v = (2.0 * prec * rec_v) / max(1e-12, prec + rec_v)
        summary[ds_name] = DatasetEvalStats(
            accuracy=float(np.mean(vals["correct"]) * 100.0),
            cost=float(np.mean(vals["cost"])),
            reward=float(np.mean(vals["reward"])),
            bw_gate_hz=float(np.mean(vals["bw_gate_hz"])),
            target_bw_hz=float(np.mean(vals["target_bw_hz"])),
            bw_fit_reward=float(np.mean(vals["bw_regime_reward"])),
            fairness_regime_reward=float(np.mean(vals["fairness_regime_reward"])),
            minute_mean_tib=float(np.mean(vals["minute_mean_tib"])),
            minute_std_tib=float(np.mean(vals["minute_std_tib"])),
            minute_fair_tib=float(np.mean(vals["minute_fair_tib"])),
            minute_delta_tib=float(np.mean(vals["minute_delta_tib"])),
            snr_peak=float(np.mean(vals["snr_peak"])),
            p_target_mean=float(np.mean(vals["p_targets"])),
            action_margin_mean=float(np.mean(vals["margins"])),
            pred_surface_rate=float(np.mean(yp == 1) * 100.0),
            precision=float(prec),
            recall=float(rec_v),
            f1=float(f1_v),
            reward_components={k: float(np.mean(v)) for k, v in vals["reward_components"].items() if v},
        ).to_dict()
        summary[ds_name]["bw_regime_reward"] = summary[ds_name]["bw_fit_reward"]

    yt_all = np.asarray(all_targets, dtype=np.int32)
    yp_all = np.asarray(all_preds, dtype=np.int32)
    p_surf_all = np.asarray(all_p_surf, dtype=np.float64)
    margins_all = np.asarray(all_margins, dtype=np.float64)
    tp_a = int(np.sum((yt_all == 1) & (yp_all == 1)))
    fp_a = int(np.sum((yt_all == 0) & (yp_all == 1)))
    tn_a = int(np.sum((yt_all == 0) & (yp_all == 0)))
    fn_a = int(np.sum((yt_all == 1) & (yp_all == 0)))
    prec_a = tp_a / max(1, tp_a + fp_a)
    rec_a = tp_a / max(1, tp_a + fn_a)
    f1_a = (2.0 * prec_a * rec_a) / max(1e-12, prec_a + rec_a)

    summary["_overall_acc"] = float(np.mean(yt_all == yp_all) * 100.0) if len(yt_all) else 0.0
    summary["_classes"] = {
        CLASS_NAMES[c]: float(np.mean(class_correct[c]) * 100.0) if len(class_correct[c]) > 0 else 0.0
        for c in range(NUM_CLASSES)
    }
    summary["_confusion"] = {"tp": tp_a, "fp": fp_a, "tn": tn_a, "fn": fn_a}
    summary["_reward_components"] = {k: float(np.mean(v)) for k, v in all_rc.items() if v}
    summary["_action_stats"] = {
        "precision": float(prec_a),
        "recall": float(rec_a),
        "f1": float(f1_a),
        "cost": float(np.mean(all_costs)) if all_costs else 0.0,
        "reward_mean": float(np.mean(all_rewards)) if all_rewards else 0.0,
        "p_target_mean": float(np.mean(all_p_target)) if all_p_target else 0.0,
        "action_margin_mean": float(np.mean(margins_all)) if len(margins_all) else 0.0,
        "pred_surface_rate": float(np.mean(yp_all == 1) * 100.0) if len(yp_all) else 0.0,
        "p_surface_true_surf": p_surf_all[yt_all == 1],
        "p_surface_true_uw": p_surf_all[yt_all == 0],
        "margins_correct": margins_all[yt_all == yp_all],
        "margins_wrong": margins_all[yt_all != yp_all],
    }
    return summary


def compute_precision_recall_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_balanced: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes binary Precision-Recall curve and Average Precision (AP / AUC-PR)
    without external dependencies.
    When `class_balanced=True`, normalizes precision to a 50/50 class prior via
    P_bal = TPR / (TPR + FPR) so imbalanced classes share the same [0.5, 1.0] baseline.
    Returns (precision, recall, average_precision).
    """
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    total_pos = int(np.sum(y_t == 1))
    total_neg = int(np.sum(y_t == 0))
    if total_pos == 0 or len(y_t) == 0:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0

    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tp = np.cumsum(y_sorted == 1, dtype=np.float64)
    fp = np.cumsum(y_sorted == 0, dtype=np.float64)

    recall_pts = tp / float(total_pos)
    if class_balanced and total_neg > 0:
        fpr_pts = fp / float(total_neg)
        precision_pts = recall_pts / np.maximum(recall_pts + fpr_pts, 1e-12)
    else:
        precision_pts = tp / np.maximum(tp + fp, 1.0)

    precision = np.concatenate([[1.0], precision_pts])
    recall = np.concatenate([[0.0], recall_pts])
    ap = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
    return precision, recall, ap


def evaluate_precision_recall_on_dataset(
    dataset: list,
    model: PIMLActorCritic,
    state_indices=None,
    reward_mode: str = "tib_fairness",
    pos_class: int = 1,
    pareto_eval_weights=None,
) -> Dict[str, Any]:
    """Evaluates Precision-Recall, AP, F1, Precision, Recall, and Accuracy on a single dataset."""
    return evaluate_precision_recall_by_snr(
        {0.0: dataset},
        model,
        state_indices=state_indices,
        reward_mode=reward_mode,
        pos_class=pos_class,
        pareto_eval_weights=pareto_eval_weights,
    )[0.0]


def _compute_binary_pr_metrics(
    targets_arr: np.ndarray,
    preds_arr: np.ndarray,
    probs_mat: np.ndarray,
    c_idx: int,
) -> BinaryPRStats:
    """Computes binary Precision, Recall, F1, and PR curve/AP for class `c_idx`."""
    y_t = (targets_arr == c_idx).astype(np.int32)
    y_p = (preds_arr == c_idx).astype(np.int32)
    y_s = probs_mat[:, c_idx] if probs_mat.ndim == 2 and probs_mat.shape[1] > c_idx else np.zeros(len(y_t))
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    p_val = tp / max(1, tp + fp)
    r_val = tp / max(1, tp + fn)
    f1_val = (2.0 * p_val * r_val) / max(1e-12, p_val + r_val)
    p_curve, r_curve, ap_val = compute_precision_recall_curve(y_t, y_s, class_balanced=False)
    np_curve, _, nap_val = compute_precision_recall_curve(y_t, y_s, class_balanced=True)
    n_pos = int(np.sum(y_t == 1))
    return BinaryPRStats(
        precision_curve=p_curve,
        recall_curve=r_curve,
        average_precision=ap_val if n_pos > 0 else float("nan"),
        precision=float(p_val) if n_pos > 0 else float("nan"),
        recall=float(r_val) if n_pos > 0 else float("nan"),
        f1=float(f1_val) if n_pos > 0 else float("nan"),
        n_pos=n_pos,
        norm_precision_curve=np_curve,
        norm_average_precision=nap_val if n_pos > 0 else float("nan"),
    )


def evaluate_precision_recall_by_snr(
    test_datasets_by_snr: Dict[float, list],
    model: PIMLActorCritic,
    state_indices=None,
    reward_mode: str = "tib_fairness",
    pos_class: int = 1,
    pareto_eval_weights=None,
) -> Dict[float, Dict[str, Any]]:
    """
    Evaluates a trained 2-class policy across each SNR level in `test_datasets_by_snr`,
    computing Precision-Recall curves, Average Precision (AP), Precision, Recall, F1, and Accuracy.
    """
    n_state_idx = len(state_indices) if state_indices is not None else 7
    pareto_cond = bool(getattr(model, "pareto_dim", 0) > 0 or (hasattr(model, "shared") and model.shared[0].in_features > n_state_idx))
    results: Dict[float, Dict[str, Any]] = {}
    for snr_db in sorted(test_datasets_by_snr.keys()):
        env = AcousticPIMLEnv(
            test_datasets_by_snr[snr_db],
            balanced_sampling=False,
            reward_mode=reward_mode,
            state_indices=state_indices,
            pareto_conditioning=pareto_cond,
            pareto_eval_weights=pareto_eval_weights,
        )
        target_list, pred_list, probs_list = [], [], []
        for rec_idx in range(len(env.dataset)):
            for _, info in _rollout_deterministic_episode(env, model, rec_idx):
                target_list.append(int(info["target_class"]))
                pred_list.append(int(info["pred_class"]))
                probs_list.append(np.asarray(info["probs"], dtype=np.float64))

        targets_arr = np.asarray(target_list, dtype=np.int32)
        preds_arr = np.asarray(pred_list, dtype=np.int32)
        probs_mat = np.asarray(probs_list, dtype=np.float64)
        acc_val = float(np.mean(targets_arr == preds_arr) * 100.0) if len(targets_arr) > 0 else 0.0

        by_class = {c: _compute_binary_pr_metrics(targets_arr, preds_arr, probs_mat, c) for c in range(NUM_CLASSES)}
        results[float(snr_db)] = SNREvalStats(
            primary=by_class[pos_class],
            accuracy=acc_val,
            n_samples=int(len(targets_arr)),
            by_class=by_class,
        ).to_dict()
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