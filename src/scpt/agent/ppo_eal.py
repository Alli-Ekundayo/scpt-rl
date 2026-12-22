"""PPO-EAL agent: pure loss functions + PPOEALTrainer.

Pure loss functions (lower half of this module) are the mathematical core
of the agent — isolated from any torch autograd concerns so they can be
independently tested.

PPOEALTrainer (upper half) wires together:
- env rollout (collect_rollout)
- GAE for reward + each constraint
- Clipped PPO surrogate + augmented-Lagrangian penalty
- Momentum dual updater for λ

Sign convention (the #1 source of PPO bugs):
- `clipped_ppo_surrogate` returns the STANDARD OpenAI maximize-convention
  value: min(ratio * adv, clip(ratio) * adv). Higher is better.
- `constraint_surrogate` returns phi_c_i in the form we want to keep <= 0
  for the constraint to be satisfied.
- `augmented_lagrangian_penalty` returns the AL penalty, higher means more
  violated.
- `total_loss` returns the scalar we MINIMIZE. It applies the negation to
  the reward surrogate exactly once here. Guarded by a dedicated test.

Critical: action masks are stored in the buffer at collection time and
*never* recomputed during the loss pass. Constraint GAE averages advantages
only over legally-masked actions per spec §5.3.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import copy
import json
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from scpt.model.gnn_encoder import (
    build_graph_edges,
    build_node_features,
    encode_design,
    encode_node_features,
    placed_positions_xy,
)
from scpt.model.value_heads import CRITIC_CONTEXT_DIM, build_critic_context
from scpt.utils import get_autocast_context, ns_to_dict, resolve_amp_dtype

logger = logging.getLogger(__name__)


def clipped_ppo_surrogate(
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float,
) -> torch.Tensor:
    """Standard PPO clipped surrogate. Maximize-convention.

    Args:
        ratio: pi(a|s) / pi_k(a|s) per step.
        advantages: A^(s,a) per step (reward advantages, not constraint).
        clip_eps: PPO clipping epsilon (typically 0.2).

    Returns:
        Scalar mean of min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv).
    """
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return torch.minimum(unclipped, clipped).mean()


def constraint_surrogate(
    j_c_pi_k: torch.Tensor,
    constraint_advantages: torch.Tensor,
    budget: torch.Tensor | float,
    gamma: float,
) -> torch.Tensor:
    """Constraint violation estimate phi_c_i.

    phi_c_i = J_c_i^pi_k + (1/(1-gamma)) * E[A_c over LEGAL actions] - b_i

    The constraint surrogate is satisfied when phi_c_i <= 0. The augmented
    Lagrangian penalty in `total_loss` punishes positive phi_c_i.

    IMPORTANT: `constraint_advantages` must already be averaged over LEGAL
    actions only (caller masks out illegal actions before calling). If we
    averaged over all actions including the -inf-masked probability mass,
    phi_c would be pulled toward zero silently.
    """
    return j_c_pi_k + (1.0 / (1.0 - gamma)) * constraint_advantages - budget


def augmented_lagrangian_penalty(
    phi_c: torch.Tensor,
    lam: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Augmented-Lagrangian quadratic penalty.

    (sigma/2) * (max{0, lambda/sigma + phi_c}^2 - (lambda/sigma)^2)

    When phi_c < -lambda/sigma, penalty = -(lambda^2)/(2*sigma) (a constant
    that doesn't push lambda). When phi_c > 0 and lambda is zero, penalty
    grows quadratically with phi_c.
    """
    inner = torch.clamp(lam / sigma + phi_c, min=0.0)
    return (sigma / 2.0) * (inner.pow(2) - (lam / sigma).pow(2))


def total_loss(
    reward_surrogate: torch.Tensor,
    constraint_phis: dict[str, torch.Tensor],
    lambdas: dict[str, torch.Tensor],
    sigma: float,
) -> torch.Tensor:
    """Total PPO-EAL loss to MINIMIZE.

    L = -L_R^{pi_k}(pi) + sum_i (sigma/2) * (max{0, lambda_i/sigma + phi_c_i}^2
                                            - (lambda_i/sigma)^2)

    The negation of reward_surrogate is applied here, once. Do not negate
    `clipped_ppo_surrogate`'s output upstream — that's the most common
    source of double-negation bugs.
    """
    penalty = torch.stack([
        augmented_lagrangian_penalty(constraint_phis[k], lambdas[k], sigma)
        for k in constraint_phis
    ]).sum() if constraint_phis else torch.tensor(0.0)
    return -reward_surrogate + penalty


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Generalized Advantage Estimation.

    Args:
        rewards: (T,) per-step reward
        values: (T,) per-step V(s)
        dones: (T,) 1.0 if episode terminated, else 0.0
        next_value: V(s_{T+1})
        gamma, gae_lambda: discount factors

    Returns:
        advantages: (T,)
    """
    T = rewards.shape[0]
    advantages = torch.zeros(T, dtype=rewards.dtype, device=rewards.device)
    last_gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(T)):
        next_v = next_value if t == T - 1 else values[t + 1]
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    return advantages


def normalize_advantages(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-batch advantage normalization (center to mean 0, scale to std 1 if std >= eps).

    Centered always, scaled only when std >= eps to avoid division-by-zero on degenerate batches.
    """
    if advantages.numel() < 2:
        return advantages
    std = advantages.std()
    if std < eps:
        return advantages - advantages.mean()
    return (advantages - advantages.mean()) / (std + eps)


def _to_scalar(val: Any) -> float:
    """Safely extract float scalar from tensor, numpy array, or primitive."""
    if hasattr(val, "item"):
        return float(val.item())
    return float(val) if val is not None else 0.0


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

@dataclass
class RolloutBuffer:
    """Stores one episode's worth of transitions for PPO update.

    Action masks and grid coordinates are stored at collection time and never
    recomputed during the loss pass — this prevents the mask-staleness bug where
    the policy distribution shifts during the update and illegal actions become legal.

    Memory note: each ``obs`` dict in ``obs_list`` may contain a ``'design'`` key
    holding a large parsed JSON dict (~10–100 kB per board).  For ``n_steps=512``
    on a 500-component board this can reach ~50 MB of live Python objects.  Call
    ``buffer.clear()`` promptly after the update step to release that memory.
    """
    constraint_names: list[str]
    # Per-step fields (stored in collection order).
    obs_list: list[dict] = field(default_factory=list)   # raw obs dicts
    actions: list[int] = field(default_factory=list)
    log_probs: list[torch.Tensor] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    values: list[dict[str, torch.Tensor]] = field(default_factory=list)
    costs: list[dict[str, float]] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    # Critically: masks and grid coordinates stored at the moment of collection.
    action_masks: list[torch.Tensor] = field(default_factory=list)
    grid_xys: list[torch.Tensor] = field(default_factory=list)
    # Optional frozen BC reference log-probabilities (CPU float16, shape (L,))
    ref_log_probs: list[torch.Tensor | None] = field(default_factory=list)
    # Optional per-action normalized ΔHPWL maps (CPU float16, shape (R*L,))
    hpwl_maps: list[torch.Tensor | None] = field(default_factory=list)

    def add(
        self,
        obs: dict,
        action: int,
        log_prob: torch.Tensor,
        reward: float,
        value: dict[str, torch.Tensor],
        costs: dict[str, float],
        done: bool,
        ref_log_prob: torch.Tensor | None = None,
    ) -> None:
        self.obs_list.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob.detach())
        self.rewards.append(reward)
        self.values.append({k: v.detach() for k, v in value.items()})
        self.costs.append(costs)
        self.dones.append(done)
        # Store mask and grid_xy from obs — captured consistently.
        self.action_masks.append(torch.as_tensor(obs["action_mask"]).detach().clone())
        self.grid_xys.append(torch.as_tensor(obs["grid_xy"]).detach().clone())
        self.ref_log_probs.append(ref_log_prob.detach().cpu() if ref_log_prob is not None else None)
        hm = obs.get("hpwl_map")
        self.hpwl_maps.append(hm.detach().cpu() if torch.is_tensor(hm) else None)

    def clear(self) -> None:
        self.obs_list.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.costs.clear()
        self.dones.clear()
        self.action_masks.clear()
        self.grid_xys.clear()
        self.ref_log_probs.clear()
        self.hpwl_maps.clear()

    def __len__(self) -> int:
        return len(self.rewards)


# ---------------------------------------------------------------------------
# PPOEALTrainer
# ---------------------------------------------------------------------------

class PPOEALTrainer:
    """PPO-EAL trainer: rollout collection + policy/value update.

    Wires together:
    - `collect_rollout(env, n_steps)` — run the policy for n_steps, storing
      transitions in the rollout buffer.
    - `update(env, n_steps)` — collect + compute GAEs + PPO-EAL loss +
      gradient step + dual update. Returns diagnostics.

    The trainer operates in a single-environment, on-policy setting. For
    multi-env parallelism, wrap the envs outside and call collect/update
    from the outer loop.

    Args:
        policy: SCPTPolicy instance.
        value_heads: ValueHeads instance.
        cfg: SimpleNamespace with fields:
            - d (int): hidden dim (must match policy/value_heads)
            - pair_dim (int): pair feature dim (must match policy)
            - clip_eps (float): PPO clip epsilon (e.g. 0.2)
            - gamma (float): discount factor
            - gae_lambda (float): GAE lambda
            - sigma (float): augmented-Lagrangian sigma
            - constraint_names (list[str]): constraint identifiers
            - constraint_budgets (dict[str, float]): per-constraint budget b_i
            - lr (float): learning rate
            - epochs (int): number of PPO epochs per update
            - minibatch_size (int): minibatch size for PPO epochs
            - dual_alpha (float): dual ascent step size
            - dual_ema_decay (float): EMA decay for phi_c smoothing
    """

    def __init__(self, policy: nn.Module, value_heads: nn.Module, cfg: Any, encoder: nn.Module | None = None, device: torch.device | None = None):
        self.policy = policy
        self.value_heads = value_heads
        self.cfg = cfg
        self.encoder = encoder
        self.device = device or next(policy.parameters()).device
        self.buffer = RolloutBuffer(constraint_names=list(cfg.constraint_names))
        self._last_obs: dict | None = None
        # Per-env in-progress episode state, keyed by id(env).  Lets episodes
        # longer than n_steps (e.g. a 259-component board with n_steps=128)
        # actually be completed across successive rollouts instead of being
        # reset — and therefore truncated to the same first n_steps
        # components — on every call.
        self._env_carry: dict[int, dict] = {}
        # Static graph-edge cache keyed by (id(env), n_comps, n_nets).
        self._env_edges: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
        # Completed-episode returns and full metrics from the most recent rollout.
        self._episode_returns: list[float] = []
        self._completed_episodes: list[dict[str, Any]] = []
        # Warmup counter, AMP precision, rollout/KL controls, and optional frozen BC reference policy.
        self.critic_warmup_iters: int = int(getattr(cfg, "critic_warmup_iters", 0))
        self.kl_coef: float = float(getattr(cfg, "kl_coef", 0.0))
        self.bc_aux_coef: float = float(getattr(cfg, "bc_aux_coef", 0.0))
        self.bc_aux_batch_size: int = max(1, int(getattr(cfg, "bc_aux_batch_size", 8)))
        self.bc_aux_sigma_cells: float = float(getattr(cfg, "bc_aux_sigma_cells", 1.5))
        self.normalize_loss_by_lambda: bool = bool(getattr(cfg, "normalize_loss_by_lambda", False))
        self.finish_episode: bool = bool(getattr(cfg, "finish_episode", False))
        max_steps_raw = getattr(cfg, "max_steps_per_iter", None)
        self.max_steps_per_iter: int | None = int(max_steps_raw) if max_steps_raw is not None else None
        target_kl_raw = getattr(cfg, "target_kl", None)
        self.target_kl: float | None = float(target_kl_raw) if target_kl_raw is not None else None
        self.precision: str = str(getattr(cfg, "precision", "fp32"))
        self._amp_dtype = resolve_amp_dtype(self.device, self.precision)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self._amp_dtype == torch.float16))
        self._update_count: int = 0
        self._ref_policy: nn.Module | None = None
        self._ref_encoder: nn.Module | None = None
        self._bc_aux_steps: list[dict] = []
        self._bc_aux_rng = np.random.default_rng(int(getattr(cfg, "seed", 42)))

        # Lazy import to avoid circular deps.
        from scpt.agent.lagrangian import MomentumDualUpdater
        dual_alpha = cfg.dual_alpha
        if not isinstance(dual_alpha, (int, float, dict)):
            dual_alpha = ns_to_dict(dual_alpha)
        dual_max_lambda = float(getattr(cfg, "dual_max_lambda", 100.0))
        self.dual_updater = MomentumDualUpdater(
            constraint_names=list(cfg.constraint_names),
            alpha=dual_alpha,
            ema_decay=cfg.dual_ema_decay,
            max_lambda=dual_max_lambda,
        )

        # Split optimizer into three param groups so policy/encoder, reward
        # critic, and constraint critics can each run at an appropriate LR
        # (e.g. conservative policy LR after BC warm-start, faster reward
        # critic LR to track returns, slower constraint critic LR).
        critic_lr = getattr(cfg, "critic_lr", cfg.lr)
        constraint_critic_lr = getattr(cfg, "constraint_critic_lr", cfg.lr / 5.0)
        policy_params = list(policy.parameters())
        if self.encoder is not None:
            policy_params += list(self.encoder.parameters())
        constraint_critic_params = []
        reward_and_shared_params = []
        for name, p in value_heads.named_parameters():
            if name.startswith("constraint_critics."):
                constraint_critic_params.append(p)
            else:
                reward_and_shared_params.append(p)
        self.optimizer = optim.Adam([
            {"params": policy_params, "lr": cfg.lr, "name": "policy"},
            {"params": reward_and_shared_params, "lr": critic_lr, "name": "reward_critic"},
            {"params": constraint_critic_params, "lr": constraint_critic_lr,
             "name": "constraint_critics"},
        ])

    def set_bc_reference(self) -> None:
        """Snapshot current policy (and encoder) as a frozen KL-anchor reference."""
        self._ref_policy = copy.deepcopy(self.policy).to(self.device)
        self._ref_policy.eval()
        for p in self._ref_policy.parameters():
            p.requires_grad_(False)
        if self.encoder is not None:
            self._ref_encoder = copy.deepcopy(self.encoder).to(self.device)
            self._ref_encoder.eval()
            for p in self._ref_encoder.parameters():
                p.requires_grad_(False)
        else:
            self._ref_encoder = None

    def set_bc_reference_from_checkpoint(self, ckpt_path: str) -> bool:
        """Load the frozen KL-anchor reference from a saved iter-0 BC checkpoint.

        Preserves the true BC prior across ``--resume`` instead of re-anchoring
        KL to an intermediate PPO checkpoint.
        """
        try:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ref_pol = copy.deepcopy(self.policy).to(self.device)
            ref_pol.load_state_dict(ckpt["policy_state"])
            ref_pol.eval()
            for p in ref_pol.parameters():
                p.requires_grad_(False)
            self._ref_policy = ref_pol

            if self.encoder is not None and "encoder_state" in ckpt:
                ref_enc = copy.deepcopy(self.encoder).to(self.device)
                ref_enc.load_state_dict(ckpt["encoder_state"])
                ref_enc.eval()
                for p in ref_enc.parameters():
                    p.requires_grad_(False)
                self._ref_encoder = ref_enc
            else:
                self._ref_encoder = None
            return True
        except Exception as exc:
            logger.warning("Failed to load BC reference from %s (%s); falling back to current weights", ckpt_path, exc)
            self.set_bc_reference()
            return False

    def set_bc_aux_steps(self, steps: list[dict]) -> None:
        """Register expert BC steps for auxiliary imitation regularization during PPO."""
        self._bc_aux_steps = list(steps)

    def _run_bc_aux_step(self) -> float:
        """Apply one auxiliary BC regularization minibatch to prevent expert-habit drift."""
        if self.bc_aux_coef <= 0.0 or not self._bc_aux_steps:
            return 0.0
        from types import SimpleNamespace
        from scpt.training.bc_pretrain import bc_loss

        n_avail = len(self._bc_aux_steps)
        k = min(self.bc_aux_batch_size, n_avail)
        chosen_idx = self._bc_aux_rng.choice(n_avail, size=k, replace=False)
        bc_cfg_step = SimpleNamespace(
            precision=self.precision,
            spatial_label_sigma_cells=self.bc_aux_sigma_cells,
        )

        self.optimizer.zero_grad()
        total_bc = 0.0
        for idx in chosen_idx:
            step = self._bc_aux_steps[int(idx)]
            loss = bc_loss(self.policy, step, bc_cfg_step, encoder=self.encoder, use_spatial_smoothing=True)
            scaled = (self.bc_aux_coef * loss) / float(k)
            self.scaler.scale(scaled).backward()
            total_bc += float(loss.detach().item())

        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
        if self.encoder is not None:
            torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=0.5)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return total_bc / float(k)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def collect_rollout(self, env, n_steps: int) -> None:
        """Run the policy to collect transitions into the rollout buffer.

        When ``self.finish_episode`` is True (v3 default in default.yaml), starts
        a clean episode (no stale cross-board carry) and continues stepping until
        at least ``n_steps`` transitions have been collected AND the active
        episode terminates (capped at ``max_steps_per_iter``). This ensures large
        boards like ATMEGA complete full on-policy episodes within a single update
        instead of spanning multiple iterations interleaved with tiny boards.

        When ``self.finish_episode`` is False (legacy fixed-horizon mode), runs
        exactly ``n_steps`` steps and carries unfinished episodes in ``_env_carry``.
        """
        self.buffer.clear()
        self._episode_returns = []
        self._completed_episodes = []
        if self.finish_episode:
            self._env_carry.pop(id(env), None)
            raw_obs, _ = env.reset()
            ep_return = 0.0
            ep_len = 0
        else:
            carry = self._env_carry.pop(id(env), None)
            if carry is not None:
                raw_obs = carry["raw_obs"]
                ep_return = carry["ep_return"]
                ep_len = carry["ep_len"]
            else:
                raw_obs, _ = env.reset()
                ep_return = 0.0
                ep_len = 0
        # Re-prepare so cached embeddings come from the current encoder.
        obs = self._prepare_obs(env, raw_obs)
        done = False
        max_steps = (
            max(n_steps, self.max_steps_per_iter)
            if (self.finish_episode and self.max_steps_per_iter is not None)
            else (max(n_steps, 512) if self.finish_episode else n_steps)
        )
        steps_collected = 0
        while steps_collected < max_steps:
            if done:
                if self.finish_episode and steps_collected >= n_steps:
                    break
                raw_obs, _ = env.reset()
                obs = self._prepare_obs(env, raw_obs)
                done = False
                ep_return = 0.0
                ep_len = 0

            action, log_prob = self._sample_action(obs)
            value = self._compute_value(obs)
            ref_lp = (
                self._compute_ref_log_probs(obs)
                if (
                    self._ref_policy is not None
                    and self.kl_coef > 0.0
                    and self._update_count >= self.critic_warmup_iters
                )
                else None
            )
            next_raw_obs, reward, terminated, truncated, info = env.step(action)
            next_obs = self._prepare_obs(env, next_raw_obs)
            done = terminated or truncated
            costs = info.get("costs", {})
            ep_return += float(reward)
            ep_len += 1

            self.buffer.add(
                obs=obs,
                action=action,
                log_prob=log_prob,
                reward=float(reward),
                value=value,
                costs=costs,
                done=done,
                ref_log_prob=ref_lp,
            )
            steps_collected += 1
            if done:
                self._episode_returns.append(ep_return)
                ep_record: dict[str, Any] = {
                    "return": float(ep_return),
                    "length": int(ep_len),
                }
                em = info.get("episode_metrics")
                if isinstance(em, dict):
                    ep_record.update(em)
                self._completed_episodes.append(ep_record)
            obs = next_obs
            raw_obs = next_raw_obs
            if not self.finish_episode and steps_collected >= n_steps:
                break
        self._last_obs = obs
        if not done and not self.finish_episode:
            self._env_carry[id(env)] = {
                "raw_obs": raw_obs,
                "ep_return": ep_return,
                "ep_len": ep_len,
            }

    def update(self, env, n_steps: int) -> dict:
        """Collect rollout, run PPO-EAL update, return diagnostics."""
        self.collect_rollout(env, n_steps)
        return self._ppo_eal_update()

    # ------------------------------------------------------------------
    # Policy + value inference (no-grad)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _sample_action(self, obs: dict) -> tuple[int, torch.Tensor]:
        """Sample an action from the policy. Returns (action_int, log_prob)."""
        z_star, Z_placed, F_pair, grid_xy, action_mask = self._get_policy_inputs(obs)
        placed_xy = self._get_placed_xy(obs, Z_placed.shape[0])
        hpwl_map = obs.get("hpwl_map")
        if hpwl_map is not None:
            hpwl_map = torch.as_tensor(hpwl_map, dtype=torch.float32, device=self.device)

        with get_autocast_context(self.device, self.precision):
            logits = self.policy(
                z_star, Z_placed, F_pair, grid_xy, action_mask,
                placed_xy=placed_xy, hpwl_map=hpwl_map,
            )
        logits = logits.float()
        if torch.isneginf(logits).all():
            # Infeasible state: all actions masked to -inf.
            # Avoid Categorical([-inf, ...]) which produces 0/0 = NaN.
            dist = torch.distributions.Categorical(logits=torch.zeros_like(logits))
        else:
            dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    @torch.no_grad()
    def _compute_ref_log_probs(self, obs: dict) -> torch.Tensor | None:
        """Compute frozen BC reference log-probabilities over all actions (shape (R*L,))."""
        if self._ref_policy is None:
            return None
        node_features = obs.get("node_features")
        edge_index = obs.get("edge_index")
        active_idx = obs.get("active_idx")
        placed_indices = obs.get("placed_indices")
        with get_autocast_context(self.device, self.precision):
            if (
                self._ref_encoder is not None
                and node_features is not None
                and active_idx is not None
                and placed_indices is not None
            ):
                _, z_star, Z_placed = encode_node_features(
                    node_features, self._ref_encoder, active_idx, placed_indices, edge_index=edge_index
                )
                F_pair = obs.get("F_pair")
                if F_pair is not None:
                    F_pair = F_pair.to(device=self.device)
                else:
                    F_pair = torch.zeros(0, self.cfg.pair_dim, dtype=torch.float32, device=self.device)
                grid_xy = obs["grid_xy"].to(device=self.device) if torch.is_tensor(obs["grid_xy"]) else torch.as_tensor(obs["grid_xy"], dtype=torch.float32, device=self.device)
                action_mask = obs["action_mask"].to(device=self.device) if torch.is_tensor(obs["action_mask"]) else torch.as_tensor(obs["action_mask"], dtype=torch.float32, device=self.device)
            else:
                z_star, Z_placed, F_pair, grid_xy, action_mask = self._get_policy_inputs(obs)
            placed_xy = self._get_placed_xy(obs, Z_placed.shape[0])
            hpwl_map = obs.get("hpwl_map")
            if hpwl_map is not None:
                hpwl_map = torch.as_tensor(hpwl_map, dtype=torch.float32, device=self.device)
            logits = self._ref_policy(
                z_star, Z_placed, F_pair, grid_xy, action_mask,
                placed_xy=placed_xy, hpwl_map=hpwl_map,
            )
        logits = logits.float()
        if torch.isneginf(logits).all():
            logits = torch.zeros_like(logits)
        return F.log_softmax(logits, dim=-1).cpu()

    def _call_value_heads(
        self,
        z_in: torch.Tensor,
        pre_pooled: bool = False,
        context: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if context is not None and getattr(self.value_heads, "ctx_dim", 0) > 0:
            return self.value_heads(z_in, pre_pooled=pre_pooled, context=context)
        return self.value_heads(z_in, pre_pooled=pre_pooled)

    @torch.no_grad()
    def _compute_value(
        self, obs: dict
    ) -> dict[str, torch.Tensor]:
        """Estimate V(s) for the reward and each constraint.

        Uses ``z_comp_all`` (full-design GNN embedding, all N components) when
        available so the critic readout is stable across episode steps.  Falls
        back to ``Z_placed`` (placed-component embeddings) for legacy obs formats
        without an encoder, which is consistent with how v1 FakeEnv tests supply
        observations.  An empty ``z_comp_all`` produces a zero readout via
        ``ValueHeads.forward``’s explicit fallback path rather than a NaN.
        """
        ctx = obs.get("critic_ctx")
        if ctx is not None:
            ctx = torch.as_tensor(ctx, dtype=torch.float32, device=self.device)
        z_comp_all = obs.get("z_comp_all")
        if z_comp_all is not None:
            z_comp_all = z_comp_all.to(device=self.device)
            return self._call_value_heads(z_comp_all, context=ctx)
        # Legacy / no-encoder path: fall back to placed-component embeddings.
        _, Z_placed, _, _, _ = self._get_policy_inputs(obs)
        return self._call_value_heads(Z_placed, context=ctx)

    def _prepare_obs(self, env, obs: dict) -> dict:
        """Convert env observations to tensors and attach encoder outputs when available."""
        # Convert basic obs to tensors on device for immediate use
        prepared = self._to_tensor_obs(obs)
        if self.encoder is None:
            # No encoder available, store everything on CPU
            return {k: v.cpu() if torch.is_tensor(v) else v for k, v in prepared.items()}

        design = None
        if hasattr(env, "current_design"):
            design = env.current_design()
        elif getattr(env, "state", None) is not None:
            design = env.state.design

        # If we have design data and encoder, use reconstruction format for storage
        if design is not None:
            active_idx = None
            placed_indices: list[int] = []
            if hasattr(env, "current_active_index"):
                active_idx = env.current_active_index()
            elif getattr(env, "state", None) is not None and env.state.step_idx < len(env.state.placement_order):
                active_idx = env.state.placement_order[env.state.step_idx]

            if hasattr(env, "current_placed_indices"):
                placed_indices = list(env.current_placed_indices())
            elif getattr(env, "state", None) is not None:
                placed_indices = list(env.state.placement_order[: env.state.step_idx])

            # If we couldn't get active_idx (e.g. terminal state), attach critic_ctx and return
            if active_idx is None:
                out_term = {k: v.cpu() if torch.is_tensor(v) else v for k, v in prepared.items()}
                out_term["critic_ctx"] = build_critic_context(len(design.get("components", [])), len(placed_indices))
                return out_term

            semantics = env.current_semantics() if hasattr(env, "current_semantics") else None
            node_features = build_node_features(design, semantics=semantics)
            edge_key = (id(env), len(design.get("components", [])), len(design.get("nets", [])))
            edge_index = self._env_edges.get(edge_key)
            if edge_index is None:
                edge_index = build_graph_edges(design)
                self._env_edges[edge_key] = edge_index
            with torch.no_grad(), get_autocast_context(self.device, self.precision):
                # Compute full-design embeddings; store z_comp_all for rollout
                # value inference and compact node_features + edge_index so PPO
                # update can backpropagate through self.encoder.
                z_comp_all, z_star, Z_placed = encode_node_features(
                    node_features, self.encoder, active_idx, placed_indices, edge_index=edge_index
                )
            z_comp_all = z_comp_all.float()
            z_star = z_star.float()
            Z_placed = Z_placed.float()

            F_pair = torch.zeros((len(placed_indices), self.cfg.pair_dim), dtype=torch.float32, device=self.device)
            try:
                from scpt.training.data import build_pair_features

                pair_features = build_pair_features(design, active_idx, placed_indices, semantics=semantics)
                if pair_features.shape[-1] == self.cfg.pair_dim:
                    F_pair = pair_features.to(device=self.device)
                elif pair_features.numel() > 0:
                    cols = min(self.cfg.pair_dim, pair_features.shape[-1])
                    F_pair[:, :cols] = pair_features[:, :cols].to(device=self.device)
            except Exception as exc:
                logger.debug("build_pair_features failed: %s", exc)

            # Store compact CPU tensors (node_features + edge_index enable live encoder gradients)
            out_obs: dict[str, Any] = {
                "active_idx": active_idx,
                "placed_indices": placed_indices,
                "node_features": {k: v.cpu() for k, v in node_features.items()},
                "edge_index": edge_index,
                # Cached no-grad embeddings for rollout action/value sampling
                "z_star": z_star.cpu(),
                "Z_placed": Z_placed.cpu(),
                "z_comp_all": z_comp_all.cpu(),
                "critic_ctx": build_critic_context(len(design.get("components", [])), len(placed_indices)),
                "action_mask": prepared["action_mask"].cpu(),
                "grid_xy": prepared["grid_xy"].cpu(),
                "F_pair": F_pair.cpu(),
                "placed_xy": placed_positions_xy(design, placed_indices),
                "placed_comp_indices": prepared["placed_comp_indices"].cpu(),
            }
            if getattr(self.policy, "use_hpwl_potential", False) and hasattr(env, "compute_current_hpwl_map"):
                hm = env.compute_current_hpwl_map(obs["action_mask"])
                out_obs["hpwl_map"] = torch.from_numpy(hm).to(torch.float16)
            return out_obs
        else:
            # No design data available, fall back to storing tensors on CPU
            return {k: v.cpu() if torch.is_tensor(v) else v for k, v in prepared.items()}
    
    def _to_tensor_obs(self, obs: dict) -> dict:
        """Convert observation to tensors on CPU for storage in buffer."""
        prepared = dict(obs)
        for key, value in obs.items():
            if torch.is_tensor(value):
                # Ensure tensor is on CPU for storage
                prepared[key] = value.cpu()
            elif isinstance(value, np.ndarray):
                tensor = torch.from_numpy(value)
                if tensor.dtype in (torch.float64, torch.float16):
                    tensor = tensor.to(torch.float32)
                prepared[key] = tensor
            elif isinstance(value, (float, int, bool)):
                prepared[key] = torch.tensor(value)
        return prepared

    def _get_placed_xy(self, obs: dict, P: int) -> torch.Tensor | None:
        """Placed-component board coordinates (P, 2) on device, or None."""
        placed_xy = obs.get("placed_xy")
        if placed_xy is None:
            return None
        placed_xy = torch.as_tensor(placed_xy, dtype=torch.float32, device=self.device)
        if placed_xy.shape[0] != P:
            return None
        return placed_xy

    def _get_policy_inputs(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract and prepare policy inputs from observation.

        Handles both legacy format (precomputed tensors) and reconstruction format.

        Returns:
            Tuple of (z_star, Z_placed, F_pair, grid_xy, action_mask) all on self.device
        """
        # Handle both old format (precomputed tensors) and new format (reconstruction data)
        z_star = obs.get("z_star")
        Z_placed = obs.get("Z_placed")
        design = obs.get("design")
        design_json = obs.get("design_json")
        active_idx = obs.get("active_idx")
        placed_indices = obs.get("placed_indices")
        F_pair = obs.get("F_pair")

        # If we have precomputed tensors (old format), use them directly
        if z_star is not None and torch.is_tensor(z_star) and Z_placed is not None and torch.is_tensor(Z_placed):
            # Move to device if needed
            z_star = z_star.to(device=self.device)
            Z_placed = Z_placed.to(device=self.device)
        # If we have reconstruction data (new format), compute tensors on demand
        elif (design is not None or design_json is not None) and active_idx is not None and placed_indices is not None:
            if design is None and design_json is not None:
                design = json.loads(design_json)
            _, z_star, Z_placed = encode_design(design, self.encoder, active_idx, placed_indices)
            # encode_design returns tensors on the encoder's device, which should be self.device
        else:
            # Fallback to defaults
            z_star = torch.zeros(self.cfg.d, dtype=torch.float32, device=self.device)
            Z_placed = torch.zeros(0, self.cfg.d, dtype=torch.float32, device=self.device)

        # Ensure F_pair is on the correct device (move from CPU if needed)
        if F_pair is not None:
            F_pair = F_pair.to(device=self.device)
        else:
            F_pair = torch.zeros(0, self.cfg.pair_dim, dtype=torch.float32, device=self.device)
        grid_xy = obs["grid_xy"]
        action_mask = obs["action_mask"]

        # Move grid_xy and action_mask to device if they are CPU tensors
        if torch.is_tensor(grid_xy) and grid_xy.device != self.device:
            grid_xy = grid_xy.to(device=self.device)
        if torch.is_tensor(action_mask) and action_mask.device != self.device:
            action_mask = action_mask.to(device=self.device)

        return z_star, Z_placed, F_pair, grid_xy, action_mask

    # ------------------------------------------------------------------
    # GAE computation
    # ------------------------------------------------------------------

    def _compute_reward_gae(
        self,
        next_value: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> torch.Tensor:
        """Compute GAE for the reward signal."""
        rewards = torch.tensor(
            [float(r) for r in self.buffer.rewards], dtype=torch.float32, device=self.device
        )
        values = torch.tensor(
            [_to_scalar(v.get("reward", 0.0)) for v in self.buffer.values],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            [float(d) for d in self.buffer.dones], dtype=torch.float32, device=self.device
        )
        return compute_gae(rewards, values, dones, next_value.to(device=self.device), gamma, gae_lambda)
    
    def _compute_constraint_gae(
        self,
        constraint_name: str,
        next_value: torch.Tensor,
        gamma: float,
        gae_lambda: float,
        legal_flags: torch.Tensor,
    ) -> torch.Tensor:
        """Compute GAE for a single constraint signal, masked by legal actions.

        Args:
            legal_flags: (T,) float tensor; 1.0 where the stored action was
                legal (i.e. within the mask), 0.0 otherwise.  Passed in from
                ``_ppo_eal_update`` to avoid recomputing the mask check (N3 fix).

        Returns:
            (T,) tensor of GAE values zeroed at illegal steps.  Std
            normalisation in the caller should be performed over legal entries
            only — see the N1 note in ``_ppo_eal_update``.
        """
        costs_t = torch.tensor(
            [_to_scalar(step.get(constraint_name, 0.0)) for step in self.buffer.costs],
            dtype=torch.float32,
            device=self.device,
        )
        values = torch.tensor(
            [_to_scalar(v.get(constraint_name, 0.0)) for v in self.buffer.values],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            [float(d) for d in self.buffer.dones],
            dtype=torch.float32,
            device=self.device,
        )
        raw_gae = compute_gae(costs_t, values, dones, next_value.to(self.device), gamma, gae_lambda)
        # Weight by legal_flags so illegal actions do not bias constraint advantage expectations
        return raw_gae * legal_flags

    # ------------------------------------------------------------------
    # PPO-EAL update
    # ------------------------------------------------------------------

    def _ppo_eal_update(self) -> dict:
        """Run PPO-EAL update on the current buffer. Returns diagnostics dict."""
        if len(self.buffer) == 0:
            return {"reward_mean": 0.0, "phi_c": {k: 0.0 for k in self.cfg.constraint_names}}

        T = len(self.buffer)

        # ------------------------------------------------------------------
        # Compute legal flags across rollout (once; passed to helpers).
        # ------------------------------------------------------------------
        legal_flags = torch.zeros(T, device=self.device)
        for t, (action, mask) in enumerate(zip(self.buffer.actions, self.buffer.action_masks)):
            mask_cpu = mask.detach().cpu()
            if 0 <= action < len(mask_cpu) and float(mask_cpu[action]) > 0.5:
                legal_flags[t] = 1.0
        legal_count = legal_flags.sum().clamp(min=1.0)

        # ------------------------------------------------------------------
        # Bootstrap value at end of rollout (s_T, falling back to s_{T-1}
        # when the buffer was populated directly in unit tests).
        # ------------------------------------------------------------------
        last_obs = self._last_obs if self._last_obs is not None else self.buffer.obs_list[-1]
        with torch.no_grad():
            last_value_dict = self._compute_value(last_obs)

        gamma = self.cfg.gamma
        lam = self.cfg.gae_lambda

        # ------------------------------------------------------------------
        # Reward GAE  (keep raw for returns, normalized for policy)
        # ------------------------------------------------------------------
        reward_advs_raw = self._compute_reward_gae(
            next_value=last_value_dict["reward"],
            gamma=gamma,
            gae_lambda=lam,
        )
        reward_values = torch.tensor(
            [_to_scalar(v.get("reward", 0.0)) for v in self.buffer.values],
            dtype=torch.float32,
            device=self.device,
        )
        reward_returns = reward_advs_raw + reward_values   # targets for value head
        reward_advs = normalize_advantages(reward_advs_raw)

        # ------------------------------------------------------------------
        # Constraint GAEs + phi_c estimates (constant during policy epochs)
        #
        # Note on scaling invariant (F6):
        # - phi_c_estimates are computed from raw c_adv means (averaged over LEGAL actions)
        #   to drive dual ascent dynamics calibrated to dual_alpha.
        # - In the policy gradient below, constraint advantages are normalized
        #   (unit std) and divided by the constraint count to prevent gradient explosion.
        # ------------------------------------------------------------------
        phi_c_estimates: dict[str, float] = {}
        j_c_pi_k: dict[str, float] = {}
        constraint_applicable: dict[str, bool] = {}
        constraint_advs_dict: dict[str, torch.Tensor] = {}
        constraint_returns: dict[str, torch.Tensor] = {}
        for name in self.cfg.constraint_names:
            next_v = last_value_dict.get(name, torch.tensor(0.0, device=self.device))
            c_advs = self._compute_constraint_gae(name, next_v, gamma, lam, legal_flags)
            constraint_advs_dict[name] = c_advs
            # Constraint critic targets: raw GAE advantages + stored V_c(s_t).
            c_values = torch.tensor(
                [_to_scalar(v.get(name, 0.0)) for v in self.buffer.values],
                dtype=torch.float32,
                device=self.device,
            )
            constraint_returns[name] = c_advs + c_values
            costs_tensor = torch.tensor(
                [_to_scalar(s.get(name, 0.0)) for s in self.buffer.costs],
                device=self.device,
            )
            active_key = f"{name}_active"
            has_active_flags = any(active_key in s for s in self.buffer.costs)
            budget = self.cfg.constraint_budgets.get(name, 0.0)
            if has_active_flags:
                # Sparse domain constraint (e.g. c_decap, c_protection, c_domain_sep):
                # average strictly over active rule instances so per-instance j_c matches
                # expert p90 budgets across all board sizes, and freeze dual ascent on
                # boards where the rule has 0 instances.
                active_flags = torch.tensor(
                    [_to_scalar(s.get(active_key, 0.0)) for s in self.buffer.costs],
                    dtype=torch.float32,
                    device=self.device,
                ) * legal_flags
                active_count = float(active_flags.sum().item())
                if active_count > 0.0:
                    j_c = float((costs_tensor * active_flags).sum().item() / active_count)
                    phi = j_c - budget
                    constraint_applicable[name] = True
                else:
                    j_c = 0.0
                    phi = 0.0
                    constraint_applicable[name] = False
            else:
                j_c = float((costs_tensor * legal_flags).sum() / legal_count)
                phi = j_c - budget
                constraint_applicable[name] = True
            j_c_pi_k[name] = j_c
            phi_c_estimates[name] = phi

        # Pre-normalize constraint advantages for policy gradient.
        #
        # N1 FIX: compute std only over *legal* steps (non-zero entries after
        # masking by legal_flags).  Computing std over the full T-length vector
        # — which has zeros at illegal steps — underestimates the true scale by
        # roughly sqrt(1 / legal_fraction), inflating the effective gradient
        # magnitude for the constraint terms.
        c_advs_norm_dict: dict[str, torch.Tensor] = {}
        legal_mask = legal_flags.bool()
        for cname in self.cfg.constraint_names:
            c_adv_raw = constraint_advs_dict[cname]
            if not constraint_applicable.get(cname, True):
                # Board had zero instances of this rule; avoid noisy critic bias in PG.
                c_advs_norm_dict[cname] = torch.zeros_like(c_adv_raw)
                continue
            # Take std only over entries corresponding to legal actions.
            c_adv_legal = c_adv_raw[legal_mask]
            if c_adv_legal.numel() > 1:
                c_adv_mean = c_adv_legal.mean()
                c_adv_std = c_adv_legal.std().clamp(min=1e-6)
            else:
                c_adv_mean = torch.tensor(0.0, device=self.device)
                c_adv_std = torch.tensor(1.0, device=self.device)
            # Centre + scale over legal entries (same treatment as reward
            # advantages); illegal entries are re-zeroed afterwards.  Without
            # centring, a biased cost critic adds a baseline-free REINFORCE
            # term that just pushes down every sampled action.
            c_advs_norm_dict[cname] = ((c_adv_raw - c_adv_mean) / c_adv_std) * legal_flags

        num_constraints = max(len(self.cfg.constraint_names), 1)

        lambdas_float = self.dual_updater.lambdas
        lambdas = {
            k: torch.tensor(v, device=self.device)
            for k, v in lambdas_float.items()
        }

        old_log_probs = torch.stack(self.buffer.log_probs).detach()

        is_warmup = self._update_count < self.critic_warmup_iters
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl_to_bc = 0.0
        total_approx_kl = 0.0
        total_clip_frac = 0.0
        n_minibatches = 0
        epochs_run = 0
        early_stopped_kl = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # PPO epochs (or critic-only warmup epochs)
        # ------------------------------------------------------------------
        for _ in range(self.cfg.epochs):
            epochs_run += 1
            epoch_approx_kl = 0.0
            epoch_mbs = 0
            indices = torch.randperm(T)
            mb = self.cfg.minibatch_size
            for start in range(0, T, mb):
                idx = indices[start:start + mb]
                self.optimizer.zero_grad()
                batch_size = idx.numel()

                if is_warmup:
                    # Critic-only warmup: fit ValueHeads to real returns before
                    # unfreezing policy/encoder so early advantages aren't noise.
                    batch_graph_readouts = []
                    batch_critic_ctx = []
                    for i_tensor in idx:
                        i = i_tensor.item()
                        obs_i = self.buffer.obs_list[i]
                        z_comp_all = obs_i.get("z_comp_all")
                        if z_comp_all is not None:
                            Z_v = z_comp_all.to(device=self.device)
                        else:
                            _, Z_placed, _, _, _ = self._get_policy_inputs(obs_i)
                            Z_v = Z_placed
                        g = Z_v.mean(dim=0) if Z_v.shape[0] > 0 else torch.zeros(self.cfg.d, device=self.device)
                        batch_graph_readouts.append(g)
                        ctx_i = obs_i.get("critic_ctx")
                        batch_critic_ctx.append(
                            torch.as_tensor(ctx_i, dtype=torch.float32, device=self.device)
                            if ctx_i is not None
                            else torch.zeros(CRITIC_CONTEXT_DIM, dtype=torch.float32, device=self.device)
                        )
                    g_batch = torch.stack(batch_graph_readouts).detach()
                    ctx_batch = torch.stack(batch_critic_ctx)
                    v_preds = self._call_value_heads(g_batch, pre_pooled=True, context=ctx_batch)
                    total_v_loss = 0.5 * (v_preds["reward"] - reward_returns[idx]).pow(2).mean()
                    for cname in self.cfg.constraint_names:
                        total_v_loss = total_v_loss + 0.5 * (v_preds[cname] - constraint_returns[cname][idx]).pow(2).mean()
                    total_v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.value_heads.parameters(), max_norm=0.5)
                    self.optimizer.step()
                    n_minibatches += 1
                    total_value_loss += float(total_v_loss.item())
                    continue

                # ---- Collect and pad batch inputs ----
                batch_z_stars = []
                batch_Z_placed = []
                batch_F_pairs = []
                batch_grid_xys = []
                batch_masks = []
                batch_actions_list = []
                batch_graph_readouts = []
                batch_critic_ctx = []
                batch_placed_xy = []
                batch_ref_lps = []
                batch_hpwl_maps = []
                have_ref_lp = self.kl_coef > 0.0 and len(self.buffer.ref_log_probs) == T
                have_hpwl_map = (
                    getattr(self.policy, "use_hpwl_potential", False)
                    and len(self.buffer.hpwl_maps) == T
                )
                max_P = 0
                
                for i_tensor in idx:
                    i = i_tensor.item()
                    obs_i = self.buffer.obs_list[i]
                    node_features = obs_i.get("node_features")
                    edge_index = obs_i.get("edge_index")
                    active_idx = obs_i.get("active_idx")
                    placed_indices = obs_i.get("placed_indices")

                    if (
                        self.encoder is not None
                        and node_features is not None
                        and active_idx is not None
                        and placed_indices is not None
                    ):
                        # Re-encode with autograd so gradients flow into self.encoder
                        with get_autocast_context(self.device, self.precision):
                            z_comp_all, z_star, Z_placed = encode_node_features(
                                node_features, self.encoder, active_idx, placed_indices, edge_index=edge_index
                            )
                        F_pair = obs_i.get("F_pair")
                        if F_pair is not None:
                            F_pair = F_pair.to(device=self.device)
                        else:
                            F_pair = torch.zeros(0, self.cfg.pair_dim, dtype=torch.float32, device=self.device)
                        Z_v = z_comp_all.float()
                    else:
                        z_star, Z_placed, F_pair, _, _ = self._get_policy_inputs(obs_i)
                        z_comp_all = obs_i.get("z_comp_all")
                        Z_v = z_comp_all.to(device=self.device).float() if z_comp_all is not None else Z_placed.float()

                    # Ensure we use the exact grid/mask stored during rollout
                    grid_xy = self.buffer.grid_xys[i] if i < len(self.buffer.grid_xys) else obs_i["grid_xy"]
                    mask = self.buffer.action_masks[i]
                    if torch.is_tensor(grid_xy) and grid_xy.device != self.device:
                        grid_xy = grid_xy.to(device=self.device)
                    if torch.is_tensor(mask) and mask.device != self.device:
                        mask = mask.to(device=self.device)

                    batch_z_stars.append(z_star)
                    batch_Z_placed.append(Z_placed)
                    batch_F_pairs.append(F_pair)
                    batch_grid_xys.append(grid_xy)
                    batch_masks.append(mask)
                    batch_actions_list.append(self.buffer.actions[i])
                    batch_placed_xy.append(self._get_placed_xy(obs_i, Z_placed.shape[0]))
                    max_P = max(max_P, Z_placed.shape[0])

                    g = Z_v.mean(dim=0) if Z_v.shape[0] > 0 else torch.zeros(self.cfg.d, device=self.device)
                    batch_graph_readouts.append(g)
                    ctx_i = obs_i.get("critic_ctx")
                    batch_critic_ctx.append(
                        torch.as_tensor(ctx_i, dtype=torch.float32, device=self.device)
                        if ctx_i is not None
                        else torch.zeros(CRITIC_CONTEXT_DIM, dtype=torch.float32, device=self.device)
                    )
                    if have_ref_lp:
                        rlp = self.buffer.ref_log_probs[i]
                        if rlp is None:
                            have_ref_lp = False
                        else:
                            batch_ref_lps.append(rlp.to(device=self.device, dtype=torch.float32))
                    if have_hpwl_map:
                        hm = self.buffer.hpwl_maps[i]
                        if hm is None:
                            have_hpwl_map = False
                        else:
                            batch_hpwl_maps.append(hm.to(device=self.device, dtype=torch.float32))
                
                # Stack fixed-size tensors
                z_star_batch = torch.stack(batch_z_stars)
                grid_xy_batch = torch.stack(batch_grid_xys)
                mask_batch = torch.stack(batch_masks)
                actions_batch = torch.tensor(batch_actions_list, device=self.device)
                g_batch = torch.stack(batch_graph_readouts)
                ctx_batch = torch.stack(batch_critic_ctx)
                
                # Pad variable-size Z_placed and F_pair
                kv_mask_batch = None
                placed_xy_batch = None
                have_xy = all(x is not None for x in batch_placed_xy)
                if max_P > 0:
                    Z_padded = []
                    F_padded = []
                    XY_padded = []
                    kv_mask_list = []
                    for zp, fp, xy in zip(batch_Z_placed, batch_F_pairs, batch_placed_xy):
                        P_j = zp.shape[0]
                        pad_len = max_P - P_j
                        if pad_len > 0:
                            zp = torch.nn.functional.pad(zp, (0, 0, 0, pad_len))
                            fp = torch.nn.functional.pad(fp, (0, 0, 0, pad_len))
                            if have_xy:
                                xy = torch.nn.functional.pad(xy, (0, 0, 0, pad_len))
                        Z_padded.append(zp)
                        F_padded.append(fp)
                        if have_xy:
                            XY_padded.append(xy)
                        m = torch.zeros(max_P, dtype=torch.bool, device=self.device)
                        m[P_j:] = True
                        kv_mask_list.append(m)
                    Z_placed_batch = torch.stack(Z_padded)
                    F_pair_batch = torch.stack(F_padded)
                    kv_mask_batch = torch.stack(kv_mask_list)
                    if have_xy:
                        placed_xy_batch = torch.stack(XY_padded)
                    # If all samples have same P, no masking needed
                    if not kv_mask_batch.any():
                        kv_mask_batch = None
                else:
                    Z_placed_batch = torch.zeros(batch_size, 0, self.cfg.d, device=self.device)
                    F_pair_batch = torch.zeros(batch_size, 0, self.cfg.pair_dim, device=self.device)
                
                hpwl_map_batch = (
                    torch.stack(batch_hpwl_maps)
                    if (have_hpwl_map and len(batch_hpwl_maps) == batch_size)
                    else None
                )
                # ---- Batched policy forward (AMP autocast -> fp32 logits/losses) ----
                with get_autocast_context(self.device, self.precision):
                    logits = self.policy(z_star_batch, Z_placed_batch, F_pair_batch,
                                         grid_xy_batch, mask_batch, kv_mask=kv_mask_batch,
                                         placed_xy=placed_xy_batch, hpwl_map=hpwl_map_batch)
                logits = logits.float()
                if torch.isneginf(logits).all(dim=-1).any():
                    infeasible_rows = torch.isneginf(logits).all(dim=-1, keepdim=True)
                    logits = torch.where(infeasible_rows, torch.zeros_like(logits), logits)
                dist = torch.distributions.Categorical(logits=logits)
                lps = dist.log_prob(actions_batch)
                
                old_lps = old_log_probs[idx]
                ratios = (lps - old_lps).exp()
                advs = reward_advs[idx]
                surr = torch.minimum(
                    ratios * advs,
                    torch.clamp(ratios, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * advs,
                )
                
                # Constraint penalty: PPO-clipped surrogate on cost advantages
                # (pessimistic for costs => max instead of min), weighted by λ.
                constraint_pen = torch.zeros(batch_size, device=self.device)
                for cname in self.cfg.constraint_names:
                    c_adv = c_advs_norm_dict[cname][idx]
                    c_surr = torch.maximum(
                        ratios * c_adv,
                        torch.clamp(ratios, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * c_adv,
                    )
                    constraint_pen = constraint_pen + lambdas[cname] * c_surr
                constraint_pen = constraint_pen / num_constraints

                # Optional (1 + mean λ) loss normalization. Disabled by default in v4
                # because dividing (-surr + constraint_pen) by (1 + λ̄) shrinks reward
                # gradients (1 + λ̄)x and implicitly amplifies kl_coef by the same factor,
                # freezing PPO updates when λ saturates. Gradient clipping (max_norm=0.5)
                # + target_kl keep updates bounded while preserving the true 1 : λ trade-off.
                if self.normalize_loss_by_lambda:
                    lam_scale = 1.0 + sum(float(v) for v in lambdas_float.values()) / num_constraints
                    policy_loss = ((-surr + constraint_pen) / lam_scale).mean()
                else:
                    policy_loss = (-surr + constraint_pen).mean()

                # Optional KL-to-BC anchor: keeps PPO tethered to the BC prior
                # while still allowing genuine reward/constraint improvements.
                kl_val = 0.0
                if have_ref_lp and len(batch_ref_lps) == batch_size:
                    ref_lp_batch = torch.stack(batch_ref_lps)
                    log_p = F.log_softmax(logits, dim=-1)
                    p = log_p.exp()
                    legal_kl = (mask_batch > 0.5) & torch.isfinite(log_p) & torch.isfinite(ref_lp_batch)
                    # Replace -inf with 0 BEFORE subtracting so autograd never
                    # differentiates (-inf) - (-inf) = NaN inside torch.where.
                    safe_log_p = torch.where(legal_kl, log_p, torch.zeros_like(log_p))
                    safe_ref_lp = torch.where(legal_kl, ref_lp_batch, torch.zeros_like(ref_lp_batch))
                    safe_p = torch.where(legal_kl, p, torch.zeros_like(p))
                    kl_per_step = (safe_p * (safe_log_p - safe_ref_lp)).sum(dim=-1)
                    kl_to_bc = kl_per_step.clamp(min=0.0).mean()
                    policy_loss = policy_loss + self.kl_coef * kl_to_bc
                    kl_val = float(kl_to_bc.item())

                n_minibatches += 1

                # ---- Batched value forward ----
                # Detach g_batch so large critic MSE spikes (e.g. O(100) on
                # large boards) CANNOT backpropagate into the shared encoder
                # and inflate ||z_star|| (which otherwise swamps Fourier cell
                # features through post-LN and collapses the policy to uniform).
                v_preds = self._call_value_heads(g_batch.detach(), pre_pooled=True, context=ctx_batch)
                v_preds_reward = v_preds["reward"]
                total_v_loss = 0.5 * (v_preds_reward - reward_returns[idx]).pow(2).mean()
                for cname in self.cfg.constraint_names:
                    v_pred_c = v_preds[cname]
                    total_v_loss = total_v_loss + 0.5 * (v_pred_c - constraint_returns[cname][idx]).pow(2).mean()

                # Single backward pass; encoder receives only policy gradients.
                self.scaler.scale(policy_loss + total_v_loss).backward()
                self.scaler.unscale_(self.optimizer)

                # Clip policy, critics, and encoder separately.
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(self.value_heads.parameters(), max_norm=0.5)
                if self.encoder is not None:
                    torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=0.5)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(total_v_loss.item())
                total_entropy += float(dist.entropy().mean().item())
                total_kl_to_bc += kl_val
                # Schulman k3 unbiased non-negative approx-KL estimator: (r - 1) - log(r)
                mb_approx_kl = float(((ratios - 1.0) - (lps - old_lps)).mean().item())
                total_approx_kl += mb_approx_kl
                epoch_approx_kl += mb_approx_kl
                epoch_mbs += 1
                total_clip_frac += float(((ratios - 1.0).abs() > self.cfg.clip_eps).float().mean().item())

            if (
                not is_warmup
                and self.target_kl is not None
                and self.target_kl > 0.0
                and epoch_mbs > 0
                and (epoch_approx_kl / epoch_mbs) > 1.5 * self.target_kl
            ):
                early_stopped_kl = True
                break

        # ------------------------------------------------------------------
        # Optional auxiliary BC anchor step (keeps expert habits from eroding)
        # ------------------------------------------------------------------
        bc_aux_loss = 0.0
        if not is_warmup and self.bc_aux_coef > 0.0 and self._bc_aux_steps:
            bc_aux_loss = self._run_bc_aux_step()

        self._update_count += 1

        # ------------------------------------------------------------------
        # Dual update (once per outer iteration; skipped during critic warmup)
        # ------------------------------------------------------------------
        if not is_warmup:
            self.dual_updater.update(phi_c_estimates, applicable=constraint_applicable)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rewards_arr = np.asarray(self.buffer.rewards, dtype=np.float32)
        reward_mean = float(rewards_arr.mean()) if rewards_arr.size > 0 else 0.0
        denom = max(n_minibatches, 1)

        return {
            "reward_mean": reward_mean,
            "phi_c": phi_c_estimates,
            "j_c": j_c_pi_k,           # raw per-step cost mean (should be small)
            "c_adv_mean": {             # GAE advantage mean per constraint
                name: float((constraint_advs_dict[name] * legal_flags).sum() / legal_count)
                for name in self.cfg.constraint_names
            },
            # Means over all PPO minibatches (previously these were sums over
            # epochs * minibatches, inflating the plotted scale ~32x).
            "policy_loss": float(total_policy_loss / denom),
            "value_loss": float(total_value_loss / denom),
            "entropy": float(total_entropy / denom),
            "kl_to_bc": float(total_kl_to_bc / denom),
            "bc_aux_loss": float(bc_aux_loss),
            "approx_kl": float(total_approx_kl / denom),
            "clip_frac": float(total_clip_frac / denom),
            "epochs_run": int(epochs_run),
            "early_stopped_kl": bool(early_stopped_kl),
            "rollout_steps": int(T),
            "critic_warmup": is_warmup,
            "lambdas": self.dual_updater.lambdas,
            "episode_returns": list(self._episode_returns),
            "completed_episodes": list(self._completed_episodes),
        }
