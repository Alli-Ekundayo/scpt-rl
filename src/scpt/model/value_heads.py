"""Value heads for PPO-EAL: 1 reward critic + N constraint critics.

All critics share the same input embedding (`z_comp`, typically the mean-
pooled GNN output over the design graph) but use SEPARATE linear heads.

Why not a shared MLP? Constraint critics shouldn't fight the reward
critic's representation — separate heads let each critic learn its own
projection of z without gradient interference. Empirically (per the spec's
diagnostic §3.5), if early-quartile critic loss is materially worse than
late-quartile, that's the signal to promote the deferred `[GRAPH]` virtual
node rather than fiddling with head sharing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

CRITIC_CONTEXT_DIM = 4


def build_critic_context(total_comps: int, placed_count: int) -> torch.Tensor:
    """Compact 4-dim board-scale / episode-progress context for ValueHeads.

    Mean-pooling node embeddings discards component count N and episode progress,
    making a 4-component board (return ≈ -1.5) look indistinguishable from a
    259-component board (return ≈ -80).  Passing explicit remaining-step and
    board-size features lets one critic predict returns accurately across all
    board sizes without warping the shared encoder.
    """
    n_total = max(int(total_comps), 0)
    n_placed = max(0, min(int(placed_count), n_total))
    remaining = max(n_total - n_placed, 0)
    placed_frac = (n_placed / n_total) if n_total > 0 else 0.0
    return torch.tensor(
        [
            remaining / 100.0,
            math.log1p(remaining) / 5.0,
            placed_frac,
            math.log1p(n_total) / 5.0,
        ],
        dtype=torch.float32,
    )


class ValueHeads(nn.Module):
    """1 reward critic + N constraint critics over a shared z_comp + progress context.

    Args:
        d: dimension of the input embedding z_comp (last dim).
        constraint_names: ordered list of constraint names matching the keys
            in the `phi_c_by_name` dict passed to `MomentumDualUpdater`.
        ctx_dim: dimension of optional episode-progress / board-scale context
            concatenated to the pooled graph readout (default 4).
    """
    def __init__(self, d: int, constraint_names: list[str], ctx_dim: int = CRITIC_CONTEXT_DIM):
        super().__init__()
        self.d = d
        self.ctx_dim = int(ctx_dim)
        self.constraint_names = list(constraint_names)
        in_dim = d + self.ctx_dim
        self.reward_critic = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )
        self.constraint_critics = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(in_dim, d),
                nn.ReLU(),
                nn.Linear(d, 1),
            )
            for name in constraint_names
        })
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialization (sqrt(2) hidden gain, 1.0 output gain)."""
        for head in [self.reward_critic, *self.constraint_critics.values()]:
            linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
            for idx, m in enumerate(linears):
                gain = 1.0 if idx == len(linears) - 1 else math.sqrt(2.0)
                nn.init.orthogonal_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Backward compatibility: legacy checkpoints saved with ctx_dim=0 have
        # first-layer weight shape (d, d) instead of (d, d + ctx_dim).
        if self.ctx_dim > 0:
            head_prefixes = [f"{prefix}reward_critic.0.weight"] + [
                f"{prefix}constraint_critics.{name}.0.weight"
                for name in self.constraint_names
            ]
            for key in head_prefixes:
                w = state_dict.get(key)
                if w is not None and w.ndim == 2 and w.shape[1] == self.d:
                    pad = w.new_zeros((w.shape[0], self.ctx_dim))
                    state_dict[key] = torch.cat([w, pad], dim=1)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        z_comp: torch.Tensor,
        pre_pooled: bool = False,
        context: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Graph-level readout (mean-pool v1) + optional context → separate critic values.

        Args:
            z_comp: (N, d) per-node embeddings from the GNN encoder, or
                (B, d) / (d,) when ``pre_pooled=True``.
            pre_pooled: If True, indicates z_comp is already pooled (B, d) or (d,).
            context: Optional (..., ctx_dim) board-scale / progress features.
                Defaults to zeros when omitted.

        Returns:
            dict mapping "reward" + each constraint name → scalar (or (B,)) tensor.
        """
        if pre_pooled:
            g = z_comp
        else:
            if z_comp.shape[0] == 0:
                g = torch.zeros(self.d, device=z_comp.device, dtype=z_comp.dtype)
            else:
                g = z_comp.mean(dim=0)  # (d,) graph-level readout
        if self.ctx_dim > 0:
            if context is None:
                ctx = g.new_zeros((*g.shape[:-1], self.ctx_dim))
            else:
                ctx = context.to(device=g.device, dtype=g.dtype)
                if ctx.dim() < g.dim():
                    ctx = ctx.expand(*g.shape[:-1], self.ctx_dim)
            inp = torch.cat([g, ctx], dim=-1)
        else:
            inp = g
        out = {"reward": self.reward_critic(inp).squeeze(-1)}
        for name, head in self.constraint_critics.items():
            out[name] = head(inp).squeeze(-1)
        return out
