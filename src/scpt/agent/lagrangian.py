"""Momentum dual updater for PPO-EAL's Lagrangian.

The dual variables (λ) enforce soft constraints via the augmented-Lagrangian
method. After each PPO update we:
1. Compute the constraint violation `phi_c_i` for each constraint (the
   expected advantage under the current policy, shifted by the budget).
2. Smooth `phi_c_i` with an EMA to damp oscillation.
3. Ascend λ in the direction of the smoothed violation, clamped to [0, ∞).

One `MomentumDualUpdater` instance per training run. State persists across
outer updates — the λ trajectory is accumulated over the whole run, not
reset per iteration.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MomentumDualUpdater:
    """Momentum-smoothed dual ascent for Lagrangian multipliers.

    Attributes:
        constraint_names: ordered list of constraint names (must match the
            keys in `phi_c_by_name` passed to `update`).
        alpha: learning rate for the dual ascent step (scalar float or
            per-constraint dict ``{constraint_name: float}``).
        ema_decay: EMA smoothing coefficient for phi_c. 0 = no smoothing
            (raw phi), 0.99 = very heavy smoothing. 0.9 is a reasonable default.
        max_lambda: upper clamp on every λ_i (prevents runaway multiplier growth
            from squashing the reward gradient).
    """
    constraint_names: list[str]
    alpha: float | dict[str, float]
    ema_decay: float
    max_lambda: float = 100.0
    _lambdas: dict[str, float] = field(default_factory=dict)
    _ema: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for n in self.constraint_names:
            self._lambdas.setdefault(n, 0.0)
            self._ema.setdefault(n, 0.0)

    def _alpha_for(self, name: str) -> float:
        if isinstance(self.alpha, dict):
            return float(self.alpha.get(name, self.alpha.get("default", 1.0)))
        return float(self.alpha)

    def update(
        self,
        phi_c_by_name: dict[str, float],
        applicable: dict[str, bool] | None = None,
    ) -> dict[str, float]:
        """Apply one dual-ascent step. Returns the updated λ values.

        Each applicable constraint's update:
            ema_i = decay * ema_i + (1 - decay) * phi_c_i
            lambda_i = clamp(lambda_i + alpha_i * ema_i, 0, max_lambda)

        When ``applicable`` is provided and ``applicable.get(n, True)`` is
        False (e.g. a rollout on a board with zero protection parts or decaps),
        both ``_ema[n]`` and ``_lambdas[n]`` remain frozen so non-applicable
        boards do not falsely decay λ toward 0.
        """
        out: dict[str, float] = {}
        for n in self.constraint_names:
            if applicable is not None and not applicable.get(n, True):
                out[n] = self._lambdas[n]
                continue
            phi = phi_c_by_name.get(n, 0.0)
            self._ema[n] = self.ema_decay * self._ema[n] + (1.0 - self.ema_decay) * phi
            step_alpha = self._alpha_for(n)
            self._lambdas[n] = max(0.0, min(self.max_lambda, self._lambdas[n] + step_alpha * self._ema[n]))
            out[n] = self._lambdas[n]
        return out

    @property
    def lambdas(self) -> dict[str, float]:
        """Read-only snapshot of current λ values."""
        return dict(self._lambdas)
