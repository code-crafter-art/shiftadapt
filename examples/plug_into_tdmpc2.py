"""Minimal drop-in snippet: plugging ShiftAdapt (GP-Dual-MAP) into a TD-MPC2 MPPI planner."""

import torch
from shiftadapt import ShiftAdapter, simnorm_proj


def build_tdmpc2_adapter(wm, device: torch.device, simnorm_dim: int = 8) -> ShiftAdapter:
    """Create a ShiftAdapter matched to TD-MPC2's H=3 planner & SimNorm manifold."""
    return ShiftAdapter(
        action_dim=wm.action_dim,
        device=device,
        window_size=500,
        horizon=3,
        manifold_proj=lambda z: simnorm_proj(z, simnorm_dim=simnorm_dim),
    )


@torch.no_grad()
def adapted_mppi_rollout_value(wm, adapter: ShiftAdapter, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Evaluate H-step MPPI trajectory batch (H, N, d_a) through frozen TD-MPC2 + GP-Dual-MAP.

    Note: Both dynamics `wm.next` and reward/terminal-Q receive the transported action
    `a_eff = adapter.transport_action(a_t)` for action-consistent value estimation.
    """
    horizon = actions.shape[0]
    z = z0.unsqueeze(0).expand(actions.shape[1], -1)
    ret, discount = torch.zeros(actions.shape[1], device=z.device), 1.0
    for t in range(horizon):
        a_eff = adapter.transport_action(actions[t])
        ret = ret + discount * wm.reward(z, a_eff).squeeze(-1)
        z = adapter.predict(wm.next, z, actions[t])
        discount *= wm.discount
    # Terminal value under transported nominal policy action
    a_term = adapter.transport_action(wm.pi(z)[0])
    return ret + discount * wm.Q(z, a_term, return_type="avg").squeeze(-1)
