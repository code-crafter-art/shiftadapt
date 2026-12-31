"""Minimal drop-in snippet: plugging ShiftAdapt (GP-Dual-MAP) into Euclidean visual WMs (DINO-WM / LeWM)."""

import torch
from shiftadapt import ShiftAdapter


def build_visual_wm_adapter(action_dim: int, device: torch.device) -> ShiftAdapter:
    """Create a ShiftAdapter for 1-step Euclidean visual world models (DINO-WM / LeWM).

    Uses the exact same unified `1 + K_RBF` kernel with zero extra switches:
    - `manifold_proj=None` (Euclidean patch/latent space)
    - `horizon=1` (1-step visual transition model)
    - `window_size=25` (matched to 10-12 macro-step visual planning horizons)
    """
    return ShiftAdapter(
        action_dim=action_dim,
        device=device,
        window_size=25,
        horizon=1,
        manifold_proj=None,
    )


@torch.no_grad()
def adapted_cem_rollout(wm_next, adapter: ShiftAdapter, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Roll out candidate action sequences (N, H, d_a) using frozen visual WM + GP-Dual-MAP."""
    z = z0.expand(actions.shape[0], *z0.shape[1:])
    for t in range(actions.shape[1]):
        z = adapter.predict(wm_next, z, actions[:, t])
    return z
