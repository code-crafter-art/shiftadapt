"""5-second CPU/GPU quickstart: adapt a frozen world model under 90-deg rotation + nonlinear drift."""

import torch
import torch.nn as nn

from shiftadapt import ShiftAdapter


def main() -> None:
    torch.manual_seed(0)
    z_dim, a_dim = 32, 4

    # 1. Any pre-trained, 100% frozen world model F_theta(z, a) -> z'
    dynamics = nn.Sequential(nn.Linear(z_dim + a_dim, 64), nn.Tanh(), nn.Linear(64, z_dim))
    for p in dynamics.parameters():
        p.requires_grad_(False)
    wm_next = lambda z, a: dynamics(torch.cat([z, a], dim=-1))

    # 2. Unknown test-time dynamics shift: 90-deg wrist rotation + state-dependent damping drift
    w_shift = torch.eye(a_dim)
    w_shift[0, 0], w_shift[0, 1] = 0.0, -1.0
    w_shift[1, 0], w_shift[1, 1] = 1.0, 0.0
    real_next = lambda z, a: wm_next(z, a @ w_shift.T) + 0.15 * torch.sin(z) + 0.08

    # 3. Plug in ShiftAdapt (20 learnable scalars + 0-param closed-form GP)
    adapter = ShiftAdapter(action_dim=a_dim, window_size=200, horizon=3)

    z = torch.randn(z_dim) * 0.5
    for step in range(1, 101):
        a = torch.empty(a_dim).uniform_(-1.0, 1.0)
        z_next = real_next(z, a)
        adapter.observe(z, a, z_next)
        if step % 5 == 0:
            adapter.update(wm_next)
        z = z_next

    # 4. Compare out-of-sample 1-step prediction error (Frozen vs GP-Dual-MAP)
    z_val = torch.randn(64, z_dim) * 0.5
    a_val = torch.empty(64, a_dim).uniform_(-1.0, 1.0)
    z_gt = real_next(z_val, a_val)

    mse_frozen = (wm_next(z_val, a_val) - z_gt).pow(2).mean().item()
    mse_ours = (adapter.predict(wm_next, z_val, a_val) - z_gt).pow(2).mean().item()
    diag = adapter.diagnostics()
    print(f"Frozen 1-step MSE      : {mse_frozen:.6f}")
    print(f"ShiftAdapt 1-step MSE  : {mse_ours:.6f} ({(1.0 - mse_ours / mse_frozen) * 100:.1f}% reduction)")
    print(f"Recovered ||W - W*||_F : {(adapter.W.detach() - w_shift).norm().item():.4f}")
    print(f"Adapter diagnostics    : {diag}")


if __name__ == "__main__":
    main()
