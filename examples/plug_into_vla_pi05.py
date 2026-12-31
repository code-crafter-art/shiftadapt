"""Drop-in example: adapt a frozen VLA (benchmarked on pi0.5 & SmolVLA) with 48 bytes & ~1.9 ms CPU.

Demonstrates unified `ShiftAdapter` (GP-Dual-MAP) + `LinearKinematics` under an arbitrary 3D SO(3) camera/wrist
rotation + anisotropic wear + 3D bias + contact stalls + 5% sensor spikes + batched `(H, 3)` chunks.
"""

import math
import time
import torch

from shiftadapt import LinearKinematics, ShiftAdapter


def euler_so3(yaw_deg: float, pitch_deg: float, roll_deg: float) -> torch.Tensor:
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    rz = torch.tensor([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = torch.tensor([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def main() -> None:
    torch.manual_seed(0)

    # 1. Fit frozen nominal kinematics B0 once from ~15s of clean motion & check pre-flight health
    b0_true = torch.diag(torch.tensor([0.012, 0.012, 0.012]))
    a_clean = torch.empty(120, 3).uniform_(-1.0, 1.0)
    dx_clean = a_clean @ b0_true.T + 0.0002 * torch.randn(120, 3)
    kinematics = LinearKinematics.from_nominal_rollout(a_clean, dx_clean)
    assert kinematics.r2 is not None and kinematics.r2 >= 0.70 and kinematics.cond < 10.0

    # 2. Real-world 3D compound shift: arbitrary 3D SO(3) + anisotropic wear + 3D bias
    w_true = torch.diag(torch.tensor([0.78, 0.68, 0.86])) @ euler_so3(37.4, -14.8, 11.2)
    c_true = torch.tensor([0.14, -0.16, 0.05])

    # 3. Unified GPDualMAP plugin (12 scalars = 48 bytes; zero lr; ~1.9 ms float64 EM-IRLS)
    plugin = ShiftAdapter(action_dim=3, window_size=300, horizon=1, action_delay=0)
    eef = torch.zeros(3)

    t_ms = []
    for step in range(1, 201):
        a_vla = torch.empty(3).uniform_(-0.6, 0.6)
        a_send = plugin.pullback(a_vla) if step > 15 else a_vla

        # Physical hardware distortion + 30% drawer/table contact stalls + 5% tracking spikes
        if step % 3 == 0:
            dx_obs = torch.zeros(3)
        else:
            dx_obs = (a_send @ w_true.T + c_true) @ b0_true.T + 0.0003 * torch.randn(3)
            if step % 20 == 0:
                dx_obs = dx_obs + 0.03 * torch.randn(3)

        eef_next = eef + dx_obs
        plugin.observe(eef, a_send, eef_next)
        eef = eef_next

        if step >= 15 and step % 10 == 0:
            t0 = time.perf_counter()
            plugin.update(kinematics)
            t_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Verify recovered 3D distortion & batched (H=16, 3) action-chunk pullback error
    a_chunk = torch.empty(16, 3).uniform_(-0.5, 0.5)
    err_frozen = ((a_chunk @ w_true.T + c_true) - a_chunk).norm(dim=-1).mean().item()
    a_corr = plugin.pullback(a_chunk)
    err_ours = ((a_corr @ w_true.T + c_true) - a_chunk).norm(dim=-1).mean().item()
    print(f"Nominal B0 pre-flight  : R^2={kinematics.r2:.3f}, cond={kinematics.cond:.2f}")
    print(f"Mean CPU adapt time    : {sum(t_ms) / len(t_ms):.3f} ms (zero learning rate, zero Adam)")
    print(f"Recovered ||W - W*||_F : {(plugin.W.detach() - w_true).norm().item():.4f}")
    print(f"Recovered ||c - c*||_2 : {(plugin.c.detach() - c_true).norm().item():.4f}")
    print(f"Chunk(16,3) track err  : Frozen={err_frozen:.4f} -> Ours (48 Bytes)={err_ours:.4f}")


if __name__ == "__main__":
    main()
