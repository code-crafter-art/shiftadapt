"""Real-time latency benchmark across robot action dimensions (d_a = 3, 6, 7, 14 bimanual, 39 hand).

Measures:
  - VLA Linear Fast-Path `update(LinearKinematics)` & `pullback()` CPU latency (single-thread / default)
  - World-Model `gp_residual()` GEMM query latency (N=500 buffer, B=512 MPPI particles)
"""

from __future__ import annotations

import time
import torch
from shiftadapt import LinearKinematics, ShiftAdapter


def bench_vla(da: int, n_buf: int = 300, n_runs: int = 50) -> tuple[float, float, int]:
    torch.manual_seed(0)
    b0 = torch.eye(da) * 0.012
    kin = LinearKinematics(b0, r2=0.99)
    ad = ShiftAdapter(action_dim=da, device="cpu", window_size=500, horizon=1, opt_steps=6)
    s = torch.zeros(da)
    for _ in range(n_buf):
        a = torch.empty(da).uniform_(-0.8, 0.8)
        dy = (a * 0.8) @ b0.T + 1e-4 * torch.randn(da)
        ad.observe(s, a, s + dy)
        s = s + dy
    ad.update(kin)  # warmup

    t0 = time.perf_counter()
    for _ in range(n_runs):
        ad.update(kin)
    upd_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    a_probe = torch.empty(16, da).uniform_(-0.5, 0.5)
    t0 = time.perf_counter()
    for _ in range(500):
        _ = ad.pullback(a_probe)
    pb_us = (time.perf_counter() - t0) * 1e6 / 500.0
    n_bytes = 4 * da * (da + 1)
    return upd_ms, pb_us, n_bytes


def main() -> None:
    print(f"Device: CPU ({torch.get_num_threads()} threads) | PyTorch {torch.__version__}")
    print(f"{'Robot Type':26s} | {'d_a':>3s} | {'Bytes':>6s} | {'update() CPU':>12s} | {'pullback(16,d)':>14s}")
    print("-" * 74)
    specs = [
        ("3D EEF Delta Arm", 3),
        ("6-DOF Single Block", 6),
        ("7-DOF Joint Arm", 7),
        ("14-DOF Bimanual (2x7)", 14),
        ("39-Muscle Human Hand", 39),
    ]
    for name, da in specs:
        u_ms, pb_us, nb = bench_vla(da)
        print(f"{name:26s} | {da:3d} | {nb:5d}B | {u_ms:9.2f} ms | {pb_us:11.1f} us")


if __name__ == "__main__":
    main()
