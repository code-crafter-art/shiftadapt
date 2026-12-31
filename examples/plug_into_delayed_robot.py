"""Pure-PyTorch simulated control-loop template with transport lag (`action_delay`) & variable `dt`.

No ROS2/rclpy dependency required; models typical 1-step bus latency and loop timing jitter:
  1. Pre-flight nominal Jacobian check (`kin.r2 >= 0.70`, `kin.cond < 10.0`)
  2. Handling 1-frame transport lag (`action_delay=1`)
  3. Normalizing variable wall-clock loop timing (`dt = loop_dt / nominal_dt`)
  4. Shadow dry-run verification (`dW == 0.0` on a healthy robot before enabling live pullback)
"""

from __future__ import annotations

from collections import deque
import math
import torch
from shiftadapt import LinearKinematics, ShiftAdapter


def main() -> None:
    torch.manual_seed(42)
    nominal_dt = 0.05  # 20 Hz control loop
    b0_true = torch.eye(3) * 0.012

    # 1. Fit nominal kinematics once from ~15 s of clean teleop / replay motion
    a_clean = torch.empty(120, 3).uniform_(-0.8, 0.8)
    dx_clean = a_clean @ b0_true.T + 0.00015 * torch.randn(120, 3)
    kin = LinearKinematics.from_nominal_rollout(a_clean, dx_clean)
    print(f"[Pre-Flight] Nominal B0: R^2={kin.r2:.3f}, cond={kin.cond:.2f}")
    assert kin.r2 is not None and kin.r2 >= 0.70 and kin.cond < 10.0

    # 2. Shadow dry-run on healthy robot (observe & update WITHOUT sending pullback!)
    shadow = ShiftAdapter(action_dim=3, window_size=500, horizon=1, action_delay=1)
    hw_pipe = deque([torch.zeros(3)])
    eef = torch.zeros(3)
    for t in range(120):
        a_cmd = torch.empty(3).uniform_(-0.7, 0.7)
        dt_ratio = float(0.80 + 0.40 * torch.rand(()).item())  # +/-20% ROS2 jitter
        hw_pipe.append(a_cmd)
        a_exec = hw_pipe.popleft()
        eef_next = eef + dt_ratio * (a_exec @ b0_true.T + 0.00015 * torch.randn(3))
        shadow.observe(eef, a_cmd, eef_next, dt=dt_ratio)
        eef = eef_next
        if t >= 15 and t % 5 == 0:
            shadow.update(kin)
    print(f"[Shadow Dry-Run] Healthy robot dW={shadow.diagnostics()['w_delta_fro']:.4f} (expected 0.0000)")
    assert shadow.diagnostics()["w_delta_fro"] == 0.0

    # 3. Live ROS2 deployment under 1-frame USB lag + variable dt + 1.8x faster controller + 45-deg yaw
    c45 = math.cos(math.pi / 4.0)
    w_real = 1.8 * torch.tensor([[c45, -c45, 0.0], [c45, c45, 0.0], [0.0, 0.0, 1.0]])
    live = ShiftAdapter(action_dim=3, window_size=500, horizon=1, action_delay=1)
    hw_pipe = deque([torch.zeros(3)])
    eef = torch.zeros(3)
    for t in range(160):
        a_des = torch.empty(3).uniform_(-0.4, 0.4)
        a_send = live.pullback(a_des) if t >= 15 else a_des
        actual_dt = nominal_dt * float(0.75 + 0.50 * torch.rand(()).item())
        dt_ratio = actual_dt / nominal_dt
        hw_pipe.append(a_send)
        a_exec = hw_pipe.popleft()
        eef_next = eef + dt_ratio * ((a_exec @ w_real.T) @ b0_true.T)
        live.observe(eef, a_send, eef_next, dt=dt_ratio)
        eef = eef_next
        if t >= 15 and t % 5 == 0:
            live.update(kin)

    err = float((live.W.detach() - w_real).norm().item())
    print(f"[Live ROS2 lag=1 + jitter + 1.8x + 45deg] ||W - W*||_F = {err:.4f}, max_sv = {live.diagnostics()['w_max_sv']:.2f}")
    assert err < 0.08


if __name__ == "__main__":
    main()
