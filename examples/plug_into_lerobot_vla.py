"""5-in-1 drop-in example using ONE unified `ShiftAdapter.from_rollout(states, actions, next_states)` API.

Demonstrates the exact same 2-line setup across all 5 standard robot interfaces (NumPy native):
  1. 3D delta end-effector policy (`pi0.5`, `SmolVLA`, Reactive RL)
  2. Batched action chunks `(H, d_a)`
  3. Absolute-target policy (`q_target`, e.g., `PushT` Diffusion Policy)
  4. Full 6-DOF `SE(3)` dual-block (`2 x 3D = 96 Bytes`)
  5. 14-DOF position-servo arm (`ALOHA ACT` / `SO-100` / Dynamixel)
"""

from __future__ import annotations

import numpy as np
from shiftadapt import ShiftAdapter


def main() -> None:
    rng = np.random.default_rng(0)
    b0 = np.eye(3, dtype=np.float32) * 0.015
    a_nom = rng.uniform(-1.0, 1.0, size=(100, 3)).astype(np.float32)
    s_nom = np.cumsum(a_nom @ b0.T, axis=0) - (a_nom @ b0.T)
    w_rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    # 1 & 2. Delta + Action-Chunk `(16, 3)` — auto-detects delta mode!
    adapter = ShiftAdapter.from_rollout(s_nom, a_nom, s_nom + a_nom @ b0.T)
    eef = np.zeros(3, dtype=np.float32)
    for _ in range(90):
        chunk_send = adapter.act(rng.uniform(-0.5, 0.5, size=(16, 3)).astype(np.float32), state=eef)
        eef = eef + (chunk_send[0] @ w_rot90.T) @ b0.T
    print(f"[Delta + Chunk(16,3)] mode={adapter.mode} | ||W-W*||_F = {np.linalg.norm(adapter.W.detach().numpy() - w_rot90):.4f}")

    # 3. Absolute-target policy (`mode="absolute"`)
    q_nom = s_nom + rng.uniform(-0.4, 0.4, size=(100, 3)).astype(np.float32)
    ad_abs = ShiftAdapter.from_rollout(s_nom, q_nom, s_nom + (q_nom - s_nom) @ b0.T, mode="absolute")
    pos = np.zeros(3, dtype=np.float32)
    for _ in range(90):
        q_send = ad_abs.act(pos + rng.uniform(-0.4, 0.4, size=3).astype(np.float32), state=pos)
        pos = pos + ((q_send - pos) @ w_rot90.T) @ b0.T
    print(f"[Absolute q_target  ] mode={ad_abs.mode} | ||W-W*||_F = {np.linalg.norm(ad_abs.W.detach().numpy() - w_rot90):.4f}")

    # 4. Full 6-DOF SE(3): pair two 3D adapters (96 Bytes total)
    pos_ad = ShiftAdapter.from_rollout(s_nom, a_nom, s_nom + a_nom @ b0.T)
    rot_ad = ShiftAdapter.from_rollout(s_nom, a_nom, s_nom + a_nom @ b0.T)
    assert pos_ad.action_dim == 3 and rot_ad.action_dim == 3
    print("[Full 6-DOF SE(3)   ] 2 x ShiftAdapter(3) = 96 Bytes")

    # 5. PD Position Servo (`ALOHA ACT` / `SO-100`): SAME `from_rollout(s, a, s_next)` call!
    b_pd = np.array([0.15, 0.35, 0.35, 0.25, 0.35, 0.90], dtype=np.float32)
    q_cur_log, q_cmd_log, q_nxt_log = [], [], []
    q = np.zeros(6, dtype=np.float32)
    for _ in range(100):
        q_cmd = rng.uniform(-0.6, 0.6, size=6).astype(np.float32)
        q_nxt = q + b_pd * (q_cmd - q)
        q_cur_log.append(q.copy()); q_cmd_log.append(q_cmd.copy()); q_nxt_log.append(q_nxt.copy())
        q = q_nxt
    ad_arm = ShiftAdapter.from_rollout(np.stack(q_cur_log), np.stack(q_cmd_log), np.stack(q_nxt_log), mode="pd")

    c_slip = np.array([0.18, -0.15, 0.14, -0.16, 0.12, -0.12], dtype=np.float32)
    q = np.zeros(6, dtype=np.float32)
    for _ in range(140):
        q_send = ad_arm.act(rng.uniform(-0.6, 0.6, size=6).astype(np.float32), state=q)
        q = q + b_pd * ((q_send + c_slip) - q)
    print(f"[PD Position Servo  ] mode={ad_arm.mode} | ||c-c*||_2 = {np.linalg.norm(ad_arm.c.detach().numpy() - c_slip):.4f} (168 Bytes / arm)")


if __name__ == "__main__":
    main()
