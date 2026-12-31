"""Drop-in wrapper for HuggingFace LeRobot policies (`pi0.5`, `SmolVLA`, `DiffusionPolicy`, `ACTPolicy`).

Wraps any frozen policy exposing `.select_action(batch)` and `.reset()` without modifying its weights:
  - Supports single-arm delta / absolute-target policies (e.g. `pi0.5`, `SmolVLA`, `DiffusionPolicy`)
  - Supports multi-block robots (e.g. 6-DOF `SE(3)` `2x3D` or 14-DOF bimanual `ALOHA ACT` `2x6D` with passthrough grippers)

Run standalone on CPU with a mock LeRobot policy:
    python examples/wrap_lerobot_policy.py
"""

from __future__ import annotations

from typing import Callable, Sequence
import numpy as np
import torch

from shiftadapt import ShiftAdapter


class ShiftAdaptLeRobotPolicy:
    """Thin wrapper around any frozen LeRobot `PreTrainedPolicy` (`.select_action` + `.reset`).

    Pass one `(indices, adapter)` pair per independent kinematic block (e.g., `[(slice(0, 3), ad)]`
    for 3D EEF control, or `[(slice(0, 6), ad_left), (slice(7, 13), ad_right)]` for 14-DOF ALOHA).
    Indices not listed (such as grippers) pass through untouched.
    """

    def __init__(
        self,
        policy,
        blocks: Sequence[tuple[slice | list[int], ShiftAdapter]],
        state_key: str = "observation.state",
        preprocessor: Callable | None = None,
        postprocessor: Callable | None = None,
    ) -> None:
        self.policy = policy
        self.blocks = list(blocks)
        self.state_key = state_key
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        for _, ad in self.blocks:
            ad.new_episode()

    @torch.no_grad()
    def select_action(self, obs: dict, state: np.ndarray | torch.Tensor | None = None, dt: float | None = None) -> np.ndarray:
        """Predict frozen policy action and apply ShiftAdapt online per kinematic block."""
        raw_state = obs[self.state_key] if state is None else state
        s_np = raw_state.detach().cpu().numpy().reshape(-1) if isinstance(raw_state, torch.Tensor) else np.asarray(raw_state, dtype=np.float32).reshape(-1)

        batch = self.preprocessor(obs) if self.preprocessor is not None else obs
        a_out = self.policy.select_action(batch)
        if self.postprocessor is not None:
            a_out = self.postprocessor(a_out)
        a_np = a_out.detach().cpu().numpy().reshape(-1).astype(np.float32).copy()

        for idx, ad in self.blocks:
            a_np[idx] = ad.act(a_np[idx], state=s_np[idx], dt=dt)
        return a_np


def main() -> None:
    """Zero-dependency CPU smoke test mirroring a 14-DOF bimanual LeRobot ACT control loop."""
    rng = np.random.default_rng(0)
    b_pd = np.array([0.14, 0.32, 0.34, 0.24, 0.30, 0.95], dtype=np.float32)

    # 1. Calibrate left & right 6-DOF PD position-servo blocks from one clean rollout
    q_home = np.zeros(14, dtype=np.float32)
    q_cur_log, q_cmd_log, q_nxt_log = [], [], []
    q = q_home.copy()
    for _ in range(120):
        q_cmd = rng.uniform(-0.6, 0.6, size=14).astype(np.float32)
        q_nxt = q.copy()
        q_nxt[0:6] = q[0:6] + b_pd * (q_cmd[0:6] - q[0:6])
        q_nxt[7:13] = q[7:13] + b_pd * (q_cmd[7:13] - q[7:13])
        q_cur_log.append(q.copy())
        q_cmd_log.append(q_cmd.copy())
        q_nxt_log.append(q_nxt.copy())
        q = q_nxt
    qc, qm, qn = np.stack(q_cur_log), np.stack(q_cmd_log), np.stack(q_nxt_log)

    # 2. Wrap policy in 3 lines (grippers idx 6 and 13 pass through untouched)
    ad_l = ShiftAdapter.from_rollout(qc[:, 0:6], qm[:, 0:6], qn[:, 0:6], mode="pd")
    ad_r = ShiftAdapter.from_rollout(qc[:, 7:13], qm[:, 7:13], qn[:, 7:13], mode="pd")

    class MockFrozenACT:
        def reset(self) -> None:
            pass

        def select_action(self, obs: dict) -> torch.Tensor:
            return torch.from_numpy(rng.uniform(-0.5, 0.5, size=(1, 14)).astype(np.float32))

    wrapped = ShiftAdaptLeRobotPolicy(
        policy=MockFrozenACT(),
        blocks=[(slice(0, 6), ad_l), (slice(7, 13), ad_r)],
    )
    wrapped.reset()

    # 3. Run under slipped encoder zero-point offset (+/-0.15 rad on both arms)
    offset = np.array([0.15, -0.14, 0.12, -0.15, 0.10, -0.10], dtype=np.float32)
    q = q_home.copy()
    for _ in range(150):
        q_send = wrapped.select_action({"observation.state": q})
        q[0:6] = q[0:6] + b_pd * ((q_send[0:6] + offset) - q[0:6])
        q[7:13] = q[7:13] + b_pd * ((q_send[7:13] + offset) - q[7:13])

    err_l = float(np.linalg.norm(ad_l.c.detach().numpy() - offset))
    err_r = float(np.linalg.norm(ad_r.c.detach().numpy() - offset))
    print(f"[LeRobot 14-DOF Wrapper] PD R^2=({ad_l.kinematics.r2:.3f}, {ad_r.kinematics.r2:.3f}) | ||c-c*||=({err_l:.4f}, {err_r:.4f})")
    assert err_l < 0.04 and err_r < 0.04


if __name__ == "__main__":
    main()
