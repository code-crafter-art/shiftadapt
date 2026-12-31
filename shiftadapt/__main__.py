"""CLI pre-flight checker and 2-second self-test for ShiftAdapt.

Usage:
    python -m shiftadapt                     # 2-second CPU self-check
    python -m shiftadapt clean_rollout.npz   # pre-flight mode, lag, R^2, cond(B0), and clean dry-run
"""

from __future__ import annotations

import sys
import numpy as np

from .adapter import ShiftAdapter


def run_preflight(states: np.ndarray, actions: np.ndarray, next_states: np.ndarray) -> None:
    ad = ShiftAdapter.from_rollout(states, actions, next_states, mode="auto")
    kin = ad.kinematics
    assert kin is not None
    status = "PASS" if (kin.r2 is not None and kin.r2 >= 0.70 and kin.cond < 10.0) else "CHECK"
    print(f"ShiftAdapt Pre-Flight ({len(actions)} steps, d_a={actions.shape[1]}, d_s={states.shape[1]})")
    print(f"  detected mode={ad.mode} | action_delay={ad.action_delay} | R^2={kin.r2:.4f} | cond(B0)={kin.cond:.2f} [{status}]")

    for t in range(len(actions)):
        _ = ad.act(actions[t], state=states[t])
    d = ad.diagnostics()
    print(f"  shadow dry-run: dW={d['w_delta_fro']:.4f} | bic_switches={d['bic_switches']} | null_holds={d['null_holds']}")


def main() -> None:
    if len(sys.argv) > 1:
        data = np.load(sys.argv[1])
        if "states" in data and "actions" in data and "next_states" in data:
            run_preflight(data["states"], data["actions"], data["next_states"])
        elif "q_cur" in data and "q_cmd" in data and "q_next" in data:
            run_preflight(data["q_cur"], data["q_cmd"], data["q_next"])
        else:
            dy = np.asarray(data["deltas"], dtype=np.float32)
            s0 = np.cumsum(dy, axis=0) - dy
            run_preflight(s0, data["actions"], s0 + dy)
    else:
        rng = np.random.default_rng(0)
        a = rng.uniform(-0.8, 0.8, size=(150, 3)).astype(np.float32)
        dy = a * 0.012 + rng.normal(0.0, 0.0002, size=(150, 3)).astype(np.float32)
        s = np.cumsum(dy, axis=0) - dy
        run_preflight(s, a, s + dy)


if __name__ == "__main__":
    main()
