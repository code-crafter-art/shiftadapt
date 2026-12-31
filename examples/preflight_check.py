"""5-Minute Real-Robot Pre-Flight Health Checker for ShiftAdapt (GP-Dual-MAP).

Run this on a single clean rollout `.npz` (keys: `actions` [T, d_a], `deltas` [T, d_s]) before
enabling live `pullback()` on physical hardware. Automatically detects:
  - Coordinate frame mismatches (Base-Frame vs Tool-Frame -> low R^2)
  - Mixed meters + radians in one matrix (-> high condition number `cond`)
  - Transport bus lag (`lag = 0, 1, 2` comparison)
  - Healthy-robot shadow dry-run (`w_delta_fro == 0.0` verification)

Usage:
    python examples/preflight_check.py                         # runs synthetic self-demo
    python examples/preflight_check.py --data clean_rollout.npz
"""

from __future__ import annotations

import argparse
import warnings
import numpy as np
import torch
from shiftadapt import LinearKinematics, ShiftAdapter


def check_rollout(actions: np.ndarray, deltas: np.ndarray) -> None:
    a = torch.as_tensor(actions, dtype=torch.float32)
    y = torch.as_tensor(deltas, dtype=torch.float32)
    assert a.ndim == 2 and y.ndim == 2 and len(a) == len(y) and len(a) >= 20, "Need [T>=20, d] arrays."

    print(f"=== ShiftAdapt Real-Robot Pre-Flight ({len(a)} steps, d_a={a.shape[1]}, d_s={y.shape[1]}) ===")
    best_lag, best_r2, best_kin = 0, -1e9, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for lag in (0, 1, 2):
            al = a[:-lag] if lag > 0 else a
            yl = y[lag:] if lag > 0 else y
            kin = LinearKinematics.from_nominal_rollout(al, yl)
            r2 = kin.r2 if kin.r2 is not None else float("nan")
            print(f"  action_delay={lag}: R^2 = {r2:.4f} | cond(B0) = {kin.cond:.2f}")
            if r2 > best_r2:
                best_lag, best_r2, best_kin = lag, r2, kin

    assert best_kin is not None
    print(f"\nRecommended setting: action_delay={best_lag} (R^2={best_r2:.4f}, cond={best_kin.cond:.2f})")
    if best_r2 < 0.70:
        print("  [FAIL] R^2 < 0.70 -> Check Base-vs-Tool coordinate frame, units, or axis excitation!")
    elif best_kin.cond > 10.0:
        print("  [WARN] cond(B0) > 10 -> Split meters & radians into separate 3D pos/rot adapters!")
    else:
        print("  [PASS] Nominal kinematics B0 is well-conditioned and well-aligned!")

    # Shadow dry-run: confirm Dual Schwarz BIC locks identity on this clean rollout
    adapter = ShiftAdapter(action_dim=a.shape[1], window_size=500, horizon=1, action_delay=best_lag)
    s = torch.zeros(y.shape[1], dtype=torch.float32)
    for t in range(len(a)):
        adapter.observe(s, a[t], s + y[t])
        s = s + y[t]
        if t >= 15 and t % 5 == 0:
            adapter.update(best_kin)
    d = adapter.diagnostics()
    status = "PASS (exact identity)" if d["w_delta_fro"] < 1e-5 else f"CHECK (dW={d['w_delta_fro']:.3f})"
    print(f"  [Shadow Dry-Run] {status} | bic_switches={d['bic_switches']} | null_holds={d['null_holds']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None, help="Path to .npz with 'actions' and 'deltas'.")
    args = ap.parse_args()
    if args.data:
        npz = np.load(args.data)
        check_rollout(npz["actions"], npz["deltas"])
    else:
        rng = np.random.default_rng(0)
        a = rng.uniform(-0.8, 0.8, size=(150, 3)).astype(np.float32)
        y = (a * 0.012) + rng.normal(0.0, 0.0002, size=(150, 3)).astype(np.float32)
        check_rollout(a, y)


if __name__ == "__main__":
    main()
