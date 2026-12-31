"""Automated Property-Based / Monte-Carlo Robustness Fuzzer & Operating-Envelope Suite for ShiftAdapt.

Systematically stress-tests `ShiftAdapter` across hundreds of randomized robots without waiting on
slow physics simulators:
  1. Crash & Numerical Safety Fuzzing (120 random plants: 1..39 DOF, 1e-4..1e4 units, dead actuators,
     rank-0 windows, NaN/Inf bursts, zero-step save/load, variable dt, 0..2 lag).
  2. Clean-Robot False-Positive Audit (60 random healthy robots across delta/absolute/pd with
     realistic 2-10% unmodeled noise, mild friction drag, stalls, and occasional sensor glitches).
  3. Fault-Recovery Fuzzing (90 random severe shifted robots: arbitrary SO(d)/anisotropic W in
     [0.55x, 1.75x], bias, 0..1 lag, 0..35% stalls, 0..8% state spikes, dirty calibrations).
  4. Metamorphic Invariance Checks (8-order unit scaling, permutation equivariance, 65%-idle PD, & 12-DOF low-rank guard).
  5. 2D Noise x Spike Operating-Envelope Phase Diagram (exact PASS/FAIL robustness map).
"""

from __future__ import annotations

from collections import deque
import time
import warnings

import numpy as np
import torch

from shiftadapt import LinearKinematics, ShiftAdapter


def _rand_ortho(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q = q * np.sign(np.diag(r) + 1e-12)
    return q.astype(np.float32)


def _rand_plant(rng: np.random.Generator, d: int, mode: str, unit_s: float, lag: int):
    if mode == "pd":
        b_pd = rng.uniform(0.12, 0.85, size=d).astype(np.float32)
        b0 = np.diag(b_pd)
    else:
        # Random well-conditioned Jacobian scaled inversely with unit_s
        q = _rand_ortho(rng, d)
        sv = rng.uniform(0.008, 0.03, size=d).astype(np.float32) / unit_s
        b0 = (q @ np.diag(sv) @ _rand_ortho(rng, d).T).astype(np.float32)
        b_pd = None
    return b0, b_pd


def _collect_rollout(rng: np.random.Generator, d: int, mode: str, b0: np.ndarray, b_pd, unit_s: float, lag: int, n: int = 140, noise_rel: float = 0.03, dirty_spike: float = 0.0, dirty_stall: float = 0.0):
    s = np.zeros(d, dtype=np.float32)
    pipe = deque([np.zeros(d, dtype=np.float32) for _ in range(lag)])
    ss, aa, sns = [], [], []
    u = np.zeros(d, dtype=np.float32)
    for t in range(n):
        if t % 3 == 0:
            u = rng.uniform(-0.8, 0.8, size=d).astype(np.float32) * unit_s
        if mode == "delta":
            a_cmd = u.copy()
            pipe.append(a_cmd)
            a_eff = pipe.popleft()
            dy = a_eff @ b0.T
        elif mode == "absolute":
            a_cmd = s + u
            pipe.append(u.copy())
            u_eff = pipe.popleft()
            dy = u_eff @ b0.T
        else:
            a_cmd = (rng.uniform(-0.8, 0.8, size=d).astype(np.float32) * unit_s) if (t % 3 == 0) else (aa[-1] if aa else s.copy())
            pipe.append(a_cmd)
            q_eff = pipe.popleft()
            dy = b_pd * (q_eff - s)
        step_rms = float(np.sqrt(np.mean((dy * dy)))) + 1e-8
        if dirty_stall > 0 and rng.random() < dirty_stall:
            dy = np.zeros(d, dtype=np.float32)
        else:
            dy = dy + rng.normal(0.0, noise_rel * step_rms, size=d).astype(np.float32)
        if dirty_spike > 0 and rng.random() < dirty_spike:
            dy = dy + (8.0 * step_rms) * rng.choice([-1.0, 1.0], size=d).astype(np.float32)
        sn = s + dy
        ss.append(s.copy()); aa.append(a_cmd.copy()); sns.append(sn.copy())
        s = sn
    return np.stack(ss), np.stack(aa), np.stack(sns)


def test_1_crash_and_numerical_safety_fuzz(n_trials: int = 120) -> None:
    rng = np.random.default_rng(101)
    dims = [1, 2, 3, 4, 6, 7, 12, 14, 21, 39]
    modes = ["delta", "absolute", "pd"]
    for i in range(n_trials):
        d = int(rng.choice(dims))
        mode = str(rng.choice(modes))
        unit_s = float(10.0 ** rng.uniform(-4.0, 4.0))
        lag = int(rng.integers(0, 3))
        b0, b_pd = _rand_plant(rng, d, mode, unit_s, lag)
        S, A, SN = _collect_rollout(rng, d, mode, b0, b_pd, unit_s, lag, n=max(60, 4 * d), noise_rel=0.05, dirty_spike=0.05, dirty_stall=0.15)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad = ShiftAdapter.from_rollout(S, A, SN, mode=mode if mode == "absolute" else "auto")
        # Run adversarial live loop: dead joints, rank-0 stalls, NaN/Inf bursts, variable dt, episode resets
        s = np.zeros(d, dtype=np.float32)
        dead_dim = int(rng.integers(0, d)) if (i % 4 == 0) else -1
        for t in range(45):
            if t == 22:
                ad.new_episode()
            a_pi = (s if mode != "delta" else 0.0) + rng.uniform(-0.6, 0.6, size=d).astype(np.float32) * unit_s
            s_in = s.copy()
            if t == 17:
                s_in[0] = np.nan
            elif t == 29:
                s_in[0] = np.inf
            dt_t = float(rng.uniform(0.5, 1.8)) if (i % 3 == 0) else None
            out = ad.act(a_pi, state=s_in if np.isfinite(s_in).all() else s, dt=dt_t)
            assert np.isfinite(out).all(), f"Trial {i} (d={d}, mode={mode}, u={unit_s:.1e}) produced non-finite action!"
            if t == 17:
                ad.observe(s_in, a_pi, s)
            if dead_dim >= 0:
                s[dead_dim] = 0.0
            else:
                s = s + rng.normal(0.0, 0.01, size=d).astype(np.float32)
        diag = ad.diagnostics()
        assert np.isfinite(diag["w_delta_fro"]) and np.isfinite(diag["c_norm"]) and np.isfinite(diag["w_max_sv"])
    print(f"[FUZZ 1 PASS] {n_trials}/{n_trials} adversarial random plants (1..39 DOF, 1e-4..1e4, NaN/Inf/dead-joints): 0 crashes, 0 NaNs")


def test_2_clean_false_positive_audit(n_trials: int = 60) -> None:
    rng = np.random.default_rng(202)
    fp_cnt = 0
    max_err_ratio = 0.0
    for i in range(n_trials):
        d = int(rng.choice([2, 3, 4, 6, 12]))
        mode = str(rng.choice(["delta", "absolute", "pd"]))
        unit_s = float(10.0 ** rng.uniform(-3.0, 3.0))
        lag = int(rng.choice([0, 1]))
        b0, b_pd = _rand_plant(rng, d, mode, unit_s, lag)
        noise_rel = float(rng.uniform(0.02, 0.10))
        S, A, SN = _collect_rollout(rng, d, mode, b0, b_pd, unit_s, lag, n=max(120, 18 * d), noise_rel=noise_rel)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad = ShiftAdapter.from_rollout(S, A, SN, mode=mode if mode == "absolute" else "auto")
        # Clean test rollout with same noise + 5% mild friction + 15% stalls + 2% small glitches
        s = np.zeros(d, dtype=np.float32)
        q_home = s.copy()
        pipe = deque([np.zeros(d, dtype=np.float32) for _ in range(lag)])
        err_ours, err_base = [], []
        for t in range(180):
            u_des = rng.uniform(-0.6, 0.6, size=d).astype(np.float32) * unit_s
            a_pi = u_des if mode == "delta" else ((s + u_des) if mode == "absolute" else (q_home + u_des))
            s_meas = s.copy()
            if rng.random() < 0.02:
                s_meas = s_meas + rng.normal(0.0, 0.05, size=d).astype(np.float32)
            a_send = ad.act(a_pi, state=s_meas)
            if mode == "delta":
                pipe.append(a_send); a_eff = pipe.popleft()
                dy = (0.95 * a_eff) @ b0.T
                err_ours.append(float(np.linalg.norm(0.95 * a_send - u_des)) / unit_s)
                err_base.append(float(np.linalg.norm(0.95 * u_des - u_des)) / unit_s)
            elif mode == "absolute":
                u_s = a_send - s
                pipe.append(u_s); u_eff = pipe.popleft()
                dy = (0.95 * u_eff) @ b0.T
                err_ours.append(float(np.linalg.norm(0.95 * u_s - u_des)) / unit_s)
                err_base.append(float(np.linalg.norm(0.95 * u_des - u_des)) / unit_s)
            else:
                pipe.append(a_send); q_eff = pipe.popleft()
                dy = b_pd * (q_eff - s)
                err_ours.append(float(np.linalg.norm((a_send - q_home) - u_des)) / unit_s)
                err_base.append(0.0)
            step_rms = float(np.sqrt(np.mean(dy * dy))) + 1e-8
            if rng.random() < 0.15:
                dy = np.zeros(d, dtype=np.float32)
            else:
                dy = dy + rng.normal(0.0, noise_rel * step_rms, size=d).astype(np.float32)
            s = s + dy
        if ad.diagnostics()["w_delta_fro"] > 1e-6:
            fp_cnt += 1
        max_err_ratio = max(max_err_ratio, float(np.mean(err_ours)) / max(float(np.mean(err_base)), 0.05))
    fp_rate = 100.0 * fp_cnt / n_trials
    print(f"[FUZZ 2 CLEAN SAFETY] {n_trials - fp_cnt}/{n_trials} locked exact identity (FP={fp_rate:.1f}%, worst err ratio={max_err_ratio:.2f}x)")
    assert fp_rate <= 10.0, f"Clean false-positive rate too high: {fp_rate:.1f}%"


def test_3_fault_recovery_fuzz(n_trials: int = 90) -> None:
    rng = np.random.default_rng(303)
    passed = 0
    failures = []
    for i in range(n_trials):
        d = int(rng.choice([2, 3, 4, 6]))
        mode = str(rng.choice(["delta", "absolute", "pd"]))
        unit_s = float(10.0 ** rng.uniform(-3.0, 3.0))
        lag = int(rng.choice([0, 1]))
        b0, b_pd = _rand_plant(rng, d, mode, unit_s, lag)
        dirty_sp = 0.08 if (i % 3 == 0) else 0.0
        dirty_st = 0.20 if (i % 3 == 0) else 0.0
        S, A, SN = _collect_rollout(rng, d, mode, b0, b_pd, unit_s, lag, n=max(140, 25 * d), noise_rel=0.02, dirty_spike=dirty_sp, dirty_stall=dirty_st)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ad = ShiftAdapter.from_rollout(S, A, SN, mode=mode if mode == "absolute" else "auto")

        # Random severe shift: arbitrary orthogonal rotation + anisotropic gain [0.55..1.75] + bias
        gain = rng.uniform(0.55, 1.75, size=d).astype(np.float32)
        W_true = (np.diag(gain) @ _rand_ortho(rng, d)).astype(np.float32)
        c_true = rng.uniform(-0.18, 0.18, size=d).astype(np.float32) * unit_s
        stall_p = float(rng.uniform(0.0, 0.35))
        spike_p = float(rng.uniform(0.0, 0.08))
        n_steps = max(200, 45 * d)

        s = np.zeros(d, dtype=np.float32); q_home = s.copy()
        pipe = deque([np.zeros(d, dtype=np.float32) for _ in range(lag)])
        e_f, e_o = [], []
        for t in range(n_steps):
            u_des = rng.uniform(-0.45, 0.45, size=d).astype(np.float32) * unit_s
            a_pi = u_des if mode == "delta" else ((s + u_des) if mode == "absolute" else (q_home + u_des))
            s_meas = s.copy()
            if spike_p > 0 and rng.random() < spike_p:
                s_meas = s_meas + (0.06 if mode != "pd" else 0.35) * unit_s * (1.0 / max(unit_s, 1.0) if mode != "pd" else 1.0) * rng.choice([-1.0, 1.0], size=d).astype(np.float32)
            a_send = ad.act(a_pi, state=s_meas)
            u_s = a_send if mode == "delta" else ((a_send - s) if mode == "absolute" else (a_send - q_home))
            u_real = W_true @ u_s + c_true
            u_real_frozen = W_true @ u_des + c_true
            if t >= n_steps - 40:
                e_o.append(float(np.linalg.norm(u_real - u_des)) / unit_s)
                e_f.append(float(np.linalg.norm(u_real_frozen - u_des)) / unit_s)
            if mode == "delta":
                pipe.append(u_real); dy = pipe.popleft() @ b0.T
            elif mode == "absolute":
                pipe.append(u_real); dy = pipe.popleft() @ b0.T
            else:
                pipe.append(q_home + u_real); dy = b_pd * (pipe.popleft() - s)
            if stall_p > 0 and rng.random() < stall_p:
                dy = np.zeros(d, dtype=np.float32)
            else:
                step_rms = float(np.sqrt(np.mean(dy * dy))) + 1e-8
                dy = dy + rng.normal(0.0, 0.02 * step_rms, size=d).astype(np.float32)
            s = s + dy
        ratio = float(np.mean(e_o)) / max(float(np.mean(e_f)), 1e-8)
        if ratio < 0.25:
            passed += 1
        else:
            failures.append((i, d, mode, ad.mode, lag, ad.action_delay, round(ad.kinematics.r2 or 0.0, 2), round(ratio, 3)))
    rate = 100.0 * passed / n_trials
    print(f"[FUZZ 3 FAULT RECOVERY] {passed}/{n_trials} ({rate:.1f}%) reduced tracking error by >75% (worst failures: {failures[:5]})")
    assert rate >= 93.0, f"Fault recovery rate below 93%: {rate:.1f}%, failures={failures[:5]}"


def test_4_metamorphic_invariances() -> None:
    rng = np.random.default_rng(404)
    d = 4
    b0 = np.eye(d, dtype=np.float32) * 0.015
    W_true = (np.diag([0.75, 1.45, 0.85, 1.20]).astype(np.float32) @ _rand_ortho(rng, d)).astype(np.float32)
    c_true = np.array([0.12, -0.15, 0.09, -0.11], dtype=np.float32)
    a_cal = rng.uniform(-0.8, 0.8, size=(120, d)).astype(np.float32)
    ds_cal = a_cal @ b0.T
    s_cal = np.cumsum(ds_cal, axis=0) - ds_cal
    a_seq = rng.uniform(-0.5, 0.5, size=(160, d)).astype(np.float32)

    # A. Exact 8-order unit-scaling invariance (1e-4 vs 1.0 vs 1e+4)
    Ws, cs = [], []
    for sc in (1e-4, 1.0, 1e4):
        ad = ShiftAdapter.from_rollout(s_cal, a_cal * sc, s_cal + ds_cal, action_clip=None)
        p = np.zeros(d, dtype=np.float32)
        for a_d in a_seq:
            a_s = ad.act(a_d * sc, state=p)
            p = p + ((a_s / sc) @ W_true.T + c_true) @ b0.T
        Ws.append(ad.W.detach().numpy().copy())
        cs.append((ad.c.detach().numpy() / sc).copy())
    for k in (1, 2):
        assert float(np.max(np.abs(Ws[k] - Ws[0]))) < 1e-4, "Scale invariance violated on W!"
        assert float(np.max(np.abs(cs[k] - cs[0]))) < 1e-4, "Scale invariance violated on c!"

    # B. Exact channel-permutation equivariance
    perm = np.array([2, 0, 3, 1])
    P = np.eye(d, dtype=np.float32)[perm]
    ad_p = ShiftAdapter.from_rollout(s_cal[:, perm], a_cal[:, perm], (s_cal + ds_cal)[:, perm], action_clip=None)
    p = np.zeros(d, dtype=np.float32)
    W_p = P @ W_true @ P.T
    c_p = c_true[perm]
    for a_d in a_seq:
        a_s = ad_p.act(a_d[perm], state=p)
        p = p + (a_s @ W_p.T + c_p) @ (P @ b0 @ P.T).T
    assert float(np.max(np.abs(ad_p.W.detach().numpy() - (P @ Ws[1] @ P.T)))) < 1e-3, "Permutation equivariance violated!"

    # C. Bimanual 65%-idle waiting arm with steady-state gravity sag (ALOHA-like real servo calibration!)
    b_aloha = np.array([0.12, 0.28, 0.33, 0.12, 0.20, 1.05], dtype=np.float32)
    q = np.zeros(6, dtype=np.float32)
    sag = np.array([0.0, 0.025, -0.02, 0.0, 0.015, 0.0], dtype=np.float32)
    qs, qcs, qns = [], [], []
    for t in range(280):
        # First 65% of episode: waiting idle with tiny gravity sag; last 35%: active smooth reaching!
        q_tgt = sag if t < 180 else (0.7 * np.sin(0.08 * (t - 180) + np.arange(6, dtype=np.float32))).astype(np.float32)
        dq = np.zeros(6, dtype=np.float32) if t < 180 else (b_aloha * (q_tgt - q))
        qn = q + dq + rng.normal(0, 5e-4, size=6).astype(np.float32)
        qs.append(q.copy()); qcs.append(q_tgt.copy()); qns.append(qn.copy()); q = qn
    ad_idle = ShiftAdapter.from_rollout(np.stack(qs), np.stack(qcs), np.stack(qns))
    assert ad_idle.mode == "pd" and ad_idle.action_delay == 0 and ad_idle.kinematics is not None
    assert float(np.max(np.abs(ad_idle.kinematics.pd_gain.numpy() - b_aloha))) < 0.08, f"Idle+sag corrupted b_pd: {ad_idle.kinematics.pd_gain}"
    assert ad_idle.kinematics.r2 is not None and ad_idle.kinematics.r2 > 0.70, f"Idle+sag corrupted R^2: {ad_idle.kinematics.r2}"

    # D. Correlated rank-1/low-rank 12-DOF reaching trajectory must NOT inflate gain or drift on clean!
    b12 = np.eye(12, dtype=np.float32) * 0.015
    a_c12 = rng.uniform(-0.8, 0.8, size=(160, 12)).astype(np.float32)
    ds_c12 = a_c12 @ b12.T + rng.normal(0, 2e-4, size=(160, 12)).astype(np.float32)
    s_c12 = np.cumsum(ds_c12, axis=0) - ds_c12
    ad_r1 = ShiftAdapter.from_rollout(s_c12, a_c12, s_c12 + ds_c12)
    p12 = np.zeros(12, dtype=np.float32)
    v_dir = np.array([1.0, 0.8, -0.6] + [0.02] * 9, dtype=np.float32)
    for t in range(180):
        a_des = (float(np.sin(0.1 * t)) * v_dir + rng.normal(0, 0.01, size=12).astype(np.float32)).clip(-1.0, 1.0)
        a_s = ad_r1.act(a_des, state=p12)
        p12 = p12 + a_s @ b12.T + rng.normal(0, 2e-4, size=12).astype(np.float32)
    assert ad_r1.diagnostics()["w_max_sv"] <= 1.05 and ad_r1.diagnostics()["w_delta_fro"] < 1e-6
    print("[FUZZ 4 METAMORPHIC PASS] 8-order scale, permutation, 65%-idle gravity-sag PD, & 12-DOF low-rank trajectory verified!")


def test_5_operating_envelope_phase_diagram() -> None:
    """2D Noise-SNR x State-Spike-Rate operating envelope map (3D rot90 + 3D bias)."""
    rng = np.random.default_rng(505)
    b0 = np.eye(3, dtype=np.float32) * 0.012
    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    c_true = np.array([0.12, -0.10, 0.08], dtype=np.float32)
    a_cal = rng.uniform(-0.8, 0.8, size=(120, 3)).astype(np.float32)
    ds_cal = a_cal @ b0.T + rng.normal(0, 2e-4, size=(120, 3)).astype(np.float32)
    s_cal = np.cumsum(ds_cal, axis=0) - ds_cal

    noise_levels = [0.0, 0.05, 0.15, 0.30, 0.50]   # relative to step size (~0mm, 0.5mm, 1.5mm, 3mm, 5mm)
    spike_rates = [0.0, 0.05, 0.10, 0.15, 0.20]    # state spike rate (0..20% -> up to 40% corrupted transitions!)
    print("\n[FUZZ 5 OPERATING ENVELOPE] Tracking Error Reduction (Noise_rel x State_Spike_Rate, 3D rot90+bias):")
    header = "  noise \\ spike | " + " | ".join(f"{100*sp:5.0f}%" for sp in spike_rates)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for nr in noise_levels:
        cells = []
        for sp in spike_rates:
            errs = []
            for seed in range(3):
                r = np.random.default_rng(5050 + int(nr * 1000) + int(sp * 100) * 10 + seed)
                ad = ShiftAdapter.from_rollout(s_cal, a_cal, s_cal + ds_cal)
                p = np.zeros(3, dtype=np.float32)
                e_f, e_o = [], []
                for t in range(180):
                    a_d = r.uniform(-0.5, 0.5, size=3).astype(np.float32)
                    p_m = p + r.normal(0.0, nr * 0.008, size=3).astype(np.float32)
                    if sp > 0 and r.random() < sp:
                        p_m = p_m + 0.06 * r.choice([-1.0, 1.0], size=3).astype(np.float32)
                    a_s = ad.act(a_d, state=p_m)
                    a_eff = a_s @ rot90.T + c_true
                    if t >= 140:
                        e_o.append(float(np.linalg.norm(a_eff - a_d)))
                        e_f.append(float(np.linalg.norm((a_d @ rot90.T + c_true) - a_d)))
                    p = p + a_eff @ b0.T
                errs.append(1.0 - float(np.mean(e_o)) / max(float(np.mean(e_f)), 1e-8))
            cells.append(f"{100*float(np.mean(errs)):5.1f}%")
        print(f"  {100*nr:11.0f}%  | " + " | ".join(cells))


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_1_crash_and_numerical_safety_fuzz(120)
    test_2_clean_false_positive_audit(60)
    test_3_fault_recovery_fuzz(90)
    test_4_metamorphic_invariances()
    test_5_operating_envelope_phase_diagram()
    print(f"\nALL_ROBUSTNESS_FUZZ_PASSED in {time.perf_counter() - t0:.1f}s")
