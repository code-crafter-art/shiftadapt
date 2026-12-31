"""Comprehensive CPU unit tests for ShiftAdapt v1.0.0 (GP-Dual-MAP: WMs, VLAs, Diffusion, ACT, RL)."""

from collections import deque
import math
import os
import tempfile
import warnings

import numpy as np
import torch
import torch.nn as nn

from shiftadapt import GPDualMAP, LinearKinematics, ShiftAdapter, simnorm_proj


class ToyNonlinearWM(nn.Module):
    """Minimal frozen latent world model for deterministic unit verification."""

    def __init__(self, z_dim: int = 16, a_dim: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.A = nn.Linear(z_dim, z_dim, bias=False)
        self.B = nn.Linear(a_dim, z_dim, bias=False)
        with torch.no_grad():
            self.A.weight.copy_(0.85 * torch.eye(z_dim))
            nn.init.orthogonal_(self.B.weight)
            self.B.weight.mul_(0.5)
        for p in self.parameters():
            p.requires_grad_(False)

    def next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.A(z) + self.B(a))


def _checksum(module: nn.Module) -> float:
    return float(sum(p.detach().float().abs().sum().item() for p in module.parameters()))


def _euler_so3(yaw_deg: float, pitch_deg: float, roll_deg: float) -> torch.Tensor:
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    rz = torch.tensor([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = torch.tensor([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def test_frozen_backbone_and_nan_immunity() -> None:
    wm = ToyNonlinearWM(z_dim=16, a_dim=4)
    ck0 = _checksum(wm)
    adapter = GPDualMAP(action_dim=4, horizon=3)

    torch.manual_seed(42)
    z = torch.randn(16)
    for t in range(30):
        a = torch.empty(4).uniform_(-1.0, 1.0)
        z_next = wm.next(z, a) + 0.05 * torch.sin(z)
        adapter.observe(z, a, z_next)
        if t == 10:
            adapter.observe(torch.full((16,), float("nan")), a, z_next)
            adapter.observe(z, torch.full((4,), float("inf")), z_next)
        if (t + 1) % 5 == 0:
            adapter.update(wm.next)
        z = z_next

    assert abs(_checksum(wm) - ck0) < 1e-7, "Frozen world model weights mutated!"
    assert all(p.grad is None for p in wm.parameters()), "Frozen WM received parameter grads!"
    assert adapter.diagnostics()["buffer_size"] == 30
    assert adapter.diagnostics()["w_max_sv"] <= 1.0 + 1e-5


def test_world_model_rot90_recency_gp_and_gemm_parity() -> None:
    wm = ToyNonlinearWM(z_dim=16, a_dim=4)
    adapter = GPDualMAP(action_dim=4, horizon=3, opt_steps=15)

    w_true = torch.eye(4)
    w_true[0, 0], w_true[0, 1] = 0.0, -1.0
    w_true[1, 0], w_true[1, 1] = 1.0, 0.0
    global_drift = torch.full((16,), 0.08)

    def shifted_step(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return wm.next(z, a @ w_true.T) + global_drift + 0.06 * torch.cos(z)

    torch.manual_seed(7)
    z = torch.randn(16) * 0.5
    for t in range(200):
        a = torch.empty(4).uniform_(-1.0, 1.0)
        zn = shifted_step(z, a)
        adapter.observe(z, a, zn)
        if (t + 1) % 5 == 0:
            adapter.update(wm.next)
        z = zn

    w_err0 = float(torch.linalg.matrix_norm(torch.eye(4) - w_true, ord="fro").item())
    w_err = float(torch.linalg.matrix_norm(adapter.W.detach() - w_true, ord="fro").item())
    assert w_err < 0.35 * w_err0, f"W failed to recover 90-deg shift: {w_err:.3f} vs {w_err0:.3f}"
    assert adapter.diagnostics()["w_max_sv"] <= 1.0 + 1e-5

    z_eval = torch.randn(32, 16) * 0.5
    a_eval = torch.empty(32, 4).uniform_(-1.0, 1.0)
    z_true = shifted_step(z_eval, a_eval)
    mse_frozen = float((wm.next(z_eval, a_eval) - z_true).pow(2).mean().item())
    mse_adapted = float((adapter.predict(wm.next, z_eval, a_eval) - z_true).pow(2).mean().item())
    assert mse_adapted < 0.15 * mse_frozen

    # Verify Precomputed-Norm GEMM GP matches naive cdist bit-closely under 1 + K_RBF + diag(1/tau)
    assert adapter._gp is not None
    z_ref, _, alpha, inv_2sig2 = adapter._gp
    d2_ref = torch.cdist(z_eval.float(), z_ref.float()).pow(2)
    r_naive = (1.0 + torch.exp(-d2_ref * inv_2sig2)) @ alpha
    r_gemm = adapter.gp_residual(z_eval)
    assert float((r_gemm - r_naive).abs().max().item()) < 1e-5

    # OOD global drift extrapolation via Composite (1 + K_RBF)
    r_far = adapter.gp_residual(torch.full((4, 16), 50.0))
    assert float(r_far.mean().item()) > 0.05


def test_vla_so3_stalls_spikes_chunks_and_save_load() -> None:
    torch.manual_seed(11)
    b0 = torch.diag(torch.tensor([0.012, 0.012, 0.012]))
    a_nom = torch.empty(80, 3).uniform_(-1.0, 1.0)
    kin = LinearKinematics.from_nominal_rollout(a_nom, a_nom @ b0.T)
    assert kin.r2 is not None and kin.r2 > 0.99 and kin.cond < 1.2

    # Arbitrary 3D SO(3) + anisotropic gain + 3D bias + 60% jammed stalls + 5% huge spikes
    w_true = torch.diag(torch.tensor([0.78, 0.66, 0.85])) @ _euler_so3(37.4, -14.8, 11.2)
    c_true = torch.tensor([0.14, -0.17, 0.06])

    adapter = GPDualMAP(action_dim=3, window_size=300, horizon=1)
    s = torch.zeros(3)
    for t in range(250):
        a = torch.empty(3).uniform_(-1.0, 1.0)
        if t < 150:
            dy = torch.zeros(3)  # 60% jammed against obstacle
        else:
            dy = (a @ w_true.T + c_true) @ b0.T + 0.0002 * torch.randn(3)
            if t % 20 == 0:
                dy = dy + 0.06 * torch.randn(3)  # 5% huge sensor glitch
        adapter.observe(s, a, s + dy)
        s = s + dy

    adapter.update(kin)
    assert float((adapter.W.detach() - w_true).norm().item()) < 0.08
    assert float((adapter.c.detach() - c_true).norm().item()) < 0.04

    # Verify pullback cancels 3D shift on BOTH 1D actions and batched (B, H, 3) action chunks
    a_chunk = torch.empty(4, 16, 3).uniform_(-0.4, 0.4)
    a_send = adapter.pullback(a_chunk)
    assert a_send.shape == a_chunk.shape
    a_eff = a_send @ w_true.T + c_true
    assert float((a_eff - a_chunk).norm(dim=-1).mean().item()) < 0.06

    # Verify 48-byte calibration persistence
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "calib_48b.pt")
        adapter.save_calibration(p)
        fresh = GPDualMAP(action_dim=3)
        fresh.load_calibration(p)
        assert torch.allclose(fresh.W.detach(), adapter.W.detach())
        assert torch.allclose(fresh.c.detach(), adapter.c.detach())
        assert torch.allclose(fresh.pullback(a_chunk), a_send, atol=1e-5)


def test_overgain_18x_and_calibration_preservation() -> None:
    torch.manual_seed(17)
    b0 = torch.eye(3) * 0.012
    kin = LinearKinematics(b0, r2=0.98)
    w_fast = 1.8 * _euler_so3(30.0, -10.0, 5.0)

    adapter = GPDualMAP(action_dim=3, window_size=300, horizon=1)
    s = torch.zeros(3)
    for t in range(180):
        a = torch.empty(3).uniform_(-0.5, 0.5)
        dy = (a @ w_fast.T) @ b0.T + 0.0002 * torch.randn(3)
        adapter.observe(s, a, s + dy)
        s = s + dy
    adapter.update(kin)
    assert abs(adapter.diagnostics()["w_max_sv"] - 1.8) < 0.08
    assert float((adapter.W.detach() - w_fast).norm().item()) < 0.10

    # Save/load must NOT silently clamp >1.0x gain back down to 1.0!
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "fast_arm_48b.pt")
        adapter.save_calibration(p)
        fresh = GPDualMAP(action_dim=3)
        fresh.load_calibration(p)
        assert abs(fresh.diagnostics()["w_max_sv"] - 1.8) < 0.08


def test_human_hold_guard_and_singular_window_safety() -> None:
    torch.manual_seed(19)
    b0 = torch.eye(3) * 0.012
    kin = LinearKinematics(b0, r2=0.98)
    rot90 = _euler_so3(90.0, 0.0, 0.0)

    # 1. 40-step human hold with encoder jitter must NOT trigger BIC or collapse W!
    adapter = GPDualMAP(action_dim=3, window_size=500, horizon=1)
    s = torch.zeros(3)
    for t in range(160):
        a = torch.empty(3).uniform_(-0.8, 0.8)
        dy = 2e-5 * torch.randn(3) if (110 <= t < 150) else ((a @ rot90.T) @ b0.T)
        adapter.observe(s, a, s + dy)
        s = s + dy
        if t >= 15 and t % 5 == 0:
            adapter.update(kin)
    assert adapter.diagnostics()["bic_switches"] == 0
    assert float((adapter.W.detach() - rot90).norm().item()) < 0.05

    # 2. Rank-0 all-zero degenerate window must NEVER raise LinAlgError
    deg = GPDualMAP(action_dim=3, window_size=200, horizon=1)
    for _ in range(80):
        deg.observe(torch.zeros(3), torch.zeros(3), torch.zeros(3))
    deg.update(kin)
    assert deg.diagnostics()["w_delta_fro"] == 0.0
    assert torch.isfinite(deg.W).all() and torch.isfinite(deg.c).all()


def test_action_delay_variable_dt_and_kinematics_warnings() -> None:
    torch.manual_seed(23)
    b0 = torch.eye(3) * 0.012
    kin = LinearKinematics(b0, r2=0.98)
    rot90 = _euler_so3(90.0, 0.0, 0.0)

    # ROS2 / USB 1-frame transport lag + variable dt jitter
    adapter = GPDualMAP(action_dim=3, window_size=300, horizon=1, action_delay=1)
    hw_pipe = deque([torch.zeros(3)])
    s = torch.zeros(3)
    for t in range(160):
        a = torch.empty(3).uniform_(-0.8, 0.8)
        dt_t = float(0.65 + 0.70 * torch.rand(()).item())
        hw_pipe.append(a)
        a_exec = hw_pipe.popleft()
        dy = dt_t * ((a_exec @ rot90.T) @ b0.T)
        adapter.observe(s, a, s + dy, dt=dt_t)
        s = s + dy
    adapter.update(kin)
    assert float((adapter.W.detach() - rot90).norm().item()) < 0.05

    # Pre-flight warnings for ill-conditioned B0 (mixed meters+radians) & weak R^2
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        _ = LinearKinematics(torch.diag(torch.tensor([0.01, 0.01, 1.0])), r2=0.30)
        assert len(w_list) == 2


def test_simnorm_and_ring_wraparound_and_reset() -> None:
    z = torch.randn(5, 32)
    z_proj = simnorm_proj(z, simnorm_dim=8)
    assert float(z_proj.min().item()) >= 0.0
    assert torch.allclose(z_proj.reshape(5, 4, 8).sum(dim=-1), torch.ones(5, 4), atol=1e-5)

    wm = ToyNonlinearWM(z_dim=8, a_dim=3)
    adapter = GPDualMAP(action_dim=3, window_size=20, horizon=3, action_delay=1)
    z0 = torch.randn(8)
    for t in range(55):
        a = torch.empty(3).uniform_(-1.0, 1.0)
        zn = wm.next(z0, a)
        adapter.observe(z0, a, zn)
        z0 = zn
        if t == 25:
            adapter.new_episode()
    adapter.update(wm.next)
    assert adapter.diagnostics()["buffer_size"] == 20
    assert adapter.diagnostics()["gp_ready"]

    adapter.reset()
    assert torch.allclose(adapter.W.detach(), torch.eye(3))
    assert torch.allclose(adapter.c.detach(), torch.zeros(3))
    assert not adapter.diagnostics()["gp_ready"]


def test_mid_episode_bic_fault_switch() -> None:
    torch.manual_seed(21)
    b0 = torch.diag(torch.tensor([0.012, 0.012, 0.012]))
    kin = LinearKinematics(b0)
    w_a = torch.diag(torch.tensor([0.82, 0.72, 0.88])) @ _euler_so3(43.5, -13.2, 10.8)
    c_a = torch.tensor([0.11, -0.10, 0.03])
    w_b = torch.diag(torch.tensor([0.70, 0.85, 0.74])) @ _euler_so3(-67.8, 15.4, -11.6)
    c_b = torch.tensor([-0.12, 0.13, -0.04])

    adapter = GPDualMAP(action_dim=3, window_size=500, horizon=1)
    s = torch.zeros(3)
    for t in range(220):
        w_cur, c_cur = (w_a, c_a) if t < 120 else (w_b, c_b)
        a = torch.empty(3).uniform_(-1.0, 1.0)
        if t % 4 == 0:
            dy = torch.zeros(3)
        else:
            dy = (a @ w_cur.T + c_cur) @ b0.T + 0.0002 * torch.randn(3)
            if t % 20 == 0:
                dy = dy + 0.02 * torch.randn(3)
        adapter.observe(s, a, s + dy)
        s = s + dy
        if t >= 15 and t % 5 == 0:
            adapter.update(kin)

    assert adapter.diagnostics()["bic_switches"] >= 1, "Expected Schwarz BIC to prune stale Fault A!"
    assert float((adapter.W.detach() - w_b).norm().item()) < 0.08
    assert float((adapter.c.detach() - c_b).norm().item()) < 0.04


def test_null_model_bic_clean_safety_and_recovery() -> None:
    torch.manual_seed(33)
    b0 = torch.diag(torch.tensor([0.012, 0.012, 0.012]))
    kin = LinearKinematics(b0)
    adapter = GPDualMAP(action_dim=3, window_size=500, horizon=1)
    a_probe = torch.tensor([0.4, -0.6, 0.25])
    assert torch.allclose(adapter.pullback(a_probe), a_probe, atol=1e-7)
    s = torch.zeros(3)
    for t in range(140):
        a = torch.empty(3).uniform_(-1.0, 1.0)
        dy = torch.zeros(3) if (t % 5 == 0) else (a @ b0.T + 0.00025 * torch.randn(3))
        adapter.observe(s, a, s + dy)
        s = s + dy
        if t >= 15 and t % 5 == 0:
            adapter.update(kin)
    assert adapter.diagnostics()["w_delta_fro"] < 1e-6, "Clean robot must stay exact identity!"
    assert adapter.diagnostics()["bic_switches"] == 0, "Clean robot must incur 0 spurious BIC switches!"
    assert adapter.diagnostics()["null_holds"] >= 10
    assert torch.allclose(adapter.pullback(a_probe), a_probe, atol=1e-7)

    # Fault A -> sudden recovery back to Clean: must snap back to exact identity!
    w_a = torch.diag(torch.tensor([0.8, 0.75, 0.85])) @ _euler_so3(50.0, -12.0, 10.0)
    for t in range(220):
        a = torch.empty(3).uniform_(-1.0, 1.0)
        dy = ((a @ w_a.T) @ b0.T if t < 100 else a @ b0.T) + 0.0002 * torch.randn(3)
        adapter.observe(s, a, s + dy)
        s = s + dy
        if t % 5 == 0:
            adapter.update(kin)
    assert adapter.diagnostics()["w_delta_fro"] < 1e-6, "Recovery back to clean must snap to identity!"


def test_alias_and_pd_position_servo_identity() -> None:
    assert GPDualMAP is ShiftAdapter
    torch.manual_seed(41)
    b_pd = torch.tensor([0.15, 0.35, 0.35, 0.25, 0.35, 0.90])
    # Collect 1 clean rollout and fit PD kinematics via 1-line `from_pd_rollout`
    q_cur_log, q_cmd_log, q_nxt_log = [], [], []
    q = torch.tensor([0.1, -0.2, 0.3, -0.1, 0.2, -0.3])
    for _ in range(120):
        q_cmd = q + torch.empty(6).uniform_(-0.5, 0.5)
        q_nxt = q + b_pd * (q_cmd - q)
        q_cur_log.append(q.clone())
        q_cmd_log.append(q_cmd.clone())
        q_nxt_log.append(q_nxt.clone())
        q = q_nxt
    kin_pd = LinearKinematics.from_pd_rollout(torch.stack(q_cur_log), torch.stack(q_cmd_log), torch.stack(q_nxt_log))
    assert kin_pd.r2 is not None and kin_pd.r2 > 0.99 and kin_pd.pd_gain is not None

    # One-line `for_policy` + `act()` using pure NumPy arrays (zero manual sign/home algebra!)
    ad = ShiftAdapter.for_policy(kin_pd)
    c_true = np.array([0.18, -0.15, 0.14, -0.16, 0.12, -0.12], dtype=np.float32)
    b_np = b_pd.numpy()
    q_home = np.array([0.1, -0.2, 0.3, -0.1, 0.2, -0.3], dtype=np.float32)
    q_now = q_home.copy()
    rng = np.random.default_rng(41)
    for _ in range(160):
        q_tgt = q_home + rng.uniform(-0.6, 0.6, size=6).astype(np.float32)
        q_send = ad.act(q_tgt, state=q_now)
        assert isinstance(q_send, np.ndarray) and q_send.shape == (6,)
        q_exec = q_home + (q_send - q_home) + c_true
        q_now = q_now + b_np * (q_exec - q_now)
    assert float((ad.c.detach().numpy() - c_true).__abs__().max()) < 0.03
    assert float((ad.W.detach() - torch.eye(6)).norm().item()) < 0.05


def test_for_policy_act_numpy_auto_delay_and_absolute() -> None:
    rng = np.random.default_rng(99)
    b0 = np.eye(3, dtype=np.float32) * 0.012

    # 1. Unified `ShiftAdapter.from_rollout(s, a, s_next)` auto-detects delta + lag=1 on delayed rollout
    a_clean = rng.uniform(-0.8, 0.8, size=(120, 3)).astype(np.float32)
    dx_lag1 = np.vstack([np.zeros((1, 3), np.float32), a_clean[:-1] @ b0.T]) + rng.normal(0, 1e-4, size=(120, 3)).astype(np.float32)
    s_clean = np.cumsum(np.vstack([np.zeros((1, 3), np.float32), dx_lag1[:-1]]), axis=0)
    sn_clean = s_clean + dx_lag1
    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    ad = ShiftAdapter.from_rollout(s_clean, a_clean, sn_clean)
    assert ad.mode == "delta" and ad.action_delay == 1 and ad.kinematics is not None and ad.kinematics.r2 > 0.98
    pipe = deque([np.zeros(3, dtype=np.float32)])
    eef = np.zeros(3, dtype=np.float32)
    for _ in range(150):
        a_des = rng.uniform(-0.6, 0.6, size=3).astype(np.float32)
        a_send = ad.act(a_des, state=eef)
        assert isinstance(a_send, np.ndarray)
        pipe.append(a_send)
        eef = eef + (pipe.popleft() @ rot90.T) @ b0.T
    assert float(np.linalg.norm(ad.W.detach().numpy() - rot90)) < 0.06

    # 3. Absolute-target mode (`q_target`) with `(H, 3)` chunks + raw pixel-scale bias (> 1.0) round-trip
    kin0 = LinearKinematics(b0, r2=0.99)
    ad_abs = ShiftAdapter.for_policy(kin0, mode="absolute")
    assert ad_abs.action_clip is None
    pos = np.zeros(3, dtype=np.float32)
    for _ in range(100):
        chunk_tgt = pos[None, :] + rng.uniform(-0.3, 0.3, size=(8, 3)).astype(np.float32)
        chunk_send = ad_abs.act(chunk_tgt, state=pos)
        assert isinstance(chunk_send, np.ndarray) and chunk_send.shape == (8, 3)
        pos = pos + ((chunk_send[0] - pos) @ rot90.T) @ b0.T
    assert float(np.linalg.norm(ad_abs.W.detach().numpy() - rot90)) < 0.06

    # 4. Raw physical units across 8 orders of magnitude (1e-4 m to 1e+4 ticks) + delayed PD (lag=1)
    for unit_s in (1e-4, 1.0, 1e4):
        rng_u = np.random.default_rng(7)
        a_u = rng_u.uniform(-0.8, 0.8, size=(120, 3)).astype(np.float32) * unit_s
        ds_u = (a_u / unit_s) @ b0.T + rng_u.normal(0, 1e-4, size=(120, 3)).astype(np.float32)
        s_u = np.cumsum(ds_u, axis=0) - ds_u
        ad_u = ShiftAdapter.from_rollout(s_u, a_u, s_u + ds_u, action_clip=None)
        eef_u = np.zeros(3, dtype=np.float32)
        b_u = np.array([0.12, -0.15, 0.08], dtype=np.float32) * unit_s
        for _ in range(150):
            a_d = rng_u.uniform(-0.6, 0.6, size=3).astype(np.float32) * unit_s
            a_s = ad_u.act(a_d, state=eef_u)
            eef_u = eef_u + ((a_s @ rot90.T + b_u) / unit_s) @ b0.T
        assert float(np.linalg.norm(ad_u.W.detach().numpy() - rot90)) < 0.04
        assert float(np.linalg.norm(ad_u.c.detach().numpy() / unit_s - b_u / unit_s)) < 0.02

    # 5. Raw pixel-scale PushT (bias > 1.0) + save/load round-trip
    b_px = np.eye(2, dtype=np.float32) * 0.65
    s_px, a_px, sn_px = [], [], []
    p = np.array([256.0, 256.0], dtype=np.float32)
    for _ in range(120):
        u = rng.uniform(-35.0, 35.0, size=2).astype(np.float32)
        ac = np.clip(p + u, 20.0, 492.0)
        pn = p + (ac - p) @ b_px.T + rng.normal(0, 0.1, size=2).astype(np.float32)
        s_px.append(p.copy()); a_px.append(ac.copy()); sn_px.append(pn.copy())
        p = pn
    ad_px = ShiftAdapter.from_rollout(np.stack(s_px), np.stack(a_px), np.stack(sn_px))
    assert ad_px.mode in ("absolute", "pd") and ad_px.action_clip is None
    c_px_true = np.array([7.0, -6.0], dtype=np.float32)
    p = np.array([256.0, 256.0], dtype=np.float32)
    for _ in range(140):
        q_tgt = np.clip(p + rng.uniform(-35.0, 35.0, size=2).astype(np.float32), 20.0, 492.0)
        q_send = ad_px.act(q_tgt, state=p)
        p = p + ((q_send - p) + c_px_true) @ b_px.T
    assert float(np.max(np.abs(ad_px.c.detach().numpy() - c_px_true))) < 0.8
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "px_24b.pt")
        ad_px.save_calibration(cp)
        ad_px2 = ShiftAdapter.from_rollout(np.stack(s_px), np.stack(a_px), np.stack(sn_px))
        ad_px2.load_calibration(cp)
        assert torch.allclose(ad_px2.c.detach(), ad_px.c.detach())

    # 6. Delayed 1st-order PD position servo (lag=1 auto-detection) + non-stationary parked tail (ALOHA-like)
    b_pd_d = np.array([0.25, 0.20, 0.18, 0.22], dtype=np.float32)
    q = np.zeros(4, dtype=np.float32); pipe_pd = deque([np.zeros(4, dtype=np.float32)])
    qs, qcs, qns = [], [], []
    for _ in range(150):
        qc_t = rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
        pipe_pd.append(qc_t); q_eff = pipe_pd.popleft()
        qn_t = q + b_pd_d * (q_eff - q)
        qs.append(q.copy()); qcs.append(qc_t.copy()); qns.append(qn_t.copy()); q = qn_t
    ad_pd1 = ShiftAdapter.from_rollout(np.stack(qs), np.stack(qcs), np.stack(qns))
    assert ad_pd1.mode == "pd" and ad_pd1.action_delay == 1 and ad_pd1.kinematics is not None and ad_pd1.kinematics.r2 > 0.98

    # Non-stationary PD rollout whose last 25% is parked static (must still select pd via interleaved validation!)
    qs_p, qcs_p, qns_p = [], [], []
    q = np.zeros(4, dtype=np.float32)
    for t in range(160):
        qc_t = q if t >= 120 else rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
        qn_t = q + b_pd_d * (qc_t - q) + rng.normal(0, 1e-4, size=4).astype(np.float32)
        qs_p.append(q.copy()); qcs_p.append(qc_t.copy()); qns_p.append(qn_t.copy()); q = qn_t
    ad_park = ShiftAdapter.from_rollout(np.stack(qs_p), np.stack(qcs_p), np.stack(qns_p))
    assert ad_park.mode == "pd" and ad_park.action_delay == 0

    # Coupled non-diagonal position-target workspace must auto-fallback to dense `absolute`
    rot68 = np.array([[0.20, -0.50], [0.50, 0.20]], dtype=np.float32)
    sp_c, ap_c, snp_c = [], [], []
    p = np.zeros(2, dtype=np.float32)
    for _ in range(120):
        ac = p + rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        pn = p + (ac - p) @ rot68.T
        sp_c.append(p.copy()); ap_c.append(ac.copy()); snp_c.append(pn.copy()); p = pn
    ad_cpl = ShiftAdapter.from_rollout(np.stack(sp_c), np.stack(ap_c), np.stack(snp_c))
    assert ad_cpl.mode == "absolute" and ad_cpl.action_delay == 0

    # 7. Defensive validation guards (simnorm divisibility, calibration shape, non-finite rollout)
    try:
        simnorm_proj(torch.randn(2, 10), simnorm_dim=8)
        raise AssertionError("Expected ValueError for non-divisible simnorm_dim")
    except ValueError:
        pass
    try:
        LinearKinematics.from_nominal_rollout(np.array([[np.nan, 0.0], [1.0, 0.0]], np.float32), np.zeros((2, 2), np.float32))
        raise AssertionError("Expected ValueError for NaN rollout")
    except ValueError:
        pass


def test_robustness_overhaul_adversarial_guards() -> None:
    rng = np.random.default_rng(2026)
    b0 = np.eye(3, dtype=np.float32) * 0.012
    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)

    # 1. Dirty calibration rollout (15% 10x sensor spikes + 25% wall-collision stalls) -> Cauchy-IRLS recovers exact B0!
    a_dirty = rng.uniform(-0.8, 0.8, size=(160, 3)).astype(np.float32)
    dy_dirty = a_dirty @ b0.T + rng.normal(0, 1e-4, size=(160, 3)).astype(np.float32)
    dy_dirty[:40] = 0.0  # 25% wall stalls
    dy_dirty[50:74] += 0.12 * rng.choice([-1.0, 1.0], size=(24, 3)).astype(np.float32)  # 15% 10x spikes
    kin_dirty = LinearKinematics.from_nominal_rollout(a_dirty, dy_dirty)
    assert float(np.linalg.norm(kin_dirty.B0.numpy() - b0)) < 0.002, f"Dirty cal B0 corrupted: {kin_dirty.B0}"

    # 2. 0-step transfer via load_calibration() + act() MUST work on step 0 AND steps 1..14 (no warmup skip or _n_obs clobber!)
    a_clean = rng.uniform(-0.8, 0.8, size=(120, 3)).astype(np.float32)
    dy_clean = a_clean @ b0.T + rng.normal(0, 1e-4, size=(120, 3)).astype(np.float32)
    s_clean = np.cumsum(dy_clean, axis=0) - dy_clean
    ad_src = ShiftAdapter.from_rollout(s_clean, a_clean, s_clean + dy_clean)
    p = np.zeros(3, dtype=np.float32)
    for _ in range(120):
        a_des = rng.uniform(-0.6, 0.6, size=3).astype(np.float32)
        a_s = ad_src.act(a_des, state=p)
        p = p + (a_s @ rot90.T) @ b0.T
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "zt_48b.pt")
        ad_src.save_calibration(cp)
        ad_tgt = ShiftAdapter.from_rollout(s_clean, a_clean, s_clean + dy_clean)
        ad_tgt.load_calibration(cp)
        p2 = np.zeros(3, dtype=np.float32)
        for step in range(12):  # strictly inside warmup (< 15)!
            a_des = np.array([0.5, 0.0, 0.0], dtype=np.float32)
            a_s = ad_tgt.act(a_des, state=p2)
            a_eff = a_s @ rot90.T
            assert float(np.linalg.norm(a_eff - a_des)) < 0.05, f"0-step act() failed at step {step}: a_eff={a_eff}"
            p2 = p2 + a_eff @ b0.T

    # 3. 15% extreme 10x sensor spikes during online EM -> 50%-breakdown median EM must still recover rot90!
    ad_sp = ShiftAdapter.from_rollout(s_clean, a_clean, s_clean + dy_clean)
    p3 = np.zeros(3, dtype=np.float32)
    for t in range(180):
        a_des = rng.uniform(-0.6, 0.6, size=3).astype(np.float32)
        p_meas = p3 + (0.12 * rng.choice([-1.0, 1.0], size=3).astype(np.float32) if (t % 7 == 0) else 0.0)
        a_s = ad_sp.act(a_des, state=p_meas)
        p3 = p3 + (a_s @ rot90.T) @ b0.T
    assert float(np.linalg.norm(ad_sp.W.detach().numpy() - rot90)) < 0.12

    # 4. High-DOF (d_a=39) Wishart scale-invariant pullback(): exact scale invariance & steady-state recovery (N=500)
    ad39 = ShiftAdapter(action_dim=39, action_clip=None)
    ad39._n_obs = 500
    ratios_39 = []
    for g in (0.006, 0.60, 600.0):
        ad39.W.data.copy_(g * torch.eye(39))
        a_test = torch.full((39,), 0.4 * g)
        a_pb = ad39.pullback(a_test)
        ratios_39.append(float((a_pb[0] / 0.4).item()))
    assert max(ratios_39) - min(ratios_39) < 1e-4, f"Pullback not scale-invariant across 5 orders: {ratios_39}"
    assert ratios_39[1] > 0.90, f"High-DOF steady-state pullback over-damped: {ratios_39[1]:.3f}"

    # 5. Mid-episode Wear (0.5x) -> Over-Gain (1.8x) switch (previously blocked by s_cap_override!)
    ad_wg = ShiftAdapter.from_rollout(s_clean, a_clean, s_clean + dy_clean)
    p5 = np.zeros(3, dtype=np.float32)
    for t in range(240):
        gain = 0.50 if t < 110 else 1.80
        a_des = rng.uniform(-0.4, 0.4, size=3).astype(np.float32)
        a_s = ad_wg.act(a_des, state=p5)
        p5 = p5 + (gain * a_s) @ b0.T
    assert ad_wg.diagnostics()["bic_switches"] >= 1, "Failed to detect 0.5x wear -> 1.8x overgain switch!"
    assert abs(ad_wg.diagnostics()["w_max_sv"] - 1.80) < 0.12

    # 6. PD servo mode with variable dt jitter (0.65x..1.35x) must NOT corrupt b_pd*(s - s_0)!
    b_pd = np.array([0.20, 0.30, 0.25, 0.35], dtype=np.float32)
    q = np.array([0.1, -0.2, 0.15, -0.1], dtype=np.float32)
    qs, qcs, qns = [], [], []
    for _ in range(120):
        qc_t = q + rng.uniform(-0.4, 0.4, size=4).astype(np.float32)
        qn_t = q + b_pd * (qc_t - q)
        qs.append(q.copy()); qcs.append(qc_t.copy()); qns.append(qn_t.copy()); q = qn_t
    ad_pd_dt = ShiftAdapter.from_rollout(np.stack(qs), np.stack(qcs), np.stack(qns))
    assert ad_pd_dt.mode == "pd"
    c_pd = np.array([0.16, -0.14, 0.12, -0.15], dtype=np.float32)
    q_home = np.array([0.1, -0.2, 0.15, -0.1], dtype=np.float32)
    q_now = q_home.copy()
    prev_dt = None
    for _ in range(160):
        q_tgt = q_home + rng.uniform(-0.5, 0.5, size=4).astype(np.float32)
        q_send = ad_pd_dt.act(q_tgt, state=q_now, dt=prev_dt)
        dt_t = float(rng.uniform(0.65, 1.35))
        q_exec = q_home + (q_send - q_home) + c_pd
        q_now = q_now + dt_t * b_pd * (q_exec - q_now)
        prev_dt = dt_t
    assert float(np.max(np.abs(ad_pd_dt.c.detach().numpy() - c_pd))) < 0.03
    assert float(np.linalg.norm(ad_pd_dt.W.detach().numpy() - np.eye(4))) < 0.06

    # 7. Clean robot with realistic 12% contact/unmodeled noise over 300 steps -> Dead-Zone BIC stays exact identity!
    a_c2 = rng.uniform(-0.8, 0.8, size=(150, 3)).astype(np.float32)
    dy_c2 = a_c2 @ b0.T + rng.normal(0, 0.0012, size=(150, 3)).astype(np.float32)
    s_c2 = np.cumsum(dy_c2, axis=0) - dy_c2
    ad_dz = ShiftAdapter.from_rollout(s_c2, a_c2, s_c2 + dy_c2)
    p7 = np.zeros(3, dtype=np.float32)
    for _ in range(300):
        a_des = rng.uniform(-0.8, 0.8, size=3).astype(np.float32)
        a_s = ad_dz.act(a_des, state=p7)
        # Same realistic 12% unmodeled contact noise + slight 8% table friction drag
        p7 = p7 + (0.92 * a_s) @ b0.T + rng.normal(0, 0.0012, size=3).astype(np.float32)
    assert ad_dz.diagnostics()["w_delta_fro"] < 1e-6, f"Clean robot with nominal noise false-triggered: dW={ad_dz.diagnostics()['w_delta_fro']:.3f}"


if __name__ == "__main__":
    test_frozen_backbone_and_nan_immunity()
    test_world_model_rot90_recency_gp_and_gemm_parity()
    test_vla_so3_stalls_spikes_chunks_and_save_load()
    test_overgain_18x_and_calibration_preservation()
    test_human_hold_guard_and_singular_window_safety()
    test_action_delay_variable_dt_and_kinematics_warnings()
    test_simnorm_and_ring_wraparound_and_reset()
    test_mid_episode_bic_fault_switch()
    test_null_model_bic_clean_safety_and_recovery()
    test_alias_and_pd_position_servo_identity()
    test_for_policy_act_numpy_auto_delay_and_absolute()
    test_robustness_overhaul_adversarial_guards()
    print("ALL_TESTS_PASSED")
