"""ShiftAdapt: Single-file online test-time dynamics & calibration adapter for frozen robot models.

Adapts frozen policies and planning world models from raw reward-free transitions `(s_t, a_t, s_{t+1})`:

    F_real(s, a) ≈ Pi_M( F_0(s, W a + c) + r_GP(s) ),    ||c||_inf <= 1.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Callable, Optional, Tuple, TypeVar, Union
import warnings

import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[torch.Tensor, np.ndarray]
TArray = TypeVar("TArray", torch.Tensor, np.ndarray)


def _to_tensor(x: ArrayLike, device: torch.device | str = "cpu") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device, dtype=torch.float32)


def _match_type(out: torch.Tensor, template: ArrayLike) -> ArrayLike:
    if isinstance(template, torch.Tensor):
        return out.to(device=template.device, dtype=template.dtype)
    return out.detach().cpu().numpy().astype(np.asarray(template).dtype, copy=False)


def simnorm_proj(z: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    """Group-wise non-negative L1 simplex normalization preserving TD-MPC2 SimNorm constraints."""
    if z.shape[-1] % simnorm_dim != 0:
        raise ValueError(f"Last dimension {z.shape[-1]} must be divisible by simnorm_dim={simnorm_dim}.")
    z_g = z.reshape(*z.shape[:-1], -1, simnorm_dim)
    z_pos = F.relu(z_g)
    denom = z_pos.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0.0, z_pos / (denom + 1e-8), torch.full_like(z_pos, 1.0 / simnorm_dim)).reshape(z.shape)


class LinearKinematics:
    """Frozen nominal kinematics `F_0(s, a) = s + a @ B0^T` (delta, absolute, or 1st-order PD servo)."""

    def __init__(
        self,
        B0: ArrayLike,
        r2: Optional[float] = None,
        action_delay: int = 0,
        pd_gain: Optional[ArrayLike] = None,
        action_scale: float = 1.0,
        nominal_var: float = 0.0,
    ) -> None:
        self.B0 = _to_tensor(B0, "cpu").clone()
        self.action_delay = max(0, int(action_delay))
        self.pd_gain = _to_tensor(pd_gain, "cpu").reshape(-1).clone() if pd_gain is not None else None
        self.action_scale = max(float(action_scale), 1e-12)
        self.nominal_var = max(float(nominal_var), 0.0)
        b0_np = self.B0.numpy().astype(np.float64, copy=True)
        self._b0_pinv = np.linalg.pinv(b0_np).astype(np.float64)
        sv = np.linalg.svd(b0_np, compute_uv=False)
        self.cond = float(sv[0] / max(float(sv[-1]), 1e-12)) if sv.size else float("inf")
        self.r2 = float(r2) if r2 is not None else None
        if self.cond > 20.0:
            warnings.warn(f"LinearKinematics B0 ill-conditioned (cond={self.cond:.1f} > 20); split SE(3) into 2x3D.", UserWarning, stacklevel=2)
        if self.r2 is not None and self.r2 < 0.50:
            warnings.warn(f"LinearKinematics nominal fit weak (R^2={self.r2:.2f} < 0.50); check frame or action_delay.", UserWarning, stacklevel=2)

    @staticmethod
    def _rob_r2(pred: torch.Tensor, tgt: torch.Tensor) -> float:
        res2 = (tgt - pred).pow(2).sum(dim=-1)
        tot2 = (tgt - tgt.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1)
        s0 = max(float(tot2.clamp(max=float(tot2.quantile(0.92).item())).mean().item()), 1e-12)
        return 1.0 - float((res2 / (res2 + s0)).mean().item()) / max(float((tot2 / (tot2 + s0)).mean().item()), 1e-12)

    @staticmethod
    def _fit_ols(a: torch.Tensor, y: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, float]:
        scale = max(float((a * a).sum().item()) / max(a.shape[-1], 1), 1e-12)
        reg = (ridge * scale) * torch.eye(a.shape[-1])
        b0_t = torch.linalg.solve(a.T @ a + reg, a.T @ y)
        if len(a) >= 2 * a.shape[-1] + 4:
            for _ in range(4):
                err = (y - a @ b0_t).pow(2).sum(dim=-1)
                sig2 = max(float(err.clamp(max=float(err.quantile(0.80).item())).mean().item()), 1e-12)
                w = 1.0 / (1.0 + err / sig2)
                aw = a * w.unsqueeze(-1)
                w_scale = max(float((aw * a).sum().item()) / max(a.shape[-1], 1), 1e-12)
                b0_t = torch.linalg.solve(aw.T @ a + (ridge * w_scale) * torch.eye(a.shape[-1]), aw.T @ y)
        return b0_t.T, LinearKinematics._rob_r2(a @ b0_t, y)

    @classmethod
    def from_nominal_rollout(
        cls, actions: ArrayLike, deltas: ArrayLike, ridge: float = 1e-4, auto_delay: bool = False, max_delay: int = 2
    ) -> "LinearKinematics":
        """Fit nominal Jacobian `B0` via Cauchy-IRLS from one clean trajectory (`deltas ≈ actions @ B0^T`)."""
        a, y = _to_tensor(actions, "cpu"), _to_tensor(deltas, "cpu")
        if a.ndim != 2 or y.ndim != 2 or len(a) != len(y) or len(a) < 2:
            raise ValueError(f"Expected 2D arrays of matching length >= 2, got actions={tuple(a.shape)}, deltas={tuple(y.shape)}.")
        if not (torch.isfinite(a).all() and torch.isfinite(y).all()):
            raise ValueError("Nominal rollout contains non-finite values.")
        a_scale = max(float(a.abs().max().item()), 1e-12)
        best_lag, (best_b0, best_r2) = 0, cls._fit_ols(a, y, ridge)
        if auto_delay and len(a) > max_delay + 4:
            for lag in range(1, max_delay + 1):
                b0_l, r2_l = cls._fit_ols(a[:-lag], y[lag:], ridge)
                if r2_l > best_r2 + 0.05:
                    best_lag, best_b0, best_r2 = lag, b0_l, r2_l
        a_l, y_l = (a[:-best_lag], y[best_lag:]) if best_lag > 0 else (a, y)
        b0_pinv = np.linalg.pinv(best_b0.numpy().astype(np.float64))
        a_cmd_np = a_l.numpy().astype(np.float64)
        a_obs_np = y_l.numpy().astype(np.float64) @ b0_pinv.T
        eye_np, zero_np = np.eye(a.shape[-1], dtype=np.float64), np.zeros(a.shape[-1], dtype=np.float64)
        nom_var, _ = ShiftAdapter._bandpass_scale(a_cmd_np, a_obs_np, eye_np, zero_np, q=0.75)
        return cls(best_b0, r2=best_r2, action_delay=best_lag, action_scale=a_scale, nominal_var=nom_var)

    @classmethod
    def from_pd_rollout(
        cls, q_cur: ArrayLike, q_cmd: ArrayLike, q_next: ArrayLike, auto_delay: bool = False, max_delay: int = 2
    ) -> "LinearKinematics":
        """Fit 1st-order PD servo gains (`q_{t+1} - q_t ≈ b_pd * (q_cmd - q_cur)`) via Cauchy-IRLS."""
        qc, qm, qn = _to_tensor(q_cur, "cpu"), _to_tensor(q_cmd, "cpu"), _to_tensor(q_next, "cpu")
        if qc.ndim != 2 or qm.shape != qc.shape or qn.shape != qc.shape or len(qc) < 2:
            raise ValueError(f"Expected matching 2D arrays of length >= 2, got {tuple(qc.shape)}, {tuple(qm.shape)}, {tuple(qn.shape)}.")
        if not (torch.isfinite(qc).all() and torch.isfinite(qm).all() and torch.isfinite(qn).all()):
            raise ValueError("PD rollout contains non-finite values.")
        a_scale = max(float((qm - qc[:1]).abs().max().item()), 1e-12)

        def _fit_pd(c: torch.Tensor, m: torch.Tensor, n: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
            err, dq = m - c, n - c
            lim = 1.5 * err.abs()
            dq_c = dq.clamp(min=-lim, max=lim)
            b = ((err * dq_c).sum(0) / (err * err).sum(0).clamp_min(1e-8)).clamp(0.05, 1.5)
            if len(c) >= 10:
                for _ in range(4):
                    res2 = (dq - err * b.unsqueeze(0)).pow(2)
                    sig2 = dq_c.pow(2).mean(dim=0, keepdim=True).clamp_min(1e-12)
                    w = 1.0 / (1.0 + res2 / sig2)
                    b = ((w * err * dq).sum(0) / (w * err * err).sum(0).clamp_min(1e-8)).clamp(0.05, 1.5)
            r2_fwd = cls._rob_r2(err * b.unsqueeze(0), dq)
            a_obs_pd = (c - c[:1] + dq / b.unsqueeze(0)).numpy().astype(np.float64)
            a_cmd_pd = (m - c[:1]).numpy().astype(np.float64)
            eye_np, zero_np = np.eye(qc.shape[-1], dtype=np.float64), np.zeros(qc.shape[-1], dtype=np.float64)
            nom_var, _ = ShiftAdapter._bandpass_scale(a_cmd_pd, a_obs_pd, eye_np, zero_np, q=0.75)
            return b, r2_fwd, nom_var

        best_lag, (best_b, best_r2, best_nv) = 0, _fit_pd(qc, qm, qn)
        if auto_delay and len(qm) > max_delay + 4:
            for lag in range(1, max_delay + 1):
                b_l, r2_l, nv_l = _fit_pd(qc[lag:], qm[:-lag], qn[lag:])
                if r2_l > best_r2 + 0.05:
                    best_lag, best_b, best_r2, best_nv = lag, b_l, r2_l, nv_l
        return cls(torch.diag(best_b), r2=best_r2, action_delay=best_lag, pd_gain=best_b, action_scale=a_scale, nominal_var=best_nv)

    def __call__(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return s + a @ self.B0.to(device=s.device, dtype=s.dtype).T


class ShiftAdapter:
    """Unified test-time dynamics & calibration adapter (GP-Dual-MAP) for frozen robot models."""

    def __init__(
        self,
        action_dim: int,
        device: torch.device | str = "cpu",
        window_size: int = 500,
        horizon: int = 3,
        lr: float = 0.02,
        opt_steps: int = 10,
        manifold_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        action_clip: Optional[float] = 1.0,
        action_delay: int = 0,
        kinematics: Optional[LinearKinematics] = None,
        mode: str = "auto",
        warmup_steps: int = 15,
        update_every: int = 5,
    ) -> None:
        self.action_dim, self.device = int(action_dim), torch.device(device)
        self.window_size, self.horizon = int(window_size), max(1, int(horizon))
        self.lr, self.opt_steps = float(lr), int(opt_steps)
        self.manifold_proj, self.action_clip = manifold_proj, action_clip
        self.action_delay, self.kinematics = max(0, int(action_delay)), kinematics
        self.mode = ("pd" if (kinematics is not None and kinematics.pd_gain is not None) else "delta") if mode == "auto" else mode
        self.warmup_steps, self.update_every = max(0, int(warmup_steps)), max(1, int(update_every))
        self._eye = torch.eye(self.action_dim, device=self.device, dtype=torch.float32)
        self.reset()

    @classmethod
    def for_policy(
        cls,
        kinematics: LinearKinematics,
        mode: str = "auto",
        window_size: int = 500,
        action_delay: Optional[int] = None,
        action_clip: Union[float, None, str] = "auto",
        warmup_steps: Optional[int] = None,
        update_every: Optional[int] = None,
    ) -> "ShiftAdapter":
        """Configure a CPU policy adapter directly from `LinearKinematics` (`delta`, `absolute`, or `pd`)."""
        is_pd = (mode == "pd") or (mode == "auto" and kinematics.pd_gain is not None)
        resolved = "pd" if is_pd else ("delta" if mode == "auto" else mode)
        clip: Optional[float] = (None if (is_pd or resolved == "absolute") else 1.0) if action_clip == "auto" else action_clip  # type: ignore[assignment]
        return cls(
            action_dim=int(kinematics.B0.shape[1]), device="cpu", window_size=window_size, horizon=1, opt_steps=6,
            action_clip=clip, action_delay=kinematics.action_delay if action_delay is None else action_delay,
            kinematics=kinematics, mode=resolved,
            warmup_steps=(20 if is_pd else 15) if warmup_steps is None else warmup_steps,
            update_every=(10 if is_pd else 5) if update_every is None else update_every,
        )

    @classmethod
    def from_rollout(
        cls,
        states: ArrayLike,
        actions: ArrayLike,
        next_states: ArrayLike,
        mode: str = "auto",
        auto_delay: bool = True,
        **kwargs,
    ) -> "ShiftAdapter":
        """Unified one-line setup for a single-environment policy (VLA, Diffusion, ACT, RL).

        Calibrates nominal kinematics from one clean rollout `(states, actions, next_states)`.
        `mode="auto"` uses interleaved 80/20 held-out validation across all trajectory phases to distinguish
        `delta` vs position-target control (`pd` when diagonal servo forward `R^2 >= 0.50`, else `absolute`)
        and detects 0..2 step bus lag. Pass `mode="absolute"` for Cartesian goals whose faults act on `a - s_t`.
        """
        s, a, sn = _to_tensor(states, "cpu"), _to_tensor(actions, "cpu"), _to_tensor(next_states, "cpu")
        ds = sn - s
        if mode == "pd":
            return cls.for_policy(LinearKinematics.from_pd_rollout(s, a, sn, auto_delay=auto_delay), mode="pd", **kwargs)
        if mode == "absolute":
            return cls.for_policy(LinearKinematics.from_nominal_rollout(a - s, ds, auto_delay=auto_delay), mode="absolute", **kwargs)
        if mode == "delta":
            if "action_clip" not in kwargs and float(a.abs().max().item()) > 1.05:
                kwargs["action_clip"] = None
            return cls.for_policy(LinearKinematics.from_nominal_rollout(a, ds, auto_delay=auto_delay), mode="delta", **kwargs)

        def _val_r2(x: torch.Tensor, y: torch.Tensor) -> float:
            best = -1e9
            for lag in range(3 if (auto_delay and len(x) > 6) else 1):
                xl, yl = (x[:-lag], y[lag:]) if lag > 0 else (x, y)
                va = (torch.arange(len(xl)) % 5 == 2) if len(xl) >= 25 else torch.ones(len(xl), dtype=torch.bool)
                tr = ~va if len(xl) >= 25 else va
                b0, _ = LinearKinematics._fit_ols(xl[tr], yl[tr], 1e-4)
                r2 = LinearKinematics._rob_r2(xl[va] @ b0.T, yl[va])
                if lag == 0 or r2 > best + 0.05:
                    best = r2
            return best

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            val_p = _val_r2(a - s, ds) if a.shape == s.shape else -1e9
            if a.shape == s.shape and val_p > _val_r2(a, ds):
                best_pd = -1e9
                for lag in range(3 if (auto_delay and len(a) > 6) else 1):
                    sl, al, snl = (s[lag:], a[:-lag], sn[lag:]) if lag > 0 else (s, a, sn)
                    va = (torch.arange(len(sl)) % 5 == 2) if len(sl) >= 25 else torch.ones(len(sl), dtype=torch.bool)
                    tr = ~va if len(sl) >= 25 else va
                    k_pd = LinearKinematics.from_pd_rollout(sl[tr], al[tr], snl[tr], auto_delay=False)
                    assert k_pd.pd_gain is not None
                    r2 = LinearKinematics._rob_r2((al[va] - sl[va]) * k_pd.pd_gain.unsqueeze(0), snl[va] - sl[va])
                    if lag == 0 or r2 > best_pd + 0.05:
                        best_pd = r2
                if best_pd >= 0.50 * max(val_p, 1e-6):
                    return cls.for_policy(LinearKinematics.from_pd_rollout(s, a, sn, auto_delay=auto_delay), mode="pd", **kwargs)
                return cls.for_policy(LinearKinematics.from_nominal_rollout(a - s, ds, auto_delay=auto_delay), mode="absolute", **kwargs)
        if "action_clip" not in kwargs and float(a.abs().max().item()) > 1.05:
            kwargs["action_clip"] = None
        return cls.for_policy(LinearKinematics.from_nominal_rollout(a, ds, auto_delay=auto_delay), mode="delta", **kwargs)

    def reset(self) -> None:
        """Reset to exact identity (`W = I, c = 0`, empty buffer, delay pipe & GP cache)."""
        self.W = self._eye.clone().requires_grad_(True)
        self.c = torch.zeros(self.action_dim, device=self.device, dtype=torch.float32, requires_grad=True)
        self._opt = torch.optim.Adam([self.W, self.c], lr=self.lr)
        self._z = self._a = self._zn = self._t = None
        self._pipe: deque[torch.Tensor] = deque()
        self._ptr = self._size = self._n_obs = self._tick = self._act_steps = 0
        self._last_opt_steps = self._bic_switches = self._null_holds = 0
        self._gp: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._last_s = self._last_a = self._ep_home = None

    def new_episode(self) -> None:
        """Break rollout contiguity, flush `action_delay` pipe, and clear per-episode `act()` state."""
        self._tick += 2
        self._pipe.clear()
        self._last_s = self._last_a = self._ep_home = None

    @torch.no_grad()
    def act(self, a_policy: TArray, state: ArrayLike, dt: Optional[float] = None, kinematics: Optional[LinearKinematics] = None) -> TArray:
        """One-line single-env control-loop call: observes previous step, updates, returns adapted action.

        Accepts 1D actions or `(H, d_a)` chunks, assuming one executed control step per call (receding horizon);
        for multi-step open-loop chunk execution, call `pullback(chunk)` and `observe()` once per executed step.
        `dt` is an optional dimensionless step-period ratio (`actual_dt / nominal_dt`, e.g. `1.2` for a 20% slower loop).
        """
        kin = self.kinematics if kinematics is None else kinematics
        s_t = _to_tensor(state, self.device).reshape(-1)
        a_t = _to_tensor(a_policy, self.device)
        if self.mode == "pd" and self._ep_home is None:
            self._ep_home = s_t.clone()

        if self._last_s is not None and self._last_a is not None:
            if self.mode == "pd":
                assert kin is not None and kin.pd_gain is not None and self._ep_home is not None
                b_pd = kin.pd_gain.to(self.device)
                ds_pd = (s_t - self._last_s) / float(dt) if (dt is not None and float(dt) > 1e-4) else (s_t - self._last_s)
                self.observe(-b_pd * (self._last_s - self._ep_home), self._last_a, ds_pd)
            else:
                self.observe(self._last_s, self._last_a, s_t, dt=dt)
            self._act_steps += 1
            if kin is not None and self._size >= self.warmup_steps and self._act_steps % self.update_every == 0:
                self.update(kin)

        origin = self._ep_home if self.mode == "pd" else (s_t if self.mode == "absolute" else None)
        u_des = a_t if origin is None else (a_t - origin)
        a_rec = self.pullback(u_des)
        out = a_rec if origin is None else (origin + a_rec)

        self._last_s = s_t.clone()
        self._last_a = a_rec.reshape(-1, self.action_dim)[0].clone()
        return _match_type(out, a_policy)  # type: ignore[return-value]

    @torch.no_grad()
    def observe(self, z_t: ArrayLike, a_t: ArrayLike, z_next: ArrayLike, dt: Optional[float] = None) -> None:
        """Append one reward-free transition `(s_t, a_t, s_{t+1})`; `dt` is optional dimensionless period ratio (`actual_dt / nominal_dt`)."""
        z_t, a_t, z_next = _to_tensor(z_t, self.device).reshape(-1), _to_tensor(a_t, self.device).reshape(-1), _to_tensor(z_next, self.device).reshape(-1)
        if self.action_delay > 0:
            self._pipe.append(a_t)
            if len(self._pipe) <= self.action_delay:
                return
            a_t = self._pipe.popleft()
        self._tick += 1
        if not (torch.isfinite(z_t).all() and torch.isfinite(a_t).all() and torch.isfinite(z_next).all()):
            return
        if dt is not None and float(dt) > 1e-4:
            z_next = z_t + (z_next - z_t) / float(dt)
        if self.action_clip is not None:
            a_t = a_t.clamp(-self.action_clip, self.action_clip)
        if self._z is None:
            zd = z_t.numel()
            self._z = torch.empty((self.window_size, zd), device=self.device)
            self._a = torch.empty((self.window_size, self.action_dim), device=self.device)
            self._zn = torch.empty((self.window_size, zd), device=self.device)
            self._t = torch.empty((self.window_size,), device=self.device, dtype=torch.long)
        i = self._ptr
        self._z[i], self._a[i], self._zn[i], self._t[i] = z_t, a_t, z_next, self._tick
        self._ptr = (i + 1) % self.window_size
        self._size = min(self._size + 1, self.window_size)
        self._n_obs = max(self._n_obs, self._size)

    def _ordered(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._z is not None and self._a is not None and self._zn is not None and self._t is not None
        if self._size < self.window_size or self._ptr == 0:
            n = self._size
            return self._z[:n], self._a[:n], self._zn[:n], self._t[:n]
        p = self._ptr
        return torch.cat([self._z[p:], self._z[:p]]), torch.cat([self._a[p:], self._a[:p]]), torch.cat([self._zn[p:], self._zn[:p]]), torch.cat([self._t[p:], self._t[:p]])

    def transport_action(self, a: torch.Tensor) -> torch.Tensor:
        """Forward action transport `a_eff = a @ W^T + c` (for world models / planners)."""
        if self.action_clip is not None:
            a = a.clamp(-self.action_clip, self.action_clip)
        return a @ self.W.detach().to(a).T + self.c.detach().to(a)

    @torch.no_grad()
    def pullback(self, a_desired: TArray) -> TArray:
        """Damped inverse transport for 1D actions or `(..., H, d_a)` chunks (Torch or NumPy)."""
        a_t = _to_tensor(a_desired, self.device)
        w, c = self.W.detach().float(), self.c.detach().float()
        if float((w - self._eye).norm().item()) < 1e-7 and float(c.norm().item()) < 1e-12:
            out = a_t.clamp(-self.action_clip, self.action_clip) if self.action_clip is not None else a_t.clone()
            return _match_type(out, a_desired)  # type: ignore[return-value]
        af = a_t.reshape(-1, self.action_dim)
        lam = max(float((w * w).sum().item()) / float(max(self._n_obs, 1)), 1e-6)
        a_send = torch.linalg.solve(w.T @ w + lam * self._eye, w.T @ (af - c).T).T
        if self.action_clip is not None:
            a_send = a_send.clamp(-self.action_clip, self.action_clip)
        return _match_type(a_send.reshape(a_t.shape), a_desired)  # type: ignore[return-value]

    @torch.no_grad()
    def gp_residual(self, z: torch.Tensor) -> torch.Tensor:
        """Precomputed-norm GEMM evaluation of heteroscedastic Composite `1 + K_RBF` GP residual."""
        if self._gp is None:
            return torch.zeros_like(z)
        z_ref, ref_sq, alpha, inv_2s2 = self._gp
        zf = z.to(self.device, dtype=torch.float32).reshape(-1, z.shape[-1])
        d2 = ((zf * zf).sum(-1, keepdim=True) + ref_sq - 2.0 * (zf @ z_ref.T)).clamp_min_(0.0)
        return ((1.0 + torch.exp(-d2 * inv_2s2)) @ alpha).to(z).reshape(z.shape)

    @torch.no_grad()
    def predict(self, dynamics_fn: Callable, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Forward prediction via frozen dynamics + contractive `(W, c)` + `1 + K_RBF` GP."""
        zn = dynamics_fn(z, self.transport_action(a))
        if self._gp is not None:
            zn = zn + self.gp_residual(z)
        if self.manifold_proj is not None:
            zn = self.manifold_proj(zn)
        return zn

    @torch.no_grad()
    def _project_contractive(self) -> None:
        u, s, vh = torch.linalg.svd(self.W, full_matrices=False)
        if s[0] > 1.0:
            self.W.copy_(u @ (s.clamp(max=1.0).unsqueeze(1) * vh))
        self.c.clamp_(-1.0, 1.0)

    def _recency_tau(self, n: int) -> torch.Tensor:
        return (2.0 * torch.arange(1, n + 1, device=self.device, dtype=torch.float32)) / float(n + 1)

    @staticmethod
    def _fit_action_em_np(af: np.ndarray, a_obs: np.ndarray, n_iters: int, action_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Scale-invariant 50%-breakdown float64 Motion-SNR EM ridge solver."""
        n, da = af.shape
        af64, yo64 = af.astype(np.float64), a_obs.astype(np.float64)
        u_s = float(action_scale) if action_scale != 1.0 else max(1.0, math.sqrt(max(float(np.median(np.sum(af64 * af64, axis=-1)) / max(da, 1)), 1e-24)))
        at = np.concatenate([af64 / u_s, np.ones((n, 1), np.float64)], axis=1)
        yo = yo64 / u_s
        th0 = np.concatenate([np.eye(da, dtype=np.float64), np.zeros((da, 1), np.float64)], axis=1)
        th, eye_p = th0.copy(), np.eye(da + 1, dtype=np.float64)
        yn2, an2 = np.sum(yo * yo, axis=-1), np.sum(at[:, :da] * at[:, :da], axis=-1)
        ym = max(float(np.median(an2)), 1e-10)
        c_cap = np.maximum(1.0, np.quantile(np.abs(yo), 0.9, axis=0))
        w_obs = yn2 / (yn2 + ym)
        sig2 = max(ym + float(np.median(np.sum((at[:, :da] - yo) ** 2, axis=-1))), 1e-8)
        for it in range(n_iters):
            ei = np.sum((at @ th.T - yo) ** 2, axis=-1)
            w = w_obs / (1.0 + ei / sig2)
            if it > 0:
                sig2 = max(float(np.sum(w * ei) / max(float(np.sum(w)), 1e-6)), 1e-10)
            lam = max((float(da) * sig2) / (1.0 + float(np.sum((th - th0) ** 2))), 1e-6)
            aw = at * w[:, None]
            th_new = np.linalg.solve(aw.T @ at + lam * eye_p, aw.T @ yo + lam * th0.T).T
            th_next = np.concatenate([th_new[:, :da], np.clip(th_new[:, da], -c_cap, c_cap)[:, None]], axis=1)
            if it >= 2 and float(np.linalg.norm(th_next - th)) <= 1e-4:
                th = th_next
                break
            th = th_next
        return th[:, :da].astype(np.float32), (th[:, da] * u_s).astype(np.float32)

    @staticmethod
    def _bandpass_scale(
        af: np.ndarray, a_obs: np.ndarray, w_m: np.ndarray, c_m: np.ndarray, q: Optional[float] = None, med_ref: Optional[float] = None
    ) -> Tuple[float, float]:
        yn2, an2 = np.sum(a_obs * a_obs, axis=-1), np.sum(af * af, axis=-1)
        ref = max(float(np.median(an2)), med_ref or 0.0, 1e-24)
        ref_hi = max(ref, float(np.median(yn2)))
        w_s = (yn2 / (yn2 + ref)) / (1.0 + (yn2 / (4.0 * ref_hi)) ** 2)
        e = np.sum((af @ w_m.T + c_m - a_obs) ** 2, axis=-1)
        w_tot = float(np.sum(w_s))
        if w_tot <= 1e-12:
            return max(float(np.median(e)), 1e-24), 0.0
        if q is not None:
            ord_i = np.argsort(e)
            cw = np.cumsum(w_s[ord_i])
            return max(float(e[ord_i[min(int(np.searchsorted(cw, q * w_tot)), len(e) - 1)]]), 1e-24), w_tot
        med_e = max(float(np.median(e)), 1e-24)
        return max(med_e * math.exp(float(np.sum(w_s * np.log1p(e / med_e)) / w_tot)), 1e-24), w_tot

    @torch.no_grad()
    def _fit_linear(self, kin: LinearKinematics) -> None:
        if self._size < 2:
            return
        z, a, zn, t = self._ordered()
        n, da = a.shape
        n_iters, q_reg, p_dof = min(max(self.opt_steps, 4), 6), float(da + 1), float(da * (da + 1))
        s_floor = max(kin.nominal_var, 1e-24)
        af = a.to("cpu", dtype=torch.float64).numpy()
        a_obs = (zn - z).to("cpu", dtype=torch.float64).numpy() @ kin._b0_pinv.T
        eye_np, zero_np = np.eye(da, dtype=np.float32), np.zeros(da, dtype=np.float32)

        w_fit, c_fit = self._fit_action_em_np(af, a_obs, n_iters, action_scale=kin.action_scale)

        med_full = max(float(np.median(np.sum(af * af, axis=-1))), 1e-24)
        l_rec = 9 * (da + 1)
        if n >= 2 * l_rec:
            ar, yr = af[-l_rec:], a_obs[-l_rec:]
            s_old_r, ne_r = self._bandpass_scale(ar, yr, w_fit, c_fit, med_ref=med_full)
            if ne_r > 2.0 * q_reg:
                w_r, c_r = self._fit_action_em_np(ar, yr, n_iters, action_scale=kin.action_scale)
                s_new_r, _ = self._bandpass_scale(ar, yr, w_r, c_r, med_ref=med_full)
                s_id_r, _ = self._bandpass_scale(ar, yr, eye_np, zero_np, med_ref=med_full)
                s_old = max(s_old_r, s_floor)
                s_new = max(s_new_r * (float(l_rec) / max(float(l_rec) - q_reg, 1.0)), s_floor)
                s_id_rc = max(s_id_r, s_floor)
                if (ne_r * da) * math.log(s_old / min(s_new, s_id_rc)) > (2.0 * p_dof) * math.log(max(ne_r * da, 2.0)):
                    assert self._z is not None and self._a is not None and self._zn is not None and self._t is not None
                    self._z[:l_rec], self._a[:l_rec], self._zn[:l_rec], self._t[:l_rec] = z[-l_rec:], a[-l_rec:], zn[-l_rec:], t[-l_rec:]
                    self._size = self._n_obs = l_rec
                    self._ptr = l_rec % self.window_size
                    af, a_obs = ar, yr
                    w_fit, c_fit = (eye_np, zero_np) if s_id_rc <= s_new else (w_r, c_r)
                    self._bic_switches += 1

        s_id_raw, ne_f = self._bandpass_scale(af, a_obs, eye_np, zero_np)
        s_fit_raw, _ = self._bandpass_scale(af, a_obs, w_fit, c_fit)
        s_id = max(s_id_raw, s_floor)
        s_fit = max(s_fit_raw * (float(len(af)) / max(float(len(af)) - q_reg, 1.0)), s_floor)
        if (ne_f * da) * math.log(s_id / s_fit) <= (2.0 * p_dof) * math.log(max(ne_f * da, 2.0)):
            w_fit, c_fit = eye_np, zero_np
            self._null_holds += 1

        self.W.data.copy_(torch.from_numpy(w_fit).to(self.device))
        self.c.data.copy_(torch.from_numpy(c_fit).to(self.device))
        self._last_opt_steps = n_iters

    def _fit_nonlinear(self, dynamics_fn: Callable) -> None:
        if self._size < 2:
            return
        z, a, zn, t = self._ordered()
        n, h_eff = z.shape[0], 1
        idx = torch.arange(n, device=self.device)
        if self.horizon > 1 and n >= self.horizon:
            m = n - self.horizon + 1
            valid = torch.ones(m, dtype=torch.bool, device=self.device)
            for h in range(1, self.horizon):
                valid &= t[h : m + h] == (t[:m] + h)
            cand = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if cand.numel() > 0:
                idx, h_eff = cand, self.horizon

        z0, a_seq, zn_seq = z[idx], [a[idx + h] for h in range(h_eff)], [zn[idx + h] for h in range(h_eff)]
        wt_s = self._recency_tau(n)[idx + h_eff - 1]
        wt_s = wt_s / wt_s.mean().clamp_min(1e-8)

        with torch.no_grad():
            z_nom = z0
            e_obs_i = torch.zeros(idx.numel(), device=self.device)
            e_nom_i = torch.zeros(idx.numel(), device=self.device)
            for h in range(h_eff):
                e_obs_i = e_obs_i + (zn_seq[h] - (z0 if h == 0 else zn_seq[h - 1])).pow(2).sum(-1)
                z_nom = dynamics_fn(z_nom, a_seq[h])
                e_nom_i = e_nom_i + (z_nom - zn_seq[h]).pow(2).sum(-1)
            denom = ((wt_s * (e_obs_i + e_nom_i)).sum() + 1e-8).detach()

        prev: Optional[float] = None
        for step in range(self.opt_steps):
            self._opt.zero_grad(set_to_none=True)
            z_cur, wt = z0, self.W.T
            err_i = torch.zeros(idx.numel(), device=self.device)
            for h in range(h_eff):
                z_cur = dynamics_fn(z_cur, a_seq[h] @ wt + self.c)
                err_i = err_i + (z_cur - zn_seq[h]).pow(2).sum(-1)
            prior = (self.action_dim / float(idx.numel())) * torch.log1p((self.W - self._eye).pow(2).sum() + self.c.pow(2).sum())
            loss = (wt_s * err_i).sum() / denom + prior
            loss.backward()
            self._opt.step()
            self._project_contractive()
            self._last_opt_steps = step + 1
            val = float(loss.item())
            if prev is not None and step >= 1 and abs(prev - val) <= 1e-4 * max(abs(prev), 1e-8):
                break
            prev = val

    @torch.no_grad()
    def _fit_gp(self, dynamics_fn: Callable) -> None:
        if self._size < 2:
            self._gp = None
            return
        z, a, zn, _ = self._ordered()
        res = (zn - dynamics_fn(z, a @ self.W.detach().T + self.c.detach())).float()
        inv_2s2 = 0.5 / (zn - z).pow(2).sum(-1).mean().clamp_min(1e-8)
        z_sq = (z * z).sum(-1, keepdim=True)
        d2 = (z_sq + z_sq.T - 2.0 * (z @ z.T)).clamp_min_(0.0)
        k_mat = 1.0 + torch.exp(-d2 * inv_2s2)
        k_mat.diagonal().add_(1.0 / self._recency_tau(z.shape[0]))
        try:
            chol = torch.linalg.cholesky(k_mat)
        except RuntimeError:
            k_mat.diagonal().add_(1e-4)
            try:
                chol = torch.linalg.cholesky(k_mat)
            except RuntimeError:
                self._gp = None
                return
        self._gp = (z.clone(), z_sq.T.clone(), torch.cholesky_solve(res, chol), inv_2s2)

    def update(self, dynamics_fn: Callable, fit_gp: Optional[bool] = None) -> None:
        """Reward-free online update (auto-dispatches ~1.8 ms linear EM-IRLS vs nonlinear MAP + GP)."""
        if isinstance(dynamics_fn, LinearKinematics):
            self._fit_linear(dynamics_fn)
            if fit_gp is True:
                self._fit_gp(dynamics_fn)
            else:
                self._gp = None
        else:
            self._fit_nonlinear(dynamics_fn)
            if fit_gp is not False:
                self._fit_gp(dynamics_fn)

    @torch.no_grad()
    def save_calibration(self, path: str) -> None:
        """Save compact `(W, c)` calibration parameters (24-336 Byte payload, excl. `.pt` header) for same-robot transfer."""
        torch.save({"action_dim": self.action_dim, "n_obs": int(self._n_obs), "W": self.W.detach().cpu(), "c": self.c.detach().cpu()}, path)

    @torch.no_grad()
    def load_calibration(self, path: str) -> None:
        """Load `(W, c)` calibration parameters (validates shape & finiteness; preserves <=1x and >1x gains)."""
        st = torch.load(path, map_location="cpu", weights_only=True)
        if int(st["action_dim"]) != self.action_dim:
            raise ValueError(f"Calibration action_dim={st['action_dim']} != {self.action_dim}")
        w_t, c_t = st["W"].to(self.device, dtype=torch.float32), st["c"].to(self.device, dtype=torch.float32)
        if tuple(w_t.shape) != (self.action_dim, self.action_dim) or tuple(c_t.shape) != (self.action_dim,):
            raise ValueError(f"Calibration shape mismatch: W={tuple(w_t.shape)}, c={tuple(c_t.shape)} for action_dim={self.action_dim}.")
        if not (torch.isfinite(w_t).all() and torch.isfinite(c_t).all()):
            raise ValueError("Calibration contains non-finite values.")
        self.W.data.copy_(w_t)
        self.c.data.copy_(c_t)
        self._n_obs = max(int(st.get("n_obs", 100)), 1)

    @torch.no_grad()
    def diagnostics(self) -> dict:
        return {
            "buffer_size": self._size,
            "w_delta_fro": float(torch.linalg.matrix_norm(self.W - self._eye, ord="fro").item()),
            "c_norm": float(self.c.norm().item()),
            "w_max_sv": float(torch.linalg.svdvals(self.W)[0].item()),
            "last_opt_steps": int(self._last_opt_steps),
            "bic_switches": int(self._bic_switches),
            "null_holds": int(self._null_holds),
            "gp_ready": self._gp is not None,
        }


GPDualMAP = ShiftAdapter
