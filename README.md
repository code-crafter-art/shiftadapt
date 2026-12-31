# ShiftAdapt

**Online test-time adaptation and calibration middleware for frozen robotics models (`LeRobot`, VLAs, Diffusion Policy, ACT, RL, and World Models).**

[English](README.md) · [简体中文](README_CN.md) · [Quickstart](#quickstart) · [Demos](#demos) · [Benchmarks](#benchmarks) · [Robustness & Fuzzer](#robustness--automated-fuzz-suite) · [How It Works](#how-it-works) · [FAQ](#faq) · [`llms.txt`](llms.txt) · [Open in Colab](https://colab.research.google.com/github/code-crafter-art/shiftadapt/blob/main/examples/quickstart_colab.ipynb)

[![Single File](https://img.shields.io/badge/core-628%20lines-blue.svg)](shiftadapt/adapter.py)
[![Latency](https://img.shields.io/badge/CPU%20update-~1.96%20ms-green.svg)](#benchmarks)
[![Fuzz Suite](https://img.shields.io/badge/fuzz%20tests-270%2B%20robots-brightgreen.svg)](tests/test_robustness_fuzz.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

**ShiftAdapt** (algorithm: **GP-Dual-MAP**) is a single-file PyTorch + NumPy middleware (`628` lines) that sits between a frozen robot policy or planning world model and the robot controller. From raw proprioceptive transitions `(s_t, a_t, s_{t+1})` alone, it adapts online to **wrist/hand-eye camera bumps, slipped joint encoders, cross-joint coupling, motor wear, over-gain hardware, 1-step bus lag, variable control timing, sensor spikes, and mid-episode faults** in **~1.96 ms on CPU** using **24–336 Bytes** of calibration parameters (`4(d_a^2 + d_a)` float32 bytes, excluding `.pt` serialization headers)—without retraining, task rewards, or modifying base model weights.

> **Verification scope:** Evaluated in physics simulation across 12 suites (`LIBERO-Long`, `LIBERO-Spatial`, `LIBERO-Object`, `LIBERO-Goal`, `PushT`, `ALOHA`, `Meta-World`, `mt80`, `DMControl`, `MyoSuite`, `DINO-WM`, `LeWM`) plus a 270+ robot automated fuzzer. Physical hardware trials have not yet been run by the authors; run `python -m shiftadapt clean_rollout.npz` before live deployment or submit a [Hardware Report](.github/ISSUE_TEMPLATE/hardware_report.md).

---

## Quickstart

Dependencies: `torch>=2.0`, `numpy>=1.21`.

```bash
git clone https://github.com/code-crafter-art/shiftadapt.git && cd shiftadapt
pip install -e .                         # or copy shiftadapt/adapter.py (628 lines) directly

python -m shiftadapt                     # 2-second CPU self-check
python -m shiftadapt clean_rollout.npz   # pre-flight mode, lag, R^2, cond(B0), and shadow dry-run
python tests/test_adapter.py             # 12 unit & adversarial regression tests
python tests/test_robustness_fuzz.py     # 270+ randomized robot fuzzer & 5x5 noise/spike phase map (~35s CPU)
```

### 1. Any Frozen Policy (VLA, Diffusion Policy, ALOHA ACT, SO-100, Reactive RL, Quadruped)

One unified interface calibrates nominal kinematics with Cauchy-IRLS from a single rollout (robust even to noisy or stalled calibration data), using interleaved 80/20 held-out validation to detect `delta` vs `pd` servo control and `0–2` step bus lag (pass `mode="absolute"` explicitly for Cartesian relative-target policies such as `PushT`):

```python
from shiftadapt import ShiftAdapter

# 1. Calibrate once on one nominal rollout
adapter = ShiftAdapter.from_rollout(states, actions, next_states)  # mode="absolute" for PushT-like targets

# 2. One line in your single-env receding-horizon control loop (NumPy or PyTorch, 1D or (H, d_a) chunks)
adapter.new_episode()
for step in range(max_steps):
    a_send = adapter.act(a_policy, state=s_t, dt=dt_ratio)  # dt_ratio = actual_dt / nominal_dt (optional)
    obs, *_ = env.step(a_send)

# Optional: save 24–336 Bytes of (W, c) for 0-step transfer to unseen tasks on the same robot/frame
adapter.save_calibration("arm_calib.pt")
new_adapter.load_calibration("arm_calib.pt")
```

*Note on multi-step open-loop chunks:* `act()` accepts `(H, d_a)` chunks assuming one executed control step per call (receding horizon). If your stack executes an entire open-loop chunk before observing again, call `pullback(chunk)` once and `observe()` after each executed step. For full 6-DOF `SE(3)` pose control, pair two 3D instances (`96 Bytes` total) on `[dx, dy, dz]` and `[dwx, dwy, dwz]` instead of mixing meters and radians in one `6×6` matrix.

### 2. Any Frozen Planning World Model (`TD-MPC2`, `DINO-WM`, `LeWM`, `MyoSuite`)

```python
from shiftadapt import ShiftAdapter, simnorm_proj

adapter = ShiftAdapter(
    action_dim=wm.action_dim, device=device, window_size=500, horizon=3,
    manifold_proj=lambda z: simnorm_proj(z, 8),   # None + window_size=25, horizon=1 for 1-step visual WMs
)
adapter.observe(z_t, a_t, z_next)
if step % 5 == 0:
    adapter.update(wm.next)

z_next_hat = adapter.predict(wm.next, z_t, a_t)   # wm.next stays frozen
a_eff = adapter.transport_action(a_t)             # pass to frozen reward / Q heads
```

**Integration templates:** [HuggingFace LeRobot Wrapper](examples/wrap_lerobot_policy.py) · [ROS2 (`rclpy`) Node](examples/ros2_node_template.py) · [TD-MPC2](examples/plug_into_tdmpc2.py) · [DINO-WM / LeWM](examples/plug_into_dinowm.py) · [5-Interface Demo](examples/plug_into_lerobot_vla.py).

---

## Demos

All 12 demos below show distinct robot morphologies and tasks with frozen base weights and zero reward feedback.

| **3.617B $\pi_{0.5}$ VLA (`LIBERO-Long` Kitchen, 48 Bytes)**<br>3D $SO(3)$ + wear + bias + 2 mm noise + 5% spikes<br>Frozen: `FAIL (520)` · ShiftAdapt: **`SUCCESS (369)`** | **262.7M Diffusion Policy (`PushT`, 24 Bytes)**<br>53.7° rot + anisotropic wear + bias + noise + 5% spikes<br>Frozen: `FAIL (0.26)` · ShiftAdapt: **`OK (0.97)`** |
| :---: | :---: |
| ![Pi0.5 Kitchen 3D SO3](assets/libero_pi05_3B_3d_so3_compound.gif) | ![Diffusion Policy 263M PushT](assets/pusht_diffusion_263M_compound.gif) |

| **51.6M 14-DOF ALOHA ACT (`TransferCube`, 336 Bytes)**<br>Slipped encoder zero-point (`±0.18 rad` on 12 joints)<br>Frozen: `FAIL (R=0/4)` · ShiftAdapt (`2×6D`): **`SUCCESS (R=4/4)`** | **12-DOF Quadruped RL (`DMControl`, 624 Bytes, No Planner)**<br>Front-Left $\leftrightarrow$ Front-Right leg cable swap (`auto mode=pd, lag=1`)<br>Frozen: `FAIL (R=35.2)` · ShiftAdapt: **`RUNS (R=494.9)`** |
| :---: | :---: |
| ![ALOHA ACT 14-DOF Bimanual](assets/aloha_act_14dof_bimanual.gif) | ![Quadruped 12-DOF Leg Swap](assets/quadruped_12dof_leg_swap.gif) |

<details>
<summary><b>More Demos (8 distinct morphologies & tasks: 6-DOF SE(3), Drawer, Microwave 0-Step ZT, Reactive RL, Basketball WM, 39-Muscle Hand, 21-DOF Humanoid, Bipedal Walker)</b></summary>

<br>

| **3.6B $\pi_{0.5}$ Full 6-DOF `SE(3)` (`Stove + Moka`, 96 Bytes)**<br>Coupled pos + wrist fault · Frozen: `FAIL (520)` · ShiftAdapt: **`SUCCESS (255)`** | **3.6B $\pi_{0.5}$ Open Drawer & Bowl (`ee_rot90`, 48 Bytes)**<br>Frozen: `FAIL (520)` · ShiftAdapt: **`SUCCESS (244)`** |
| :---: | :---: |
| ![Pi0.5 6-DOF SE3 Stove](assets/libero_pi05_3B_6dof_se3.gif) | ![Pi0.5 Drawer Rot90](assets/libero_pi05_3B_drawer_rot90.gif) |

| **450M SmolVLA 0-Step Transfer (`Unseen Microwave`, 48 Bytes)**<br>Calibrated on drawer $\to$ 0 target steps · Frozen: `FAIL (520)` · ShiftAdapt: **`SUCCESS`** | **Reactive RL Policy (`Meta-World Peg Insert`, 48 Bytes)**<br>No planner · 3D $SO(3)$ + spikes · Frozen: `FAIL (R=6)` · ShiftAdapt: **`OK (R=1241)`** |
| :---: | :---: |
| ![SmolVLA Microwave Transfer](assets/libero_microwave_mug_ee_rot90.gif) | ![Reactive RL Peg Insert](assets/rl_policy_3d_so3_48b.gif) |

| **7-DOF Arm World Model — Basketball Dunk (`ee_rot90`, 80 Bytes)**<br>Frozen: `FAIL (0.9)` · 5M TTT: `FAIL (6.8)` · ShiftAdapt: **`OK (1505.0)`** | **39-Muscle Biomechanical Hand (`MyoSuite Key Turn`)**<br>3× spastic damping · Frozen: `FAIL (-25.6)` · 5M TTT: `FAIL (-122.5)` · ShiftAdapt: **`OK (490.1)`** |
| :---: | :---: |
| ![Meta-World Basketball](assets/mw_basketball_ee_rot90.gif) | ![MyoSuite 39-Muscle Key Turn](assets/myo_key_turn_damping3x.gif) |

| **21-DOF Humanoid World Model (`DMControl`)**<br>3× joint damping · Frozen: `204.4` · 5M TTT: `324.1` · ShiftAdapt: **`499.1`** | **Bipedal Walker (`DMControl`, Left $\leftrightarrow$ Right Leg Swap)**<br>Frozen: `174.9` · 5M TTT: `75.1` · ShiftAdapt: **`964.5`** |
| :---: | :---: |
| ![Humanoid 21-DOF 3x Damping](assets/hard_humanoid_damping3x_gp.gif) | ![Walker Leg Swap](assets/hard_walker_leg_swap.gif) |

</details>

---

## Benchmarks

One frozen `628`-line file across all 6 robotics paradigms, 12-DOF locomotion, and unseen task suites (frozen base weights verified by SHA-256 / parameter checksum, reward-free, `0.00%` unplug forgetting):

| Paradigm | Benchmarked Checkpoints | Parameter Payload | Update Time | Clean | Shifted (Frozen $\to$ ShiftAdapt) |
|---|---|---:|---:|---:|---|
| **Foundation VLA** | **$\pi_{0.5}$ (3.617B)** (`LIBERO-Long` + 3 Unseen Suites) | **48–96 Bytes** | **~1.80–2.47 ms** CPU | `90–100%` | 6-DOF `SE(3)` `0%` $\to$ **`83.3%`** · `A→B` `0%` $\to$ **`100.0%`** · Cross-Suite 48-Byte ZT `0%` $\to$ **`100.0%` (6/6)** |
| **Diffusion Policy** | **Diffusion Policy (262.7M)** (`lerobot/diffusion_pusht`, raw pixels) | **24 Bytes** | **~1.96 ms** CPU | `80.0%` | 6-shift avg `20.0%` $\to$ **`73.3%`** (`A→B 80%`, `drift 70%`, `lag1+rot90 70%`, `compound+spikes 70%`) |
| **Bimanual ACT** | **14-DOF ALOHA ACT (51.6M)** (`AlohaTransferCube`, 120 eps) | **336 Bytes** | **~4.6 ms** CPU | `50.0%` | 5-shift avg `2.0%` $\to$ **`38.0%`** (all 5 shifts `>0%`: `0.65× wear 60%`, `offset 40%`, `spikes 40%`, `drift 10%`) |
| **Reactive RL & Unseen Tasks** | **Frozen `TD-MPC2` Actor** (`Meta-World` Core + Unseen5 + Unseen7 + **MT80 Unseen12**) | **48 Bytes** | **~1.96 ms** CPU | `94–100%` | **MT80 Unseen12** `63.0%` $\to$ **`84.3%`** · Unseen5 `31.1%` $\to$ **`68.9%`** · Core `34.7%` $\to$ **`51.4%`** |
| **12-DOF Quadruped** | **Frozen `TD-MPC2` Actor** (`quadruped-run`, no planner, 70 eps) | **624 Bytes** | **0.55 ms/step** | `708.3` | Hard 4-shift return `95.3` $\to$ **`356.9`** (`flip 25→398.5`, `swap+flip+wear 41→389.5`, `swap 27→348.1`) |
| **Visual & Latent WMs** | **DINO-WM (62M)**, **LeWM (10.8M)**, **TD-MPC2 (5M / 48.8M)** | **24 Bytes**–6 KB | GPU CEM / `~29 ms` | `100.0%` | DINO-WM **`74.7%`** · LeWM **`89.3%`** · MW-14 **`89.1%`** *(parity `100%`)* · MyoSuite **`32.2%`** · DMC **`513.6`** |

*Interface-compatible (not yet benchmarked):* `OpenVLA`, `GR00T`, `RDT`, `Octo`, `SO-100`, `Franka`, `UR5`, `SAC`/`PPO`/`BC`.

---

## Robustness & Automated Fuzz Suite

Testing only fixed simulator benchmarks misses edge cases. `tests/test_robustness_fuzz.py` runs **270+ randomized robots and a 2D operating-envelope map in ~35 seconds on CPU** (also enforced in GitHub Actions CI):

- **Crash & Numerical Safety (`120/120`):** Random `1..39 DOF`, `1e-4..1e4` unit scaling, dead actuators, NaN/Inf bursts, rank-0 windows, variable `dt`, and `0..2` lag $\to$ **0 crashes, 0 NaNs**.
- **Clean-Robot Safety Audit (`56/60`):** Healthy robots under 2–10% unmodeled noise, 5% drag, 15% stalls, and glitches $\to$ **6.7% false-positive rate, worst tracking error ratio `1.00×`**.
- **Severe Fault Recovery (`88/90 = 97.8%`):** Random `SO(d)` rotations + anisotropic `[0.55×..1.75×]` gains + bias + dirty calibration (8% spikes + 20% stalls) + up to 35% online stalls and 8% spikes $\to$ **`97.8%` reduce tracking error by `>75%`**.
- **Metamorphic Invariances (`4/4 PASS`):** Exact 8-order unit scaling (`<1e-4`), channel-permutation equivariance (`<1e-3`), 65%-idle ALOHA gravity-sag PD recovery, and 12-DOF correlated low-rank trajectory guard.

**2D Operating Envelope (`Noise_rel × State_Spike_Rate`, 3D `rot90 + bias`, tracking error reduction; note `p` state spikes corrupt `~2p` transitions):**

| Relative Noise / State Spike Rate | `0%` | `5%` (~10% trans.) | `10%` (~19% trans.) | `15%` (~28% trans.) | `20%` (~36% trans.) |
|---|---:|---:|---:|---:|---:|
| **`0%`** | `98.5%` | `98.6%` | `98.6%` | `96.1%` | `88.9%` |
| **`5%`** | `97.0%` | `97.1%` | `97.3%` | `96.9%` | `74.4%` |
| **`15%`** | `90.6%` | `93.0%` | `91.3%` | `88.2%` | `84.6%` |
| **`30%`** | `86.5%` | `85.5%` | `86.8%` | `81.3%` | `31.3%` |
| **`50%`** | `32.1%` | `27.4%` | `10.3%` | `0.0%` | `0.0%` |

<details>
<summary><b>Detailed Benchmarks: Unseen Suites, Extreme Real-Physics Noise Stress, WM Tables & CPU Latency (3–39 DOF)</b></summary>

<br>

#### 1. Foundation VLA (`3.617B pi0.5`, Frozen SHA-256 Verified, 48–96 Bytes)

| Suite (`LIBERO-Long` & 3 Unseen `LIBERO` Suites, `628`-line frozen build) | Frozen | **ShiftAdapt** | Notes |
|---|---:|---:|---|
| **3 Unseen LIBERO Suites — Clean** (`spatial`, `object`, `goal`, 9 tasks) | `100.0%` | **`100.0%` (9/9)** | Zero degradation across all 3 unseen suites (`from_rollout` auto `delta`) |
| **Cross-Suite 48-Byte 0-Step Transfer** (`spatial` $\to$ `object + goal`, `rot90`) | `0.0%` | **`100.0%` (6/6)** | Calibrated on 1 `spatial` task (`dW=1.957`), 0 target steps on unseen suites |
| **3 Unseen LIBERO Suites — Cold-Start Single-Episode** (`rot90` / `so3+spikes`) | `0.0%` / `0.0%` | **`44.4%` / `33.3%`** | Single-episode cold start (`spatial 66.7%`, `object 33.3%`) |
| **LIBERO-Long — Full 6-DOF `SE(3)` Coupled Pos + Wrist** (`2×3D = 96 Bytes`) | `0.0%` | **`83.3%` (10/12)** | `3.96 ms` CPU (`0.2 mm / 1 mrad` + 5% spikes) |
| **LIBERO-Long — Mid-Episode Fault A $\to$ B Reversal** (step 120) | `0.0%` | **`100.0%` (4/4)** | `1.76 ms` CPU; Dual BIC prunes stale pre-switch buffer |
| **LIBERO-Long — 1.8× Over-Gain** (`Pure` / `+ 3D SO(3)`) | `75.0%` / `0.0%` | **`75.0%` / `75.0%`** | `1.80–1.90 ms` CPU |
| **LIBERO-Long — 3D $SO(3)$ + Wear + Bias + 2 mm Noise + 5% Spikes** | `0.0%` | **`58.3%` (7/12)** | `2.32 ms` CPU (manual `LinearKinematics(B0)`) |
| **LIBERO-Long — All 10 Kitchens Clean** (manual `B0`, `nominal_var=0`) | `100.0%` | **`90.0%` (9/10)** | Mean `dW = 0.283`, `2.47 ms` CPU (`100.0%` when calibrated via `from_rollout`) |

*Prior full-suite checks (same core algorithm):* `LIBERO-Long Full60` `10.0% -> 80.0%` (48/60), `SmolVLA 450M` Clean `100.0%` & Drift `80.0%` (noisier 50-step open-loop chunks limit `rot90` to `20.0%`).

#### 2. Diffusion Policy (262.7M), 14-DOF ALOHA ACT (51.6M), Reactive RL & Unseen Tasks

| Suite & Model | Clean (Frozen $\to$ Ours) | Shifted Avg (Frozen $\to$ Ours) | Key Per-Shift Breakdown |
|---|---:|---:|---|
| **262.7M Diffusion Policy** (`PushT`, raw pixels, 140 eps, `24 Bytes`) | `80.0%` $\to$ **`80.0%`** (`R: 0.894→0.912`) | `20.00%` $\to$ **`73.33%`** (`+53.33 pp`) | `A→B 0%→80%` · `drift 20%→70%` · `lag1+rot90 0%→70%` · `compound+spikes 0%→70%` · `rot90 0%→60%` · `1.8× 100%→90%` |
| **51.6M 14-DOF ALOHA ACT** (`TransferCube`, 120 eps, `336 Bytes`, held-out `seed=999`) | `50.0%` $\to$ **`50.0%`** (`R: 2.80→2.80`) | `2.00%` $\to$ **`38.00%`** (`+36.00 pp`) | `0.65× wear 0%→60%` · `zero-offset 0%→40%` · `1.5× overgain 10%→40%` · `35°+spikes 0%→40%` · `drift 0%→10%` |
| **MT80 12 Unseen Tasks** (`48.8M` frozen actor, `48 Bytes`) | `97.22%` $\to$ `94.44%` | `62.96%` $\to$ **`84.26%`** (`+21.30 pp`) | Zero per-task tuning across 12 unseen manipulation tasks (`plate-slide 0→100%`, `coffee-push 0→100%`) |
| **Meta-World Unseen 5** (120 eps, `48 Bytes`) | `100.0%` $\to$ **`100.0%`** | `31.11%` $\to$ **`68.89%`** (`+37.78 pp`) | `rot90 0%→80.0%` · `so3+spikes 13.3%→53.3%` · `drift 80.0%→73.3%` |
| **Meta-World Unseen 7 Harder** (210 eps, `48 Bytes`) | `66.67%` $\to$ **`71.43%`** | `17.86%` $\to$ **`42.86%`** (`+25.00 pp`) | `so3+spikes 0%→52.4%` · `rot90 0%→47.6%` (`pick-place-wall 100%`, `push-wall 100%`) |
| **Meta-World Core 4** (168 eps, `48 Bytes`) | `100.0%` $\to$ **`100.0%`** | `34.72%` $\to$ **`51.39%`** (`+16.67 pp`) | `rot90 0%→58.3%` · `so3+spikes 16.7%→58.3%` · `1.8× 100%→100%` |
| **12-DOF Quadruped RL** (`quadruped-run`, 70 eps, `624 Bytes`, `auto pd, lag=1`) | `711.8` $\to$ `708.3` | Hard 4-shift `95.3` $\to$ **`356.9`** | `flip_2legs 25→398.5` · `swap+flip+wear 41→389.5` · `leg_swap 27→348.1` *(GIF `35.2→494.9`)* · `wear 288→292` |
| **38-DOF Dog** (`dog-run`, nonlinear `wm.next + pullback`, honest high-DOF boundary) | `51.5` $\to$ **`70.7`** | `swap_10_pairs 9.6` $\to$ **`19.3`** (`2.0×`) | Linear `R^2 = 0.1445 < 0.50` triggers pre-flight warning; nonlinear `F_0(s,a)` required for high-DOF torque plants |

#### 3. Real-Physics Extreme Sensor Noise & Spike Stress (`Meta-World` 3 Tasks, `rot90`, `30 mm` Spikes)

| Sensor Noise ($\sigma$) + `30 mm` Outlier Spike Rate | `0 mm / 0%` | `2 mm / 5%` | `5 mm / 10%` | `10 mm / 15%` | `15 mm / 20%` |
|---|---:|---:|---:|---:|---:|
| **Frozen Policy** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **ShiftAdapt (48 Bytes)** | `44.4%` *(4/9)* | **`66.7%`** *(6/9)* | **`44.4%`** *(4/9)* | `22.2%` *(2/9)* | `11.1%` *(1/9)* |

#### 4. Visual & Latent Planning World Models

| Benchmark & Frozen Backbone | Frozen | AdaWM | Full-FT TTT | **ShiftAdapt** | Adapted Params |
|---|---:|---:|---:|---:|---:|
| **62M `DINO-WM Wall`** — 3 shifts (75 eps) | `36.00%` | `38.67%` | `68.00%` *(20M)* | **`74.67%`** | `6` *(24 Bytes)* |
| **10.8M `LeWM TwoRoom`** — 3 shifts (75 eps) | `38.22%` | `44.89%` | `67.11%` *(10.8M)* | **`89.33%`** | `6` *(24 Bytes)* |
| **Meta-World 14 Tasks (7-DOF Arm)** — 6 shifts (4,200 eps) | `75.24%` | `75.71%` | `78.33%` *(5M)* | **`89.05%`** *(628L parity: Clean `100%`, `rot90 100%`)* | `20` *(80 Bytes)* |
| **48.8M `mt80` 80-Task Generalist** (`rot90` src / 0-step ZT) | `0%` / `0%` | — | `0%` / `10%` | **`90.0%` / `80.0%`** *(unplug forgetting `0.00 pp`)* | `20` *(80 Bytes)* |
| **MyoSuite 39-Muscle Hand** — 3 shifts (360 eps) | `18.89%` | `21.11%` | `31.11%` *(5M)* | **`32.22%`** *(only method solving 6-pair tendon swaps)* | `1,560` *(6,240 Bytes)* |
| **DMControl 5 Robots (6–38 DOF)** — 5 physics shifts (1,000 eps) | `448.16` | `496.50` | `500.39` *(5M)* | **`513.63`** *($p=0.035$)* | `42–1,482` |

#### 5. Measured CPU Latency (`python examples/benchmark_latency.py`, Frozen `628L`, PyTorch 2.8, `N=300`, 16-step chunks)

| Robot Configuration | `action_dim` | Parameter Payload | `update(kin)` CPU | `pullback(16, d_a)` |
|---|---:|---:|---:|---:|
| 3D EEF Delta (`π0.5`, `SmolVLA`, RL) | `3` | `48 Bytes` | `1.96 ms` | `123.9 μs` |
| 6-DOF Single Arm Block (`ALOHA` arm) | `6` | `168 Bytes` | `2.29 ms` | `126.4 μs` |
| 7-DOF Joint Arm | `7` | `224 Bytes` | `2.57 ms` | `147.5 μs` |
| 14-DOF Bimanual (`2×7` dense / `2×6` split) | `14` | `840 Bytes` / `336 Bytes` | `3.61 ms` | `166.2 μs` |
| 39-Muscle Hand (`MyoSuite`) | `39` | `6,240 Bytes` | `4.75 ms` | `54.7 μs` |

</details>

---

## How It Works

### 1. One Physical Decomposition for Both Policies and World Models

Around any frozen nominal predictor $F_0$ (either a pretrained neural world model or a linear nominal kinematics model $F_0(s, a) = s + B_0 a$), ShiftAdapt factors real-world shifts into an **input-space affine action transport** $(W, c) \in \mathbb{R}^{d_a \times d_a} \times \mathbb{R}^{d_a}$ plus an **output-space state residual** $r_{\text{GP}}(s)$:

```math
F_{\text{real}}(s, a) \approx \Pi_{\mathcal{M}}\left(F_0(s, W a + c) + r_{\text{GP}}(s)\right)
```

- **Forward mode (World Models — `predict`):** Evaluates $F_0(z, W a + c) + r_{\text{GP}}(z)$ and applies `manifold_proj` unconditionally (for TD-MPC2, `simnorm_proj` performs group-wise non-negative L1 simplex normalization). Base weights stay frozen (`0.00%` forgetting).
- **Inverse mode (Policies — `act` / `pullback`):** Once $(W, c)$ is identified online, ShiftAdapt sends the **Wishart scale-invariant damped inverse** so the shifted robot executes $W a_{\text{send}} + c \approx a_{\text{des}}$:

```math
a_{\text{send}} = \left(W^\top W + \lambda I\right)^{-1} W^\top (a_{\text{des}} - c), \qquad \lambda = \max\left(\frac{\lVert W \rVert_F^2}{\max(N, 1)},\ 10^{-6}\right)
```

Notice $\lambda = \lVert W \rVert_F^2 / N$ equals the Wishart matrix estimation variance $d_a / N$ for orthogonal $W$ (preventing early underdetermined inversions from destabilizing high-DOF robots like 12-DOF quadrupeds) while remaining **exact scale-invariant** across arbitrary action units (`1e-4` to `1e+4`).

### 2. Robust Offline Interface Calibration (`from_rollout`)

All three control interfaces reduce to $\Delta s_t \approx B_0 u_t$ ($u_t = a_t$ for `delta`, $u_t = a_t - s_t$ for `absolute`, and $\Delta q_t + \operatorname{diag}(b_{\text{pd}})(q_t - q_0) \approx \operatorname{diag}(b_{\text{pd}})(W u_{\text{send}} + c)$ for 1st-order `pd` position servos):

- **4-iteration Cauchy-IRLS calibration (`_fit_ols` & `from_pd_rollout`):** Nominal $B_0$ and diagonal PD servo gains $b_{\text{pd}} \in [0.05, 1.5]$ (initialized with physics-enveloped clamping $|\Delta q| \le 1.5|q_{\text{cmd}} - q|$) remain accurate even when the calibration rollout contains 15% `10×` spikes and 25% wall stalls.
- **Interleaved 80/20 validation + Geman-McClure bounded $R^2$:** Evaluates held-out folds (`t % 5 == 2`) across every trajectory phase (safe on non-stationary rollouts with idle/parked tails) to choose `delta` vs `pd`/`absolute` and `0–2` step bus lag.
- **Empirical Q3 (`0.75`) dead-zone variance floor (`nominal_var`):** Measures real unmodeled contact/sensor variance on the nominal rollout to anchor the online BIC dead-zone floor $s_{\text{floor}}$.

### 3. Online Policy Solver: 50%-Breakdown `float64` Motion-SNR EM-IRLS + Cauchy-Log Dual BIC

Observed transitions project into action space via $\hat{a}^{\text{obs}}_i = B_0^+ \Delta s_i$ and solve a tiny $(d_a + 1)\times(d_a + 1)$ system in `float64` ($\Theta = [W, c]$, $\Theta_0 = [I, 0]$):

1. **50%-breakdown Motion-SNR Cauchy-EM ridge:** Normalizes by action scale, anchors energy via `median` (50% breakdown point instead of fragile `mean`), and iterates:

   ```math
   w_i = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + m_a} \cdot \frac{1}{1 + e_i / \sigma^2}, \qquad \lambda = \frac{d_a \sigma^2}{1 + \lVert \Theta - \Theta_0 \rVert_F^2}
   ```

   Empirical-Bayes ridge automatically shrinks unexcited directions toward $I$ while cleanly tracking both wear (`<1×`) and over-gain (`1.5×–1.8×`) hardware—with no hard-coded singular-value cap.

2. **Overgain-invariant redescending bandpass & Cauchy-log scale:** With $m_e = \operatorname{median}(e)$ and normalized output energy $r_{\text{hi}}$, each transition carries weight and scale:

   ```math
   r_{\text{hi}} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\max(\text{ref},\ \operatorname{median}(\lVert \hat{a}^{\text{obs}} \rVert_2^2))}, \qquad w_{s,i} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + \text{ref}} \cdot \frac{1}{1 + (r_{\text{hi}} / 4)^2}
   ```

   ```math
   \hat{\sigma}^2 = m_e \exp\left(\frac{\sum_i w_{s,i} \ln(1 + e_i / m_e)}{\sum_i w_{s,i}}\right)
   ```

   This simultaneously zeros out stalls, preserves `1.8×` over-gain motion, bounds contact/sensor outliers without sorting, and uses 100% of samples.

3. **Dead-zone Dual Schwarz BIC ($L = 9(d_a + 1)$, $q = d_a + 1$, $p = d_a(d_a + 1)$):** Both the change-point gate ($N \ge 2L$, pruning stale history on mid-episode switches) and the null-hypothesis gate (locking exact $(I, 0)$ on healthy robots) apply the exact finite-sample Gauss correction $n / (n - q)$ and empirical dead-zone floor $\max(\hat{\sigma}^2, s_{\text{floor}})$:

   ```math
   (n_{\text{eff}} d_a)\ln\left(\frac{s_0}{s_1}\right) > 2 p \ln(n_{\text{eff}} d_a)
   ```

### 4. World-Model Adaptation: H-Step Cauchy MAP + Heteroscedastic `1 + K_RBF` GP

When $F_0$ is a differentiable nonlinear world model (`TD-MPC2`, `DINO-WM`, `LeWM`):
- **Unit-mean linear recency precision** $\tau_i = \frac{2i}{N + 1}$ ($\frac{1}{N}\sum \tau_i = 1$) tracks continuous drift without shrinking stationary effective sample size.
- **Scale-invariant $H$-step Cauchy MAP** optimizes $(W, c)$ ($\sigma_{\max}(W) \le 1$, $\lVert c \rVert_\infty \le 1$) with heavy-tailed prior $\frac{d_a}{M}\ln(1 + \lVert W - I \rVert_F^2 + \lVert c \rVert_2^2)$.
- **Composite `1 + K_RBF` GP residual** fits $r_i = z_{i+1} - F_0(z_i, W a_i + c)$ with data-driven bandwidth $\ell^2 = \overline{\lVert z_{i+1} - z_i \rVert_2^2}$, heteroscedastic noise $\tau_i^{-1}$, Cholesky jitter fallback, and `~0.15 ms` GEMM evaluation to capture pure physics shifts (mass, damping, gravity).

---

## FAQ

- **What can it fix?** Wrist/hand-eye rotations (arbitrary 3D $SO(3)$), axis flips, slipped joint encoders, cross-joint coupling, motor wear, `1.5×–1.8×` over-gain hardware, 1-step bus lag, variable control timing (`dt` ratio), sensor spikes (up to ~30% noise × 15% state spikes), and mid-episode fault switches (plus mass, damping, gravity, and tendon swaps when paired with a planning world model).
- **Fixed third-person tripod camera moved?** Not observable from state-action transitions alone ($\Delta s - B_0 a \equiv 0$).
- **2× heavier objects or changed gravity on a planner-free VLA?** `act()` / `pullback()` adapts the actuator channel `(W, c)` only; re-planning around pure environment physics shifts requires a planning world model (`predict()` + GP residual).
- **When does linear kinematics hit its limit?** High-DOF pure-torque plants where linear `R² < 0.50` (e.g., 38-DOF `dog-run` with `R² = 0.14`) automatically trigger a pre-flight warning and should pass a differentiable nonlinear dynamics model $F_0(s, a)$ into `update(F_0)` instead. Cross-task `.pt` transfer assumes the same robot, action units, and coordinate frame.

---

## Citation & License

Metadata in [`CITATION.cff`](CITATION.cff) · [MIT License](LICENSE).

```bibtex
@software{shiftadapt2026,
  author  = {{ShiftAdapt Authors}},
  title   = {ShiftAdapt (GP-Dual-MAP): Online Test-Time Dynamics and Calibration Middleware for Frozen Robotics Models},
  url     = {https://github.com/code-crafter-art/shiftadapt},
  year    = {2026},
  version = {1.0.0},
  license = {MIT}
}
```
