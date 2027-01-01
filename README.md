<div align="center">

<h1>ShiftAdapt</h1>

<p><b>Online test-time adaptation and calibration middleware for frozen robotics models.</b></p>

<p>
  <a href="shiftadapt/adapter.py"><img src="https://img.shields.io/badge/core-628%20lines-blue.svg" alt="Single File"/></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CPU%20update-~1.96%20ms-green.svg" alt="Latency"/></a>
  <a href="tests/test_robustness_fuzz.py"><img src="https://img.shields.io/badge/fuzz%20tests-270%2B%20robots-brightgreen.svg" alt="Fuzz Suite"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c.svg" alt="PyTorch"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="MIT License"/></a>
</p>

<p>
  <a href="README_CN.md">简体中文</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="llms.txt">llms.txt</a> ·
  <a href="https://colab.research.google.com/github/code-crafter-art/shiftadapt/blob/main/examples/quickstart_colab.ipynb">Open in Colab</a>
</p>

</div>

**ShiftAdapt** (algorithm: **GP-Dual-MAP**) is a single-file PyTorch + NumPy middleware (`628` lines) that sits between a frozen robot policy or planning world model and the robot controller (`LeRobot`, VLAs, Diffusion Policy, ACT, RL, quadrupeds, and world models).

- **What it adapts online:** Wrist/hand-eye camera bumps, slipped joint encoders, cross-joint coupling, motor wear, over-gain hardware, 1-step bus lag, variable control timing, sensor spikes, and mid-episode faults—from raw `(s_t, a_t, s_{t+1})` transitions alone.
- **Overhead & footprint:** **~1.96 ms** on CPU using **24–336 Bytes** of calibration parameters (`4(d_a^2 + d_a)` float32 bytes, excluding `.pt` serialization headers), with zero retraining, zero task rewards, and `0.00%` forgetting when unplugged.
- **Automated stress testing:** Ships with a `270+` randomized robot fuzzer and a 5×5 noise/spike operating-envelope map (`~35 s` CPU, enforced in CI).

> [!NOTE]
> **Verification scope:** All numbers below are measured in physics simulation across 12 suites (`LIBERO-Long`, `LIBERO-Spatial`, `LIBERO-Object`, `LIBERO-Goal`, `PushT`, `ALOHA`, `Meta-World`, `mt80`, `DMControl`, `MyoSuite`, `DINO-WM`, `LeWM`) plus the 270+ robot fuzzer. Physical hardware trials have not yet been run by the authors; run `python -m shiftadapt clean_rollout.npz` before live deployment or submit a [Hardware Report](.github/ISSUE_TEMPLATE/hardware_report.md).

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

Calibrate nominal kinematics once from a single rollout using Cauchy-IRLS (robust to noisy or stalled calibration data), with interleaved 80/20 validation to detect `delta` vs `pd` servo control and `0–2` step bus lag (pass `mode="absolute"` explicitly for Cartesian relative-target policies such as `PushT`):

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

> [!TIP]
> `act()` accepts `(H, d_a)` chunks assuming one executed control step per call (receding horizon). For open-loop multi-step chunk execution, call `pullback(chunk)` once and `observe()` after each executed step. For full 6-DOF `SE(3)` pose control, pair two 3D instances (`96 Bytes` total) on `[dx, dy, dz]` and `[dwx, dwy, dwz]` instead of mixing meters and radians in one `6×6` matrix.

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

**Integration templates:** [LeRobot Policy Wrapper](examples/wrap_lerobot_policy.py) · [ROS2 (`rclpy`) Node](examples/ros2_node_template.py) · [TD-MPC2](examples/plug_into_tdmpc2.py) · [DINO-WM / LeWM](examples/plug_into_dinowm.py) · [5-Interface Demo](examples/plug_into_lerobot_vla.py)

## Demos

All 12 demos below show distinct robot morphologies and tasks with frozen base weights and zero reward feedback.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/libero_pi05_3B_3d_so3_compound.gif" width="100%" alt="Pi0.5 Kitchen 3D SO3"/><br/>
      <b>3.617B π₀.₅ VLA · LIBERO-Long Kitchen (48 Bytes)</b><br/>
      3D SO(3) + wear + bias + 2 mm noise + 5% spikes<br/>
      Frozen: <code>FAIL (520)</code> · ShiftAdapt: <b><code>SUCCESS (369)</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/pusht_diffusion_263M_compound.gif" width="100%" alt="Diffusion Policy 263M PushT"/><br/>
      <b>262.7M Diffusion Policy · PushT (24 Bytes)</b><br/>
      53.7° rot + anisotropic wear + bias + noise + 5% spikes<br/>
      Frozen: <code>FAIL (0.26)</code> · ShiftAdapt: <b><code>OK (0.97)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/aloha_act_14dof_bimanual.gif" width="100%" alt="ALOHA ACT 14-DOF Bimanual"/><br/>
      <b>51.6M 14-DOF ALOHA ACT · TransferCube (336 Bytes)</b><br/>
      Slipped encoder zero-point (±0.18 rad on 12 joints)<br/>
      Frozen: <code>FAIL (R=0/4)</code> · ShiftAdapt (2×6D): <b><code>SUCCESS (R=4/4)</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/quadruped_12dof_leg_swap.gif" width="100%" alt="Quadruped 12-DOF Leg Swap"/><br/>
      <b>12-DOF Quadruped RL · DMControl (624 Bytes, No Planner)</b><br/>
      Front-Left ↔ Front-Right leg cable swap (auto <code>pd, lag=1</code>)<br/>
      Frozen: <code>FAIL (R=35.2)</code> · ShiftAdapt: <b><code>RUNS (R=494.9)</code></b>
    </td>
  </tr>
</table>

<details>
<summary><b>More Demos (8 distinct morphologies &amp; tasks: 6-DOF SE(3), Drawer, Microwave ZT, Reactive RL, Basketball WM, 39-Muscle Hand, 21-DOF Humanoid, Bipedal Walker)</b></summary>

<br/>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/libero_pi05_3B_6dof_se3.gif" width="100%" alt="Pi0.5 6-DOF SE3 Stove"/><br/>
      <b>3.6B π₀.₅ Full 6-DOF SE(3) · Stove + Moka (96 Bytes)</b><br/>
      Coupled pos + wrist · Frozen: <code>FAIL (520)</code> · ShiftAdapt: <b><code>SUCCESS (255)</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/libero_pi05_3B_drawer_rot90.gif" width="100%" alt="Pi0.5 Drawer Rot90"/><br/>
      <b>3.6B π₀.₅ · Open Drawer &amp; Bowl (ee_rot90, 48 Bytes)</b><br/>
      Frozen: <code>FAIL (520)</code> · ShiftAdapt: <b><code>SUCCESS (244)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/libero_microwave_mug_ee_rot90.gif" width="100%" alt="SmolVLA Microwave Transfer"/><br/>
      <b>450M SmolVLA 0-Step ZT · Unseen Microwave (48 Bytes)</b><br/>
      Calibrated on drawer → 0 target steps · Frozen: <code>FAIL</code> · ShiftAdapt: <b><code>SUCCESS</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/rl_policy_3d_so3_48b.gif" width="100%" alt="Reactive RL Peg Insert"/><br/>
      <b>Reactive RL Policy · Meta-World Peg Insert (48 Bytes)</b><br/>
      No planner · 3D SO(3) + spikes · Frozen: <code>FAIL (R=6)</code> · ShiftAdapt: <b><code>OK (R=1241)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/mw_basketball_ee_rot90.gif" width="100%" alt="Meta-World Basketball"/><br/>
      <b>7-DOF Arm World Model · Basketball Dunk (80 Bytes)</b><br/>
      Frozen: <code>0.9</code> · 5M TTT: <code>6.8</code> · ShiftAdapt: <b><code>OK (1505.0)</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/myo_key_turn_damping3x.gif" width="100%" alt="MyoSuite 39-Muscle Key Turn"/><br/>
      <b>39-Muscle Hand · MyoSuite Key Turn (3× Damping)</b><br/>
      Frozen: <code>-25.6</code> · 5M TTT: <code>-122.5</code> · ShiftAdapt: <b><code>OK (490.1)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/hard_humanoid_damping3x_gp.gif" width="100%" alt="Humanoid 21-DOF 3x Damping"/><br/>
      <b>21-DOF Humanoid World Model · DMControl (3× Damping)</b><br/>
      Frozen: <code>204.4</code> · 5M TTT: <code>324.1</code> · ShiftAdapt: <b><code>499.1</code></b>
    </td>
    <td width="50%" align="center">
      <img src="assets/hard_walker_leg_swap.gif" width="100%" alt="Walker Leg Swap"/><br/>
      <b>Bipedal Walker · DMControl (Left ↔ Right Leg Swap)</b><br/>
      Frozen: <code>174.9</code> · 5M TTT: <code>75.1</code> · ShiftAdapt: <b><code>964.5</code></b>
    </td>
  </tr>
</table>

</details>

## Benchmarks

One frozen `628`-line file across all 6 robotics paradigms, 12-DOF locomotion, and unseen task suites (base weights verified frozen by SHA-256 checksum, reward-free, `0.00%` unplug forgetting):

| Paradigm | Benchmarked Model | Payload / Latency | Clean | Shifted (Frozen → ShiftAdapt) |
|---|---|---:|---:|---|
| **Foundation VLA** | `π₀.₅` 3.617B (`LIBERO-Long` + 3 Unseen) | `48–96 B` / `~1.9 ms` | `90–100%` | 6-DOF SE(3) `0% → 83.3%` · A→B `0% → 100%` · 0-step ZT `0% → 100%` |
| **Diffusion Policy** | `diffusion_pusht` 262.7M (raw pixels) | `24 B` / `~1.96 ms` | `80.0%` | 6-shift avg `20.0% → 73.3%` (`A→B 80%`, `drift/lag/spikes 70%`) |
| **Bimanual ACT** | `ALOHA` 14-DOF 51.6M (`TransferCube`) | `336 B` / `~4.6 ms` | `50.0%` | 5-shift avg `2.0% → 38.0%` (`wear 60%`, `offset/spikes/gain 40%`) |
| **Reactive RL** | Frozen `TD-MPC2` Actor (`MW` + `MT80`) | `48 B` / `~1.96 ms` | `94–100%` | `MT80 Unseen12` `63.0% → 84.3%` · `Unseen5` `31.1% → 68.9%` |
| **12-DOF Quadruped** | Frozen `TD-MPC2` Actor (`quadruped-run`) | `624 B` / `0.55 ms` | `708.3` | Hard 4-shift return `95.3 → 356.9` (`flip 398.5`, `swap 348.1`) |
| **World Models** | `DINO-WM` · `LeWM` · `TD-MPC2` | `24 B–6 KB` / `~29 ms` | `100.0%` | `DINO-WM 74.7%` · `LeWM 89.3%` · `MW-14 89.1%` · `MyoSuite 32.2%` |

*Interface-compatible (not yet benchmarked):* `OpenVLA`, `GR00T`, `RDT`, `Octo`, `SO-100`, `Franka`, `UR5`, `SAC`/`PPO`/`BC`.

<details>
<summary><b>Detailed Benchmarks: Unseen Suites, Extreme Real-Physics Noise Stress, World Models &amp; CPU Latency (3–39 DOF)</b></summary>

<br/>

#### 1. Foundation VLA (`3.617B π₀.₅`, Frozen SHA-256 Verified, 48–96 Bytes)

| Evaluation Suite (`628`-line frozen build) | Frozen | **ShiftAdapt** | Notes |
|---|---:|---:|---|
| **3 Unseen LIBERO Suites — Clean** (`spatial`, `object`, `goal`, 9 tasks) | `100.0%` | **`100.0%`** (9/9) | Zero degradation across all 3 unseen suites (`from_rollout`) |
| **Cross-Suite 48-Byte 0-Step Transfer** (`spatial → object + goal`, `rot90`) | `0.0%` | **`100.0%`** (6/6) | Calibrated on 1 `spatial` task (`dW=1.957`), 0 target steps |
| **3 Unseen LIBERO Suites — Cold Start** (`rot90` / `so3+spikes`) | `0.0% / 0.0%` | **`44.4% / 33.3%`** | Single-episode cold start (`spatial 66.7%`, `object 33.3%`) |
| **LIBERO-Long — Full 6-DOF SE(3)** (`2×3D = 96 Bytes`) | `0.0%` | **`83.3%`** (10/12) | `3.96 ms` CPU (`0.2 mm / 1 mrad` + 5% spikes) |
| **LIBERO-Long — Mid-Episode A → B Reversal** (step 120) | `0.0%` | **`100.0%`** (4/4) | `1.76 ms` CPU; Dual BIC prunes pre-switch history |
| **LIBERO-Long — 1.8× Over-Gain** (pure / + 3D SO(3)) | `75.0% / 0.0%` | **`75.0% / 75.0%`** | `1.80–1.90 ms` CPU |
| **LIBERO-Long — 3D SO(3) + Wear + Bias + 2 mm + 5% Spikes** | `0.0%` | **`58.3%`** (7/12) | `2.32 ms` CPU (manual `LinearKinematics(B0)`) |
| **LIBERO-Long — All 10 Kitchens Clean** (manual `B0`, `nominal_var=0`) | `100.0%` | **`90.0%`** (9/10) | Mean `dW=0.283`, `2.47 ms` CPU (`100.0%` with `from_rollout`) |

*Prior full-suite checks (same core algorithm):* `LIBERO-Long Full60` `10.0% → 80.0%` (48/60), `SmolVLA 450M` Clean `100.0%` & Drift `80.0%` (`rot90` `20.0%` due to noisy 50-step open-loop chunks).

#### 2. Diffusion Policy, 14-DOF ALOHA ACT, Reactive RL & Unseen Tasks

| Suite & Model | Clean (Frozen → Ours) | Shifted Avg (Frozen → Ours) | Per-Shift Highlights |
|---|---:|---:|---|
| **Diffusion Policy 262.7M** (`PushT`, 140 eps, `24 B`) | `80.0% → 80.0%` | **`20.00% → 73.33%`** | `A→B 80%` · `drift 70%` · `lag1+rot90 70%` · `spikes 70%` |
| **ALOHA ACT 51.6M** (`14-DOF`, 120 eps, `336 B`) | `50.0% → 50.0%` | **`2.00% → 38.00%`** | `wear 60%` · `offset 40%` · `gain 40%` · `spikes 40%` · `drift 10%` |
| **MT80 12 Unseen Tasks** (`48.8M` actor, `48 B`) | `97.2% → 94.4%` | **`62.96% → 84.26%`** | Zero per-task tuning (`plate-slide 0→100%`, `coffee-push 0→100%`) |
| **Meta-World Unseen 5** (120 eps, `48 B`) | `100.0% → 100.0%` | **`31.11% → 68.89%`** | `rot90 0→80.0%` · `so3+spikes 13.3→53.3%` · `drift 73.3%` |
| **Meta-World Unseen 7 Harder** (210 eps, `48 B`) | `66.7% → 71.4%` | **`17.86% → 42.86%`** | `so3+spikes 0→52.4%` · `rot90 0→47.6%` (`push-wall 100%`) |
| **Meta-World Core 4** (168 eps, `48 B`) | `100.0% → 100.0%` | **`34.72% → 51.39%`** | `rot90 0→58.3%` · `so3+spikes 16.7→58.3%` · `1.8× 100%` |
| **12-DOF Quadruped RL** (`quadruped-run`, `624 B`) | `711.8 → 708.3` | **`95.3 → 356.9`** | `flip 398.5` · `compound 389.5` · `swap 348.1` *(GIF 494.9)* |
| **38-DOF Dog** (`dog-run`, nonlinear `wm.next`) | `51.5 → 70.7` | **`9.6 → 19.3`** (`2.0×`) | Linear `R²=0.14 < 0.50` triggers warning; nonlinear `F₀` required |

#### 3. Real-Physics Extreme Sensor Noise & Spike Stress (`Meta-World` 3 Tasks, `rot90`, `30 mm` Spikes)

| Sensor Noise + `30 mm` Spike Rate | `0 mm / 0%` | `2 mm / 5%` | `5 mm / 10%` | `10 mm / 15%` | `15 mm / 20%` |
|---|---:|---:|---:|---:|---:|
| **Frozen Policy** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **ShiftAdapt (48 Bytes)** | `44.4%` (4/9) | **`66.7%`** (6/9) | **`44.4%`** (4/9) | `22.2%` (2/9) | `11.1%` (1/9) |

#### 4. Visual & Latent Planning World Models

| Benchmark & Frozen Backbone | Frozen | AdaWM | Full-FT TTT | **ShiftAdapt** | Adapted Params |
|---|---:|---:|---:|---:|---:|
| **62M `DINO-WM Wall`** (3 shifts, 75 eps) | `36.00%` | `38.67%` | `68.00%` (20M) | **`74.67%`** | `6` (`24 B`) |
| **10.8M `LeWM TwoRoom`** (3 shifts, 75 eps) | `38.22%` | `44.89%` | `67.11%` (10.8M) | **`89.33%`** | `6` (`24 B`) |
| **Meta-World 14 Tasks** (6 shifts, 4,200 eps) | `75.24%` | `75.71%` | `78.33%` (5M) | **`89.05%`** *(628L parity `100%`)* | `20` (`80 B`) |
| **48.8M `mt80` Generalist** (`rot90` src / ZT) | `0% / 0%` | — | `0% / 10%` | **`90.0% / 80.0%`** | `20` (`80 B`) |
| **MyoSuite 39-Muscle Hand** (3 shifts, 360 eps) | `18.89%` | `21.11%` | `31.11%` (5M) | **`32.22%`** *(solves 6-pair swaps)* | `1,560` (`6,240 B`) |
| **DMControl 5 Robots** (5 shifts, 1,000 eps) | `448.16` | `496.50` | `500.39` (5M) | **`513.63`** (`p = 0.035`) | `42–1,482` |

#### 5. Measured CPU Latency (`examples/benchmark_latency.py`, Frozen `628L`, PyTorch 2.8, `N=300`, 16-step chunks)

| Robot Configuration | `action_dim` | Parameter Payload | `update(kin)` CPU | `pullback(16, d_a)` |
|---|---:|---:|---:|---:|
| 3D EEF Delta (`π₀.₅`, `SmolVLA`, RL) | `3` | `48 Bytes` | `1.96 ms` | `123.9 μs` |
| 6-DOF Single Arm Block (`ALOHA` arm) | `6` | `168 Bytes` | `2.29 ms` | `126.4 μs` |
| 7-DOF Joint Arm | `7` | `224 Bytes` | `2.57 ms` | `147.5 μs` |
| 14-DOF Bimanual (`2×7` dense / `2×6` split) | `14` | `840 B` / `336 B` | `3.61 ms` | `166.2 μs` |
| 39-Muscle Hand (`MyoSuite`) | `39` | `6,240 Bytes` | `4.75 ms` | `54.7 μs` |

</details>

## Robustness & Automated Fuzz Suite

Fixed simulator benchmarks miss edge cases. [`tests/test_robustness_fuzz.py`](tests/test_robustness_fuzz.py) tests **270+ randomized robots and a 5×5 operating-envelope map in ~35 s on CPU** (enforced in GitHub Actions CI):

- **Crash & Numerical Safety (`120/120`):** Random `1–39 DOF`, `1e-4` to `1e+4` unit scaling, dead actuators, NaN/Inf bursts, rank-0 windows, variable `dt`, and `0–2` lag → **0 crashes, 0 NaNs**.
- **Clean-Robot Safety Audit (`56/60`):** Healthy robots under 2–10% unmodeled noise, 5% drag, 15% stalls, and glitches → **6.7% false-positive rate, worst tracking error ratio `1.00×`**.
- **Severe Fault Recovery (`88/90 = 97.8%`):** Random `SO(d)` rotations, anisotropic `[0.55×, 1.75×]` gains, bias, dirty calibration (8% spikes + 20% stalls), and up to 35% online stalls / 8% spikes → **`97.8%` reduce tracking error by `>75%`**.
- **Metamorphic Invariances (`4/4 PASS`):** Exact 8-order unit scaling (`<1e-4`), channel-permutation equivariance (`<1e-3`), 65%-idle ALOHA gravity-sag PD recovery, and 12-DOF low-rank trajectory guard.

**2D Operating Envelope** (tracking error reduction on 3D `rot90 + bias`; note state spike rate $p$ corrupts roughly $2p$ transitions):

| Relative Noise \ State Spikes | `0%` | `5%` (~10% trans.) | `10%` (~19% trans.) | `15%` (~28% trans.) | `20%` (~36% trans.) |
|---|---:|---:|---:|---:|---:|
| **`0%`** | `98.5%` | `98.6%` | `98.6%` | `96.1%` | `88.9%` |
| **`5%`** | `97.0%` | `97.1%` | `97.3%` | `96.9%` | `74.4%` |
| **`15%`** | `90.6%` | `93.0%` | `91.3%` | `88.2%` | `84.6%` |
| **`30%`** | `86.5%` | `85.5%` | `86.8%` | `81.3%` | `31.3%` |
| **`50%`** | `32.1%` | `27.4%` | `10.3%` | `0.0%` | `0.0%` |

## How It Works

### 1. Unified Physical Decomposition (Policies & World Models)

Around any frozen nominal predictor $F_0$ (a pretrained neural world model or a linear nominal kinematics model $F_0(s, a) = s + B_0 a$ ), ShiftAdapt factors real-world shifts into an **input-space affine action transport** $(W, c) \in \mathbb{R}^{d_a \times d_a} \times \mathbb{R}^{d_a}$ plus an **output-space state residual** $r_{\text{GP}}(s)$ :

```math
F_{\text{real}}(s, a) \approx \Pi_{\mathcal{M}}\left(F_0(s, W a + c) + r_{\text{GP}}(s)\right)
```

- **Forward mode (World Models — `predict`):** Evaluates $F_0(z, W a + c) + r_{\text{GP}}(z)$ and applies `manifold_proj` unconditionally (`simnorm_proj` performs group-wise non-negative L1 simplex normalization for TD-MPC2). Base weights stay frozen (`0.00%` forgetting).
- **Inverse mode (Policies — `act` / `pullback`):** Once $(W, c)$ is identified online, ShiftAdapt sends the **Wishart scale-invariant damped inverse** so the shifted hardware executes $W a_{\text{send}} + c \approx a_{\text{des}}$ :

```math
a_{\text{send}} = \left(W^\top W + \lambda I\right)^{-1} W^\top (a_{\text{des}} - c), \qquad \lambda = \max\left(\frac{\lVert W \rVert_F^2}{\max(N, 1)}, 10^{-6}\right)
```

For orthogonal $W$ , $\lambda = \lVert W \rVert_F^2 / N$ equals the Wishart matrix estimation variance $d_a / N$ (preventing early underdetermined inversions from destabilizing high-DOF robots like 12-DOF quadrupeds) while remaining **exact scale-invariant** across arbitrary action units (`1e-4` to `1e+4`).

### 2. Robust Offline Interface Calibration (`from_rollout`)

All three control interfaces reduce to $\Delta s_t \approx B_0 u_t$ , where $u_t = a_t$ for `delta`, $u_t = a_t - s_t$ for `absolute`, and first-order `pd` servos satisfy $\Delta q_t + \mathrm{diag}(b_{\text{pd}})(q_t - q_0) \approx \mathrm{diag}(b_{\text{pd}})(W u_{\text{send}} + c)$ :

- **4-iteration Cauchy-IRLS calibration (`_fit_ols` & `from_pd_rollout`):** Nominal $B_0$ and diagonal PD servo gains $b_{\text{pd}} \in [0.05, 1.5]$ (initialized with physics-enveloped clamping $|\Delta q| \le 1.5|q_{\text{cmd}} - q|$ ) remain accurate even when the calibration rollout contains 15% `10×` spikes and 25% wall stalls.
- **Interleaved 80/20 validation + Geman-McClure bounded $R^2$ :** Evaluates held-out folds (`t % 5 == 2`) across every trajectory phase to select `delta` vs `pd`/`absolute` and `0–2` step bus lag.
- **Empirical Q3 (`0.75`) dead-zone variance floor (`nominal_var`):** Measures real unmodeled contact/sensor variance on the nominal rollout to anchor the online BIC dead-zone floor $s_{\text{floor}}$ .

### 3. Online Policy Solver (`float64` Motion-SNR EM-IRLS + Cauchy-Log Dual BIC)

Observed transitions project into action space via $\hat{a}^{\text{obs}}_i = B_0^+ \Delta s_i$ and solve a tiny $(d_a + 1)\times(d_a + 1)$ system in `float64` with $\Theta = [W, c]$ and $\Theta_0 = [I, 0]$ .

#### 3.1 50%-Breakdown Motion-SNR Cauchy-EM Ridge

Normalizes by action scale, anchors energy via `median` (50% breakdown point instead of fragile `mean`), and iterates:

```math
w_i = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + m_a} \cdot \frac{1}{1 + e_i / \sigma^2}, \qquad \lambda = \frac{d_a \sigma^2}{1 + \lVert \Theta - \Theta_0 \rVert_F^2}
```

Empirical-Bayes ridge shrinks unexcited directions toward $I$ while cleanly tracking both wear (`<1×`) and over-gain (`1.5×–1.8×`) hardware—with no hard-coded singular-value cap.

#### 3.2 Overgain-Invariant Redescending Bandpass & Cauchy-Log Scale

With $m_e = \mathrm{median}(e)$ and normalized output energy $r_{\text{hi}}$ , each transition carries weight and scale:

```math
r_{\text{hi}} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\max(\text{ref}, \mathrm{median}(\lVert \hat{a}^{\text{obs}} \rVert_2^2))}, \qquad w_{s,i} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + \text{ref}} \cdot \frac{1}{1 + (r_{\text{hi}} / 4)^2}
```

```math
\hat{\sigma}^2 = m_e \exp\left(\frac{\sum_i w_{s,i} \ln(1 + e_i / m_e)}{\sum_i w_{s,i}}\right)
```

This zeros out stalls, preserves `1.8×` over-gain motion, bounds contact/sensor outliers without sorting, and uses 100% of samples.

#### 3.3 Dead-Zone Dual Schwarz BIC

With window unit $L = 9(d_a + 1)$ , $q = d_a + 1$ , and $p = d_a(d_a + 1)$ , both the change-point gate ( $N \ge 2L$ , pruning stale history on mid-episode switches) and the null-hypothesis gate (locking exact $(I, 0)$ on healthy robots) apply the finite-sample Gauss correction $n / (n - q)$ and dead-zone floor $\max(\hat{\sigma}^2, s_{\text{floor}})$ :

```math
(n_{\text{eff}} d_a)\ln\left(\frac{s_0}{s_1}\right) > 2 p \ln(n_{\text{eff}} d_a)
```

### 4. World-Model Adaptation (H-Step Cauchy MAP + Heteroscedastic `1 + K_RBF` GP)

When $F_0$ is a differentiable nonlinear world model (`TD-MPC2`, `DINO-WM`, `LeWM`):

- **Unit-mean linear recency precision:** $\tau_i = \frac{2i}{N + 1}$ with $\frac{1}{N}\sum \tau_i = 1$ tracks continuous drift without shrinking stationary effective sample size.
- **Scale-invariant $H$ -step Cauchy MAP:** Optimizes $(W, c)$ on $\sigma_{\max}(W) \le 1$ and $\lVert c \rVert_\infty \le 1$ with heavy-tailed prior $\frac{d_a}{M}\ln(1 + \lVert W - I \rVert_F^2 + \lVert c \rVert_2^2)$ .
- **Composite `1 + K_RBF` GP residual:** Fits $r_i = z_{i+1} - F_0(z_i, W a_i + c)$ with data-driven bandwidth $\ell^2 = \overline{\lVert z_{i+1} - z_i \rVert_2^2}$ , heteroscedastic noise $\tau_i^{-1}$ , Cholesky jitter fallback, and `~0.15 ms` GEMM evaluation to capture pure physics shifts (mass, damping, gravity).

## FAQ

- **What can it fix?** Wrist/hand-eye rotations (arbitrary 3D `SO(3)`), axis flips, slipped joint encoders, cross-joint coupling, motor wear, `1.5×–1.8×` over-gain hardware, 1-step bus lag, variable control timing (`dt` ratio), sensor spikes (up to ~30% noise × 15% state spikes), and mid-episode fault switches (plus mass, damping, gravity, and tendon swaps with a planning world model).
- **Fixed third-person tripod camera moved?** Not observable from state-action transitions alone ( $\Delta s - B_0 a \equiv 0$ ).
- **2× heavier objects or changed gravity on a planner-free VLA?** `act()` / `pullback()` adapts the actuator channel `(W, c)` only; re-planning around pure environment physics shifts requires a planning world model (`predict()` + GP residual).
- **When does linear kinematics hit its limit?** High-DOF pure-torque plants where linear `R² < 0.50` (e.g., 38-DOF `dog-run` with `R² = 0.14`) trigger a pre-flight warning and should pass a differentiable nonlinear dynamics model $F_0(s, a)$ into `update(F_0)` instead. Cross-task `.pt` transfer assumes the same robot, action units, and coordinate frame.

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
