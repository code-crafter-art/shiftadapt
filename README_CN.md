<div align="center">

<h1>ShiftAdapt</h1>

<p><b>面向具身智能与冻结机器人模型的单文件在线测试时适配中间件</b></p>

<p>
  <a href="shiftadapt/adapter.py"><img src="https://img.shields.io/badge/核心代码-628%20行单文件-blue.svg" alt="单文件核心"/></a>
  <a href="#评测数据"><img src="https://img.shields.io/badge/CPU%20更新-~1.96%20ms-green.svg" alt="CPU 耗时"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c.svg" alt="PyTorch"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="MIT License"/></a>
</p>

<p>
  <a href="README.md">English</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#仿真对比">仿真对比</a> ·
  <a href="#评测数据">评测数据</a> ·
  <a href="#算法原理">算法原理</a> ·
  <a href="https://colab.research.google.com/github/code-crafter-art/shiftadapt/blob/main/examples/quickstart_colab.ipynb">Colab 在线体验</a>
</p>

</div>

**ShiftAdapt**（`GP-Dual-MAP`）是一个仅依赖 `torch` 和 `numpy` 的 **628 行单文件中间件**，串接在冻结策略/世界模型与底层控制器之间，兼容 `LeRobot`、VLA、Diffusion Policy、双臂 `ACT`、RL、四足与规划世界模型，已在 12 套物理仿真基准上完成系统验证。

- **纯本体感知在线修复：** 仅凭状态-动作转移 `(s_t, a_t, s_{t+1})`，无需任务奖励即可在线适应腕部相机碰歪、舵机零点滑移、跨关节耦合、电机磨损、过增益硬件、1 步总线延迟、步长抖动、传感器毛刺与局内突发故障。
- **极致轻量与零遗忘：** CPU 更新仅需 **~1.96 ms**，标定参数负载仅 **24–336 字节**（`4(d_a^2 + d_a)` 字节 float32，不含 `.pt` 文件头），不改任何原模型权重，拔除即 `0.00%` 遗忘。
- **一套接口覆盖六大范式：** 统一接入冻结 VLA、Diffusion Policy、双臂 ACT 舵机、反应式 RL、四足与可微世界模型，支持同机器人 `.pt` 参数 0 步跨任务迁移。

## 快速上手

仅依赖 `torch>=2.0` 与 `numpy>=1.21`：

```bash
git clone https://github.com/code-crafter-art/shiftadapt.git && cd shiftadapt
pip install -e .                         # 或直接拷贝 shiftadapt/adapter.py

python -m shiftadapt                     # 2 秒 CPU 自检
python -m shiftadapt clean_rollout.npz   # 上机前体检（模式/延迟/R^2/条件数）
python tests/test_adapter.py             # 单元与回归测试
```

### 1. 接入任意冻结策略（VLA、Diffusion Policy、ALOHA ACT、SO-100、RL、四足）

统一接口用 Cauchy-IRLS 从一条正常轨迹完成标定（自动识别 `delta` 与一阶 `pd` 舵机及 `0–2` 步总线延迟；`PushT` 等笛卡尔相对目标策略可显式传入 `mode="absolute"`）：

```python
from shiftadapt import ShiftAdapter

# 1. 用一条正常轨迹标定一次（PushT 类绝对目标可传 mode="absolute"）
adapter = ShiftAdapter.from_rollout(states, actions, next_states)

# 2. 单环境控制循环加一行（兼容 NumPy/PyTorch，单步或 (H, d_a) 动作块）
adapter.new_episode()
for step in range(max_steps):
    a_send = adapter.act(a_policy, state=s_t, dt=dt_ratio)  # dt 可选
    obs, *_ = env.step(a_send)

# 可选：保存 24–336 字节 (W, c)，0 步迁移至同机器人新任务
adapter.save_calibration("arm_calib.pt")
new_adapter.load_calibration("arm_calib.pt")
```

> [!TIP]
> `act()` 默认每次调用执行一步控制（滚动时域）；若框架一次性开环执行整段动作块后再观测，请调用 `pullback(chunk)` 一次并对每个实际执行步调用 `observe()`。全 6 自由度 `SE(3)` 控制建议对平移 `[dx, dy, dz]` 与旋转 `[dwx, dwy, dwz]` 各开一个 3D 实例（共 `96 字节`），避免把米和弧度混进病态 `6×6` 矩阵。

### 2. 接入任意冻结规划世界模型（`TD-MPC2`、`DINO-WM`、`LeWM`、`MyoSuite`）

```python
from shiftadapt import ShiftAdapter, simnorm_proj

# 单步视觉世界模型设 manifold_proj=None, window_size=25, horizon=1
adapter = ShiftAdapter(
    action_dim=wm.action_dim, device=device, window_size=500, horizon=3,
    manifold_proj=lambda z: simnorm_proj(z, 8),
)
adapter.observe(z_t, a_t, z_next)
if step % 5 == 0:
    adapter.update(wm.next)

z_next_hat = adapter.predict(wm.next, z_t, a_t)  # wm.next 全程冻结
a_eff = adapter.transport_action(a_t)            # 传给冻结 reward / Q 头
```

**生态现成模板：** [LeRobot 策略包装器](examples/wrap_lerobot_policy.py) · [ROS2 (`rclpy`) 节点](examples/ros2_node_template.py) · [TD-MPC2](examples/plug_into_tdmpc2.py) · [DINO-WM / LeWM](examples/plug_into_dinowm.py) · [耗时测试](examples/benchmark_latency.py)

## 仿真对比

以下 12 组均为互不重复的机器人形态与任务，原始预训练权重全程冻结且不使用任何任务奖励。

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/libero_pi05_3B_3d_so3_compound.gif" width="100%" alt="Pi0.5 厨房三维偏移"/><br/>
      <b>3.617B π₀.₅ VLA · LIBERO-Long 厨房（48 字节）</b><br/>
      三维 SO(3) + 磨损 + 偏置 + 2 mm 噪声 + 5% 毛刺<br/>
      原模型：<code>FAIL (520)</code> · 加插件：<b><code>SUCCESS (369)</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/pusht_diffusion_263M_compound.gif" width="100%" alt="Diffusion Policy 263M 推块"/><br/>
      <b>262.7M Diffusion Policy · PushT（24 字节）</b><br/>
      53.7° 旋转 + 各向异性磨损 + 偏置 + 噪声 + 5% 毛刺<br/>
      原模型：<code>FAIL (0.26)</code> · 加插件：<b><code>OK (0.97)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/aloha_act_14dof_bimanual.gif" width="100%" alt="ALOHA ACT 14-DOF 双臂交接"/><br/>
      <b>51.6M 14-DOF ALOHA ACT · 双臂交接（336 字节）</b><br/>
      双臂 12 关节编码器零点滑移（±0.18 rad）<br/>
      原模型：<code>FAIL (R=0/4)</code> · 加插件（2×6D）：<b><code>SUCCESS (R=4/4)</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/quadruped_12dof_leg_swap.gif" width="100%" alt="12-DOF 四足前腿互换"/><br/>
      <b>12-DOF 四足 RL · DMControl（624 字节，无规划器）</b><br/>
      前左 ↔ 前右腿线束互换（自动识别 <code>pd, lag=1</code>）<br/>
      原策略：<code>翻车 (R=35.2)</code> · 加插件：<b><code>翻身奔跑 (R=494.9)</code></b>
    </td>
  </tr>
</table>

<details>
<summary><b>展开更多场景（8 组不同机器人形态与任务：全 6-DOF SE(3)、抽屉、微波炉 0 步迁移、反应式 RL、投篮世界模型、39 肌仿生手、21-DOF 人形、双足步行器）</b></summary>

<br/>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/libero_pi05_3B_6dof_se3.gif" width="100%" alt="Pi0.5 6-DOF SE3 灶台"/><br/>
      <b>3.6B π₀.₅ 全 6-DOF SE(3) · 灶台摩卡壶（96 字节）</b><br/>
      平移+腕部耦合 · 原模型：<code>FAIL (520)</code> · 加插件：<b><code>SUCCESS (255)</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/libero_pi05_3B_drawer_rot90.gif" width="100%" alt="Pi0.5 抽屉旋转90"/><br/>
      <b>3.6B π₀.₅ · 开抽屉放碗（ee_rot90，48 字节）</b><br/>
      原模型：<code>FAIL (520)</code> · 加插件：<b><code>SUCCESS (244)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/libero_microwave_mug_ee_rot90.gif" width="100%" alt="SmolVLA 微波炉迁移"/><br/>
      <b>450M SmolVLA 0 步迁移 · 未见微波炉（48 字节）</b><br/>
      抽屉标定 → 0 步迁移 · 原模型：<code>FAIL</code> · 加插件：<b><code>SUCCESS</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/rl_policy_3d_so3_48b.gif" width="100%" alt="反应式 RL 插木钉"/><br/>
      <b>反应式 RL · Meta-World 侧插木钉（48 字节）</b><br/>
      无世界模型 · 三维 SO(3) + 毛刺 · 原策略：<code>FAIL (R=6)</code> · 加插件：<b><code>OK (R=1241)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/mw_basketball_ee_rot90.gif" width="100%" alt="Meta-World 扣篮"/><br/>
      <b>7-DOF 机械臂世界模型 · 扣篮（80 字节）</b><br/>
      原模型：<code>0.9</code> · 5M TTT：<code>6.8</code> · 加插件：<b><code>OK (1505.0)</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/myo_key_turn_damping3x.gif" width="100%" alt="MyoSuite 39 肌拧钥匙"/><br/>
      <b>39 肌仿生人手 · MyoSuite 拧钥匙（3× 阻尼）</b><br/>
      原模型：<code>-25.6</code> · 5M TTT：<code>-122.5</code> · 加插件：<b><code>OK (490.1)</code></b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/hard_humanoid_damping3x_gp.gif" width="100%" alt="21-DOF 人形机器人 3x 阻尼"/><br/>
      <b>21-DOF 人形机器人世界模型 · DMControl（3× 阻尼）</b><br/>
      原模型：<code>204.4</code> · 5M TTT：<code>324.1</code> · 加插件：<b><code>499.1</code></b>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/hard_walker_leg_swap.gif" width="100%" alt="双足步行器左右腿互换"/><br/>
      <b>双足步行器 · DMControl（左右腿互换）</b><br/>
      原模型：<code>174.9</code> · 5M TTT：<code>75.1</code> · 加插件：<b><code>964.5</code></b>
    </td>
  </tr>
</table>

</details>

## 评测数据

同一份冻结 `628` 行代码覆盖全部 6 大机器人范式、12-DOF 四足运动与多套未见环境（原权重全程冻结、无奖励、拔除遗忘 `0.00%`）：

| 范式 | 已实测模型 | 负载 / 耗时 | 正常机 | 偏移表现（原模型 → ShiftAdapt） |
|---|---|---:|---:|---|
| **基础 VLA** | `π₀.₅` 3.617B（`LIBERO-Long` + 3 未见） | `48–96 B` / `~1.9 ms` | `100.0%` | 6-DOF SE(3) `0% → 83.3%` · A→B `0% → 100%` · 0 步迁移 `0% → 100%` |
| **视觉扩散策略** | `diffusion_pusht` 262.7M（原始像素） | `24 B` / `~1.96 ms` | `80.0%` | 6 项均值 `20.0% → 73.3%`（`A→B 80%`，`漂移/延迟/毛刺 70%`） |
| **双臂 ACT** | `ALOHA` 14-DOF 51.6M（`TransferCube`） | `336 B` / `~4.6 ms` | `50.0%` | 5 项均值 `2.0% → 38.0%`（`磨损 60%`，`零点/毛刺/增益 40%`） |
| **反应式 RL** | 冻结 `TD-MPC2` Actor（`MW` + `MT80`） | `48 B` / `~1.96 ms` | `94–100%` | `MT80 未见 12 任务` `63.0% → 84.3%` · `Unseen5` `31.1% → 68.9%` |
| **12-DOF 四足** | 冻结 `TD-MPC2` Actor（`quadruped-run`） | `624 B` / `0.55 ms` | `708.3` | 4 项重故障 `95.3 → 356.9`（`反相 398.5`，`换腿 348.1`） |
| **世界模型** | `DINO-WM` · `LeWM` · `TD-MPC2` | `24 B–6 KB` / `~29 ms` | `100.0%` | `DINO-WM 74.7%` · `LeWM 89.3%` · `MW-14 89.1%` · `MyoSuite 32.2%` |

*接口兼容：* `OpenVLA`、`GR00T`、`RDT`、`Octo`、`SO-100`、`Franka`、`UR5`、`SAC`/`PPO`/`BC`。

<details>
<summary><b>展开详细评测明细与 CPU 延迟表（3–39 DOF）</b></summary>

<br/>

#### 1. 基础 VLA 明细（`3.617B π₀.₅`，48–96 字节）

| 测试项 | 原模型 | **ShiftAdapt** | 备注 |
|---|---:|---:|---|
| **3 套未见 LIBERO 场景 — 正常机**（`spatial`/`object`/`goal`） | `100.0%` | **`100.0%`** (9/9) | 3 套全新场景零退化 |
| **48 字节跨套件 0 步迁移**（`spatial → object + goal`，`rot90`） | `0.0%` | **`100.0%`** (6/6) | 仅在 `spatial` 单任务标定，目标 0 步适应 |
| **LIBERO-Long — 全 6-DOF SE(3)**（`2×3D = 96 字节`） | `0.0%` | **`83.3%`** (10/12) | `3.96 ms` CPU（0.2 mm / 1 mrad + 5% 毛刺） |
| **LIBERO-Long — 局内故障 A → B 反转**（第 120 步切换） | `0.0%` | **`100.0%`** (4/4) | `1.76 ms` CPU，双层 BIC 自动剪除陈旧样本 |
| **LIBERO-Long — 1.8× 过增益**（纯增益 / + 3D SO(3)） | `75.0% / 0.0%` | **`75.0% / 75.0%`** | `1.80–1.90 ms` CPU |
| **LIBERO-Long — 3D SO(3) + 磨损 + 偏置 + 2 mm + 5% 毛刺** | `0.0%` | **`58.3%`** (7/12) | `2.32 ms` CPU（`LIBERO-Long Full60`：`10.0% → 80.0%`） |

#### 2. 视觉扩散策略、14-DOF 双臂 ACT、反应式 RL 与四足

| 基准与模型 | 正常机（原 → 插件） | 偏移均值（原 → 插件） | 关键细分场景 |
|---|---:|---:|---|
| **Diffusion Policy 262.7M**（`PushT`，140 局，`24 B`） | `80.0% → 80.0%` | **`20.00% → 73.33%`** | `A→B 80%` · `漂移 70%` · `lag1+rot90 70%` · `毛刺 70%` |
| **ALOHA ACT 51.6M**（`14-DOF`，120 局，`336 B`） | `50.0% → 50.0%` | **`2.00% → 38.00%`** | `磨损 60%` · `零点 40%` · `过增益 40%` · `毛刺 40%` · `漂移 10%` |
| **MT80 未见 12 任务**（`48.8M` 策略，`48 B`） | `97.2% → 94.4%` | **`62.96% → 84.26%`** | 12 项未见任务零调参（`plate-slide/coffee-push 0→100%`） |
| **Meta-World 未见 5 任务**（120 局，`48 B`） | `100.0% → 100.0%` | **`31.11% → 68.89%`** | `rot90 0→80.0%` · `so3+毛刺 13.3→53.3%` · `drift 73.3%` |
| **12-DOF 四足 RL**（`quadruped-run`，`624 B`） | `711.8 → 708.3` | **`95.3 → 356.9`** | `反相 398.5` · `复合 389.5` · `换腿 348.1` *（GIF 494.9）* |

#### 3. 视觉与潜空间世界模型明细

| 基准与冻结主干 | 原模型 | AdaWM | 全参微调 TTT | **ShiftAdapt** | 适配参数 |
|---|---:|---:|---:|---:|---:|
| **62M `DINO-WM Wall`**（3 偏移，75 局） | `36.00%` | `38.67%` | `68.00%` (20M) | **`74.67%`** | `6` (`24 B`) |
| **10.8M `LeWM TwoRoom`**（3 偏移，75 局） | `38.22%` | `44.89%` | `67.11%` (10.8M) | **`89.33%`** | `6` (`24 B`) |
| **Meta-World 14 任务**（6 偏移，4,200 局） | `75.24%` | `75.71%` | `78.33%` (5M) | **`89.05%`** | `20` (`80 B`) |
| **48.8M `mt80` 80 任务模型**（源 / 0 步迁移） | `0% / 0%` | — | `0% / 10%` | **`90.0% / 80.0%`** | `20` (`80 B`) |
| **MyoSuite 39 肌仿生手**（3 偏移，360 局） | `18.89%` | `21.11%` | `31.11%` (5M) | **`32.22%`** | `1,560` (`6,240 B`) |
| **DMControl 5 机器人**（5 物理偏移，1,000 局） | `448.16` | `496.50` | `500.39` (5M) | **`513.63`**（`p = 0.035`） | `42–1,482` |

#### 4. CPU 耗时实测（`examples/benchmark_latency.py`，PyTorch 2.8，`N=300`，16 步块）

| 机器人形态 | `action_dim` | 参数负载 | `update(kin)` CPU | `pullback(16, d_a)` |
|---|---:|---:|---:|---:|
| 3D 末端增量臂（`π₀.₅`、`SmolVLA`、RL） | `3` | `48 字节` | `1.96 ms` | `123.9 μs` |
| 6-DOF 单臂（ALOHA 单侧） | `6` | `168 字节` | `2.29 ms` | `126.4 μs` |
| 7-DOF 关节臂 | `7` | `224 字节` | `2.57 ms` | `147.5 μs` |
| 14-DOF 双臂（`2×7` 整块 / `2×6` 分臂） | `14` | `840 B` / `336 B` | `3.61 ms` | `166.2 μs` |
| 39 肌仿生手（`MyoSuite`） | `39` | `6,240 字节` | `4.75 ms` | `54.7 μs` |

</details>

## 算法原理

### 1. 同一套物理分解统一 6 大范式

围绕任意冻结名义预测器 $F_0$ （预训练神经世界模型或策略侧线性名义运动学 $F_0(s, a) = s + B_0 a$ ），ShiftAdapt 将真实偏移拆解为**输入侧仿射动作传输** $(W, c) \in \mathbb{R}^{d_a \times d_a} \times \mathbb{R}^{d_a}$ 与**输出侧状态残差** $r_{\text{GP}}(s)$ ：

```math
F_{\text{real}}(s, a) \approx \Pi_{\mathcal{M}}\left(F_0(s, W a + c) + r_{\text{GP}}(s)\right)
```

- **正向预测（规划世界模型，`predict`）：** 输出 $F_0(z, W a + c) + r_{\text{GP}}(z)$ 并无条件执行流形投影 `manifold_proj`（对 TD-MPC2 为分组非负 L1 单纯形归一化 `simnorm_proj`）。原权重全程不动，拔除即精确复原（`0.00%` 遗忘）。
- **逆向拉回（无规划器策略，`act` / `pullback`）：** 在线辨识出 $(W, c)$ 后，采用 **Wishart 尺度不变阻尼逆**输出补偿动作，使硬件实际执行出 $W a_{\text{send}} + c \approx a_{\text{des}}$ ：

```math
a_{\text{send}} = \left(W^\top W + \lambda I\right)^{-1} W^\top (a_{\text{des}} - c), \qquad \lambda = \max\left(\frac{\lVert W \rVert_F^2}{\max(N, 1)}, 10^{-6}\right)
```

对正交变换 $W$ ，阻尼项 $\lambda = \lVert W \rVert_F^2 / N$ 精确等于 $d_a \times d_a$ 矩阵的 Wishart 估计方差 $d_a / N$ ，同时在 `1e-4` 至 `1e+4` 任意物理量纲下保持**严格尺度不变**。

### 2. 抗污离线标定与自动接口统一（`from_rollout`）

三类常见控制栈在物理上统一归约为 $\Delta s_t \approx B_0 u_t$ ：增量控制取 $u_t = a_t$ ，绝对目标取 $u_t = a_t - s_t$ ，一阶 PD 舵机满足 $\Delta q_t + \mathrm{diag}(b_{\text{pd}})(q_t - q_0) \approx \mathrm{diag}(b_{\text{pd}})(W u_{\text{send}} + c)$ ：

- **4 轮 Cauchy-IRLS 抗污标定（`_fit_ols` 与 `from_pd_rollout`）：** 稳健估计名义雅可比 $B_0$ 与对角 PD 增益 $b_{\text{pd}} \in [0.05, 1.5]$ ，抗毛刺与停滞干扰。
- **交错 80/20 验证 + Geman-McClure 有界 $R^2$ ：** 按全轨迹均匀抽样留出折（`t % 5 == 2`）评估泛化拟合度，自动判定 `delta` / `pd` / `absolute` 与 `0–2` 步总线延迟。
- **经验 Q3（`0.75`）死区底噪（`nominal_var`）：** 直接从正常轨迹测出接触与传感底噪，作为在线双层 BIC 的死区方差下界 $s_{\text{floor}}$ 。

### 3. 策略侧在线求解（`float64` EM-IRLS + Cauchy 对数双层 BIC）

将观测转移投影回动作空间 $\hat{a}^{\text{obs}}_i = B_0^+ \Delta s_i$ ，在 `float64` 下求解极小的 $(d_a + 1)\times(d_a + 1)$ 线性系统，记 $\Theta = [W, c]$ 且 $\Theta_0 = [I, 0]$ 。

#### 3.1 50% 崩溃点中位数尺度 EM 岭回归

按动作量纲归一化，全部能量与残差尺度用抗污中位数初始化，每轮迭代更新：

```math
w_i = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + m_a} \cdot \frac{1}{1 + e_i / \sigma^2}, \qquad \lambda = \frac{d_a \sigma^2}{1 + \lVert \Theta - \Theta_0 \rVert_F^2}
```

经验贝叶斯岭正则自动把未激励方向收缩回 $I$ ，同时兼容磨损（`<1×`）与过增益（`1.5×–1.8×`）硬件。

#### 3.2 过增益不变宽带红降加权与零排序 Cauchy 对数尺度

记 $m_e = \mathrm{median}(e)$ 与归一化输出幅值 $r_{\text{hi}}$ ，权重与尺度估计为：

```math
r_{\text{hi}} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\max(\text{ref}, \mathrm{median}(\lVert \hat{a}^{\text{obs}} \rVert_2^2))}, \qquad w_{s,i} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + \text{ref}} \cdot \frac{1}{1 + (r_{\text{hi}} / 4)^2}
```

```math
\hat{\sigma}^2 = m_e \exp\left(\frac{\sum_i w_{s,i} \ln(1 + e_i / m_e)}{\sum_i w_{s,i}}\right)
```

该尺度无需排序，同时消除停滞帧、保留合法过增益运动，并以对数有界影响压制碰撞与毛刺离群帧。

#### 3.3 带死区底噪的双层 Schwarz BIC

设窗口基准 $L = 9(d_a + 1)$ 、 $q = d_a + 1$ 、 $p = d_a(d_a + 1)$ ，变点剪枝门控（满足 $N \ge 2L$ 时剪除突变前陈旧样本）与零假设锁稳门控（正常机锁死精确 $(I, 0)$ ）统一使用有限样本高斯自由度修正 $n / (n - q)$ 与经验死区底噪 $\max(\hat{\sigma}^2, s_{\text{floor}})$ ：

```math
(n_{\text{eff}} d_a)\ln\left(\frac{s_0}{s_1}\right) > 2 p \ln(n_{\text{eff}} d_a)
```

### 4. 世界模型侧适配（H 步 Cauchy MAP + 异方差 `1 + K_RBF` 高斯过程）

当 $F_0$ 为可微神经世界模型（`TD-MPC2`、`DINO-WM`、`LeWM`）时：

- **均值恒为 1 的线性近因精度：** $\tau_i = \frac{2i}{N + 1}$ 满足 $\frac{1}{N}\sum \tau_i = 1$ ，在连续漂移下平滑偏向新样本，静态偏移下不损失有效样本数。
- **H 步尺度不变 Cauchy MAP：** 在收缩域 $\sigma_{\max}(W) \le 1$ 与 $\lVert c \rVert_\infty \le 1$ 上最小化自归一化展开误差加 Cauchy 先验 $\frac{d_a}{M}\ln(1 + \lVert W - I \rVert_F^2 + \lVert c \rVert_2^2)$ 。
- **异方差 `1 + K_RBF` 高斯过程残差：** 对 $r_i = z_{i+1} - F_0(z_i, W a_i + c)$ 采用数据自适应带宽 $\ell^2 = \overline{\lVert z_{i+1} - z_i \rVert_2^2}$ 与异方差对角噪声 $\tau_i^{-1}$ ，单次 GEMM 推理仅需 `~0.15 ms`，用于捕获质量、阻尼、重力等纯物理偏移。

## 常见问题

- **哪些偏移能修？** 腕部/手眼相机任意三维旋转、轴向反转、舵机零点滑移、跨关节耦合、电机磨损、`1.5×–1.8×` 过增益硬件、1 步总线延迟、循环周期抖动（`dt` 比率）、传感器毛刺与局内突发故障（配合规划世界模型还可处理质量、阻尼、重力与肌腱互换）。
- **三脚架第三人称外部相机歪了能修吗？** 不能——此时本体转移仍满足名义运动学（ $\Delta s - B_0 a \equiv 0$ ），纯外部视角偏移无法仅从状态-动作转移反推。
- **无规划器策略遇上物体变重 2 倍？** `act()` / `pullback()` 只修正动作执行通道 `(W, c)`；纯环境物理突变需要规划世界模型（`predict()` + GP 残差）。

## 引用与协议

引用元数据见 [`CITATION.cff`](CITATION.cff) · [MIT License](LICENSE)。
