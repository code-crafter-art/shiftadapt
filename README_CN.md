<div align="center">

<h1>ShiftAdapt</h1>

<p><b>面向具身智能与冻结机器人模型的单文件在线测试时适配中间件</b></p>

<p>
  <a href="shiftadapt/adapter.py"><img src="https://img.shields.io/badge/核心代码-628%20行单文件-blue.svg" alt="单文件核心"/></a>
  <a href="#评测数据"><img src="https://img.shields.io/badge/CPU%20更新-~1.96%20ms-green.svg" alt="CPU 耗时"/></a>
  <a href="tests/test_robustness_fuzz.py"><img src="https://img.shields.io/badge/自动化压测-270%2B%20随机机器人-brightgreen.svg" alt="自动化 Fuzz"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c.svg" alt="PyTorch"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="MIT License"/></a>
</p>

<p>
  <a href="README.md">English</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#仿真对比">仿真对比</a> ·
  <a href="#评测数据">评测数据</a> ·
  <a href="#算法原理">算法原理</a> ·
  <a href="llms.txt">llms.txt</a> ·
  <a href="https://colab.research.google.com/github/code-crafter-art/shiftadapt/blob/main/examples/quickstart_colab.ipynb">Colab 在线体验</a>
</p>

</div>

**ShiftAdapt**（算法名 **GP-Dual-MAP**）是一个仅依赖 `torch` 和 `numpy` 的 **628 行单文件中间件**，串接在冻结策略/世界模型与底层控制器之间，兼容 `LeRobot`、VLA、Diffusion Policy、双臂 `ACT`、RL、四足与规划世界模型。

- **在线修复范围：** 仅凭本体感知转移 `(s_t, a_t, s_{t+1})`，无需任务奖励即可在线应对腕部相机碰歪、舵机零点滑移、跨关节耦合、电机磨损、过增益硬件、1 步总线延迟、步长抖动、传感器毛刺与局内突发故障。
- **极致轻量与零遗忘：** CPU 更新仅需 **~1.96 ms**，标定参数负载仅 **24–336 字节**（`4(d_a^2 + d_a)` 字节 float32，不含 `.pt` 文件头），不改任何原模型权重，拔除即 `0.00%` 遗忘。
- **内置自动化压测：** 附带 `270+` 随机机器人 Fuzz 套件与 5×5 噪声/毛刺工作包络相图（CPU 约 35 秒，已接入 CI）。

> [!NOTE]
> **验证范围说明：** 下文数据均在 12 套物理仿真基准（`LIBERO-Long`、`LIBERO-Spatial`、`LIBERO-Object`、`LIBERO-Goal`、`PushT`、`ALOHA`、`Meta-World`、`mt80`、`DMControl`、`MyoSuite`、`DINO-WM`、`LeWM`）以及 270+ 随机机器人 Fuzz 中测得，作者尚未完成物理真机实拍验证；上机前可先跑 `python -m shiftadapt clean_rollout.npz` 体检，欢迎通过[真机实测报告模板](.github/ISSUE_TEMPLATE/hardware_report.md)提交反馈。

## 快速上手

仅依赖 `torch>=2.0` 与 `numpy>=1.21`：

```bash
git clone https://github.com/code-crafter-art/shiftadapt.git && cd shiftadapt
pip install -e .                         # 或直接拷贝 shiftadapt/adapter.py

python -m shiftadapt                     # 2 秒 CPU 自检
python -m shiftadapt clean_rollout.npz   # 上机前体检（模式/延迟/R^2/条件数）
python tests/test_adapter.py             # 12 项单元与对抗测试
python tests/test_robustness_fuzz.py     # 270+ 随机机器人 Fuzz（约 35s）
```

### 1. 接入任意冻结策略（VLA、Diffusion Policy、ALOHA ACT、SO-100、反应式 RL、四足）

统一接口用 Cauchy-IRLS 从一条正常轨迹完成标定（即使标定轨迹混有毛刺与停滞也不受影响），并通过交错 80/20 验证自动识别 `delta` 与一阶 `pd` 舵机以及 `0–2` 步总线延迟（对于 `PushT` 这类笛卡尔相对目标策略，建议显式传入 `mode="absolute"`）：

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

**生态现成模板：** [LeRobot 策略包装器](examples/wrap_lerobot_policy.py) · [ROS2 (`rclpy`) 节点](examples/ros2_node_template.py) · [TD-MPC2](examples/plug_into_tdmpc2.py) · [DINO-WM / LeWM](examples/plug_into_dinowm.py) · [5 接口示例](examples/plug_into_lerobot_vla.py)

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

同一份冻结 `628` 行代码覆盖全部 6 大机器人范式、12-DOF 四足运动与多套未见环境（原权重经 SHA-256 校验确认全程冻结、无奖励、拔除遗忘 `0.00%`）：

| 范式 | 已实测模型 | 负载 / 耗时 | 正常机 | 偏移表现（原模型 → ShiftAdapt） |
|---|---|---:|---:|---|
| **基础 VLA** | `π₀.₅` 3.617B（`LIBERO-Long` + 3 未见） | `48–96 B` / `~1.9 ms` | `90–100%` | 6-DOF SE(3) `0% → 83.3%` · A→B `0% → 100%` · 0 步迁移 `0% → 100%` |
| **视觉扩散策略** | `diffusion_pusht` 262.7M（原始像素） | `24 B` / `~1.96 ms` | `80.0%` | 6 项均值 `20.0% → 73.3%`（`A→B 80%`，`漂移/延迟/毛刺 70%`） |
| **双臂 ACT** | `ALOHA` 14-DOF 51.6M（`TransferCube`） | `336 B` / `~4.6 ms` | `50.0%` | 5 项均值 `2.0% → 38.0%`（`磨损 60%`，`零点/毛刺/增益 40%`） |
| **反应式 RL** | 冻结 `TD-MPC2` Actor（`MW` + `MT80`） | `48 B` / `~1.96 ms` | `94–100%` | `MT80 未见 12 任务` `63.0% → 84.3%` · `Unseen5` `31.1% → 68.9%` |
| **12-DOF 四足** | 冻结 `TD-MPC2` Actor（`quadruped-run`） | `624 B` / `0.55 ms` | `708.3` | 4 项重故障 `95.3 → 356.9`（`反相 398.5`，`换腿 348.1`） |
| **世界模型** | `DINO-WM` · `LeWM` · `TD-MPC2` | `24 B–6 KB` / `~29 ms` | `100.0%` | `DINO-WM 74.7%` · `LeWM 89.3%` · `MW-14 89.1%` · `MyoSuite 32.2%` |

*接口兼容（尚未实测）：* `OpenVLA`、`GR00T`、`RDT`、`Octo`、`SO-100`、`Franka`、`UR5`、`SAC`/`PPO`/`BC`。

<details>
<summary><b>展开完整细分评测：未见场景泛化、真实物理极端噪声压测、世界模型明细与 CPU 延迟表（3–39 DOF）</b></summary>

<br/>

#### 1. 基础 VLA 明细（`3.617B π₀.₅`，权重 SHA-256 冻结校验，48–96 字节）

| 测试项（628 行最终冻结版） | 原模型 | **ShiftAdapt** | 备注 |
|---|---:|---:|---|
| **3 套未见 LIBERO 场景 — 正常机**（`spatial`/`object`/`goal` 9 任务） | `100.0%` | **`100.0%`** (9/9) | 3 套全新场景全部零退化（`from_rollout` 自动识别） |
| **48 字节跨套件 0 步迁移**（`spatial → object + goal`，`rot90`） | `0.0%` | **`100.0%`** (6/6) | 仅在 `spatial` 单任务标定（`dW=1.957`），目标 0 步适应 |
| **3 套未见 LIBERO 场景 — 单局冷启动**（`rot90` / `so3+毛刺`） | `0.0% / 0.0%` | **`44.4% / 33.3%`** | 单局冷启动实测（`spatial 66.7%`，`object 33.3%`） |
| **LIBERO-Long — 全 6-DOF SE(3)**（`2×3D = 96 字节`） | `0.0%` | **`83.3%`** (10/12) | `3.96 ms` CPU（0.2 mm / 1 mrad + 5% 毛刺） |
| **LIBERO-Long — 局内故障 A → B 反转**（第 120 步切换） | `0.0%` | **`100.0%`** (4/4) | `1.76 ms` CPU，双层 BIC 自动剪除陈旧样本 |
| **LIBERO-Long — 1.8× 过增益**（纯增益 / + 3D SO(3)） | `75.0% / 0.0%` | **`75.0% / 75.0%`** | `1.80–1.90 ms` CPU |
| **LIBERO-Long — 3D SO(3) + 磨损 + 偏置 + 2 mm + 5% 毛刺** | `0.0%` | **`58.3%`** (7/12) | `2.32 ms` CPU（手动 `LinearKinematics(B0)`） |
| **LIBERO-Long — 全部 10 厨房正常机**（手动 `B0`，`nominal_var=0`） | `100.0%` | **`90.0%`** (9/10) | 均值 `dW=0.283`，`2.47 ms` CPU（`from_rollout` 为 `100.0%`） |

*补充基线参考（同核心算法）：* `LIBERO-Long Full60` `10.0% → 80.0%`（48/60），`SmolVLA 450M` 正常机 `100.0%`、连续漂移 `80.0%`（50 步开环块噪声偏大，`rot90` 为 `20.0%`）。

#### 2. 视觉扩散策略、14-DOF 双臂 ACT、反应式 RL 与未见任务明细

| 基准与模型 | 正常机（原 → 插件） | 偏移均值（原 → 插件） | 关键细分场景 |
|---|---:|---:|---|
| **Diffusion Policy 262.7M**（`PushT`，140 局，`24 B`） | `80.0% → 80.0%` | **`20.00% → 73.33%`** | `A→B 80%` · `漂移 70%` · `lag1+rot90 70%` · `毛刺 70%` |
| **ALOHA ACT 51.6M**（`14-DOF`，120 局，`336 B`） | `50.0% → 50.0%` | **`2.00% → 38.00%`** | `磨损 60%` · `零点 40%` · `过增益 40%` · `毛刺 40%` · `漂移 10%` |
| **MT80 未见 12 任务**（`48.8M` 策略，`48 B`） | `97.2% → 94.4%` | **`62.96% → 84.26%`** | 12 项未见任务零调参（`plate-slide/coffee-push 0→100%`） |
| **Meta-World 未见 5 任务**（120 局，`48 B`） | `100.0% → 100.0%` | **`31.11% → 68.89%`** | `rot90 0→80.0%` · `so3+毛刺 13.3→53.3%` · `drift 73.3%` |
| **Meta-World 较难未见 7 任务**（210 局，`48 B`） | `66.7% → 71.4%` | **`17.86% → 42.86%`** | `so3+毛刺 0→52.4%` · `rot90 0→47.6%`（`push-wall 100%`） |
| **Meta-World 核心 4 任务**（168 局，`48 B`） | `100.0% → 100.0%` | **`34.72% → 51.39%`** | `rot90 0→58.3%` · `so3+毛刺 16.7→58.3%` · `1.8× 100%` |
| **12-DOF 四足 RL**（`quadruped-run`，`624 B`） | `711.8 → 708.3` | **`95.3 → 356.9`** | `反相 398.5` · `复合 389.5` · `换腿 348.1` *（GIF 494.9）* |
| **38-DOF 机械狗**（`dog-run`，非线性 `wm.next`） | `51.5 → 70.7` | **`9.6 → 19.3`**（`2.0×`） | 线性 `R²=0.14 < 0.50` 自动预警，需配合非线性模型 `F₀` |

#### 3. 真实 MuJoCo 物理极端传感器噪声与毛刺压测（Meta-World 3 任务，`rot90`，`30 mm` 毛刺）

| 高斯噪声 + `30 mm` 异常毛刺率 | `0 mm / 0%` | `2 mm / 5%` | `5 mm / 10%` | `10 mm / 15%` | `15 mm / 20%` |
|---|---:|---:|---:|---:|---:|
| **原冻结策略** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **ShiftAdapt（48 字节）** | `44.4%` (4/9) | **`66.7%`** (6/9) | **`44.4%`** (4/9) | `22.2%` (2/9) | `11.1%` (1/9) |

#### 4. 视觉与潜空间世界模型明细

| 基准与冻结主干 | 原模型 | AdaWM | 全参微调 TTT | **ShiftAdapt** | 适配参数 |
|---|---:|---:|---:|---:|---:|
| **62M `DINO-WM Wall`**（3 偏移，75 局） | `36.00%` | `38.67%` | `68.00%` (20M) | **`74.67%`** | `6` (`24 B`) |
| **10.8M `LeWM TwoRoom`**（3 偏移，75 局） | `38.22%` | `44.89%` | `67.11%` (10.8M) | **`89.33%`** | `6` (`24 B`) |
| **Meta-World 14 任务**（6 偏移，4,200 局） | `75.24%` | `75.71%` | `78.33%` (5M) | **`89.05%`** *（628L 核验 `100%`）* | `20` (`80 B`) |
| **48.8M `mt80` 80 任务模型**（源 / 0 步迁移） | `0% / 0%` | — | `0% / 10%` | **`90.0% / 80.0%`** | `20` (`80 B`) |
| **MyoSuite 39 肌仿生手**（3 偏移，360 局） | `18.89%` | `21.11%` | `31.11%` (5M) | **`32.22%`** *（唯一解出 6 对互换）* | `1,560` (`6,240 B`) |
| **DMControl 5 机器人**（5 物理偏移，1,000 局） | `448.16` | `496.50` | `500.39` (5M) | **`513.63`**（`p = 0.035`） | `42–1,482` |

#### 5. CPU 耗时实测（`examples/benchmark_latency.py`，628 行冻结版，PyTorch 2.8，`N=300`，16 步块）

| 机器人形态 | `action_dim` | 参数负载 | `update(kin)` CPU | `pullback(16, d_a)` |
|---|---:|---:|---:|---:|
| 3D 末端增量臂（`π₀.₅`、`SmolVLA`、RL） | `3` | `48 字节` | `1.96 ms` | `123.9 μs` |
| 6-DOF 单臂（ALOHA 单侧） | `6` | `168 字节` | `2.29 ms` | `126.4 μs` |
| 7-DOF 关节臂 | `7` | `224 字节` | `2.57 ms` | `147.5 μs` |
| 14-DOF 双臂（`2×7` 整块 / `2×6` 分臂） | `14` | `840 B` / `336 B` | `3.61 ms` | `166.2 μs` |
| 39 肌仿生手（`MyoSuite`） | `39` | `6,240 字节` | `4.75 ms` | `54.7 μs` |

</details>

## 自动化鲁棒性压测与工作包络

固定仿真很难穷举边界故障。[`tests/test_robustness_fuzz.py`](tests/test_robustness_fuzz.py) 在 CPU 上约 **35 秒**即可跑完 **270+ 随机机器人自动化 Fuzz 与 5×5 噪声×毛刺相图**（已接入 GitHub Actions CI）：

- **数值安全与零崩溃（`120/120`）：** 随机 `1–39 DOF`、`1e-4` 至 `1e+4` 量纲、坏死关节、NaN/Inf 爆发、全零停滞窗口、变步长 `dt` 与 `0–2` 步延迟 → **0 崩溃、0 NaN**。
- **正常机误触发审计（`56/60`）：** 2–10% 未建模噪声 + 5% 阻尼拖曳 + 15% 停滞 + 偶发毛刺 → **误触发率 6.7%，最差跟踪误差比 `1.00×`**。
- **随机严重偏移恢复（`88/90 = 97.8%`）：** 随机 `SO(d)` 旋转、`[0.55×, 1.75×]` 增益、偏置、脏标定（8% 毛刺 + 20% 停滞）及最高 35% 在线停滞 / 8% 毛刺 → **`97.8%` 将跟踪误差削减超过 75%**。
- **变态不变性核验（`4/4 通过`）：** 跨 8 个数量级单位缩放不变（`<1e-4`）、通道置换等变（`<1e-3`）、65% 空等带重力下垂的 ALOHA 舵机恢复、12-DOF 低秩强相关轨迹不误漂。

**二维工作包络相图**（三维 `rot90 + 偏置` 跟踪误差削减率；注：状态毛刺率 $p$ 会污染约 $2p$ 的转移样本）：

| 相对噪声 \ 状态毛刺率 | `0%` | `5%`（约 10% 转移） | `10%`（约 19% 转移） | `15%`（约 28% 转移） | `20%`（约 36% 转移） |
|---|---:|---:|---:|---:|---:|
| **`0%`** | `98.5%` | `98.6%` | `98.6%` | `96.1%` | `88.9%` |
| **`5%`** | `97.0%` | `97.1%` | `97.3%` | `96.9%` | `74.4%` |
| **`15%`** | `90.6%` | `93.0%` | `91.3%` | `88.2%` | `84.6%` |
| **`30%`** | `86.5%` | `85.5%` | `86.8%` | `81.3%` | `31.3%` |
| **`50%`** | `32.1%` | `27.4%` | `10.3%` | `0.0%` | `0.0%` |

## 算法原理

### 1. 同一套物理分解统一 6 大范式

围绕任意冻结名义预测器 $F_0$ （既可以是预训练神经世界模型，也可以是策略侧线性名义运动学 $F_0(s, a) = s + B_0 a$ ），ShiftAdapt 将真实偏移拆解为**输入侧仿射动作传输** $(W, c) \in \mathbb{R}^{d_a \times d_a} \times \mathbb{R}^{d_a}$ 与**输出侧状态残差** $r_{\text{GP}}(s)$ ：

```math
F_{\text{real}}(s, a) \approx \Pi_{\mathcal{M}}\left(F_0(s, W a + c) + r_{\text{GP}}(s)\right)
```

- **正向预测（规划世界模型，`predict`）：** 输出 $F_0(z, W a + c) + r_{\text{GP}}(z)$ 并无条件执行流形投影 `manifold_proj`（对 TD-MPC2 为分组非负 L1 单纯形归一化 `simnorm_proj`）。原权重全程不动，拔除即精确复原（`0.00%` 遗忘）。
- **逆向拉回（无规划器策略，`act` / `pullback`）：** 在线辨识出 $(W, c)$ 后，采用 **Wishart 尺度不变阻尼逆**输出补偿动作，使硬件实际执行出 $W a_{\text{send}} + c \approx a_{\text{des}}$ ：

```math
a_{\text{send}} = \left(W^\top W + \lambda I\right)^{-1} W^\top (a_{\text{des}} - c), \qquad \lambda = \max\left(\frac{\lVert W \rVert_F^2}{\max(N, 1)}, 10^{-6}\right)
```

对正交变换 $W$ ，阻尼项 $\lambda = \lVert W \rVert_F^2 / N$ 精确等于 $d_a \times d_a$ 矩阵的 Wishart 估计方差 $d_a / N$ （防止 12-DOF 四足在样本尚不足的早期反演发散翻车），同时在 `1e-4` 至 `1e+4` 任意物理量纲下保持**严格尺度不变**。

### 2. 抗污离线标定与自动接口统一（`from_rollout`）

三类常见控制栈在物理上统一归约为 $\Delta s_t \approx B_0 u_t$ ：增量控制取 $u_t = a_t$ ，绝对目标取 $u_t = a_t - s_t$ ，一阶 PD 舵机满足 $\Delta q_t + \mathrm{diag}(b_{\text{pd}})(q_t - q_0) \approx \mathrm{diag}(b_{\text{pd}})(W u_{\text{send}} + c)$ ：

- **4 轮 Cauchy-IRLS 抗污标定（`_fit_ols` 与 `from_pd_rollout`）：** 拟合名义雅可比 $B_0$ 与对角 PD 增益 $b_{\text{pd}} \in [0.05, 1.5]$ （先做物理包络限幅 $|\Delta q| \le 1.5|q_{\text{cmd}} - q|$ ），即便标定轨迹含 15% 十倍毛刺与 25% 顶撞停滞也能精确复原。
- **交错 80/20 验证 + Geman-McClure 有界 $R^2$ ：** 按全轨迹均匀抽样留出折（`t % 5 == 2`）评估泛化拟合度，自动判定 `delta` / `pd` / `absolute` 与 `0–2` 步总线延迟。
- **经验 Q3（`0.75`）死区底噪（`nominal_var`）：** 从正常轨迹测出真实接触与传感底噪，作为在线双层 BIC 的死区方差下界 $s_{\text{floor}}$ 。

### 3. 策略侧在线求解（`float64` EM-IRLS + Cauchy 对数双层 BIC）

将观测转移投影回动作空间 $\hat{a}^{\text{obs}}_i = B_0^+ \Delta s_i$ ，在 `float64` 下求解极小的 $(d_a + 1)\times(d_a + 1)$ 线性系统，记 $\Theta = [W, c]$ 且 $\Theta_0 = [I, 0]$ 。

#### 3.1 50% 崩溃点中位数尺度 EM 岭回归

按动作量纲归一化，全部能量与残差尺度用抗污中位数初始化，每轮迭代更新：

```math
w_i = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + m_a} \cdot \frac{1}{1 + e_i / \sigma^2}, \qquad \lambda = \frac{d_a \sigma^2}{1 + \lVert \Theta - \Theta_0 \rVert_F^2}
```

经验贝叶斯岭正则自动把未激励方向收缩回 $I$ ，同时天然兼容磨损（`<1×`）与过增益（`1.5×–1.8×`）硬件，无需额外人工奇异值截断。

#### 3.2 过增益不变宽带红降加权与零排序 Cauchy 对数尺度

记 $m_e = \mathrm{median}(e)$ 与归一化输出幅值 $r_{\text{hi}}$ ，权重与尺度估计为：

```math
r_{\text{hi}} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\max(\text{ref}, \mathrm{median}(\lVert \hat{a}^{\text{obs}} \rVert_2^2))}, \qquad w_{s,i} = \frac{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2}{\lVert \hat{a}^{\text{obs}}_i \rVert_2^2 + \text{ref}} \cdot \frac{1}{1 + (r_{\text{hi}} / 4)^2}
```

```math
\hat{\sigma}^2 = m_e \exp\left(\frac{\sum_i w_{s,i} \ln(1 + e_i / m_e)}{\sum_i w_{s,i}}\right)
```

该尺度无需排序，同时消除停滞帧、保留 `1.8×` 合法过增益运动、以对数有界影响压制碰撞与毛刺离群帧，并充分利用全部 100% 样本。

#### 3.3 带死区底噪的双层 Schwarz BIC

设窗口基准 $L = 9(d_a + 1)$ 、 $q = d_a + 1$ 、 $p = d_a(d_a + 1)$ ，变点剪枝门控（满足 $N \ge 2L$ 时剪除突变前陈旧样本）与零假设锁稳门控（正常机锁死精确 $(I, 0)$ ）统一使用有限样本高斯自由度修正 $n / (n - q)$ 与经验死区底噪 $\max(\hat{\sigma}^2, s_{\text{floor}})$ ：

```math
(n_{\text{eff}} d_a)\ln\left(\frac{s_0}{s_1}\right) > 2 p \ln(n_{\text{eff}} d_a)
```

### 4. 世界模型侧适配（H 步 Cauchy MAP + 异方差 `1 + K_RBF` 高斯过程）

当 $F_0$ 为可微神经世界模型（`TD-MPC2`、`DINO-WM`、`LeWM`）时：

- **均值恒为 1 的线性近因精度：** $\tau_i = \frac{2i}{N + 1}$ 满足 $\frac{1}{N}\sum \tau_i = 1$ ，在连续漂移下平滑偏向新样本，静态偏移下不损失有效样本数。
- **H 步尺度不变 Cauchy MAP：** 在收缩域 $\sigma_{\max}(W) \le 1$ 与 $\lVert c \rVert_\infty \le 1$ 上最小化自归一化展开误差加 Cauchy 先验 $\frac{d_a}{M}\ln(1 + \lVert W - I \rVert_F^2 + \lVert c \rVert_2^2)$ 。
- **异方差 `1 + K_RBF` 高斯过程残差：** 对 $r_i = z_{i+1} - F_0(z_i, W a_i + c)$ 采用数据自适应带宽 $\ell^2 = \overline{\lVert z_{i+1} - z_i \rVert_2^2}$ 与异方差对角噪声 $\tau_i^{-1}$ ，带 Cholesky 抖动兜底，单次 GEMM 推理仅需 `~0.15 ms`，用于捕获质量、阻尼、重力等纯物理偏移。

## 常见问题

- **哪些问题能修？** 腕部/手眼相机任意三维旋转、轴向反转、舵机零点滑移、跨关节耦合、电机磨损、`1.5×–1.8×` 过增益硬件、1 步总线延迟、循环周期抖动（`dt` 比率）、高比例传感器毛刺（工作包络覆盖至约 30% 噪声 × 15% 状态毛刺）与局内突发故障（配合规划世界模型还可处理质量、阻尼、重力与肌腱互换）。
- **三脚架第三人称外部相机歪了能修吗？** 不能——此时本体转移仍满足名义运动学（ $\Delta s - B_0 a \equiv 0$ ），纯外部视角偏移无法仅从状态-动作转移反推。
- **无规划器策略遇上物体变重 2 倍？** `act()` / `pullback()` 只修正动作执行通道 `(W, c)`；纯环境物理突变需要规划世界模型（`predict()` + GP 残差）。
- **线性运动学何时触顶？** 高维纯力矩/强非线性系统当线性 `R² < 0.50`（如 38-DOF `dog-run` `R² = 0.14`）时，体检命令会自动预警，此时应直接向 `update(F_0)` 传入可微非线性动力学模型 $F_0(s, a)$ 。跨任务 `.pt` 迁移要求同台机器人、相同动作量纲与坐标系。

## 引用与协议

引用元数据见 [`CITATION.cff`](CITATION.cff) · [MIT License](LICENSE)。
