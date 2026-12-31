# ShiftAdapt

**Online test-time adaptation and calibration middleware for frozen robotics models (`LeRobot`, VLAs, Diffusion Policy, ACT, RL, and World Models).**

[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

**ShiftAdapt** (algorithm: **GP-Dual-MAP**) is a single-file PyTorch + NumPy middleware that sits between a frozen robot policy or planning world model and the robot controller. From raw proprioceptive transitions `(s_t, a_t, s_{t+1})` alone, it adapts online on CPU without retraining, task rewards, or modifying base model weights.

```python
from shiftadapt import ShiftAdapter

# 1. Calibrate once on one nominal rollout
adapter = ShiftAdapter.from_rollout(states, actions, next_states)

# 2. One line in your control loop
adapter.new_episode()
a_send = adapter.act(a_policy, state=s_t)
```

> **Release notice:** Initial repository setup complete. The full `v1.0.0` package (single-file `shiftadapt/adapter.py`, unit & automated robustness fuzz test suites, demos, bilingual documentation, and full simulation benchmarks) is being finalized and uploaded shortly.

## License

[MIT License](LICENSE)
