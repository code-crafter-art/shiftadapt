---
name: Real-Robot Deployment Report
about: Share a hardware test report (SO-100, ALOHA, Franka, UR5, xArm, ROS2, etc.)
title: "[Hardware] <Robot / Policy>: <Brief Result>"
labels: hardware-report
---

### Setup
- **Robot hardware:** (e.g., SO-100, ALOHA ViperX, Franka FR3, UR5e)
- **Frozen policy / model:** (e.g., pi0.5, SmolVLA, Diffusion Policy, ACT, TD-MPC2)
- **Control interface & rate:** (e.g., 3D EEF delta @ 20 Hz, 6-DOF PD position servo @ 50 Hz, ROS2)

### Pre-Flight Check Output (`examples/preflight_check.py`)
- `R^2`:
- `cond(B0)`:
- `action_delay`:
- Clean shadow dry-run `w_delta_fro`:

### Shift Tested & Observations
- **Hardware shift / disturbance:** (e.g., camera bump, encoder offset, gain mismatch, load wear)
- **Outcome (Frozen vs. ShiftAdapt):**
- **CPU latency & diagnostics (`adapter.diagnostics()`):**
- **Logs / video link (optional):**
