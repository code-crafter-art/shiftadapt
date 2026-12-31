"""Minimal ROS2 (`rclpy`) middleware node template for ShiftAdapt.

Sits between any frozen policy node and the robot controller topic:
  Subscribes: /policy_action (Float32MultiArray), /robot_state (Float32MultiArray)
  Publishes : /adapted_action (Float32MultiArray)

Includes a built-in `--mock` mode so you can run & verify the full loop without ROS2 installed:
    python examples/ros2_node_template.py --mock
"""

from __future__ import annotations

import argparse
import time
import numpy as np

from shiftadapt import ShiftAdapter


def build_adapter_from_npz(calib_npz: str, mode: str = "auto") -> ShiftAdapter:
    data = np.load(calib_npz)
    if "states" in data and "actions" in data and "next_states" in data:
        return ShiftAdapter.from_rollout(data["states"], data["actions"], data["next_states"], mode=mode)
    if "q_cur" in data and "q_cmd" in data and "q_next" in data:
        return ShiftAdapter.from_rollout(data["q_cur"], data["q_cmd"], data["q_next"], mode="pd")
    s0 = np.zeros_like(data["deltas"], dtype=np.float32)
    return ShiftAdapter.from_rollout(s0, data["actions"], data["deltas"], mode="delta" if mode == "auto" else mode)


def run_ros2_node(calib_npz: str, nominal_hz: float = 20.0, mode: str = "auto") -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    class ShiftAdaptNode(Node):
        def __init__(self) -> None:
            super().__init__("shiftadapt_middleware")
            self.adapter = build_adapter_from_npz(calib_npz, mode=mode)
            self.nominal_dt = 1.0 / nominal_hz
            self.latest_state: np.ndarray | None = None
            self.last_t: float | None = None
            self.pub = self.create_publisher(Float32MultiArray, "/adapted_action", 10)
            self.create_subscription(Float32MultiArray, "/robot_state", self._on_state, 10)
            self.create_subscription(Float32MultiArray, "/policy_action", self._on_action, 10)
            self.get_logger().info(f"ShiftAdapt ready (mode={self.adapter.mode}, delay={self.adapter.action_delay})")

        def _on_state(self, msg: Float32MultiArray) -> None:
            self.latest_state = np.asarray(msg.data, dtype=np.float32)

        def _on_action(self, msg: Float32MultiArray) -> None:
            a_pol = np.asarray(msg.data, dtype=np.float32)
            if self.latest_state is None:
                self.pub.publish(msg)
                return
            now = time.monotonic()
            dt_ratio = None if self.last_t is None else max((now - self.last_t) / self.nominal_dt, 1e-3)
            self.last_t = now
            a_send = self.adapter.act(a_pol, state=self.latest_state, dt=dt_ratio)
            out = Float32MultiArray()
            out.data = a_send.astype(np.float32).tolist()
            self.pub.publish(out)

    rclpy.init()
    node = ShiftAdaptNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_mock_loop() -> None:
    """Pure-CPU mock ROS2 loop with variable wall-clock jitter and 90-deg wrist rotation."""
    rng = np.random.default_rng(7)
    b0 = np.eye(3, dtype=np.float32) * 0.012
    a_nom = rng.uniform(-0.8, 0.8, size=(100, 3)).astype(np.float32)
    s_nom = np.zeros_like(a_nom)
    adapter = ShiftAdapter.from_rollout(s_nom, a_nom, a_nom @ b0.T)

    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    eef = np.zeros(3, dtype=np.float32)
    prev_dt: float | None = None
    for _ in range(120):
        a_pol = rng.uniform(-0.6, 0.6, size=3).astype(np.float32)
        a_send = adapter.act(a_pol, state=eef, dt=prev_dt)
        prev_dt = float(rng.uniform(0.8, 1.25))
        eef = eef + prev_dt * ((a_send @ rot90.T) @ b0.T)

    err = float(np.linalg.norm(adapter.W.detach().numpy() - rot90))
    print(f"[ROS2 Mock Node] mode={adapter.mode} delay={adapter.action_delay} | ||W-W*||_F={err:.4f}")
    assert err < 0.02


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=str, default=None, help="Path to clean rollout .npz")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "delta", "absolute", "pd"])
    ap.add_argument("--mock", action="store_true", help="Run offline CPU mock without ROS2")
    args = ap.parse_args()
    if args.mock or args.calib is None:
        run_mock_loop()
    else:
        run_ros2_node(args.calib, nominal_hz=args.hz, mode=args.mode)


if __name__ == "__main__":
    main()
