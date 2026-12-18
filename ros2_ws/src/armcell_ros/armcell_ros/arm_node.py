"""ROS 2 node wrapping the armcell simulation.

Topics
------
subscribed  /arm/target_point   geometry_msgs/Point   move the tool tip to (x, y, z) [m]
subscribed  /arm/pick_color     std_msgs/String       "red" | "green" | "blue": vision pick-and-place
subscribed  /arm/home           std_msgs/Empty        go to the home pose
published   /joint_states       sensor_msgs/JointState  50 Hz
published   /arm/status         std_msgs/String       IDLE / BUSY: ... / DONE: ... / ERROR: ...

Parameters
----------
gui (bool, default false)   open the PyBullet 3-D window
seed (int, default 3)       random layout of the blocks

The physics + controller run in their own thread at 240 Hz (real time); ROS
callbacks only put jobs on a queue, so a long move never blocks the executor.
"""
import os
import queue
import sys
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

# Make the armcell package importable when running from the repo checkout:
#   export ARMCELL_ROOT=/path/to/robot-arm-cell
sys.path.insert(0, os.environ.get("ARMCELL_ROOT", os.path.join(os.path.dirname(__file__), *[".."] * 4)))

from armcell.sim import CLEAR_Q, DROP_ZONES, ArmCell, MotionFault  # noqa: E402
from armcell.vision import OverheadCamera, detect_blocks  # noqa: E402

JOINT_NAMES = [f"lbr_iiwa_joint_{i}" for i in range(1, 8)]


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm_node")
        self.declare_parameter("gui", False)
        self.declare_parameter("seed", 3)
        self.jobs: "queue.Queue[tuple]" = queue.Queue()
        self.js_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.status_pub = self.create_publisher(String, "/arm/status", 10)
        self.create_subscription(Point, "/arm/target_point",
                                 lambda m: self.jobs.put(("move", (m.x, m.y, m.z))), 10)
        self.create_subscription(String, "/arm/pick_color",
                                 lambda m: self.jobs.put(("pick", m.data.strip().lower())), 10)
        self.create_subscription(Empty, "/arm/home", lambda _m: self.jobs.put(("home", None)), 10)
        self._steps = 0
        self._stop = threading.Event()
        self.worker = threading.Thread(target=self._run_sim, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------ helpers
    def _status(self, text: str):
        self.status_pub.publish(String(data=text))
        self.get_logger().info(text)

    def _publish_joints(self, arm: ArmCell):
        self._steps += 1
        if self._steps % 5:                     # 240 Hz / 5 = 48 Hz
            return
        q, qd = arm.joint_state()
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = q.tolist()
        msg.velocity = qd.tolist()
        self.js_pub.publish(msg)

    # ------------------------------------------------------------ worker
    def _run_sim(self):
        arm = ArmCell(gui=self.get_parameter("gui").value, seed=self.get_parameter("seed").value,
                      speed=1.0)
        arm.spawn_blocks()
        arm.on_step.append(self._publish_joints)
        arm.move_joints(CLEAR_Q)
        cam = OverheadCamera(arm.cid)
        self._status("IDLE")
        while not self._stop.is_set():
            try:
                kind, arg = self.jobs.get_nowait()
            except queue.Empty:
                arm.step()                      # hold position
                continue
            try:
                if kind == "move":
                    self._status(f"BUSY: move to {np.round(arg, 3).tolist()}")
                    arm.move_to(arg)
                elif kind == "home":
                    self._status("BUSY: home")
                    arm.home()
                elif kind == "pick":
                    if arg not in DROP_ZONES:
                        raise ValueError(f"unknown colour '{arg}'")
                    self._status(f"BUSY: pick {arg}")
                    arm.move_joints(CLEAR_Q)
                    dets = [d for d in detect_blocks(cam, (arg,))
                            if np.linalg.norm(d.xyz_top[:2] - np.array(DROP_ZONES[arg])) > 0.1]
                    if not dets:
                        raise MotionFault(f"no {arg} part in view")
                    arm.pick(dets[0].xyz_top)
                    arm.place(DROP_ZONES[arg])
                    arm.move_joints(CLEAR_Q)
                self._status(f"DONE: {kind} {arg if arg is not None else ''}".strip())
            except (MotionFault, ValueError) as e:
                self._status(f"ERROR: {e}")
        arm.disconnect()

    def destroy_node(self):
        self._stop.set()
        self.worker.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
