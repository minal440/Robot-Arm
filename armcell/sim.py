"""PyBullet simulation of a KUKA LBR iiwa 7-DOF industrial arm in a pick-and-place cell.

Control architecture (all 7 joints, 240 Hz) -- computed-torque control with a
PID outer loop:

    quintic trajectory ──► q_d, qd_d, qdd_d
                                │
         v  = qdd_d + PID(q_d − q,  qd_d − qd)        <- armcell.pid.PID, per joint
         τ  = M(q)·v + C(q, qd)·qd + G(q)             <- inverse dynamics

The inverse-dynamics term cancels gravity, Coriolis forces and the coupling
between joints, so every joint behaves like an independent unit inertia and one
set of PID gains (natural frequency WN, damping ZETA) works for the whole arm.
The integral term mops up what the model does not know (e.g. the payload).

Why not independent PID per joint? On the iiwa, joints 1 and 3 are nearly
coaxial in the home pose, so their combined "twist" mode has tiny inertia and
decentralised PID gains large enough for joint 1 drive that mode unstable.
(That was the first version of this file; see the README "lessons" section.)

PyBullet's built-in position motors are switched OFF and the joints are driven
in pure TORQUE_CONTROL, so this controller is what actually moves the arm.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pybullet as p
import pybullet_data

from .pid import PID, design_gains
from .trajectory import duration_for, quintic

DT = 1.0 / 240.0
EE_LINK = 6
N_JOINTS = 7
DOWN = p.getQuaternionFromEuler([0.0, -math.pi, 0.0])   # tool pointing at the floor

# PID gains in acceleration units (computed-torque makes every joint a unit
# inertia): kp = WN², kd = 2·ZETA·WN, ki = kp·WN/8. See armcell.pid.design_gains.
WN = 30.0          # rad/s  (~5 Hz position bandwidth)
ZETA = 1.0         # critically damped -> no overshoot on a nominal joint
ACCEL_LIMIT = 400.0  # rad/s² clamp on the PID correction
I_ZONE = 0.02        # rad: integrator only active close to the setpoint
TORQUE_LIMIT = np.array([300, 300, 300, 300, 300, 300, 300], dtype=float)

HOME_Q = np.array([0.0, 0.3, 0.0, -1.6, 0.0, 1.25, 0.0])
REST_POSE = HOME_Q.tolist()
# Arm swung towards the drop zones, out of the overhead camera's view
CLEAR_Q = np.array([-1.35, 0.3, 0.0, -1.6, 0.0, 1.25, 0.0])

COLORS = {
    "red": (0.85, 0.12, 0.12, 1.0),
    "green": (0.10, 0.70, 0.20, 1.0),
    "blue": (0.12, 0.30, 0.90, 1.0),
}
COLOR_IDS = {"red": 1, "green": 2, "blue": 3}

# Drop zones (x, y) on the floor, one per colour
DROP_ZONES = {
    "red": (0.05, -0.55),
    "green": (0.25, -0.55),
    "blue": (0.45, -0.55),
}

BLOCK_SIZE = 0.05
TOOL_OFFSET = 0.048 + 0.012   # link-7 origin -> bottom of flange (48 mm) + suction cup (12 mm)
HOVER = 0.15                  # approach height above a part (m)


class EStopError(RuntimeError):
    """Raised inside a motion when the emergency stop is active."""


class MotionFault(RuntimeError):
    """Raised when a motion fails (tracking error, unreachable target...)."""


@dataclass
class Block:
    body: int
    color: str


@dataclass
class Telemetry:
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    q_des: list = field(default_factory=list)
    tau: list = field(default_factory=list)

    def append(self, t, q, q_des, tau):
        self.t.append(t)
        self.q.append(q.copy())
        self.q_des.append(q_des.copy())
        self.tau.append(tau.copy())


class ArmCell:
    def __init__(self, gui: bool = False, seed: int = 0, speed: float | None = None,
                 wn: float = WN, zeta: float = ZETA, use_integral: bool = True,
                 i_zone: float = I_ZONE):
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        self.gui = gui
        self.speed = speed        # None = as fast as possible, 1.0 = real time, 4.0 = 4x
        self._wall0: float | None = None
        self.rng = np.random.default_rng(seed)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(DT, physicsClientId=self.cid)

        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True,
                                physicsClientId=self.cid)
        info = [p.getJointInfo(self.robot, j, physicsClientId=self.cid) for j in range(N_JOINTS)]
        self.q_lo = np.array([i[8] for i in info])
        self.q_hi = np.array([i[9] for i in info])

        for j, q in enumerate(HOME_Q):
            p.resetJointState(self.robot, j, q, 0.0, physicsClientId=self.cid)
        # The URDF sets joint damping 0.5 N·m·s/rad on every joint. PyBullet applies it
        # explicitly, and on the 0.0006 kg·m² wrist joint that alone makes the
        # 240 Hz simulation diverge (damping·dt/J ≈ 3.5 > 2). Remove it; the
        # controller provides the damping instead.
        for j in range(N_JOINTS):
            p.changeDynamics(self.robot, j, jointDamping=0.0, linearDamping=0.0,
                             angularDamping=0.0, physicsClientId=self.cid)
        # Disable the default velocity motors so torque control is "real"
        p.setJointMotorControlArray(self.robot, list(range(N_JOINTS)), p.VELOCITY_CONTROL,
                                    forces=[0.0] * N_JOINTS, physicsClientId=self.cid)

        kp, ki, kd = design_gains(1.0, wn, zeta)
        if not use_integral:
            ki = 0.0
        self.gains = (kp, ki, kd)
        self.pids = [PID(kp, ki, kd, out_limit=ACCEL_LIMIT, i_zone=i_zone) for _ in range(N_JOINTS)]
        self.q_des = HOME_Q.copy()
        self.qd_des = np.zeros(N_JOINTS)
        self.qdd_des = np.zeros(N_JOINTS)

        self.t = 0.0
        self.estop = False
        self._estop_latched = False
        self.held: Block | None = None
        self.payload_compensation = True
        self.last_released: str | None = None
        self._payload_mass = 0.0
        self._payload_local = [0.0, 0.0, 0.0]
        self._grip_cid: int | None = None
        self.blocks: list[Block] = []
        self.on_step: list[Callable[["ArmCell"], None]] = []
        self.log = Telemetry()
        self.logging = False

        self._draw_drop_zones()

    # ------------------------------------------------------------ scene
    def _draw_drop_zones(self):
        for name, (x, y) in DROP_ZONES.items():
            r, g, b, _ = COLORS[name]
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.001],
                                      rgbaColor=[0.5 + r / 2, 0.5 + g / 2, 0.5 + b / 2, 1],
                                      physicsClientId=self.cid)
            p.createMultiBody(0, -1, vis, [x, y, 0.001], physicsClientId=self.cid)

    def spawn_blocks(self, colors=("red", "green", "blue")) -> list[Block]:
        """Drop blocks at random, non-overlapping spots in the pick area."""
        placed: list[tuple[float, float]] = []
        for c in colors:
            for _ in range(100):
                x = self.rng.uniform(0.45, 0.65)
                y = self.rng.uniform(-0.05, 0.30)
                if all(math.hypot(x - a, y - b) > 0.10 for a, b in placed):
                    break
            placed.append((x, y))
            yaw = self.rng.uniform(-math.pi, math.pi)
            body = p.loadURDF("cube_small.urdf", [x, y, BLOCK_SIZE / 2 + 0.001],
                              p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=self.cid)
            p.changeVisualShape(body, -1, rgbaColor=COLORS[c], physicsClientId=self.cid)
            self.blocks.append(Block(body, c))
        self.settle(0.3)
        return self.blocks

    def block_position(self, block: Block) -> np.ndarray:
        pos, _ = p.getBasePositionAndOrientation(block.body, physicsClientId=self.cid)
        return np.array(pos)

    # ------------------------------------------------------------ state
    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        st = p.getJointStates(self.robot, list(range(N_JOINTS)), physicsClientId=self.cid)
        return np.array([s[0] for s in st]), np.array([s[1] for s in st])

    def ee_position(self) -> np.ndarray:
        """Tool-tip position (flange + suction cup offset)."""
        ls = p.getLinkState(self.robot, EE_LINK, computeForwardKinematics=True,
                            physicsClientId=self.cid)
        pos, orn = np.array(ls[4]), ls[5]
        z_axis = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)[:, 2]
        return pos + TOOL_OFFSET * z_axis

    # ------------------------------------------------------------ control
    def _computed_torque(self, q, qd, qdd_cmd) -> np.ndarray:
        tau = p.calculateInverseDynamics(self.robot, q.tolist(), qd.tolist(),
                                         qdd_cmd.tolist(), physicsClientId=self.cid)
        return np.array(tau)

    def _payload_torque(self) -> np.ndarray:
        """Gravity torque of the held part: tau = J_cᵀ · (0, 0, m·g).

        The robot model in the inverse dynamics doesn't know about the part, so
        we add it from the part's mass and centre of mass -- the same idea as
        entering LOAD_DATA on a KUKA controller or the payload on a UR.
        """
        if self.held is None or not self.payload_compensation:
            return np.zeros(N_JOINTS)
        J = self.jacobian(self._payload_local)
        return J[:3].T @ np.array([0.0, 0.0, self._payload_mass * 9.81])

    def step(self):
        """One 240 Hz control cycle: read encoders, compute torque, step physics."""
        q, qd = self.joint_state()
        if self.estop and not self._estop_latched:
            # Rising edge of the e-stop: latch the hold position ONCE. (Re-copying the
            # measured position every cycle would leave the arm with zero stiffness:
            # any push would move it and the setpoint would just follow.)
            self.q_des, self.qd_des, self.qdd_des = q.copy(), np.zeros(N_JOINTS), np.zeros(N_JOINTS)
            for pid in self.pids:
                pid.reset()
        self._estop_latched = self.estop
        v = np.array([self.pids[j].update(self.q_des[j], q[j], DT,
                                          meas_rate=qd[j] - self.qd_des[j])
                      for j in range(N_JOINTS)])
        tau = self._computed_torque(q, qd, self.qdd_des + v)
        tau += self._payload_torque()
        tau = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        p.setJointMotorControlArray(self.robot, list(range(N_JOINTS)), p.TORQUE_CONTROL,
                                    forces=tau.tolist(), physicsClientId=self.cid)
        p.stepSimulation(physicsClientId=self.cid)
        self.t += DT
        if self.logging:
            self.log.append(self.t, q, self.q_des, tau)
        for cb in self.on_step:
            cb(self)
        if self.speed:
            # pace against the wall clock (sleep only if we are ahead)
            if self._wall0 is None:
                self._wall0 = time.perf_counter() - self.t / self.speed
            ahead = self._wall0 + self.t / self.speed - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.05:
                # overrun (e.g. a slow camera frame): don't "catch up" by running
                # faster than real time -- re-anchor the clock, like a real-time
                # controller that skips a deadline.
                self._wall0 = time.perf_counter() - self.t / self.speed

    def settle(self, seconds: float):
        for _ in range(int(seconds / DT)):
            self.step()

    # ------------------------------------------------------------ motion
    def move_joints(self, q_goal, max_vel: float = 2.0, tol: float = 2e-3,
                    timeout: float = 1.0):
        """Quintic joint-space move, then wait until the arm is within ``tol`` rad."""
        q_goal = np.clip(np.asarray(q_goal, dtype=float), self.q_lo, self.q_hi)
        q_start = self.q_des.copy()
        T = duration_for(q_start, q_goal, max_vel)
        t0 = self.t
        while self.t - t0 < T:
            if self.estop:
                raise EStopError("emergency stop during motion")
            self.q_des, self.qd_des, self.qdd_des = quintic(q_start, q_goal, T, self.t - t0)
            self.step()
        self.q_des, self.qd_des, self.qdd_des = q_goal, np.zeros(N_JOINTS), np.zeros(N_JOINTS)
        t1 = self.t
        while True:
            if self.estop:
                raise EStopError("emergency stop during motion")
            q, _ = self.joint_state()
            if np.max(np.abs(q - q_goal)) < tol:
                return
            if self.t - t1 > timeout:
                j = int(np.argmax(np.abs(q - q_goal)))
                raise MotionFault(f"joint {j + 1} tracking error {abs(q[j] - q_goal[j]):.4f} rad after settle")
            self.step()

    def fk_tip(self, q) -> np.ndarray:
        """Tool-tip position for joint vector q (state is restored afterwards)."""
        sid = p.saveState(physicsClientId=self.cid)
        for j in range(N_JOINTS):
            p.resetJointState(self.robot, j, float(q[j]), 0.0, physicsClientId=self.cid)
        tip = self.ee_position()
        p.restoreState(sid, physicsClientId=self.cid)
        p.removeState(sid, physicsClientId=self.cid)
        return tip

    def _com_local(self, world_point) -> list[float]:
        """Express a world point in the EE link's centre-of-mass frame
        (the frame PyBullet's calculateJacobian expects)."""
        ls = p.getLinkState(self.robot, EE_LINK, computeForwardKinematics=True,
                            physicsClientId=self.cid)
        inv_pos, inv_orn = p.invertTransform(ls[0], ls[1])
        local, _ = p.multiplyTransforms(inv_pos, inv_orn, list(world_point), [0, 0, 0, 1])
        return list(local)

    def jacobian(self, local_point) -> np.ndarray:
        """6x7 geometric Jacobian [J_linear; J_angular] at a point fixed to the EE link."""
        q, _ = self.joint_state()
        zeros = [0.0] * N_JOINTS
        jl, ja = p.calculateJacobian(self.robot, EE_LINK, local_point, q.tolist(), zeros, zeros,
                                     physicsClientId=self.cid)
        return np.vstack([np.array(jl), np.array(ja)])

    def ik(self, xyz, tol: float = 2e-4, iters: int = 50) -> np.ndarray:
        """Inverse kinematics for the tool tip, pointing straight down.

        1. PyBullet's solver gives a seed (null-space bias towards REST_POSE).
        2. We refine it ourselves with damped-least-squares (Levenberg-Marquardt)
           steps on the full 6-D pose error:   dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
        3. The result is verified with forward kinematics; unreachable targets
           raise MotionFault instead of sending the arm somewhere wrong.
        The live joint state is saved and restored, so this has no side effects.
        """
        target = np.asarray(xyz, dtype=float)
        flange = target + np.array([0, 0, TOOL_OFFSET])
        R_des = np.array(p.getMatrixFromQuaternion(DOWN)).reshape(3, 3)
        lam = 0.02
        sid = p.saveState(physicsClientId=self.cid)
        try:
            q, err = self._ik_from_current_seed(target, flange, R_des, lam, tol, iters)
            if err > 2e-3:
                # The current pose can be a poor starting point (e.g. after an
                # e-stop in an odd posture): retry from the rest pose.
                for j in range(N_JOINTS):
                    p.resetJointState(self.robot, j, REST_POSE[j], 0.0, physicsClientId=self.cid)
                q, err = self._ik_from_current_seed(target, flange, R_des, lam, tol, iters)
        finally:
            p.restoreState(sid, physicsClientId=self.cid)
            p.removeState(sid, physicsClientId=self.cid)
        if err > 2e-3:
            raise MotionFault(f"IK: target {np.round(target, 3)} unreachable (error {err*1000:.1f} mm)")
        return q

    def _ik_from_current_seed(self, target, flange, R_des, lam, tol, iters):
        if True:
            q = np.array(p.calculateInverseKinematics(
                self.robot, EE_LINK, flange.tolist(), DOWN,
                lowerLimits=self.q_lo.tolist(), upperLimits=self.q_hi.tolist(),
                jointRanges=(self.q_hi - self.q_lo).tolist(), restPoses=REST_POSE,
                maxNumIterations=200, residualThreshold=1e-6,
                physicsClientId=self.cid)[:N_JOINTS])
            for _ in range(iters):
                for j in range(N_JOINTS):
                    p.resetJointState(self.robot, j, float(q[j]), 0.0, physicsClientId=self.cid)
                tip = self.ee_position()
                ls = p.getLinkState(self.robot, EE_LINK, computeForwardKinematics=True,
                                    physicsClientId=self.cid)
                R = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)
                e_pos = target - tip
                # orientation error (small-angle): 0.5 * sum(r_i x r_des_i)
                e_rot = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
                if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 1e-3:
                    break
                J = self.jacobian(self._com_local(tip))
                e = np.concatenate([e_pos, e_rot])
                dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
                q = np.clip(q + dq, self.q_lo, self.q_hi)
            return q, float(np.linalg.norm(e_pos))

    def move_to(self, xyz, max_vel: float = 2.0):
        self.move_joints(self.ik(xyz), max_vel=max_vel)

    def home(self):
        self.move_joints(HOME_Q)

    # ------------------------------------------------------------ gripper
    def grip(self) -> bool:
        """Vacuum gripper: attach the nearest block if the cup is touching it."""
        tip = self.ee_position()
        best, best_d = None, 0.02
        for b in self.blocks:
            top = self.block_position(b) + np.array([0, 0, BLOCK_SIZE / 2])
            d = float(np.linalg.norm(top - tip))
            if d < best_d:
                best, best_d = b, d
        if best is None:
            return False
        # constraint frames are expressed in the link's centre-of-mass frame (ls[0], ls[1])
        ls = p.getLinkState(self.robot, EE_LINK, computeForwardKinematics=True,
                            physicsClientId=self.cid)
        inv_pos, inv_orn = p.invertTransform(ls[0], ls[1])
        bpos, born = p.getBasePositionAndOrientation(best.body, physicsClientId=self.cid)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, bpos, born)
        self._grip_cid = p.createConstraint(self.robot, EE_LINK, best.body, -1, p.JOINT_FIXED,
                                            [0, 0, 0], rel_pos, [0, 0, 0], rel_orn, [0, 0, 0, 1],
                                            physicsClientId=self.cid)
        p.changeConstraint(self._grip_cid, maxForce=200, physicsClientId=self.cid)
        self.held = best
        self._payload_mass = p.getDynamicsInfo(best.body, -1, physicsClientId=self.cid)[0]
        self._payload_local = self._com_local(bpos)
        return True

    def release(self):
        if self._grip_cid is not None:
            p.removeConstraint(self._grip_cid, physicsClientId=self.cid)
        if self.held is not None:
            self.last_released = self.held.color   # lets a resumed job know the part is down
        self._grip_cid, self.held = None, None

    # ------------------------------------------------------------ tasks
    def pick(self, xyz_top) -> None:
        """xyz_top: centre of the block's top face."""
        x, y, z = xyz_top
        self.move_to([x, y, z + HOVER])
        self.move_to([x, y, z + 0.002], max_vel=0.5)
        if not self.grip():
            raise MotionFault("vacuum: no part detected at pick position")
        self.move_to([x, y, z + HOVER], max_vel=1.0)

    def place(self, xy, z_floor: float = 0.0) -> None:
        x, y = xy
        z_top = z_floor + BLOCK_SIZE
        self.move_to([x, y, z_top + HOVER])
        self.move_to([x, y, z_top + 0.004], max_vel=0.5)
        self.release()
        self.move_to([x, y, z_top + HOVER], max_vel=1.0)

    def disconnect(self):
        p.disconnect(self.cid)
