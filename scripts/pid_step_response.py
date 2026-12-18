#!/usr/bin/env python3
"""PID tuning experiments on the simulated KUKA iiwa.

Figure 1  docs/pid_step_response.png
    0.4 rad step on joint 2 (shoulder) while holding a 2 kg payload that the
    controller does NOT know about (payload compensation switched off):
      * PD                     -> no overshoot, but the payload causes steady-state sag
      * PID, no integral zone  -> sag removed, but the integrator winds up during
                                  the move and causes ~20 % overshoot
      * PID, ζ = 0.4           -> under-damped: faster rise, more overshoot
      * PID + integral zone    -> integrator only active within 0.02 rad of the
                                  target: no sag AND (almost) no overshoot (final)

Figure 2  docs/tracking_error.png
    Desired vs. actual joint angles and the tracking error during one full
    vision-guided pick-and-place with the final tuning.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pybullet as p  # noqa: E402

from armcell.pid import step_metrics  # noqa: E402
from armcell.sim import CLEAR_Q, DROP_ZONES, DT, ArmCell, Block  # noqa: E402
from armcell.vision import OverheadCamera, detect_blocks  # noqa: E402

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
JOINT = 1            # joint 2 (0-based index 1): carries the most gravity load
STEP = 0.4           # rad
PAYLOAD_KG = 2.0


def attach_unmodelled_payload(arm: ArmCell, mass: float):
    tip = arm.ee_position()
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.04] * 3, physicsClientId=arm.cid)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.04] * 3, rgbaColor=[0.3, 0.3, 0.3, 1],
                              physicsClientId=arm.cid)
    body = p.createMultiBody(mass, col, vis, (tip - [0, 0, 0.04]).tolist(), physicsClientId=arm.cid)
    arm.blocks.append(Block(body, "payload"))
    arm.grip()
    arm.payload_compensation = False          # the controller is blind to this mass


def run_step(label, wn, zeta, integral, i_zone=0.02):
    arm = ArmCell(wn=wn, zeta=zeta, use_integral=integral, i_zone=i_zone)
    arm.move_to([0.55, 0.0, 0.35])
    attach_unmodelled_payload(arm, PAYLOAD_KG)
    for pid in arm.pids:
        pid.reset()
    arm.settle(1.0)
    q0 = arm.joint_state()[0][JOINT]
    target = arm.q_des.copy()
    target[JOINT] = q0 + STEP
    arm.q_des = target                       # raw step (no trajectory) to expose the loop dynamics
    t, y = [], []
    for k in range(int(1.5 / DT)):
        arm.step()
        t.append(k * DT)
        y.append(arm.joint_state()[0][JOINT])
    arm.disconnect()
    t, y = np.array(t), np.array(y)
    m = step_metrics(t, y, q0, q0 + STEP)
    return label, t, y - q0, m


def step_figure():
    inf = float("inf")
    cases = [
        ("PD  (ωn=30, ζ=1.0)", 30, 1.0, False),
        ("PID, no integral zone", 30, 1.0, True, inf),
        ("PID (ωn=30, ζ=0.4)", 30, 0.4, True),
        ("PID + integral zone  ← final", 30, 1.0, True),
    ]
    results = [run_step(*c) for c in cases]

    fig, (ax, axz) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for label, t, y, m in results:
        ax.plot(t, y, lw=2, label=label)
        axz.plot(t, y, lw=2)
    for a in (ax, axz):
        a.axhline(STEP, color="k", ls="--", lw=1)
        a.grid(alpha=0.3)
        a.set_xlabel("time [s]")
    ax.axhspan(STEP * 0.98, STEP * 1.02, color="0.85", zorder=0, label="±2 % band")
    ax.set_ylabel("joint 2 displacement [rad]")
    ax.set_title(f"Joint-2 step response, {STEP} rad, unmodelled {PAYLOAD_KG:.0f} kg payload")
    ax.legend(loc="lower right", fontsize=9)
    axz.set_xlim(0.5, 1.5)
    axz.set_ylim(STEP * 0.97, STEP * 1.03)
    axz.set_title("zoom: steady state")
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "pid_step_response.png"), dpi=130)

    lines = ["| Controller | Overshoot | Rise time (10–90 %) | Settling time (±2 %) | Steady-state error |",
             "|---|---|---|---|---|"]
    for label, _, _, m in results:
        settle = "not settled" if np.isnan(m.settling_time_s) else f"{m.settling_time_s * 1000:.0f} ms"
        lines.append(f"| {label.replace('  ← final', ' **(final)**')} | {m.overshoot_pct:.1f} % | "
                     f"{m.rise_time_s * 1000:.0f} ms | {settle} | {m.steady_state_error * 1000:+.2f} mrad |")
    table = "\n".join(lines)
    with open(os.path.join(DOCS, "pid_metrics.md"), "w") as f:
        f.write(table + "\n")
    print(table)


def tracking_figure():
    arm = ArmCell(seed=3)
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)
    cam = OverheadCamera(arm.cid)
    det = [d for d in detect_blocks(cam, ("red",))][0]
    arm.logging = True
    t0 = arm.t
    arm.pick(det.xyz_top)
    arm.place(DROP_ZONES["red"])
    arm.move_joints(CLEAR_Q)
    arm.logging = False
    t = np.array(arm.log.t) - t0
    q = np.array(arm.log.q)
    qd = np.array(arm.log.q_des)
    arm.disconnect()

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for j in range(7):
        line, = a1.plot(t, qd[:, j], lw=2.2, alpha=0.35)
        a1.plot(t, q[:, j], lw=1, color=line.get_color(), label=f"J{j + 1}")
        a2.plot(t, (qd[:, j] - q[:, j]) * 1000, lw=1, color=line.get_color())
    a1.set_ylabel("joint angle [rad]")
    a1.set_title("Pick-and-place: desired (thick, faded) vs actual (thin) joint angles")
    a1.legend(ncol=7, fontsize=8, loc="upper right")
    a2.set_ylabel("tracking error [mrad]")
    a2.set_xlabel("time [s]")
    peak = np.abs(qd - q).max() * 1000
    a2.set_title(f"Tracking error (peak {peak:.1f} mrad across all joints)")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "tracking_error.png"), dpi=130)
    print(f"tracking: peak error {peak:.2f} mrad")


if __name__ == "__main__":
    os.makedirs(DOCS, exist_ok=True)
    step_figure()
    tracking_figure()
