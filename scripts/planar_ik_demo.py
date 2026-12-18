#!/usr/bin/env python3
"""Hand-derived 2-link IK: trace a square in the workspace and plot the arm.

Saves docs/planar_ik.png:
  left  - arm poses (elbow-up) tracing a square, workspace annulus, FK check
  right - joint angles along the path and manipulability |det J|
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from armcell.kinematics import PlanarArm2R  # noqa: E402

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def square(cx, cy, half, n_per_side=40):
    c = np.array([[cx - half, cy - half], [cx + half, cy - half],
                  [cx + half, cy + half], [cx - half, cy + half], [cx - half, cy - half]])
    pts = [np.linspace(c[i], c[i + 1], n_per_side, endpoint=False) for i in range(4)]
    return np.vstack(pts + [c[-1:]])


def main():
    arm = PlanarArm2R(0.40, 0.30)
    path = square(0.38, 0.22, 0.12)
    q = np.array([arm.ik(x, y, elbow_up=True) for x, y in path])
    fk = np.array([arm.fk(*qi) for qi in q])
    err = np.linalg.norm(fk - path, axis=1).max()
    manip = np.array([arm.manipulability(*qi) for qi in q])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    th = np.linspace(0, 2 * np.pi, 300)
    ax.fill(arm.r_max * np.cos(th), arm.r_max * np.sin(th), color="0.93", zorder=0)
    ax.fill(arm.r_min * np.cos(th), arm.r_min * np.sin(th), color="white", zorder=0)
    ax.plot(path[:, 0], path[:, 1], "k--", lw=1, label="target path")
    for i in range(0, len(q), 16):
        ex, ey = arm.elbow(q[i, 0])
        wx, wy = fk[i]
        ax.plot([0, ex, wx], [0, ey, wy], "-o", color="tab:blue", alpha=0.55, lw=2, ms=4)
    # show the other IK branch once
    qd = arm.ik(*path[0], elbow_up=False)
    ex, ey = arm.elbow(qd[0])
    ax.plot([0, ex, path[0, 0]], [0, ey, path[0, 1]], "-o", color="tab:orange", lw=2, ms=4,
            label="elbow-down solution (same target)")
    ax.plot(fk[:, 0], fk[:, 1], color="tab:red", lw=1.2, label=f"FK of IK solution (max err {err:.1e} m)")
    ax.set_aspect("equal")
    ax.set_xlim(-0.25, 0.75)
    ax.set_ylim(-0.3, 0.6)
    ax.set_title("2R arm, l1 = 0.40 m, l2 = 0.30 m — analytic IK (law of cosines)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)

    s = np.arange(len(q))
    ax2.plot(s, np.degrees(q[:, 0]), label="q1 (shoulder)")
    ax2.plot(s, np.degrees(q[:, 1]), label="q2 (elbow)")
    ax2.set_xlabel("path sample")
    ax2.set_ylabel("joint angle [deg]")
    ax3 = ax2.twinx()
    ax3.plot(s, manip, color="tab:green", ls=":", lw=2, label="manipulability |det J|")
    ax3.set_ylabel("|det J|  [m²]")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    ax2.set_title("Joint angles along the path")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(DOCS, exist_ok=True)
    fig.savefig(os.path.join(DOCS, "planar_ik.png"), dpi=130)
    print(f"max FK(IK(x)) - x error: {err:.2e} m")


if __name__ == "__main__":
    main()
