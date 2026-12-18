"""Analytic kinematics for a planar 2-link (RR) arm.

Derived by hand (law of cosines) so the maths is visible, not hidden inside a
library call. The 7-DOF KUKA iiwa in the simulator uses numerical IK; this
module is the "first principles" part of the project and is fully unit-tested.

Conventions
-----------
q1  : shoulder angle, measured from the +x axis
q2  : elbow angle, measured relative to link 1
l1, l2 : link lengths
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class UnreachableError(ValueError):
    """Raised when a target lies outside the arm's workspace."""


@dataclass(frozen=True)
class PlanarArm2R:
    l1: float = 0.40
    l2: float = 0.30

    # ------------------------------------------------------------------ FK
    def fk(self, q1: float, q2: float) -> tuple[float, float]:
        """Forward kinematics: joint angles -> end-effector (x, y)."""
        x = self.l1 * math.cos(q1) + self.l2 * math.cos(q1 + q2)
        y = self.l1 * math.sin(q1) + self.l2 * math.sin(q1 + q2)
        return x, y

    def elbow(self, q1: float) -> tuple[float, float]:
        """Position of the elbow joint (useful for plotting)."""
        return self.l1 * math.cos(q1), self.l1 * math.sin(q1)

    # ------------------------------------------------------------------ IK
    def ik(self, x: float, y: float, elbow_up: bool = True) -> tuple[float, float]:
        """Inverse kinematics: (x, y) -> joint angles (q1, q2).

        Law of cosines on the triangle (base, elbow, wrist):
            cos(q2) = (x^2 + y^2 - l1^2 - l2^2) / (2 l1 l2)
            q1      = atan2(y, x) - atan2(l2 sin q2, l1 + l2 cos q2)

        Two solutions exist inside the workspace (elbow up / elbow down);
        ``elbow_up`` selects the one with negative q2.
        """
        r2 = x * x + y * y
        c2 = (r2 - self.l1**2 - self.l2**2) / (2.0 * self.l1 * self.l2)
        if c2 > 1.0 + 1e-9 or c2 < -1.0 - 1e-9:
            raise UnreachableError(
                f"target ({x:.3f}, {y:.3f}) outside workspace "
                f"[{self.r_min:.3f}, {self.r_max:.3f}] m"
            )
        c2 = min(1.0, max(-1.0, c2))          # clamp numerical noise
        s2 = math.sqrt(1.0 - c2 * c2)
        if elbow_up:
            s2 = -s2
        q2 = math.atan2(s2, c2)
        q1 = math.atan2(y, x) - math.atan2(self.l2 * s2, self.l1 + self.l2 * c2)
        return q1, q2

    # ------------------------------------------------------------ Jacobian
    def jacobian(self, q1: float, q2: float) -> np.ndarray:
        """2x2 geometric Jacobian d(x, y)/d(q1, q2)."""
        s1, c1 = math.sin(q1), math.cos(q1)
        s12, c12 = math.sin(q1 + q2), math.cos(q1 + q2)
        return np.array(
            [
                [-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                [self.l1 * c1 + self.l2 * c12, self.l2 * c12],
            ]
        )

    def manipulability(self, q1: float, q2: float) -> float:
        """Yoshikawa manipulability |det J| = l1 l2 |sin q2|; 0 at singularity."""
        return abs(float(np.linalg.det(self.jacobian(q1, q2))))

    # ----------------------------------------------------------- workspace
    @property
    def r_max(self) -> float:
        return self.l1 + self.l2

    @property
    def r_min(self) -> float:
        return abs(self.l1 - self.l2)

    def reachable(self, x: float, y: float) -> bool:
        r = math.hypot(x, y)
        return self.r_min - 1e-9 <= r <= self.r_max + 1e-9
