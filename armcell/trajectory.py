"""Joint-space trajectory generation.

A quintic (5th-order) polynomial gives zero velocity AND zero acceleration at
both ends, so the arm starts and stops without jerk spikes — the same reason
industrial controllers use S-curve profiles instead of hard steps.
"""
from __future__ import annotations

import numpy as np


def quintic(q0: np.ndarray, q1: np.ndarray, duration: float, t: float):
    """Position, velocity and acceleration at time ``t`` along a quintic.

    Returns (q, qd, qdd) as arrays with the same shape as ``q0``.
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if duration <= 0:
        return q1.copy(), np.zeros_like(q1), np.zeros_like(q1)
    s = np.clip(t / duration, 0.0, 1.0)
    # s(τ) = 10τ³ − 15τ⁴ + 6τ⁵ and its derivatives
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration
    acc = (60 * s - 180 * s**2 + 120 * s**3) / duration**2
    dq = q1 - q0
    return q0 + dq * pos, dq * vel, dq * acc


def duration_for(q0: np.ndarray, q1: np.ndarray, max_joint_vel: float,
                 min_duration: float = 0.4) -> float:
    """Pick a move time so no joint exceeds ``max_joint_vel`` (rad/s).

    Peak velocity of the quintic is 1.875 * |dq| / T.
    """
    dq = np.max(np.abs(np.asarray(q1) - np.asarray(q0)))
    return max(min_duration, 1.875 * dq / max_joint_vel)
