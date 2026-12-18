"""Discrete PID controller and step-response metrics.

Features you would expect in a real servo drive:
  * derivative on measurement (no "derivative kick" on setpoint steps)
  * first-order low-pass filter on the derivative term
  * output saturation (actuator torque limit)
  * anti-windup by conditional integration (integrator frozen while the
    output is saturated in the same direction as the error)
  * integral zone: the integrator only runs when |error| < i_zone, so a large
    move doesn't wind it up (it is there to remove small steady-state error,
    e.g. from an unknown payload, not to help with the move itself)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    out_limit: float = float("inf")
    d_filter_tau: float = 0.0          # seconds; 0 = no filtering
    i_zone: float = float("inf")       # integrate only when |error| < i_zone

    _integral: float = field(default=0.0, init=False)
    _prev_meas: float | None = field(default=None, init=False)
    _d_state: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_meas = None
        self._d_state = 0.0

    def update(self, setpoint: float, measurement: float, dt: float,
               meas_rate: float | None = None) -> float:
        """Return the controller output for one time step.

        If ``meas_rate`` (e.g. joint velocity from an encoder) is given it is
        used directly for the D term instead of differentiating the position.
        """
        error = setpoint - measurement

        # --- derivative on measurement -----------------------------------
        if meas_rate is not None:
            d_raw = -meas_rate
        elif self._prev_meas is None:
            d_raw = 0.0
        else:
            d_raw = -(measurement - self._prev_meas) / dt
        self._prev_meas = measurement
        if self.d_filter_tau > 0.0:
            alpha = dt / (self.d_filter_tau + dt)
            self._d_state += alpha * (d_raw - self._d_state)
        else:
            self._d_state = d_raw

        # --- tentative output --------------------------------------------
        p_term = self.kp * error
        d_term = self.kd * self._d_state
        u_unsat = p_term + self.ki * self._integral + d_term
        u = float(np.clip(u_unsat, -self.out_limit, self.out_limit))

        # --- anti-windup: only integrate if it doesn't push further into
        #     saturation ---------------------------------------------------
        saturated = u != u_unsat
        pushing_into_limit = saturated and np.sign(error) == np.sign(u_unsat)
        if abs(error) < self.i_zone and not pushing_into_limit:
            self._integral += error * dt
        return u


def design_gains(inertia: float, wn: float, zeta: float = 1.0,
                 integral_ratio: float = 0.125) -> tuple[float, float, float]:
    """PID gains for a joint modelled as a pure inertia J (q'' = tau / J).

    Closing the loop with PD gives  J q'' + kd q' + kp q = 0, i.e.
        kp = J * wn^2,   kd = 2 * zeta * J * wn
    The integral gain is placed a decade-ish below the bandwidth so it only
    removes steady-state error (gravity/payload mismatch) without adding much
    overshoot:  ki = kp * wn * integral_ratio.
    Returns (kp, ki, kd).
    """
    kp = inertia * wn**2
    kd = 2.0 * zeta * inertia * wn
    ki = kp * wn * integral_ratio
    return kp, ki, kd


# ---------------------------------------------------------------------------
# Step-response metrics
# ---------------------------------------------------------------------------
@dataclass
class StepMetrics:
    overshoot_pct: float
    rise_time_s: float          # 10 % -> 90 %
    settling_time_s: float      # last entry into +/- band
    steady_state_error: float

    def as_row(self) -> str:
        return (f"overshoot {self.overshoot_pct:5.1f} %  |  rise {self.rise_time_s:5.3f} s  |  "
                f"settle {self.settling_time_s:5.3f} s  |  ss-error {self.steady_state_error:+.4f}")


def step_metrics(t: np.ndarray, y: np.ndarray, y0: float, y_final_ref: float,
                 band: float = 0.02) -> StepMetrics:
    """Classic step-response metrics against the *reference* final value."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    span = y_final_ref - y0
    if span == 0:
        raise ValueError("step of zero size")
    norm = (y - y0) / span                     # 0 -> 1 for a perfect step

    overshoot = max(0.0, (norm.max() - 1.0) * 100.0)

    def first_cross(level: float) -> float:
        idx = np.argmax(norm >= level)
        return float(t[idx]) if norm[idx] >= level else float("nan")

    rise = first_cross(0.9) - first_cross(0.1)

    outside = np.abs(norm - 1.0) > band
    if not outside.any():
        settle = float(t[0])
    elif outside[-1]:
        settle = float("nan")                  # never settled
    else:
        settle = float(t[np.where(outside)[0][-1] + 1])

    tail = y[int(len(y) * 0.9):]
    sse = float(y_final_ref - tail.mean())
    return StepMetrics(overshoot, rise, settle - float(t[0]), sse)
