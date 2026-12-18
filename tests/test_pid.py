import numpy as np
import pytest

from armcell.pid import PID, design_gains, step_metrics
from armcell.trajectory import duration_for, quintic


def simulate(pid, inertia=1.0, disturbance=0.0, t_end=2.0, dt=1e-3, step=1.0):
    q = qd = 0.0
    t, y = [], []
    for k in range(int(t_end / dt)):
        u = pid.update(step, q, dt, meas_rate=qd)
        qdd = (u - disturbance) / inertia
        qd += qdd * dt
        q += qd * dt
        t.append(k * dt)
        y.append(q)
    return np.array(t), np.array(y)


def test_design_gains_formula():
    kp, ki, kd = design_gains(2.0, 10.0, 0.7)
    assert kp == pytest.approx(200.0)
    assert kd == pytest.approx(28.0)
    assert ki == pytest.approx(200.0 * 10.0 / 8)


def test_critically_damped_pd_has_no_overshoot():
    kp, _, kd = design_gains(1.0, 20.0, 1.0)
    t, y = simulate(PID(kp, 0.0, kd))
    m = step_metrics(t, y, 0.0, 1.0)
    assert m.overshoot_pct < 0.5
    assert abs(m.steady_state_error) < 1e-3


def test_integral_removes_constant_disturbance():
    kp, ki, kd = design_gains(1.0, 20.0, 1.0)
    _, y_pd = simulate(PID(kp, 0.0, kd), disturbance=40.0, t_end=3)
    _, y_pid = simulate(PID(kp, ki, kd, i_zone=0.2), disturbance=40.0, t_end=3)
    assert abs(1.0 - y_pd[-1]) > 0.05            # PD sags: e = d / kp = 0.1
    assert abs(1.0 - y_pid[-1]) < 1e-3


def test_integral_zone_reduces_overshoot():
    kp, ki, kd = design_gains(1.0, 20.0, 1.0)
    t, y_free = simulate(PID(kp, ki, kd), disturbance=40.0, t_end=3)
    _, y_zone = simulate(PID(kp, ki, kd, i_zone=0.05), disturbance=40.0, t_end=3)
    assert step_metrics(t, y_zone, 0, 1).overshoot_pct < step_metrics(t, y_free, 0, 1).overshoot_pct


def test_output_saturates_and_anti_windup_limits_overshoot():
    pid_aw = PID(100.0, 200.0, 20.0, out_limit=5.0)
    t, y = simulate(pid_aw, t_end=6)
    assert y[-1] == pytest.approx(1.0, abs=1e-2)
    assert step_metrics(t, y, 0, 1).overshoot_pct < 30


def test_quintic_boundary_conditions():
    q0, q1, T = np.array([0.0, 1.0]), np.array([1.0, -1.0]), 2.0
    for t, exp in [(0.0, q0), (T, q1)]:
        q, v, a = quintic(q0, q1, T, t)
        assert np.allclose(q, exp) and np.allclose(v, 0) and np.allclose(a, 0)
    _, v_mid, _ = quintic(q0, q1, T, T / 2)
    assert np.allclose(np.abs(v_mid), 1.875 * np.abs(q1 - q0) / T)


def test_duration_respects_velocity_limit():
    q0, q1 = np.zeros(3), np.array([0.5, -2.0, 1.0])
    T = duration_for(q0, q1, max_joint_vel=1.0)
    peak = max(np.abs(quintic(q0, q1, T, t)[1]).max() for t in np.linspace(0, T, 201))
    assert peak <= 1.0 + 1e-9
