import math

import numpy as np
import pytest

from armcell.kinematics import PlanarArm2R, UnreachableError

ARM = PlanarArm2R(0.4, 0.3)


@pytest.mark.parametrize("elbow_up", [True, False])
def test_ik_fk_round_trip(elbow_up):
    rng = np.random.default_rng(0)
    for _ in range(500):
        r = rng.uniform(ARM.r_min + 1e-3, ARM.r_max - 1e-3)
        th = rng.uniform(-math.pi, math.pi)
        x, y = r * math.cos(th), r * math.sin(th)
        q = ARM.ik(x, y, elbow_up=elbow_up)
        assert np.allclose(ARM.fk(*q), (x, y), atol=1e-12)


def test_two_branches_differ_but_reach_same_point():
    up, down = ARM.ik(0.5, 0.2, True), ARM.ik(0.5, 0.2, False)
    assert up[1] < 0 < down[1]
    assert np.allclose(ARM.fk(*up), ARM.fk(*down))


def test_unreachable_raises():
    with pytest.raises(UnreachableError):
        ARM.ik(0.8, 0.0)
    with pytest.raises(UnreachableError):
        ARM.ik(0.05, 0.0)


def test_jacobian_matches_finite_difference():
    q = np.array([0.3, -0.9])
    eps = 1e-6
    num = np.zeros((2, 2))
    for i in range(2):
        dq = np.zeros(2)
        dq[i] = eps
        num[:, i] = (np.array(ARM.fk(*(q + dq))) - np.array(ARM.fk(*(q - dq)))) / (2 * eps)
    assert np.allclose(ARM.jacobian(*q), num, atol=1e-8)


def test_singularity_when_arm_straight():
    assert ARM.manipulability(0.7, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert ARM.manipulability(0.7, math.pi / 2) == pytest.approx(0.4 * 0.3)
