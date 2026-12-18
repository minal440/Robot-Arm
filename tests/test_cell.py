"""Integration tests: vision accuracy, full pick-and-place, e-stop and watchdog behaviour."""
import numpy as np
import pytest

from armcell.cell import Cmd, Reg, RobotCell, State
from armcell.modbus import RegisterBank
from armcell.sim import CLEAR_Q, DROP_ZONES, ArmCell
from armcell.vision import OverheadCamera, detect_blocks


@pytest.fixture
def cell():
    arm = ArmCell(seed=3)
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)
    bank = RegisterBank()
    c = RobotCell(arm, bank, watchdog=False)
    yield c
    arm.disconnect()


def issue(cell, cmd, arg=0):
    seq = cell.bank.get(Reg.CMD_SEQ) + 1
    cell.bank.write(Reg.CMD, [int(cmd), arg, seq])
    cell.poll()
    return seq


def test_vision_locates_blocks_within_3mm():
    arm = ArmCell(seed=5)
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)
    dets = detect_blocks(OverheadCamera(arm.cid))
    assert sorted(d.color for d in dets) == ["blue", "green", "red"]
    for d in dets:
        b = next(b for b in arm.blocks if b.color == d.color)
        truth = arm.block_position(b) + [0, 0, 0.025]
        assert np.linalg.norm(d.xyz_top - truth) < 3e-3
    arm.disconnect()


def test_ik_hits_target_and_rejects_unreachable():
    arm = ArmCell()
    target = np.array([0.5, 0.2, 0.15])
    assert np.linalg.norm(arm.fk_tip(arm.ik(target)) - target) < 5e-4
    with pytest.raises(Exception, match="unreachable"):
        arm.ik([2.0, 0.0, 0.1])
    arm.disconnect()


def test_full_recipe_places_all_parts(cell):
    for color, cid in [("red", 1), ("green", 2), ("blue", 3)]:
        issue(cell, Cmd.PICK_AND_PLACE, cid)
        assert cell.state == State.DONE, cell.events
    cell.poll()                                                  # one idle cycle publishes status
    assert cell.bank.get(Reg.PARTS_DONE) == 3
    for b in cell.arm.blocks:
        err = np.linalg.norm(cell.arm.block_position(b)[:2] - DROP_ZONES[b.color])
        assert err < 5e-3, (b.color, err)


def test_estop_mid_job_then_reset_and_resume(cell):
    arm = cell.arm
    triggered = {"done": False}

    def press_estop(a):
        if not triggered["done"] and a.held is not None:        # part in the gripper
            cell.bank.set(Reg.ESTOP, 1)
            triggered["done"] = True
    arm.on_step.insert(0, press_estop)

    issue(cell, Cmd.PICK_AND_PLACE, 1)
    assert cell.state == State.ESTOP
    q_stop = arm.joint_state()[0]
    arm.settle(0.5)                                              # arm must hold still
    assert np.abs(arm.joint_state()[0] - q_stop).max() < 2e-3

    issue(cell, Cmd.PICK_AND_PLACE, 1)                           # ignored while stopped
    assert cell.state == State.ESTOP
    issue(cell, Cmd.RESET_FAULT)                                 # can't reset: still pressed
    assert cell.state == State.ESTOP

    cell.bank.set(Reg.ESTOP, 0)
    issue(cell, Cmd.RESET_FAULT)
    assert cell.state == State.IDLE
    issue(cell, Cmd.PICK_AND_PLACE, 1)                           # resumes: places the held part
    assert cell.state == State.DONE
    red = next(b for b in arm.blocks if b.color == "red")
    assert np.linalg.norm(arm.block_position(red)[:2] - DROP_ZONES["red"]) < 5e-3


def test_plc_watchdog_faults_robot(cell):
    cell.watchdog = True
    cell.bank.set(Reg.PLC_HEARTBEAT, 1)
    cell.poll()
    cell.bank.set(Reg.PLC_HEARTBEAT, 2)                          # PLC is alive...
    for _ in range(int(1.3 / (1 / 240))):                        # ...then goes silent
        cell.poll()
    assert cell.state == State.FAULT
    assert cell.bank.get(Reg.FAULT_CODE) == 4


def test_unknown_colour_faults(cell):
    issue(cell, Cmd.PICK_AND_PLACE, 9)
    assert cell.state == State.FAULT


@pytest.mark.parametrize("delay", [0.3, 1.0, 1.7, 2.4, 3.1, 3.8, 4.5, 5.2, 5.9, 6.3, 6.6, 7.0])
def test_estop_at_any_point_of_the_job_holds_and_recovers(delay):
    """Regression: e-stop at every phase (approach, grip, transfer, release, return).

    Bug 1: the hold setpoint was re-copied from the measured position every cycle,
           so the stopped arm had no stiffness and could sag (2.35 rad on one PC).
    Bug 2: an e-stop just after the release made the resumed job look for a part
           that was already sorted and fault.
    """
    arm = ArmCell(seed=3)
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)
    cell = RobotCell(arm, RegisterBank(), watchdog=False)
    t_on = arm.t + delay
    fired = []

    def press(a):
        if not fired and a.t >= t_on:
            cell.bank.set(Reg.ESTOP, 1)
            fired.append(True)
    arm.on_step.insert(0, press)

    issue(cell, Cmd.PICK_AND_PLACE, 1)
    assert cell.state == State.ESTOP
    q_stop = arm.joint_state()[0]
    arm.settle(1.5)
    assert np.abs(arm.joint_state()[0] - q_stop).max() < 1e-3      # stiff hold, no sag

    cell.bank.set(Reg.ESTOP, 0)
    issue(cell, Cmd.RESET_FAULT)
    issue(cell, Cmd.PICK_AND_PLACE, 1)
    assert cell.state == State.DONE, cell.events[-3:]
    assert cell.parts_done == 1
    red = next(b for b in arm.blocks if b.color == "red")
    assert np.linalg.norm(arm.block_position(red)[:2] - DROP_ZONES["red"]) < 5e-3
    arm.disconnect()
