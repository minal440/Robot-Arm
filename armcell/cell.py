"""Robot-cell controller: the robot side of the PLC <-> robot interface.

The PLC (scripts/plc.py, or a real PLC / OpenPLC acting as Modbus master)
writes command registers; the robot executes the job and reports status.
This is the same handshake pattern used between line PLCs and industrial
robot controllers over PROFINET / EtherNet/IP, just carried on Modbus TCP.

Register map (holding registers, 0-based)
-----------------------------------------
PLC -> robot
   0  CMD            1 = PICK_AND_PLACE, 2 = HOME, 3 = RESET_FAULT
   1  CMD_ARG        colour for PICK: 1 red, 2 green, 3 blue
   2  CMD_SEQ        PLC increments to issue a new command (edge = new job)
   3  ESTOP          1 = emergency stop active (hold position, abort job)
   4  PLC_HEARTBEAT  incremented by the PLC every scan
robot -> PLC
  10  STATE          0 IDLE, 1 BUSY, 2 DONE, 3 FAULT, 4 ESTOP
  11  ACK_SEQ        CMD_SEQ of the last command accepted
  12  PARTS_DONE     total parts placed
  13  FAULT_CODE     see FAULTS
  14  TCP_X_MM       tool position, signed int16, mm
  15  TCP_Y_MM
  16  TCP_Z_MM
  17  LAST_CYCLE_MS  duration of the last pick-and-place
  18  ROBOT_HEARTBEAT
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np

from .modbus import RegisterBank, to_s16
from .sim import CLEAR_Q, COLOR_IDS, DROP_ZONES, ArmCell, EStopError, MotionFault
from .vision import OverheadCamera, detect_blocks


class Reg(IntEnum):
    CMD = 0
    CMD_ARG = 1
    CMD_SEQ = 2
    ESTOP = 3
    PLC_HEARTBEAT = 4
    STATE = 10
    ACK_SEQ = 11
    PARTS_DONE = 12
    FAULT_CODE = 13
    TCP_X_MM = 14
    TCP_Y_MM = 15
    TCP_Z_MM = 16
    LAST_CYCLE_MS = 17
    ROBOT_HEARTBEAT = 18


class Cmd(IntEnum):
    NONE = 0
    PICK_AND_PLACE = 1
    HOME = 2
    RESET_FAULT = 3


class State(IntEnum):
    IDLE = 0
    BUSY = 1
    DONE = 2
    FAULT = 3
    ESTOP = 4


FAULTS = {
    0: "none",
    1: "unknown command",
    2: "no part of requested colour found by vision",
    3: "motion fault (IK / tracking / vacuum)",
    4: "PLC heartbeat lost",
    9: "emergency stop",
}

ID_TO_COLOR = {v: k for k, v in COLOR_IDS.items()}
PLC_WATCHDOG_S = 1.0


class RobotCell:
    def __init__(self, arm: ArmCell, bank: RegisterBank, watchdog: bool = True):
        self.arm = arm
        self.bank = bank
        self.cam = OverheadCamera(arm.cid)
        self.watchdog = watchdog
        self.state = State.IDLE
        self.fault = 0
        self.parts_done = 0
        self._last_seq = 0
        self._hb = 0
        self._plc_hb = None
        self._plc_hb_t = 0.0
        self._watchdog_tripped = False
        self._plc_alive = False
        self._placed_pending: str | None = None
        self.status_text = "IDLE"
        self.vision_debug = None              # last annotated camera image (for the GIF inset)
        self.events: list[str] = []
        arm.on_step.append(self._on_step)

    # ---------------------------------------------------------- 240 Hz I/O
    def _on_step(self, arm: ArmCell):
        """Runs every control cycle, also in the middle of a motion."""
        estop = self.bank.get(Reg.ESTOP) == 1
        arm.estop = estop or self._watchdog_tripped
        if estop and self.state != State.ESTOP:
            self._set_state(State.ESTOP, fault=9)

        if self.watchdog:
            hb = self.bank.get(Reg.PLC_HEARTBEAT)
            if hb != self._plc_hb:
                if self._plc_hb is not None:
                    self._plc_alive = True            # arm the watchdog once the PLC is running
                self._plc_hb, self._plc_hb_t = hb, arm.t
            elif (self._plc_alive and arm.t - self._plc_hb_t > PLC_WATCHDOG_S
                  and self.state not in (State.FAULT, State.ESTOP)):
                self._watchdog_tripped = True         # stop moving until RESET
                arm.estop = True
                self._set_state(State.FAULT, fault=4)

        self._hb = (self._hb + 1) & 0xFFFF
        tcp = arm.ee_position() * 1000.0
        self.bank.write(Reg.STATE, [int(self.state), self._last_seq, self.parts_done, self.fault,
                                    int(round(tcp[0])), int(round(tcp[1])), int(round(tcp[2]))])
        self.bank.set(Reg.ROBOT_HEARTBEAT, self._hb)

    def _set_state(self, state: State, fault: int | None = None):
        if fault is not None:
            self.fault = fault
        if state != self.state:
            self.events.append(f"t={self.arm.t:6.2f}s  {self.state.name} -> {state.name}"
                               + (f"  ({FAULTS[self.fault]})" if state in (State.FAULT, State.ESTOP) else ""))
        self.state = state

    # ---------------------------------------------------------- jobs
    def _pick_and_place(self, color: str):
        arm = self.arm
        t0 = arm.t
        released_before_stop = arm.held is None and arm.last_released == color
        if self._placed_pending == color or released_before_stop:
            # Resumed after an e-stop that hit the end of the job: the part is already
            # on its mat, so only finish the job (don't look for it again).
            if released_before_stop and self._placed_pending != color:
                self.parts_done += 1
            arm.last_released = None
            self.status_text = "resume: return to clear pose"
            arm.move_joints(CLEAR_Q)
            self._placed_pending = None
            self.bank.set(Reg.LAST_CYCLE_MS, min(65535, int((arm.t - t0) * 1000)))
            self._set_state(State.DONE, fault=0)
            return
        self._placed_pending = None
        arm.last_released = None
        if arm.held is None:
            self.status_text = f"VISION: locate {color}"
            arm.move_joints(CLEAR_Q)
            dets, self.vision_debug = detect_blocks(self.cam, colors=(color,), return_debug=True)
            dets = [d for d in dets
                    if np.linalg.norm(d.xyz_top[:2] - np.array(DROP_ZONES[color])) > 0.1]
            if not dets:
                self._set_state(State.FAULT, fault=2)
                return
            target = dets[0].xyz_top
            self.status_text = f"PICK {color} @ ({target[0]:.3f}, {target[1]:.3f})"
            arm.pick(target)
        color = arm.held.color
        self.status_text = f"PLACE {color}"
        arm.place(DROP_ZONES[color])
        self.parts_done += 1
        self._placed_pending = color         # placed, but not yet back at the clear pose
        arm.last_released = None
        arm.move_joints(CLEAR_Q)
        self._placed_pending = None
        self.status_text = "waiting for PLC"
        self.bank.set(Reg.LAST_CYCLE_MS, min(65535, int((arm.t - t0) * 1000)))
        self._set_state(State.DONE, fault=0)

    def poll(self):
        """Check for a new command; run it to completion (blocking, sim keeps stepping)."""
        seq = self.bank.get(Reg.CMD_SEQ)
        if seq == self._last_seq:
            self.arm.step()                           # idle: hold position
            return
        cmd = self.bank.get(Reg.CMD)
        arg = self.bank.get(Reg.CMD_ARG)
        self._last_seq = seq

        if cmd == Cmd.RESET_FAULT:
            if self.bank.get(Reg.ESTOP) == 1:
                return                                 # can't reset while e-stop pressed
            self.arm.estop = False
            self._watchdog_tripped = False
            self.fault = 0
            self._plc_hb_t = self.arm.t
            for pid in self.arm.pids:
                pid.reset()
            self.status_text = "RESET"
            self._set_state(State.IDLE)
            return
        if self.state in (State.FAULT, State.ESTOP):
            return                                     # ignore jobs until reset

        self._set_state(State.BUSY)
        try:
            if cmd == Cmd.PICK_AND_PLACE and arg in ID_TO_COLOR:
                self.events.append(f"t={self.arm.t:6.2f}s  job #{seq}: pick {ID_TO_COLOR[arg]}")
                self._pick_and_place(ID_TO_COLOR[arg])
            elif cmd == Cmd.HOME:
                self.status_text = "HOME"
                self.arm.home()
                self._set_state(State.DONE, fault=0)
            else:
                self._set_state(State.FAULT, fault=1)
        except EStopError:
            if self.state != State.FAULT:             # watchdog fault keeps its own code
                self.status_text = "E-STOP"
                self._set_state(State.ESTOP, fault=9)
            else:
                self.status_text = "FAULT"
        except MotionFault as e:
            self.events.append(f"t={self.arm.t:6.2f}s  motion fault: {e}")
            self._set_state(State.FAULT, fault=3)


def decode_status(regs: list[int]) -> dict:
    """Helper for clients: decode registers 10..18 into a dict."""
    return {
        "state": State(regs[0]).name,
        "ack_seq": regs[1],
        "parts_done": regs[2],
        "fault": FAULTS.get(regs[3], str(regs[3])),
        "tcp_mm": (to_s16(regs[4]), to_s16(regs[5]), to_s16(regs[6])),
        "last_cycle_ms": regs[7],
        "robot_heartbeat": regs[8],
    }
