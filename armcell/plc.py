"""Soft-PLC that runs the cell: a cyclic scan + sequencer, like ladder/ST on a real PLC.

Each scan (default 20 ms):
    1. read inputs   (robot status registers over Modbus TCP)
    2. run logic     (sequencer state machine below)
    3. write outputs (command registers, heartbeat)

Sequencer
---------
   READY ──issue job──► WAIT_ACK ──robot BUSY/DONE──► WAIT_DONE ──DONE──► next job
     ▲                                                     │
     └──────── RESET after e-stop released ◄── STOPPED ◄───┘ (robot ESTOP/FAULT)

The aborted job is re-issued after the reset, and the robot resumes it
(if it was holding a part it places it first).

The same register map can be driven from OpenPLC (Structured Text) or any
real PLC with a Modbus TCP client block.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .cell import Cmd, Reg, State, decode_status
from .modbus import ModbusClient
from .sim import COLOR_IDS


@dataclass
class PLCConfig:
    recipe: list[str] = field(default_factory=lambda: ["red", "green", "blue"])
    scan_s: float = 0.020
    estop_at_s: float | None = None     # simulate an operator pressing e-stop
    estop_hold_s: float = 1.5
    timeout_s: float = 300.0
    max_retries: int = 3                 # per job, after a robot FAULT/ESTOP


class SoftPLC:
    def __init__(self, client: ModbusClient, cfg: PLCConfig, log=print):
        self.c = client
        self.cfg = cfg
        self.log = log
        self.step = "READY"
        self.job_idx = 0
        self.seq = client.read_holding(Reg.CMD_SEQ, 1)[0]
        self.heartbeat = 0
        self.estop_out = 0
        self.estop_fired = False
        self.t0 = time.perf_counter()
        self.history: list[str] = []
        self.retries = 0

    def _say(self, msg: str):
        line = f"[PLC {time.perf_counter() - self.t0:6.2f}s] {msg}"
        self.history.append(line)
        self.log(line)

    def _issue(self, cmd: Cmd, arg: int = 0):
        self.seq = (self.seq + 1) & 0xFFFF
        # CMD and ARG first, SEQ last in the same frame -> robot never sees a half-written job
        self.c.write_registers(Reg.CMD, [int(cmd), arg, self.seq])

    def scan(self) -> bool:
        """One PLC scan. Returns False when the recipe is complete."""
        t = time.perf_counter() - self.t0

        # ---- inputs -------------------------------------------------------
        st = decode_status(self.c.read_holding(Reg.STATE, 9))
        robot_state = State[st["state"]]

        # ---- simulated operator e-stop button -----------------------------
        if self.cfg.estop_at_s is not None and not self.estop_fired and t >= self.cfg.estop_at_s:
            self.estop_out, self.estop_fired = 1, True
            self._estop_t = t
            self._say("operator pressed E-STOP")
        if self.estop_out and t - self._estop_t >= self.cfg.estop_hold_s:
            self.estop_out = 0
            self._say("E-STOP released")
        # safety output is written immediately, before any command in this scan
        self.c.write_register(Reg.ESTOP, self.estop_out)

        # ---- logic --------------------------------------------------------
        if robot_state in (State.ESTOP, State.FAULT) and self.step in ("READY", "WAIT_ACK", "WAIT_DONE"):
            self._say(f"robot {robot_state.name}: {st['fault']} -> sequence stopped")
            self.step = "STOPPED"

        if self.step == "READY":
            if self.job_idx >= len(self.cfg.recipe):
                self._say(f"recipe complete: {st['parts_done']} parts placed")
                return False
            color = self.cfg.recipe[self.job_idx]
            self._issue(Cmd.PICK_AND_PLACE, COLOR_IDS[color])
            self._say(f"job {self.job_idx + 1}/{len(self.cfg.recipe)}: PICK_AND_PLACE {color} (seq {self.seq})")
            self.step = "WAIT_ACK"

        elif self.step == "WAIT_ACK":
            if st["ack_seq"] == self.seq and robot_state in (State.BUSY, State.DONE):
                self.step = "WAIT_DONE"

        elif self.step == "WAIT_DONE":
            if robot_state == State.DONE and st["ack_seq"] == self.seq:
                self._say(f"robot DONE, cycle {st['last_cycle_ms']} ms, TCP {st['tcp_mm']} mm")
                self.job_idx += 1
                self.retries = 0
                self.step = "READY"

        elif self.step == "STOPPED":
            if not self.estop_out and robot_state in (State.ESTOP, State.FAULT):
                self._issue(Cmd.RESET_FAULT)
                self._say("e-stop clear -> RESET robot")
                self.step = "WAIT_RESET"
                self._reset_t = t

        elif self.step == "WAIT_RESET":
            if robot_state in (State.ESTOP, State.FAULT) and t - self._reset_t > 1.0:
                self.step = "STOPPED"                    # reset not accepted -> try again
            elif robot_state == State.IDLE and st["ack_seq"] == self.seq:
                self.retries += 1
                if self.retries > self.cfg.max_retries:
                    self._say(f"job failed {self.cfg.max_retries}x -> line HALTED, call maintenance")
                    raise RuntimeError("PLC: too many retries")
                self._say("robot reset OK -> re-issue aborted job")
                self.step = "READY"

        # ---- outputs ------------------------------------------------------
        self.heartbeat = (self.heartbeat + 1) & 0xFFFF
        self.c.write_registers(Reg.ESTOP, [self.estop_out, self.heartbeat])
        if t > self.cfg.timeout_s:
            raise TimeoutError("PLC sequence timeout")
        return True

    def run(self):
        next_t = time.perf_counter()
        while self.scan():
            next_t += self.cfg.scan_s
            time.sleep(max(0.0, next_t - time.perf_counter()))
