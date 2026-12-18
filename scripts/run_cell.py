#!/usr/bin/env python3
"""Run the full robot cell: PLC -> Modbus TCP -> robot controller -> vision -> pick-and-place.

    python scripts/run_cell.py                         # headless, built-in soft-PLC
    python scripts/run_cell.py --gui                   # PyBullet 3-D window
    python scripts/run_cell.py --estop-at 6            # operator e-stop mid-job, then recovery
    python scripts/run_cell.py --plc external          # wait for scripts/plc.py / OpenPLC / QModMaster
    python scripts/run_cell.py --record docs/demo.gif  # save an annotated GIF
"""
import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from armcell.cell import RobotCell, State  # noqa: E402
from armcell.modbus import ModbusClient, ModbusServer, RegisterBank  # noqa: E402
from armcell.plc import PLCConfig, SoftPLC  # noqa: E402
from armcell.sim import CLEAR_Q, ArmCell  # noqa: E402


class Recorder:
    """Grab frames from a side camera every `every` sim steps and annotate them."""

    def __init__(self, arm: ArmCell, cell: RobotCell, plc_log: list, every: int = 24,
                 size=(560, 400)):
        import pybullet as p
        self.p, self.arm, self.cell, self.plc_log = p, arm, cell, plc_log
        self.every, self.size, self.n = every, size, 0
        self.frames = []
        w, h = size
        self.view = p.computeViewMatrix([1.75, 1.05, 1.35], [0.30, -0.12, 0.34], [0, 0, 1])
        self.proj = p.computeProjectionMatrixFOV(37, w / h, 0.1, 6.0)
        arm.on_step.append(self)

    def __call__(self, arm):
        self.n += 1
        if self.n % self.every:
            return
        import cv2
        w, h = self.size
        _, _, rgba, _, _ = self.p.getCameraImage(w, h, self.view, self.proj,
                                                 renderer=self.p.ER_TINY_RENDERER,
                                                 physicsClientId=arm.cid)
        img = np.ascontiguousarray(np.asarray(rgba, np.uint8).reshape(h, w, 4)[:, :, :3])
        colors = {State.IDLE: (90, 90, 90), State.BUSY: (20, 110, 200), State.DONE: (20, 150, 60),
                  State.FAULT: (200, 120, 0), State.ESTOP: (210, 30, 30)}
        cv2.rectangle(img, (0, 0), (w, 54), (255, 255, 255), -1)
        cv2.putText(img, f"ROBOT {self.cell.state.name}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    colors[self.cell.state], 2, cv2.LINE_AA)
        cv2.putText(img, self.cell.status_text[:38], (190, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (40, 40, 40), 1, cv2.LINE_AA)
        last = self.plc_log[-1].split("] ", 1)[-1] if self.plc_log else ""
        cv2.putText(img, f"PLC: {last[:60]}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (40, 40, 40), 1, cv2.LINE_AA)
        if self.cell.vision_debug is not None:           # inset: what the overhead camera saw
            iw, ih = 176, 132
            inset = cv2.resize(self.cell.vision_debug, (iw, ih), interpolation=cv2.INTER_AREA)
            x0, y0 = w - iw - 8, h - ih - 8
            img[y0:y0 + ih, x0:x0 + iw] = inset
            cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (40, 40, 40), 1)
            cv2.putText(img, "overhead camera", (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (30, 30, 30), 1, cv2.LINE_AA)
        if self.cell.state == State.ESTOP:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (220, 30, 30), 6)
        cv2.putText(img, f"t = {arm.t:5.1f} s   parts {self.cell.parts_done}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        self.frames.append(img)

    def save(self, path: str, fps: int = 20):
        import imageio.v2 as imageio
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        imageio.mimsave(path, self.frames, duration=1000 / fps, loop=0)
        print(f"saved {len(self.frames)} frames -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--plc", choices=["internal", "external"], default="internal")
    ap.add_argument("--recipe", nargs="+", default=["red", "green", "blue"])
    ap.add_argument("--estop-at", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="x real time (1.0 = real time)")
    ap.add_argument("--record", default=None, help="save an annotated GIF to this path")
    args = ap.parse_args()

    arm = ArmCell(gui=args.gui, seed=args.seed, speed=args.speed)
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)

    bank = RegisterBank()
    server = ModbusServer(bank, port=args.port).start()
    print(f"robot controller: Modbus TCP server on port {args.port}")
    cell = RobotCell(arm, bank)

    plc_log: list[str] = []
    rec = Recorder(arm, cell, plc_log) if args.record else None

    done = threading.Event()
    plc_error: list[BaseException] = []
    if args.plc == "internal":
        def run_plc():
            try:
                client = ModbusClient("127.0.0.1", args.port)
                plc = SoftPLC(client, PLCConfig(recipe=args.recipe, estop_at_s=args.estop_at),
                              log=lambda s: (plc_log.append(s), print(s)))
                plc.run()
                client.close()
            except BaseException as e:      # surface PLC errors in the main thread
                plc_error.append(e)
            finally:
                done.set()
        threading.Thread(target=run_plc, daemon=True).start()
    else:
        cell.watchdog = False               # don't fault while waiting for an external PLC
        print("waiting for an external PLC (Ctrl-C to quit) ...")

    try:
        while not done.is_set():
            cell.poll()
        cell.watchdog = False                  # PLC has finished; don't fault on the missing heartbeat
        for _ in range(int(1.0 / 0.0041667)):  # a second of idle at the end of the clip
            arm.step()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()

    print("\nrobot event log:")
    for e in cell.events:
        print("  " + e)
    if rec:
        rec.save(args.record)
    arm.disconnect()
    if plc_error:
        raise plc_error[0]


if __name__ == "__main__":
    main()
