#!/usr/bin/env python3
"""Run the soft-PLC against a robot cell started with `run_cell.py --modbus`.

    python scripts/plc.py                          # sort red, green, blue
    python scripts/plc.py --estop-at 6             # operator hits E-STOP 6 s in
    python scripts/plc.py --recipe blue red green
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from armcell.modbus import ModbusClient  # noqa: E402
from armcell.plc import PLCConfig, SoftPLC  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5020)
    ap.add_argument("--recipe", nargs="+", default=["red", "green", "blue"],
                    choices=["red", "green", "blue"])
    ap.add_argument("--estop-at", type=float, default=None, help="seconds after start")
    ap.add_argument("--scan-ms", type=float, default=20.0)
    args = ap.parse_args()

    for attempt in range(50):                      # wait for the robot to come up
        try:
            client = ModbusClient(args.host, args.port)
            break
        except OSError:
            time.sleep(0.2)
    else:
        sys.exit(f"cannot connect to robot at {args.host}:{args.port}")

    plc = SoftPLC(client, PLCConfig(recipe=args.recipe, estop_at_s=args.estop_at,
                                    scan_s=args.scan_ms / 1000.0))
    try:
        plc.run()
    finally:
        client.close()


if __name__ == "__main__":
    main()
