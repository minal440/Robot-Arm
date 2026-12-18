#!/usr/bin/env python3
"""Repeatability benchmark: N random block layouts, vision-guided pick-and-place of all 3 colours.

Reports success rate, vision error, placement error and cycle time, and writes
docs/benchmark.md.   Usage:  python scripts/benchmark.py --runs 20
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from armcell.sim import BLOCK_SIZE, CLEAR_Q, DROP_ZONES, ArmCell  # noqa: E402
from armcell.vision import OverheadCamera, detect_blocks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()

    ok = attempts = 0
    vis_err, place_err, cycle = [], [], []
    for seed in range(args.runs):
        arm = ArmCell(seed=seed)
        arm.spawn_blocks()
        arm.move_joints(CLEAR_Q)
        cam = OverheadCamera(arm.cid)
        for color in ("red", "green", "blue"):
            attempts += 1
            try:
                t0 = arm.t
                arm.move_joints(CLEAR_Q)
                det = [d for d in detect_blocks(cam, (color,))
                       if np.linalg.norm(d.xyz_top[:2] - DROP_ZONES[color]) > 0.1][0]
                blk = next(b for b in arm.blocks if b.color == color)
                truth = arm.block_position(blk) + [0, 0, BLOCK_SIZE / 2]
                vis_err.append(np.linalg.norm(det.xyz_top[:2] - truth[:2]) * 1000)
                arm.pick(det.xyz_top)
                arm.place(DROP_ZONES[color])
                arm.move_joints(CLEAR_Q)
                cycle.append(arm.t - t0)
                place_err.append(np.linalg.norm(arm.block_position(blk)[:2] - DROP_ZONES[color]) * 1000)
                ok += 1
            except Exception as e:                       # count, don't crash the benchmark
                print(f"seed {seed} {color}: FAILED ({e})")
        arm.disconnect()
        print(f"run {seed + 1}/{args.runs} done")

    v, pe, c = map(np.array, (vis_err, place_err, cycle))
    table = "\n".join([
        f"Benchmark: {args.runs} random layouts x 3 parts = {attempts} vision-guided picks",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Success rate | {ok}/{attempts} ({100 * ok / attempts:.0f} %) |",
        f"| Vision localisation error (xy) | mean {v.mean():.2f} mm, max {v.max():.2f} mm |",
        f"| Placement error (xy) | mean {pe.mean():.2f} mm, max {pe.max():.2f} mm |",
        f"| Cycle time per part (sim time) | mean {c.mean():.2f} s, min {c.min():.2f} s, max {c.max():.2f} s |",
    ])
    print("\n" + table)
    with open(os.path.join(os.path.dirname(__file__), "..", "docs", "benchmark.md"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
