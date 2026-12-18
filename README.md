# Robot Arm Cell â€” vision-guided pick-and-place with PLC integration

A simulated industrial robot cell built from the control loop up: a **KUKA LBR iiwa 7-DOF arm** in PyBullet driven by my own **computed-torque + PID controller**, **inverse kinematics** (hand-derived for a 2-link arm, Jacobian-based for the 7-DOF arm), an **overhead RGB-D camera** that finds parts with OpenCV, and a **soft-PLC** that runs the cell over **Modbus TCP**, with an **emergency stop** and a **communications watchdog**. There is also a **ROS 2** node that wraps the same arm.

![demo](docs/demo.gif)

*The PLC orders red â†’ green â†’ blue. The robot locates each part with the overhead camera (inset), picks it with a vacuum gripper and sorts it onto its mat. Partway through the first job the operator presses **E-STOP**: the arm freezes with the part in the gripper. After release and reset, the PLC re-issues the job and the robot resumes.*

| | |
|---|---|
| Success rate (60 vision-guided picks, 20 random layouts) | **100 %** |
| Placement accuracy | mean **1.2 mm**, max 2.2 mm |
| Vision localisation error | mean **1.1 mm**, max 2.1 mm |
| Joint tracking error during pick-and-place | peak **1.7 mrad** |
| Cycle time per part | ~7 s |
| Automated tests | 36, including an end-to-end PLC â‡„ robot test over TCP and an e-stop at 12 different points of a job |

All numbers can be reproduced with `scripts/benchmark.py`, `scripts/pid_step_response.py` and `pytest`.

---

## Architecture

```mermaid
flowchart LR
    PLC["Soft-PLC<br/>(scan cycle, sequencer,<br/>E-STOP, heartbeat)"] -- "Modbus TCP<br/>FC03 / FC06 / FC16" --> MB["Modbus server<br/>(written from the spec)"]
    MB --> CELL["Robot cell controller<br/>state machine: IDLE / BUSY /<br/>DONE / FAULT / ESTOP"]
    CELL --> VIS["Vision<br/>RGB-D â†’ HSV + height mask<br/>â†’ 3-D pick point"]
    CELL --> PLAN["Motion<br/>IK (DLS, 6-D) â†’<br/>quintic trajectory"]
    PLAN --> CTRL["Joint control @ 240 Hz<br/>Ï„ = M(q)(qÌˆd + PID) + C + G<br/>+ payload compensation"]
    CTRL --> SIM["PyBullet<br/>KUKA iiwa 7-DOF<br/>(pure torque control)"]
    VIS -. camera .-> SIM
    ROS["ROS 2 node<br/>/joint_states, /arm/*"] --> PLAN
```

## What's inside

| Module | What it does | Key ideas |
|---|---|---|
| `armcell/kinematics.py` | Analytic IK/FK for a 2-link planar arm, Jacobian, manipulability | Law of cosines, elbow-up/down branches, singularities |
| `armcell/pid.py` | Discrete PID + step-response metrics | Derivative on measurement, D-filter, output clamp, anti-windup, **integral zone**, gain design from Ï‰n/Î¶ |
| `armcell/trajectory.py` | Quintic joint trajectories | Zero velocity and acceleration at both ends (S-curve-like), velocity-limited timing |
| `armcell/sim.py` | The arm, controller, IK and gripper | **Computed-torque control**, 6-D **damped-least-squares IK** checked by FK, payload compensation `Ï„ = Jáµ€Â·mÂ·g` (like KUKA `LOAD_DATA`), vacuum gripper, e-stop hold |
| `armcell/vision.py` | Overhead RGB-D camera â†’ part positions | Back-projection with inverse(PÂ·V), height mask (rejects floor mats and the robot), HSV segmentation, median of top-face points |
| `armcell/modbus.py` | Modbus TCP server + client | MBAP framing, FC 03/06/16, exception responses; interoperates with `pymodbus` (tested) |
| `armcell/cell.py` | Robot-side PLC interface | Register map, command/acknowledge handshake with a sequence number, fault codes, PLC heartbeat watchdog |
| `armcell/plc.py` | Soft-PLC | Read inputs â†’ logic â†’ write outputs scan cycle, recipe sequencer, e-stop/reset/retry, max-retry halt |
| `ros2_ws/src/armcell_ros` | ROS 2 (Humble) package | `/joint_states` publisher; `/arm/target_point`, `/arm/pick_color` and `/arm/home` subscribers |

## Quick start

```bash
git clone https://github.com/minal440/Robot-Arm.git
cd Robot-Arm
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_cell.py --gui                    # watch the cell in 3-D
python scripts/run_cell.py --gui --estop-at 6       # operator e-stop 6 s in, then recovery
pytest -q                                           # 36 tests
```

Other scripts:

```bash
python scripts/pid_step_response.py   # PID tuning study  -> docs/pid_step_response.png, tracking_error.png
python scripts/planar_ik_demo.py      # 2-link IK demo    -> docs/planar_ik.png
python scripts/benchmark.py --runs 20 # repeatability     -> docs/benchmark.md
python scripts/run_cell.py --record docs/demo.gif   # re-record the GIF
```

**Use an external PLC or Modbus tool.** Start the robot with `python scripts/run_cell.py --plc external`, then either run `python scripts/plc.py --estop-at 5` in a second terminal, or point any Modbus TCP master (OpenPLC, QModMaster, a real PLC) at port **5020** and use the register map below.

## PLC â‡„ robot interface (holding registers)

| Addr | Direction | Name | Meaning |
|---|---|---|---|
| 0 | PLC â†’ robot | `CMD` | 1 = PICK_AND_PLACE, 2 = HOME, 3 = RESET_FAULT |
| 1 | PLC â†’ robot | `CMD_ARG` | colour: 1 red, 2 green, 3 blue |
| 2 | PLC â†’ robot | `CMD_SEQ` | incremented by the PLC to start a job (written in the same frame as CMD/ARG) |
| 3 | PLC â†’ robot | `ESTOP` | 1 = stop: hold position, abort the job, refuse RESET while pressed |
| 4 | PLC â†’ robot | `PLC_HEARTBEAT` | changes every scan; the robot faults if it stops for more than 1 s |
| 10 | robot â†’ PLC | `STATE` | 0 IDLE, 1 BUSY, 2 DONE, 3 FAULT, 4 ESTOP |
| 11 | robot â†’ PLC | `ACK_SEQ` | last accepted `CMD_SEQ` |
| 12 | robot â†’ PLC | `PARTS_DONE` | counter |
| 13 | robot â†’ PLC | `FAULT_CODE` | 1 bad command, 2 part not found, 3 motion fault, 4 PLC heartbeat lost, 9 e-stop |
| 14â€“16 | robot â†’ PLC | `TCP_X/Y/Z_MM` | tool position, signed int16 |
| 17 | robot â†’ PLC | `LAST_CYCLE_MS` | |
| 18 | robot â†’ PLC | `ROBOT_HEARTBEAT` | |

## Control design

All 7 joints run **computed-torque control** at 240 Hz:

```
v = qÌˆ_d + PID(q_d âˆ’ q, qÌ‡_d âˆ’ qÌ‡)            (per joint, acceleration units)
Ï„ = M(q)Â·v + C(q, qÌ‡)Â·qÌ‡ + G(q) + J_cáµ€Â·mÂ·g    (inverse dynamics + payload)
```

The inverse dynamics cancel gravity, Coriolis effects and coupling between the joints, so every joint behaves like a unit inertia. One set of gains then works for the whole arm: `kp = Ï‰nÂ²`, `kd = 2Î¶Ï‰n`, `ki = kpÂ·Ï‰n/8`, with Ï‰n = 30 rad/s and Î¶ = 1. The integrator only runs within 0.02 rad of the setpoint (the **integral zone**).

![PID step response](docs/pid_step_response.png)

| Controller | Overshoot | Rise time | Settling (Â±2 %) | Steady-state error |
|---|---|---|---|---|
| PD | 1.1 % | 108 ms | 175 ms | âˆ’4.32 mrad (sags under the payload) |
| PID, no integral zone | 20.0 % | 79 ms | 708 ms | âˆ’0.12 mrad (integrator windup) |
| PID, Î¶ = 0.4 | 24.7 % | 54 ms | 388 ms | +0.12 mrad |
| **PID + integral zone (final)** | **0.6 %** | 112 ms | **188 ms** | **0.00 mrad** |

*0.4 rad step on joint 2 carrying a 2 kg payload that the controller is not told about.*

![tracking](docs/tracking_error.png)

## Inverse kinematics

* **2-link arm, derived by hand** (`kinematics.py`): law of cosines, both elbow branches, an analytic Jacobian checked against finite differences, and the singularity where `det J = l1Â·l2Â·sin q2` goes to 0. FK(IK(x)) is within 2Â·10â»Â¹â¶ m.
* **7-DOF iiwa** (`sim.py`): PyBullet's solver gives a starting guess biased toward a rest pose. My own **6-D damped-least-squares** iterations refine it (`dq = Jáµ€(JJáµ€ + Î»Â²I)â»Â¹e`, position plus orientation error), then FK checks the result. Unreachable targets raise a fault instead of moving the arm somewhere wrong.

![planar IK](docs/planar_ik.png)

## Lessons learned (bugs I hit and how I fixed them)

1. **The wrist went unstable under torque control.** The URDF gives every joint 0.5 NÂ·mÂ·s/rad of damping, and PyBullet applies it explicitly. On joint 7, whose inertia is only 0.0006 kgÂ·mÂ², `bÂ·dt/J â‰ˆ 3.5` makes the 240 Hz integration diverge. I set it to 0 and let the controller provide the damping.
2. **Independent PID per joint did not work.** Joints 1 and 3 are nearly coaxial in the home pose, so their combined twist mode has very little inertia, and gains strong enough for joint 1 made that mode oscillate. I switched to **computed-torque control**, so every joint uses the same gains.
3. **Parts hung about 2 cm below the gripper.** PyBullet expresses constraint frames in the link's centre-of-mass frame, not the link frame. I was using the link frame.
4. **The integrator caused 20 % overshoot** by winding up during large moves. Fixed with an integral zone (see the table above).
5. **A race condition between the PLC and the robot.** The PLC sent RESET in the same scan as releasing the e-stop. The robot sometimes read RESET before it saw ESTOP = 0, rejected it, and the PLC waited forever. Fix: the PLC now writes safety outputs before any command in a scan, and retries RESET after a 1 s timeout.
6. **False watchdog trips.** After a slow camera frame the simulation tried to catch up by running faster than real time, so the PLC heartbeat looked stale. The real-time pacer now re-anchors its clock after an overrun, the way a real-time controller skips a missed deadline.

7. **The arm sagged during an e-stop.** The hold position was re-copied from the *measured* joint angles every control cycle, so the stopped arm had zero stiffness: whatever pushed it, the setpoint just followed. On a test PC, joint 4 sagged 2.35 rad and the job could not recover. The fix latches the hold position once, on the rising edge of the e-stop signal. Drift while stopped went from up to 59 mrad to 0.0. IK also now retries from the rest pose when the current posture is a poor starting point.
8. **An e-stop right after the release made the resumed job fail.** The part was already on its mat, so the robot could not find it. The arm now records each release, and a resumed job just finishes the return move. A regression test presses e-stop at 12 points across a job; I found the bug by sweeping 50 timings 0.15 s apart.

## ROS 2

```bash
# Ubuntu 22.04 + ROS 2 Humble
cd ros2_ws && colcon build && source install/setup.bash
export ARMCELL_ROOT=$(pwd)/..           # so the node can import armcell
ros2 run armcell_ros arm_node --ros-args -p gui:=true

ros2 topic pub --once /arm/target_point geometry_msgs/msg/Point "{x: 0.5, y: 0.1, z: 0.3}"
ros2 topic pub --once /arm/pick_color std_msgs/msg/String "{data: green}"
ros2 topic echo /arm/status
```

The simulation runs in a worker thread at real time. ROS callbacks only queue jobs, so a long move never blocks the executor.

## Honest scope

This is a **simulation**. The vacuum gripper is a rigid constraint, the camera is noise-free, and the soft-PLC stands in for a real PLC (OpenPLC or a hardware PLC can connect over the same register map). The parts that carry over to hardware are the controller structure, the IK, the trajectory generation, the PLC handshake and safety behaviour, and the Modbus protocol code.

**Next steps:** a real 2-DOF or 3-DOF arm with encoder DC motors on STM32, running the same `pid.py` logic in C; OpenPLC ladder logic for the sequencer; camera noise, lens distortion and hand-eye calibration; a CAN link between the joint controllers.

## Repository layout

```
armcell/            core library (kinematics, pid, trajectory, sim, vision, modbus, cell, plc)
scripts/            run_cell.py, plc.py, pid_step_response.py, planar_ik_demo.py, benchmark.py
tests/              pytest suite (unit + integration + end-to-end over TCP)
ros2_ws/            ROS 2 Humble package armcell_ros
docs/               figures, GIF, benchmark results
```

MIT License Â· Minal Shinde
