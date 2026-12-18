"""End-to-end: soft-PLC -> Modbus TCP -> robot cell, with an operator e-stop."""
import socket
import threading

from armcell.cell import RobotCell
from armcell.modbus import ModbusClient, ModbusServer, RegisterBank
from armcell.plc import PLCConfig, SoftPLC
from armcell.sim import CLEAR_Q, ArmCell


def test_plc_runs_recipe_with_estop_recovery():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    arm = ArmCell(seed=3, speed=6.0)            # 6x real time
    arm.spawn_blocks()
    arm.move_joints(CLEAR_Q)
    bank = RegisterBank()
    server = ModbusServer(bank, "127.0.0.1", port).start()
    cell = RobotCell(arm, bank)

    result = {}

    def plc_thread():
        try:
            c = ModbusClient("127.0.0.1", port)
            plc = SoftPLC(c, PLCConfig(estop_at_s=1.5, estop_hold_s=0.5, timeout_s=60),
                          log=lambda s: None)
            plc.run()
            result["history"] = plc.history
            c.close()
        except BaseException as e:
            result["error"] = e

    th = threading.Thread(target=plc_thread, daemon=True)
    th.start()
    while th.is_alive():
        cell.poll()
    server.stop()
    arm.disconnect()

    assert "error" not in result, result.get("error")
    hist = "\n".join(result["history"])
    assert "operator pressed E-STOP" in hist
    assert "re-issue aborted job" in hist
    assert "recipe complete: 3 parts placed" in hist
