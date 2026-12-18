import socket

import pytest

from armcell.modbus import ModbusClient, ModbusError, ModbusServer, RegisterBank, to_s16, to_u16


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def server():
    bank = RegisterBank(32)
    port = free_port()
    srv = ModbusServer(bank, "127.0.0.1", port).start()
    yield bank, port
    srv.stop()


def test_signed_conversion():
    for v in (-32768, -1, 0, 1, 32767):
        assert to_s16(to_u16(v)) == v


def test_read_write_round_trip(server):
    bank, port = server
    c = ModbusClient("127.0.0.1", port)
    c.write_register(3, 1234)
    c.write_registers(10, [1, -2, 300])
    assert c.read_holding(3, 1) == [1234]
    assert [to_s16(r) for r in c.read_holding(10, 3)] == [1, -2, 300]
    assert bank.get(11) == 0xFFFE
    c.close()


def test_illegal_address_returns_exception(server):
    _, port = server
    c = ModbusClient("127.0.0.1", port)
    with pytest.raises(ModbusError, match="exception code 2"):
        c.read_holding(30, 5)
    c.close()


def test_interoperates_with_pymodbus(server):
    """A standard third-party Modbus master talks to our server."""
    pymodbus_client = pytest.importorskip("pymodbus.client")
    bank, port = server
    bank.write(0, [11, 22, 33])
    cl = pymodbus_client.ModbusTcpClient("127.0.0.1", port=port)
    assert cl.connect()
    rr = cl.read_holding_registers(0, count=3)
    assert rr.registers == [11, 22, 33]
    cl.write_registers(5, [7, 8])
    assert bank.read(5, 2) == [7, 8]
    cl.close()
