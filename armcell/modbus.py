"""Minimal Modbus TCP server and client (holding registers only).

Written from the spec rather than pulled from a library so the protocol is
visible: MBAP header + PDU, function codes 03 / 06 / 16, exception responses.
It interoperates with standard tools (pymodbus, QModMaster, OpenPLC as a
Modbus master) -- see tests/test_modbus.py.

Frame layout (big-endian):
    MBAP:  transaction id (2) | protocol id = 0 (2) | length (2) | unit id (1)
    PDU :  function code (1) | data ...
"""
from __future__ import annotations

import socket
import socketserver
import struct
import threading

FC_READ_HOLDING = 0x03
FC_WRITE_SINGLE = 0x06
FC_WRITE_MULTIPLE = 0x10

EX_ILLEGAL_FUNCTION = 0x01
EX_ILLEGAL_ADDRESS = 0x02
EX_ILLEGAL_VALUE = 0x03


def to_u16(value: int) -> int:
    """Signed int -> 16-bit two's complement register value."""
    return int(value) & 0xFFFF


def to_s16(reg: int) -> int:
    """16-bit register -> signed int."""
    return reg - 0x10000 if reg & 0x8000 else reg


class RegisterBank:
    """Thread-safe block of 16-bit holding registers."""

    def __init__(self, size: int = 64):
        self._regs = [0] * size
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._regs)

    def read(self, addr: int, count: int = 1) -> list[int]:
        with self._lock:
            if addr < 0 or addr + count > len(self._regs):
                raise IndexError
            return self._regs[addr:addr + count]

    def write(self, addr: int, values) -> None:
        with self._lock:
            if addr < 0 or addr + len(values) > len(self._regs):
                raise IndexError
            for i, v in enumerate(values):
                self._regs[addr + i] = to_u16(v)

    def get(self, addr: int) -> int:
        return self.read(addr, 1)[0]

    def set(self, addr: int, value: int) -> None:
        self.write(addr, [value])


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return buf


def handle_pdu(bank: RegisterBank, pdu: bytes) -> bytes:
    """Process one request PDU and return the response PDU."""
    fc = pdu[0]

    def exception(code: int) -> bytes:
        return bytes([fc | 0x80, code])

    try:
        if fc == FC_READ_HOLDING:
            addr, count = struct.unpack(">HH", pdu[1:5])
            if not 1 <= count <= 125:
                return exception(EX_ILLEGAL_VALUE)
            regs = bank.read(addr, count)
            return struct.pack(">BB", fc, 2 * count) + struct.pack(f">{count}H", *regs)
        if fc == FC_WRITE_SINGLE:
            addr, value = struct.unpack(">HH", pdu[1:5])
            bank.write(addr, [value])
            return pdu[:5]                                   # echo
        if fc == FC_WRITE_MULTIPLE:
            addr, count, nbytes = struct.unpack(">HHB", pdu[1:6])
            if not 1 <= count <= 123 or nbytes != 2 * count:
                return exception(EX_ILLEGAL_VALUE)
            values = struct.unpack(f">{count}H", pdu[6:6 + nbytes])
            bank.write(addr, values)
            return struct.pack(">BHH", fc, addr, count)
        return exception(EX_ILLEGAL_FUNCTION)
    except IndexError:
        return exception(EX_ILLEGAL_ADDRESS)
    except struct.error:
        return exception(EX_ILLEGAL_VALUE)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock: socket.socket = self.request
        bank: RegisterBank = self.server.bank          # type: ignore[attr-defined]
        try:
            while True:
                tid, pid, length, uid = struct.unpack(">HHHB", _recv_exact(sock, 7))
                pdu = _recv_exact(sock, length - 1)
                if pid != 0:
                    continue
                resp = handle_pdu(bank, pdu)
                sock.sendall(struct.pack(">HHHB", tid, 0, len(resp) + 1, uid) + resp)
        except (ConnectionError, OSError):
            return


class ModbusServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, bank: RegisterBank, host: str = "0.0.0.0", port: int = 5020):
        self.bank = bank
        super().__init__((host, port), _Handler)
        self._thread: threading.Thread | None = None

    def start(self) -> "ModbusServer":
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class ModbusError(RuntimeError):
    pass


class ModbusClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5020, unit: int = 1,
                 timeout: float = 1.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.unit = unit
        self._tid = 0
        self._lock = threading.Lock()

    def _request(self, pdu: bytes) -> bytes:
        with self._lock:
            self._tid = (self._tid + 1) & 0xFFFF
            self.sock.sendall(struct.pack(">HHHB", self._tid, 0, len(pdu) + 1, self.unit) + pdu)
            tid, _, length, _ = struct.unpack(">HHHB", _recv_exact(self.sock, 7))
            resp = _recv_exact(self.sock, length - 1)
        if tid != self._tid:
            raise ModbusError("transaction id mismatch")
        if resp[0] & 0x80:
            raise ModbusError(f"exception code {resp[1]} for function {resp[0] & 0x7F}")
        return resp

    def read_holding(self, addr: int, count: int = 1) -> list[int]:
        resp = self._request(struct.pack(">BHH", FC_READ_HOLDING, addr, count))
        return list(struct.unpack(f">{count}H", resp[2:2 + 2 * count]))

    def write_register(self, addr: int, value: int) -> None:
        self._request(struct.pack(">BHH", FC_WRITE_SINGLE, addr, to_u16(value)))

    def write_registers(self, addr: int, values) -> None:
        vals = [to_u16(v) for v in values]
        self._request(struct.pack(f">BHHB{len(vals)}H", FC_WRITE_MULTIPLE, addr, len(vals),
                                  2 * len(vals), *vals))

    def close(self):
        self.sock.close()
