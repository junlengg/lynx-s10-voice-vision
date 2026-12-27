#!/usr/bin/env python3
"""
motion_client — 山猫 S10 Pro / M20S (M-line) motion bridge.

Protocol: robot_server "本体监控协议" V3.1, as specified in
          山猫M20S《软件开发指南》V1.0.0 §1 (2026-06-15) and implemented by the
          vendor tool "轮足线机器人助手 V1.4"
          (products/mline/app/features/motion_control/).

Transport
    UDP 30004  — default.
    TCP 30003  — TLS is enforced; plaintext is accepted then silently ignored.
    TCP 40000  — always plaintext, only answers the comm-info query (SCE field).

APDU (16-byte header, little-endian where noted)
    [0:4]   sync      EB 90 EB 90 (internal) | EB 91 EB 90 (external / App)
    [4:6]   length    ASDU byte count, LE16
    [6:8]   msg_id    LE16, increments per request
    [8]     asdu fmt  0x01 = JSON
    [9]     packet #  0
    [10]    version   0x01
    [11:16] reserved  5 x 0x00

Body
    {"PatrolDevice": {"Type": .., "Command": .., "Time": "..", "Items": {..}}}

Key codes (M-line only — NOT the Lite3 opcodes)
    0x00100064 / 0x00000005  heartbeat, >= 1 Hz, registration takes ~2.5 s
    0x00100001 / 0x00200002  MotionParam: 1 stand, 4 lie, 2 joint-damping (= soft stop)
    0x00100001 / 0x00300002  GaitParam: 0x1001 basic, 0x1003 stairs,
                                        0x3002 flat (nav), 0x3003 stairs (nav)
    0x00100001 / 0x00100002  axis: X Y Z Roll Pitch Yaw, all six, normalized [-1, 1]
    0x00100002 / 0x00500002  Mode: 0 normal, 1 navigation, 2 assist
    0x00100064 / 0x00F00000  basic-status push (MotionState/Gait/HES/...)
    0x00100001 / 0x00F00000  motion-status push, 10 Hz (MotorStatus.Joint[16])

Usage
    python3 motion_client.py test            # live, read-only link check
    python3 motion_client.py status
    python3 motion_client.py stand_up
    python3 motion_client.py sit_down
    python3 motion_client.py stop            # joint damping = soft stop
    python3 motion_client.py gait basic|stairs|nav_flat|nav_stairs
    python3 motion_client.py move 0.3 0 0 2  # x y yaw seconds, normalized [-1,1]
    python3 motion_client.py raw 0x00100001 0x00200002 '{"MotionParam":1}'
    python3 motion_client.py probe           # SCE encryption flag only
    python3 motion_client.py heartbeat       # standalone 1 Hz loop

Environment
    ROBOT_IP=<motion-host-ip>  ROBOT_LINK=udp|tcp  ROBOT_PORT=...
    ROBOT_PERMISSION=internal|external  ROBOT_HZ=1.0
"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field

# ── Config ─────────────────────────────────────────────────────────
ROBOT_IP = os.environ.get("ROBOT_IP", "192.0.2.10")  # set ROBOT_IP
LINK_PREF = os.environ.get("ROBOT_LINK", "auto").strip().lower()
PERMISSION = os.environ.get("ROBOT_PERMISSION", "internal").strip().lower()
HEARTBEAT_HZ = float(os.environ.get("ROBOT_HZ", "1.0"))
PORT_UDP = int(os.environ.get("ROBOT_PORT", "30004"))
PORT_TCP = int(os.environ.get("ROBOT_TCP_PORT", "30003"))
PORT_COMM_INFO = 40000
TIMEOUT_S = float(os.environ.get("ROBOT_TIMEOUT", "2.0"))
REGISTER_TIMEOUT_S = 5.0        # robot_server needs ~2.5 s of heartbeats
REGISTER_SETTLE_S = 2.5

HEADER_INTERNAL = b"\xeb\x90\xeb\x90"
HEADER_EXTERNAL = b"\xeb\x91\xeb\x90"
HEADER_SIZE = 16

# ── Codes ──────────────────────────────────────────────────────────
TYPE_HEARTBEAT = 0x00100064
CMD_HEARTBEAT = 0x00000005
TYPE_MOTION = 0x00100001
CMD_MOTION = 0x00200002          # MotionParam
CMD_GAIT = 0x00300002            # GaitParam
CMD_AXIS = 0x00100002            # normalized -1..1
TYPE_DEVICE = 0x00100002
CMD_USAGE_MODE = 0x00500002
CMD_PUSH = 0x00F00000
TYPE_PUSH_BASIC = 0x00100064
TYPE_PUSH_MOTION = 0x00100001
CMD_COMM_INFO = 0x00000001

MOTION_STAND = 1
MOTION_JOINT_DAMPING = 2         # soft stop (2 is damping; -2 is query-only)
MOTION_LIE = 4
MOTION_RL = 17                   # walkable RL mode, step 2 of stand sequence

GAIT_BASIC = 0x1001
GAITS = {
    "basic": GAIT_BASIC,
    "stairs": 0x1003,
    "nav_flat": 0x3002,
    "nav_stairs": 0x3003,
    # legacy labels from the Lite3 era; M-line has no speed tiers
    "gait_slow": GAIT_BASIC,
    "gait_medium": GAIT_BASIC,
    "gait_fast": GAIT_BASIC,
}

MOTION_STATE_NAMES = {
    -2: "Soft e-stop (reported)",
    0: "Idle / default",
    1: "Standing",
    2: "Joint damping",
    3: "Boot damping",
    4: "Lying",
    5: "Zeroing",
    16: "Wheeled move",
    17: "RL control (walkable)",
    0x1001: "Damped lie-down",
}
GAIT_NAMES = {
    0x1001: "Basic (standard)",
    0x1002: "High platform (standard)",
    0x1003: "Stairs (standard)",
    0x3002: "Flat (navigation)",
    0x3003: "Stairs (navigation)",
}
USAGE_NAMES = {0: "Normal", 1: "Navigation", 2: "Assist"}

# Labels the voice layer can emit that the M-line protocol cannot perform.
UNSUPPORTED_ACTIONS = {
    "twist", "moonwalk", "stop_dance", "hello_wave", "long_jump",
    "backflip", "twist_jump", "turn_over", "dance",
}


@dataclass
class RobotState:
    connected: bool = False
    link: str = ""
    heartbeat_ok: bool = False
    error: str = ""
    motion_state: int | None = None
    gait: int | None = None
    hes: int | None = None
    usage_mode: int | None = None
    charge: int | None = None
    joints: list = field(default_factory=list)
    height: float | None = None
    last_push: float = 0.0
    last_heartbeat: float = 0.0

    def describe(self) -> str:
        parts = [
            f"link={self.link or '-'}",
            f"motion={self.motion_state} ({MOTION_STATE_NAMES.get(self.motion_state, '?')})",
            f"gait={self.gait} ({GAIT_NAMES.get(self.gait, '?')})",
            f"mode={self.usage_mode} ({USAGE_NAMES.get(self.usage_mode, '?')})",
            f"HES={self.hes}",
        ]
        if self.charge is not None:
            parts.append(f"charge={self.charge}")
        if self.height is not None:
            parts.append(f"height={self.height:.3f}m")
        if self.last_push:
            parts.append(f"push {time.time() - self.last_push:.1f}s ago")
        return "  ".join(parts)


@dataclass
class _Pending:
    event: threading.Event = field(default_factory=threading.Event)
    body: dict | None = None


# ── Framing ────────────────────────────────────────────────────────
def build_packet(obj: dict, header: bytes, msg_id: int) -> bytes:
    body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    head = (
        header
        + struct.pack("<H", len(body))
        + struct.pack("<H", msg_id & 0xFFFF)
        + bytes([0x01, 0x00, 0x01])
        + b"\x00" * 5
    )
    return head + body


def build_asdu(msg_type: int, command: int, items: dict | None) -> dict:
    return {
        "PatrolDevice": {
            "Type": msg_type,
            "Command": command,
            "Time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "Items": items or {},
        }
    }


def parse_header(buf: bytes) -> dict | None:
    if len(buf) < HEADER_SIZE or buf[0:4] not in (HEADER_INTERNAL, HEADER_EXTERNAL):
        return None
    return {
        "body_len": struct.unpack("<H", buf[4:6])[0],
        "msg_id": struct.unpack("<H", buf[6:8])[0],
        "asdu_fmt": buf[8],
        "pkt_no": buf[9],
        "ver": buf[10],
    }


def take_frames(buffer: bytes) -> tuple[list[dict], bytes]:
    """Split a byte stream into complete frames. Returns (frames, remainder)."""
    frames = []
    while len(buffer) >= HEADER_SIZE:
        hits = [i for i in (buffer.find(HEADER_INTERNAL),
                            buffer.find(HEADER_EXTERNAL)) if i >= 0]
        if not hits:
            return frames, buffer[-3:]
        idx = min(hits)
        if idx:
            buffer = buffer[idx:]
        head = parse_header(buffer)
        if head is None:
            buffer = buffer[1:]
            continue
        total = HEADER_SIZE + head["body_len"]
        if len(buffer) < total:
            break
        raw = buffer[HEADER_SIZE:total]
        buffer = buffer[total:]
        try:
            obj = json.loads(raw.decode("utf-8", "ignore"))
        except ValueError:
            continue
        frames.append({"head": head, "obj": obj})
    return frames, buffer


def query_sce(ip: str = ROBOT_IP, timeout: float = 4.0) -> tuple[int | None, str]:
    """Read the SCE flag from port 40000. 1 = encryption enabled, 0 = plaintext."""
    packet = build_packet(build_asdu(TYPE_HEARTBEAT, CMD_COMM_INFO, {}),
                          HEADER_INTERNAL, 1)
    try:
        with socket.create_connection((ip, PORT_COMM_INFO), timeout=timeout) as sock:
            sock.sendall(packet)
            data = sock.recv(8192)
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not data:
        return None, "connection closed with no reply"
    frames, _ = take_frames(data)
    if not frames:
        return None, f"reply is not a protocol frame: {data[:16].hex(' ')}"
    sce = (frames[0]["obj"].get("PatrolDevice", {}).get("Items") or {}).get("SCE")
    return (int(sce) if isinstance(sce, (int, float)) else None), ""


# ── Client ─────────────────────────────────────────────────────────
class MotionClient:
    """One socket, one heartbeat thread, one receive thread."""

    def __init__(self, ip: str = ROBOT_IP, link: str = LINK_PREF,
                 internal: bool = True, heartbeat: bool = True):
        self.ip = ip
        self.link_pref = link
        self.header = HEADER_INTERNAL if internal else HEADER_EXTERNAL
        self.want_heartbeat = heartbeat
        self.state = RobotState()

        self._sock: socket.socket | None = None
        self._proto = ""
        self._port = 0
        self._generation = 0
        self._running = False
        self._msg_id = 0
        self._lock = threading.Lock()
        self._pending: dict[int, _Pending] = {}
        self._threads: list[threading.Thread] = []
        self._wake = threading.Event()

    # ── connection ────────────────────────────────────────────────
    def connect(self) -> bool:
        if self.link_pref == "udp":
            order = [("UDP", PORT_UDP)]
        elif self.link_pref == "tcp":
            order = [("TCP", PORT_TCP)]
        else:
            order = [("UDP", PORT_UDP), ("TCP", PORT_TCP)]

        errors = []
        for proto, port in order:
            if self._try_link(proto, port):
                return True
            errors.append(f"{proto}:{port} → {self.state.error}")
        self.state.connected = False
        self.state.error = "; ".join(errors)
        return False

    def _try_link(self, proto: str, port: int) -> bool:
        self._teardown()
        try:
            if proto == "UDP":
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind(("0.0.0.0", 0))
                sock.settimeout(0.5)
            else:
                sock = socket.create_connection((self.ip, port), timeout=5.0)
                sock.settimeout(0.5)
        except OSError as exc:
            self.state.error = f"{type(exc).__name__}: {exc}"
            return False

        self._sock = sock
        self._proto = proto
        self._port = port
        self._running = True
        with self._lock:
            self._generation += 1
            generation = self._generation
        self._wake.clear()
        self.state.connected = True
        self.state.link = f"{proto}:{port}"

        self._spawn(self._recv_loop, generation)
        if self.want_heartbeat:
            self._spawn(self._heartbeat_loop, generation)

        # The robot only reports to clients whose heartbeat it registered.
        deadline = time.time() + REGISTER_TIMEOUT_S
        while time.time() < deadline:
            if self.state.last_heartbeat or self.state.last_push:
                return True
            time.sleep(0.05)

        self.state.error = "connected but no frame received (encryption on, robot_server down, or wrong port)"
        self._teardown()
        return False

    def close(self) -> None:
        self._teardown()
        self.state.connected = False

    def _teardown(self) -> None:
        self._running = False
        with self._lock:
            self._generation += 1
        self._wake.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        for entry in list(self._pending.values()):
            entry.event.set()
        self._pending.clear()
        deadline = time.time() + 1.2
        me = threading.current_thread()
        for thread in list(self._threads):
            if thread is not me and thread.is_alive():
                thread.join(max(0.0, deadline - time.time()))
        self._threads = []

    def _spawn(self, target, generation: int) -> None:
        thread = threading.Thread(target=target, args=(generation,), daemon=True)
        self._threads.append(thread)
        thread.start()

    def _is_current(self, generation: int) -> bool:
        return self._running and generation == self._generation

    # ── send / receive ────────────────────────────────────────────
    def _next_msg_id(self) -> int:
        with self._lock:
            self._msg_id = (self._msg_id + 1) & 0xFFFF
            return self._msg_id

    def send(self, msg_type: int, command: int,
             items: dict | None = None) -> int | None:
        if not self._sock or not self._running:
            self.state.error = "not connected"
            return None
        msg_id = self._next_msg_id()
        packet = build_packet(build_asdu(msg_type, command, items), self.header, msg_id)
        try:
            if self._proto == "UDP":
                self._sock.sendto(packet, (self.ip, self._port))
            else:
                self._sock.sendall(packet)
        except OSError as exc:
            self.state.error = f"send failed: {exc}"
            return None
        return msg_id

    def request(self, msg_type: int, command: int, items: dict | None = None,
                timeout: float = TIMEOUT_S) -> dict | None:
        """Send and wait for the reply carrying the same msg_id."""
        if (command & 0xFFFF) == 0:
            self.state.error = "push-type command, send it and read state instead"
            return None
        if not self._sock or not self._running:
            self.state.error = "not connected"
            return None
        msg_id = self._next_msg_id()
        entry = _Pending()
        self._pending[msg_id] = entry
        packet = build_packet(build_asdu(msg_type, command, items), self.header, msg_id)
        try:
            if self._proto == "UDP":
                self._sock.sendto(packet, (self.ip, self._port))
            else:
                self._sock.sendall(packet)
        except OSError as exc:
            self._pending.pop(msg_id, None)
            self.state.error = f"send failed: {exc}"
            return None
        entry.event.wait(timeout)
        self._pending.pop(msg_id, None)
        return entry.body

    def _recv_loop(self, generation: int) -> None:
        buffer = b""
        while self._is_current(generation):
            sock = self._sock
            if sock is None:
                break
            try:
                if self._proto == "UDP":
                    chunk, _ = sock.recvfrom(65535)
                    frames, _ = take_frames(chunk)
                else:
                    chunk = sock.recv(8192)
                    if not chunk:
                        self.state.error = "peer closed the connection"
                        self._running = False
                        break
                    buffer += chunk
                    frames, buffer = take_frames(buffer)
            except socket.timeout:
                continue
            except OSError:
                if self._running:
                    self.state.error = "socket error"
                break
            for frame in frames:
                self._handle_frame(frame["head"], frame["obj"])
        self.state.connected = False

    def _handle_frame(self, head: dict, obj: dict) -> None:
        patrol = obj.get("PatrolDevice") or {}
        msg_type = patrol.get("Type")
        command = patrol.get("Command")
        items = patrol.get("Items") or {}
        now = time.time()

        if msg_type == TYPE_HEARTBEAT and command == CMD_HEARTBEAT:
            self.state.last_heartbeat = now
            self.state.heartbeat_ok = True

        if isinstance(command, int) and (command & 0xFFFF) == 0:
            if msg_type == TYPE_PUSH_BASIC:
                self._apply_basic(items, now)
            elif msg_type == TYPE_PUSH_MOTION:
                joints = (items.get("MotorStatus") or {}).get("Joint")
                if isinstance(joints, list) and len(joints) == 16:
                    self.state.joints = joints
                self._apply_basic(items, now)
            elif msg_type == TYPE_DEVICE:
                self._apply_basic(items, now)

        entry = self._pending.get(head["msg_id"])
        if entry is not None:
            entry.body = obj
            entry.event.set()

    def _apply_basic(self, items: dict, now: float) -> None:
        basic = items.get("BasicStatus")
        if not isinstance(basic, dict):
            basic = items
        for key, attr in (("MotionState", "motion_state"),
                          ("Gait", "gait"),
                          ("HES", "hes"),
                          ("ControlUsageMode", "usage_mode")):
            value = basic.get(key)
            if isinstance(value, (int, float)):
                setattr(self.state, attr, int(value))

        motion = items.get("MotionStatus")
        if isinstance(motion, dict):
            for key, attr in (("MotionState", "motion_state"), ("Gait", "gait")):
                value = motion.get(key)
                if isinstance(value, (int, float)):
                    setattr(self.state, attr, int(value))
            height = motion.get("Height")
            if isinstance(height, (int, float)):
                self.state.height = float(height)

        batteries = items.get("BatteryList")
        if isinstance(batteries, list) and batteries:
            level = batteries[0].get("BatteryLevel")
            if isinstance(level, (int, float)):
                self.state.charge = int(level)

        self.state.last_push = now

    # ── heartbeat ─────────────────────────────────────────────────
    def _heartbeat_loop(self, generation: int) -> None:
        period = 1.0 / max(0.2, HEARTBEAT_HZ)
        while self._is_current(generation):
            self.send(TYPE_HEARTBEAT, CMD_HEARTBEAT, {})
            if self._wake.wait(period):
                break

    def wait_registered(self, timeout: float = REGISTER_TIMEOUT_S) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.state.last_heartbeat or self.state.last_push:
                return True
            time.sleep(0.05)
        return False

    def settle(self, seconds: float = REGISTER_SETTLE_S) -> None:
        time.sleep(seconds)

    # ── commands ──────────────────────────────────────────────────
    def _await_state(self, states: tuple, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.state.motion_state in states:
                return True
            time.sleep(0.1)
        return False

    def stand_up(self) -> bool:
        """Stand, then switch to walkable RL control and the basic gait."""
        self.send(TYPE_MOTION, CMD_MOTION, {"MotionParam": MOTION_STAND})
        time.sleep(3.0)
        self.send(TYPE_MOTION, CMD_MOTION, {"MotionParam": MOTION_RL})
        time.sleep(0.5)
        self.send(TYPE_MOTION, CMD_GAIT, {"GaitParam": GAIT_BASIC})
        if not self._await_state((MOTION_RL,), 8.0):
            print(f"[warn] robot did not stand: motion={self.state.motion_state} "
                  f"height={self.state.height:.3f} battery={self.state.charge}%")
            return False
        return True

    def sit_down(self) -> bool:
        self.send(TYPE_MOTION, CMD_MOTION, {"MotionParam": MOTION_LIE})
        if not self._await_state((0, 0x1001), 8.0):
            print(f"[warn] robot did not lie down: motion={self.state.motion_state} "
                  f"height={self.state.height:.3f} battery={self.state.charge}%")
            return False
        return True

    def stop(self) -> None:
        """Joint damping — the deliverable form of the soft stop."""
        self.send(TYPE_MOTION, CMD_MOTION, {"MotionParam": MOTION_JOINT_DAMPING})

    def gait(self, name: str) -> None:
        key = name.strip().lower()
        if key not in GAITS:
            raise ValueError(f"unknown gait: {name} (try {'|'.join(sorted(GAITS))})")
        self.send(TYPE_MOTION, CMD_GAIT, {"GaitParam": GAITS[key]})

    def move(self, x: float, y: float, yaw: float, seconds: float,
             scale: float = 1.0) -> None:
        """Normalized velocity for `seconds`, then 10 zero frames to stop now."""
        def clip(value: float) -> float:
            return max(-1.0, min(1.0, value * scale))

        items = {"X": clip(x), "Y": clip(y), "Z": 0.0,
                 "Roll": 0.0, "Pitch": 0.0, "Yaw": clip(yaw)}
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.send(TYPE_MOTION, CMD_AXIS, items)
            time.sleep(0.05)
        zero = dict(items, X=0.0, Y=0.0, Yaw=0.0)
        for _ in range(10):
            self.send(TYPE_MOTION, CMD_AXIS, zero)
            time.sleep(0.05)


# ── CLI ────────────────────────────────────────────────────────────
def _fmt_state(client: MotionClient) -> str:
    return client.state.describe()


def _print_link_diagnosis(client: MotionClient) -> None:
    sce, err = query_sce(client.ip)
    if sce is None:
        print(f"[probe]  port {PORT_COMM_INFO}: no answer ({err})")
        print("         check IP, Wi-Fi/LAN route, and that the robot is powered on")
        return
    print(f"[probe]  SCE={sce} ({'encryption enabled' if sce else 'plaintext'})")
    if sce:
        print("         TCP 30003 will look connected but stay silent — use UDP 30004")


def cmd_test() -> int:
    client = MotionClient()
    print(f"[target] {client.ip}  permission={'internal' if client.header == HEADER_INTERNAL else 'external'}")
    _print_link_diagnosis(client)
    if not client.connect():
        print(f"[FAIL]   {client.state.error}")
        print("         heartbeat must reach the robot; nothing was sent except heartbeats")
        client.close()
        return 2
    client.settle()
    deadline = time.time() + 3.0
    while time.time() < deadline and client.state.motion_state is None:
        time.sleep(0.1)
    print(f"[OK]     {_fmt_state(client)}")
    if client.state.joints:
        print(f"[joints] {len(client.state.joints)} values, first 4 = "
              f"{['%.3f' % v for v in client.state.joints[:4]]}")
    client.close()
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0

    cmd = argv[0].lower()
    rest = argv[1:]

    if cmd == "probe":
        sce, err = query_sce()
        print(f"SCE={sce} ({'encrypted' if sce else 'plaintext'})" if sce is not None
              else f"no answer: {err}")
        return 0 if sce is not None else 2

    if cmd == "heartbeat":
        client = MotionClient()
        if not client.connect():
            print(f"[FAIL] {client.state.error}")
            return 2
        print(f"heartbeat → {client.ip}:{client._port} at {HEARTBEAT_HZ} Hz  (Ctrl-C to stop)")
        try:
            while True:
                time.sleep(2.0)
                hb = (f"  hb {time.time() - client.state.last_heartbeat:.1f}s ago"
                      if client.state.last_heartbeat else "  hb none")
                print(f"  {_fmt_state(client)}{hb}", flush=True)
        except KeyboardInterrupt:
            client.close()
        return 0

    if cmd in ("test", "live"):
        return cmd_test()

    if cmd in UNSUPPORTED_ACTIONS:
        print(f"[SKIP] '{cmd}' does not exist in the M-line protocol "
              "(no twist/moonwalk/backflip/hello-wave commands).")
        print("       supported: stand_up, sit_down, stop, gait, move")
        return 3

    client = MotionClient()
    try:
        if not client.connect():
            print(f"[FAIL] {client.state.error}")
            _print_link_diagnosis(client)
            return 2

        if cmd == "status":
            client.settle(1.5)
            print(_fmt_state(client))
            return 0

        if cmd == "stand_up":
            client.settle()
            if not client.stand_up():
                return 3
        elif cmd == "sit_down":
            client.settle()
            if not client.sit_down():
                return 3
        elif cmd in ("stop", "software_stop"):
            client.stop()
        elif cmd == "gait":
            if not rest:
                print("usage: gait basic|stairs|nav_flat|nav_stairs")
                return 1
            client.settle()
            client.gait(rest[0])
        elif cmd == "move":
            if len(rest) < 4:
                print("usage: move <x> <y> <yaw> <seconds> [scale]")
                return 1
            client.settle()
            client.move(float(rest[0]), float(rest[1]), float(rest[2]),
                        float(rest[3]), float(rest[4]) if len(rest) > 4 else 1.0)
        elif cmd == "raw":
            if len(rest) < 2:
                print("usage: raw <type> <command> [items-json]")
                return 1
            msg_type = int(rest[0], 0)
            command = int(rest[1], 0)
            items = json.loads(rest[2]) if len(rest) > 2 else {}
            reply = client.request(msg_type, command, items)
            print(json.dumps(reply, indent=2, ensure_ascii=False) if reply
                  else f"no reply ({client.state.error or 'timeout'})")
            return 0 if reply else 2
        else:
            print(f"unknown command: {cmd}")
            print(__doc__)
            return 1

        time.sleep(0.8)
        print(_fmt_state(client))
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
