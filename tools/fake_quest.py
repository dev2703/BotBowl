"""
Pretend to be the Quest: drive the teleop server with scripted controller motion and check the response.

Standard library only. Point it at a forwarded session port or a local server:

    uv run python tools/fake_quest.py --url ws://127.0.0.1:8765/ws            # full check against the sim
    uv run python tools/fake_quest.py --url ws://127.0.0.1:8765/ws --transport_only

The full check presses A to start, clutches and moves the controller 10 cm
forward and 8 cm up, pulls the trigger, then presses B to reset, and verifies
from the sim's status messages that the end-effector followed in the
expected directions and the gripper closed. It exits non-zero on failure.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import statistics
import struct
import sys
import threading
import time
import urllib.request
from urllib.parse import urlparse


class WsClient:
    """
    Minimal blocking WebSocket client with a background reader.

    :param url: ``ws://host:port/path``.
    """

    def __init__(self, url: str) -> None:
        parsed = urlparse(url)
        self.sock = socket.create_connection((parsed.hostname, parsed.port or 80), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET {parsed.path or '/'} HTTP/1.1\r\nHost: {parsed.netloc}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode())
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("server closed during handshake")
            response += chunk
        head, self._buffer = response.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(f"handshake refused: {head[:200]!r}")
        self.sock.settimeout(None)
        self.messages: list[dict] = []
        self.lock = threading.Lock()
        self.closed = False
        threading.Thread(target=self._reader, daemon=True).start()

    def send(self, obj: dict) -> None:
        payload = json.dumps(obj).encode()
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        n = len(payload)
        if n < 126:
            header = struct.pack(">BB", 0x81, 0x80 | n)
        else:
            header = struct.pack(">BBH", 0x81, 0x80 | 126, n)
        self.sock.sendall(header + mask + masked)

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buffer) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self._buffer += chunk
        data, self._buffer = self._buffer[:n], self._buffer[n:]
        return data

    def _reader(self) -> None:
        try:
            while True:
                b1, b2 = self._recv_exact(2)
                length = b2 & 0x7F
                if length == 126:
                    (length,) = struct.unpack(">H", self._recv_exact(2))
                elif length == 127:
                    (length,) = struct.unpack(">Q", self._recv_exact(8))
                payload = self._recv_exact(length)
                if b1 & 0x0F == 0x1:
                    message = json.loads(payload)
                    message["_received"] = time.perf_counter()
                    with self.lock:
                        self.messages.append(message)
                elif b1 & 0x0F == 0x8:
                    break
        except (ConnectionError, OSError):
            pass
        self.closed = True

    def take(self, kind: str) -> list[dict]:
        with self.lock:
            taken = [m for m in self.messages if m.get("type") == kind]
            self.messages = [m for m in self.messages if m.get("type") != kind]
        return taken

    def latest_status(self) -> dict | None:
        with self.lock:
            statuses = [m for m in self.messages if m.get("type") == "status"]
        return statuses[-1] if statuses else None


def quat_about_y(angle: float) -> list[float]:
    return [0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2)]


class Operator:
    """
    Streams controller state at 60 Hz from a background thread; the test edits its fields.
    """

    def __init__(self, client: WsClient) -> None:
        self.client = client
        self.pos = [0.2, 1.0, -0.4]
        self.quat = [0.0, 0.0, 0.0, 1.0]
        self.head = quat_about_y(0.0)  # facing -Z, the operator's forward
        self.squeeze = 0.0
        self.trigger = 0.0
        self.buttons = {"a": False, "b": False, "stick": False}
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running and not self.client.closed:
            self.client.send(
                {
                    "type": "state",
                    "t": time.perf_counter() * 1000.0,
                    "hand": "right",
                    "ctrl": {"pos": list(self.pos), "quat": list(self.quat)},
                    "head": {"pos": [0.0, 1.6, 0.0], "quat": list(self.head)},
                    "trigger": self.trigger,
                    "squeeze": self.squeeze,
                    "buttons": dict(self.buttons),
                }
            )
            time.sleep(1 / 60)

    def press(self, button: str) -> None:
        self.buttons[button] = True
        time.sleep(0.25)
        self.buttons[button] = False
        time.sleep(0.25)

    def move(self, axis: int, distance: float, seconds: float) -> None:
        start = self.pos[axis]
        steps = max(1, int(seconds * 60))
        for i in range(1, steps + 1):
            self.pos[axis] = start + distance * i / steps
            time.sleep(seconds / steps)


def wait_for(client: WsClient, predicate, timeout: float) -> dict | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.latest_status()
        if status is not None and predicate(status):
            return status
        time.sleep(0.05)
    return None


def soak(client: WsClient, seconds: float, hz: float) -> int:
    """
    Stream idle controller state at ``hz`` while pinging twice a second, and report whether latency grows.

    Pings share the TCP stream with state messages, so a growing round trip means messages are queueing
    faster than the path or the server drains them.
    """

    stop = threading.Event()

    def stream() -> None:
        period = 1.0 / hz
        next_time = time.perf_counter()
        while not stop.is_set():
            client.send(
                {
                    "type": "state",
                    "t": time.perf_counter() * 1000.0,
                    "hand": "right",
                    "ctrl": {"pos": [0.2, 1.0, -0.4], "quat": [0, 0, 0, 1]},
                    "head": {"pos": [0, 1.6, 0], "quat": [0, 0, 0, 1]},
                    "trigger": 0.0,
                    "squeeze": 0.0,
                    "buttons": {"a": False, "b": False, "stick": False},
                }
            )
            next_time += period
            time.sleep(max(0.0, next_time - time.perf_counter()))

    threading.Thread(target=stream, daemon=True).start()
    started = time.perf_counter()
    samples = []
    while time.perf_counter() - started < seconds:
        sent = time.perf_counter()
        client.send({"type": "ping", "t": sent * 1000.0})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not client.take("pong"):
            time.sleep(0.002)
        rtt = (time.perf_counter() - sent) * 1000.0
        status = client.latest_status() or {}
        samples.append(rtt)
        print(f"t={sent - started:5.1f}s rtt={rtt:6.0f} ms  server_rate={status.get('rate_hz', '?')}/s", flush=True)
        time.sleep(0.5)
    stop.set()
    third = max(1, len(samples) // 3)
    first, last = statistics.median(samples[:third]), statistics.median(samples[-third:])
    print(f"median rtt first third {first:.0f} ms, last third {last:.0f} ms at {hz:g} msg/s")
    if last > first * 2 and last - first > 100:
        print("FAILED: latency grows while streaming; messages are queueing")
        return 1
    print("latency stable")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Scripted stand-in for the Quest teleop client")
    parser.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    parser.add_argument("--transport_only", action="store_true", help="Only check the page, WebSocket and round trip")
    parser.add_argument(
        "--soak", type=float, default=0.0, help="Stream state for this many seconds while pinging; report latency drift"
    )
    parser.add_argument("--soak_hz", type=float, default=60.0, help="State message rate during --soak")
    parser.add_argument("--camera_eye", type=float, nargs=3, default=(-0.45, 0.55, 0.95))
    parser.add_argument("--camera_target", type=float, nargs=3, default=(0.5, 0.0, 0.05))
    args = parser.parse_args()
    failures: list[str] = []

    http_url = args.url.replace("ws://", "http://").rsplit("/ws", 1)[0] + "/"
    with urllib.request.urlopen(http_url, timeout=10) as response:
        page = response.read()
    print(f"page: {response.status} {len(page)} bytes from {http_url}")
    if b"BotBowl Quest teleop" not in page:
        failures.append("the page did not load")

    client = WsClient(args.url)
    rtts = []
    for _ in range(20):
        sent = time.perf_counter()
        client.send({"type": "ping", "t": sent * 1000.0})
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not client.take("pong"):
            time.sleep(0.002)
        rtts.append((time.perf_counter() - sent) * 1000.0)
        time.sleep(0.05)
    print(f"round trip over 20 pings: median {statistics.median(rtts):.0f} ms, max {max(rtts):.0f} ms")

    if args.soak > 0:
        return soak(client, args.soak, args.soak_hz)

    operator = Operator(client)
    status = wait_for(client, lambda s: True, timeout=5)
    if status is None:
        failures.append("no status message from the server")
    elif args.transport_only:
        time.sleep(1.5)
        status = client.latest_status()
        print(f"server sees {status.get('rate_hz', '?')} msg/s; note: {status.get('note', '-')}")
    else:
        if status.get("running"):
            operator.press("a")  # leave it paused first so the check starts from a known state
        operator.press("a")
        status = wait_for(client, lambda s: s.get("running") and s.get("connected"), timeout=5)
        if status is None:
            failures.append("A did not start recording")
        else:
            print(f"recording started; server sees {status['rate_hz']} msg/s, data age {status['age_ms']} ms")
            time.sleep(1.0)
            ee0 = client.latest_status()["ee"]

            operator.squeeze = 1.0
            time.sleep(0.3)
            operator.move(2, -0.10, 2.0)  # 10 cm toward where the operator faces (XR -Z)
            time.sleep(2.0)
            ee1 = client.latest_status()["ee"]
            operator.move(1, 0.08, 1.5)  # 8 cm up (XR +Y)
            time.sleep(2.0)
            ee2 = client.latest_status()["ee"]

            yaw = math.atan2(args.camera_target[1] - args.camera_eye[1], args.camera_target[0] - args.camera_eye[0])
            forward = (math.cos(yaw), math.sin(yaw))
            d1 = [b - a for a, b in zip(ee0, ee1)]
            d2 = [b - a for a, b in zip(ee1, ee2)]
            along = d1[0] * forward[0] + d1[1] * forward[1]
            print(f"forward 10 cm -> ee moved {[round(v, 3) for v in d1]} m, {along * 100:.1f} cm along the camera heading")
            print(f"up 8 cm      -> ee moved {[round(v, 3) for v in d2]} m")
            if not 0.07 < along < 0.13:
                failures.append(f"forward motion tracked {along * 100:.1f} cm, expected about 10")
            if not 0.055 < d2[2] < 0.105:
                failures.append(f"upward motion tracked {d2[2] * 100:.1f} cm, expected about 8")

            operator.trigger = 1.0
            if wait_for(client, lambda s: s.get("gripper") == "closed", timeout=3) is None:
                failures.append("trigger did not close the gripper")
            else:
                print("trigger -> gripper closed")
            operator.trigger = 0.0
            operator.squeeze = 0.0
            time.sleep(0.5)

            before = client.latest_status()
            failed_before = before["failed"]
            operator.press("b")
            after = wait_for(client, lambda s: s["failed"] > failed_before, timeout=10)
            if after is None:
                failures.append("B did not reset the attempt")
            else:
                saved = "saved to _failed.hdf5" if after.get("failed_saved") else "not saved"
                print(f"B -> reset; failed attempts {after['failed']} ({saved})")
            operator.press("a")

    operator.running = False
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
