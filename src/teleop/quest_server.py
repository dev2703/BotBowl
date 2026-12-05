"""
A small HTTP + WebSocket server that serves the Quest WebXR page and receives controller state.

Standard library only, so it runs unchanged inside the Antioch engine image and
on a laptop. It runs its own asyncio loop on a background thread; the
simulation thread reads the latest controller state with :meth:`QuestServer.latest`
and pushes status to the headset with :meth:`QuestServer.broadcast`. With
:meth:`QuestServer.set_scene` and :meth:`QuestServer.broadcast_binary` it also
serves the scene geometry and live body poses the headset draws in 3D.

Run it on its own to check a headset without a simulator:

    python src/teleop/quest_server.py --port 8765

then open ``http://<this-machine>:8765`` in the Quest browser. It prints the
controller rate and pose once a second. Add ``--demo_scene`` to also serve a
small moving scene, which checks the headset's 3D view without a simulator.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import gzip
import hashlib
import json
import mimetypes
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

WEB_ROOT = Path(__file__).resolve().parent / "web"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_PAYLOAD = 1 << 16
# A client with more unsent data than this is behind; it skips pose frames until it catches up.
_DROP_ABOVE = 1 << 16


class QuestServer:
    """
    Serves the WebXR client and keeps the most recent controller message.

    :param host: Interface to listen on.
    :param port: TCP port for both the page and the WebSocket at ``/ws``.
    :param web_root: Directory of static files; ``/`` serves ``index.html``.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8765, web_root: Path = WEB_ROOT) -> None:
        self.host = host
        self.port = port
        self.web_root = web_root
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._state_time = 0.0
        self._message_times: list[float] = []
        self._recovery_commands: deque[dict[str, Any]] = deque(maxlen=32)
        self._clients: set[asyncio.StreamWriter] = set()
        self._scene: tuple[bytes, bytes] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> QuestServer:
        """
        Start listening on a background thread and wait until the socket is bound.

        :return: This server.
        """

        self._thread = threading.Thread(target=self._run, name="quest-server", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10.0)
        if self._error is not None:
            raise RuntimeError(f"Quest server failed to start on {self.host}:{self.port}") from self._error
        return self

    def stop(self) -> None:
        """
        Stop the server loop.
        """

        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            server = self._loop.run_until_complete(asyncio.start_server(self._handle, self.host, self.port))
        except BaseException as error:  # noqa: BLE001 — surfaced to the starting thread
            self._error = error
            self._ready.set()
            return
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            server.close()

    # ------------------------------------------------------------------ simulation-side API

    def latest(self) -> tuple[dict[str, Any] | None, float]:
        """
        Return the most recent controller message and its age.

        :return: The message (or None before the first one) and seconds since it arrived.
        """

        with self._lock:
            state = self._state
            age = time.monotonic() - self._state_time if state is not None else float("inf")
        return state, age

    def message_rate(self) -> float:
        """
        Controller messages received per second over the last two seconds.

        :return: Messages per second.
        """

        now = time.monotonic()
        with self._lock:
            self._message_times = [t for t in self._message_times if now - t < 2.0]
            return len(self._message_times) / 2.0

    def recovery_commands(self) -> list[dict[str, Any]]:
        """Drain UI commands on the simulation thread, in the order received."""
        with self._lock:
            commands = list(self._recovery_commands)
            self._recovery_commands.clear()
        return commands

    def client_count(self) -> int:
        """
        Number of connected WebSocket clients.

        :return: Client count.
        """

        return len(self._clients)

    def broadcast(self, message: dict[str, Any]) -> None:
        """
        Send a JSON message to every connected client. Safe to call from any thread.

        :param message: JSON-serialisable message.
        """

        if self._loop is None or not self._clients:
            return
        frame = _encode_frame(0x1, json.dumps(message, separators=(",", ":")).encode())
        self._loop.call_soon_threadsafe(self._send_all, frame, False)

    def broadcast_binary(self, payload: bytes) -> None:
        """
        Send a binary message, such as body poses, to every connected client. Safe to call from any thread.

        These messages replace one another, so a client that has fallen behind skips them
        instead of queueing stale ones.

        :param payload: Message bytes.
        """

        if self._loop is None or not self._clients:
            return
        self._loop.call_soon_threadsafe(self._send_all, _encode_frame(0x2, payload), True)

    def set_scene(self, payload: bytes, payload_gzip: bytes | None = None) -> None:
        """
        Publish scene geometry at ``/scene.bin`` for the headset's 3D view.

        :param payload: Scene bytes from ``scene_export.pack_scene``.
        :param payload_gzip: The same bytes gzip-compressed; compressed here when omitted.
        """

        self._scene = (payload, payload_gzip if payload_gzip is not None else gzip.compress(payload, 6))

    def _send_all(self, frame: bytes, droppable: bool) -> None:
        for writer in list(self._clients):
            with contextlib.suppress(Exception):
                if droppable and writer.transport.get_write_buffer_size() > _DROP_ABOVE:
                    continue
                writer.write(frame)

    # ------------------------------------------------------------------ connection handling

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            writer.close()
            return
        lines = request.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        path = parts[1].split("?", 1)[0] if len(parts) > 1 else "/"
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()

        if path == "/ws" and headers.get("upgrade", "").lower() == "websocket" and "sec-websocket-key" in headers:
            await self._websocket(reader, writer, headers["sec-websocket-key"])
        elif path == "/scene.bin":
            await self._scene_file(writer, "gzip" in headers.get("accept-encoding", "").lower())
        else:
            await self._static(writer, path)

    async def _static(self, writer: asyncio.StreamWriter, path: str) -> None:
        relative = "index.html" if path in ("", "/") else path.lstrip("/")
        file = (self.web_root / relative).resolve()
        if self.web_root.resolve() not in file.parents or not file.is_file():
            await self._respond(writer, "404 Not Found", "text/plain", b"not found")
        else:
            content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            await self._respond(writer, "200 OK", content_type, file.read_bytes())

    async def _scene_file(self, writer: asyncio.StreamWriter, accepts_gzip: bool) -> None:
        if self._scene is None:
            await self._respond(writer, "404 Not Found", "text/plain", b"no scene")
            return
        payload, compressed = self._scene
        if accepts_gzip:
            await self._respond(writer, "200 OK", "application/octet-stream", compressed, "Content-Encoding: gzip\r\n")
        else:
            await self._respond(writer, "200 OK", "application/octet-stream", payload)

    @staticmethod
    async def _respond(
        writer: asyncio.StreamWriter, status: str, content_type: str, body: bytes, extra_headers: str = ""
    ) -> None:
        head = (
            f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}\r\n"
            f"{extra_headers}Cache-Control: no-store\r\nConnection: close\r\n\r\n"
        )
        writer.write(head.encode() + body)
        with contextlib.suppress(Exception):
            await writer.drain()
        writer.close()

    async def _websocket(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, key: str) -> None:
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        writer.write(
            (
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode()
        )
        await writer.drain()
        sock = writer.get_extra_info("socket")
        if sock is not None:
            import socket

            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._clients.add(writer)
        fragments = b""
        try:
            while True:
                opcode, fin, payload = await _read_frame(reader)
                if opcode == 0x8:
                    writer.write(_encode_frame(0x8, payload[:2]))
                    break
                if opcode == 0x9:
                    writer.write(_encode_frame(0xA, payload))
                    continue
                if opcode == 0xA:
                    continue
                fragments += payload
                if not fin:
                    continue
                text, fragments = fragments, b""
                self._on_message(writer, text)
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            self._clients.discard(writer)
            with contextlib.suppress(Exception):
                writer.close()

    def _on_message(self, writer: asyncio.StreamWriter, raw: bytes) -> None:
        try:
            message = json.loads(raw)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        kind = message.get("type")
        if kind == "ping":
            # Answer on the network thread so the round trip excludes simulation stepping.
            writer.write(_encode_frame(0x1, json.dumps({"type": "pong", "t": message.get("t")}).encode()))
        elif kind == "state":
            now = time.monotonic()
            with self._lock:
                self._state = message
                self._state_time = now
                self._message_times.append(now)
        elif kind == "recovery":
            command = message.get("command")
            if command == "open":
                valid = isinstance(message.get("episode"), str)
            else:
                valid = isinstance(message.get("review"), str) and (
                    command in ("exit", "upload", "next") or (command in ("seek", "takeover") and type(message.get("frame")) is int)
                )
            if valid:
                with self._lock:
                    # A fast slider drag only needs the most recent consecutive seek.
                    pending = self._recovery_commands
                    if command == "seek" and pending and pending[-1].get("command") == "seek" and (
                        pending[-1].get("review") == message["review"]
                    ):
                        pending[-1] = message
                    else:
                        pending.append(message)


async def _read_frame(reader: asyncio.StreamReader) -> tuple[int, bool, bytes]:
    b1, b2 = await reader.readexactly(2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    length = b2 & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", await reader.readexactly(2))
    elif length == 127:
        (length,) = struct.unpack(">Q", await reader.readexactly(8))
    if length > _MAX_PAYLOAD:
        raise ValueError("WebSocket frame too large")
    mask = await reader.readexactly(4) if b2 & 0x80 else None
    payload = await reader.readexactly(length)
    if mask is not None:
        # XOR with the repeated 4-byte mask, done as one big integer for speed.
        repeated = (mask * (length // 4 + 1))[:length]
        payload = (int.from_bytes(payload, "big") ^ int.from_bytes(repeated, "big")).to_bytes(length, "big")
    return opcode, fin, payload


def _encode_frame(opcode: int, payload: bytes) -> bytes:
    length = len(payload)
    if length < 126:
        header = struct.pack(">BB", 0x80 | opcode, length)
    elif length < (1 << 16):
        header = struct.pack(">BBH", 0x80 | opcode, 126, length)
    else:
        header = struct.pack(">BBQ", 0x80 | opcode, 127, length)
    return header + payload


def main() -> None:
    """
    Serve the page standalone and print what the headset sends.
    """

    parser = argparse.ArgumentParser(description="Serve the Quest teleop page without a simulator")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo_scene", action="store_true", help="Serve a small moving scene for the 3D view")
    args = parser.parse_args()

    server = QuestServer(args.host, args.port).start()
    print(f"Serving http://{args.host}:{args.port}  (Ctrl-C to stop)", flush=True)
    demo_poses = _demo_scene(server) if args.demo_scene else None
    try:
        while True:
            if demo_poses is None:
                time.sleep(1.0)
            else:
                # Poses at 20 Hz, like the recorder; the report below still prints once a second.
                for _ in range(20):
                    server.broadcast_binary(demo_poses(time.monotonic()))
                    time.sleep(0.05)
            state, age = server.latest()
            if state is None:
                print(f"clients={server.client_count()} waiting for controller data", flush=True)
                continue
            ctrl = state.get("ctrl") or {}
            buttons = state.get("buttons") or {}
            pos = ", ".join(f"{v:+.3f}" for v in ctrl.get("pos", [])) or "no pose"
            pressed = ",".join(name for name, down in buttons.items() if down) or "-"
            print(
                f"clients={server.client_count()} rate={server.message_rate():5.1f}/s age={age * 1000:5.0f}ms "
                f"pos=[{pos}] trigger={state.get('trigger', 0):.2f} squeeze={state.get('squeeze', 0):.2f} "
                f"buttons={pressed}",
                flush=True,
            )
            server.broadcast(
                {
                    "type": "status",
                    "running": False,
                    "ok": 0,
                    "failed": 0,
                    "engaged": state.get("squeeze", 0) > 0.5,
                    "gripper": "closed" if state.get("trigger", 0) > 0.5 else "open",
                    "rate_hz": round(server.message_rate(), 1),
                    "age_ms": round(age * 1000.0),
                    "note": "standalone server: no simulator",
                }
            )
    except KeyboardInterrupt:
        server.stop()


def _demo_scene(server: QuestServer):
    """
    Publish a table, a two-link arm and three cubes, and return a function giving their poses at a time.

    :param server: Server to publish the scene on.
    :return: Function from a time in seconds to a pose message.
    """

    import math

    import numpy as np

    if str(WEB_ROOT.parent) not in sys.path:
        sys.path.insert(0, str(WEB_ROOT.parent))
    from scene_export import Part, box_mesh, capsule_mesh, cylinder_mesh, merge_parts, pack_scene

    def part(body: int, color: tuple[float, float, float], mesh, offset=(0.0, 0.0, 0.0)) -> Part:
        points, triangles = mesh
        return Part(body, color, points + np.asarray(offset), triangles.reshape(-1))

    wood, white, grey = (0.45, 0.30, 0.18), (0.85, 0.85, 0.85), (0.25, 0.25, 0.28)
    legs = [(0.45 + x, y, -0.54) for x in (-0.55, 0.55) for y in (-0.45, 0.45)]
    parts = [
        part(-1, wood, box_mesh((0.6, 0.5, 0.02)), (0.45, 0.0, -0.02)),
        *[part(-1, wood, box_mesh((0.03, 0.03, 0.5)), leg) for leg in legs],
        part(-1, grey, cylinder_mesh(0.07, 0.08), (0.0, 0.0, 0.04)),
        part(0, white, capsule_mesh(0.045, 0.3), (0.0, 0.0, 0.15)),
        part(1, white, capsule_mesh(0.035, 0.25, axis="X"), (0.125, 0.0, 0.0)),
        part(1, grey, box_mesh((0.02, 0.05, 0.02)), (0.27, 0.0, 0.0)),
        part(2, (0.8, 0.1, 0.1), box_mesh((0.025, 0.025, 0.025))),
        part(3, (0.1, 0.6, 0.15), box_mesh((0.025, 0.025, 0.025))),
        part(4, (0.1, 0.2, 0.8), box_mesh((0.025, 0.025, 0.025))),
    ]
    bodies = ["/demo/upper_arm", "/demo/forearm", "/demo/cube_red", "/demo/cube_green", "/demo/cube_blue"]
    scene_id = int(time.time()) & 0x7FFFFFFF
    view = {"eye": [-0.45, 0.55, 0.95], "target": [0.5, 0.0, 0.05], "floor_z": -1.04}
    server.set_scene(pack_scene(bodies, merge_parts(parts), view, scene_id))

    def poses(t: float) -> bytes:
        half = 0.3 * math.sin(t)  # the arm swings about the vertical axis
        yaw = (0.0, 0.0, math.sin(half), math.cos(half))
        rows = [
            (0.0, 0.0, 0.08, *yaw),
            (0.0, 0.0, 0.42, *yaw),
            (0.45, -0.15, 0.025 + 0.05 * abs(math.sin(2 * t)), 0.0, 0.0, 0.0, 1.0),
            (0.50, 0.00, 0.025, 0.0, 0.0, math.sin(t / 2), math.cos(t / 2)),
            (0.55, 0.15, 0.025, 0.0, 0.0, 0.0, 1.0),
        ]
        return struct.pack("<I", scene_id) + np.asarray(rows, dtype="<f4").tobytes()

    return poses


if __name__ == "__main__":
    main()
