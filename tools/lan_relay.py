"""
Expose the forwarded Quest port on this machine's network, for the Wi-Fi route.

`antioch service ports` only binds loopback addresses, so the Quest cannot reach
the forward directly. Bind the route to another loopback port and relay to it:

    uv run antioch service ports --bind sim.quest=127.0.0.1:8766   # once per checkout
    uv run antioch service ports --serve                            # terminal B
    uv run python tools/lan_relay.py                                # terminal C

Then open http://<this-machine's-ip>:8765 on the Quest. The USB route
(`adb reverse tcp:8765 tcp:8765`) does not need this relay; bind the route to
127.0.0.1:8765 for that instead. Standard library only, so it also runs on the Jetson.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import socket


def parse_address(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    return host or "0.0.0.0", int(port)


def lan_addresses() -> tuple[str | None, list[str]]:
    """
    This machine's IPv4 addresses, for the URL to open on the Quest.

    :return: The address of the default-route interface (the one on the Wi-Fi, usually), and the others.
    """

    primary = None
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))  # UDP connect only picks a route; nothing is sent
        primary = probe.getsockname()[0]
    others: set[str] = set()
    with contextlib.suppress(OSError):
        others = set(socket.gethostbyname_ex(socket.gethostname())[2])
    return primary, sorted(a for a in others if a != primary and not a.startswith("127."))


def no_delay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Relay the forwarded Quest port to this machine's network")
    parser.add_argument("--listen", default="0.0.0.0:8765", help="Address the Quest connects to")
    parser.add_argument("--to", default="127.0.0.1:8766", help="Loopback address `antioch service ports` forwards")
    args = parser.parse_args()
    listen_host, listen_port = parse_address(args.listen)
    target_host, target_port = parse_address(args.to)

    async def handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        peer = client_writer.get_extra_info("peername")
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(target_host, target_port)
        except OSError as error:
            print(f"[relay] {peer[0]}: cannot reach {args.to} ({error}); is `antioch service ports --serve` running?")
            client_writer.close()
            return
        no_delay(client_writer)
        no_delay(upstream_writer)
        print(f"[relay] {peer[0]}:{peer[1]} connected", flush=True)
        await asyncio.gather(pipe(client_reader, upstream_writer), pipe(upstream_reader, client_writer))
        print(f"[relay] {peer[0]}:{peer[1]} closed", flush=True)

    async def serve() -> None:
        server = await asyncio.start_server(handle, listen_host, listen_port)
        primary, others = lan_addresses()
        print(f"[relay] {args.listen} -> {args.to}", flush=True)
        print(f"[relay] On the Quest, open http://{primary or '<this machine>'}:{listen_port}", flush=True)
        if others:
            print(f"[relay] (other addresses of this machine: {', '.join(others)})", flush=True)
        async with server:
            await server.serve_forever()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())


if __name__ == "__main__":
    main()
