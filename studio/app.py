import argparse
import asyncio
import fcntl
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from aiohttp import web
from dataset import Episodes, write_mcap
from hardware import Arm, Camera, CAMERAS

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "studio/web"
sys.path.insert(0, str(ROOT / "build/studio/packages"))


class Studio:
    def __init__(self, root, arm, cameras):
        self.db = Episodes(root)
        self.arm = arm
        self.cameras = cameras
        self.owner = None
        self.heartbeat = 0
        self.message = ""
        self.controls = asyncio.Lock()

    def snapshot(self):
        pose = self.arm.latest
        now = time.monotonic_ns()
        fresh = pose is not None and 0 <= now - pose[0] < 350_000_000
        views = {k: bool(c.fresh()) for k, c in self.cameras.items()}
        return {
            "angles": pose[1] if fresh else None,
            "cameras": views,
            "gravity": self.arm.gravity,
            "active": self.db.active,
            "next": self.db.next_number(),
            "error": self.arm.error or self.message,
        }

    async def torque(self, enable):
        if self.arm.error or not self.arm.thread.is_alive():
            raise ValueError(self.arm.error or "Arm is offline")
        if enable and self.snapshot()["angles"] is None:
            raise ValueError("Waiting for a fresh seven-joint encoder sample")
        future = self.arm.request(enable)
        await asyncio.shield(asyncio.wrap_future(future))

    async def loop(self):
        last = 0
        while True:
            await asyncio.sleep(1 / 20)
            if self.owner and time.monotonic() - self.heartbeat > 10:
                async with self.controls:
                    if self.owner and time.monotonic() - self.heartbeat > 10:
                        self.db.finish("Operator connection lost")
                        self.owner = None
                        self.message = "Operator connection lost. Check arm support before resuming."
                        if self.arm.gravity:
                            try:
                                await self.torque(False)
                            except (ValueError, RuntimeError) as exc:
                                self.message = str(exc)
            if not self.db.active:
                continue
            arm = self.arm.latest
            cams = {v: c.fresh() for v, c in self.cameras.items()}
            if (
                not arm
                or time.monotonic_ns() - arm[0] > 350_000_000
                or not all(cams.values())
                or not self.arm.gravity
            ):
                self.message = (
                    "Capture interrupted. Check the arm and both camera feeds."
                )
                self.db.finish(self.message)
            elif (
                arm[0] != last
                and arm[0] >= self.db.active["start_ns"]
                and all(f[0] >= self.db.active["start_ns"] for f in cams.values())
            ):
                try:
                    self.db.append(arm, cams)
                    last = arm[0]
                except OSError as exc:
                    self.message = f"Recording stopped: {exc}"
                    self.db.finish(self.message)


def application(studio, port):
    @web.middleware
    async def errors(request, handler):
        if request.host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise web.HTTPForbidden()
        if request.method == "POST":
            if (
                request.headers.get("Origin") != "http://" + request.host
                or request.content_type != "application/json"
            ):
                raise web.HTTPForbidden()
        try:
            return await handler(request)
        except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
            return web.json_response(
                {"error": str(exc) or "Operation timed out"}, status=409
            )
        except FileNotFoundError:
            raise web.HTTPNotFound()

    app = web.Application(middlewares=[errors], client_max_size=128 * 1024)
    db = studio.db
    routes = web.RouteTableDef()

    @routes.get("/")
    async def home(r):
        return web.FileResponse(
            WEB / "index.html", headers={"Cache-Control": "no-store"}
        )

    @routes.get("/api/status")
    async def status(r):
        return web.json_response(
            studio.snapshot(), headers={"Cache-Control": "no-store"}
        )

    @routes.get("/api/camera/{view:wrist|side}")
    async def camera(r):
        frame = studio.cameras[r.match_info["view"]].fresh()
        if not frame:
            raise web.HTTPServiceUnavailable()
        return web.Response(
            body=frame[2],
            content_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @routes.post("/api/control/{action:enable|disable|record|finish|heartbeat}")
    async def command(r):
        data = await r.json()
        client = data.get("client")
        if not isinstance(client, str) or not 8 <= len(client) <= 100:
            raise ValueError("Missing operator session")
        action = r.match_info["action"]
        async with studio.controls:
            if action == "heartbeat":
                if client == studio.owner:
                    studio.heartbeat = time.monotonic()
                return web.json_response({"ok": True})
            if action == "disable":
                db.finish()
                if studio.arm.gravity:
                    await studio.torque(False)
                studio.owner = None
            else:
                if studio.owner and client != studio.owner:
                    raise ValueError("Another tab owns the gravity session")
                if action == "enable":
                    await studio.torque(True)
                    studio.heartbeat = time.monotonic()
                    studio.owner = client
                    studio.message = ""
                elif action == "record":
                    state = studio.snapshot()
                    if (
                        client != studio.owner
                        or not state["gravity"]
                        or state["angles"] is None
                        or not all(state["cameras"].values())
                    ):
                        raise ValueError(
                            "Enable gravity assistance and connect both cameras"
                        )
                    name = data.get("dataset")
                    if not isinstance(name, str) or not name.strip() or len(name) > 96:
                        raise ValueError("Enter a dataset label of 1–96 characters")
                    db.start(name.strip(), dict(CAMERAS))
                else:
                    db.finish()
        return web.json_response(studio.snapshot())

    @routes.get("/api/episodes")
    async def episodes(r):
        return web.json_response(db.list())

    @routes.get(r"/api/episodes/{number:\d+}")
    async def episode(r):
        n = int(r.match_info["number"])
        item = db.get(n)
        if item["status"] == "Recording":
            raise ValueError("Finish this recording to review it")
        return web.json_response({"episode": item, "rows": db.rows(n)})

    @routes.post(r"/api/episodes/{number:\d+}/labels")
    async def labels(r):
        return web.json_response(db.label(int(r.match_info["number"]), await r.json()))

    @routes.get(r"/api/episodes/{number:\d+}/{view:wrist|side}/{frame:\d+}.jpg")
    async def frame(r):
        m = r.match_info
        return web.FileResponse(
            db.folder(int(m["number"])) / m["view"] / f"{int(m['frame']):06d}.jpg"
        )

    @routes.get(r"/api/episodes/{number:\d+}/export.mcap")
    async def export(r):
        n = int(r.match_info["number"])
        item = db.get(n)
        if item["status"] == "Recording":
            raise ValueError("Finish the episode before export")

        def generate():
            folder = db.folder(n)
            with tempfile.NamedTemporaryFile(
                dir=folder, suffix=".partial", delete=False
            ) as f:
                try:
                    write_mcap(folder, item, f)
                except Exception:
                    Path(f.name).unlink(missing_ok=True)
                    raise
            final = folder / "episode.mcap"
            os.replace(f.name, final)
            return final

        path = await asyncio.to_thread(generate)
        return web.FileResponse(
            path,
            headers={
                "Content-Disposition": f'attachment; filename="botbowl-{n:06d}.mcap"'
            },
        )

    app.add_routes(routes)
    app.router.add_static("/assets", WEB)

    async def lifecycle(app):
        studio.arm.thread.start()
        for camera in studio.cameras.values():
            threading.Thread(target=camera.run, daemon=True).start()
        job = asyncio.create_task(studio.loop())
        try:
            yield
        finally:
            job.cancel()
            try:
                await job
            except (asyncio.CancelledError, RuntimeError, ValueError):
                pass
            finally:
                studio.arm.stopping.set()
                studio.arm.thread.join(8)
                db.finish("Studio closed")
                for camera in studio.cameras.values():
                    camera.close()

    app.cleanup_ctx.append(lifecycle)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BotBowl capture and labelling studio")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=ROOT / "data/botbowl")
    args = parser.parse_args()
    args.data = args.data.resolve()
    (ROOT / "build/studio").mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "build/studio/hardware.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("BotBowl Studio already owns the hardware")
    if len(set(CAMERAS.values())) != 2:
        sys.exit("The two camera IDs must differ")
    cameras = {v: Camera(ROOT / "build/studio/camera", k) for v, k in CAMERAS.items()}
    web.run_app(
        application(Studio(args.data, Arm(), cameras), args.port),
        host="127.0.0.1",
        port=args.port,
    )
