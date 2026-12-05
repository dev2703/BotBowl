"""
Side-by-side review videos of a failing rollout and its corrected twin.

Pure PIL and ffmpeg; no simulator and no scenarios, so any script or scenario
file can import it. Each panel is the fixed overview camera with the wrist
camera inset, a header naming who controls the arm, and the two plunger
depths as bars, the asked button outlined.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_STYLE = {
    0: ("POLICY", (70, 130, 200)),
    1: ("SCRIPTED TELEOP TAKEOVER", (40, 170, 90)),
    2: ("SAFE STOP", (220, 150, 30)),
    4: ("QUEST TELEOP", (160, 90, 210)),
}


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _decode(data: bytes | None, size: tuple[int, int]) -> Any:
    from PIL import Image

    if not data:
        return Image.new("RGB", size, (30, 30, 30))
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return image if image.size == size else image.resize(size)


def panel(frame: Any, info: dict[str, Any], index: int, title: str, size: tuple[int, int]) -> Any:
    """
    One labelled panel for one recorded frame.

    :param frame: A ``Frame`` from src/button_cousins.py (``images``, ``plungers``, ``control``, ``label``).
    :param info: The episode's labels.
    :param index: The frame's index in its episode.
    :param title: Panel title, such as "policy alone".
    :param size: Overview image (width, height).
    :return: A PIL image, ``size`` plus header and footer bands.
    """

    from PIL import Image, ImageDraw

    width, height = size
    header, footer = 46, 54
    canvas = Image.new("RGB", (width, height + header + footer), (18, 18, 20))
    canvas.paste(_decode(frame.images.get("overview"), size), (0, header))
    wrist = frame.images.get("wrist")
    if wrist:
        inset = (width // 4, height // 4)
        canvas.paste(_decode(wrist, inset), (width - inset[0] - 6, header + 6))
    draw = ImageDraw.Draw(canvas)
    name, colour = CONTROL_STYLE.get(frame.control, ("?", (128, 128, 128)))
    draw.rectangle((0, 0, width, header), fill=colour)
    draw.text((10, 4), title.upper(), fill=(255, 255, 255), font=_font(15))
    draw.text((10, 24), f"in control: {name.lower()} · {frame.label}", fill=(255, 255, 255), font=_font(14))
    takeover = info.get("takeover") or {}
    if takeover.get("frame") is not None and index >= takeover["frame"] and takeover.get("reason") != "policy_succeeded":
        tag = "FAILURE DETECTED" if takeover.get("intervened") is False else "TAKEOVER"
        text = f"{tag}: {takeover['reason']} @ f{takeover['frame']}"
        draw.rectangle((0, header, width, header + 22), fill=(170, 30, 30) if tag == "FAILURE DETECTED" else (30, 110, 60))
        draw.text((10, header + 3), text, fill=(255, 255, 255), font=_font(14))

    # Plunger bars: left and right, fraction of the full stroke, the asked one outlined.
    travel = max(info.get("travel_mm", 1.0), 1e-6)
    y0 = height + header + 8
    for k, side in enumerate(("left", "right")):
        x0 = 10 + k * (width // 2)
        bar_w = width // 2 - 20
        depth = max(0.0, frame.plungers[k])
        fraction = min(1.0, depth / travel)
        asked = info.get("target") == side
        draw.text((x0, y0), f"{side} e-stop {depth:5.1f} / {travel:.1f} mm" + ("   (asked)" if asked else ""), fill=(230, 230, 230), font=_font(13))
        bar = (x0, y0 + 20, x0 + bar_w, y0 + 36)
        draw.rectangle(bar, outline=(255, 210, 60) if asked else (110, 110, 110), width=2)
        fill = (40, 190, 90) if fraction >= 0.8 else (220, 160, 40) if fraction > 0.05 else (90, 90, 90)
        draw.rectangle((bar[0] + 2, bar[1] + 2, bar[0] + 2 + int((bar_w - 4) * fraction), bar[3] - 2), fill=fill)
    return canvas


def verdict_card(text: str, ok: bool, size: tuple[int, int]) -> Any:
    """
    A short band stating how the episode ended.

    :param text: The verdict.
    :param ok: Green when True, red otherwise.
    :param size: Band (width, height).
    :return: A PIL image.
    """

    from PIL import Image, ImageDraw

    band = Image.new("RGB", size, (25, 120, 60) if ok else (150, 35, 35))
    ImageDraw.Draw(band).text((10, 6), text, fill=(255, 255, 255), font=_font(15))
    return band


def side_by_side(mode: str, left: tuple[list[Any], dict[str, Any]], right: tuple[list[Any], dict[str, Any]], size: tuple[int, int], titles: tuple[str, str] = ("policy alone", "with takeover")) -> list[np.ndarray]:
    """
    Compose the two rollouts frame by frame; the shorter one holds its last frame.

    :param mode: Failure mode name, for the title bar.
    :param left: Frames and labels of the unassisted rollout.
    :param right: Frames and labels of the corrected rollout.
    :param size: Overview image (width, height).
    :param titles: Panel titles.
    :return: RGB frames.
    """

    from PIL import Image, ImageDraw

    (lf, li), (rf, ri) = left, right
    n = max(len(lf), len(rf))
    out = []
    for k in range(n):
        a = panel(lf[min(k, len(lf) - 1)], li, min(k, len(lf) - 1), titles[0], size)
        b = panel(rf[min(k, len(rf) - 1)], ri, min(k, len(rf) - 1), titles[1], size)
        title_h = 30
        sheet = Image.new("RGB", (a.width + b.width + 6, a.height + title_h + 26), (10, 10, 12))
        ImageDraw.Draw(sheet).text((10, 6), f"{mode}  ·  task: {li.get('task', '')}  ·  frame {k}  ({k / 15:.1f} s)", fill=(240, 240, 240), font=_font(16))
        sheet.paste(a, (0, title_h))
        sheet.paste(b, (a.width + 6, title_h))
        if k >= len(lf) - 1:
            depths = li.get("policy_deepest_mm", {})
            asked = li.get("target")
            other = "right" if asked == "left" else "left"
            left_ok = bool(depths.get(asked, 0.0) >= 0.8 * li.get("travel_mm", 1.0)) and not li.get("failure_realised")
            why = "WRONG e-stop pressed" if depths.get(other, 0.0) > 1.0 else f"asked e-stop only {depths.get(asked, 0.0):.1f} mm down"
            sheet.paste(verdict_card("unassisted: " + ("pressed" if left_ok else f"FAILED, {why}"), left_ok, (a.width, 26)), (0, title_h + a.height))
        if k >= len(rf) - 1:
            sheet.paste(verdict_card("corrected: " + ("asked e-stop pressed, other left up" if ri.get("corrected") else "NOT corrected"), bool(ri.get("corrected")), (b.width, 26)), (a.width + 6, title_h + b.height))
        out.append(np.asarray(sheet))
    return out


def title_card(lines: list[str], size: tuple[int, int], frames: int) -> list[np.ndarray]:
    """
    A plain card shown before a clip.

    :param lines: Text lines.
    :param size: Card (width, height).
    :param frames: How many frames to hold it.
    :return: RGB frames.
    """

    from PIL import Image, ImageDraw

    card = Image.new("RGB", size, (14, 14, 18))
    draw = ImageDraw.Draw(card)
    for k, line in enumerate(lines):
        draw.text((40, size[1] // 2 - 30 * len(lines) // 2 + 30 * k), line, fill=(235, 235, 235), font=_font(24 if k == 0 else 18))
    image = np.asarray(card)
    return [image] * frames


def write_mp4(path: Path, frames: list[np.ndarray], fps: int = 15) -> Path:
    """
    Encode RGB frames as a fast-start H.264 MP4 with ffmpeg.

    :param path: Output file.
    :param frames: Equal-size HxWx3 uint8 frames.
    :param fps: Frame rate.
    :return: The path written.
    """

    height, width = frames[0].shape[:2]
    width, height = width - width % 2, height - height % 2
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame[:height, :width, :3]).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")
    return path


def contact_sheet(path: Path, clips: dict[str, list[np.ndarray]], picks: int = 4, width: int = 1600) -> Path:
    """
    One JPEG with a few frames of every clip, for a quick look.

    :param path: Output file.
    :param clips: Clip name to its frames.
    :param picks: Frames per clip, spread evenly.
    :param width: Sheet width.
    :return: The path written.
    """

    from PIL import Image

    rows = []
    for frames in clips.values():
        chosen = [frames[round(i * (len(frames) - 1) / max(1, picks - 1))] for i in range(picks)]
        tiles = [Image.fromarray(f) for f in chosen]
        tile_w = width // picks
        tile_h = round(tiles[0].height * tile_w / tiles[0].width)
        row = Image.new("RGB", (width, tile_h))
        for k, tile in enumerate(tiles):
            row.paste(tile.resize((tile_w, tile_h)), (k * tile_w, 0))
        rows.append(row)
    sheet = Image.new("RGB", (width, sum(r.height for r in rows)))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(path, quality=85)
    return path
