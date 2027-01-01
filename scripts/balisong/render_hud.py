"""Composite a SIGGRAPH-style real-time HUD (active trick, timeline, twin-hinge angle curves) below a rendered video.

Works with any clip exported by export_six.py / export_exit.py / blender_render.py (video + matching .npz & .json).

Example:
    uv run -m scripts.balisong.render_hud \
        --video media/blender_rev/all_tricks.mp4 \
        --npz media/blender_rev/all_tricks.npz \
        --meta media/blender_rev/all_tricks.json \
        --out runs/hud_demo.mp4
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np
import tyro
from PIL import Image, ImageDraw, ImageFont


@dataclasses.dataclass
class Args:
    video: str
    npz: str
    meta: str | None = None
    out: str = "runs/hud_demo.mp4"
    hud_height: int = 168
    crf: int = 18


def probe_video(path: str) -> tuple[int, int, float, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames",
        "-of",
        "json",
        path,
    ]
    info = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    num, den = (int(x) for x in info["r_frame_rate"].split("/"))
    fps = num / den
    n_frames = int(info.get("nb_frames") or 0)
    return w, h, fps, n_frames


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_hud(
    width: int,
    height: int,
    step_idx: int,
    n_steps: int,
    hinges_deg: np.ndarray,
    tricks: list[str],
    given_at: list[int],
    font_sm,
    font_md,
    font_lg,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (248, 249, 251))
    d = ImageDraw.Draw(img)
    d.line([(0, 0), (width, 0)], fill=(220, 224, 230), width=2)

    pad_x = 24
    # Determine active trick
    active_i = 0
    for i, s in enumerate(given_at):
        if step_idx >= s:
            active_i = i
    active_name = tricks[active_i].replace("_", " ").upper() if tricks else "BALISONG"

    # Left badge: active command
    badge_color = (220, 38, 38) if "CHAPLIN" in active_name else (29, 78, 216)
    d.rounded_rectangle([(pad_x, 14), (pad_x + 210, 50)], radius=18, fill=badge_color)
    d.text((pad_x + 16, 22), f"CMD: {active_name}", fill=(255, 255, 255), font=font_md)

    # Top right: hinge readout + progress
    b_deg, s_deg = hinges_deg[step_idx, 0], hinges_deg[step_idx, 1]
    d.text((pad_x + 230, 23), f"Bite: {b_deg:5.1f}°   Safe: {s_deg:5.1f}°", fill=(55, 65, 81), font=font_md)
    d.text((width - pad_x - 135, 23), f"Step {step_idx:4d} / {n_steps}", fill=(107, 114, 128), font=font_sm)

    # Timeline strip of tricks
    bar_y0, bar_y1 = 62, 82
    bar_w = width - 2 * pad_x
    d.rounded_rectangle([(pad_x, bar_y0), (width - pad_x, bar_y1)], radius=6, fill=(229, 231, 235))
    if tricks and given_at:
        bounds = [*given_at, n_steps]
        for i, name in enumerate(tricks):
            x0 = pad_x + int(bar_w * bounds[i] / max(n_steps, 1))
            x1 = pad_x + int(bar_w * bounds[i + 1] / max(n_steps, 1))
            is_cur = i == active_i
            fill = (220, 38, 38) if (is_cur and "chaplin" in name) else (29, 78, 216) if is_cur else (191, 219, 254) if i < active_i else (229, 231, 235)
            d.rectangle([(x0, bar_y0), (max(x0 + 2, x1 - 2), bar_y1)], fill=fill)
            if x1 - x0 > 54:
                txt_col = (255, 255, 255) if is_cur else (31, 41, 55)
                d.text((x0 + 5, bar_y0 + 3), name.replace("_", " "), fill=txt_col, font=font_sm)

    # Hinge angle curve plot
    py0, py1 = 94, height - 16
    px0, px1 = pad_x, width - pad_x
    pw, ph = px1 - px0, py1 - py0
    d.rectangle([(px0, py0), (px1, py1)], fill=(255, 255, 255), outline=(220, 224, 230))
    for deg in (0, 90, 180):
        y = py1 - int(ph * deg / 180.0)
        d.line([(px0, y), (px1, y)], fill=(238, 240, 244), width=1)
    d.text((px0 + 4, py0 + 2), "180°", fill=(156, 163, 175), font=font_sm)
    d.text((px0 + 4, py1 - 14), "0°", fill=(156, 163, 175), font=font_sm)

    # Draw traces up to step_idx
    if step_idx >= 1:
        xs = px0 + (np.arange(step_idx + 1) * pw / max(n_steps - 1, 1)).astype(int)
        for ch, col in ((0, (234, 88, 12)), (1, (13, 148, 136))):
            ys = py1 - (np.clip(hinges_deg[: step_idx + 1, ch], 0, 180) * ph / 180.0).astype(int)
            pts = list(zip(xs.tolist(), ys.tolist()))
            d.line(pts, fill=col, width=2)
        cx = int(xs[-1])
        d.line([(cx, py0), (cx, py1)], fill=(17, 24, 39), width=1)

    return np.asarray(img, dtype=np.uint8)


def main(a: Args) -> None:
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, _ = probe_video(a.video)
    data = np.load(a.npz)
    qpos = data["qpos"]
    hinges_deg = np.degrees(qpos[:, -2:])  # last two qpos entries are bite_hinge and safe_hinge
    n_steps = len(qpos)

    tricks, given_at = [], []
    if a.meta and Path(a.meta).exists():
        m = json.loads(Path(a.meta).read_text())
        tricks = list(m.get("tricks", []))
        given_at = list(m.get("given_at_step", []))

    # Decode input video frames
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", a.video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    out_h = h + a.hud_height
    if out_h % 2:
        out_h += 1
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{out_h}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            str(a.crf),
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )

    frame_bytes = w * h * 3
    frames = []
    assert dec.stdout is not None and enc.stdin is not None
    while True:
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3))
    dec.wait()

    font_sm, font_md, font_lg = load_font(12), load_font(15, bold=True), load_font(18, bold=True)
    n_frames = len(frames)
    for fi, frame in enumerate(frames):
        si = min(n_steps - 1, int(round(fi * (n_steps - 1) / max(n_frames - 1, 1))))
        hud = draw_hud(w, out_h - h, si, n_steps, hinges_deg, tricks, given_at, font_sm, font_md, font_lg)
        enc.stdin.write(np.vstack([frame, hud]).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"Wrote HUD video: {out_path} ({w}x{out_h}, {n_frames} frames @ {fps:.1f} fps)", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
