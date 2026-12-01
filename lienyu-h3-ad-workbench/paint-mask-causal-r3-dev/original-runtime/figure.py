"""Make the illustrated briefing from the three original-runtime deliveries."""

import json
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
COHORT = HERE.parents[1] / "paint-qualification/r3-run/cohort"
NAMES = ("阴天电车场", "玻璃廊道", "码头出口")
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def frame(path, index):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=eq(n\\,{index})",
        "-frames:v",
        "1",
        "-c:v",
        "png",
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    return Image.open(BytesIO(subprocess.check_output(command))).convert("RGB")


def figure():
    summary = json.loads((HERE.parent / "results/summary.json").read_text())
    remote = json.loads((HERE / "results/receipt.json").read_text())
    font = ImageFont.truetype(FONT, 29, index=1)
    small = ImageFont.truetype(FONT, 23, index=1)
    headings = ("原片", "原有换色规则", "只放开部分反光标记")
    canvas = Image.new("RGB", (1370, 846), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(headings):
        draw.text((170 + col * 395, 10), title, font=font, fill="#114b51")
    for row, entry in enumerate(summary["cases"]):
        case = entry["case"]
        y = 55 + row * 263
        index = entry["representative_frame"]
        released = remote["cases"][case]["renders"]["F"]
        changed = 144 - released["decoded_frames_identical_to_B0"]
        paths = [
            COHORT / "source-only" / case / "source.mp4",
            HERE / "results" / case / "B0" / "video.mp4",
            HERE / "results" / case / "F" / "video.mp4",
        ]
        for col, p in enumerate(paths):
            canvas.paste(frame(p, index), (170 + col * 395, y))
        for off, msg in enumerate(
            (NAMES[row], f"第 {index} 帧", "全片变化", f"{changed}/144 帧")
        ):
            draw.text(
                (15, y + 41 + 40 * off),
                msg,
                font=small,
                fill="#14343d" if off == 0 else "#50666d",
            )
    canvas.save(HERE / "results" / "comparison.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    figure()
