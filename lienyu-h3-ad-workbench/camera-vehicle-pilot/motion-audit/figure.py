#!/usr/bin/env python3
"""Render the frozen seed's real frames with motion-proxy measurements."""

from __future__ import annotations

import argparse
import json
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
FRAMES = (0, 72, 143)
SEED = 24102
INTENTS = (
    ("parked-locked", "停车\n机位锁定"),
    ("forward-locked", "向右前进\n机位锁定"),
    ("reverse-locked", "向左倒车\n机位锁定"),
    ("parked-dolly-away", "停车\n相机后移"),
)


def video_frame(path: Path, index: int) -> Image.Image:
    raw = subprocess.check_output(
        [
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
    )
    return Image.open(BytesIO(raw)).convert("RGB")


def metric(value: float | None, digits: int = 2) -> str:
    return "不可计" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.measurements.read_text())
    cases = {(item["seed"], item["intent"]): item for item in data["cases"]}
    image = Image.new("RGB", (1500, 1000), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(FONT, 31, index=1)
    heading = ImageFont.truetype(FONT, 25, index=1)
    body = ImageFont.truetype(FONT, 22, index=1)
    draw.text(
        (20, 12),
        "同一种子下，车辆指令和相机指令的实际画面变化",
        font=title,
        fill="#173b44",
    )
    for column, frame in enumerate(FRAMES):
        draw.text(
            (218 + column * 330, 55),
            f"第 {frame} 帧",
            font=heading,
            fill="#125e63",
            anchor="ma",
        )
    draw.text((1320, 55), "全段辅助量", font=heading, fill="#125e63", anchor="ma")
    for row, (intent, label) in enumerate(INTENTS):
        case = cases[(SEED, intent)]
        top = 91 + row * 222
        for column, frame_index in enumerate(FRAMES):
            frame = video_frame(Path(case["video"]), frame_index).resize(
                (320, 213), Image.Resampling.LANCZOS
            )
            entry = case["vehicle_frame_proxy"][frame_index]
            if entry is not None:
                x, y, width, height = entry["box"]
                sx, sy = 320 / 384, 213 / 256
                overlay = ImageDraw.Draw(frame)
                overlay.rectangle(
                    (x * sx, y * sy, (x + width) * sx, (y + height) * sy),
                    outline="#FFE100",
                    width=3,
                )
            image.paste(frame, (170 + column * 330, top))
        draw.multiline_text((12, top + 65), label, font=body, fill="#24464d", spacing=8)
        vehicle = case["vehicle_red_proxy"]
        background = case["background_motion_proxy"]
        lines = (
            f"红区中心位移 {metric(vehicle['center_shift_px'], 1)} px",
            f"红区宽度比 {metric(vehicle['width_ratio_end_over_start'])}",
            f"背景流中位 {metric(background['median_feature_flow_px'])} px/帧",
            f"背景有效 {background['valid_pairs']}/143 对",
        )
        for index, line in enumerate(lines):
            draw.text((1178, top + 38 + index * 38), line, font=body, fill="#29474e")
    draw.rectangle((19, 967, 43, 991), outline="#FFE100", width=3)
    draw.text(
        (54, 963),
        "黄色框只表示逐帧红色像素代理，不是车辆检测框；数值用于解释盲评，不能单独证明物理机位。",
        font=body,
        fill="#445e64",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, quality=94, subsampling=0)


if __name__ == "__main__":
    main()
