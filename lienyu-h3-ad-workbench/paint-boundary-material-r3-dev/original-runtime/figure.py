#!/usr/bin/env python3
"""Make the source/F/boundary-expanded Chinese comparison figure."""

from __future__ import annotations

import argparse
import json
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = {
    "overcast-tram-depot-23103": "阴天电车场",
    "sunlit-glass-arcade-23106": "玻璃廊道",
    "covered-ferry-exit-23107": "码头出口",
}
FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)


def font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise ValueError("a Chinese font is required")


def frame(path: Path, index: int) -> Image.Image:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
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


def make_figure(cohort: Path, results: Path, output: Path) -> None:
    receipt = json.loads((results / "receipt.json").read_text(encoding="utf-8"))
    cases = list(receipt["cases"])
    canvas = Image.new("RGB", (1450, 940), "white")
    draw = ImageDraw.Draw(canvas)
    ink, teal, orange, muted = "#17394A", "#006F73", "#B6542D", "#536970"
    headings = ("原片", "上轮 F（字节复现）", "F + 玻璃/轮缘边带")
    draw.text(
        (24, 12),
        "玻璃与轮缘保护边界：放开窄环带后成片如何变化？",
        font=font(34),
        fill=ink,
    )
    for col, title in enumerate(headings):
        draw.text((180 + col * 414, 64), title, font=font(25), fill=teal)
    for row, case in enumerate(cases):
        y = 104 + row * 258
        data = receipt["cases"][case]
        index = data["figure_frame_0_based"]
        source = cohort / "source-only" / case / "source.mp4"
        if not source.is_file():
            source = cohort / "results/runs" / f"{case}--base" / "video.mp4"
        paths = (
            source,
            results / case / "F" / "video.mp4",
            results / case / "F-plus-boundary" / "video.mp4",
        )
        for col, path in enumerate(paths):
            canvas.paste(frame(path, index).resize((384, 256)), (180 + col * 414, y))
        delta = data["renders"]["F-plus-boundary"]["versus_f"]
        old_pixels = data["renders"]["F"]["preencode_edited_pixels_vs_source"]
        new_pixels = data["renders"]["F-plus-boundary"][
            "preencode_edited_pixels_vs_source"
        ]
        lines = (
            NAMES[case],
            f"第 {index} 帧",
            f"新增 {data['mask_counts']['net_added']:,} 像素帧",
            "编码前编辑像素帧",
            f"{old_pixels / 1_000_000:.3f}M → {new_pixels / 1_000_000:.3f}M",
            "相对 F 改变",
            f"{delta['decoded_changed_frames']}/144 帧",
        )
        for offset, line in enumerate(lines):
            draw.text(
                (18, y + 15 + offset * 31),
                line,
                font=font(18),
                fill=ink if offset == 0 else (orange if offset >= 5 else muted),
            )
    draw.line((24, 888, 1422, 888), fill="#A8B8BB", width=2)
    draw.text(
        (24, 900),
        "画面按“新增边带像素最多帧”在渲染前冻结；是否误染由独立双评判断。",
        font=font(21),
        fill=muted,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=94, subsampling=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_figure(args.cohort.resolve(), args.results.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
