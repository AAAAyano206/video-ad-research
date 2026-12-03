"""Build a focused A/B evidence contact sheet from the finished Hypit files."""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guides import FONT, high


def sheet(folder, mode):
    shots = (43, 72, 94) if mode == "lamp" else (65, 108, 134)
    crops = (
        [(306, 173, 560, 328), (278, 186, 523, 346), (257, 171, 530, 369)]
        if mode == "lamp" else [(84, 133, 513, 343), (64, 129, 512, 345), (64, 129, 524, 350)]
    )
    first = "同一灯壳里的亮度增益，同一地面上的反射" if mode == "lamp" else "整体调色与车、窗、地面同步变光"
    paths = [folder / f"{tag}.mp4" for tag in ("master", "ab", "improved")]
    original, control, variant = (high.read(p) for p in paths)
    names = ["原 H3 母版", "对照 A · 仅灯芯" if mode == "lamp" else "对照 A · 仅全景调色",
             "候选 B · 真实 Hypit 出片", "A→B 像素差，橙=变亮，蓝=变暗"]
    out = Image.new("RGB", (1581, 1160), "#142f38")
    draw = ImageDraw.Draw(out)
    heading = ImageFont.truetype(FONT, 34)
    smaller = ImageFont.truetype(FONT, 24)
    draw.text((20, 13), first, font=heading, fill="#f4fbfb")
    draw.text((20, 63), "同一时点、同一位置。差图做了颜色增强，只用于定位。", font=smaller, fill="#b5d9da")
    for i, (index, crop) in enumerate(zip(shots, crops, strict=True)):
        x = 20 + i * 520
        draw.text((x, 104), f"{index / 24.:.2f} 秒", font=heading, fill="#7ed4c4")
        base = control[index].astype(np.float32)
        delta = variant[index].astype(np.float32) - base
        strength = np.clip(np.max(np.abs(delta), axis=-1) / 44., 0., .93)
        plus = (delta @ np.array([.2126, .7152, .0722])) > 0
        heat = np.where(plus[..., None], [255, 154, 54], [65, 138, 230])
        display = np.rint(base * (1. - strength[..., None]) + heat * strength[..., None]).astype(np.uint8)
        for k, raw in enumerate((original[index], control[index], variant[index], display)):
            top = 155 + 248 * k
            tile = Image.fromarray(raw).crop(crop)
            scale = min(500. / tile.width, 214. / tile.height)
            tile = tile.resize((round(tile.width * scale), round(tile.height * scale)), Image.Resampling.LANCZOS)
            # Preserve the original crop aspect ratio.
            out.paste(tile, (x + (500 - tile.width) // 2, top))
            draw.text((x, top + 219), names[k], font=smaller, fill="#e1edf0")
    out.save(folder / "details.jpg", quality=93, subsampling=0)
    return folder / "details.jpg"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("scene", "lamp"))
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    print(sheet(args.folder, args.mode))
