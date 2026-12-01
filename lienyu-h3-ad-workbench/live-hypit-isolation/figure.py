"""Plot the real cut and the measured outcome of rendering only the changed shot."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import FFMPEG, hard

HERE = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def render(work, out):
    receipt = json.loads((out / "receipt.json").read_text())
    master = work / "master/native/final.mp4"
    full = work / "full/native/final.mp4"
    reduced = out / "shot-only-reuse.mp4"
    ref = out / "all-segments.mp4"
    original = hard.rgb_one(FFMPEG, master, 287)
    changed = hard.rgb_one(FFMPEG, full, 287)
    new_frame = hard.rgb_one(FFMPEG, reduced, 288)
    diff = np.clip(np.abs(original.astype(np.int16) - changed) * 32, 0, 255).astype(
        np.uint8
    )
    target_diff = np.clip(
        np.abs(
            hard.rgb_one(FFMPEG, reduced, 288).astype(np.int16)
            - hard.rgb_one(FFMPEG, ref, 288)
        )
        * 32,
        0,
        255,
    ).astype(np.uint8)
    im = Image.new("RGB", (1280, 702), "#f0f5f4")
    draw = ImageDraw.Draw(im)

    def text(xy, sentence, size, fill="#153442"):
        draw.text(xy, sentence, font=ImageFont.truetype(FONT, size, index=1), fill=fill)

    text((28, 12), "只重渲染末镜，能否保住前两镜？", 38)
    pictures = [
        ("换镜前，最后一帧河景", original),
        ("连续编码的河景差异 ×32", diff),
        ("仅渲染末镜，切入第一帧", new_frame),
        ("与完整分段成片差异 ×32", target_diff),
    ]
    for i, (label, arr) in enumerate(pictures):
        x = 28 + i % 2 * 629
        y = 67 + i // 2 * 249
        text((x, y), label, 25)
        im.paste(Image.fromarray(arr).resize((366, 206)), (x, y + 34))
    rows = [
        ("原生连续导出时，两版各镜相同帧", "native_master_vs_replacement"),
        ("分段复用时，两版各镜相同帧", "segmented_master_vs_replacement"),
        ("复用与全量分段，各镜相同帧", "reused_vs_full_segmented"),
    ]
    for i, (label, key) in enumerate(rows):
        y = 574 + 39 * i
        text((28, y), label, 24)
        counts = receipt["scores"][key]["identical_frames_by_shot"]
        for k, count in enumerate(counts):
            x = 445 + k * 265
            draw.rounded_rectangle((x, y, x + 225, y + 31), 7, fill="#deecea")
            text((x + 14, y + 3), f"{('开场', '河景', '收尾')[k]}   {count}/144", 20)
    im.save(out / "comparison.jpg", quality=93, subsampling=0)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("work", type=Path)
p.add_argument("--out", type=Path, default=HERE / "results")
args = p.parse_args()
render(args.work, args.out)
