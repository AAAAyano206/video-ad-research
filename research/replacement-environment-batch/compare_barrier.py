"""Compare surviving source blue pixels at the projected barrier seam."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import prepare


def run(work, name, out):
    raw, _, _, cap, _, _ = prepare.master_controls(prepare.base.adapter())
    with np.load(work / name / "controls.npz", allow_pickle=False) as first:
        original = first["guide"]
        vehicle = first["guard_vehicle"]
    with np.load(work / "refined" / name / "controls.npz", allow_pickle=False) as second:
        revised = second["guide"]
    h = np.arange(prepare.H)[None, :, None]
    border = (h >= cap[:, None] - 7) & (h < cap[:, None] + 15)
    signed = raw.astype(np.int16)
    blue = ((signed[..., 2] - signed[..., 0]) > 12) & ((signed[..., 1] - signed[..., 0]) > 8)
    registered = border & blue & ~vehicle
    survives = [np.all(np.abs(guide.astype(np.int16) - signed) <= 2, axis=-1) & registered
                for guide in (original, revised)]
    counts = [np.count_nonzero(item, axis=(1, 2)) for item in survives]
    out.mkdir(exist_ok=True, parents=True)
    facts = {"scene": name, "analysis_stage": "RGB controls, before VAE and Hypit", "frames": prepare.N,
             "source_blue_near_crest_proxy_counts": {
                 phase: {key: int(item[span].sum()) for key, item in zip(("old_guide", "refined_guide"), counts, strict=True)}
                 for phase, span in (("all", slice(None)), ("after_2_25_seconds", slice(54, None)))},
             "count_definition": "Pixels in the original dark-cyan hue and near the traced crest, outside vehicle; "
                                 "count if all RGB channels remain within two levels of the source."}
    (out / f"{name}-barrier.json").write_text(json.dumps(facts, indent=2) + "\n")
    canvas = Image.new("RGB", (1450, 878), "#142530")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(prepare.base.FONT, 24)
    label = ImageFont.truetype(prepare.base.FONT, 19)
    draw.text((14, 10), "护栏分界的修正 · RGB 结构引导（模型之前）", font=font, fill="white")
    for row, frame in enumerate((36, 72, 104, 134)):
        y = 51 + 203 * row
        for col, (image, caption) in enumerate(zip((raw, original, revised), ("原 H3 母版", "保守轮廓线", "护栏边缘校正"), strict=True)):
            x = 14 + col * 476
            value = source_crop(image[frame])
            canvas.paste(value, (x, y + 28))
            draw.text((x, y), f"{frame/24:.2f} 秒 · {caption}", font=label, fill="#eff7fa")
    canvas.save(out / f"{name}-barrier.jpg", quality=92, subsampling=0)
    print(json.dumps(facts))


def source_crop(frame):
    return Image.fromarray(frame[110:305]).resize((464, 157), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--scene", choices=prepare.DONORS, default="ferry")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.work, args.scene, args.out)
