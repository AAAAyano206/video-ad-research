"""Illustrate the actual bounded CPU H3 tail-lamp latent write, not simulated arrays."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guides import FONT
from lamp_crop import START, CPU_W, CPU_H, open_latent, from_cpu


def comparison(folder, target):
    base = open_latent(folder / "neutral-encode/code.latent")
    edited = open_latent(folder / "actual-rank3.latent")
    if base.shape != edited.shape:
        raise ValueError("Latent inputs must be the actual paired experiment")
    heat = np.linalg.norm((edited - base)[0], axis=0)
    reference = from_cpu(folder / "reference.mp4")
    unedited = from_cpu(folder / "neutral-decode/hero.mp4")
    reconstruction = from_cpu(folder / "variant-decode/hero.mp4")
    color_peak = max(np.percentile(heat[heat > 0], 95), .001)
    times = [min(len(reference)-1, 17 * (i // 5) + 4 * (i % 5)) for i in range(heat.shape[0])]
    target_frames = (43, 72, 94)
    image = Image.new("RGB", (1500, 1610), "#13323b")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(FONT, 36)
    label = ImageFont.truetype(FONT, 25)
    draw.text((22, 12), "原 H3 VAE 的真实车灯裁片与潜变量写入", font=heading, fill="#f4fafb")
    draw.text((22, 66), "107 帧 ModelArts 隔离 CPU 裁片；底部展示 VAE 解码裁片，完整交付见 Hypit 成片。",
              font=label, fill="#b9d5d9")
    for col, frame in enumerate(target_frames):
        f = frame - START
        idx = min(range(len(times)), key=lambda j: abs(times[j] - f))
        visual = np.clip(heat[idx] / color_peak, 0., 1.)
        cell = cv2.resize(visual.astype(np.float32), (CPU_W, CPU_H), interpolation=cv2.INTER_NEAREST)
        canvas = np.array([11, 32, 43], np.float32) + cell[..., None] * np.array([220, 102, 12], np.float32)
        palette = np.uint8(canvas.clip(0., 255.))
        rows = ((unedited[f], "母版 VAE 解码"), (reference[f], "发给 VAE 的光学引导"),
                (palette, f"实际 latent 差值写入，第 {idx} 槽"), (reconstruction[f], "隔离秩三 VAE 解码"))
        x = 22 + 492 * col
        draw.text((x, 113), f"{frame/24:.2f} 秒", font=heading, fill="#9be6d2")
        for r, (tile, title) in enumerate(rows):
            y = 168 + 353 * r
            shown = Image.fromarray(tile).resize((468, 351), Image.Resampling.BICUBIC if r != 2 else Image.Resampling.NEAREST)
            # Keep a separate dark strip for the caption, so small taillight
            # cores cannot be confused with the diagnostic label.
            shown = shown.resize((430, 322), Image.Resampling.LANCZOS)
            image.paste(shown, (x + 18, y))
            draw.text((x + 18, y + 322), title, font=label, fill="#f4fafb")
    image.save(target, quality=93, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cpu_job_folder", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    comparison(args.cpu_job_folder, args.target)
