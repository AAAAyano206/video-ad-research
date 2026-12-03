"""Compare registered weather controls over the full 144-frame timeline."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare import FONT, RUNTIME, digest, dump, high
from select_pool import GATE


def contact_sheet(path, guide_files, pairs):
    weakest = pairs[:3]
    timeline = (0, 36, 72, 108, 143)
    width, height = 1240, 3*230+62
    canvas = Image.new("RGB", (width, height), "#edf3f6")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(FONT, 18)
    note = ImageFont.truetype(FONT, 14)
    draw.text((8, 8), "全片最接近的三组 · 天气引导图，不是 Hypit 成片", font=heading, fill="#19394d")
    draws = {key: None for _, first, second in weakest for key in (first, second)}
    for key in draws:
        with np.load(guide_files[key], allow_pickle=False) as data:
            draws[key] = data["guide"][list(timeline), :215, :]
    for row, (difference, first, second) in enumerate(weakest):
        y = 41 + 230*row
        draw.text((8, y), f"第 {row+1} 组 · 全片中位可辨面积 {difference*100:.2f}%",
                  font=heading, fill="#19394d")
        for n, frame in enumerate(timeline):
            x = 174 + n*212
            draw.text((x, y+22), f"{frame/24:.2f} 秒", font=note, fill="#19394d")
            for j, key in enumerate((first, second)):
                row_y = y + 44 + 83*j
                img = Image.fromarray(draws[key][n]).resize((204, 77), Image.Resampling.LANCZOS)
                canvas.paste(img, (x, row_y))
                if n == 0:
                    draw.text((8, row_y+5), key, font=note, fill="#19394d")
    canvas.save(path, quality=94, subsampling=0)


def weather_strip(clip):
    return np.stack([cv2.resize(img[:200], (72, 25), interpolation=cv2.INTER_AREA)
                     for img in clip]).astype(np.int16)


def pairwise(order_ids, subsizes):
    pairs = []
    for a, b in combinations(range(len(subsizes)), 2):
        color = np.abs(subsizes[a] - subsizes[b]).sum(axis=-1)
        fraction = float(np.median(np.mean(color >= 12, axis=(1, 2))))
        pairs.append((fraction, order_ids[a], order_ids[b]))
    return sorted(pairs)


def run(work):
    cv2.setNumThreads(2)
    start = time.perf_counter()
    inventory = work / "full-guides.json"
    manifest = json.loads(inventory.read_text())
    order_ids = manifest["full_motion_guides"]
    subsizes = []
    controls = {}
    scope_ranges = []
    for key in order_ids:
        path = work / "guides" / key / "controls.npz"
        record = json.loads(path.with_name("control.json").read_text())
        if record["controls_sha256"] != digest(path) or record["full_motion_frames"] != high.N:
            raise ValueError(f"Wrong guide artifact or clock: {key}.")
        with np.load(path, allow_pickle=False) as data:
            clip = data["guide"]
        if clip.shape != (high.N, high.H, high.W, 3):
            raise ValueError(f"The guide is not a complete registered sequence: {key}.")
        subsizes.append(weather_strip(clip))
        scope_ranges.append(record["min_area_px_above_ten_percent_veil"])
        controls[key] = path
    pairs = pairwise(order_ids, subsizes)
    summary = {"status": "full_motion_guides_only", "validated_guide_orders": len(controls),
               "full_guide_inventory_sha256": digest(inventory),
               "frames_per_guide": high.N, "compared_pairs": len(pairs),
               "minimum_counted_rgb_mae": 4., "minimum_median_area_fraction": GATE,
               "passes": sum(value >= GATE for value, *_ in pairs),
               "worst_pairs": pairs[:15], "weakest_min_area_px_above_ten_percent_veil": min(scope_ranges),
               "seconds": time.perf_counter() - start}
    dump(work / "full-guide-audit.json", summary)
    contact_sheet(work / "weakest-pair-comparison.jpg", controls, pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    run(cli.parse_args().work.resolve())
