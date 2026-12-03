"""Independently check full fill-light guides against the frozen original H3 shot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare import FONT, FROZEN_MASTER, HERE, ORDERS, SOURCE, SOURCE_SHA, WHEELS, WORK, digest, dump, high

TRACK_FILE = HERE.parents[1] / ".runtime/fresh100/structure/structure-masks.npz"
TRACK_RECEIPT = HERE.parent / "fresh100/structure-evidence/master-structure.json"


def footprints(target_shape):
    audit = json.loads(TRACK_RECEIPT.read_text())
    if (audit["h3_master_sha256"] != FROZEN_MASTER[1] or audit["mask_sha256"] != digest(TRACK_FILE)):
        raise ValueError("The scene footprint is not the original H3 source track.")
    with np.load(TRACK_FILE, allow_pickle=False) as fields:
        car = fields["car"]
    h, w = target_shape
    return np.stack([cv2.resize(row, (w, h), interpolation=cv2.INTER_NEAREST) > .12 for row in car])


def projected_road(poses, car):
    xx, yy = np.meshgrid(np.arange(car.shape[2], dtype=np.float32), np.arange(car.shape[1], dtype=np.float32))
    road = []
    for row, visible in zip(poses, car, strict=True):
        front = row["front"]["tire_contact"]
        rear = row["rear"]["tire_contact"]
        x = np.clip((xx - rear[0]) / (front[0] - rear[0]), -.5, 1.5)
        floor = rear[1] + (front[1] - rear[1]) * x
        beyond = cv2.dilate(visible.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        road.append(beyond & (yy >= (floor - 7)) & (xx >= rear[0] - 58) & (xx <= front[0] + 71))
    return np.stack(road)


def motion_links(original):
    h, w = original.shape[1:3]
    small_shape = w // 2, h // 2
    rgb = [cv2.resize(row, small_shape, interpolation=cv2.INTER_AREA) for row in original]
    gray = [cv2.cvtColor(row, cv2.COLOR_RGB2GRAY) for row in rgb]
    xx, yy = np.meshgrid(np.arange(small_shape[0], dtype=np.float32), np.arange(small_shape[1], dtype=np.float32))
    lookup = []
    for prior, current in zip(gray[:-1], gray[1:], strict=True):
        flow = cv2.calcOpticalFlowFarneback(current, prior, None, .55, 3, 13, 3, 5, 1.1, 0)
        lookup.append((xx + flow[..., 0], yy + flow[..., 1]))
    return lookup


def variation_checks(path, actual, poses, road, lookups):
    p = path / "controls.npz"
    meta = json.loads((path / "control.json").read_text())
    if digest(p) != meta["controls_sha256"] or meta["sized_source_sha256"] != SOURCE_SHA:
        raise ValueError("Could not verify input target hash or source clock.")
    with np.load(p, allow_pickle=False) as fields:
        guide, matte = fields["guide"], fields["matte"]
        optical = fields["guard_optics"]
        contact = fields["guard_tire_contact_and_rims"]
    rgb = guide.astype(np.int16) - actual
    changed = np.any(rgb != 0, axis=-1)
    protected = {"road_shadow_near_ground_contacts": road, "optics": optical,
                 "wheel_contacts_arch_and_rim": contact, "unselected_regions": matte == 0}
    drift = {name: int(np.count_nonzero(changed & mask)) for name, mask in protected.items()}
    if any(drift.values()):
        raise ArithmeticError(f"Guide changed original road, lamp or wheel pixels: {drift}")
    shift = (rgb @ np.array((.2126, .7152, .0722), np.float32))
    boxes, heatmap = [], []
    h, w = shift.shape[1:3]
    xx = np.arange(w)
    support = matte > .32
    for i, (row, change, allowed) in enumerate(zip(poses, shift, support, strict=True)):
        front = row["front"]["center"][0]
        rear = row["rear"]["center"][0]
        width = front - rear
        rear_part = allowed & (xx < rear + .25 * width)
        front_part = allowed & (xx > rear + .84 * width)
        boxes.append({
            "frame": i, "rear_median_luma_delta": round(float(np.median(change[rear_part])), 3) if rear_part.any() else None,
            "front_median_luma_delta": round(float(np.median(change[front_part])), 3) if front_part.any() else None,
            "rear_sample_count": int(rear_part.sum()), "front_sample_count": int(front_part.sum()),
        })
    deltas = [cv2.resize(data, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for data in shift]
    scopes = [cv2.resize(data.astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) for data in support]
    for prior, current, old, new, (x, y) in zip(deltas[:-1], deltas[1:], scopes[:-1], scopes[1:], lookups, strict=True):
        close = cv2.remap(prior, x, y, cv2.INTER_LINEAR)
        shared = (new != 0) & (cv2.remap(old, x, y, cv2.INTER_NEAREST) != 0)
        if np.count_nonzero(shared) >= 36:
            heatmap.append(float(np.percentile(np.abs(current[shared] - close[shared]), 90)))
    return shift, {"guide_sha256": meta["controls_sha256"], "road_and_component_changed_pixels": drift,
                   "road_guard_pixels_all_frames": int(np.count_nonzero(road)),
                   "motion_compensated_p90_threshold": "P95 across supported consecutive frames of P90 per-pixel luma error in added light",
                   "motion_compensated_p90_consecutive_pair_count": len(heatmap),
                   "motion_compensated_p90_consecutive_pair_p95": round(float(np.percentile(heatmap, 95)), 3) if heatmap else None,
                   "positions": [boxes[i] for i in (36, 64, 84, 104, 134, 143)]}


def illustrative(path, original, differences):
    width, height = 1130, 616
    canvas = Image.new("RGB", (width, height), "#132331")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 28)
    font = ImageFont.truetype(FONT, 18)
    draw.text((16, 10), "三种方向补光的变化位置", font=title, fill="#f4f8fc")
    draw.text((16, 54), "橙色越亮表示新增亮度越高，颜色只用于示意。光学件和接地下的地面沿用原画面。", font=font, fill="#b9cfdf")
    rows = ("tail-soft", "hood-focus", "top-soft")
    for j, index in enumerate((36, 104, 134)):
        x = 16 + 370 * j
        draw.text((x, 83), f"{index / 24.:.2f} 秒", font=font, fill="#f4f8fc")
        changed = np.maximum.reduce(tuple(differences[key][index] for key in rows))
        sy, sx = np.nonzero(changed >= 1.0)
        box = (max(0, int(sx.min() - 25)), max(0, int(sy.min() - 26)),
               min(original.shape[2], int(sx.max() + 27)), min(original.shape[1], int(sy.max() + 17)))
        for row, key in enumerate(rows):
            y = 109 + row * 169
            delta = np.clip(differences[key][index] / 31., 0., .92)
            frame = np.rint(original[index] * (1. - delta[..., None]) + np.array([255, 117, 39]) * delta[..., None])
            img = Image.fromarray(frame.astype(np.uint8)).crop(box)
            img.thumbnail((353, 125), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, y))
            name = next(order[-1] for order in ORDERS if order[0] == key)
            draw.text((x, y + 130), name, font=font, fill="#b9cfdf")
    canvas.save(path, quality=93, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Expected the exact original camera and editing grid.")
    cv2.setNumThreads(2)
    actual = high.read(SOURCE)
    poses = json.loads((WHEELS / "poses.json").read_text())
    if poses["source_sha256"] != FROZEN_MASTER[1]:
        raise ValueError("Expected the original near-ground reference wheel tracks.")
    poses = poses["frames"]
    road = projected_road(poses, footprints(actual.shape[1:3]))
    lookups = motion_links(actual)
    differences, results = {}, {}
    for name, *_ in ORDERS:
        differences[name], results[name] = variation_checks(args.work / name, actual, poses, road, lookups)
    illustrative(args.work / "direction-audit.jpg", actual, differences)
    dump(args.work / "motion-and-protection.json", results)
    print(json.dumps({k: {f: data for f, data in row.items() if f not in ("positions", "guide_sha256")}
                      for k, row in results.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
