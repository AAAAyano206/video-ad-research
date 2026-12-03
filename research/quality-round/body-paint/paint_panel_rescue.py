"""Refine tracked paint separately in luminance and material chroma."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from paint_temporal import (BASE, WORK, apply_chromatic_shift, format_trial, lossless,
                            paint_flow, panel_mask, quality, render)


def restore_door_contrast(pixels, light, track, alpha):
    patch = quality.retake.track(pixels, track) @ render.REF.LUMA
    neutral = quality.retake.track(light, track) @ render.REF.LUMA
    center = np.median(patch, axis=(1, 2))
    patch_levels = np.percentile(patch, [10, 90], axis=(1, 2))
    neutral_levels = np.percentile(neutral, [10, 90], axis=(1, 2))
    retained = (patch_levels[1] - patch_levels[0]) / np.maximum(neutral_levels[1] - neutral_levels[0], 1.)
    raw_gain = np.clip(.94 / np.maximum(retained, .4) - 1., 0., .22)
    gain = cv2.GaussianBlur(raw_gain[None, :], (7, 1), 1.4)[0]
    weight = np.minimum(1.28 * alpha, 1.) * panel_mask(track, alpha)
    result = np.empty_like(pixels)
    for i, picture in enumerate(pixels):
        value = picture @ render.REF.LUMA
        delta = np.clip((value - center[i]) * gain[i], -5.4, 5.4) * weight[i]
        result[i] = np.rint(np.clip(picture + delta[..., None], 0, 255)).astype(np.uint8)
    return result, float(np.max(gain))


def stabilize_door_midpoint(pixels, light, track, alpha):
    edit = quality.retake.track(pixels, track) - quality.retake.track(light, track)
    midpoint = np.median(edit @ render.REF.LUMA, axis=(1, 2))
    smooth = cv2.GaussianBlur(midpoint[None, :], (5, 1), .88)[0]
    step = np.clip(.85 * (smooth - midpoint), -1.35, 1.35)
    mask = panel_mask(track, alpha) * np.minimum(1.24 * alpha, 1.)
    output = np.empty_like(pixels)
    for i, picture in enumerate(pixels):
        updated = picture + (step[i] * mask[i])[..., None]
        output[i] = np.rint(np.clip(updated, 0, 255)).astype(np.uint8)
    return output, float(np.max(np.abs(step)))


def steady_hood(pixels, reference, alpha, probes, direction, passes):
    color = direction - direction @ render.REF.LUMA
    chroma_changes = 0.
    for _ in range(passes):
        project = (pixels.astype(np.float32) - reference) @ direction
        projected = pixels.copy()
        for frame, (y, x, maps) in probes.items():
            driver = [cv2.remap(project[i], mx, my, cv2.INTER_LINEAR)[0]
                      for i, (mx, my) in zip((frame-1, frame+1), maps, strict=True)]
            deviation = .5 * (driver[0] + driver[1]) - project[frame, y, x]
            correction = np.clip(.67 * deviation, -5., 5.)
            local = np.zeros(alpha.shape[1:], np.float32)
            confidence = np.zeros_like(local)
            local[y, x] = correction
            confidence[y, x] = 1.
            blurred = cv2.GaussianBlur(local, (0, 0), .82)
            reliable = cv2.GaussianBlur(confidence, (0, 0), .82)
            dose = blurred / np.maximum(reliable, .68) * alpha[frame]
            chroma_changes = max(chroma_changes, float(np.max(np.abs(dose))))
            update = apply_chromatic_shift(pixels[frame].astype(np.float32), dose, color)
            projected[frame] = np.rint(np.clip(update, 0, 255)).astype(np.uint8)
        pixels = projected
    return pixels, chroma_changes


def run(ids, label, crf, passes, midpoint):
    base = WORK / ("paint-panel-rescue-v1" if midpoint else "paint-panel3-crf1")
    work = WORK / ("paint-panel-rescue-" + label)
    decoded = work / "decoded"
    decoded.mkdir(parents=True, exist_ok=True)
    for name in ("basis", "basis.json"):
        dest = work / name
        if not dest.exists():
            dest.symlink_to(BASE / name)
    native = quality.retake.read(base / "decoded/receipts.json")
    published = quality.retake.read(BASE / "delivery/delivery.json")
    basis = quality.retake.read(work / "basis.json")
    source = {row["id"]: row for row in native["orders"]}
    if len(set(ids)) != len(ids) or not set(ids) <= set(source):
        raise ValueError("Every request requires one verified previous panel output")

    _, allowed, _, _ = paint_flow(False)
    original, guide = quality.baseline_source(quality.RED)
    tracks = guide[1]
    hood_probes = None if midpoint else quality.motion_probes(original.pictures, tracks)["hood"]
    method = render.digest(Path(__file__).resolve())
    rows = []
    for key in ids:
        start = time.monotonic()
        row = dict(source[key])
        parent = base / "decoded" / f"{key}.mp4"
        if render.digest(parent) != row["source_sha256"]:
            raise ValueError(f"{key}: prior refined input drift")
        light_id = row["light_id"]
        component = "neutral" if light_id == "neutral" else "light-" + light_id
        reference = BASE / "basis" / component / "reference.mp4"
        if render.digest(reference) != basis["encodes"][component]["input_sha256"]:
            raise ValueError(f"{key}: lighting reference drift")
        pictures, light = render.high.read(parent), render.high.read(reference)
        direction, _ = quality.color_direction(row["paint_id"])
        if midpoint:
            candidate, midpoint_shift = stabilize_door_midpoint(pictures, light, tracks["door"], allowed)
            gain, change = 0., 0.
        else:
            candidate, gain = restore_door_contrast(pictures, light, tracks["door"], allowed)
            candidate, change = steady_hood(candidate, light, allowed, hood_probes, direction, passes)
            midpoint_shift = 0.
        if np.any(candidate[allowed == 0] != pictures[allowed == 0]):
            raise ValueError("A correction escaped supported paint")
        target = decoded / parent.name
        lossless(target, candidate)
        if format_trial.rgb_bytes(target) != candidate.tobytes():
            raise ValueError("RGB staging changed decoded pictures")
        output = render.digest(target)
        row["motion_chroma_refinement"] = {
            "algorithm": ("tracked door luminance midpoint pulse control" if midpoint
                          else "tracked door quantile contrast and HD synchronized hood pigment residual"),
            "before_sha256": row["source_sha256"], "source_sha256": output,
            "chroma_delta_max_rgb_levels": round(change, 6), "door_max_shadow_highlight_gain":round(gain, 6),
            "door_midpoint_shift_max_rgb_levels":round(midpoint_shift, 6),
            "outside_mask_changed_pixels_pre_encode": 0, "new_vae_jobs": 0,
            "new_h3_generations": 0, "wall_s": round(time.monotonic()-start, 3),
            "hood_passes": 0 if midpoint else passes,
        }
        row["source_sha256"] = output
        row["method_sha256"] = method
        rows.append(row)
        print(key, row["motion_chroma_refinement"], flush=True)
    for row in published["variants"]:
        if row["id"] in ids:
            row["delivery_crf"] = crf
    render.dump(decoded / "receipts.json", native | {"orders":rows})
    format_trial.export(work, ids, published)
    format_trial.score(work, ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--crf", type=int, choices=(0,1,2,4,8), default=1)
    parser.add_argument("--passes", type=int, choices=(0,1,2,3), default=2)
    parser.add_argument("--midpoint", action="store_true")
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum():
        parser.error("Use an alphanumeric label")
    run(args.ids, args.label, args.crf, args.passes, args.midpoint)
