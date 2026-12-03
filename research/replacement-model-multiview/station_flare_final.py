"""Reconstruct isolated residual flashes on the delivered station replacement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from station_flare_recovery import feature_image, fuse, ground_points, mapper
from station_model import (
    COUNT, DELIVERY, FONT, WORK, audio_bytes, digest, high, rgb_output,
)

LOCAL = WORK.parent
# Event spans and generous support boxes are observations from the delivered
# video. The source-confirmed anomaly detection defines the actual pixel mask.
# Reference frames are from the same shot and chosen separately by layer.
EVENTS = (
    (0, 4, (271, 301, 537, 384), (6, 9)),
    (13, 17, (32, 213, 334, 384), (12, 18)),
    (17, 23, (0, 0, 459, 182), (12, 25)),
    (19, 23, (0, 284, 222, 384), (18, 24)),
    (27, 33, (325, 167, 576, 384), (25, 39)),
    (32, 38, (0, 0, 228, 175), (26, 40)),
    (33, 39, (110, 137, 545, 384), (27, 40)),
    (39, 46, (340, 0, 576, 205), (36, 47)),
    (47, 54, (0, 0, 315, 187), (46, 57)),
    (60, 66, (324, 0, 576, 384), (58, 67)),
    (64, 71, (115, 277, 420, 384), (62, 76)),
    (67, 77, (0, 0, 476, 201), (65, 79)),
    (69, 76, (10, 187, 224, 384), (60, 79)),
    (81, 90, (0, 144, 498, 384), (80, 92)),
    (99, 105, (0, 0, 266, 208), (98, 106)),
    (104, 112, (123, 152, 527, 384), (101, 113)),
    (103, 106, (29, 3, 267, 146), (100, 107)),
    (131, 135, (100, 0, 518, 186), (125, 139)),
    (127, 135, (19, 200, 334, 384), (123, 138)),
    (133, 138, (336, 0, 576, 233), (124, 141)),
)
SAMPLES = (
    (0, (306, 280, 514, 384), "开头粉色路面"),
    (15, (43, 181, 334, 384), "黄白路面和后轮"),
    (36, (125, 183, 526, 384), "车身及路面白闪"),
    (50, (0, 0, 299, 185), "树冠黄斑"),
    (62, (356, 157, 547, 382), "前轮蓝斑"),
    (72, (24, 173, 207, 361), "后轮蓝斑"),
    (86, (0, 149, 502, 384), "路面和车侧过曝"),
    (108, (182, 169, 471, 384), "4.50 秒路面白绿斑"),
    (130, (29, 177, 326, 383), "后轮残蓝"),
    (136, (374, 0, 576, 225), "右边树冠橙斑"),
)


def lab_image(rgb):
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def low_frequency(image):
    return cv2.GaussianBlur(image, (0, 0), 7.)


def scale(image, floor, span):
    return np.clip((image - floor) / span, 0., 1.)


def support_box(box):
    left, top, right, bottom = box
    mask = np.zeros((DELIVERY[1], DELIVERY[0]), dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    return mask


def local_weights(before, expected, source, expected_source, support, matte):
    actual = low_frequency(before) - low_frequency(expected)
    mother = low_frequency(source) - low_frequency(expected_source)
    actual_chroma = np.linalg.norm(actual[:, :, 1:], axis=2)
    mother_chroma = np.linalg.norm(mother[:, :, 1:], axis=2)
    road = (np.arange(DELIVERY[1])[:, None] >= 298) & (matte < .04)
    car = matte > .55
    shadow = road & (expected[:, :, 0] < 142)
    source_energy = np.maximum(scale(mother_chroma, 7., 10.), scale(mother[:, :, 0], 11., 19.))
    discrepancy = np.where(road, np.maximum(scale(actual_chroma, 2.6, 9.), scale(actual[:, :, 0], 7., 11.)),
                           np.maximum(scale(actual_chroma, 8., 13.), scale(actual[:, :, 0], 12., 19.)))
    pulse = np.minimum(source_energy, discrepancy) * support
    count, image, stats, _ = cv2.connectedComponentsWithStats(
        (pulse > .36).astype(np.uint8), connectivity=8,
    )
    substantial = (stats[:, cv2.CC_STAT_AREA] >= 57) & (np.arange(count) > 0)
    connected = substantial[image].astype(np.uint8)
    nearby = cv2.dilate(connected, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    signal = np.maximum(pulse, scale(actual[:, :, 0], 9., 15.) * scale(mother[:, :, 0], 10., 16.)) * nearby
    edge = np.clip(cv2.distanceTransform(support, cv2.DIST_L2, 3) / 7., 0, 1)
    weight = (np.minimum(cv2.GaussianBlur(signal, (0, 0), 2.7) * 1.68, 1.) * edge).astype(np.float32)
    weight[weight < .095] = 0.
    # A neutral dark contact shadow can receive chroma recovery while its
    # lightness and texture stay exactly sourced from the current frame.
    brightness = weight * scale(actual[:, :, 0], 0., 9.) * (~shadow | (actual[:, :, 0] > 22))
    flash_clip = (np.maximum(before[:, :, 0] - expected[:, :, 0], 0) *
                  scale(source[:, :, 0] - expected_source[:, :, 0], 10., 20.))
    texture = weight * scale(flash_clip, 12., 30.)
    texture *= np.where(road & ~shadow, .94, np.where(car, .17, .38))
    return weight, brightness, texture


def correction(actual, expected, chroma, brightness, texture):
    low_delta = low_frequency(expected) - low_frequency(actual)
    changes = low_delta * chroma[..., None]
    changes[:, :, 0] = low_delta[:, :, 0] * brightness
    temporal_texture = (expected - actual) - low_delta
    changes += np.clip(temporal_texture, -43., 43.) * texture[..., None]
    return changes


def compare_picture(path, mother, before, after, masks):
    paper = Image.new("RGB", (1188, 120 + 182 * len(SAMPLES)), "#111c24")
    draw = ImageDraw.Draw(paper)
    large = ImageFont.truetype(FONT, 25)
    small = ImageFont.truetype(FONT, 16)
    draw.text((20, 10), "整车替换样片 · 原镜头闪斑的局部恢复", font=large, fill="white")
    draw.text((20, 47), "同一机位邻帧配准恢复，保留替换车轮廓和原片声音。右栏是 CPU 修复候选。",
              font=small, fill="#9ed5da")
    for row, (frame, crop, clue) in enumerate(SAMPLES):
        top = 90 + row * 182
        draw.text((20, top), f"{frame / 24:.3f} 秒  {clue}  ·  全帧修复区 {masks[frame].mean() * 100:.2f}%",
                  font=small, fill="#aee9ea")
        for col, (series, title) in enumerate(((mother, "原 H3 母版"), (before, "上轮 Hypit 结果"), (after, "本轮候选"))):
            left = 20 + col * 392
            image = Image.fromarray(series[frame]).crop(crop)
            image.thumbnail((365, 128), Image.Resampling.LANCZOS)
            draw.text((left, top + 25), title, font=small, fill="#e6edf1")
            paper.paste(image, (left, top + 47))
    paper.save(path, quality=94, subsampling=0)


def run(source, controls, out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    receipt_file = source / "delivery/delivery.json"
    receipt = json.loads(receipt_file.read_text())
    original_video = source / "delivery/master.mp4"
    previous_video = source / "delivery/replacement.mp4"
    if digest(original_video) != receipt["master"]["file_sha256"] or digest(previous_video) != receipt["variant"]["file_sha256"]:
        raise ValueError("Source video differs from the Hypit receipt.")
    if audio_bytes(original_video) != audio_bytes(previous_video):
        raise ValueError("Source and replacement must share the original decoded PCM.")
    mother, actual = high.read(original_video), high.read(previous_video)
    with np.load(controls, allow_pickle=False) as arrays:
        matte = arrays["matte"]
    if mother.shape != actual.shape or len(actual) != COUNT or actual.shape[:3] != matte.shape:
        raise ValueError("Source timeline does not match the controls.")
    features = [feature_image(frame) for frame in mother]
    wheels = ground_points()
    scopes = [support_box(event[2]) for event in EVENTS]
    repaired = actual.copy()
    masks = np.zeros(matte.shape, dtype=bool)
    metrics = []
    for f in range(COUNT):
        active = [i for i, (start, end, _, _) in enumerate(EVENTS) if start <= f <= end]
        if not active:
            continue
        current = lab_image(actual[f])
        original = lab_image(mother[f])
        strengths = np.zeros(matte[f].shape, dtype=np.float32)
        replacement = np.zeros(current.shape, dtype=np.float32)
        expected_rgb = actual[f].copy()
        registrations = []
        for index in active:
            support = scopes[index]
            anchors = EVENTS[index][3]
            matches, ref_original, ref_actual = [], [], []
            for anchor in anchors:
                transform, inliers = mapper(features, f, anchor, support > 0, matte[anchor], wheels)
                ref_original.append(transform(mother[anchor], mother[f]))
                ref_actual.append(transform(actual[anchor], actual[f]))
                matches.append([max(value, 1) for value in inliers])
            phase = float(np.clip((f - anchors[0]) / (anchors[1] - anchors[0]), 0., 1.))
            goal_rgb = fuse(ref_actual, phase, matches, matte[f])
            goal = lab_image(goal_rgb)
            goal_original = lab_image(fuse(ref_original, phase, matches, matte[f]))
            chroma, brightness, texture = local_weights(current, goal, original, goal_original, support, matte[f])
            winner = chroma > strengths
            replacement[winner] = correction(current, goal, chroma, brightness, texture)[winner]
            expected_rgb[winner] = np.rint(goal_rgb[winner]).clip(0, 255).astype(np.uint8)
            strengths[winner] = chroma[winner]
            if winner.any():
                registrations.append({"anchors": anchors, "feature_inliers": matches, "pixels": int(winner.sum())})
        changed = strengths > 0
        if not changed.any():
            continue
        image = cv2.cvtColor(np.rint(current + replacement).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        repaired[f, changed] = image[changed]
        masks[f] = changed
        def mae(frame):
            return round(float(np.mean(np.abs(frame[changed].astype(np.float32) - expected_rgb[changed]))), 3)
        metrics.append({"frame": f, "second": f / 24, "pixels": int(changed.sum()),
                        "neighbor_mae_before_after": [mae(actual[f]), mae(repaired[f])],
                        "registrations": registrations})
    if not metrics or np.any(repaired[~masks] != actual[~masks]):
        raise ValueError("Correction escaped its supported pixel mask.")
    video = out / "station-flare-final-candidate.mp4"
    rgb_output(video, repaired, original_video)
    if audio_bytes(video) != audio_bytes(original_video):
        raise ValueError("The correction changed the original audio.")
    compare_picture(out / "station-flare-final-comparison.jpg", mother, actual, repaired, masks)
    np.savez_compressed(out / "station-flare-final-mask.npz", mask=masks)
    proof = {
        "source_hypit_receipt_sha256": digest(receipt_file),
        "source_video_sha256": digest(previous_video),
        "video_file_sha256": digest(video),
        "frames": int(len(repaired)),
        "checked_event_spans": EVENTS,
        "changed_frames": len(metrics),
        "area_mean_pmax_percent": [float(masks.mean() * 100), float(masks.mean(axis=(1, 2)).max() * 100)],
        "decoded_original_pcm_identical": True,
        "pixel_changes_outside_masks_before_encoding": 0,
        "mean_registered_neighbor_mae_before_after": np.mean([m["neighbor_mae_before_after"] for m in metrics], axis=0).tolist(),
        "metrics": metrics,
    }
    (out / "station-flare-final-receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LOCAL / "actual-flare-repaired")
    parser.add_argument("--controls", type=Path, default=WORK / "controls.npz")
    parser.add_argument("--out", type=Path, default=LOCAL / "flare-final")
    args = parser.parse_args()
    run(args.source, args.controls, args.out)
