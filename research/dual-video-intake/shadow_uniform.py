"""Calibrate shadow paint chroma with one continuous exposure rule for the full shot."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PANELS = runpy.run_path(str(HERE / "front_panels.py"))
CASE, PAINT, FOREST, DELIVERY = (PANELS[k] for k in ("CASE", "PAINT", "FOREST", "DELIVERY"))
ROOT = CASE["ROOT"]
BASE = PANELS["WORK"]
WORK = ROOT / ".runtime/dual-intake-shadow"
BEFORE = HERE / "media/external-front-panels-latent.mp4"
FILENAME = "external-front-panels-shadow-uniform.mp4"
LUMA = FOREST.LUMA
FRAMES = CASE["FRAMES"]
SHADOW_MIN, SHADOW_MAX = 13., 42.
RIDGE_MIN, RIDGE_MAX = 2.5, 10.
MAX_BOOST = .62
MARK = 15.
RED = np.array([1., -.5, -.5], np.float32)


def limit_rgb_addition(base, increment):
    room = np.where(increment >= 0, 255. - base, base)
    fraction = np.min(room / np.maximum(np.abs(increment), 1.e-6), axis=-1)
    return np.clip(fraction, 0., 1.)[..., None] * increment


def shadow_guide(source, base_guide, alpha):
    """Keep luma and reflective ridges while increasing red response in diffuse shadows."""
    corrected = np.empty_like(source)
    for i, (frame, guide, matte) in enumerate(zip(source, base_guide, alpha, strict=True)):
        original = frame.astype(np.float32)
        guide = guide.astype(np.float32)
        y = original @ LUMA
        weight = cv2.GaussianBlur(matte, (0, 0), 4.2)
        local = np.divide(cv2.GaussianBlur(y * matte, (0, 0), 4.2), weight,
                          out=y.copy(), where=weight > .06)
        dark = 1. - FOREST.smooth(y, SHADOW_MIN, SHADOW_MAX)
        ridge = FOREST.smooth(y - local, RIDGE_MIN, RIDGE_MAX)
        factor = MAX_BOOST * dark * (1. - ridge) * matte
        shift = PANELS["chroma"](guide - original) * factor[..., None]
        corrected[i] = np.rint(guide + limit_rgb_addition(guide, shift))
    if not np.array_equal(corrected[alpha == 0], source[alpha == 0]):
        raise ValueError("Shadow calibration escaped the locked paint mask.")
    return corrected


def input_arrays():
    source = PANELS["read"](WORK / "source.mp4")
    with np.load(WORK / "scope.npz", allow_pickle=False) as data:
        alpha = data["alpha"].astype(np.float32)
        zones = tuple(data[key] for key in ("lamps", "badges", "intakes", "parts"))
    return source, alpha, zones


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("source.mp4", "scope.npz"):
        shutil.copy2(BASE / name, WORK / name)
    for name in ("neutral-encode", "neutral-decode"):
        shutil.copytree(BASE / name, WORK / name, dirs_exist_ok=True)
    source, alpha, _ = input_arrays()
    initial = PANELS["material"](source, alpha)
    guide = shadow_guide(source, initial, alpha)
    small = np.stack([cv2.resize(frame, (384, 256), interpolation=cv2.INTER_AREA) for frame in guide])
    FOREST.cropped_input(WORK / "guide.mp4", small)


def export():
    source, alpha, zones = input_arrays()
    before = PANELS["read"](BEFORE)
    base = PANELS["material"](source, alpha)
    guide = shadow_guide(source, base, alpha)
    neutral = FOREST.from_cpu(WORK / "neutral-decode/hero.mp4").astype(np.float32)
    decoded = FOREST.from_cpu(WORK / "edited-decode/hero.mp4").astype(np.float32)
    adjusted, ablated, gain = PANELS["compose"](source, guide, alpha, decoded - neutral, light_reference=base)
    path, receipt = PANELS["deliver"](adjusted, WORK, FILENAME, BEFORE)
    after = PANELS["read"](path)
    report = PANELS["audit"](source, before, after, ablated, alpha, *zones)
    lamps, badges, intakes, parts = zones
    guard = lamps | badges | intakes
    if not np.array_equal(adjusted[guard], source[guard]):
        raise ValueError("The pre-encoding optical or trim protection changed.")
    prior_report = PAINT.load(HERE / "front-panels-results.json")
    red_history = [float(np.median(((after[i].astype(np.float32) - source[i]) @ RED)[parts[i, 3]]))
                   for i in range(FRAMES)]
    prior_history = [float(np.median(((before[i].astype(np.float32) - source[i]) @ RED)[parts[i, 3]]))
                     for i in range(FRAMES)]
    luma_mae = [float(np.abs((b[matte >= .85].astype(np.float32) - a[matte >= .85]) @ LUMA).mean())
                for a, b, matte in zip(before, after, alpha, strict=True)]
    prior_rgb = PANELS["read"](BASE / "hypit-panel-delivery/painted-rgb.mp4")
    left = parts[-1, 3]
    final_frame = {
        "zero_based_index": FRAMES - 1,
        "pts_seconds": (FRAMES - 1) / CASE["FPS"],
        "source_luma_p50": round(float(np.median((source[-1] @ LUMA)[left])), 4),
        "paint_samples": int(left.sum()),
        "before_pre_hypit_red_p50": float(np.median((prior_rgb[-1].astype(np.float32)-source[-1])[left] @ RED)),
        "before_red_p50": float(np.median((before[-1].astype(np.float32)-source[-1])[left] @ RED)),
        "after_red_p50": red_history[-1],
        "after_without_native_delta_red_p50": float(np.median((ablated[-1].astype(np.float32)-source[-1])[left] @ RED)),
    }
    shadow = report["lighting"]
    checks = {
        "all_five_panels_all_144_frames": all(v["colored_frames"] == FRAMES for v in report["panels"].values()),
        "decoded_audio_matches_before": receipt["decoded_pcm_sha256"] == prior_report["delivery"]["decoded_pcm_sha256"],
        "protected_neighborhood_mae_p95_under_2_7": max(report["protected_rgb_mae_p95"].values()) <= 2.7,
        "luma_trend_r_above_0_99": shadow["luma_trend_r"] >= .99,
        "shadow_texture_r_above_0_89": shadow["shadow_luma_texture_r_p50"] >= .89,
        "previous_luma_mae_p95_under_1": np.percentile(luma_mae, 95) <= 1.,
        "same_144_frame_clock": len(DELIVERY.picture_frames(CASE["FFMPEG"], path, CASE["FPS"], FRAMES)) == FRAMES,
        "native_delta_contributes_to_tail": final_frame["after_red_p50"] > final_frame["after_without_native_delta_red_p50"],
    }
    final_image(source, before, after, left)
    PAINT.save(WORK / "shadow-uniform-results.json", report | {
        "checks": {key: bool(value) for key, value in checks.items()},
        "threshold": MARK,
        "left_bumper_red_p50_by_frame": {"before": prior_history, "after": red_history},
        "before_after_paint_luma_mae_p95": round(float(np.percentile(luma_mae, 95)), 5),
        "rule": {"max_chroma_increment": MAX_BOOST,
                 "original_luma_transition_codes": [SHADOW_MIN, SHADOW_MAX],
                 "local_highlight_suppression_codes": [RIDGE_MIN, RIDGE_MAX],
                 "uses_frame_indices": False, "native_composition_gain": gain},
        "last_frame": final_frame,
        "source_sha256": FOREST.digest(WORK / "source.mp4"), "before_sha256": FOREST.digest(BEFORE),
        "scope_sha256": FOREST.digest(WORK / "scope.npz"),
        "rank3": PAINT.load(WORK / "rank3.json"),
        "new_vae_jobs": {k: PAINT.load(WORK / k / "receipt.json") for k in ("guide-encode", "edited-decode")},
        "hypit": receipt,
    })
    print("Checks:", checks, "Final:", final_frame, flush=True)
    if not all(checks.values()):
        raise ValueError(f"Shadow calibration did not qualify: {checks}")


def final_image(source, before, after, zone):
    ys, xs = np.nonzero(zone)
    left, top, bottom = int(xs.min()), int(ys.min()), int(ys.max())
    front = (left-32, top-103, left+301, bottom+20)
    close = (left-14, top-47, int(xs.max())+61, bottom+11)
    w, first, second, header = 420, 214, 240, 31
    board = Image.new("RGB", (3*w, first+second+2*header), "#102531")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    for i, (label, frame) in enumerate(zip(("Original", "Before", "After"), (source[-1], before[-1], after[-1]), strict=True)):
        plate = Image.fromarray(frame)
        full_crop = plate.crop(front)
        scale = min(w / full_crop.width, first / full_crop.height)
        full_crop = full_crop.resize((round(full_crop.width * scale), round(full_crop.height * scale)),
                                       Image.Resampling.LANCZOS)
        board.paste(full_crop, (i*w + (w-full_crop.width)//2, header))
        close_crop = plate.crop(close)
        scale = min(w / close_crop.width, second / close_crop.height)
        close_crop = close_crop.resize((round(close_crop.width * scale), round(close_crop.height * scale)),
                                        Image.Resampling.LANCZOS)
        board.paste(close_crop, (i*w + (w-close_crop.width)//2, 2*header+first))
        draw.text((i*w+8, 8), f"{label} | Frame 144 | 5.958 s", fill="white", font=font)
        delta = (frame.astype(np.float32) - source[-1])[zone] @ RED
        text = "Left headlight and bumper" if i == 0 else f"Left bumper red response: {np.median(delta):.1f} / 15.0"
        draw.text((i*w+8, header+first+7), text, fill="white", font=font)
    board.save(WORK / "external-shadow-last-frame.jpg", quality=97, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "native", "export"))
    step = parser.parse_args().step
    if step == "native":
        PANELS["native"](WORK)
    else:
        {"prepare": prepare, "export": export}[step]()
