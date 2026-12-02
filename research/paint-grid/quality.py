"""Screen final Hypit paint-grid exports against source tracks and a frozen red proof."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, product
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = spec_from_file_location("retake_quality", HERE.parent / "paint-retake/quality.py")
assert spec is not None and spec.loader is not None
retake = module_from_spec(spec)
spec.loader.exec_module(retake)
from review import LIGHT_IDS, MASTER_SHA256, PAINT_IDS, describe_video

FRESH = ROOT / ".runtime/fresh100"
RED = ROOT / ".runtime/paint-showcase/highres-hdri/gain-0.86/hypit-ab/delivery"
REFERENCE_HASHES = {
    "master.mp4": "559f1fccad04924058b318fca3b9087faa7d87b08374c29d6c2dec8b241e21ab",
    "variants/variant-001.mp4": "3d481ebecddafa11902e302c5bccb7cf12a549149f8e021d3559f3099cde9f4a",
    "variants/variant-002.mp4": "54198dc746a60458dc855dd2795a29228bef3ac24e0881888b15b0b288402540",
}
PCM_SHA256 = "5dc2ee94116b4db934a756f4c8c2569a1841c388a572f0585120ababe087a0fd"
WIDTH, HEIGHT, FRAMES, FPS = 576, 384, 144, 24
PALETTES = dict(zip(PAINT_IDS, (
    (188, 52, 45), (52, 108, 187), (51, 140, 110), (173, 114, 61),
    (143, 92, 157), (96, 106, 117), (190, 178, 156), (54, 135, 150),
    (212, 118, 52), (182, 130, 147),
), strict=True))
NEUTRAL_PAINTS = ("slate", "ivory")
PAINT_DELTA_FLOOR = 2.0
SCENE_DELTA_FLOOR = 2.0
MAX_SCENE_GUIDE_RGB_MAE = 2.0
TRACKS = (*retake.PAINT_REGIONS, *retake.GUARD_REGIONS)


def read_orders(path: Path, selected: list[str] | None):
    document = retake.read(path)
    if document.get("master_sha256") != MASTER_SHA256:
        raise ValueError("Orders do not identify the frozen H3 silver master")
    orders = document["orders"]
    expected = {(paint, light): f"variant-{index:03d}"
                for index, (paint, light) in enumerate(product(PAINT_IDS, LIGHT_IDS), start=1)}
    actual = {(row["paint_id"], row["light_id"]): row["id"] for row in orders}
    if len(orders) != len(expected) or actual != expected:
        raise ValueError("Orders must describe the frozen one-to-one ten-paint × ten-light grid")
    wanted = set(selected) if selected else set(expected.values())
    if not wanted <= set(expected.values()) or (selected and len(selected) != len(wanted)):
        raise ValueError("Selected IDs must be distinct members of the frozen grid")
    return {row["id"]: row for row in orders if row["id"] in wanted}


def color_direction(paint: str) -> tuple[np.ndarray, float]:
    centered = np.array(PALETTES[paint], dtype=np.float32)
    centered -= centered.mean()
    norm = float(np.linalg.norm(centered))
    return centered / norm, norm


def stream_checks(clip) -> dict:
    video, audio = clip.stream, clip.audio
    return {
        "picture_cfr_576x384_144_at_24_fps_6s": (
            (video["width"], video["height"], video["codec_name"]) == (WIDTH, HEIGHT, "h264")
            and Fraction(video["avg_frame_rate"]) == FPS and len(clip.frames) == FRAMES
            and abs(float(video.get("start_time", "nan"))) < 1e-6
            and abs(float(video.get("duration", "nan")) - 6.) < 1e-6
        ),
        "original_pcm_48000_stereo_sample_exact": (
            audio["channels"] == 2 and audio["codec_name"] == "aac"
            and abs(float(audio.get("start_time", "nan"))) < 1e-6
            and abs(float(audio.get("duration", "nan")) - 6.) < 1e-3
            and clip.audio_samples_per_channel == 288000
            and clip.audio_sha256 == PCM_SHA256
        ),
    }


def box_gradient(array):
    return np.concatenate((
        np.diff(array, axis=1).reshape(len(array), -1),
        np.diff(array, axis=2).reshape(len(array), -1),
    ), axis=1)


def drift_limits(reference, allowance, floor):
    return max(floor, reference + allowance)


def compact_signature(tracks, keys):
    return np.concatenate([tracks[key][:, ::2, ::2, :] for key in keys], axis=1)


def scene_signature(pictures, boxes):
    # Spatial binning intentionally removes codec noise while preserving the tracked scene.
    return np.stack([
        np.concatenate([
            np.asarray(Image.fromarray(frame[y0:y1, x0:x1]).resize((8, 3), Image.Resampling.BOX))
            for x0, y0, x1, y1 in boxes
        ], axis=0)
        for frame in pictures
    ]).astype(np.float32)


def camera_track(pictures, boxes):
    # The frozen source boxes include the sky, coastline, and tarmac. Blur only
    # locally before searching native-pixel shifts so compression does not lead.
    pieces = []
    for x0, y0, x1, y1 in boxes:
        patch = pictures[:, y0-3:y1+3, x0-3:x1+3]
        gray = patch @ retake.LUMA
        blurred = (
            gray[:, 1:-1, 1:-1] * .5
            + (gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1]
               + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:]) * .125
        )
        pieces.append(blurred)
    return pieces


def camera_alignment(original, output):
    offsets = sorted(product(range(-2, 3), repeat=2), key=lambda point: (sum(map(abs, point)), point))

    def gradients(patches, dx, dy):
        values = []
        for panel in patches:
            height, width = panel.shape[1:]
            # The offsets move in native pixels. Sample the same textured coordinates in each panel.
            patch = panel[:, 2+dy:height-2+dy:3, 2+dx:width-2+dx:3]
            values.append(box_gradient(patch))
        return np.concatenate(values, axis=-1)

    source = gradients(original, 0, 0)
    scores = np.array([retake.cosine_rows(source, gradients(output, dx, dy)) for dx, dy in offsets])
    peaks = scores.argmax(axis=0)
    chosen = np.asarray(offsets)[peaks]
    # If 0-pixel and the best offset give essentially the same score, the native
    # offset is unresolved and is kept in the report separately.
    best_score = np.take_along_axis(scores, peaks[None], axis=0)[0]
    confidence = best_score - scores[0]
    credible = (np.abs(chosen).sum(axis=1) > 0) & (confidence > .006)
    return {
        "zero_native_pixel_shift_count": int(np.count_nonzero(peaks == 0)),
        "credible_nonzero_shift_frames": np.flatnonzero(credible).tolist(),
        "best_alignment_p05_gradient_cosine": retake.q(best_score, 5),
        "best_alignment_minimum_gradient_cosine": retake.q(best_score, 0),
        "best_native_shift_xy_per_frame": chosen.tolist(),
    }


def optical_metrics(original, result):
    origin_luma = original @ retake.LUMA
    result_luma = result @ retake.LUMA
    source_shape, candidate_shape = box_gradient(origin_luma), box_gradient(result_luma)
    topology = retake.cosine_rows(source_shape, candidate_shape)
    # Remove frame-wide exposure and white balance offsets for structure.
    delta = result - original
    centered = delta - np.median(delta, axis=(1, 2), keepdims=True)
    centered_mae = np.mean(np.abs(centered), axis=(1, 2, 3))
    raw_mae = np.mean(np.abs(delta), axis=(1, 2, 3))
    return {
        "luma_gradient_cosine_p05": retake.q(topology, 5),
        "luma_gradient_cosine_minimum": retake.q(topology, 0),
        "centered_rgb_mae_p95": retake.q(centered_mae, 95),
        "raw_rgb_mae_p95": retake.q(raw_mae, 95),
        "luma_gradient_cosine_per_frame": retake.series(topology),
        "centered_rgb_mae_per_frame": retake.series(centered_mae),
    }


def percentile_per_frame(values, percentile):
    return np.percentile(values, percentile, axis=(1, 2))


def paint_span(source, result, direction, threshold, scene_shift):
    source_luma, result_luma = source @ retake.LUMA, result @ retake.LUMA
    delta = result - source
    adjusted = delta - scene_shift[:, None, None, :]
    signed = adjusted @ direction
    brightness = np.median(adjusted @ retake.LUMA, axis=(1, 2))
    warm = np.median(adjusted[..., 0] - adjusted[..., 2], axis=(1, 2))
    chroma_coverage = (signed >= threshold).mean(axis=(1, 2)) * 100
    gain = np.median(signed, axis=(1, 2))
    expected_shade = percentile_per_frame(source_luma, 90) - percentile_per_frame(source_luma, 10)
    shade = percentile_per_frame(result_luma, 90) - percentile_per_frame(result_luma, 10)
    contrast = shade / np.maximum(expected_shade, 4)
    luma_flash = retake.flash_metrics(np.median(result_luma - source_luma, axis=(1, 2)), 2.5)
    reflection_flash = retake.flash_metrics(shade - expected_shade, 4.)
    saturation = (result.max(axis=-1) >= 251) | (result_luma <= 4)
    return {
        "coverage_p10_pct": retake.q(chroma_coverage, 10),
        "coverage_median_pct": retake.q(chroma_coverage),
        "coverage_per_frame_pct": retake.series(chroma_coverage),
        "signed_hue_gain_p10_rgb": retake.q(gain, 10),
        "light_compensated_luma_shift_per_frame": retake.series(brightness),
        "light_compensated_red_minus_blue_shift_per_frame": retake.series(warm),
        "paint_luma_span_p10_rgb": retake.q(shade, 10),
        "source_luma_span_retained_ratio_p10": retake.q(contrast, 10),
        "clipped_pixel_fraction_p95": retake.q(saturation.mean(axis=(1, 2)), 95),
        "color_flash": retake.flash_metrics(gain, 3.),
        "luma_flash": luma_flash,
        "reflection_flash": reflection_flash,
        "reflection_span_per_frame": retake.series(shade),
    }


def motion_probes(pictures, tracks):
    """Track only mutually consistent samples inside the source paint rectangles."""
    import cv2

    cv2.setNumThreads(2)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in pictures]

    def pair(frame):
        a, b = gray[frame:frame+2]
        return tuple(cv2.calcOpticalFlowFarneback(src, dst, None, .5, 4, 19, 4, 5, 1.2, 0)
                     for src, dst in ((a, b), (b, a)))

    probes = {name: {} for name in retake.PAINT_REGIONS}
    prior = pair(0)
    for frame in range(1, len(pictures)-1):
        following = pair(frame)
        for name, region in probes.items():
            x0, y0, x1, y1 = tracks[name][frame]
            y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            valid = np.ones_like(x, dtype=bool)
            neighbors = []
            for index, flow, reverse in ((frame-1, prior[1], prior[0]), (frame+1, following[0], following[1])):
                step = flow[y0:y1, x0:x1]
                mx, my = x + step[..., 0], y + step[..., 1]
                backward = cv2.remap(reverse, mx, my, cv2.INTER_LINEAR)
                lx, ly, hx, hy = tracks[name][index]
                valid &= ((np.linalg.norm(step + backward, axis=-1) < 1.15)
                          & (mx >= lx) & (mx < hx-1) & (my >= ly) & (my < hy-1))
                neighbors.append((mx, my))
            if np.count_nonzero(valid) >= 16:
                region[frame] = (
                    y[valid].astype(int), x[valid].astype(int),
                    [(mx[valid][None], my[valid][None]) for mx, my in neighbors],
                )
        prior = following
    return probes


def motion_second_difference(pictures, probes, *, frame_override=None, rgb=False):
    import cv2

    def picture(index):
        return frame_override[1] if frame_override and index == frame_override[0] else pictures[index]

    def signal(pixels):
        return pixels.astype(np.float32) if rgb else pixels @ retake.LUMA

    values = {}
    for region, points in probes.items():
        values[region] = {}
        for frame, (y, x, maps) in points.items():
            samples = [
                signal(cv2.remap(picture(index), mx, my, cv2.INTER_LINEAR)[0])
                for index, (mx, my) in zip((frame-1, frame+1), maps, strict=True)
            ]
            values[region][frame] = samples[0] - 2. * signal(picture(frame)[y, x]) + samples[1]
    return values


def motion_reflection_report(candidate, reference, *, direction=None):
    unit = "luma" if direction is None else "directional_rgb"
    summary = {}
    for region, frames in candidate.items():
        rows = []
        for frame, signal in frames.items():
            residual = signal - reference[region][frame]
            delta = np.abs(residual if direction is None else residual @ direction)
            rows.append({"frame": frame, "pixels": len(delta),
                         f"median_{unit}_second_difference": retake.q(delta),
                         f"p95_{unit}_second_difference": retake.q(delta, 95)})
        summary[region] = {"measured_triplets": len(rows), "per_frame": rows}
        if rows:
            for key in (f"median_{unit}_second_difference", f"p95_{unit}_second_difference"):
                summary[region][f"{key}_p95_across_frames"] = retake.q([row[key] for row in rows], 95)
                summary[region][f"{key}_maximum_frame"] = max(rows, key=lambda row: row[key])
    return summary


def motion_calibration(master, approved, tracks, probes):
    source = motion_second_difference(master, probes)
    result = motion_reflection_report(motion_second_difference(approved, probes), source)
    focus = 134
    door = probes["door"]
    controls = {}
    if focus in door:
        x0, y0, x1, y1 = tracks["door"][focus]
        original = next(row for row in result["door"]["per_frame"] if row["frame"] == focus)
        selected = {name: {focus: points[focus]} for name, points in probes.items() if focus in points}
        for role, end in (("whole_probe", x1), ("local_strip", x0 + (x1 - x0)//4)):
            injected = approved[focus].copy()
            pixels = injected[y0:y1, x0:end]
            pixels[:] = np.minimum(255, pixels.astype(np.uint16) + 24)
            changed = motion_second_difference(approved, selected, frame_override=(focus, injected))
            check = motion_reflection_report(changed, source)["door"]["per_frame"][0]
            ceiling = result["door"]["p95_luma_second_difference_maximum_frame"]["p95_luma_second_difference"]
            controls[role] = {
                "synthetic_brightness_increase_rgb_per_channel": 24,
                "approved_original_frame": original, "synthetic_frame": check,
                "above_approved_maximum_p95": check["p95_luma_second_difference"] > ceiling,
            }
    return {"approved_frozen_red": result, "synthetic_controls_only": controls,
            "binding": "source-motion aligned same-pixel edit-luma second difference; diagnostic only"}


def motion_reflection_checks(candidate, approved):
    """Calibrate both the persistent and worst spatial residual against the red proof."""
    spatial = "p95_luma_second_difference"
    result = {}
    for region in retake.PAINT_REGIONS:
        current, frozen = candidate[region], approved[region]
        available = current["measured_triplets"] == frozen["measured_triplets"] == FRAMES - 2
        result[region] = {
            "observed_triplets": current["measured_triplets"],
            "required_triplets": FRAMES - 2,
            "measured_triplet_coverage": current["measured_triplets"] / (FRAMES - 2),
            "approved_p95_across_frames": frozen.get(f"{spatial}_p95_across_frames"),
            "approved_maximum_frame_value": frozen.get(f"{spatial}_maximum_frame", {}).get(spatial),
            "triplet_coverage_meets_reference": available,
            "p95_within_approved_red": available and (
                current[f"{spatial}_p95_across_frames"] <= frozen[f"{spatial}_p95_across_frames"]
            ),
            "maximum_within_approved_red": available and (
                current[f"{spatial}_maximum_frame"][spatial] <= frozen[f"{spatial}_maximum_frame"][spatial]
            ),
        }
        checks = result[region]
        checks["pass"] = all(checks[name] for name in (
            "triplet_coverage_meets_reference", "p95_within_approved_red", "maximum_within_approved_red",
        ))
    return result


def motion_color_calibration(master, approved, tracks, probes, paints):
    source = motion_second_difference(master, probes, rgb=True)
    proof = motion_second_difference(approved, probes, rgb=True)
    references = {}
    for paint in sorted({"ruby", *paints}):
        direction, _ = color_direction(paint)
        references[paint] = motion_reflection_report(proof, source, direction=direction)

    focus = 134
    if focus not in probes["door"]:
        raise ValueError("The one-frame color calibration strip has no valid source motion")
    direction, _ = color_direction("ruby")
    x0, y0, x1, y1 = tracks["door"][focus]
    injected = approved[focus].copy()
    pixels = injected[y0:y1, x0:x0+(x1-x0)//4]
    shift = np.array((24, -6, -11), dtype=np.int16)
    target = pixels.astype(np.int16) + shift
    eligible = ((0 <= target) & (target <= 255)).all(axis=-1)
    pixels[eligible] = target[eligible].astype(np.uint8)
    selected = {"door": {focus: probes["door"][focus]}}
    changed = motion_second_difference(approved, selected, frame_override=(focus, injected), rgb=True)
    control = motion_reflection_report(changed, source, direction=direction)["door"]["per_frame"][0]
    original = next(row for row in references["ruby"]["door"]["per_frame"] if row["frame"] == focus)
    key = "p95_directional_rgb_second_difference"
    ceiling = references["ruby"]["door"][f"{key}_maximum_frame"][key]
    detected = control[key] > ceiling
    if not detected:
        raise ValueError("Motion color calibration did not detect the labelled one-frame equal-luma color pulse")
    return references, {
        "label": "Synthetic pulse within one-quarter of the door probe. Used only for diagnosis.",
        "frame": focus, "duration_seconds": 1 / FPS, "rgb_channel_deltas": shift.tolist(),
        "luma_delta_rgb_levels": float(shift @ retake.LUMA), "modified_unique_pixels": int(eligible.sum()),
        "approved_original_frame": original, "synthetic_frame": control,
        "approved_full_clip_maximum_p95": ceiling, "pulse_detected_above_approved_maximum": detected,
    }


def motion_color_checks(candidate, references, paint, legacy_paint, limits):
    spatial = "p95_directional_rgb_second_difference"
    result = {}
    for region, current in candidate.items():
        ruby, same_axis = (references[key][region] for key in ("ruby", paint))
        approved_p95 = min(ruby[f"{spatial}_p95_across_frames"], same_axis[f"{spatial}_p95_across_frames"])
        approved_max = min(ruby[f"{spatial}_maximum_frame"][spatial], same_axis[f"{spatial}_maximum_frame"][spatial])
        complete = current["measured_triplets"] == ruby["measured_triplets"] == same_axis["measured_triplets"] == FRAMES - 2
        legacy = legacy_paint[region]["color_flash"]
        legacy_max = limits["color_flash_max_rgb"][region]
        legacy_p95 = limits["color_flash_p95_rgb"][region]
        # An old percentile failure also needs the original flagged samples checked.
        active = min(legacy_max, legacy_p95) if legacy["p95_rgb"] > legacy_p95 else legacy_max
        trigger = np.abs(np.diff(legacy["gain_per_frame_rgb"], n=2))
        flagged = np.flatnonzero(trigger > active) + 1
        points = [{row["frame"]: row[spatial] for row in data["per_frame"]} for data in (current, ruby, same_axis)]
        comparisons = []
        for index in flagged:
            frame = int(index)
            values = [samples.get(frame) for samples in points]
            comparisons.append({"frame": frame, "legacy_second_difference_rgb": float(trigger[frame-1]),
                                "candidate_directional_rgb_p95": values[0],
                                "approved_red_directional_rgb_p95": values[1],
                                "approved_same_axis_directional_rgb_p95": values[2],
                                "pass": None not in values and values[0] <= min(values[1:])})
        result[region] = {
            "observed_triplets": current["measured_triplets"], "required_triplets": FRAMES - 2,
            "triplet_coverage_meets_reference": complete,
            "approved_p95_across_frames": approved_p95, "approved_maximum_frame_value": approved_max,
            "p95_within_both_reference_axes": complete and current[f"{spatial}_p95_across_frames"] <= approved_p95,
            "maximum_within_both_reference_axes": (
                complete and current[f"{spatial}_maximum_frame"][spatial] <= approved_max
            ),
            "legacy_flagged_frame_comparisons": comparisons,
        }
        checks = result[region]
        checks["pass"] = all(checks[key] for key in (
            "triplet_coverage_meets_reference", "p95_within_both_reference_axes", "maximum_within_both_reference_axes",
        )) and all(item["pass"] for item in comparisons)
    return result


def collect(clip, original, tracks, camera, scene_boxes, scene_source, paint, matched_light=None):
    target = {key: retake.track(clip.pictures, tracks[key]) for key in TRACKS}
    source_scene = scene_signature(clip.pictures, scene_boxes)
    # Median per-frame scene shift removes the intentional global warming or
    # cooling from the color proxy. It is a conservative first-order correction.
    scene_shift = np.median(source_scene - scene_source, axis=(1, 2))
    direction, chroma = color_direction(paint)
    threshold = min(10., max(3., chroma * .10))
    paint_source = original if matched_light is None else matched_light
    unmodeled_shift = scene_shift if matched_light is None else np.zeros_like(scene_shift)
    regions = {
        key: paint_span(paint_source[key], target[key], direction, threshold, unmodeled_shift)
        for key in retake.PAINT_REGIONS
    }
    return {
        "media": describe_video(clip),
        "decoded_rgb_frame_hash_list_sha256": hashlib.sha256("".join(clip.frames).encode()).hexdigest(),
        "color_direction_unit_rgb": retake.series(direction),
        "min_directional_paint_signal_rgb": threshold,
        "paint": regions,
        "guard": {key: optical_metrics(original[key], target[key]) for key in retake.GUARD_REGIONS},
        "camera": camera_alignment(camera, camera_track(clip.pictures, scene_boxes)),
        "scene_median_delta_rgb": retake.series(np.median(scene_shift, axis=0)),
    }, (compact_signature(target, retake.PAINT_REGIONS), source_scene)


def pair_distance(first, second, index):
    levels = np.abs(first[index] - second[index]).mean(axis=(1, 2, 3))
    return {"p10_rgb_mae": retake.q(levels, 10), "median_rgb_mae": retake.q(levels),
            "p90_rgb_mae": retake.q(levels, 90)}


def build_limits(proof):
    """Freeze tolerances from the established demo and validated retake thresholds."""
    paint, guard, camera = proof["paint"], proof["guard"], proof["camera"]
    return {
        "color_coverage_p10_pct": min(paint[key]["coverage_p10_pct"] for key in retake.PAINT_REGIONS) - 8.,
        "slate_darker_than_silver_p10_luma": 4.,
        "ivory_luma_floor_relative_to_silver_p10": -15.,
        "ivory_warm_gain_median_red_minus_blue": 3.,
        "ivory_brighter_than_slate_at_matched_light_p10": 12.,
        "color_flash_p95_rgb": {key: drift_limits(paint[key]["color_flash"]["p95_rgb"], .50, 3.)
                                for key in retake.PAINT_REGIONS},
        "color_flash_max_rgb": {key: drift_limits(paint[key]["color_flash"]["max_rgb"], 1., 4.)
                                for key in retake.PAINT_REGIONS},
        "luma_flash_p95_rgb": {key: drift_limits(paint[key]["luma_flash"]["p95_rgb"], .75, 2.25)
                               for key in retake.PAINT_REGIONS},
        "luma_flash_max_rgb": {key: drift_limits(paint[key]["luma_flash"]["max_rgb"], 1., 3.)
                               for key in retake.PAINT_REGIONS},
        "reflection_flash_p95_rgb": {key: drift_limits(paint[key]["reflection_flash"]["p95_rgb"], 1., 3.)
                                     for key in retake.PAINT_REGIONS},
        "reflection_flash_max_rgb": {key: drift_limits(paint[key]["reflection_flash"]["max_rgb"], 1.5, 5.)
                                     for key in retake.PAINT_REGIONS},
        "paint_retained_span_ratio_p10": {key: max(.50, paint[key]["source_luma_span_retained_ratio_p10"] - .15)
                                          for key in retake.PAINT_REGIONS},
        "paint_clipping_fraction_p95": {key: max(.06, paint[key]["clipped_pixel_fraction_p95"] + .035)
                                        for key in retake.PAINT_REGIONS},
        "guard_shape_p05": {key: guard[key]["luma_gradient_cosine_p05"] - .025 for key in retake.GUARD_REGIONS},
        "guard_centered_rgb_mae_p95": {key: guard[key]["centered_rgb_mae_p95"] + 2.
                                       for key in retake.GUARD_REGIONS},
        "guard_grade_residual_rgb_mae_p95": {key: guard[key]["raw_rgb_mae_p95"] + 2.
                                             for key in retake.GUARD_REGIONS},
        "camera_max_nonzero_shift_count": len(camera["credible_nonzero_shift_frames"]),
        "camera_min_p05_gradient_cosine": camera["best_alignment_p05_gradient_cosine"] - .05,
    }


def picture_checks(result, limits, order):
    checks, warnings = {}, []
    for name, stats in result["paint"].items():
        if order["paint_id"] in NEUTRAL_PAINTS:
            shift = np.asarray(stats["light_compensated_luma_shift_per_frame"])
            key = f"{name}_requested_neutral_tone"
            if order["paint_id"] == "slate":
                below = -shift < limits["slate_darker_than_silver_p10_luma"]
                checks[key] = retake.q(-shift, 10) >= limits["slate_darker_than_silver_p10_luma"]
            else:
                below = shift < limits["ivory_luma_floor_relative_to_silver_p10"]
                warm = np.asarray(stats["light_compensated_red_minus_blue_shift_per_frame"])
                checks[key] = (
                    retake.q(shift, 10) >= limits["ivory_luma_floor_relative_to_silver_p10"]
                    and retake.q(warm) >= limits["ivory_warm_gain_median_red_minus_blue"]
                )
                below |= warm < limits["ivory_warm_gain_median_red_minus_blue"]
            if not checks[key]:
                warnings.append({"check": key, "frames": np.flatnonzero(below).tolist()})
        else:
            key = f"{name}_requested_color_coverage"
            minimum = limits["color_coverage_p10_pct"]
            checks[key] = stats["coverage_p10_pct"] >= minimum
            if not checks[key]:
                frames = np.flatnonzero(np.asarray(stats["coverage_per_frame_pct"]) < minimum)
                warnings.append({"check": key, "frames": frames.tolist()})
        checks[f"{name}_reflection_luminance_span_retained"] = (
            stats["source_luma_span_retained_ratio_p10"] >= limits["paint_retained_span_ratio_p10"][name]
        )
        checks[f"{name}_paint_not_flat_clipped"] = (
            stats["clipped_pixel_fraction_p95"] <= limits["paint_clipping_fraction_p95"][name]
        )
        for feature in ("color_flash", "luma_flash", "reflection_flash"):
            p95, maximum = limits[f"{feature}_p95_rgb"][name], limits[f"{feature}_max_rgb"][name]
            summary = stats[feature]
            checks[f"{name}_{feature}_temporal"] = summary["p95_rgb"] <= p95 and summary["max_rgb"] <= maximum
            timeline = np.asarray(summary["gain_per_frame_rgb"])
            attention = np.flatnonzero(np.abs(np.diff(timeline, n=2)) > p95) + 1
            if len(attention):
                warnings.append({"check": f"{name}_{feature}_temporal", "frames": attention.tolist(),
                                 "p95_limit": p95, "per_frame_limit": maximum,
                                 "frames_above_per_frame_limit": (np.flatnonzero(
                                     np.abs(np.diff(timeline, n=2)) > maximum
                                 ) + 1).tolist()})
    for name, stats in result["guard"].items():
        similarity_limit = limits["guard_shape_p05"][name]
        rgb_limit = limits["guard_centered_rgb_mae_p95"][name]
        checks[f"{name}_shape_and_color_preserved_after_grade"] = (
            stats["luma_gradient_cosine_p05"] >= similarity_limit
            and stats["centered_rgb_mae_p95"] <= rgb_limit
        )
        attention = np.flatnonzero((np.asarray(stats["luma_gradient_cosine_per_frame"]) < similarity_limit)
                                   | (np.asarray(stats["centered_rgb_mae_per_frame"]) > rgb_limit))
        if len(attention):
            warnings.append({"check": f"{name}_shape_and_color_preserved_after_grade",
                             "frames": attention.tolist()})
    camera = result["camera"]
    checks["fixed_background_camera_path"] = (
        len(camera["credible_nonzero_shift_frames"]) <= limits["camera_max_nonzero_shift_count"]
        and camera["best_alignment_p05_gradient_cosine"] >= limits["camera_min_p05_gradient_cosine"]
    )
    if camera["credible_nonzero_shift_frames"]:
        warnings.append({"check": "fixed_background_camera_path",
                         "frames": camera["credible_nonzero_shift_frames"]})
    return checks, warnings


def baseline_source(reference):
    master = retake.all_frames(reference / "master.mp4")
    protocol = retake.read(retake.PROTOCOL)
    tracks = {key: np.rint(coords * WIDTH / protocol["width"]).astype(int)
              for key, coords in retake.frame_boxes(protocol).items()}
    scene_boxes = np.rint(np.array(protocol["fixed_background_xyxy"]) * WIDTH / protocol["width"]).astype(int)
    source = {key: retake.track(master.pictures, tracks[key]) for key in TRACKS}
    inputs = (source, tracks, camera_track(master.pictures, scene_boxes), scene_boxes,
              scene_signature(master.pictures, scene_boxes))
    return master, inputs


def delivery_binding(path, orders_hash):
    receipt = retake.read(path)
    variants = receipt.get("variants", [])
    rows = {row["id"]: row for row in variants}
    builds = receipt.get("hypit_builds", [])
    target_builds = {target: build["build_id"] for build in builds for target in build["targets"]}
    audio = receipt.get("audio", {})
    upstream = [row.get("upstream_source", {}) for row in variants]
    method_versions = {row.get("method_sha256") for row in upstream}
    shared_source_method = (
        len(method_versions) == 1 and None not in method_versions
        and all(row.get("projection_equivalent_abs_max", 1.) <= 1e-5 for row in upstream)
    )
    global_bindings = {
        "orders_and_original_master_bound": (
            receipt.get("status") == "complete" and receipt.get("orders_sha256") == orders_hash
            and receipt.get("original_master_sha256") == MASTER_SHA256
            and receipt.get("master", {}).get("original_input_sha256") == MASTER_SHA256
        ),
        "same_shared_vae_and_isolated_projection_method": shared_source_method,
        "zero_text_to_video_and_hypit_provider_requests": (
            type(receipt.get("text_to_video_calls")) is int and receipt["text_to_video_calls"] == 0
            and type(receipt.get("hypit_external_provider_requests")) is int
            and receipt["hypit_external_provider_requests"] == 0
        ),
        "original_audio_bound_to_hypit_delivery": (
            audio.get("source_decoded_pcm_sha256") == audio.get("delivery_decoded_pcm_sha256") == PCM_SHA256
            and audio.get("pcm_identical_to_source") is True
            and audio.get("audio_mode") == "copy original AAC packets"
        ),
        "one_hypit_target_per_master_and_variant": (
            receipt.get("variant_count") == len(variants) == len(rows)
            and receipt.get("unique_variant_input_sha256s") == len(rows)
            and receipt.get("unique_decoded_variant_picture_sha256s") == len(rows)
            and set(target_builds) == {"master", *rows}
            and sum(len(build["targets"]) for build in builds) == len(target_builds)
            and receipt.get("hypit_local_operations") == 3 * len(target_builds)
            and all(build.get("external_provider_requests") == 0 for build in builds)
        ),
    }
    return receipt, rows, target_builds, global_bindings


def verify_delivered_clip(delivery_row, build, clip, frame_hash, path, order=None):
    check = (
        delivery_row.get("hypit_build_id") == build and bool(build)
        and delivery_row.get("file") == str(path)
        and delivery_row.get("file_sha256") == clip.file_sha256
        and delivery_row.get("decoded_pcm_sha256") == clip.audio_sha256
        and delivery_row.get("decoded_rgb_frames_sha256") == frame_hash
        and delivery_row.get("decoded_frames") == len(clip.frames)
    )
    if order is None:
        return check
    upstream = delivery_row.get("upstream_source", {})
    decode = upstream.get("vae_decode", {})
    return (
        check and delivery_row.get("order") == order and upstream.get("id") == order["id"]
        and bool(upstream.get("source_sha256"))
        and upstream["source_sha256"]
        == delivery_row.get("original_input_sha256") == delivery_row.get("source_sha256")
        and bool(upstream.get("edited_latent_sha256"))
        and upstream["edited_latent_sha256"] == decode.get("input_sha256")
        and decode.get("operation") == "decode"
        and decode.get("model") == "minimax_h3_video_vae_int8_convrot.safetensors"
        and bool(decode.get("output_sha256"))
    )


def render_light_references(work, order_rows, receipt, scene_boxes, tracks, *,
                            matched_light, motion, motion_reflection, motion_color):
    source = work / "decoded/receipts.json"
    source_summary = retake.read(source)
    basis = work / "basis.json"
    basis_summary = retake.read(basis)
    weight = source_summary.get("weight_guard", {})
    if not (
        retake.file_hash(source) == receipt.get("upstream_receipts_sha256")
        and retake.file_hash(basis) == source_summary.get("basis_receipt_sha256")
        and source_summary.get("master_sha256") == basis_summary.get("master_sha256") == MASTER_SHA256
        and source_summary.get("original_h3_vae_native_shape") == [1, 24, 47, 24, 36]
        and weight.get("projection") == "post_quant_conv" and weight.get("rank") == 3
        and weight.get("production_weight_written") is False
        and source_summary.get("resident_processes_unchanged") is True
    ):
        raise ValueError("Render work does not match the delivered native H3 run and isolated projection")
    light_ids = dict.fromkeys(row["light_id"] for row in order_rows.values())
    samples = {}
    for light in light_ids:
        key = "neutral" if light == "neutral" else f"light-{light}"
        path = work / "basis" / key / "reference.mp4"
        expected = basis_summary["encodes"][key]["input_sha256"]
        if retake.file_hash(path) != expected:
            raise ValueError(f"The H3 input lighting guide changed: {key}")
        rgb = retake.command(
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", path,
            "-map", "0:v:0", "-an", "-frames:v", FRAMES, "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        )
        pictures = np.frombuffer(rgb, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)
        samples[light] = {
            "scene": scene_signature(pictures, scene_boxes),
            "guard": {key: retake.track(pictures, tracks[key]) for key in retake.GUARD_REGIONS},
        }
        if matched_light:
            samples[light]["paint"] = {key: retake.track(pictures, tracks[key]) for key in retake.PAINT_REGIONS}
        if motion_reflection:
            samples[light]["motion"] = motion_second_difference(pictures, motion)
        if motion_color:
            samples[light]["motion_rgb"] = motion_second_difference(pictures, motion, rgb=True)
    summary = {"source_receipt_sha256": retake.file_hash(source), "basis_receipt_sha256": retake.file_hash(basis),
               "production_weights_written": False, "frozen_resident_processes_unchanged": True,
               "projection": weight}
    return summary, samples


def assess(args):
    orders = read_orders(args.orders, args.ids)
    orders_hash = retake.file_hash(args.orders)
    receipt_file = args.delivery / "delivery.json"
    receipt, receipt_rows, target_builds, receipt_checks = delivery_binding(receipt_file, orders_hash)
    receipt_checks["requested_orders_in_delivery_receipt"] = set(orders) <= set(receipt_rows)
    for file, expected in REFERENCE_HASHES.items():
        if retake.file_hash(args.reference / file) != expected:
            raise ValueError(f"Frozen calibration file changed: {file}")
    master, inputs = baseline_source(args.reference)
    red = retake.all_frames(args.reference / "variants/variant-002.mp4")
    control = retake.all_frames(args.reference / "variants/variant-001.mp4")
    if not all(all(stream_checks(clip).values()) for clip in (master, red, control)):
        raise ValueError("Frozen red calibration media changed")
    proof, proof_signature = collect(red, *inputs, "ruby")
    _, control_signature = collect(control, *inputs, "ruby")
    limits = build_limits(proof)
    # A same-paint, same-light red ablation supplies a conservative nuisance floor.
    red_nuisance = {"paint": pair_distance(proof_signature, control_signature, 0),
                    "scene": pair_distance(proof_signature, control_signature, 1)}
    pair_thresholds = {"paint": max(PAINT_DELTA_FLOOR, red_nuisance["paint"]["p90_rgb_mae"] + .25),
                       "scene": max(SCENE_DELTA_FLOOR, red_nuisance["scene"]["p90_rgb_mae"] + .25)}
    experimental_motion_gate = args.motion_reflection_gate
    experimental_color_gate = args.motion_color_gate
    reflection_requested = args.motion_reflection or experimental_motion_gate
    motion = motion_probes(master.pictures, inputs[1]) if reflection_requested or experimental_color_gate else {}
    motion_proof = motion_calibration(master.pictures, red.pictures, inputs[1], motion) if reflection_requested else None
    if experimental_motion_gate:
        controls = motion_proof["synthetic_controls_only"]
        if set(controls) != {"whole_probe", "local_strip"} or not all(
                control["above_approved_maximum_p95"] for control in controls.values()):
            raise ValueError("Motion reflection calibration did not detect both labelled synthetic flashes")
    color_reference, color_control = {}, None
    if experimental_color_gate:
        paints = {order["paint_id"] for order in orders.values()}
        color_reference, color_control = motion_color_calibration(master.pictures, red.pictures, inputs[1], motion, paints)
    del red, control
    render_proof, light_samples = (
        render_light_references(args.render_work, orders, receipt, inputs[3], inputs[1],
                                matched_light=args.matched_light, motion=motion,
                                motion_reflection=reflection_requested, motion_color=experimental_color_gate)
        if args.render_work else (None, {})
    )
    delivered_master = retake.all_frames(args.delivery / "master.mp4")
    master_checks = stream_checks(delivered_master)
    master_checks["hypit_receipt_matches_decoded_master"] = verify_delivered_clip(
        receipt.get("master", {}), target_builds.get("master"), delivered_master,
        hashlib.sha256("".join(delivered_master.frames).encode()).hexdigest(), Path("master.mp4"),
    )
    master_checks["same_decoded_master_frames_as_frozen_red"] = delivered_master.frames == master.frames
    if not master_checks["same_decoded_master_frames_as_frozen_red"] and master_checks["picture_cfr_576x384_144_at_24_fps_6s"]:
        alignment = camera_alignment(inputs[2], camera_track(delivered_master.pictures, inputs[3]))
        actual_scene = scene_signature(delivered_master.pictures, inputs[3])
        master_checks["same_master_picture_within_transcode_tolerance"] = (
            not alignment["credible_nonzero_shift_frames"]
            and alignment["best_alignment_p05_gradient_cosine"] >= .92
            and np.mean(np.abs(actual_scene - inputs[4])) <= 2.
        )
    else:
        master_checks["same_master_picture_within_transcode_tolerance"] = master_checks[
            "same_decoded_master_frames_as_frozen_red"]
    master_match = all(value for key, value in master_checks.items() if key != "same_decoded_master_frames_as_frozen_red")

    def check(item):
        key, order = item
        relative_path = Path("variants") / f"{key}.mp4"
        path = args.delivery / relative_path
        try:
            clip = retake.all_frames(path)
            checks = stream_checks(clip)
            if not checks["picture_cfr_576x384_144_at_24_fps_6s"]:
                return key, {"order": order, "media": describe_video(clip), "checks": checks}, None
            expected = light_samples.get(order["light_id"], {})
            result, signatures = collect(clip, *inputs, order["paint_id"], matched_light=expected.get("paint"))
            picture, warnings = picture_checks(result, limits, order)
            checks.update(picture)
            checks["distinct_decoded_picture_from_mother"] = clip.frames != delivered_master.frames
            checks["not_reusing_frozen_red_comparison"] = clip.file_sha256 not in REFERENCE_HASHES.values()
            checks["hypit_receipt_matches_decoded_variant_and_vae_input"] = verify_delivered_clip(
                receipt_rows.get(key, {}), target_builds.get(key), clip,
                result["decoded_rgb_frame_hash_list_sha256"], relative_path, order,
            )
            if expected:
                grade_error = np.abs(signatures[1] - expected["scene"]).mean(axis=(1, 2, 3))
                result["background_lighting_guide_rgb_mae_p95"] = retake.q(grade_error, 95)
                checks["scene_light_matches_declared_h3_reference"] = (
                    result["background_lighting_guide_rgb_mae_p95"] <= MAX_SCENE_GUIDE_RGB_MAE
                )
                if not checks["scene_light_matches_declared_h3_reference"]:
                    warnings.append({"check": "scene_light_matches_declared_h3_reference",
                                     "frames": np.flatnonzero(grade_error > MAX_SCENE_GUIDE_RGB_MAE).tolist()})
                for region, guide in expected["guard"].items():
                    actual = retake.track(clip.pictures, inputs[1][region])
                    residual = np.abs(actual - guide).mean(axis=(1, 2, 3))
                    limit = limits["guard_grade_residual_rgb_mae_p95"][region]
                    metric = retake.q(residual, 95)
                    result["guard"][region]["expected_grade_rgb_mae_p95"] = metric
                    key_name = f"{region}_keeps_expected_color_and_details_through_grade"
                    checks[key_name] = metric <= limit
                    if not checks[key_name]:
                        warnings.append({"check": key_name, "frames": np.flatnonzero(residual > limit).tolist()})
                if reflection_requested:
                    aligned = motion_second_difference(clip.pictures, motion)
                    motion_report = motion_reflection_report(aligned, expected["motion"])
                    result["motion_aligned_reflection_diagnostic"] = motion_report
                    if experimental_motion_gate:
                        motion_checks = motion_reflection_checks(motion_report, motion_proof["approved_frozen_red"])
                        legacy = {}
                        for region, detail in motion_checks.items():
                            name = f"{region}_reflection_flash_temporal"
                            legacy[name] = checks[name]
                            checks[name] = detail["pass"]
                        result["legacy_reflection_flash_checks"] = legacy
                        result["experimental_motion_reflection_gate"] = motion_checks
                        for warning in warnings:
                            if warning["check"] in legacy:
                                warning["legacy_reflection_statistic"] = True
                if experimental_color_gate:
                    aligned_rgb = motion_second_difference(clip.pictures, motion, rgb=True)
                    direction, _ = color_direction(order["paint_id"])
                    color_report = motion_reflection_report(aligned_rgb, expected["motion_rgb"], direction=direction)
                    color_checks = motion_color_checks(color_report, color_reference, order["paint_id"],
                                                      result["paint"], limits)
                    legacy = {}
                    for region, detail in color_checks.items():
                        name = f"{region}_color_flash_temporal"
                        legacy[name] = checks[name]
                        checks[name] = detail["pass"]
                    result["legacy_directional_color_flash_checks"] = legacy
                    result["motion_aligned_directional_color_diagnostic"] = color_report
                    result["experimental_motion_color_gate"] = color_checks
                    for warning in warnings:
                        if warning["check"] in legacy:
                            warning["legacy_color_statistic"] = True
            return key, {"order": order, "checks": checks, "warnings": warnings, **result}, signatures
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return key, {"order": order, "checks": {"decoded": False}, "error": str(error)}, None

    rows, signatures = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for key, row, signature in pool.map(check, orders.items()):
            rows[key] = row
            if signature is not None:
                signatures[key] = signature
            failed = [name for name, passed in row["checks"].items() if not passed]
            print(f"{key} {', '.join(failed) if failed else 'single-clip proxy pass'}", flush=True)

    pairs = {"within_paint_across_lights": [], "within_light_across_paints": []}
    duplicate_files = Counter(row["media"]["file_sha256"] for row in rows.values() if "media" in row)
    picture_hashes = Counter(row["decoded_rgb_frame_hash_list_sha256"] for row in rows.values()
                             if "decoded_rgb_frame_hash_list_sha256" in row)
    for key, row in rows.items():
        media = row.get("media", {})
        picture_digest = row.get("decoded_rgb_frame_hash_list_sha256")
        row["checks"]["unique_actual_file_and_decoded_picture"] = (
            bool(picture_digest) and duplicate_files[media["file_sha256"]] == picture_hashes[picture_digest] == 1
        )
        row["checks"]["master_picture_and_audio_verified"] = master_match
        row["checks"]["shared_input_and_method_delivery_receipt"] = all(receipt_checks.values())
        row["checks"]["separable_from_measured_siblings"] = True

    for left, right in combinations(signatures, 2):
        a, b = orders[left], orders[right]
        same_paint = a["paint_id"] == b["paint_id"]
        if not (same_paint or a["light_id"] == b["light_id"]):
            continue
        paint = pair_distance(signatures[left], signatures[right], 0)
        scene = pair_distance(signatures[left], signatures[right], 1)
        thresholds = {key: value for key, value in pair_thresholds.items()
                      if key == "paint" or (same_paint and args.lighting_scope == "paint+scene")}
        distinct = all({"paint": paint, "scene": scene}[key]["median_rgb_mae"] >= limit
                       for key, limit in thresholds.items())
        group = "within_paint_across_lights" if same_paint else "within_light_across_paints"
        pairs[group].append({"a": left, "b": right, "paint": paint, "scene": scene,
                             "tested_median_rgb_mae_minimum": thresholds, "pass": distinct})
        if not distinct:
            for key in (left, right):
                rows[key]["checks"]["separable_from_measured_siblings"] = False
        if not same_paint and {a["paint_id"], b["paint_id"]} == set(NEUTRAL_PAINTS):
            ivory, slate = (left, right) if a["paint_id"] == "ivory" else (right, left)
            for region in retake.PAINT_REGIONS:
                left_luma = np.asarray(rows[ivory]["paint"][region]["light_compensated_luma_shift_per_frame"])
                right_luma = np.asarray(rows[slate]["paint"][region]["light_compensated_luma_shift_per_frame"])
                checks = rows[ivory]["checks"]
                checks[f"{region}_ivory_brighter_than_slate_under_same_light"] = (
                    retake.q(left_luma - right_luma, 10) >= limits["ivory_brighter_than_slate_at_matched_light_p10"]
                )

    for row in rows.values():
        row["automatic_screen_pass"] = all(row["checks"].values())
        if experimental_motion_gate:
            row["automatic_screen_pass_with_legacy_reflection"] = all((
                row["checks"] | row.get("legacy_reflection_flash_checks", {})
            ).values())
        if experimental_color_gate:
            reflection_only = row["checks"] | row.get("legacy_directional_color_flash_checks", {})
            both_legacy = reflection_only | row.get("legacy_reflection_flash_checks", {})
            row["automatic_screen_pass_with_legacy_color"] = all(reflection_only.values())
            row["automatic_screen_pass_with_both_legacy_temporal_checks"] = all(both_legacy.values())
    failed_pairs = {kind: sum(not pair["pass"] for pair in values) for kind, values in pairs.items()}
    passing = sum(row["automatic_screen_pass"] for row in rows.values())
    present = {path.stem for path in (args.delivery / "variants").glob("*.mp4")}
    full_grid = len(orders) == 100 and set(orders) == present == set(receipt_rows)
    reflection_gate_audit = {}
    if experimental_motion_gate:
        compared = [row for row in rows.values() if "experimental_motion_reflection_gate" in row]
        reflection_gate_audit = {
            "scope": "Experimental substitution of door and hood reflection temporal checks only",
            "compared_variant_count": len(compared),
            "legacy_reflection_flagged_variant_count": sum(
                not all(row["legacy_reflection_flash_checks"].values()) for row in compared
            ),
            "motion_reflection_flagged_variant_count": sum(
                not all(detail["pass"] for detail in row["experimental_motion_reflection_gate"].values())
                for row in compared
            ),
            "automatic_pass_count_with_legacy_reflection": sum(
                row["automatic_screen_pass_with_legacy_reflection"] for row in rows.values()
            ),
        }
    color_gate_audit = {}
    if experimental_color_gate:
        compared = [row for row in rows.values() if "experimental_motion_color_gate" in row]
        color_gate_audit = {
            "scope": "Experimental substitution of door and hood directional color temporal checks only",
            "compared_variant_count": len(compared),
            "legacy_directional_color_flagged_variant_count": sum(
                not all(row["legacy_directional_color_flash_checks"].values()) for row in compared
            ),
            "motion_directional_color_flagged_variant_count": sum(
                not all(detail["pass"] for detail in row["experimental_motion_color_gate"].values())
                for row in compared
            ),
            "automatic_pass_count_with_legacy_color": sum(
                row["automatic_screen_pass_with_legacy_color"] for row in rows.values()
            ),
            "automatic_pass_count_with_both_legacy_temporal_checks": sum(
                row["automatic_screen_pass_with_both_legacy_temporal_checks"] for row in rows.values()
            ),
            "labelled_equal_luma_positive_control": color_control,
            "reference_measurements": color_reference,
        }
    return {
        "scope": "Automatic quality screen on final Hypit video exports with all 144 frames of each clip",
        "unit_warning": "Camera, media, guards, color and reflectance are proxies. Human review of complete motion and photorealism is a separate required decision.",
        "orders_sha256": orders_hash,
        "hypit_receipt_sha256": retake.file_hash(receipt_file),
        "hypit_receipt_checks": receipt_checks,
        "bound_native_render_receipt": render_proof,
        "paint_measurement_baseline": (
            "same-shot, same-light source paint tracks from the hash-bound H3 lighting guides"
            if args.matched_light else "original silver with median background RGB shift for color compensation"
        ),
        "frozen_reference_file_sha256": REFERENCE_HASHES,
        "source_track_sha256": retake.file_hash(retake.PROTOCOL),
        "original_h3_master_sha256": MASTER_SHA256,
        "frozen_red_measurement": proof,
        "motion_reflection_calibration_diagnostic": motion_proof,
        **({"experimental_motion_reflection_gate_audit": reflection_gate_audit} if experimental_motion_gate else {}),
        **({"experimental_motion_color_gate_audit": color_gate_audit} if experimental_color_gate else {}),
        "frozen_red_same_light_ablation_noise": red_nuisance,
        "limit_basis": [
            "Color and flash floor reuse the existing fixed silver-master retake protocol; red proof sets allowances for mixed lighting and noise.",
            "Color coverage minimum equals the lower of the proved red hood and door p10 minus 8 percentage points.",
            "Slate is checked for darker diffuse tone and ivory for pale warm tone. With both delivered at the same light, ivory must also be brighter than slate.",
            "Pairwise minimum is above both the same-light red ablation difference and two RGB levels; it measures ordered differences, not perceived equivalence.",
            "Greater changes in protected glass/wheel topology, lost reflectance or motion qualify a clip for review, not individual manual retouch.",
        ],
        "automatic_limits": limits,
        "minimum_sibling_distinction": pair_thresholds,
        "delivered_master": {"checks": master_checks, "media": describe_video(delivered_master)},
        "requested_variant_count": len(rows),
        "decoded_576x384_variant_count": len(signatures),
        "automatic_pass_count": passing,
        "automatic_fail_count": len(rows) - passing,
        "automatic_full_grid_pass": full_grid and passing == 100,
        "all_expected_files_present_without_extra_variants": full_grid,
        "review_required": True,
        "failed_sibling_pairs": failed_pairs,
        "pairs": pairs,
        "variants": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", required=True, type=Path, help="Folder holding master.mp4 and variants/")
    parser.add_argument("--orders", type=Path, default=FRESH / "orders.json")
    parser.add_argument("--reference", type=Path, default=RED, help="Frozen same-light red A/B proof folder")
    parser.add_argument("--render-work", type=Path, help="Bind original VAE receipts and check actual light vs guides")
    parser.add_argument("--matched-light", action="store_true",
                        help="Measure paint against the exact same-light source guide; thresholds stay fixed")
    parser.add_argument("--motion-reflection", action="store_true",
                        help="Report motion-aligned paint luma diagnostics without changing pass counts")
    parser.add_argument("--motion-reflection-gate", action="store_true",
                        help="Experimentally replace only the two reflection flash checks with motion alignment")
    parser.add_argument("--motion-color-gate", action="store_true",
                        help="Experimentally replace only the two directional color flash checks with motion alignment")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ids", nargs="+", help="Subset of the fixed IDs; full grid is the default")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lighting-scope", choices=("paint", "paint+scene"), default="paint+scene")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.matched_light and args.render_work is None:
        parser.error("--matched-light requires --render-work")
    if args.motion_reflection and args.render_work is None:
        parser.error("--motion-reflection requires --render-work")
    if args.motion_reflection_gate and not (args.matched_light and args.render_work):
        parser.error("--motion-reflection-gate requires --matched-light and --render-work")
    if args.motion_color_gate and not (args.matched_light and args.render_work):
        parser.error("--motion-color-gate requires --matched-light and --render-work")
    result = assess(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    retake.save(args.out.parent, args.out.name, result)
    print(f"Automatic proxy pass {result['automatic_pass_count']}/{result['requested_variant_count']}; "
          f"human review required. Receipt: {args.out}", flush=True)
    return 0 if result["automatic_pass_count"] == result["requested_variant_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
