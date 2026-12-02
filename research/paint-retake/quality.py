"""Independently assess all frames of three frozen paint retakes and their original audio."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "fresh100"))
from review import command, decode, expected_clock, file_hash, make_comparison, presentation_font

PROTOCOL = HERE / "quality-protocol.json"
PAINT_REGIONS = ("door", "hood")
GUARD_REGIONS = ("glass", "wheel")
FRAME_SAMPLES = (12, 36, 66, 102, 132)
LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(out, name, data):
    path = out / name
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
    temp.replace(path)


def frame_boxes(protocol):
    count = protocol["frames"]
    frozen = {int(frame): regions for frame, regions in protocol["regions_from_source_only"].items()}
    keys = sorted(frozen)
    return {
        name: np.rint(np.column_stack([
            np.interp(np.arange(count), keys, [frozen[frame][name][axis] for frame in keys])
            for axis in range(4)
        ])).astype(int)
        for name in (*PAINT_REGIONS, *GUARD_REGIONS)
    }


def track(images, coords):
    patches = [
        Image.fromarray(image[y0:y1, x0:x1]).resize((24, 12), Image.Resampling.BILINEAR)
        for image, (x0, y0, x1, y1) in zip(images, coords, strict=True)
    ]
    return np.asarray(patches, dtype=np.float32)


def all_frames(path, *, audio=True):
    record = decode(path, FRAME_SAMPLES, audio=audio)
    output = command(
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", path,
        "-map", "0:v:0", "-an", "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    )
    pictures = np.frombuffer(output, dtype=np.uint8).reshape(
        len(record.frames), record.stream["height"], record.stream["width"], 3
    )
    return replace(record, pictures=pictures)


def q(values, percentile=50):
    return round(float(np.percentile(values, percentile)), 6)


def series(values):
    return np.round(values, 6).tolist()


def gradient_patches(video, boxes, dx=0, dy=0):
    patches = []
    for x0, y0, x1, y1 in boxes:
        gray = video[:, y0+dy:y1+dy, x0+dx:x1+dx] @ LUMA
        gradient_x = np.diff(gray, axis=2).reshape(len(gray), -1)
        gradient_y = np.diff(gray, axis=1).reshape(len(gray), -1)
        patches.extend((gradient_x, gradient_y))
    return np.concatenate(patches, axis=1)


def cosine_rows(reference, target):
    length = np.linalg.norm(reference, axis=1) * np.linalg.norm(target, axis=1)
    return np.sum(reference * target, axis=1) / np.maximum(length, 1e-7)


def camera_metrics(source_gradient, output, boxes):
    offsets = sorted(((x, y) for x in range(-2, 3) for y in range(-2, 3)),
                     key=lambda pair: (abs(pair[0]) + abs(pair[1]), pair))
    scores = np.stack([cosine_rows(source_gradient, gradient_patches(output, boxes, x, y))
                       for x, y in offsets])
    index = np.argmax(scores, axis=0)
    frame_indices = np.arange(len(output))
    best_scores = scores[index, frame_indices]
    translations = np.array(offsets, dtype=int)[index]
    return {
        "zero_translation_count": int(np.sum(np.all(translations == 0, axis=1))),
        "p95_translation_l1_px": q(np.abs(translations).sum(axis=1), 95),
        "p05_gradient_cosine": q(best_scores, 5),
        "best_translation_per_frame_xy": translations.tolist(),
        "best_gradient_cosine_per_frame": series(best_scores),
    }


def flash_metrics(trend, threshold):
    # Second order difference suppresses smooth motion/lighting trends and
    # detects abrupt departures. A jump can flag two neighboring frames.
    second_diff = np.abs(np.diff(trend, n=2))
    flags = np.flatnonzero(second_diff > threshold) + 1
    return {
        "p95_rgb": q(second_diff, 95), "max_rgb": q(second_diff, 100),
        "flags_at_center_frames_zero_based": flags.tolist(),
        "gain_per_frame_rgb": series(trend),
    }


def paint_metrics(original, target, direction, limits):
    gains = (target - original) @ direction
    coverage = (gains >= limits["directional_paint_rgb_level"]).mean(axis=(1, 2)) * 100
    per_frame_median = np.median(gains, axis=(1, 2))
    raw_luma = original @ LUMA
    output_luma = target @ LUMA
    gradients = lambda a: np.concatenate(
        (np.diff(a, axis=1).reshape(len(a), -1), np.diff(a, axis=2).reshape(len(a), -1)), axis=1
    )
    return {
        "median_coverage_pct": q(coverage),
        "p10_coverage_pct": q(coverage, 10),
        "median_lower_tail_gain_rgb": q(np.percentile(gains, 10, axis=(1, 2))),
        "median_directional_gain_rgb": q(per_frame_median),
        "median_luma_gradient_cosine": q(cosine_rows(gradients(raw_luma), gradients(output_luma))),
        "coverage_per_frame_pct": series(coverage),
        "flash": flash_metrics(per_frame_median, limits["tint_flashes_second_difference_rgb_level"]),
    }


def guard_metrics(original, target, direction):
    delta = target - original
    return {
        "median_rgb_mae": q(np.mean(np.abs(delta), axis=(1, 2, 3))),
        "p95_rgb_mae": q(np.mean(np.abs(delta), axis=(1, 2, 3)), 95),
        "median_directional_gain_rgb": q(np.median(delta @ direction, axis=(1, 2))),
        "rgb_mae_per_frame": series(np.mean(np.abs(delta), axis=(1, 2, 3))),
    }


def metrics(source_tracks, source_gradient, clip, boxes, protocol, direction):
    candidate = {key: track(clip.pictures, coords) for key, coords in boxes.items()}
    source = source_tracks
    bounds = protocol["thresholds"]
    return {
        "media": {
            "file_sha256": clip.file_sha256, "frames": len(clip.frames),
            "audio_pcm48k_stereo_sha256": clip.audio_sha256,
            "audio_pcm48k_samples_per_channel": clip.audio_samples_per_channel,
        },
        "paint": {key: paint_metrics(source[key], candidate[key], direction, bounds) for key in PAINT_REGIONS},
        "guards": {key: guard_metrics(source[key], candidate[key], direction) for key in GUARD_REGIONS},
        "camera": camera_metrics(source_gradient, clip.pictures, protocol["fixed_background_xyxy"]),
    }


def gate(before, after, limits):
    checks = {
        "door_median_directional_coverage_improved": (
            after["paint"]["door"]["median_coverage_pct"] - before["paint"]["door"]["median_coverage_pct"]
            >= limits["min_door_coverage_gain_percentage_points"]
        ),
        "hood_median_directional_coverage_retained": (
            before["paint"]["hood"]["median_coverage_pct"] - after["paint"]["hood"]["median_coverage_pct"]
            <= limits["minimum_retained_hood_coverage_within_percentage_points"]
        ),
        "glass_and_wheel_median_mae_guard": all(
            after["guards"][key]["median_rgb_mae"] - before["guards"][key]["median_rgb_mae"]
            <= limits["guard_rgb_mae_allowance_vs_baseline"] for key in GUARD_REGIONS
        ),
        "hood_and_door_temporal_flash_guard": all(
            after["paint"][key]["flash"]["p95_rgb"] - before["paint"][key]["flash"]["p95_rgb"]
            <= limits["flash_p95_allowance_vs_baseline_rgb"] for key in PAINT_REGIONS
        ),
        "background_camera_registration_guard": (
            after["camera"]["p95_translation_l1_px"] <= limits["max_p95_background_registration_l1_pixels"]
            and after["camera"]["p05_gradient_cosine"] >= limits["min_p05_background_edge_cosine"]
        ),
    }
    return {"proxy_gate_pass": all(checks.values()), "checks": checks}


def full_contact(new_clip, color, out):
    tile_width, tile_height = 133, 107
    title = presentation_font(20)
    label = presentation_font(12)
    for part in range(3):
        page = Image.new("RGB", (tile_width * 8, tile_height * 6 + 48), "#eef4f5")
        draw = ImageDraw.Draw(page)
        draw.text((8, 10), f"{color} retake | {part * 48:03d}-{part * 48 + 47:03d} | every frame",
                  fill="#153545", font=title)
        for index, rgb in enumerate(new_clip.pictures[part*48:(part+1)*48]):
            x, y = index % 8 * tile_width + 2, index // 8 * tile_height + 45
            picture = Image.fromarray(rgb).resize((127, 84), Image.Resampling.LANCZOS)
            page.paste(picture, (x, y))
            frame_index = part * 48 + index
            draw.text((x + 2, y + 86), f"{frame_index:03d}  {frame_index/24:.2f} s",
                      fill="#153545", font=label)
        page.save(out / f"quality-all-{color}-{part+1}.jpg", quality=87, optimize=True)


def audit(args):
    protocol = read(PROTOCOL)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = args.sources.resolve()
    before_root = args.before.resolve()
    master_path = sources / "master.mp4"
    master = all_frames(master_path)
    if master.file_sha256 != protocol["source_master_sha256"] or not expected_clock(master, audio=True):
        raise ValueError("Source master does not match the frozen proof")
    boxes = frame_boxes(protocol)
    tracks = {key: track(master.pictures, coords) for key, coords in boxes.items()}
    gradient = gradient_patches(master.pictures, protocol["fixed_background_xyxy"])
    results = {}
    for color, reference in protocol["baseline_cases"].items():
        palette = np.array(reference["target_rgb"], dtype=np.float32)
        direction = palette - palette.mean()
        direction /= np.linalg.norm(direction)
        baseline_path = before_root / "variants" / reference["file"]
        before = all_frames(baseline_path)
        if (before.file_sha256 != reference["sha256"] or not expected_clock(before, audio=True)
                or before.audio_sha256 != master.audio_sha256
                or before.audio["sample_rate"] != master.audio["sample_rate"]):
            raise ValueError(f"Frozen baseline mixer mismatch for {color}")
        case = {"before": metrics(tracks, gradient, before, boxes, protocol, direction)}
        if args.after is not None:
            after_path = args.after.resolve() / "variants" / reference["file"]
            after = all_frames(after_path, audio=not args.silent_picture_only)
            if (not expected_clock(after, audio=not args.silent_picture_only)
                    or (not args.silent_picture_only and (after.audio_sha256 != master.audio_sha256
                        or after.audio["sample_rate"] != master.audio["sample_rate"]))):
                raise ValueError(f"Retake changes the frozen media clock or original audio: {color}")
            direct_meta = protocol["evaluation_only_direct"][color]
            direct = decode(sources / direct_meta["file"], FRAME_SAMPLES)
            if direct.file_sha256 != direct_meta["sha256"] or not expected_clock(direct, audio=True):
                raise ValueError(f"Independent direct-reference artifact changed: {color}")
            if len({master.file_sha256, before.file_sha256, after.file_sha256, direct.file_sha256}) != 4:
                raise ValueError(f"Retake must have independent bytes from all comparison inputs: {color}")
            case["after"] = metrics(tracks, gradient, after, boxes, protocol, direction)
            case["gate"] = gate(case["before"], case["after"], protocol["thresholds"])
            case["evaluation_only_direct_sha256"] = direct.file_sha256
            if not args.silent_picture_only:
                case["media_is_verified_against_original_source_pcm"] = True
            make_comparison([
                ("银灰母版", master.pictures[list(FRAME_SAMPLES)]),
                ("上轮 Hypit 成片", before.pictures[list(FRAME_SAMPLES)]),
                ("本轮返修", after.pictures[list(FRAME_SAMPLES)]),
                ("原 H3 独立对照", direct.pictures),
            ], out / f"quality-comparison-{color}.jpg")
            if args.full_contact:
                full_contact(after, color, out)
        results[color] = case
        print(color, "baseline measured; "
              + (f"retake proxy gate {case['gate']['proxy_gate_pass']}" if "gate" in case else "awaiting retake"),
              flush=True)

    report = {
        "protocol_sha256": file_hash(PROTOCOL),
        "master_sha256": master.file_sha256,
        "original_pcm48k_sha256": master.audio_sha256,
        "paired_all_frames_per_color": protocol["frames"],
        "colors": results,
        "scope": [
            "All numeric picture measures compare aligned regions to the single silver master or this clip's frozen prior retake.",
            "These are targeted proxy metrics. They do not establish photorealism, wheel integrity, actor identity or H3 parity.",
            "Direct independent H3 examples are provided for visual comparison only; they have different trajectories and geometric detail.",
            "A low second difference of a region median does not rule out spatially small or subframe artifacts.",
        ],
    }
    save(out, "quality-baseline.json" if args.after is None else "quality-receipt.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / ".runtime/fresh100/material-retakes/delivery")
    parser.add_argument("--sources", type=Path, default=ROOT / ".runtime/fresh100/sources")
    parser.add_argument("--after", type=Path, help="Retake delivery root containing variants/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--silent-picture-only", action="store_true", help="Inspect raw VAE trial pictures prior to mux")
    parser.add_argument("--full-contact", action="store_true", help="Also create a montage covering every output frame")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
