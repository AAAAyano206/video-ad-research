"""Verify what survives the wheel replacement into the actual Hypit MP4."""

from __future__ import annotations

import argparse
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN_MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
VIDEO_MODULE = spec_from_file_location("fresh100_wheel_review", HERE.parent / "fresh100/review.py")
assert VIDEO_MODULE is not None and VIDEO_MODULE.loader is not None
video_api = module_from_spec(VIDEO_MODULE)
sys.modules[VIDEO_MODULE.name] = video_api
VIDEO_MODULE.loader.exec_module(video_api)

FPS, FRAME_COUNT = 24, 144
WHEELS = ("front", "rear")
LUMA = np.array((.2126, .7152, .0722), np.float32)
REPEAT = 5
PERIOD = 360. / REPEAT
ANGLES = np.arange(120) * (2 * np.pi / 120)
RADII = np.linspace(.34, .82, 13)
POLAR_U = np.outer(RADII, np.cos(ANGLES))
POLAR_V = np.outer(RADII, np.sin(ANGLES))
MOMENTS = np.exp(1j * np.arange(1, 13)[:, None] * ANGLES)
PANEL_THRESHOLDS = {"road_contact_mae_p95": 3.25, "wheel_arch_mae_p95": 3.25,
                    "outside_rim_mae_p95": 2.50}


def geometry(path: Path):
    book = json.loads(path.read_text())
    size = (int(book["width"]), int(book["height"]))
    frames = book["frames"]
    if [row["frame"] for row in frames] != list(range(FRAME_COUNT)):
        raise ValueError("Wheel tracks must explicitly line up with all 144 source frames.")
    for row in frames:
        for key in WHEELS:
            pose = row[key]
            if pose["visible"]:
                matrix = np.array(pose["rim_to_image"], dtype=np.float64)
                if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-7:
                    raise ValueError(f"Visible rim is missing a valid projection in frame {row['frame']}.")
    return size, frames


def read_video(path: Path, size: tuple[int, int], *, audio=True):
    receipt = video_api.decode(path, (0,), audio=audio)
    stream = receipt.stream
    if ((stream["width"], stream["height"]) != size or len(receipt.frames) != FRAME_COUNT
            or Fraction(stream["avg_frame_rate"]) != FPS
            or abs(float(stream.get("start_time", "nan"))) > 1e-6
            or abs(float(stream.get("duration", "nan")) - FRAME_COUNT / FPS) > 1e-6):
        raise ValueError(f"Unexpected resolution or timeline: {path}")
    payload = video_api.command("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", path,
                                "-map", "0:v:0", "-an", "-pix_fmt", "rgb24", "-fps_mode", "passthrough",
                                "-f", "rawvideo", "-")
    pixels = np.frombuffer(payload, dtype=np.uint8).reshape(FRAME_COUNT, size[1], size[0], 3)
    return receipt, pixels


def read_masks(path: Path, size: tuple[int, int]):
    with np.load(path, allow_pickle=False) as archive:
        masks = {}
        for key in WHEELS:
            values = archive[key].astype(np.float32)
            if values.shape != (FRAME_COUNT, size[1], size[0]) or not np.isfinite(values).all():
                raise ValueError(f"Invalid shape or finite values for the {key} rim masks.")
            if values.max() > 1:
                values /= 255.
            if values.min() < 0 or values.max() > 1:
                raise ValueError(f"Invalid mask opacity for the {key} rim.")
            masks[key] = values
        for key in ("arch", "contact"):
            if key in archive:
                values = archive[key]
                if (values.shape != (FRAME_COUNT, size[1], size[0])
                        or not np.isin(values, (0, 1)).all()):
                    raise ValueError(f"Invalid binary samples for the source {key} guard.")
                masks[key] = values.astype(bool)
    return masks


def project(matrix, u, v):
    points = matrix[0, :, None] * u.ravel() + matrix[1, :, None] * v.ravel() + matrix[2, :, None]
    x = (points[0] / points[2]).reshape(u.shape).astype(np.float32)
    y = (points[1] / points[2]).reshape(v.shape).astype(np.float32)
    return x, y


def angle_probe(rgb, pose, alpha):
    if not pose["visible"] or min(pose["axes"]) < 6 or max(pose["axes"]) < 9:
        return None
    x, y = project(np.array(pose["rim_to_image"], np.float32).T, POLAR_U, POLAR_V)
    weight = cv2.remap(alpha, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    support = weight >= .65
    # Full rings prevent the edge of a partly hidden spoke from masquerading as rotation.
    admitted = support.mean(axis=1) >= .985
    if admitted.sum() < 4:
        return None
    light = cv2.remap(rgb @ LUMA, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rings = light[admitted]
    frequencies = 2. * (rings @ MOMENTS.T) / len(ANGLES)
    summed = frequencies.mean(axis=0)
    fifth = summed[REPEAT-1]
    noise = np.median(np.abs(summed[[2, 3, 5, 6, 7, 8, 10, 11]]))
    return {
        "angle_degrees_modulo_72": float(np.degrees(np.angle(fifth)) / REPEAT),
        "contrast_rgb": float(abs(fifth)),
        "fifth_harmonic_to_neighbor_median": float(abs(fifth) / max(float(noise), .25)),
        "radial_phase_agreement": float(abs(fifth) / max(float(np.abs(frequencies[:, REPEAT-1]).mean()), .05)),
        "complete_rings": int(admitted.sum()),
    }


def enough(probe):
    return (probe is not None and probe["contrast_rgb"] >= 1.
            and probe["fifth_harmonic_to_neighbor_median"] >= 1.10
            and probe["radial_phase_agreement"] >= .40)


def wrap(values):
    return (np.asarray(values) + PERIOD / 2) % PERIOD - PERIOD / 2


def percentile(values, point):
    return round(float(np.percentile(values, point)), 4) if len(values) else None


def expected_phases(motion: Path | None):
    if motion is None:
        return None
    frames = json.loads(motion.read_text())["frames"]
    if len(frames) != FRAME_COUNT or [row["frame"] for row in frames] != list(range(FRAME_COUNT)):
        raise ValueError("Requested wheel motion must align with the 144 source frame numbers.")
    return {name: np.degrees([row[name]["phase_rad"] for row in frames])
            for name in WHEELS}


def resolved_steps(delivered, expected):
    matches = []
    for index in range(1, FRAME_COUNT):
        signal = (delivered[index-1], delivered[index], expected[index-1], expected[index])
        if any(point is None for point in signal):
            continue
        actual_step, expected_step = (float(wrap(now-old)) for old, now in zip(signal[::2], signal[1::2]))
        if not 2.5 <= abs(expected_step) <= 30.:
            continue
        matches.append({
            "frame": index,
            "delivered_step_deg": round(actual_step, 4),
            "expected_step_deg": round(expected_step, 4),
            "circular_step_error_deg": round(float(abs(wrap(actual_step-expected_step))), 4),
            "delivered_direction_agrees": bool(expected_step * actual_step > 0 and abs(actual_step) >= 1.5),
        })
    return matches


def measure_rotation(original, candidate, guide, frames, masks, pred):
    measurements, trustworthy = {}, []
    for name in WHEELS:
        ref_signal = []
        actual = []
        design = []
        for idx, model in enumerate(frames):
            mask, pose = masks[name][idx], model[name]
            ref_signal.append(angle_probe(original[idx], pose, mask))
            actual.append(angle_probe(candidate[idx], pose, mask))
            design.append(None if guide is None else angle_probe(guide[idx], pose, mask))

        def angles(items):
            return [point["angle_degrees_modulo_72"] if enough(point) else None for point in items]

        actual_phase = angles(actual)
        guide_phase = angles(design)
        # Matching the recorded guide raster and the actual MP4 proves the
        # phase survived both rendering and coding. A transform recipe alone
        # is only used for separately labeled reference comparisons.
        row_phase = guide_phase if guide is not None else ([None] * FRAME_COUNT if pred is None else pred[name])
        matches = resolved_steps(actual_phase, row_phase)
        expected_motion = [] if pred is None or guide is None else resolved_steps(guide_phase, pred[name])
        motion_direction = [row["delivered_direction_agrees"] for row in matches]
        speeds_diff = [row["circular_step_error_deg"] for row in matches]
        observed_mag = [abs(row["delivered_step_deg"]) for row in matches]
        expected_mag = [abs(row["expected_step_deg"]) for row in matches]
        concordance = round(float(np.mean(motion_direction)), 4) if matches else None
        status = (
            "phase_consistent_on_resolved_intervals" if len(matches) >= 10 and concordance >= .75
            and percentile(speeds_diff, 50) <= 12. and percentile(observed_mag, 50) >= 2.0
            else "observed_but_interpretation_limited" if matches else "insufficient_resolved_spoke_signal"
        )
        reliable = [i for i, angle in enumerate(actual_phase) if angle is not None]
        if name == "front":
            trustworthy = matches
        angular_offset = [float(wrap(a-b)) for a, b in zip(actual_phase, row_phase)
                          if a is not None and b is not None]
        measurements[name] = {
            "visible_frames": sum(bool(row[name]["visible"]) for row in frames),
            "original_fifth_harmonic_clear_frames": sum(enough(point) for point in ref_signal),
            "delivered_fifth_harmonic_clear_frames": len(reliable),
            "guide_fifth_harmonic_clear_frames": sum(enough(point) for point in design),
            "guide_compared_with_recorded_motion": None if not expected_motion else {
                "usable_intervals": len(expected_motion),
                "direction_agreement": round(float(np.mean(
                    [point["delivered_direction_agrees"] for point in expected_motion])), 4),
                "median_circular_step_error_deg": percentile(
                    [point["circular_step_error_deg"] for point in expected_motion], 50),
            },
            "paired_resolved_moving_intervals": len(matches),
            "direction_agreement": concordance,
            "delivered_abs_step_deg_median": percentile(observed_mag, 50),
            "expected_abs_step_deg_median": percentile(expected_mag, 50),
            "circular_step_error_deg_median": percentile(speeds_diff, 50),
            "absolute_phase_difference_deg_median": percentile([abs(point) for point in angular_offset], 50),
            "assessment": status,
            "paired_intervals": matches,
            "delivered_phase_by_frame": actual,
        }
    return measurements, trustworthy


def protected_guards(diff, frames, masks):
    y, x = np.indices(diff.shape[1:], np.float32)
    accum = {"outside_rim": [], "front_arch": [], "rear_arch": [], "front_contact": [], "rear_contact": [],
             "front_face": [], "rear_face": []}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def mean(frame, support):
        count = int(support.sum())
        return (round(float(frame[support].mean()), 4), count) if count >= 12 else (None, count)

    for idx, data in enumerate(frames):
        outside = cv2.dilate(((masks["front"][idx] + masks["rear"][idx]) > .025).astype(np.uint8),
                             kernel) == 0
        accum["outside_rim"].append(mean(diff[idx], outside))
        for name in WHEELS:
            metrics = {"arch": (None, 0), "contact": (None, 0), "face": (None, 0)}
            pose = data[name]
            if pose["visible"]:
                transform = np.linalg.inv(np.array(pose["rim_to_image"]))
                u, v = project(transform.T, x, y)
                r = np.hypot(u, v)
                a, b = pose["tire_contact"]
                # Source-aligned guard bands include the unchanged lip and
                # the actual road under the source wheel, with a coding margin.
                arch = outside & (v < -.45) & (r >= 1.06) & (r <= 1.61)
                contact = outside & (np.abs(x-a) <= 8.) & (y >= b-2.) & (y <= b+4.)
                if "arch" in masks:
                    arch = outside & masks["arch"][idx] & (r <= 1.85) & (v <= -.35)
                if "contact" in masks:
                    contact = outside & masks["contact"][idx] & (np.abs(x-a) <= 11.) & (np.abs(y-b) <= 6.)
                face = masks[name][idx] >= .65
                for field, support in (("arch", arch), ("contact", contact), ("face", face)):
                    metrics[field] = mean(diff[idx], support)
            for field, value in metrics.items():
                accum[f"{name}_{field}"].append(value)

    output = {}
    for label, metrics in accum.items():
        series, support = map(list, zip(*metrics))
        available = [(i, val) for i, val in enumerate(series) if val is not None]
        values = [v for _, v in available]
        maximum = max(available, key=lambda item: item[1], default=None)
        output[label] = {
            "measured_frames": len(available),
            "per_frame_rgb_mae": series,
            "median_rgb_mae": percentile(values, 50),
            "p95_rgb_mae": percentile(values, 95),
            "median_sample_support_px": percentile([support[i] for i, _ in available], 50),
            "worst_measurement": None if maximum is None else {"frame": maximum[0], "rgb_mae": maximum[1]},
        }
    return output


def crop_box(frame_geometry, shape, names: tuple[str, ...]):
    poses = [frame_geometry[name] for name in names if frame_geometry[name]["visible"]]
    if not poses:
        return (0, 0, shape[1], shape[0])
    padding_x, padding_y = 12, 14
    x0 = max(0, int(min(p["center"][0] - 1.40 * p["axes"][0] for p in poses)) - padding_x)
    x1 = min(shape[1], int(max(p["center"][0] + 1.40 * p["axes"][0] for p in poses)) + padding_x)
    y0 = max(0, int(min(p["center"][1] - 1.42 * p["axes"][1] for p in poses)) - padding_y)
    y1 = min(shape[0], int(max(max(p["tire_contact"][1],
                                 p["center"][1] + 1.32 * p["axes"][1]) for p in poses)) + padding_y)
    return x0, y0, x1, y1


def panel(image, dimensions, crop=None):
    reference = Image.fromarray(image)
    if crop is not None:
        reference = reference.crop(crop)
    reference.thumbnail(dimensions, Image.Resampling.LANCZOS)
    if crop is not None:
        # Magnification uses the same crop and filter on both real frames.
        factor = min(dimensions[0]/reference.width, dimensions[1]/reference.height)
        if factor > 1:
            reference = reference.resize((int(reference.width*factor), int(reference.height*factor)),
                                         Image.Resampling.LANCZOS)
    return reference


def insert(tile, image, x, y, width, height):
    tile.paste(image, (x+(width-image.width)//2, y+(height-image.height)//2))


def contact_sheet(path, original, candidate, data):
    canvas = Image.new("RGB", (1232, 650), "#f3f6f8")
    brush = ImageDraw.Draw(canvas)
    large = video_api.presentation_font(29)
    normal = video_api.presentation_font(19)
    brush.text((18, 13), "轮毂替换同帧对照", fill="#183447", font=large)
    for x, title in zip((94, 379, 664, 949),
                        ("母版全景", "Hypit 成片全景", "母版轮毂放大", "Hypit 成片轮毂放大")):
        brush.text((x+8, 56), title, fill="#36566a", font=normal)
    for row, frame in enumerate((18, 84, 134)):
        y = 87 + row * 186
        box = crop_box(data[frame], original.shape[1:3], WHEELS)
        brush.text((15, y+60), f"{frame/FPS:.2f} 秒", fill="#183447", font=normal)
        for x, video, take in ((94, original, None), (379, candidate, None),
                               (664, original, box), (949, candidate, box)):
            insert(canvas, panel(video[frame], (270, 177), take), x, y, 270, 177)
    canvas.save(path, quality=94, subsampling=0)


def choose_window(rows, data, count=7):
    goodness = {r["frame"]: r["delivered_direction_agrees"] and r["circular_step_error_deg"] <= 15
                for r in rows}
    starts = [i for i in range(FRAME_COUNT-count+1)
              if data[i]["front"]["visible"] and min(data[i]["front"]["axes"]) >= 7]
    return max(starts, key=lambda i: (sum(goodness.get(i+d, False) for d in range(1, count)), i),
               default=FRAME_COUNT-count)


def motion_sheet(path, original, candidate, data, start):
    canvas = Image.new("RGB", (1193, 397), "#f3f6f8")
    brush = ImageDraw.Draw(canvas)
    large = video_api.presentation_font(26)
    normal = video_api.presentation_font(16)
    brush.text((15, 13), "前轮连续七帧   同位置放大   24 帧每秒", fill="#183447", font=large)
    brush.text((10, 143), "母版", fill="#183447", font=normal)
    brush.text((10, 296), "成片", fill="#183447", font=normal)
    for col, idx in enumerate(range(start, start+7)):
        x = 64+col*160
        brush.text((x+7, 54), f"{idx/FPS:.2f} 秒 · {idx+1:03d}", fill="#36566a", font=normal)
        box = crop_box(data[idx], original.shape[1:3], ("front",))
        for y, video in ((79, original), (230, candidate)):
            insert(canvas, panel(video[idx], (154, 145), box), x, y, 154, 145)
    canvas.save(path, quality=94, subsampling=0)


def audit(args):
    cv2.setNumThreads(2)
    size, poses = geometry(args.geometry)
    masks = read_masks(args.masks, size)
    source = video_api.decode(args.source_master, (0,))
    if source.file_sha256 != video_api.MASTER_SHA256:
        raise ValueError("The claimed original source does not match the frozen H3 silver master.")
    geometry_book = json.loads(args.geometry.read_text())
    masks_sha = video_api.file_hash(args.masks)
    if (geometry_book.get("source_sha256", source.file_sha256) != source.file_sha256
            or geometry_book.get("mattes_sha256", masks_sha) != masks_sha):
        raise ValueError("Wheel geometry, source, and masks do not have matching provenance.")
    master, original = read_video(args.master, size)
    final, candidate = read_video(args.variant, size)
    guide_receipt, guide = (None, None) if args.guide is None else read_video(args.guide, size, audio=False)
    pre_receipt, pre = (None, None) if args.pre_hypit is None else read_video(args.pre_hypit, size, audio=False)
    pred = expected_phases(args.motion)
    final_motion, reliable = measure_rotation(original, candidate, guide, poses, masks, pred)
    forwarding = (None if pre is None else measure_rotation(original, pre, guide, poses, masks, pred)[0])
    difference = np.abs(original.astype(np.int16) - candidate.astype(np.int16)).mean(axis=-1, dtype=np.float32)
    guards = protected_guards(difference, poses, masks)
    start = choose_window(reliable, poses)
    quality = {
        "original_pcm_48000_stereo_sample_exact": all(
            item.audio_sha256 == source.audio_sha256 and item.audio_samples_per_channel == 288000
            for item in (source, master, final)),
        "same_144_frame_clock": True,
        "surrounding_source_locked": guards["outside_rim"]["p95_rgb_mae"] <= PANEL_THRESHOLDS["outside_rim_mae_p95"],
        "radially_protected_arch": all(guards[f"{name}_arch"]["p95_rgb_mae"] is not None and
                                      guards[f"{name}_arch"]["p95_rgb_mae"] <= PANEL_THRESHOLDS["wheel_arch_mae_p95"]
                                      for name in WHEELS),
        "source_tire_to_road_neighborhood_locked": all(
            guards[f"{name}_contact"]["p95_rgb_mae"] is not None and
            guards[f"{name}_contact"]["p95_rgb_mae"] <= PANEL_THRESHOLDS["road_contact_mae_p95"]
            for name in WHEELS),
        "detected_rim_change": all(guards[f"{name}_face"]["median_rgb_mae"] is not None and
                                   guards[f"{name}_face"]["median_rgb_mae"] >= 2.5 for name in WHEELS),
        "front_resolved_phase_coherence": (final_motion["front"]["assessment"] ==
                                            "phase_consistent_on_resolved_intervals"),
        "rear_resolved_phase_coherence": (final_motion["rear"]["assessment"] ==
                                           "phase_consistent_on_resolved_intervals"),
    }
    output = {
        "scope": "144-frame final video independent QA against the source and the optional timestamp-aligned guide",
        "source_master": video_api.describe_video(source),
        "delivered_master": video_api.describe_video(master),
        "delivered_variant": video_api.describe_video(final),
        "guide_sha256": None if guide_receipt is None else guide_receipt.file_sha256,
        "pre_hypit_sha256": None if pre_receipt is None else pre_receipt.file_sha256,
        "poses_sha256": video_api.file_hash(args.geometry),
        "masks_sha256": masks_sha,
        "motion_recipe_sha256": None if args.motion is None else video_api.file_hash(args.motion),
        "phase_statement": (
            "A five-fold polar image estimate on complete visible rings. Rotation is modulo 72 degrees per "
            "frame, derived from rendered pixels and cannot establish full-wheel RPM or actual vehicle speed. "
            "Usable transitions exclude the 0 and 36 degree ambiguity neighborhoods. Texture and codec can "
            "alter the estimate. Source contact and arch are protected neighborhoods, not physical trajectory estimates."
        ),
        "input_expected_phase_source": ("measured pixels of rendered guide" if guide is not None else
                                        "recorded transform only" if pred is not None else "none"),
        "checks": quality,
        "thresholds_rgb_mae": PANEL_THRESHOLDS,
        "rim_and_locked_region_measurements": guards,
        "delivered_motion": final_motion,
        "pre_hypit_motion": forwarding,
        "motion_visual_window_frames_zero_based": list(range(start, start+7)),
        "visual_comparison_file": "same-time-wheel.jpg",
        "visual_contiguous_file": "wheel-motion.jpg",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    contact_sheet(args.output / output["visual_comparison_file"], original, candidate, poses)
    motion_sheet(args.output / output["visual_contiguous_file"], original, candidate, poses, start)
    (args.output / "review.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("master", "variant", "geometry", "masks", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--source-master", type=Path, default=FROZEN_MASTER)
    parser.add_argument("--guide", type=Path)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--pre-hypit", type=Path)
    args = parser.parse_args()
    outcome = audit(args)
    print(json.dumps(outcome["checks"], indent=2))


if __name__ == "__main__":
    main()
