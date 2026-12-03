"""Measure wheel design separation and rolling evidence in exported MP4s."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from batch import DEFAULT, MOTION, PARTS, PILOT, Shot, native, orders, read, wheel_review

ANGLE_COUNT = 144
THETA = np.arange(ANGLE_COUNT) * (2 * np.pi / ANGLE_COUNT)
RADII = np.linspace(.31, .84, 17)
POLAR_U = np.outer(RADII, np.cos(THETA))
POLAR_V = np.outer(RADII, np.sin(THETA))
LUMA = np.array([.2126, .7152, .0722], np.float32)
INSPECT_FRAMES = (18, 52, 84, 110, 134, 143)
COLOR_FRAMES = (84, 110, 134, 143)


class WheelAudit:
    def __init__(self, shot, master):
        self.actual_master = native.high.read(master)
        self.size = shot.plate.shape[1:3]
        self.phase_sampling = {key: [] for key in PARTS}
        self.guard_samples = {}
        self.catalog_samples = []
        u, v = np.meshgrid(np.linspace(-.83, .83, 31), np.linspace(-.83, .83, 31))
        y, x = np.indices(self.size, np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for index, rows in enumerate(shot.poses):
            exterior = cv2.dilate((shot.matte[index] > .025).astype(np.uint8), kernel) == 0
            self.add_guard("outside", index, exterior)
            for key in PARTS:
                pose = rows[key]
                if not pose["visible"]:
                    continue
                matrix = np.asarray(pose["rim_to_image"], np.float32).T
                alpha = shot.masks[key][index]
                a, b = pose["tire_contact"]
                if "arch" in shot.masks:
                    annulus = wheel_review.project(np.linalg.inv(matrix), x, y)
                    arch = shot.masks["arch"][index] & exterior & (np.hypot(*annulus) <= 1.85) & (annulus[1] <= -.35)
                else:
                    annulus = wheel_review.project(np.linalg.inv(matrix), x, y)
                    r = np.hypot(*annulus)
                    arch = exterior & (annulus[1] < -.45) & (r >= 1.06) & (r <= 1.61)
                if "contact" in shot.masks:
                    contact = exterior & shot.masks["contact"][index] & (abs(x-a) <= 11.) & (abs(y-b) <= 6.)
                else:
                    contact = exterior & (abs(x-a) <= 8.) & (y >= b-2.) & (y <= b+4.)
                for label, selector in ((f"{key}_rim", alpha >= .65), (f"{key}_arch", arch), (f"{key}_contact", contact)):
                    self.add_guard(label, index, selector)
                if min(pose["axes"]) >= 6. and max(pose["axes"]) >= 9.:
                    px, py = wheel_review.project(matrix, POLAR_U, POLAR_V)
                    usable = (cv2.remap(alpha, px, py, cv2.INTER_LINEAR) >= .65).mean(axis=1) >= .985
                    if np.count_nonzero(usable) >= 4:
                        self.phase_sampling[key].append((index, px[usable], py[usable]))
                if index in COLOR_FRAMES:
                    px, py = wheel_review.project(matrix, u, v)
                    visible = (cv2.remap(alpha, px, py, cv2.INTER_LINEAR) >= .73) & (np.hypot(u, v) < .83)
                    if np.count_nonzero(visible) >= 20:
                        self.catalog_samples.append((index, px, py, visible))

    def add_guard(self, label, frame, mask):
        if mask.sum() >= 12:
            rows = self.guard_samples.setdefault(label, [])
            # The dense exterior complement is cheaper as a boolean mask;
            # sparse wheel/contact guards use only valid coordinates.
            rows.append((frame, mask if label == "outside" else np.where(mask)))

    def difference(self, candidate):
        result = {}
        diff = np.abs(candidate.astype(np.int16) - self.actual_master).mean(axis=-1, dtype=np.float32)
        for key, samples in self.guard_samples.items():
            measurements = [float(diff[frame][index].mean()) for frame, index in samples]
            result[key] = {"frames": len(measurements), "median_rgb_mae": float(np.median(measurements)),
                           "p95_rgb_mae": float(np.quantile(measurements, .95))}
        return result

    def appearance(self, frames):
        return np.concatenate([cv2.remap(frames[index], px, py, cv2.INTER_LINEAR)[visible]
                               for index, px, py, visible in self.catalog_samples]).astype(np.float32)

    def phase(self, frames, groups):
        # An angular harmonic follows the design's symmetry. Only complete
        # visible rings and resolved angular steps can establish direction.
        harmonics = np.exp(1j * np.arange(1, 13)[:, None] * THETA)
        luma = frames @ LUMA
        result = {}
        for wheel, maps in self.phase_sampling.items():
            phase = {}
            for index, x, y in maps:
                rings = cv2.remap(luma[index], x, y, cv2.INTER_LINEAR)
                frequencies = 2 * rings @ harmonics.T / ANGLE_COUNT
                aggregate = frequencies.mean(axis=0)
                note = aggregate[groups - 1]
                noise = np.median(np.abs(np.delete(aggregate, groups - 1)))
                agreement = abs(note) / max(float(np.abs(frequencies[:, groups - 1]).mean()), .05)
                if abs(note) >= 1. and abs(note) / max(float(noise), .25) >= 1.10 and agreement >= .40:
                    phase[index] = float(np.degrees(np.angle(note)) / groups)
            result[wheel] = phase
        return result


def phase_compare(actual, reference, groups):
    period = 360. / groups

    def wrap(degrees):
        return (degrees + period / 2) % period - period / 2

    output = {}
    for wheel in PARTS:
        comparison = set(actual[wheel]) & set(reference[wheel])
        resolved = []
        resting = []
        rest_offset = []
        for index in sorted(comparison):
            if index - 1 not in comparison:
                continue
            expected = wrap(reference[wheel][index] - reference[wheel][index - 1])
            observed = wrap(actual[wheel][index] - actual[wheel][index - 1])
            if index < 67 and 2.50 <= abs(expected) <= 0.43 * period:
                resolved.append((float(abs(wrap(observed - expected))), expected * observed > 0 and abs(observed) >= 1.50))
            if index >= 67:
                resting.append(abs(observed))
                rest_offset.append(wrap(actual[wheel][index] - reference[wheel][index]))
        steps = len(resolved)
        anchor = float(np.median(rest_offset)) if rest_offset else None
        output[wheel] = {
            "guide_clear_frames": len(reference[wheel]), "final_clear_frames": len(actual[wheel]),
            "resolved_moving_intervals": steps,
            "direction_agreement": float(np.mean([same for _, same in resolved])) if steps else None,
            "median_step_error_degrees": float(np.median([error for error, _ in resolved])) if steps else None,
            "resolved_rest_intervals": len(resting),
            "rest_step_p95_degrees": float(np.quantile(resting, .95)) if resting else None,
            "rest_drift_p95_degrees": float(np.quantile([abs(wrap(angle-anchor)) for angle in rest_offset], .95))
            if rest_offset else None,
        }
    return output


def measure_phase(checker, pictures, make_reference, groups):
    primary = phase_compare(checker.phase(pictures, groups), make_reference(groups), groups)
    for row in primary.values():
        row["moving_harmonic"] = groups
        row["rest_harmonic"] = groups
    missing_rest = [wheel for wheel, row in primary.items() if row["resolved_rest_intervals"] < 12]
    if missing_rest and groups * 2 <= 12:
        # Parallel pairs can hide their group harmonic at the parked pose.
        # Test a second harmonic for stationary frames only: it is too
        # periodic to infer direction reliably on the fastest moving frames.
        doubled = groups * 2
        additional = phase_compare(checker.phase(pictures, doubled), make_reference(doubled), doubled)
        for wheel in missing_rest:
            old, extra = primary[wheel], additional[wheel]
            if extra["resolved_rest_intervals"] >= 12:
                for key in ("resolved_rest_intervals", "rest_step_p95_degrees", "rest_drift_p95_degrees"):
                    old[key] = extra[key]
                old["rest_harmonic"] = doubled
    return primary


def screen(guard, phase):
    def under(region, threshold):
        return region in guard and guard[region]["p95_rgb_mae"] <= threshold

    def motion(wheel):
        side = phase[wheel]
        return (side["resolved_moving_intervals"] >= 10 and side["direction_agreement"] >= .75
                and side["median_step_error_degrees"] <= 12.)

    def stopped(wheel):
        side = phase[wheel]
        return (side["resolved_rest_intervals"] >= 12 and side["rest_step_p95_degrees"] <= 7.
                and side["rest_drift_p95_degrees"] <= 7.)

    return {"outside_continuity": under("outside", 2.5),
            "wheel_arch_continuity": all(under(f"{side}_arch", 3.25) for side in PARTS),
            "tire_to_road_continuity": all(under(f"{side}_contact", 3.25) for side in PARTS),
            "detected_rim_change": all(guard.get(f"{side}_rim", {}).get("median_rgb_mae", 0.) >= 2.5 for side in PARTS),
            **{f"{side}_rolling_phase": motion(side) for side in PARTS},
            **{f"{side}_settled_phase": stopped(side) for side in PARTS}}


def sheet(shot, key, master, candidate, guide, output):
    font = wheel_review.video_api.presentation_font(20)
    brush_image = Image.new("RGB", (1220, 965), "#eff4f6")
    brush = ImageDraw.Draw(brush_image)
    brush.text((17, 13), f"轮毂同刻细节 · {key} · 同一母版、同一裁剪", fill="#183447", font=font)
    for x, title in zip((110, 479, 848), ("母版", "设计引导", "H3 VAE → Hypit 成片")):
        brush.text((x + 7, 51), title, fill="#32566c", font=font)
    for i, frame in enumerate(INSPECT_FRAMES):
        y = 82 + i * 145
        brush.text((11, y + 57), f"{frame / 24:.2f} 秒", fill="#183447", font=font)
        crop = wheel_review.crop_box(shot.poses[frame], candidate.shape[1:3], PARTS)
        for x, path in zip((110, 479, 848), (master, guide, candidate)):
            photo = wheel_review.panel(path[frame], (350, 134), crop)
            wheel_review.insert(brush_image, photo, x, y, 350, 136)
    brush_image.save(output, quality=94, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--delivery", type=Path, help="Verified alternate delivery folder")
    parser.add_argument("--review", type=Path, help="Separate audit output folder")
    parser.add_argument("--ids", type=int, nargs="+", choices=range(1, 101))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--all-sheets", action="store_true", help="Write each delivered video's same-second image")
    parser.add_argument("--guide-only", action="store_true", help="Measure CPU guides only; skip final video checks")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.full and args.ids:
        parser.error("Use --full or explicit IDs")
    selected = set(range(1, 101) if args.full else args.ids or PILOT)
    shot = Shot(args.work.resolve())
    deliver = args.delivery.resolve() if args.delivery else shot.work / "delivery"
    result_path = args.review.resolve() if args.review else shot.work / "review"
    result_path.mkdir(parents=True, exist_ok=True)
    if args.guide_only:
        return guide_audit(shot, result_path, selected)
    checker = WheelAudit(shot, deliver / "master.mp4")
    master_poster = result_path / "master-poster.jpg"
    Image.fromarray(checker.actual_master[0]).save(master_poster, quality=94)
    stats, fingerprints, targets = {}, {}, {}
    expected = wheel_review.expected_phases(MOTION)
    expected_by_frame = {key: dict(enumerate(angles)) for key, angles in expected.items()}
    active = [row for i, row in enumerate(orders(), start=1) if i in selected]
    for key, structure, finish in active:
        record = read(deliver / f"{key}.json")
        clip = deliver / f"{key}.mp4"
        native.delivery.require_hash(clip, record["delivery"]["file_sha256"])
        control = shot.work / "native" / key / "reference.mp4"
        native.delivery.require_hash(control, record["original_h3"]["guide_sha256"])
        if (record["delivery"]["decoded_frames"] != 144
                or record["delivery"]["decoded_pcm_sha256"] != shot.mother["outputs"][0]["decoded_pcm_sha256"]
                or record["original_h3"]["weight_guard"]["rank"] != 3):
            raise ValueError(f"{key}: final master/audio/isolated VAE lineage is incomplete")
        actual, guide = native.high.read(clip), native.high.read(control)
        guard = checker.difference(actual)
        phases = measure_phase(checker, actual, lambda count: checker.phase(guide, count), structure.groups)
        control_phases = measure_phase(checker, guide, lambda _: expected_by_frame, structure.groups)
        stats[key] = {"structure": structure.code, "finish": finish.code, "guard_metrics": guard,
                      "phase_vs_rendered_guide": phases, "screen": screen(guard, phases),
                      "guide_phase_vs_registered_rolling_model": control_phases,
                      "hypit_file": clip.name, "hypit_file_sha256": record["delivery"]["file_sha256"],
                      "decoded_rgb_frames_sha256": record["delivery"]["decoded_rgb_frames_sha256"]}
        fingerprints[key] = checker.appearance(actual)
        targets[key] = checker.appearance(guide)
        if args.all_sheets or len(active) <= 10 or key in {f"wheel-{index:03}" for index in PILOT}:
            comparison = result_path / f"{key}.jpg"
            poster = result_path / f"{key}-poster.jpg"
            sheet(shot, key, checker.actual_master, actual, guide, comparison)
            Image.fromarray(actual[0]).save(poster, quality=94)
            stats[key]["comparison_jpg_sha256"] = native.digest(comparison)
            stats[key]["poster_jpg_sha256"] = native.digest(poster)
        print(f"{key}: {sum(stats[key]['screen'].values())}/8 motion and protection checks pass", flush=True)
    nearest_pair = min(
        ((float(np.mean(np.abs(pixels - other))), a, b) for i, (a, pixels) in enumerate(fingerprints.items())
         for b, other in list(fingerprints.items())[:i]), default=(None, None, None)
    )
    for key, row in stats.items():
        distances = {other: float(np.mean(abs(fingerprints[key] - pixels))) for other, pixels in fingerprints.items()
                     if other != key}
        nearest = min(distances, key=distances.get) if distances else None
        row["nearest_other_output"] = None if nearest is None else {
            "id": nearest, "rgb_mae": distances[nearest], "visible_separation_screen": distances[nearest] >= 2.,
        }
        candidates = {
            "structure": [other for other in targets if stats[other]["finish"] == row["finish"]],
            "finish": [other for other in targets if stats[other]["structure"] == row["structure"]],
        }
        row["appearance"] = {
            dimension: None if len(pairs) == 1 else {
                "own_guide_rgb_mae": float(np.mean(abs(fingerprints[key] - targets[key]))),
                "closest_paired_guide": min(
                    pairs, key=lambda other: float(np.mean(abs(fingerprints[key] - targets[other])))
                ),
            } for dimension, pairs in candidates.items()
        }
    native.dump(result_path / "summary.json", {
        "source": shot.lineage, "frame_count": 144, "duration_s": 6,
        "master_poster_jpg_sha256": native.digest(master_poster),
        "exported_checked": len(stats), "unique_decoded_pictures": len({row["decoded_rgb_frames_sha256"] for row in stats.values()}),
        "motion_and_protection_all_checks_pass": sum(all(row["screen"].values()) for row in stats.values()),
        "candidate_minimum_same_frame_canonical_rgb_mae": nearest_pair[0], "nearest_pair": nearest_pair[1:],
        "same_frame_rgb_visible_separation_threshold": 2.,
        "orders_above_separation_screen": sum(row["nearest_other_output"] is not None
                                            and row["nearest_other_output"]["visible_separation_screen"]
                                            for row in stats.values()),
        "motion_method": "Observable angular harmonic on full visible rings, period depends on design. No absolute RPM.",
        "visual_review": "Full-length human approval is a separate requirement.",
        "orders": stats,
    })


def guide_audit(shot, out, ids):
    source = shot.work / "hypit" / shot.mother["run"] / "master.mp4"
    checker = WheelAudit(shot, source)
    originals = checker.actual_master
    expected = wheel_review.expected_phases(MOTION)
    expected_by_frame = {key: dict(enumerate(angles)) for key, angles in expected.items()}
    rows = {}
    fingerprints = {}
    for index, (key, structure, finish) in enumerate(orders(), start=1):
        if index not in ids:
            continue
        folder = shot.work / "native" / key
        receipt = read(folder / "guide.json")
        control = folder / "reference.mp4"
        native.delivery.require_hash(control, receipt["guide_sha256"])
        guide = native.high.read(control)
        phase = measure_phase(checker, guide, lambda _: expected_by_frame, structure.groups)
        rows[key] = {"reference_raster_sha256": receipt["guide_sha256"], "frame_count": 144,
                     "source_regions_unchanged_before_guide_codec": receipt["protected_pixels_changed_before_encoding"] == 0,
                     "guide_raster_vs_rolling_alignment_model": phase,
                     "outside_guard_guide_raster_vs_hypit_comparison": checker.difference(guide)["outside"]}
        fingerprints[key] = checker.appearance(guide)
        if len(ids) > 10 and index not in PILOT:
            continue
        # Only the rolled guide is present. Do not imply this survived a
        # latent edit or Hypit variant output in this stage.
        canvas = Image.new("RGB", (880, 656), "#eff4f6")
        draw = ImageDraw.Draw(canvas)
        font = wheel_review.video_api.presentation_font(19)
        draw.text((13, 10), f"{key}  {structure.label} · {finish.label} · H3 VAE 处理前", fill="#183447", font=font)
        for row, frame in enumerate((18, 52, 84, 134)):
            y = 42 + row * 151
            box = wheel_review.crop_box(shot.poses[frame], originals.shape[1:3], PARTS)
            left = wheel_review.panel(originals[frame], (352, 136), box)
            right = wheel_review.panel(guide[frame], (352, 136), box)
            angle = expected["front"][frame] - expected["front"][0]
            draw.text((12, y + 45), f"{frame / 24:.2f} 秒\n{angle:.0f}°", fill="#183447", font=font)
            wheel_review.insert(canvas, left, 117, y, 363, 137)
            wheel_review.insert(canvas, right, 487, y, 363, 137)
        canvas.save(out / f"{key}-design-guide.jpg", quality=94, subsampling=0)
    nearest_pair = min(
        ((float(np.mean(abs(first - second))), a, b) for i, (a, first) in enumerate(fingerprints.items())
         for b, second in list(fingerprints.items())[:i]), default=(None, None, None)
    )
    label = "full" if len(ids) == 100 else "-".join(f"{item:03}" for item in sorted(ids))
    native.dump(out / f"guide-audit-{label}.json", {
        "kind": "CPU-rendered registered guide audit only",
        "original_h3_master": shot.lineage,
        "scored_guide_clips": len(rows), "final_variant_videos_scored": 0,
        "minimum_guide_rgb_mae_after_registration": nearest_pair[0], "nearest_registered_guides": nearest_pair[1:],
        "guides": rows,
    })


if __name__ == "__main__":
    main()
