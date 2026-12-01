#!/usr/bin/env python3
"""Run the frozen R3 reflection-exclusion causal development audit."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
COHORT = PROJECT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DESIGN = ROOT / "experiment.json"
R2 = PROJECT / "lienyu-h3-ad-workbench/r2"
sys.path.insert(0, str(R2))
PAINT_PARTS = importlib.import_module("paint_parts")
PAINT_V2 = importlib.import_module("paint_v2")
CASES = (
    "overcast-tram-depot-23103",
    "sunlit-glass-arcade-23106",
    "covered-ferry-exit-23107",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def annotation_mask(spec: list[dict], index: int, shape: tuple[int, int]) -> np.ndarray:
    output = np.zeros(shape, dtype=np.uint8)
    for item in spec:
        start, end = item["start_frame"], item["end_frame"]
        if not start <= index <= end:
            continue
        initial = np.asarray(item["polygon"], dtype=np.float32)
        final = np.asarray(item.get("polygon_end", initial), dtype=np.float32)
        progress = (index - start) / max(1, end - start)
        vertices = initial + (final - initial) * progress
        vertices *= (shape[1] - 1, shape[0] - 1)
        cv2.fillPoly(output, [np.rint(vertices).astype(np.int32)], 1)
    return output.astype(bool)


def weak_red(frame: np.ndarray) -> np.ndarray:
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    blue, green, red = (channel.astype(np.int16) for channel in cv2.split(frame))
    return (
        ((hue <= 16) | (hue >= 163))
        & (saturation >= 25)
        & (value >= 14)
        & (red - green >= 4)
        & (red - blue >= 3)
    )


def control_mask(
    frame: np.ndarray,
    baseline: np.ndarray,
    eligible: np.ndarray,
    target_count: int,
) -> np.ndarray:
    output = np.zeros_like(eligible, dtype=bool)
    locations = np.flatnonzero(eligible)
    if not target_count or not locations.size:
        return output
    hue, saturation, _ = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    blue, green, red = (channel.astype(np.int16) for channel in cv2.split(frame))
    hue_distance = np.minimum(hue.astype(np.int16), 180 - hue.astype(np.int16))
    red_advantage = red - np.maximum(green, blue)
    distance = cv2.distanceTransform((~baseline).astype(np.uint8), cv2.DIST_L2, 3)
    count = min(target_count, locations.size)
    order = np.lexsort(
        (
            locations,
            distance.ravel()[locations],
            -red_advantage.ravel()[locations],
            -saturation.ravel()[locations],
            hue_distance.ravel()[locations],
        )
    )
    output.ravel()[locations[order[:count]]] = True
    return output


def changed_stats(source: list[np.ndarray], edited: list[np.ndarray]) -> dict:
    per_frame = [int(np.any(a != b, axis=2).sum()) for a, b in zip(source, edited)]
    return {
        "frames": int(np.count_nonzero(per_frame)),
        "pixel_frames": int(sum(per_frame)),
        "per_frame_min": int(min(per_frame)),
        "per_frame_median": float(np.median(per_frame)),
        "per_frame_max": int(max(per_frame)),
    }


def comparison_stats(reference: list[np.ndarray], candidate: list[np.ndarray]) -> dict:
    if len(reference) != len(candidate):
        raise ValueError("cannot compare videos with unequal frame counts")
    changed = []
    absolute_sum = 0
    samples = 0
    maximum = 0
    for left, right in zip(reference, candidate):
        delta = np.abs(left.astype(np.int16) - right.astype(np.int16))
        changed.append(int(np.any(delta != 0, axis=2).sum()))
        absolute_sum += int(delta.sum())
        samples += int(delta.size)
        maximum = max(maximum, int(delta.max()))
    return {
        "changed_frames": int(np.count_nonzero(changed)),
        "changed_pixel_frames": int(sum(changed)),
        "rgb_mae_0_255": absolute_sum / samples,
        "max_channel_difference": maximum,
    }


def validate_masks(fields: dict[str, np.ndarray]) -> None:
    foreground = fields["foreground"]
    baseline = fields["baseline_paint"]
    added_f = fields["added_reflection"]
    added_n = fields["added_control"]
    other = fields["other_protection"]
    reflection = fields["reflection"]
    frozen = fields["frozen_protected"]
    if np.any(baseline & ~foreground):
        raise RuntimeError("frozen baseline paint leaves frozen foreground")
    if np.any(added_f & (baseline | other | ~foreground)):
        raise RuntimeError(
            "reflection intervention violates a frozen non-reflection exclusion"
        )
    if np.any(added_n & (baseline | added_f | frozen | reflection | ~foreground)):
        raise RuntimeError(
            "control intervention violates frozen protection or reflection separation"
        )


def run_case(case: str) -> dict:
    source = COHORT / "source-only" / case / "source.mp4"
    annotations_path = COHORT / "source-annotations" / f"{case}.json"
    frozen_mask = COHORT / "masks" / case / "revised.npz"
    baseline_run = COHORT / "results" / "runs" / f"{case}--annotated"
    baseline_receipt = read_json(baseline_run / "receipt.json")
    annotations = read_json(annotations_path)
    frames, rate = PAINT_PARTS.decode(source)
    if len(frames) != 144 or rate != 24:
        raise ValueError(
            f"unexpected R3 source timing for {case}: {len(frames)} at {rate}"
        )
    if digest(source) != annotations["source_sha256"]:
        raise ValueError(f"source-only annotation hash mismatch for {case}")
    if digest(frozen_mask) != baseline_receipt["mask_input_sha256"]:
        raise ValueError(f"frozen revised mask hash mismatch for {case}")

    with np.load(frozen_mask, allow_pickle=False) as saved:
        baseline_paint = saved["paint"].astype(bool)
        foreground = saved["foreground"].astype(bool)
        frozen_protected = saved["protected"].astype(bool)
        direct_detections = int(saved["direct_detections"])
    archived_masks_path = baseline_run / "masks.npz"
    with np.load(archived_masks_path, allow_pickle=False) as archived:
        archived_arrays_equal = all(
            np.array_equal(archived[name] != 0, value)
            for name, value in (
                ("paint", baseline_paint),
                ("foreground", foreground),
                ("protected", frozen_protected),
            )
        )
    if not archived_arrays_equal:
        raise RuntimeError(
            f"archived annotated run does not use revised masks for {case}"
        )

    shape = frames[0].shape[:2]
    reflection = np.zeros_like(baseline_paint)
    explicit_other = np.zeros_like(baseline_paint)
    include = np.zeros_like(baseline_paint)
    red = np.zeros_like(baseline_paint)
    reflection_spec = [
        item for item in annotations["exclude"] if item.get("kind") == "reflection"
    ]
    other_spec = [
        item for item in annotations["exclude"] if item.get("kind") != "reflection"
    ]
    for index, frame in enumerate(frames):
        reflection[index] = annotation_mask(reflection_spec, index, shape)
        explicit_other[index] = annotation_mask(other_spec, index, shape)
        include[index] = annotation_mask(annotations["include"], index, shape)
        red[index] = weak_red(frame)

    other_protection = (frozen_protected & ~reflection) | explicit_other
    added_reflection = (
        red & reflection & include & foreground & ~other_protection & ~baseline_paint
    )
    added_control = np.zeros_like(added_reflection)
    target_counts = added_reflection.sum(axis=(1, 2)).astype(np.int64)
    capacity = np.zeros(len(frames), dtype=np.int64)
    for index, frame in enumerate(frames):
        eligible = (
            foreground[index]
            & ~frozen_protected[index]
            & ~reflection[index]
            & ~baseline_paint[index]
            & ~added_reflection[index]
        )
        capacity[index] = int(eligible.sum())
        added_control[index] = control_mask(
            frame, baseline_paint[index], eligible, int(target_counts[index])
        )

    fields = {
        "baseline_paint": baseline_paint,
        "reflection": reflection,
        "other_protection": other_protection,
        "added_reflection": added_reflection,
        "added_control": added_control,
        "f_paint": baseline_paint | added_reflection,
        "n_paint": baseline_paint | added_control,
        "foreground": foreground,
        "frozen_protected": frozen_protected,
        "weak_red": red,
    }
    validate_masks(fields)

    hue = baseline_receipt["target_hue"]
    baseline_frames = [
        PAINT_PARTS.transfer(frame, mask, hue)
        for frame, mask in zip(frames, baseline_paint)
    ]
    f_frames = [
        PAINT_PARTS.transfer(frame, mask, hue)
        for frame, mask in zip(frames, fields["f_paint"])
    ]
    n_frames = [
        PAINT_PARTS.transfer(frame, mask, hue)
        for frame, mask in zip(frames, fields["n_paint"])
    ]
    baseline_preencode = changed_stats(frames, baseline_frames)
    if (
        baseline_preencode["pixel_frames"]
        != baseline_receipt["changed_pixels_before_encode"]
    ):
        raise RuntimeError(
            f"baseline pre-encode changed-pixel count mismatch for {case}"
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    case_output = RESULTS / case
    case_output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{case}-", dir=RESULTS) as temporary:
        staging = Path(temporary)
        np.savez_compressed(
            staging / "masks.npz",
            **{name: value.astype(np.uint8) for name, value in fields.items()},
            include=include.astype(np.uint8),
            explicit_other=explicit_other.astype(np.uint8),
            control_target_per_frame=target_counts,
            control_capacity_per_frame=capacity,
            direct_detections=direct_detections,
            source_sha256=digest(source),
            frozen_mask_sha256=digest(frozen_mask),
            experiment_sha256=digest(DESIGN),
        )
        media = (
            ("baseline-recomputed.mp4", baseline_paint, frozen_protected),
            ("reflection-released.mp4", fields["f_paint"], other_protection),
            ("control.mp4", fields["n_paint"], frozen_protected),
        )
        for name, paint, protected in media:
            arm = staging / name.removesuffix(".mp4")
            arm.mkdir()
            PAINT_V2.render(
                source,
                frames,
                {"paint": paint, "protected": protected},
                rate,
                hue,
                arm,
            )
            os.replace(arm / "video.mp4", staging / name)
        for name in (
            "masks.npz",
            "baseline-recomputed.mp4",
            "reflection-released.mp4",
            "control.mp4",
        ):
            os.replace(staging / name, case_output / name)

    decoded_baseline, baseline_rate = PAINT_PARTS.decode(
        case_output / "baseline-recomputed.mp4"
    )
    decoded_f, f_rate = PAINT_PARTS.decode(case_output / "reflection-released.mp4")
    decoded_n, n_rate = PAINT_PARTS.decode(case_output / "control.mp4")
    archived_baseline, archived_rate = PAINT_PARTS.decode(baseline_run / "video.mp4")
    if any(
        len(video) != len(frames)
        for video in (decoded_baseline, decoded_f, decoded_n, archived_baseline)
    ) or any(value != rate for value in (baseline_rate, f_rate, n_rate, archived_rate)):
        raise RuntimeError(f"encoded delivery timing mismatch for {case}")
    source_audio = PAINT_PARTS.audio_hash(source)
    audio_preserved = all(
        PAINT_PARTS.audio_hash(path) == source_audio
        for path in (
            case_output / "baseline-recomputed.mp4",
            case_output / "reflection-released.mp4",
            case_output / "control.mp4",
            baseline_run / "video.mp4",
        )
    )
    if not audio_preserved:
        raise RuntimeError(f"decoded audio changed for {case}")

    actual_control = added_control.sum(axis=(1, 2)).astype(np.int64)
    matched = (target_counts > 0) & (actual_control == target_counts)
    short = (target_counts > 0) & (actual_control < target_counts)
    weak_red_control = int((added_control & red).sum())
    control_total = int(actual_control.sum())
    representative = int(np.argmax(target_counts))
    baseline_delivery_comparison = comparison_stats(archived_baseline, decoded_baseline)
    measurement = {
        "case": case,
        "development_set": True,
        "source_frames": len(frames),
        "source_rate": str(rate),
        "target_hue": hue,
        "added_h3_calls": 0,
        "input_hashes": {
            "source": digest(source),
            "annotations": digest(annotations_path),
            "frozen_revised_mask": digest(frozen_mask),
            "archived_baseline_video": digest(baseline_run / "video.mp4"),
            "experiment": digest(DESIGN),
        },
        "baseline_reproduction": {
            "frozen_and_archived_mask_arrays_equal": archived_arrays_equal,
            "frozen_and_archived_mask_files_equal": digest(frozen_mask)
            == digest(archived_masks_path),
            "preencode_changed_pixels": baseline_preencode["pixel_frames"],
            "receipt_changed_pixels": baseline_receipt["changed_pixels_before_encode"],
            "decoded_delivery_exact": baseline_delivery_comparison["changed_frames"]
            == 0,
            "delivery_vs_archived": baseline_delivery_comparison,
            "encoding_disclosure": (
                "The local rebuild uses the same archived frames, transfer function, and render "
                "entry point, but its decoded H.264 delivery differs from the archived R3 file. "
                "Treatment-effect delivery comparisons therefore use the local recomputed B0."
            ),
        },
        "reflection_release": {
            "eligible_pixel_frames": int(target_counts.sum()),
            "frames_with_added_pixels": int(np.count_nonzero(target_counts)),
            "per_frame_min": int(target_counts.min()),
            "per_frame_median": float(np.median(target_counts)),
            "per_frame_max": int(target_counts.max()),
            "preencode_vs_source": changed_stats(frames, f_frames),
            "preencode_vs_recomputed_baseline": comparison_stats(
                baseline_frames, f_frames
            ),
            "delivery_vs_archived_baseline": comparison_stats(
                archived_baseline, decoded_f
            ),
            "delivery_vs_recomputed_baseline": comparison_stats(
                decoded_baseline, decoded_f
            ),
        },
        "control": {
            "target_pixel_frames": int(target_counts.sum()),
            "actual_pixel_frames": control_total,
            "shortfall_pixel_frames": int((target_counts - actual_control).sum()),
            "frames_with_shortfall": int(np.count_nonzero(short)),
            "positive_f_area_matched_frames": int(np.count_nonzero(matched)),
            "positive_f_area_matched_pixel_frames": int(target_counts[matched].sum()),
            "positive_f_shortfall_frames": int(np.count_nonzero(short)),
            "weak_red_actual_pixel_frames": weak_red_control,
            "weak_red_fraction": weak_red_control / control_total
            if control_total
            else None,
            "area_matched_all_positive_f_frames": bool(
                np.all(~(target_counts > 0) | matched)
            ),
            "preencode_vs_source": changed_stats(frames, n_frames),
            "preencode_vs_recomputed_baseline": comparison_stats(
                baseline_frames, n_frames
            ),
            "delivery_vs_archived_baseline": comparison_stats(
                archived_baseline, decoded_n
            ),
            "delivery_vs_recomputed_baseline": comparison_stats(
                decoded_baseline, decoded_n
            ),
        },
        "audio_preserved": audio_preserved,
        "representative_frame": representative,
        "outputs": {
            name: digest(case_output / name)
            for name in (
                "masks.npz",
                "baseline-recomputed.mp4",
                "reflection-released.mp4",
                "control.mp4",
            )
        },
    }
    measurement_path = case_output / "measurements.json"
    measurement_path.write_text(
        json.dumps(measurement, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return measurement


def labeled(
    frame: np.ndarray, title: str, roi: tuple[int, int, int, int] | None
) -> np.ndarray:
    output = frame.copy()
    if roi:
        x0, y0, x1, y1 = roi
        cv2.rectangle(output, (x0, y0), (x1, y1), (0, 220, 255), 2)
        crop = frame[y0 : y1 + 1, x0 : x1 + 1]
        if crop.size:
            target_width = min(150, output.shape[1] // 2)
            scale = target_width / crop.shape[1]
            zoom = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
            )
            zoom_height, zoom_width = zoom.shape[:2]
            if zoom_height < output.shape[0] - 32:
                output[-zoom_height:, -zoom_width:] = zoom
                cv2.rectangle(
                    output,
                    (output.shape[1] - zoom_width, output.shape[0] - zoom_height),
                    (output.shape[1] - 1, output.shape[0] - 1),
                    (255, 255, 255),
                    1,
                )
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (12, 18, 30), -1)
    cv2.putText(
        output,
        title,
        (9, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 248, 252),
        1,
        cv2.LINE_AA,
    )
    return output


def make_figure(measurements: list[dict]) -> Path:
    rows = []
    for measurement in measurements:
        case = measurement["case"]
        index = measurement["representative_frame"]
        source, _ = PAINT_PARTS.decode(COHORT / "source-only" / case / "source.mp4")
        baseline, _ = PAINT_PARTS.decode(RESULTS / case / "baseline-recomputed.mp4")
        reflection, _ = PAINT_PARTS.decode(RESULTS / case / "reflection-released.mp4")
        control, _ = PAINT_PARTS.decode(RESULTS / case / "control.mp4")
        with np.load(RESULTS / case / "masks.npz", allow_pickle=False) as masks:
            added = masks["added_reflection"][index] != 0
        locations = cv2.findNonZero(added.astype(np.uint8))
        roi = None
        if locations is not None:
            x, y, width, height = cv2.boundingRect(locations)
            margin = 5
            roi = (
                max(0, x - margin),
                max(29, y - margin),
                min(source[index].shape[1] - 1, x + width - 1 + margin),
                min(source[index].shape[0] - 1, y + height - 1 + margin),
            )
        delta = np.abs(
            reflection[index].astype(np.int16) - baseline[index].astype(np.int16)
        )
        delta = np.clip(delta * 4, 0, 255).astype(np.uint8)
        shortfall = measurement["control"]["shortfall_pixel_frames"]
        row = np.hstack(
            [
                labeled(source[index], f"{case}  source  f={index}", roi),
                labeled(baseline[index], "B0 local rebuild", roi),
                labeled(reflection[index], "F reflection released", roi),
                labeled(delta, "abs(F-B0) x4", roi),
                labeled(control[index], f"N control  shortfall={shortfall}", roi),
            ]
        )
        rows.append(row)
    figure = np.vstack(rows)
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "reflection-causal-comparison.jpg"
    if not cv2.imwrite(str(path), figure, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError("failed to write comparison figure")
    return path


def main() -> None:
    cv2.setNumThreads(2)
    design = read_json(DESIGN)
    if (
        design.get("status") != "frozen_before_render"
        or tuple(design.get("cases", ())) != CASES
    ):
        raise ValueError("experiment.json is not the expected frozen design")
    measurements = [run_case(case) for case in CASES]
    figure = make_figure(measurements)
    summary = {
        "experiment_id": design["experiment_id"],
        "experiment_sha256": digest(DESIGN),
        "scope": design["scope"],
        "cases": measurements,
        "totals": {
            "source_videos": len(measurements),
            "source_frames": sum(item["source_frames"] for item in measurements),
            "added_h3_calls": 0,
            "reflection_eligible_pixel_frames": sum(
                item["reflection_release"]["eligible_pixel_frames"]
                for item in measurements
            ),
            "reflection_frames_with_added_pixels": sum(
                item["reflection_release"]["frames_with_added_pixels"]
                for item in measurements
            ),
            "control_target_pixel_frames": sum(
                item["control"]["target_pixel_frames"] for item in measurements
            ),
            "control_actual_pixel_frames": sum(
                item["control"]["actual_pixel_frames"] for item in measurements
            ),
            "control_shortfall_pixel_frames": sum(
                item["control"]["shortfall_pixel_frames"] for item in measurements
            ),
            "control_positive_f_area_matched_frames": sum(
                item["control"]["positive_f_area_matched_frames"]
                for item in measurements
            ),
            "control_positive_f_area_matched_pixel_frames": sum(
                item["control"]["positive_f_area_matched_pixel_frames"]
                for item in measurements
            ),
            "control_positive_f_shortfall_frames": sum(
                item["control"]["positive_f_shortfall_frames"] for item in measurements
            ),
        },
        "figure": {
            "path": str(figure.relative_to(ROOT)),
            "sha256": digest(figure),
        },
        "interpretation": (
            "This is a revealed three-video development audit. It isolates the existing reflection "
            "exclusion under a red-signal and existing-include gate. It is not an R4 result, a blind "
            "score, or evidence that 0/9 has become 9/9."
        ),
    }
    summary_path = RESULTS / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
