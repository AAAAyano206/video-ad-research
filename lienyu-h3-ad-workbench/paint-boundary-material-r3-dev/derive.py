#!/usr/bin/env python3
"""Derive frozen glass and wheel boundary candidates from source-side R3 evidence."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
R2 = PROJECT / "lienyu-h3-ad-workbench/r2"
COHORT = PROJECT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
ROUND08 = PROJECT / "lienyu-h3-ad-workbench/paint-mask-causal-r3-dev/results"
RESULTS = ROOT / "results"
DESIGN = ROOT / "design.json"
CASES = (
    "overcast-tram-depot-23103",
    "sunlit-glass-arcade-23106",
    "covered-ferry-exit-23107",
)
RING_RADIUS = 4
MAX_DISTANCE = 10.0
BLOCKED_KINDS = frozenset(
    {"reflection", "tail_lamp", "other_lamp", "occluder", "uncertain"}
)
sys.path.insert(0, str(R2))
PAINT_PARTS = importlib.import_module("paint_parts")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def array_digest(array: np.ndarray) -> str:
    value = hashlib.sha256()
    value.update(array.dtype.str.encode())
    value.update(json.dumps(array.shape).encode())
    value.update(np.ascontiguousarray(array).tobytes())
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


def boundary_band(mask: np.ndarray) -> np.ndarray:
    kernel = PAINT_PARTS.kernel(RING_RADIUS)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    return dilated & ~eroded


def distribution(values: np.ndarray) -> dict:
    return {
        "total_pixel_frames": int(values.sum()),
        "frames_with_pixels": int(np.count_nonzero(values)),
        "per_frame_min": int(values.min()),
        "per_frame_median": float(np.median(values)),
        "per_frame_max": int(values.max()),
        "per_frame": values.astype(int).tolist(),
    }


def validate(fields: dict[str, np.ndarray]) -> None:
    previous = fields["previous_f_paint"]
    glass = fields["added_glass"]
    wheels = fields["added_wheels"]
    foreground = fields["foreground"]
    blocked = fields["remaining_protection"]
    reflection = fields["reflection"]
    glass_label = fields["glass_label"]
    wheels_label = fields["wheels_label"]
    strong = fields["strong_red"]
    near = fields["near_f_paint"]
    if np.any(previous & ~foreground):
        raise RuntimeError("round-08 F paint leaves the frozen foreground")
    if np.any(glass & (previous | blocked | reflection | wheels_label | ~foreground)):
        raise RuntimeError("glass candidates violate a preserved region")
    if np.any(wheels & (previous | blocked | reflection | glass_label | ~foreground)):
        raise RuntimeError("wheel candidates violate a preserved region")
    if np.any(glass & wheels):
        raise RuntimeError("glass and wheel candidates overlap")
    if np.any((glass | wheels) & ~(strong & near)):
        raise RuntimeError("a candidate fails the frozen color or distance gate")
    if not np.array_equal(fields["combined_paint"], previous | glass | wheels):
        raise RuntimeError("combined paint differs from the frozen union rule")


def derive_case(case: str) -> dict:
    source = COHORT / "source-only" / case / "source.mp4"
    annotations_path = COHORT / "source-annotations" / f"{case}.json"
    round08_path = ROUND08 / case / "masks.npz"
    annotations = read_json(annotations_path)
    frames, rate = PAINT_PARTS.decode(source)
    if len(frames) != 144 or rate != 24:
        raise ValueError(f"unexpected source timing for {case}")
    if digest(source) != annotations["source_sha256"]:
        raise ValueError(f"source annotation hash mismatch for {case}")

    with np.load(round08_path, allow_pickle=False) as saved:
        previous = saved["f_paint"].astype(bool)
        foreground = saved["foreground"].astype(bool)
        frozen_protected = saved["frozen_protected"].astype(bool)
        round08_source_hash = str(saved["source_sha256"].item())
    if round08_source_hash != digest(source):
        raise ValueError(f"round-08 source hash mismatch for {case}")

    shape = frames[0].shape[:2]
    fields = {
        name: np.zeros_like(previous)
        for name in (
            "glass_label",
            "wheels_label",
            "reflection",
            "explicit_blocked",
            "glass_ring",
            "wheels_ring",
            "strong_red",
            "near_f_paint",
        )
    }
    glass_spec = [
        item for item in annotations["exclude"] if item.get("kind") == "glass"
    ]
    wheels_spec = [
        item for item in annotations["exclude"] if item.get("kind") == "wheels"
    ]
    reflection_spec = [
        item for item in annotations["exclude"] if item.get("kind") == "reflection"
    ]
    blocked_spec = [
        item for item in annotations["exclude"] if item.get("kind") in BLOCKED_KINDS
    ]
    for index, frame in enumerate(frames):
        fields["glass_label"][index] = annotation_mask(glass_spec, index, shape)
        fields["wheels_label"][index] = annotation_mask(wheels_spec, index, shape)
        fields["reflection"][index] = annotation_mask(reflection_spec, index, shape)
        fields["explicit_blocked"][index] = annotation_mask(blocked_spec, index, shape)
        fields["glass_ring"][index] = boundary_band(fields["glass_label"][index])
        fields["wheels_ring"][index] = boundary_band(fields["wheels_label"][index])
        _, fields["strong_red"][index] = PAINT_PARTS.red_support(frame)
        distance = cv2.distanceTransform(
            (~previous[index]).astype(np.uint8), cv2.DIST_L2, 5
        )
        fields["near_f_paint"][index] = distance <= MAX_DISTANCE

    releaseable = fields["glass_label"] | fields["wheels_label"]
    remaining_protection = (
        (frozen_protected & ~releaseable)
        | fields["explicit_blocked"]
        | fields["reflection"]
    )
    common = (
        fields["strong_red"]
        & fields["near_f_paint"]
        & foreground
        & ~previous
        & ~remaining_protection
    )
    label_overlap = fields["glass_label"] & fields["wheels_label"]
    added_glass = (
        common & fields["glass_ring"] & ~fields["wheels_label"] & ~label_overlap
    )
    added_wheels = (
        common & fields["wheels_ring"] & ~fields["glass_label"] & ~label_overlap
    )
    fields.update(
        {
            "previous_f_paint": previous,
            "foreground": foreground,
            "frozen_protected": frozen_protected,
            "remaining_protection": remaining_protection,
            "label_overlap": label_overlap,
            "added_glass": added_glass,
            "added_wheels": added_wheels,
            "combined_paint": previous | added_glass | added_wheels,
        }
    )
    validate(fields)

    case_output = RESULTS / case
    case_output.mkdir(parents=True, exist_ok=True)
    arrays = {name: value.astype(np.uint8) for name, value in fields.items()}
    np.savez_compressed(
        case_output / "masks.npz",
        **arrays,
        design_sha256=digest(DESIGN),
        source_sha256=digest(source),
        annotations_sha256=digest(annotations_path),
        round08_masks_sha256=digest(round08_path),
        source_rate=str(rate),
        source_frames=len(frames),
        ring_radius=RING_RADIUS,
        max_distance=MAX_DISTANCE,
    )
    glass_counts = added_glass.sum(axis=(1, 2)).astype(np.int64)
    wheels_counts = added_wheels.sum(axis=(1, 2)).astype(np.int64)
    combined_counts = (added_glass | added_wheels).sum(axis=(1, 2)).astype(np.int64)
    return {
        "case": case,
        "source_frames": len(frames),
        "source_rate": str(rate),
        "input_hashes": {
            "source": digest(source),
            "annotations": digest(annotations_path),
            "round08_masks": digest(round08_path),
            "design": digest(DESIGN),
        },
        "glass_boundary": distribution(glass_counts),
        "wheels_boundary": distribution(wheels_counts),
        "combined_addition": distribution(combined_counts),
        "array_sha256": {name: array_digest(value) for name, value in arrays.items()},
    }


def main() -> None:
    cv2.setNumThreads(2)
    design = read_json(DESIGN)
    if (
        design.get("status") != "frozen_before_run"
        or tuple(design.get("cases", ())) != CASES
    ):
        raise ValueError("design.json is not the expected frozen experiment")
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = [derive_case(case) for case in CASES]
    summary = {
        "experiment_id": design["experiment_id"],
        "scope": design["scope"],
        "design_sha256": digest(DESIGN),
        "cases": cases,
        "totals": {
            "source_videos": len(cases),
            "source_frames": sum(item["source_frames"] for item in cases),
            "added_h3_calls": 0,
            "glass_boundary_pixel_frames": sum(
                item["glass_boundary"]["total_pixel_frames"] for item in cases
            ),
            "wheels_boundary_pixel_frames": sum(
                item["wheels_boundary"]["total_pixel_frames"] for item in cases
            ),
            "combined_addition_pixel_frames": sum(
                item["combined_addition"]["total_pixel_frames"] for item in cases
            ),
            "combined_frames_with_additions": sum(
                item["combined_addition"]["frames_with_pixels"] for item in cases
            ),
        },
        "interpretation": (
            "These masks are source-only candidates for independent material classification. "
            "Selection is not a paint truth label and is not a qualification result."
        ),
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
