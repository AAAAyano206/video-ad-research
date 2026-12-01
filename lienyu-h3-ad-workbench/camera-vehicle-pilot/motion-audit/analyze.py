#!/usr/bin/env python3
"""Measure red-vehicle and background-motion proxies in frozen H3 clips."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "design.json"
INTENTS = ("parked-locked", "forward-locked", "reverse-locked", "parked-dolly-away")
SEEDS = (24101, 24102, 24103)
FRAME_COUNT = 144
FRAME_RATE = 24
SIZE = (384, 256)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if (
        (width, height) != SIZE
        or len(frames) != FRAME_COUNT
        or abs(fps - FRAME_RATE) > 1e-6
    ):
        raise ValueError(
            f"unexpected media layout for {path}: {width}x{height}, {fps:g} fps, {len(frames)} frames"
        )
    return frames


def red_candidates(frame: np.ndarray) -> list[dict]:
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    mask = (((hue <= 16) | (hue >= 163)) & (saturation >= 55) & (value >= 25)).astype(
        np.uint8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        center_x, center_y = map(float, centers[label])
        if area < 20 or center_y > frame.shape[0] * 0.90:
            continue
        component = labels == label
        candidates.append(
            {
                "box": (x, y, width, height),
                "center": (center_x, center_y),
                "area": int(component.sum()),
            }
        )
    return candidates


def track_red(frames: list[np.ndarray]) -> list[dict | None]:
    result: list[dict | None] = []
    previous = None
    diagonal = float(np.hypot(*SIZE))
    for frame in frames:
        candidates = red_candidates(frame)
        if previous is None:
            candidates = [
                item
                for item in candidates
                if SIZE[0] * 0.05 <= item["center"][0] <= SIZE[0] * 0.95
            ]
            chosen = max(candidates, key=lambda item: item["area"], default=None)
        else:
            plausible = [
                item
                for item in candidates
                if np.hypot(
                    item["center"][0] - previous[0],
                    item["center"][1] - previous[1],
                )
                <= diagonal * 0.28
            ]
            chosen = min(
                plausible,
                key=lambda item: (
                    np.hypot(
                        item["center"][0] - previous[0],
                        item["center"][1] - previous[1],
                    ),
                    -item["area"],
                ),
                default=None,
            )
        if chosen is not None:
            previous = chosen["center"]
        result.append(chosen)
    return result


def box_exclusion(
    shape: tuple[int, int], first: dict | None, second: dict | None
) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for item in (first, second):
        if item is None:
            continue
        x, y, width, height = item["box"]
        cv2.rectangle(mask, (x, y), (x + width - 1, y + height - 1), 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    return cv2.dilate(mask, kernel)


def pair_motion(
    first: np.ndarray,
    second: np.ndarray,
    first_box: dict | None,
    second_box: dict | None,
) -> dict:
    gray_a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    excluded = box_exclusion(gray_a.shape, first_box, second_box)
    points = cv2.goodFeaturesToTrack(
        gray_a,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=6,
        mask=cv2.bitwise_not(excluded),
        blockSize=7,
    )
    luma_mad = float(np.mean(np.abs(gray_a.astype(np.int16) - gray_b.astype(np.int16))))
    if points is None or len(points) < 20:
        return {"valid": False, "reason": "too_few_features", "luma_mad": luma_mad}
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_a,
        gray_b,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if moved is None or status is None:
        return {"valid": False, "reason": "flow_failed", "luma_mad": luma_mad}
    old = points[status.ravel() == 1].reshape(-1, 2)
    new = moved[status.ravel() == 1].reshape(-1, 2)
    if len(old) < 20:
        return {"valid": False, "reason": "too_few_tracks", "luma_mad": luma_mad}
    transform, inliers = cv2.estimateAffinePartial2D(
        old,
        new,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    if transform is None or inliers is None:
        return {"valid": False, "reason": "affine_failed", "luma_mad": luma_mad}
    inlier_count = int(inliers.sum())
    inlier_fraction = inlier_count / len(old)
    if inlier_count < 12 or inlier_fraction < 0.45:
        return {
            "valid": False,
            "reason": "weak_consensus",
            "tracked": len(old),
            "inliers": inlier_count,
            "inlier_fraction": inlier_fraction,
            "luma_mad": luma_mad,
        }
    a, b, tx = map(float, transform[0])
    _, _, ty = map(float, transform[1])
    flow = np.linalg.norm(new - old, axis=1)
    scale = float(np.hypot(a, b))
    return {
        "valid": True,
        "tracked": len(old),
        "inliers": inlier_count,
        "inlier_fraction": inlier_fraction,
        "median_feature_flow_px": float(np.median(flow)),
        "translation_x_px": tx,
        "translation_y_px": ty,
        "translation_magnitude_px": float(np.hypot(tx, ty)),
        "scale": scale,
        "affine": transform.tolist(),
        "luma_mad": luma_mad,
    }


def window_summary(track: list[dict | None], start: int, end: int) -> dict | None:
    items = [item for item in track[start : end + 1] if item is not None]
    if not items:
        return None
    return {
        "valid_frames": len(items),
        "center_x_px": float(np.median([item["center"][0] for item in items])),
        "center_y_px": float(np.median([item["center"][1] for item in items])),
        "width_px": float(np.median([item["box"][2] for item in items])),
        "height_px": float(np.median([item["box"][3] for item in items])),
        "red_area_px": float(np.median([item["area"] for item in items])),
    }


def analyze_clip(path: Path) -> tuple[dict, list[np.ndarray], list[dict | None]]:
    frames = decode(path)
    vehicle = track_red(frames)
    pairs = [
        pair_motion(
            frames[index], frames[index + 1], vehicle[index], vehicle[index + 1]
        )
        for index in range(FRAME_COUNT - 1)
    ]
    valid = [item for item in pairs if item["valid"]]
    cumulative = np.eye(3, dtype=np.float64)
    for item in pairs:
        if not item["valid"]:
            continue
        step = np.eye(3, dtype=np.float64)
        step[:2] = np.asarray(item["affine"])
        cumulative = step @ cumulative
    beginning = window_summary(vehicle, 0, 11)
    ending = window_summary(vehicle, 132, 143)
    vehicle_summary = {
        "valid_frames": sum(item is not None for item in vehicle),
        "missing_indices_zero_based": [
            i for i, item in enumerate(vehicle) if item is None
        ],
        "start_window": beginning,
        "end_window": ending,
        "center_shift_px": None,
        "center_shift_start_widths": None,
        "width_ratio_end_over_start": None,
    }
    if beginning is not None and ending is not None and beginning["width_px"] > 0:
        shift = ending["center_x_px"] - beginning["center_x_px"]
        vehicle_summary.update(
            center_shift_px=shift,
            center_shift_start_widths=shift / beginning["width_px"],
            width_ratio_end_over_start=ending["width_px"] / beginning["width_px"],
        )
    reasons = Counter(item.get("reason") for item in pairs if not item["valid"])
    background_summary = {
        "valid_pairs": len(valid),
        "total_pairs": len(pairs),
        "unreliable_indices_zero_based": [
            i for i, item in enumerate(pairs) if not item["valid"]
        ],
        "unreliable_reasons": reasons,
        "median_feature_flow_px": float(
            np.median([item["median_feature_flow_px"] for item in valid])
        )
        if valid
        else None,
        "median_translation_magnitude_px": float(
            np.median([item["translation_magnitude_px"] for item in valid])
        )
        if valid
        else None,
        "median_scale": float(np.median([item["scale"] for item in valid]))
        if valid
        else None,
        "cumulative_affine": cumulative.tolist(),
        "cumulative_translation_px": [float(cumulative[0, 2]), float(cumulative[1, 2])],
        "cumulative_scale": float(np.hypot(cumulative[0, 0], cumulative[0, 1])),
        "max_adjacent_luma_mad": max(item["luma_mad"] for item in pairs),
        "max_adjacent_luma_mad_pair_zero_based": int(
            np.argmax([item["luma_mad"] for item in pairs])
        ),
    }
    return (
        {
            "vehicle_red_proxy": vehicle_summary,
            "vehicle_frame_proxy": [
                None
                if item is None
                else {
                    "box": list(item["box"]),
                    "center": list(item["center"]),
                    "red_area_px": item["area"],
                }
                for item in vehicle
            ],
            "background_motion_proxy": background_summary,
            "pair_measurements": pairs,
        },
        frames,
        vehicle,
    )


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    cases = data["cases"] if isinstance(data, dict) else data
    if not isinstance(cases, list):
        raise TypeError("manifest needs a cases list")
    expected = {(seed, intent) for seed in SEEDS for intent in INTENTS}
    found = {(item.get("seed"), item.get("intent")) for item in cases}
    if found != expected or len(cases) != len(expected):
        raise ValueError(f"manifest case matrix differs: {found ^ expected}")
    for item in cases:
        required = {"id", "seed", "intent", "video", "video_sha256"}
        if not required <= set(item):
            raise ValueError(f"manifest item lacks {sorted(required - set(item))}")
        video = (path.parent / item["video"]).resolve()
        if not video.is_file() or digest(video) != item["video_sha256"]:
            raise ValueError(f"video missing or hash differs for {item['id']}")
        item["_video"] = video
    return cases


def summarize_intent(results: list[dict], intent: str) -> dict:
    group = [item for item in results if item["intent"] == intent]
    shifts = [
        item["vehicle_red_proxy"]["center_shift_px"]
        for item in group
        if item["vehicle_red_proxy"]["center_shift_px"] is not None
    ]
    widths = [
        item["vehicle_red_proxy"]["width_ratio_end_over_start"]
        for item in group
        if item["vehicle_red_proxy"]["width_ratio_end_over_start"] is not None
    ]
    flows = [
        item["background_motion_proxy"]["median_feature_flow_px"] for item in group
    ]
    cumulative_scales = [
        item["background_motion_proxy"]["cumulative_scale"] for item in group
    ]
    return {
        "clips": len(group),
        "vehicle_proxy_valid_frames": sum(
            item["vehicle_red_proxy"]["valid_frames"] for item in group
        ),
        "vehicle_center_shift_px_by_seed": {
            str(item["seed"]): item["vehicle_red_proxy"]["center_shift_px"]
            for item in group
        },
        "vehicle_center_shift_px_median_measurable": float(np.median(shifts))
        if shifts
        else None,
        "vehicle_width_ratio_by_seed": {
            str(item["seed"]): item["vehicle_red_proxy"]["width_ratio_end_over_start"]
            for item in group
        },
        "vehicle_width_ratio_median_measurable": float(np.median(widths))
        if widths
        else None,
        "background_median_feature_flow_px_by_seed": {
            str(item["seed"]): item["background_motion_proxy"]["median_feature_flow_px"]
            for item in group
        },
        "background_feature_flow_px_median_across_clips": float(np.median(flows)),
        "background_cumulative_scale_by_seed": {
            str(item["seed"]): item["background_motion_proxy"]["cumulative_scale"]
            for item in group
        },
        "background_cumulative_scale_median_across_clips": float(
            np.median(cumulative_scales)
        ),
        "background_valid_pairs": sum(
            item["background_motion_proxy"]["valid_pairs"] for item in group
        ),
        "background_total_pairs": len(group) * 143,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--output", type=Path, default=HERE / "results" / "measurements.json"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("choose a fresh output path to preserve the prior measurement")
    cases = load_manifest(args.manifest.resolve())
    results = []
    for case in sorted(
        cases, key=lambda item: (item["seed"], INTENTS.index(item["intent"]))
    ):
        measurement, _, _ = analyze_clip(case["_video"])
        results.append(
            {
                "id": case["id"],
                "seed": case["seed"],
                "intent": case["intent"],
                "video": str(case["_video"]),
                "video_sha256": case["video_sha256"],
                **measurement,
            }
        )
        print(
            case["id"],
            measurement["vehicle_red_proxy"]["valid_frames"],
            measurement["background_motion_proxy"]["valid_pairs"],
        )
    write_json(
        output,
        {
            "experiment_id": "h3-camera-vehicle-motion-proxy-audit-v1",
            "design_sha256": digest(DESIGN),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": digest(args.manifest.resolve()),
            "cases": results,
            "intent_summary": {
                intent: summarize_intent(results, intent) for intent in INTENTS
            },
            "scope": json.loads(DESIGN.read_text())["scope"],
        },
    )


if __name__ == "__main__":
    main()
