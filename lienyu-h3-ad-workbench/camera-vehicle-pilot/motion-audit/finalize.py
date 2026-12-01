#!/usr/bin/env python3
"""Validate and freeze the motion-audit artifacts and implementation hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
PROGRAMS = ("analyze.py", "collect_manifest.py", "figure.py", "finalize.py")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measurements = args.measurements.resolve()
    figure = args.figure.resolve()
    output = args.output.resolve()
    if output.exists():
        raise ValueError("refusing to replace an existing audit receipt")
    data = json.loads(measurements.read_text())
    if (
        len(data["cases"]) != 12
        or len({item["video_sha256"] for item in data["cases"]}) != 12
    ):
        raise ValueError("expected twelve distinct H3 media files")
    for case in data["cases"]:
        video = Path(case["video"])
        if not video.is_file() or digest(video) != case["video_sha256"]:
            raise ValueError(f"media changed after analysis: {case['id']}")
        background = case["background_motion_proxy"]
        if (
            background["valid_pairs"] + len(background["unreliable_indices_zero_based"])
            != 143
        ):
            raise ValueError(f"background pair denominator changed: {case['id']}")
        if (
            case["vehicle_red_proxy"]["valid_frames"]
            + len(case["vehicle_red_proxy"]["missing_indices_zero_based"])
            != 144
        ):
            raise ValueError(f"vehicle frame denominator changed: {case['id']}")
    receipt = {
        "experiment_id": data["experiment_id"],
        "scope": data["scope"],
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "programs": {name: digest(HERE / name) for name in PROGRAMS},
        "design_sha256": digest(HERE / "design.json"),
        "manifest_sha256": data["manifest_sha256"],
        "measurements_sha256": digest(measurements),
        "figure_sha256": digest(figure),
        "denominators": {
            "clips": 12,
            "decoded_frames": 12 * 144,
            "adjacent_frame_pairs": 12 * 143,
            "vehicle_proxy_valid_frames": sum(
                item["vehicle_red_proxy"]["valid_frames"] for item in data["cases"]
            ),
            "background_proxy_valid_pairs": sum(
                item["background_motion_proxy"]["valid_pairs"] for item in data["cases"]
            ),
        },
        "review_labels_read": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt["denominators"], indent=2))


if __name__ == "__main__":
    main()
