#!/usr/bin/env python3
"""Freeze a compact media manifest from the completed native H3 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

INTENTS = ("parked-locked", "forward-locked", "reverse-locked", "parked-dolly-away")
SEEDS = (24101, 24102, 24103)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native = args.native.resolve()
    output = args.output.resolve()
    if output.exists():
        raise ValueError("refusing to replace an existing frozen manifest")
    cases = []
    for intent in INTENTS:
        for seed in SEEDS:
            case_id = f"{intent}-{seed}"
            folder = native / "results" / "runs" / case_id
            video = folder / "video.mp4"
            receipt = folder / "receipt.json"
            request = folder / "request.json"
            if not all(path.is_file() for path in (video, receipt, request)):
                raise FileNotFoundError(f"native run is incomplete: {folder}")
            stored = json.loads(receipt.read_text())
            recorded = stored.get("video_sha256") or stored.get("video", {}).get(
                "sha256"
            )
            actual = digest(video)
            if recorded != actual:
                raise ValueError(
                    f"native receipt does not identify the video: {case_id}"
                )
            cases.append(
                {
                    "id": case_id,
                    "seed": seed,
                    "intent": intent,
                    "video": os.path.relpath(video, output.parent),
                    "video_sha256": actual,
                    "receipt": os.path.relpath(receipt, output.parent),
                    "receipt_sha256": digest(receipt),
                    "request_sha256": digest(request),
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "experiment_id": "h3-camera-vehicle-motion-proxy-audit-v1",
                "native_root": str(native),
                "cases": cases,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"frozen {len(cases)} native videos in {output}")


if __name__ == "__main__":
    main()
