#!/usr/bin/env python3
"""Freeze comparison frames using masks only, before rendering or media review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def freeze(design: Path, inputs: Path, output: Path) -> None:
    cases = json.loads(design.read_text(encoding="utf-8"))["cases"]
    rows = {}
    for case in cases:
        mask_path = inputs / case / "masks.npz"
        if not mask_path.is_file():
            raise ValueError(f"missing material-boundary masks: {mask_path}")
        with np.load(mask_path, allow_pickle=False) as masks:
            previous = masks["previous_f_paint"].astype(bool)
            combined = masks["combined_paint"].astype(bool)
            if previous.shape != combined.shape or previous.shape[0] != 144:
                raise ValueError(f"unexpected mask layout: {mask_path}")
            added = combined & ~previous
            counts = added.reshape(added.shape[0], -1).sum(axis=1)
            frame = int(np.argmax(counts))
            rows[case] = {
                "frame_0_based": frame,
                "added_pixels_in_frame": int(counts[frame]),
                "added_pixels_all_frames": int(counts.sum()),
                "frames_with_additions": int(np.count_nonzero(counts)),
                "mask_sha256": sha256(mask_path),
            }
    write_json(
        output,
        {
            "schema": "h3-paint-boundary-figure-selection.v1",
            "method": "per case, select the earliest frame with the maximum count of combined_paint minus previous_f_paint; masks only, before rendering or output review",
            "design_sha256": sha256(design),
            "cases": rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.design.resolve(), args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
