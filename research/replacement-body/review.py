"""Read the displaced roof edge from the actual Hypit export."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replacement-wheel"))
from run import digest, dump, high


def recover(frame, x, rows, direction):
    steps = (frame[rows + 2, x].astype(np.float32) - frame[rows - 2, x]) @ direction
    index = int(np.argmax(steps))
    return int(rows[index]), float(steps[index])


def run(work, control):
    with np.load(control, allow_pickle=False) as data:
        guide = data["guide"]
        source = data["source_roof_y"]
        target = data["target_roof_y"]
    mother, variant = (high.read(work / "delivery" / f"{item}.mp4") for item in ("master", "replacement"))
    rows_by_frame = []
    for index in range(len(mother)):
        pick = np.flatnonzero((target[index] >= 5) & (source[index] - target[index] >= 6))[::3]
        values = []
        for x in pick:
            y_new, y_old = round(float(target[index, x])), round(float(source[index, x]))
            ref = guide[index, y_new + 2, x].astype(np.float32) - guide[index, y_new - 2, x]
            norm = float(np.linalg.norm(ref))
            if norm < 20:
                continue
            direction = ref / norm
            positions = np.arange(y_new - 3, min(y_old + 4, guide.shape[1] - 2))
            ref_y, ref_strength = recover(guide[index], x, positions, direction)
            source_y, source_strength = recover(mother[index], x, positions, direction)
            variant_y, variant_strength = recover(variant[index], x, positions, direction)
            if (abs(ref_y - y_new) > 3 or abs(source_y - y_old) > 4
                    or source_strength < .23 * ref_strength):
                continue
            values.append((source_y - ref_y, source_y - variant_y, abs(variant_y - ref_y),
                           variant_strength >= .30 * ref_strength))
        if values:
            rows_by_frame.append((index, np.asarray(values)))
    measured = [values for _, values in rows_by_frame]
    strong_frames = sum(bool(np.any(values[:, 3])) for values in measured)
    stats = {"scope": "visible upper silhouette columns with distinguishable registered guide and mother edges",
             "delivery_sha256": digest(work / "delivery/replacement.mp4"),
             "frames_with_evaluable_edges": len(measured), "frames_with_resolved_candidate_edges": strong_frames}
    if measured:
        pairs = np.concatenate(measured)
        strong = pairs[:, 3] > 0
        stats.update({"evaluable_columns": len(pairs), "resolved_candidate_edges": int(strong.sum()),
                      "requested_median_displacement_px": float(np.median(pairs[:, 0]))})
        if strong.any():
            stats.update({"candidate_median_displacement_px": float(np.median(pairs[strong, 1])),
                          "candidate_target_edge_error_median_px": float(np.median(pairs[strong, 2])),
                          "candidate_positive_shift_edges": int(np.sum(pairs[strong, 1] > 0))})
    dump(work / "roof-edge-review.json", stats)
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--controls", required=True, type=Path)
    options = cli.parse_args()
    print(run(options.work, options.controls))
