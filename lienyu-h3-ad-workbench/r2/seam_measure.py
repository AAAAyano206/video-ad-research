"""Measure the displayed hue across the same two source shots under two palette policies."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from paint_parts import decode, digest


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"


def hue_distance(first, second):
    return int(abs((second - first + 90) % 180 - 90))


def representative_hue(frame, mask):
    hue, sat, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    selected = (mask != 0) & (sat >= 55) & (value >= 34)
    if np.count_nonzero(selected) < 100:
        return None
    hist = np.bincount(hue[selected], weights=sat[selected].astype(float), minlength=180)
    smoothed = sum((4 - abs(i)) * np.roll(hist, i) for i in range(-3, 4))
    return int(smoothed.argmax())


def observations(root, last):
    with np.load(root / "masks.npz", allow_pickle=False) as data:
        paint = data["paint"]
    frames, fps = decode(root / "video.mp4")
    count = round(float(fps) / 2)
    indices = range(len(frames) - count, len(frames)) if last else range(count)
    hues = [representative_hue(frames[i], paint[i]) for i in indices]
    visible = [h for h in hues if h is not None]
    meta = json.loads((root / "receipt.json").read_text())
    if not visible:
        raise ValueError(f"no measurable painted area near cut in {root}")
    return {"frames_sampled": len(hues), "observed_hues": hues, "median": int(np.median(visible)),
            "applied_hue": meta["target_hue"], "video_sha256": digest(root / "video.mp4")}


def measure(root):
    first = observations(root / "slope-opening--independent", True)
    out = {}
    for arm in ("independent", "locked"):
        second = observations(root / f"slope-continuation--{arm}", False)
        out[arm] = {"ending": first, "opening": second,
                    "nominal_hue_distance": hue_distance(first["applied_hue"], second["applied_hue"]),
                    "display_hue_distance": hue_distance(first["median"], second["median"])}
    out["scale"] = "OpenCV HSV H units, 0..179; one unit is two degrees"
    return out


if __name__ == "__main__":
    result = measure(RUNS)
    path = ROOT / "results" / "seam-hue.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
