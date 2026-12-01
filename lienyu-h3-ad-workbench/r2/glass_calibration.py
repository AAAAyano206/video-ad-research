"""A disclosed, source-linked calibration of an observed over-wide glass exclusion."""
import argparse
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
IDS = ("concrete-studio-12101", "concrete-studio-12102", "concrete-studio-12103")


def split_outlines(outlines):
    return max(i for i, r in enumerate(outlines) if r["start_frame"] == 0)


def prepare():
    root = ROOT / "results" / "diagnosis" / "annotations"
    root.mkdir(parents=True, exist_ok=True)
    for case in IDS:
        data = json.loads((ROOT / "annotations" / f"{case}.json").read_text())
        outlines = data["exclude"]
        for item in outlines[split_outlines(outlines):]:
            for name in ("polygon", "polygon_end"):
                if name in item:
                    points = item[name]
                    center = [statistics.mean(p[j] for p in points) for j in range(2)]
                    item[name] = [[center[j] + .8 * (point[j] - center[j]) for j in range(2)] for point in points]
        (root / f"{case}.json").write_text(json.dumps(data, indent=2) + "\n")


def measure():
    import cv2
    import numpy as np

    from paint_parts import annotation_polygons, decode, red_support

    results = ROOT / "results"
    differences = {}
    thumbnails = []
    for case in IDS:
        run = results / "runs"
        orig = run / f"{case}--base"
        original_frames = decode(orig / "video.mp4")[0]
        full = run / f"{case}--annotated"
        calibrated = results / "diagnosis" / "runs" / case
        before_frames = decode(full / "video.mp4")[0]
        after_frames = decode(calibrated / "video.mp4")[0]
        original = json.loads((ROOT / "annotations" / f"{case}.json").read_text())["exclude"]
        split = split_outlines(original)
        shape = original_frames[0].shape[:2]
        gauges = {}
        for kind, frames in (("before", before_frames), ("after", after_frames)):
            count = 0
            for n, (base, current) in enumerate(zip(original_frames, frames)):
                glass = annotation_polygons(original[split:], n, shape)
                count += int((glass & red_support(base)[0] & red_support(current)[0]).sum())
            gauges[kind] = count
        with np.load(full / "masks.npz") as mb, np.load(calibrated / "masks.npz") as ma:
            guard = np.stack([annotation_polygons(original[:split], n, shape) for n in range(len(original_frames))])
            if (ma["paint"].astype(bool) & guard).any() or (mb["paint"].astype(bool) & guard).any():
                raise RuntimeError(f"additional protected part was changed: {case}")
        differences[case] = {"candidate_red_pixels_in_original_window_outline": gauges,
                             "other_annotations_unchanged_and_not_recolored": True}
        columns = (("original", original_frames[138]), ("R2", before_frames[138]), ("glass-only calibration", after_frames[138]))
        for text, frame in columns:
            cv2.putText(frame, f"{case}: {text}", (7, 17), cv2.FONT_HERSHEY_SIMPLEX, .39,
                        (255, 255, 255), 1, cv2.LINE_AA)
        thumbnails.append(np.hstack([frame for _, frame in columns]))
    cv2.imwrite(str(results / "diagnosis" / "glass-calibration.jpg"), np.vstack(thumbnails))
    result = {"status": "post-review calibration on the same three visible records, not held-out acceptance",
              "metric": "red-looking pixels around the original window outline, not semantic material ground truth",
              "cases": differences}
    (results / "diagnosis" / "glass-calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "measure"))
    if parser.parse_args().step == "prepare":
        prepare()
    else:
        measure()
