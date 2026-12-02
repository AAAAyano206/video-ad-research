"""Measure temporal consistency of material masks using trusted frame-to-frame flow."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np


OUTPUT = Path(__file__).parent / "parts-evidence"
RUNTIME = Path(".runtime/fresh100")
CHANNELS = ("fender", "door", "shoulder", "glass", "wheels", "lamps", "guard", "paint", "residual")


def points_mask(roi, points):
    xx, yy = np.rint(points).astype(int).T
    height, width = roi.shape
    bounded = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    results = np.zeros(len(points), dtype=bool)
    results[bounded] = roi[yy[bounded], xx[bounded]]
    return results


def trusted_tracks(a, b, car):
    points = cv2.goodFeaturesToTrack(a, maxCorners=160, qualityLevel=.009, minDistance=3, mask=car.astype(np.uint8)*255)
    if points is None:
        return np.empty((0, 2)), np.empty((0, 2))
    limits = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01)
    settings = {"winSize": (17,17), "maxLevel": 3, "criteria": limits}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(a,b,points,None,**settings)
    if moved is None or found is None:
        return np.empty((0, 2)), np.empty((0, 2))
    returned, backfound, _ = cv2.calcOpticalFlowPyrLK(b,a,moved,None,**settings)
    if returned is None or backfound is None:
        return np.empty((0, 2)), np.empty((0, 2))
    roundtrip = np.linalg.norm((points-returned)[:,0,:], axis=1)
    change = np.linalg.norm((moved-points)[:,0,:], axis=1)
    good = (found[:,0] > 0) & (backfound[:,0] > 0) & (roundtrip <= .75) & (change <= 14)
    return points[good,0,:], moved[good,0,:]


def normalized(mask, bbox):
    left, top, right, bot = bbox
    data = mask[top:bot,left:right]
    return cv2.resize(data.astype(np.uint8), (128,88), interpolation=cv2.INTER_NEAREST) > 0


def verify(args):
    predictions = np.load(args.mask)
    masks = {key: predictions[key] > 100 for key in (*CHANNELS, "car")}
    frames = sorted(args.frames.glob("*.png"))
    assert len(frames) == 144
    contours = json.loads(args.structure.read_text())["frame_observations"]
    groups, scores = defaultdict(list), defaultdict(list)
    first = cv2.imread(str(frames[0]), cv2.IMREAD_GRAYSCALE)
    all_pairs, n_forward = 0, 0
    for i, frame in enumerate(frames[1:]):
        second = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        src, dst = trusted_tracks(first, second, masks["car"][i])
        all_pairs += bool(len(src))
        n_forward += len(src)
        for key, mask in masks.items():
            from_, to = mask[i:i+2]
            near = points_mask(from_, src)
            predicted = points_mask(to, dst[near])
            groups[key].extend(predicted)
            t1 = normalized(from_, contours[i]["track_box"])
            t2 = normalized(to, contours[i+1]["track_box"])
            scores[key].append((t1&t2).sum()/max(1,(t1|t2).sum()))
        first = second
    per_class = {}
    for key, field in groups.items():
        hits = int(np.count_nonzero(field))
        per_class[key] = {"roundtrip_tracks_from_mask": len(field), "after_motion_inside_same_mask": hits,
                          "after_motion_inside_same_mask_pct": round(100*hits/max(1,len(field)), 2),
                          "box_aligned_mask_iou_p05": round(float(np.quantile(scores[key],.05)),4),
                          "box_aligned_mask_iou_median": round(float(np.median(scores[key])),4)}
    result = {"frames": len(frames), "adjacent_frame_pairs_with_high_confidence_car_flow": all_pairs,
              "high_confidence_flow_points_total": n_forward, "track_roundtrip_threshold_pixels": .75,
              "per_part": per_class,
              "case_note": "Consistency on high-contrast optical feature points and shape changes after box alignment. Not independently annotated material-segmentation precision."}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, default=RUNTIME / "structure/frames")
    p.add_argument("--mask", type=Path, default=RUNTIME / "paint-retake/parts-masks.npz")
    p.add_argument("--structure", type=Path, default=Path("research/fresh100/structure-evidence/master-structure.json"))
    p.add_argument("--out", type=Path, default=OUTPUT / "parts-temporal-audit.json")
    verify(p.parse_args())
