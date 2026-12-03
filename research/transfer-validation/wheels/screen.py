"""Screen immutable original-H3 archives for independently observable rolling rims."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R3 = ROOT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
WORK = ROOT / ".runtime/transfer-validation/wheels"
NEGATIVE = "overcast-tram-depot-23101"
FERRY = "covered-ferry-exit"
COHORT = ("covered-ferry-exit-23107", "covered-ferry-exit-23108", "covered-ferry-exit-23109",
          NEGATIVE, "overcast-tram-depot-23102", "overcast-tram-depot-23103",
          "sunlit-glass-arcade-23104", "sunlit-glass-arcade-23105", "sunlit-glass-arcade-23106")
FRAMES, HEIGHT, WIDTH = 144, 384, 576
MIN_REAR_X_RADIUS = 16
MIN_RIM_CONTRAST = 9
ROAD_DEADBAND_RAD = .045
RIM_DEADBAND_RAD = .045
EXPECTED_CHECKPOINT = "minimax_h3_fl2va_int8_convrot.safetensors"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load("previous_transfer", ROOT / "research/replacement-wheel-transfer/control.py")
motion = old.load("motion")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def source_for(case):
    return R3 / "source-only" / case / "source.mp4"


def provenance(case):
    scene, seed = case.rsplit("-", 1)
    ann = R3 / "source-annotations" / f"{case}.json"
    capture_file = R3 / "capture-audit/receipt.json"
    ann_data = read(ann)
    capture = next(row for row in read(capture_file)["cases"] if row["scene"] == scene and row["seed"] == int(seed))
    history = read(R3 / "results/runs" / f"{case}--base" / "history.json")
    checkpoint = history["prompt"][2]["1"]["inputs"]["unet_name"]
    src_sha = sha(source_for(case))
    if (src_sha != ann_data["source_sha256"] or src_sha != capture["video_sha256"]
            or capture["h3_request"] != history["prompt"][1]
            or not history["status"]["completed"] or checkpoint != EXPECTED_CHECKPOINT):
        raise ValueError(f"Archived source provenance does not match {case}")
    return ann_data, {"archive_case": case, "source_sha256": src_sha, "checkpoint": checkpoint,
                      "source_annotation_sha256": sha(ann), "capture_receipt_sha256": sha(capture_file),
                      "archived_model_request": capture["h3_request"]}


def contours_for(case, annotation):
    # The recorded ferry and arcade mothers face left and right respectively.
    # The five paint-qualified rear-quarter videos use one retained rolling
    # plane. Distant wheel polygons, where annotated, are outside that plane.
    heads_left = case.startswith(FERRY)
    target = []
    for i in range(FRAMES):
        wheels = [old.polygon(item, i) for item in annotation["exclude"]
                  if item["kind"] == "wheels" and item["start_frame"] <= i <= item["end_frame"]]
        if len(wheels) < 2:
            target.append(None)
        else:
            wheels = sorted(wheels, key=lambda p: p[:, 0].mean())
            rear_index = -1 if heads_left else -2
            front_index = -2 if heads_left else -1
            target.append((wheels[rear_index], wheels[front_index]))
    observed = np.flatnonzero([pair is not None for pair in target])
    if len(observed) < 100:
        raise ValueError(f"Too few both-visible annotations for {case}.")
    usable = [pair is not None for pair in target]
    complete = [target[int(observed[np.argmin(abs(observed-i))])] if pair is None else pair
                for i, pair in enumerate(target)]
    return usable, complete


def fit(case, images, annotation):
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in images])
    usable, contours = contours_for(case, annotation)
    measured = []
    for rear in (True, False):
        guesses = [old.initial(p[0 if rear else 1], rear) for p in contours]
        # Previously fitted rings were close-up oblique views; broadside wheels
        # use a less eccentric initial ratio before the same visible-ring fit.
        for point, pair in zip(guesses, contours, strict=True):
            polygon = pair[0 if rear else 1]
            if np.ptp(polygon[:, 0]) / np.ptp(polygon[:, 1]) > .67:
                point[2] = .385 * np.ptp(polygon[:, 0])
        active = np.flatnonzero(usable)
        found = [old.fit_rim(gray[i].astype(np.float32), guesses[i]) for i in active]
        fitted = np.column_stack([np.interp(np.arange(FRAMES), active, col) for col in np.asarray(found).T])
        smoothed = cv2.GaussianBlur(fitted, (1, 7), 0, sigmaY=1.28, borderType=cv2.BORDER_REPLICATE)
        measured.append(smoothed)
    rows = []
    for i, pair in enumerate(contours):
        row = {"frame": i}
        for index, (name, values, polygon) in enumerate(zip(("rear", "front"), measured, pair, strict=True)):
            cx, cy, rx, ry, lean = map(float, values[i])
            foot_y = float(polygon[:, 1].max())
            foot_x = float(polygon[polygon[:, 1] >= foot_y-2.2, 0].mean())
            rim = np.asarray([cx, cy, rx, ry, lean], np.float32)
            confidence = float(old.rim_score(gray[i].astype(np.float32), rim[None])[0])
            row[name] = {"center": [cx, cy], "axes": [rx, ry], "lean": lean,
                         "rim_to_image": [[rx, lean*ry, cx], [0, ry, cy], [0, 0, 1]],
                         "tire_contact": [foot_x, foot_y], "rim_lip_contrast": confidence,
                         "rim_to_contact_y_px": foot_y-cy-ry,
                         "visible": bool(usable[i] and confidence > MIN_RIM_CONTRAST
                                         and rx >= (MIN_REAR_X_RADIUS if index == 0 else 8)
                                         and foot_y-cy-ry > 4.)}
        rows.append(row)
    return gray, rows, contours


def road_mask(row):
    feet = sorted([row[key]["tire_contact"] for key in ("front", "rear")])
    (left, yl), (right, yr) = feet
    rad = max(row[key]["axes"][1] for key in ("front", "rear"))
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    near = (y >= max(.53*HEIGHT, min(yl, yr)-8))
    sidewalk = (x <= left-.2*rad) | (x >= right+.20*rad)
    bottom = y >= max(yl, yr)+.28*rad
    valid = near & (sidewalk | bottom) & (y < HEIGHT-6) & (x > 6) & (x < WIDTH-6)
    return valid.astype(np.uint8)*255


def motion_evidence(gray, rows):
    mask = list(map(road_mask, rows))
    road_steps = np.full((FRAMES-1, 2), np.nan)
    road_inliers = np.zeros(FRAMES-1, np.int32)
    wheels = ("rear", "front")
    for i in range(FRAMES-1):
        start, end = max(0, i-1), min(FRAMES-1, i+2)
        before = np.asarray([rows[start][k]["tire_contact"] for k in wheels], np.float64)
        after = np.asarray([rows[end][k]["tire_contact"] for k in wheels], np.float64)
        transform, tracks, inliers, error = motion.road_transform(gray[start], gray[end], mask[start], mask[end], before)
        if transform is None or error is None or error > .55:
            continue
        direction = after[1] - after[0]
        direction /= max(1.e-8, np.linalg.norm(direction))
        projected = cv2.perspectiveTransform(before[None], transform)[0]
        relative = (after-projected) @ direction
        radii = [motion.tire_tangent_radius(rows[i][k], direction) for k in wheels]
        # Angular convention is clockwise positive in the image, so a wheel
        # traveling left is negative even when moving forward.
        road_steps[i] = relative / radii * np.sign(direction[0]) / (end-start)
        road_inliers[i] = inliers
    stock = motion.original_spoke_check(gray, rows)["rear"]["observations"]
    stock_steps = np.array([p["best_step_rad"] if p["resolvable"] else np.nan for p in stock])
    stable_rear = np.array([rows[i]["rear"]["visible"] and rows[i+1]["rear"]["visible"]
                            for i in range(FRAMES-1)])
    stable_pair = stable_rear & np.array([rows[i]["front"]["visible"] and rows[i+1]["front"]["visible"]
                                          for i in range(FRAMES-1)])
    road_consensus = stable_pair & np.isfinite(road_steps).all(axis=1)
    road_consensus &= np.sign(road_steps[:, 0]) == np.sign(road_steps[:, 1])
    road_consensus &= abs(road_steps[:, 0]-road_steps[:, 1]) <= .10
    road_movers = road_consensus & (abs(road_steps[:, 0]) >= ROAD_DEADBAND_RAD)
    stock_movers = stable_rear & (abs(stock_steps) >= RIM_DEADBAND_RAD)
    independent = stock_movers & road_movers
    match = independent & (np.sign(stock_steps) == np.sign(road_steps[:, 0]))
    nroad, nstock, njoint, nmatch = (int(np.count_nonzero(mask)) for mask in (road_movers, stock_movers, independent, match))
    gates = {"rear_face_coverage_at_least_96": sum(row["rear"]["visible"] for row in rows) >= 96,
             "at_least_20_two_wheel_road_motion_pairs": nroad >= 20,
             "at_least_12_nonzero_stock_spoke_pairs": nstock >= 12,
             "independent_same_direction_at_least_75pct_in_8_joint_pairs": njoint >= 8 and nmatch/njoint >= .75}
    result = {"frame_pairs": 143,
              "rear_rim_visible_frames": sum(row["rear"]["visible"] for row in rows),
              "front_rim_visible_frames": sum(row["front"]["visible"] for row in rows),
              "rear_rim_median_x_radius_px": float(np.median([row["rear"]["axes"][0] for row in rows])),
              "road_transform_pairs": int((road_inliers>0).sum()), "two_wheel_road_motion_pairs": int(nroad),
              "nonzero_stock_spoke_pairs": int(nstock), "joint_pairs": int(njoint),
              "joint_same_direction_pairs": int(nmatch),
              "joint_same_direction_fraction": float(nmatch/njoint) if njoint else None,
              "passed_observability": all(gates.values()), "gates": gates,
              "motion_step_ground_p50_abs_rad": float(np.median(abs(road_steps[road_movers, 0]))) if nroad else None,
              "stock_direction_counts": [int(np.sum(stock_movers & (stock_steps > 0))),
                                          int(np.sum(stock_movers & (stock_steps < 0)))]}
    diagnostics = {"road_steps": road_steps, "stock_steps": stock_steps, "road_movers": road_movers,
                   "stock_movers": stock_movers, "independent": independent, "match": match,
                   "road_inliers": road_inliers}
    return result, diagnostics


def run(case):
    annotation, lineage = provenance(case)
    images = old.read(source_for(case), normalize=True)
    gray, rows, _ = fit(case, images, annotation)
    result, diagnostics = motion_evidence(gray, rows)
    folder = WORK / "screen" / case
    folder.mkdir(parents=True, exist_ok=True)
    write(folder/"wheel-poses.json", {"width": WIDTH, "height": HEIGHT, "frames": rows})
    np.savez_compressed(folder/"motion.npz", **diagnostics)
    output = lineage | result
    write(folder/"observed-motion.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE")
    cases = parser.parse_args().cases or COHORT
    unknown = set(cases) - set(COHORT)
    if unknown:
        parser.error(f"Unknown capture case(s): {sorted(unknown)}")
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(run, cases))
    for item in rows:
        print(item["archive_case"], item["rear_rim_visible_frames"], item["two_wheel_road_motion_pairs"],
              item["nonzero_stock_spoke_pairs"], item["joint_pairs"], item["joint_same_direction_pairs"],
              item["passed_observability"], flush=True)
    write(WORK/"observability.json", {"scope": "observable apparent motion in archived original H3 frames",
                                   "rules": {"rim_deadband_rad": RIM_DEADBAND_RAD, "road_deadband_rad": ROAD_DEADBAND_RAD},
                                   "cases": rows})
