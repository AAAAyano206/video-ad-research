#!/usr/bin/env python3
"""Freeze and evaluate pixel-only visible-cut detectors without holdout leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "manifest.json"
DESIGN = HERE / "design.json"
RESULTS = HERE / "results"
FEATURES = RESULTS / "features-development.npz"
FEATURE_RECEIPT = RESULTS / "features-development.json"
FREEZE = RESULTS / "freeze.json"
PREDICTIONS = RESULTS / "predictions.json"
GRID = tuple((window, multiplier) for window in (1, 3) for multiplier in (6, 8, 10))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"expected JSON object in {path}")
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_identity() -> dict[str, str]:
    return {
        "detect.py": sha256(Path(__file__)),
        "design.json": sha256(DESIGN),
        "manifest.json": sha256(MANIFEST),
    }


def manifest_cases(verify_inputs: bool = False) -> list[dict]:
    manifest = read_json(MANIFEST)
    cases = manifest.get("cases")
    require(isinstance(cases, list) and cases, "manifest has no cases")
    require(len({case["id"] for case in cases}) == len(cases), "duplicate case id")
    if verify_inputs:
        for case in cases:
            path = ROOT / case["path"]
            require(path.is_file(), f"missing input {case['id']}")
            require(sha256(path) == case["sha256"], f"input hash changed for {case['id']}")
    return cases


def development_case() -> dict:
    selected = [case for case in manifest_cases() if case["split"] == "development"]
    require(len(selected) == 1, "exactly one development case is required")
    path = ROOT / selected[0]["path"]
    require(path.is_file(), f"missing input {selected[0]['id']}")
    require(sha256(path) == selected[0]["sha256"], f"input hash changed for {selected[0]['id']}")
    return selected[0]


def decode_pixels(case: dict) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(ROOT / case["path"]))
    require(capture.isOpened(), f"could not open {case['id']}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    require(math.isfinite(fps) and fps > 0, f"invalid FPS for {case['id']}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    require(len(frames) == case["frames"], f"decoded frame count changed for {case['id']}")
    return frames, fps


def legacy_distances(frames: list[np.ndarray]) -> np.ndarray:
    distances = np.full(len(frames), np.nan, dtype=np.float64)
    previous_hist = None
    for number, image in enumerate(frames):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if previous_hist is not None:
            distances[number] = cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        previous_hist = hist
    return distances


def legacy_predictions(distances: np.ndarray, fps: float) -> list[int]:
    cuts = [0]
    for frame in range(1, len(distances)):
        if frame - cuts[-1] > fps and distances[frame] > 0.48:
            cuts.append(frame)
    return cuts[1:]


def visual_arrays(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    hsv_values, edges = [], []
    for frame in frames:
        small = cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] /= 180.0
        hsv[:, :, 1:] /= 255.0
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sx, sy)
        magnitude /= max(float(magnitude.max()), 1e-6)
        hsv_values.append(hsv)
        edges.append(magnitude)
    return np.stack(hsv_values), np.stack(edges)


def raw_features(hsv: np.ndarray, edge: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    content = np.full(len(hsv), np.nan, dtype=np.float64)
    edge_difference = np.full(len(hsv), np.nan, dtype=np.float64)
    for frame in range(window, len(hsv)):
        delta = np.abs(hsv[frame] - hsv[frame - window])
        delta[:, :, 0] = np.minimum(delta[:, :, 0], 1.0 - delta[:, :, 0])
        content[frame] = float(delta.mean())
        edge_difference[frame] = float(np.abs(edge[frame] - edge[frame - window]).mean())
    return content, edge_difference


def robust_scores(raw: np.ndarray, window: int) -> np.ndarray:
    valid = raw[window:]
    global_median = float(np.median(valid))
    global_mad = float(np.median(np.abs(valid - global_median)))
    scores = np.full(len(raw), np.nan, dtype=np.float64)
    for frame in range(window, len(raw)):
        left = raw[max(window, frame - 24) : max(window, frame - 3)]
        right = raw[min(len(raw), frame + 4) : min(len(raw), frame + 25)]
        neighborhood = np.concatenate((left, right))
        neighborhood = neighborhood[np.isfinite(neighborhood)]
        if len(neighborhood) < 4:
            neighborhood = valid
        median = float(np.median(neighborhood))
        mad = float(np.median(np.abs(neighborhood - median)))
        denominator = 1.4826 * max(mad, global_mad * 0.25, 1e-6)
        scores[frame] = max(0.0, (raw[frame] - median) / denominator)
    return scores


def candidate_scores(hsv: np.ndarray, edge: np.ndarray, window: int) -> dict[str, np.ndarray]:
    content, edge_difference = raw_features(hsv, edge, window)
    content_z = robust_scores(content, window)
    edge_z = robust_scores(edge_difference, window)
    return {
        "content": content,
        "edge": edge_difference,
        "content_z": content_z,
        "edge_z": edge_z,
        "combined": 0.5 * content_z + 0.5 * edge_z,
    }


def select_peaks(scores: np.ndarray, threshold: float) -> list[int]:
    eligible = np.flatnonzero(np.isfinite(scores) & (scores > threshold))
    ranked = sorted((int(frame) for frame in eligible), key=lambda frame: (-scores[frame], frame))
    kept: list[int] = []
    for frame in ranked:
        if all(abs(frame - other) >= 12 for other in kept):
            kept.append(frame)
    return sorted(kept)


def normalized_events(labels: dict, case_id: str) -> list[dict]:
    item = labels.get(case_id)
    require(isinstance(item, dict), f"labels missing {case_id}")
    events = item.get("events")
    require(isinstance(events, list), f"invalid event list for {case_id}")
    result = []
    for event in events:
        require(event.get("type") in {"hard", "gradual"}, f"invalid event type for {case_id}")
        start, end = event.get("start"), event.get("end")
        require(type(start) is int and type(end) is int and 0 <= start <= end, f"invalid event span for {case_id}")
        result.append({"start": start, "end": end, "type": event["type"]})
    return result


def match(predictions: list[int], events: list[dict]) -> dict[str, object]:
    remaining = set(range(len(predictions)))
    matched = []
    for truth_index, event in enumerate(events):
        candidates = [
            index
            for index in remaining
            if event["start"] - 2 <= predictions[index] <= event["end"] + 2
        ]
        if candidates:
            selected = min(
                candidates,
                key=lambda index: (
                    0 if event["start"] <= predictions[index] <= event["end"] else
                    min(abs(predictions[index] - event["start"]), abs(predictions[index] - event["end"])),
                    predictions[index],
                ),
            )
            remaining.remove(selected)
            matched.append({"truth_index": truth_index, "prediction": predictions[selected]})
    tp, fp, fn = len(matched), len(remaining), len(events) - len(matched)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not events else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "matches": matched}


def prepare_development() -> None:
    require(not FREEZE.exists() and not PREDICTIONS.exists(), "parameters or holdout predictions are already frozen")
    case = development_case()
    frames, fps = decode_pixels(case)
    legacy = legacy_distances(frames)
    hsv, edge = visual_arrays(frames)
    arrays: dict[str, np.ndarray] = {"legacy": legacy}
    grid_predictions = {}
    for window, multiplier in GRID:
        features = candidate_scores(hsv, edge, window)
        for name, values in features.items():
            arrays[f"w{window}_{name}"] = values
        grid_predictions[f"w{window}_m{multiplier}"] = select_peaks(features["combined"], multiplier)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES, **arrays)
    receipt = {
        "case": case["id"],
        "input_sha256": case["sha256"],
        "frames": len(frames),
        "fps": fps,
        "code": code_identity(),
        "legacy_predictions": legacy_predictions(legacy, fps),
        "grid_predictions_without_truth": grid_predictions,
        "holdout_opened": False
    }
    write_json(FEATURE_RECEIPT, receipt)
    print(json.dumps({"features": str(FEATURES), "legacy": receipt["legacy_predictions"], "grid": grid_predictions}))


def load_development_features() -> tuple[dict, dict[str, np.ndarray]]:
    receipt = read_json(FEATURE_RECEIPT)
    require(receipt["code"] == code_identity(), "code, design, or manifest changed after development extraction")
    archive = np.load(FEATURES, allow_pickle=False)
    return receipt, {name: archive[name] for name in archive.files}


def freeze(labels_path: Path) -> None:
    require(not FREEZE.exists() and not PREDICTIONS.exists(), "freeze already exists")
    receipt, arrays = load_development_features()
    events = normalized_events(read_json(labels_path), receipt["case"])
    comparisons = []
    for window, multiplier in GRID:
        predictions = select_peaks(arrays[f"w{window}_combined"], multiplier)
        comparisons.append({"window": window, "mad_multiplier": multiplier, "predictions": predictions, **match(predictions, events)})
    if events:
        chosen = max(comparisons, key=lambda item: (
            item["f1"], item["recall"], -len(item["predictions"]), item["mad_multiplier"], -item["window"]
        ))
        reason = "development visible-cut F1, recall, prediction count, conservative multiplier, then shorter window"
    else:
        chosen = next(item for item in comparisons if item["window"] == 1 and item["mad_multiplier"] == 10)
        reason = "development labels contained no visible events; conservative predeclared fallback"
    frozen = {
        "schema_version": 1,
        "frozen_before_holdout_prediction": True,
        "development_case": receipt["case"],
        "development_labels_sha256": sha256(labels_path),
        "development_events": events,
        "grid_results": comparisons,
        "selected": {"window": chosen["window"], "mad_multiplier": chosen["mad_multiplier"]},
        "selection_reason": reason,
        "code": code_identity(),
        "feature_receipt_sha256": sha256(FEATURE_RECEIPT),
        "features_sha256": sha256(FEATURES)
    }
    write_json(FREEZE, frozen)
    print(json.dumps({"selected": frozen["selected"], "development": chosen}, ensure_ascii=False))


def predict_all() -> None:
    require(FREEZE.is_file(), "freeze parameters before opening held inputs")
    require(not PREDICTIONS.exists(), "held predictions already exist")
    frozen = read_json(FREEZE)
    require(frozen["code"] == code_identity(), "code, design, or manifest changed after freeze")
    require(frozen["feature_receipt_sha256"] == sha256(FEATURE_RECEIPT), "development receipt changed")
    require(frozen["features_sha256"] == sha256(FEATURES), "development features changed")
    selected = frozen["selected"]
    outputs = {}
    for case in manifest_cases(verify_inputs=True):
        if case["split"] == "development":
            receipt, arrays = load_development_features()
            fps, legacy = receipt["fps"], arrays["legacy"]
            combined = arrays[f"w{selected['window']}_combined"]
        else:
            frames, fps = decode_pixels(case)
            legacy = legacy_distances(frames)
            hsv, edge = visual_arrays(frames)
            combined = candidate_scores(hsv, edge, selected["window"])["combined"]
        outputs[case["id"]] = {
            "name": case["name"],
            "split": case["split"],
            "frames": case["frames"],
            "fps": fps,
            "baseline": legacy_predictions(legacy, fps),
            "candidate": select_peaks(combined, selected["mad_multiplier"])
        }
    write_json(PREDICTIONS, {
        "schema_version": 1,
        "freeze_sha256": sha256(FREEZE),
        "selected": selected,
        "code": code_identity(),
        "cases": outputs
    })
    print(json.dumps({"predictions": str(PREDICTIONS), "cases": len(outputs)}))


def verify_legacy() -> None:
    case = development_case()
    frames, fps = decode_pixels(case)
    direct = legacy_predictions(legacy_distances(frames), fps)
    extractor = ROOT / "h3-ad-template-extraction" / "extract_pixel_template.py"
    with tempfile.TemporaryDirectory(prefix="cut-legacy-check-") as directory:
        subprocess.run(["python3", str(extractor), str(ROOT / case["path"]), "--output", directory], check=True, capture_output=True, text=True)
        original = [shot["start_frame"] for shot in read_json(Path(directory) / "template.json")["shots"]][1:]
    require(direct == original, f"legacy mismatch: direct={direct}, extractor={original}")
    print(json.dumps({"legacy_predictions": direct, "matches_original_extractor": True}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare-development")
    select = sub.add_parser("freeze")
    select.add_argument("labels", type=Path)
    sub.add_parser("predict")
    sub.add_parser("verify-legacy")
    args = parser.parse_args()
    if args.stage == "prepare-development":
        prepare_development()
    elif args.stage == "freeze":
        freeze(args.labels)
    elif args.stage == "predict":
        predict_all()
    else:
        verify_legacy()


if __name__ == "__main__":
    main()
