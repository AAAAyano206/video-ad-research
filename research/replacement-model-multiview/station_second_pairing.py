"""Screen real exterior photos against complete original-H3 vehicle shots.

The wheel projection measurements are a preflight gate for registering still
photos. The gate does not qualify a render, and never writes a video or launches
an H3 job.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_WORK = ROOT / ".runtime/remaining-delivery/station-model/second-route"
CONFIG = HERE / "station_second_pairing.json"
INVENTORY = ROOT / "research/replacement-environment-library/evidence/inventory.json"
SAMPLE_FRAMES = (0, 24, 48, 72, 96, 120, 143)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measurements(wheel_boxes):
    front, rear = [np.asarray(box, dtype=float).reshape(2, 2) for box in wheel_boxes]
    front_size = front[1] - front[0]
    rear_size = rear[1] - rear[0]
    if min(*front_size, *rear_size) <= 0:
        raise ValueError("Wheel extents must have positive width and height.")
    delta = rear.mean(axis=0) - front.mean(axis=0)
    return np.array([
        front_size[0] / front_size[1],
        rear_size[0] / rear_size[1],
        delta[1] / abs(delta[0]),
    ])


def master_card(path):
    ffprobe = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(ffprobe, timeout=30))["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    if int(video["nb_frames"]) != 144 or video["avg_frame_rate"] != "24/1":
        raise ValueError(f"Invalid six-second master cadence for {path}")
    pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-ac", "2", "-ar", "48000", "-f", "s16le", "-"], timeout=30,
    )
    return {
        "frames": int(video["nb_frames"]),
        "fps": video["avg_frame_rate"],
        "dimensions": [video["width"], video["height"]],
        "video_seconds": float(video["duration"]),
        "audio_codec": audio["codec_name"],
        "audio_hz": int(audio["sample_rate"]),
        "audio_channels": audio["channels"],
        "audio_seconds": float(audio["duration"]),
        "decoded_audio_stereo48k_sha256": hashlib.sha256(pcm).hexdigest(),
    }


def mark(img, boxes, text):
    for (left, top, right, bottom), ink in zip(boxes, [(0, 205, 250), (255, 206, 30)]):
        cv2.rectangle(img, (left, top), (right, bottom), ink, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (21, 25, 29), -1)
    cv2.putText(img, text, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (231, 237, 241), 1, cv2.LINE_AA)
    return img


def selected_frames(path, images, seed):
    cap = cv2.VideoCapture(str(path))
    result = []
    try:
        for number in (0, 72, 143):
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            success, img = cap.read()
            if not success:
                raise ValueError(f"Could not decode frame {number} of {path}")
            boxes = images[str(number)]
            values = measurements(boxes)
            result.append(mark(img, boxes, f"{seed} {number/24:.2f}s | rear rim {values[1]:.2f}"))
    finally:
        cap.release()
    return result


def photo_panel(path, entry):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not decode {path}")
    height, width = img.shape[:2]
    img = cv2.resize(img, (720, round(height * 720 / width)), interpolation=cv2.INTER_AREA)
    frame = mark(img, entry["wheels"], entry["id"])
    h, w = frame.shape[:2]
    fitted = min(384 / w, 256 / h)
    canvas = np.full((256, 384, 3), 21, dtype=np.uint8)
    image = cv2.resize(frame, (round(w * fitted), round(h * fitted)), interpolation=cv2.INTER_AREA)
    canvas[:image.shape[0], :image.shape[1]] = image
    return canvas


def screen(work):
    definition = json.loads(CONFIG.read_text())
    limits = np.asarray(definition["thresholds"], dtype=float)
    index = {item["seed"]: item for item in json.loads(INVENTORY.read_text())["manifest"]}
    report = {
        "method": "Human-marked rim extents at 7 original timestamps; no mirror, crop or H3 re-generation.",
        "limits": dict(zip(["front_rim", "rear_rim", "axle_slope"], limits.tolist())),
        "inventory_slots": len(index),
        "sources": [],
        "references": [],
        "same_side_comparisons": [],
        "eligible_pairs": [],
        "npu_jobs": 0,
        "exported_videos": 0,
    }
    visual_rows = []
    for reference in definition["references"]:
        path = work / "references" / reference["filename"]
        if sha256(path) != reference["sha256"]:
            raise ValueError(f"Reference bytes differ from the screened file: {path}")
        values = measurements(reference["wheels"])
        report["references"].append({
            **reference, "measurements": np.round(values, 3).tolist(),
        })
    for master in definition["masters"]:
        seed = master["seed"]
        source = index[seed]
        path = ROOT / source["source_path"]
        if sha256(path) != source["source_sha256"]:
            raise ValueError(f"Master bytes differ from the run inventory: {path}")
        if sha256(path.with_name("receipt.json")) != source["receipt_sha256"]:
            raise ValueError(f"Master receipt differs from the run inventory: {path}")
        points = master["anchors"]
        values = np.array([measurements(points[str(frame)]) for frame in SAMPLE_FRAMES])
        report["sources"].append({
            **master, "job_id": source["job_id"], "original_h3_prompt_id": source["h3_prompt_id"],
            "source_path": source["source_path"], "source_sha256": source["source_sha256"],
            "receipt_sha256": source["receipt_sha256"], **master_card(path),
            "frames_measured": list(SAMPLE_FRAMES), "measurements": np.round(values, 3).tolist(),
            "observed_range": np.round(np.vstack((values.min(axis=0), values.max(axis=0))).T, 3).tolist(),
        })
        visual_rows.append(cv2.hconcat(selected_frames(path, points, seed)))
        for reference in definition["references"]:
            if master["side"] != reference["side"] or reference["view"] != "rear three-quarter":
                continue
            error = np.abs(values - measurements(reference["wheels"]))
            pass_rows = np.all(error <= limits, axis=1)
            card = {
                "seed": seed,
                "reference": reference["id"],
                "frames_passing": [frame for frame, passed in zip(SAMPLE_FRAMES, pass_rows) if passed],
                "frames_missing": [frame for frame, passed in zip(SAMPLE_FRAMES, pass_rows) if not passed],
                "errors": np.round(error, 3).tolist(),
                "pmax": np.round(error.max(axis=0), 3).tolist(),
            }
            report["same_side_comparisons"].append(card)
            if pass_rows.all():
                report["eligible_pairs"].append(card)
    heat_tiles = [photo_panel(work / "references" / r["filename"], r) for r in definition["references"]]
    visual_rows.extend(cv2.hconcat(heat_tiles[i:i + 3]) for i in range(0, len(heat_tiles), 3))
    if not cv2.imwrite(str(work / "pairing-evidence.jpg"), cv2.vconcat(visual_rows),
                       [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise OSError("Could not write the pairing board.")
    output = work / "pairing-receipt.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(report['eligible_pairs'])}/{len(report['same_side_comparisons'])} pairs passed {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    screen(parser.parse_args().work)
