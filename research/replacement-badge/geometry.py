"""Locate the original hood crest on the frozen six-second H3 master."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MASTER_SHA256 = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
STRUCTURE = Path(__file__).resolve().parents[1] / "fresh100/structure-evidence/master-structure.json"
WIDTH, HEIGHT, FRAMES, FPS = 384, 256, 144, 24
DELIVERY_SCALE = 1.5
FIRST_RESOLVABLE_FOOTPRINT = 38
FULL_BLEND_FRAME = 70

# Read from enlarged native frames. Columns are source frame, observed
# footprint center and outer footprint radii. The bright highlight can drift
# inside the footprint, especially while the hood turns toward the sun.
LANDMARKS = np.array((
    (0, 173.7, 144.2, 1.3, .72),
    (4, 171.7, 145.0, 1.3, .76),
    (8, 170.5, 145.7, 1.4, .80),
    (12, 171.2, 146.5, 1.4, .82),
    (16, 173.2, 147.1, 1.5, .86),
    (24, 179.5, 148.4, 1.55, 1.00),
    (32, 188.8, 149.4, 1.65, 1.12),
    (36, 196.6, 151.0, 1.75, 1.14),
    (44, 212.7, 151.8, 1.78, 1.20),
    (52, 235.9, 153.9, 1.98, 1.22),
    (60, 258.5, 155.2, 2.13, 1.35),
    (68, 280.4, 156.7, 2.32, 1.41),
    (76, 302.5, 157.8, 2.53, 1.47),
    (84, 319.2, 158.3, 2.64, 1.52),
    (92, 331.1, 158.6, 2.68, 1.57),
    (96, 331.5, 158.8, 2.73, 1.59),
    (100, 329.0, 158.2, 2.67, 1.62),
    (108, 315.7, 156.2, 2.65, 1.54),
    (116, 307.5, 153.9, 2.53, 1.51),
    (124, 302.1, 151.6, 2.48, 1.45),
    (132, 301.1, 150.8, 2.49, 1.46),
    (136, 300.8, 150.3, 2.50, 1.46),
    (143, 299.8, 149.5, 2.48, 1.43),
))


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_source(path: Path) -> np.ndarray:
    data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-threads", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        timeout=35,
    )
    return np.frombuffer(data, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def interpolate(landmarks: np.ndarray) -> np.ndarray:
    """Use shape-preserving cubic interpolation across original landmarks."""
    times, values = landmarks[:, 0], landmarks[:, 1:]
    dt = np.diff(times)
    slope = np.diff(values, axis=0) / dt[:, None]
    derivative = np.zeros_like(values)
    derivative[0], derivative[-1] = slope[0], slope[-1]
    for i in range(1, len(times) - 1):
        monotone = slope[i-1] * slope[i] > 0
        a, b = 2 * dt[i] + dt[i-1], dt[i] + 2 * dt[i-1]
        derivative[i, monotone] = (a+b) / (
            a / slope[i-1, monotone] + b / slope[i, monotone]
        )

    curve = np.empty((FRAMES, values.shape[1]), dtype=np.float64)
    for i, duration in enumerate(dt):
        t = np.arange(int(duration))[:, None] / duration
        curve[int(times[i]):int(times[i+1])] = (
            (2*t**3 - 3*t**2 + 1) * values[i]
            + (t**3 - 2*t**2 + t) * duration * derivative[i]
            + (-2*t**3 + 3*t**2) * values[i+1]
            + (t**3 - t**2) * duration * derivative[i+1]
        )
    curve[-1] = values[-1]
    return curve


def physical_points(gray: np.ndarray, x: float, y: float, box: list[int]) -> np.ndarray | None:
    """Take features on the hood contour, lamp edges and front lip."""
    x0, y0, x1, y1 = box
    search = np.zeros_like(gray)
    search[max(y0, round(y)-24):min(y1, round(y)+14),
           max(x0, round(x)-64):min(x1, round(x)+31)] = 255
    search[round(y)-5:round(y)+6, round(x)-7:round(x)+8] = 0
    return cv2.goodFeaturesToTrack(gray, 68, .009, 3, mask=search, blockSize=5)


def transform_points(first, second, features, offset):
    """Return validated suggestions from the surrounding body trim."""
    if features is None or len(features) < 6:
        return None
    predicted = features + offset.astype(np.float32)[None, None]
    target, forward, _ = cv2.calcOpticalFlowPyrLK(
        first, second, features, predicted, winSize=(19, 17), maxLevel=2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    original, backward, _ = cv2.calcOpticalFlowPyrLK(
        second, first, target, features.copy(), winSize=(19, 17), maxLevel=2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    good = ((forward[:, 0] > 0) & (backward[:, 0] > 0)
            & (np.linalg.norm((original-features)[:, 0], axis=-1) < .62))
    if np.count_nonzero(good) < 6:
        return None
    source, destination = features[good], target[good]
    affine, mask = cv2.estimateAffinePartial2D(
        source, destination, method=cv2.RANSAC, ransacReprojThreshold=.85,
    )
    if affine is None or np.count_nonzero(mask) < 6:
        return None
    inliers = mask[:, 0].astype(bool)
    residual = np.linalg.norm(cv2.transform(source[inliers], affine)-destination[inliers], axis=2)
    return affine, source[inliers, 0], float(np.median(residual))


def register_hood(photos: np.ndarray, track: list[dict]) -> tuple[np.ndarray, list[dict]]:
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in photos]
    geometry = interpolate(LANDMARKS)
    keys = LANDMARKS[:, 0].astype(int)
    controls = {i: physical_points(gray[i], *geometry[i, :2], track[i]["track_box"]) for i in keys}
    delta = np.zeros((FRAMES, 2))
    methods = []
    for index, prior in enumerate(geometry):
        near = keys[np.argsort(np.abs(keys-index))[:2]]
        weights, corrections = [], []
        metadata = {"inliers": 0, "median_reprojection_source_px": None}
        for key in near:
            distance = abs(index - key)
            if not distance:
                features = controls[key]
                metadata = {"inliers": 0 if features is None else int(len(features)),
                            "median_reprojection_source_px": 0.0}
                corrections, weights = [np.zeros(2)], [1.0]
                break
            details = transform_points(gray[key], gray[index], controls[key], prior[:2] - geometry[key, :2])
            if details is None:
                continue
            affine, tracked, error = details
            adjusted = affine @ np.r_[geometry[key, :2], 1.]
            offset = np.clip(adjusted-prior[:2], (-2.0, -1.05), (2.0, 1.05))
            weights.append(len(tracked) / ((1+distance) * (1+error)))
            corrections.append(offset)
            if len(tracked) > metadata["inliers"]:
                metadata = {"inliers": int(len(tracked)), "median_reprojection_source_px": round(error, 4)}
        if weights:
            delta[index] = np.average(corrections, weights=weights, axis=0)
        methods.append(metadata)

    padded = np.pad(delta, ((2, 2), (0, 0)), mode="edge")
    kernel = np.array((1., 2., 3., 2., 1.)) / 9.
    smoothed = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)], axis=1)
    smoothed[keys] = 0
    geometry[:, :2] += .68 * smoothed
    return geometry, methods


def blend_for(frame: int) -> float:
    progress = np.clip((frame-FIRST_RESOLVABLE_FOOTPRINT) /
                       (FULL_BLEND_FRAME-FIRST_RESOLVABLE_FOOTPRINT), 0., 1.)
    return float(progress * progress * (3. - 2. * progress))


def output_rows(geometry: np.ndarray, track: list[dict]) -> list[dict]:
    rows = []
    for frame, (x, y, rx, ry) in enumerate(geometry):
        cx, cy = (x+.5)*DELIVERY_SCALE-.5, (y+.5)*DELIVERY_SCALE-.5
        blend = blend_for(frame)
        confidence = np.interp(frame, (0, 24, 38, 52, 70, 88, 104, 128, 143),
                              (.24, .39, .54, .71, .90, .84, .86, .95, .96))
        rows.append({
            "frame": frame, "center": [round(float(cx), 4), round(float(cy), 4)],
            "axes": [round(float(rx*DELIVERY_SCALE), 4), round(float(ry*DELIVERY_SCALE), 4)],
            "visible": frame >= FIRST_RESOLVABLE_FOOTPRINT,
            "confidence": round(float(confidence), 4), "blend": round(blend, 5),
            "source_native_footprint": [round(float(rx*2), 3), round(float(ry*2), 3)],
            "physical_landmarks": track[frame],
        })
    return rows


def geometry_sheet(photos: np.ndarray, geometry: np.ndarray, rows: list[dict], path: Path) -> None:
    timeline = (0, 24, 38, 52, 70, 96, 120, 134)
    w, h = 415, 211
    sheet = Image.new("RGB", (2*w, 100 + h*4), "#163047")
    draw = ImageDraw.Draw(sheet)
    font_path = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    font = ImageFont.truetype(font_path, 15) if font_path.is_file() else ImageFont.load_default()
    draw.text((15, 14), "原始母版的车标定位    384 × 256 原始像素", font=font, fill="white")
    draw.text((15, 43), "左图为机盖及前灯，右图放大原始像素。青框为车标实测范围。", font=font, fill="#dfeaf2")
    draw.text((15, 67), "前段亮点可定位。到中段才逐渐看清标记外形，仍无法识别内部细节。", font=font, fill="#dfeaf2")
    for i, frame in enumerate(timeline):
        x, y, rx, ry = geometry[frame]
        ox, oy = (i % 2)*w+15, (i//2)*h+100
        label = "原片保留" if not rows[frame]["blend"] else ("渐入" if rows[frame]["blend"] < 1 else "完整支持")
        draw.text((ox, oy), f"{frame/FPS:.2f} 秒   第 {frame+1} 帧   {label}", font=font, fill="white")
        base = Image.fromarray(photos[frame])
        bounds = (round(x)-67, round(y)-32, round(x)+29, round(y)+25)
        overview = base.crop(bounds).resize((252, 150), Image.Resampling.LANCZOS)
        annotated = ImageDraw.Draw(overview)
        mx, my = (x-bounds[0])*252/96, (y-bounds[1])*150/57
        annotated.ellipse((mx-5, my-5, mx+5, my+5), outline="#4ff8ed", width=2)
        sheet.paste(overview, (ox, oy+29))
        left, top = round(x)-7, round(y)-6
        close = base.crop((left, top, left+13, top+13)).resize((130, 130), Image.Resampling.NEAREST)
        marker = ImageDraw.Draw(close)
        marker.rectangle(((x-left-rx)*10, (y-top-ry)*10, (x-left+rx)*10, (y-top+ry)*10),
                         outline="#4ff8ed", width=2)
        sheet.paste(close, (ox+260, oy+37))
    sheet.save(path, quality=94, subsampling=0)


def run(source: Path, output: Path) -> None:
    if sha256(source) != MASTER_SHA256:
        raise ValueError("The annotated hood landmarks require the original frozen H3 master")
    reference = json.loads(STRUCTURE.read_text())
    if reference["h3_master_sha256"] != MASTER_SHA256:
        raise ValueError("Hood region tracking must refer to the same source")
    output.mkdir(parents=True, exist_ok=True)
    photos = read_source(source)
    geometry, tracked = register_hood(photos, reference["frame_observations"])
    rows = output_rows(geometry, tracked)
    geometry_sheet(photos, geometry, rows, output / "geometry-audit.jpg")
    payload = {
        "source_sha256": MASTER_SHA256, "width": round(WIDTH*DELIVERY_SCALE),
        "height": round(HEIGHT*DELIVERY_SCALE), "fps": FPS,
        "landmark_source_frame_count": len(LANDMARKS),
        "landmark_source_frame_indices": LANDMARKS[:, 0].astype(int).tolist(),
        "first_frame_with_resolvable_footprint": FIRST_RESOLVABLE_FOOTPRINT,
        "first_full_blend_frame": FULL_BLEND_FRAME,
        "scope": "footprint location only; original design details remain below source resolution",
        "confidence_kind": "visual grading of source footprint clarity",
        "frames": rows,
    }
    (output / "poses.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.source, args.out)
