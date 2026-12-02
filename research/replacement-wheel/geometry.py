"""Register the two visible wheel faces to the frozen coastal H3 master."""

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
WIDTH, HEIGHT, FRAMES, FPS = 576, 384, 144, 24
SCALE = 1.5
KEY_FRAMES = np.array((0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64,
                       72, 80, 88, 96, 104, 112, 120, 128, 136, 143))

# Measurements on enlarged frames of the 384 × 256 source. Each keyframe
# records the center of the photographed rim, horizontal/vertical rim
# radius, horizontal shear per vertical pixel, and the outer tire's lowest
# visible coordinate. The dark tire and its contact shadow stay in the plate.
FRONT = np.array((
    (123.2, 153.5, 4.5, 10.4, .09, 167),
    (119.0, 155.2, 4.6, 11.4, .11, 169),
    (114.8, 155.1, 5.0, 11.8, .11, 170),
    (109.4, 157.7, 5.2, 13.0, .10, 173),
    (109.2, 159.7, 5.8, 13.2, .12, 176),
    (107.8, 160.7, 6.4, 14.0, .12, 178),
    (106.3, 161.3, 6.9, 15.5, .12, 181),
    (107.0, 164.3, 7.6, 15.2, .12, 183),
    (110.7, 165.4, 8.3, 15.9, .10, 185),
    (115.5, 168.9, 9.5, 17.3, .12, 190),
    (126.4, 170.8, 11.0, 19.5, .13, 195),
    (145.1, 174.2, 12.1, 20.4, .15, 199),
    (161.5, 175.8, 14.5, 22.2, .12, 203),
    (179.1, 178.3, 16.1, 24.0, .13, 207),
    (198.1, 180.9, 18.4, 25.8, .13, 211),
    (211.3, 183.8, 19.1, 25.5, .12, 213),
    (214.4, 184.0, 19.3, 25.6, .10, 213),
    (207.7, 183.1, 19.4, 25.6, .11, 212),
    (197.8, 179.5, 19.1, 25.0, .11, 208),
    (193.8, 176.6, 19.0, 24.4, .10, 205),
    (193.7, 175.2, 18.6, 24.1, .09, 202),
    (193.4, 174.3, 18.2, 23.9, .09, 201),
    (192.2, 173.2, 18.0, 23.7, .09, 199),
))
REAR = np.array((
    (101.9, 145.8, 2.3, 10.0, .06, 159),
    (94.0, 146.6, 2.65, 10.4, .07, 160),
    (86.7, 147.0, 2.75, 10.7, .07, 161),
    (79.6, 148.4, 3.1, 11.2, .07, 163),
    (74.4, 150.5, 3.45, 11.5, .08, 165),
    (69.6, 150.6, 3.9, 12.0, .07, 165),
    (63.9, 150.6, 4.85, 12.7, .07, 167),
    (58.9, 150.8, 5.4, 13.3, .08, 168),
    (56.3, 151.4, 5.8, 13.5, .09, 169),
    (49.8, 152.2, 6.6, 14.3, .10, 171),
    (48.4, 153.7, 7.7, 15.3, .10, 173),
    (49.5, 156.4, 8.8, 17.1, .10, 177),
    (53.8, 156.8, 9.9, 17.4, .11, 179),
    (58.4, 158.0, 11.5, 18.9, .11, 182),
    (61.6, 161.7, 12.4, 19.9, .10, 187),
    (64.1, 163.2, 12.7, 20.6, .085, 188),
    (65.5, 163.9, 12.9, 21.1, .09, 189),
    (57.6, 161.3, 12.25, 20.7, .09, 187),
    (49.6, 160.6, 12.3, 20.0, .09, 186),
    (47.2, 158.8, 12.3, 19.9, .085, 184),
    (49.9, 157.5, 12.35, 19.9, .083, 182),
    (52.6, 156.4, 12.2, 19.6, .08, 180),
    (55.5, 154.8, 12.1, 19.5, .077, 178),
))


def source_checksum(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def interpolate(values: np.ndarray) -> np.ndarray:
    """Interpolate each projection parameter without overshooting landmarks."""
    times = KEY_FRAMES.astype(np.float64)
    distance = np.diff(times)
    slope = np.diff(values, axis=0) / distance[:, None]
    derivative = np.zeros_like(values)
    derivative[0], derivative[-1] = slope[0], slope[-1]
    for i in range(1, len(times) - 1):
        both = slope[i - 1] * slope[i] > 0
        left = 2 * distance[i] + distance[i - 1]
        right = distance[i] + 2 * distance[i - 1]
        derivative[i, both] = (left + right) / (
            left / slope[i - 1, both] + right / slope[i, both]
        )

    result = np.empty((FRAMES, values.shape[1]), np.float64)
    for i, stride in enumerate(distance):
        t = np.arange(int(stride))[:, None] / stride
        start, stop = int(times[i]), int(times[i + 1])
        result[start:stop] = (
            (2 * t**3 - 3 * t**2 + 1) * values[i]
            + (t**3 - 2 * t**2 + t) * stride * derivative[i]
            + (-2 * t**3 + 3 * t**2) * values[i + 1]
            + (t**3 - t**2) * stride * derivative[i + 1]
        )
    result[-1] = values[-1]
    return result


def pixel_center(value: float) -> float:
    return (value + 0.5) * SCALE - 0.5


def rim_poses() -> list[dict]:
    records = []
    for index, (front, rear) in enumerate(zip(interpolate(FRONT), interpolate(REAR), strict=True)):
        frame = {"frame": index}
        for role, (cx, cy, rx, ry, lean, contact_y) in (("front", front), ("rear", rear)):
            cx, cy, contact_y = map(pixel_center, (cx, cy, contact_y))
            rx, ry = rx * SCALE, ry * SCALE
            face = np.array([[rx, lean * ry, cx], [0, ry, cy], [0, 0, 1]])
            frame[role] = {
                "visible": True,
                "center": [round(v, 4) for v in (cx, cy)],
                "axes": [round(v, 4) for v in (rx, ry)],
                "lean": round(float(lean), 5),
                "rim_to_image": face.round(5).tolist(),
                "tire_contact": [round(v, 4) for v in (cx + lean * (contact_y - cy), contact_y)],
                "min_source_tire_clearance_px": round(contact_y - (cy + ry), 4),
            }
        records.append(frame)
    return records


def ramp(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0, 1)
    return values * values * (3 - 2 * values)


def geometry_masks(poses: list[dict]) -> dict[str, np.ndarray]:
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    front = np.zeros((FRAMES, HEIGHT, WIDTH), np.float32)
    rear = np.zeros_like(front)
    arch = np.zeros(front.shape, np.uint8)
    contact = np.zeros_like(arch)
    for frame in poses:
        index = frame["frame"]
        for rim, destination in (("front", front), ("rear", rear)):
            pose = frame[rim]
            cx, cy = pose["center"]
            rx, ry = pose["axes"]
            v = (yy - cy) / ry
            u = (xx - cx - pose["lean"] * (yy - cy)) / rx
            distance = np.hypot(u, v)
            x_floor, y_floor = pose["tire_contact"]

            # Clip against the measured wheel face. The upper lip has a
            # slightly wider transition under the occluding fender.
            limit = 1.015 - .040 * ramp((-v - .5) / .45)
            feather = min(.23, max(.10, 1.60 / rx))
            alpha = ramp((limit - distance) / feather)
            alpha *= ramp((y_floor - 2.2 - yy) / 1.5)
            destination[index] = alpha
            arch[index] |= ((v < -.27) & (distance >= limit) & (distance < 1.19)).astype(np.uint8)
            contact[index] |= ((abs(yy - y_floor) <= 2.0)
                               & (abs(xx - x_floor) <= max(3.0, rx * .45))).astype(np.uint8)

    alpha = np.maximum(front, rear)
    if np.any(alpha[arch > 0]) or np.any(alpha[contact > 0]):
        raise ValueError("A wheel edit overlaps the protected arch or estimated tire contact")
    return {"front": front, "rear": rear, "alpha": alpha, "arch": arch, "contact": contact}


def read_source(path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-threads", "1", "-vf",
         f"scale={width}:{height}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, height, width, 3)


def road_pair(before: np.ndarray, after: np.ndarray, contacts: np.ndarray,
              next_contacts: np.ndarray, car_box: list[int], tire_radii: np.ndarray):
    """Estimate relative advance after registering actual road marks."""
    height, width = before.shape
    support = np.zeros(before.shape, np.uint8)
    support[max(0, int(contacts[:, 1].min()) - 8):] = 255
    x0, y0, x1, y1 = car_box
    support[max(0, y0 - 8):min(height, y1 + 14), max(0, x0 - 14):min(width, x1 + 14)] = 0
    points = cv2.goodFeaturesToTrack(before, 120, .009, 4, mask=support, blockSize=5)
    if points is None or len(points) < 6:
        return None
    moved, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        before, after, points, None, winSize=(19, 19), maxLevel=2
    )
    returned, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        after, before, moved, None, winSize=(19, 19), maxLevel=2
    )
    stable = ((forward_status[:, 0] > 0) & (backward_status[:, 0] > 0)
              & (np.linalg.norm((returned - points)[:, 0], axis=1) < .7))
    source, target = points[stable], moved[stable]
    if len(source) < 6:
        return None
    plane, selected = cv2.findHomography(source, target, cv2.RANSAC, .75)
    if plane is None or selected.sum() < 6 or not np.isfinite(plane).all():
        return None

    road_only = cv2.perspectiveTransform(contacts[None].astype(np.float32), plane)[0]
    axle = next_contacts[1] - next_contacts[0]
    axle /= np.linalg.norm(axle)
    advance = (next_contacts - road_only) @ axle
    angular_proxy = np.degrees(advance / tire_radii)
    error = np.linalg.norm(cv2.perspectiveTransform(source, plane) - target, axis=-1)[:, 0]
    return (int(selected.sum()), float(np.median(error[selected[:, 0] > 0])),
            *map(float, advance), *map(float, angular_proxy))


def road_motion(source: Path, poses: list[dict]) -> dict:
    reference = json.loads(STRUCTURE.read_text())
    if reference["h3_master_sha256"] != MASTER_SHA256:
        raise ValueError("Expected the shared source vehicle silhouette")
    original = read_source(source, 384, 256)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in original]
    contacts = np.array([[frame[rim]["tire_contact"] for rim in ("rear", "front")] for frame in poses])
    contacts = (contacts + .5) / SCALE - .5
    # For this shot, the original sidewall adds roughly one sixth of the
    # projected rim radius. This is a screen-space motion proxy.
    radius = np.array([[frame[rim]["axes"][0] for rim in ("rear", "front")] for frame in poses])
    radius *= 1.18 / SCALE
    pairs = []
    for i in range(FRAMES - 1):
        measurement = road_pair(gray[i], gray[i + 1], contacts[i], contacts[i + 1],
                                reference["frame_observations"][i]["track_box"], radius[i])
        pairs.append([i, *measurement] if measurement is not None else None)
    blocks = []
    for start in range(0, len(pairs), 16):
        valid = np.array([row for row in pairs[start:start+16] if row is not None])
        if len(valid):
            blocks.append({
                "start_frame": start,
                "registered_pairs": len(valid),
                "front_phase_proxy_degrees_median": float(np.median(valid[:, 6])),
                "rear_phase_proxy_degrees_median": float(np.median(valid[:, 5])),
                "road_reprojection_source_px_median": float(np.median(valid[:, 2])),
            })
    return {
        "source_sha256": MASTER_SHA256,
        "method": "KLT forward-backward optical flow, source road homography, projected axle displacement",
        "limit": "screen-space rolling proxy; physical angular speed needs calibrated camera and tire radius",
        "tire_radius_to_rim_radius_assumption": 1.18,
        "columns": ["frame", "stable_road_inliers", "road_reprojection_error_px_median",
                    "rear_screen_forward_px", "front_screen_forward_px",
                    "rear_phase_proxy_degree", "front_phase_proxy_degree"],
        "blocks": blocks,
        "pairs": pairs,
    }


def evidence_sheet(path: Path, source: np.ndarray, poses: list[dict], mattes: dict[str, np.ndarray]) -> None:
    selected = (0, 24, 48, 72, 96, 120, 134, 143)
    w, h = 315, 151
    canvas = Image.new("RGB", (2 * w, (len(selected) + 1) * h), "#102b3e")
    draw = ImageDraw.Draw(canvas)
    face = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    font = ImageFont.truetype(face, 15) if face.is_file() else ImageFont.load_default()
    draw.text((12, 16), "母版轮面定位与保护边界", fill="white", font=font)
    draw.text((12, 45), "青色为轮面支持区，橙色为轮拱侧保护带。", fill="#dbeaf0", font=font)
    draw.text((12, 74), "绿色为估计接地区间，该区沿用原片。", fill="#dbeaf0", font=font)
    for row, i in enumerate(selected, 1):
        for col, role in enumerate(("front", "rear")):
            rgb = source[i].astype(np.float32)
            pose = poses[i][role]
            x, y = pose["center"]
            rx, ry = pose["axes"]
            for mask, color in ((mattes[role][i], (20, 199, 246)),
                                (mattes["arch"][i], (250, 177, 63)),
                                (mattes["contact"][i], (127, 243, 91))):
                weight = mask[..., None] * .43
                rgb = rgb * (1 - weight) + np.array(color) * weight
            display = Image.fromarray(np.rint(rgb).astype(np.uint8))
            crop = display.crop((int(x - rx - 17), int(y - ry - 12),
                                 int(x + rx + 17), int(y + ry + 17)))
            crop.thumbnail((w - 24, h - 26), Image.Resampling.LANCZOS)
            factor = min((w - 24) / crop.width, (h - 26) / crop.height)
            crop = crop.resize((round(crop.width * factor), round(crop.height * factor)),
                               Image.Resampling.NEAREST)
            offset = (col * w + (w - crop.width) // 2, row * h + 24)
            canvas.paste(crop, offset)
            label = "前轮" if role == "front" else "后轮"
            draw.text((col * w + 12, row * h + 4), f"{label}  第 {i + 1} 帧  {i / FPS:.2f} 秒",
                      fill="white", font=font)
    canvas.save(path, quality=94, subsampling=0)


def run(source: Path, output: Path) -> None:
    sha = source_checksum(source)
    if sha != MASTER_SHA256:
        raise ValueError("The wheel landmarks were measured on the frozen coastal H3 master")
    output.mkdir(parents=True, exist_ok=True)
    poses = rim_poses()
    masks = geometry_masks(poses)
    evidence_sheet(output / "geometry-audit.jpg", read_source(source), poses, masks)
    np.savez_compressed(output / "rim-mattes.npz", **masks)
    book = {
        "width": WIDTH, "height": HEIGHT, "fps": FPS, "source_sha256": sha,
        "landmarks_frame_indices": KEY_FRAMES.tolist(),
        "uv_convention": "right-positive, down-positive, unit disk; image angle clockwise",
        "mattes_sha256": source_checksum(output / "rim-mattes.npz"),
        "scope": "visible rim face only; upper fender and estimated ground contact excluded",
        "lowest_contact_clearance_px": {
            rim: min(frame[rim]["min_source_tire_clearance_px"] for frame in poses)
            for rim in ("front", "rear")
        },
        "frames": poses,
    }
    (output / "poses.json").write_text(json.dumps(book, ensure_ascii=False, indent=2) + "\n")
    (output / "road-motion-diagnostic.json").write_text(
        json.dumps(road_motion(source, poses), ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.source, args.out)
