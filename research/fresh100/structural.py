"""Derive structural input masks from a fresh H3 clip, and gate real VAE writeback."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


HERE = Path(__file__).parent
BONES = (("neck", "left_shoulder"), ("neck", "right_shoulder"),
         ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
         ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
         ("neck", "root"), ("root", "left_hip"), ("root", "right_hip"),
         ("left_hip", "left_knee"), ("right_hip", "right_knee"),
         ("left_knee", "left_ankle"), ("right_knee", "right_ankle"))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box(mask):
    y, x = np.where(mask)
    return (x.min(), y.min(), x.max()+1, y.max()+1) if len(x) else None


def expand(mask, amount):
    content = Image.fromarray((mask * 255).astype(np.uint8))
    filtering = ImageFilter.MaxFilter if amount > 0 else ImageFilter.MinFilter
    return np.asarray(content.filter(filtering(abs(amount) * 2 + 1))) != 0


def soften(mask, radius):
    material = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    return np.asarray(material.filter(ImageFilter.GaussianBlur(radius))) / 255


def intersection(a, b):
    common = (a & b).sum()
    return common / max(1, (a | b).sum())


def candidate_mask(detection, runtime, shape, previous):
    if not detection.get("mask"):
        return None, 0
    width, height = detection["mask"]
    array = np.fromfile(runtime / f'{detection["frame"]:03d}.mask', np.uint8).reshape(height, width)
    labels = np.asarray(Image.fromarray(array).resize(shape[::-1], Image.Resampling.NEAREST))
    scores = []
    for label in detection["ids"]:
        mask = labels == label
        bounds = box(mask)
        if bounds is None:
            continue
        l, t, r, b = bounds
        rows, cols = shape
        cx, cy = (l + r) / (2 * cols), (t + b) / (2 * rows)
        area, aspect = mask.mean(), (r - l) / (b - t)
        if not (.018 < area < .58 and 1.10 < aspect < 5.8 and .29 < cy < .89):
            continue
        score = min(area * 6, 1) - 1.35 * abs(cx - .49) - abs(cy - .63)
        if previous is not None:
            score += 2 * intersection(mask, previous)
        scores.append((float(score), int(label), mask))
    if not scores:
        return None, 0
    _, label, mask = max(scores, key=lambda item: item[0])
    if previous is not None and intersection(mask, previous) < .25:
        return None, 0
    return mask, label


def morph_mask(a, b, mix):
    """Warp endpoint polygons to their interpolated box before averaging support."""
    ba, bb = np.asarray(box(a)), np.asarray(box(b))
    dst = np.rint((1 - mix) * ba + mix * bb).astype(int)
    result = np.zeros_like(a, dtype=np.float32)
    x, y, r, d = dst
    for src, (left, top, right, bottom), blend in ((a, ba, 1-mix), (b, bb, mix)):
        warp = Image.fromarray(src[top:bottom, left:right].astype(np.uint8) * 255)
        converted = np.asarray(warp.resize((r-x, d-y), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        result[y:d, x:r] += blend * converted
    return result >= .45


def track_anchors(entries, runtime, shape):
    anchors, previous = {}, None
    for row in entries:
        mask, label = candidate_mask(row, runtime, shape, previous)
        if mask is not None:
            anchors[row["frame"]] = (mask, label)
            previous = mask
    return anchors


def proxies(frame, mask):
    """Form a 2.5D proxy from the observed silhouette, cabin bands and wheel bays."""
    height, width = mask.shape
    x0, y0, x1, y1 = box(mask)
    yy, xx = np.ogrid[:height, :width]
    horizontal = (xx - x0) / (x1 - x0)
    # Track the silhouette's upper edge per x. Car window heights are measured
    # from this local edge, which keeps the mask attached under camera motion.
    upper = np.argmax(mask, axis=0)
    vertical = (yy - upper[None, :]) / (y1 - y0)
    box_y = (yy - y0) / (y1 - y0)
    glass = mask & (horizontal > .13) & (horizontal < .69) & (vertical < .34) & (box_y < .55)
    # Near side wheels are only represented as projected wheel bays. A luma
    # gate protects dark tires, headlights, grille and reflections independently.
    wheel_bays = mask & (box_y >= .60) & (
        ((horizontal > .03) & (horizontal < .18)) |
        ((horizontal > .39) & (horizontal < .64))
    )
    rgb = np.asarray(frame, dtype=np.float32) / 255
    luma = rgb @ np.array((.2126, .7152, .0722))
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    middle = float(np.median(luma[mask]))
    dark_limit = float(np.clip(middle * .70, .24, .39))
    dark_or_glint = mask & ((luma < dark_limit) | (luma > .88) | (saturation > .23))
    numerical_guard = (glass | wheel_bays | dark_or_glint) & mask
    interior = expand(mask, -2)
    paint = soften(interior & ~expand(numerical_guard, 1), 2) * interior * ~numerical_guard
    background = (1 - soften(expand(mask, 8), 5)) * ~mask
    shade = np.clip(187 + 38*(1-box_y) + 24*np.sin(vertical * np.pi), 0, 255)
    white = np.asarray(np.broadcast_to(shade, (height, width)), dtype=np.uint8).copy()
    white[~mask] = 17
    white[glass] = 110
    white[wheel_bays] = 57
    return paint, background, numerical_guard, glass, white


def best_person(row, glass):
    shape = glass.shape
    window = expand(glass, 3)
    candidates = []
    for skeleton in row.get("bones", []):
        accepted = {}
        for key, (xx, yy, confidence) in skeleton.items():
            x, y = int(xx * shape[1]), int(yy * shape[0])
            if confidence >= .40 and 0 <= x < shape[1] and 0 <= y < shape[0] and window[y, x]:
                accepted[key] = (x, y, confidence)
        if len(accepted) >= 5 and {"left_shoulder", "right_shoulder"} <= accepted.keys():
            candidates.append((sum(p[2] for p in accepted.values()), accepted))
    bone = max(candidates, key=lambda value: value[0])[1] if candidates else {}
    faces = []
    for item in row.get("faces", []):
        x, y, w, h = (part * extent for part, extent in zip(item["bbox"], (*shape[::-1], *shape[::-1])))
        cx, cy = int(x + w / 2), int(y + h / 2)
        if (w >= 14 and h >= 16 and item["confidence"] >= .75 and item["has_landmarks"] and
                "yaw_rad" in item and 0 <= cx < shape[1] and 0 <= cy < shape[0] and window[cy, cx]):
            faces.append((item["confidence"], (x, y, w, h), item["yaw_rad"]))
    face = max(faces, default=None)
    return bone, face


def person_layers(row, glass):
    joints, face = best_person(row, glass)
    bone_img = Image.new("RGB", glass.shape[::-1])
    d = ImageDraw.Draw(bone_img)
    for a, b in BONES:
        if a in joints and b in joints:
            d.line((joints[a][:2], joints[b][:2]), fill=(88, 210, 245), width=3)
    for x, y, _ in joints.values():
        d.ellipse((x-2, y-2, x+2, y+2), fill=(236, 247, 255))
    face_img = Image.new("RGB", glass.shape[::-1])
    if face:
        _, (x, y, w, h), yaw = face
        d = ImageDraw.Draw(face_img)
        d.rectangle((x, y, x+w, y+h), outline=(255, 202, 88), width=2)
        cx, cy = x + w/2, y + h/2
        d.line((cx, cy, cx + 22*np.sin(yaw), cy-8), fill=(97, 230, 228), width=3)
    return joints, face, bone_img, face_img


def packed_area(mask, shape, extra=14):
    """Approximate VAE receptive support by pooling 17 source frames into 5 cells.

    Guard outside the region is exact at the written tensor, and decoded RGB
    differences still need measurement because receptive fields overlap.
    """
    if len(shape) != 5:
        raise ValueError(f"Expected B,C,T,H,W, got {shape}")
    time, height, width = shape[-3:]
    if mask.ndim != 3 or not len(mask):
        raise ValueError("Expected mask shaped as frames, height, width")
    padded = np.pad(mask, ((0, extra), (0, 0), (0, 0)), mode="edge").astype(np.float32) / 255
    edges = np.rint(np.linspace(0, len(padded), time+1)).astype(int)
    area = [Image.fromarray(padded[a:max(a+1, b)].mean(axis=0)).resize((width, height), Image.Resampling.BOX)
            for a, b in zip(edges[:-1], edges[1:])]
    return np.stack([np.asarray(item, dtype=np.float32) for item in area])[None, None]


def latent_controls(mask_pack, shape, kind, extra=14):
    """Return the conditional blend mask used for numeric latent edit."""
    aliases = {"vehicle": "car", "environment": "background", "lighting": "background", "time": "background"}
    mask_name = aliases.get(kind, kind)
    if mask_name not in ("paint", "car", "background", "person"):
        raise ValueError(f"Unknown structural edit scope: {kind}")
    editable = packed_area(mask_pack[mask_name], shape, extra)
    protect = packed_area(mask_pack["person"] if mask_name != "person" else mask_pack["vehicle_guard"], shape, extra)
    # Mixed spatial cells receive a tapered value. Strong overlap with a
    # confidently observed person means absolutely no edit in the cell.
    valid = (editable >= .12) & (protect < .12)
    return np.where(valid, editable * (1-protect)**2, 0).astype(np.float32)


def apply_controls(base, edited, mask_pack, *, kind, strength=1.0, extra=14):
    if base.shape != edited.shape or not np.isfinite(base).all() or not np.isfinite(edited).all():
        raise ValueError("Expected same-shaped finite H3 tensors")
    if not 0 < strength <= 1:
        raise ValueError("Expected a strength between 0 and 1")
    gate = latent_controls(mask_pack, base.shape, kind, extra)
    altered = base + (edited - base) * (gate * strength)
    changed = np.any(altered != base, axis=(0, 1))
    return altered, {
        "kind": kind,
        "candidate_supported": bool(np.any(gate)),
        "latent_cell_count": int(gate.size),
        "active_latent_cells": int(np.count_nonzero(gate)),
        "changed_latent_cells": int(changed.sum()),
        "changed_unsupported_latent_cells": int(np.count_nonzero(changed & (gate[0, 0] == 0))),
        "gate_max": float(gate.max()),
        "mean_absolute_tensor_delta": float(np.abs(altered-base).mean()),
    }


def collect(path, runtime, evidence):
    frames = [Image.open(file).convert("RGB") for file in sorted((runtime / "frames").glob("*.png"))]
    if len(frames) != 144:
        raise ValueError(f"Expected 144 decoded master frames, found {len(frames)}")
    width, height = frames[0].size
    observations_file = runtime / "detections/vision.json"
    detections = json.loads(observations_file.read_text())
    rows = {row["frame"]: row for row in detections}
    anchors = track_anchors(detections, observations_file.parent, (height, width))
    keyframes = list(anchors)
    if len(anchors) < .66 * len(detections):
        raise RuntimeError(f"Only {len(anchors)}/{len(detections)} foreground observations matched the car")
    keys = ("paint", "car", "background", "guard", "vehicle_guard", "person")
    masks = {key: np.zeros((len(frames), height, width), dtype=np.uint8) for key in keys}
    records, thumbs = [], {}
    publish_frames = {0, 24, 48, 72, 96, 120, 143}
    make_directory = runtime / "control-png"
    make_directory.mkdir(exist_ok=True)
    for i, frame in enumerate(frames):
        low = max((s for s in keyframes if s <= i), default=keyframes[0])
        high = min((s for s in keyframes if s >= i), default=keyframes[-1])
        if min(abs(i-low), abs(i-high)) > 6 or high-low > 12:
            records.append({"frame": i, "status": "unreliable_foreground_track"})
            continue
        car = anchors[low][0] if low == high else morph_mask(anchors[low][0], anchors[high][0], (i-low)/(high-low))
        paint, background, vehicle_guard, glass, white = proxies(frame, car)
        joints, face, bone_png, face_png = person_layers(rows.get(i, {}), glass)
        person = np.any(np.asarray(bone_png) > 0, axis=2) | np.any(np.asarray(face_png) > 0, axis=2)
        person = expand(person, 3) & glass
        paint *= ~person
        guard = vehicle_guard | person
        arrays = (paint, car, background, guard, vehicle_guard, person)
        for channel, data in zip(keys, arrays):
            masks[channel][i] = np.rint(255 * data).astype(np.uint8)
        bound = [int(v) for v in box(car)]
        records.append({"frame": i, "source_anchors": [low, high], "track_box": bound,
                        "car_pixels": int(car.sum()), "roi_paint_pixels": int((paint > 0).sum()),
                        "calibrated_body_joints": len(joints), "calibrated_face": bool(face),
                        "joints": joints, "face": face})
        if i in publish_frames:
            white_png = Image.fromarray(white).convert("RGB")
            paint_png = Image.fromarray(masks["paint"][i])
            for key, image in {"white": white_png, "bone": bone_png, "face": face_png,
                               "paint": paint_png}.items():
                image.save(make_directory / f"{key}-f{i:03d}.png")
            overlay = Image.blend(frame, Image.new("RGB", frame.size, (41, 222, 185)), .56)
            original_mask = Image.fromarray(masks["paint"][i])
            overlay = Image.composite(overlay, frame, original_mask)
            thumbs[i] = (frame, white_png, overlay, bone_png, face_png)
    archive = runtime / "structure-masks.npz"
    temporary = tempfile.NamedTemporaryFile(prefix=".structure-masks.", suffix=".npz", dir=runtime, delete=False)
    with temporary as output:
        np.savez_compressed(output, **masks)
    Path(temporary.name).replace(archive)
    totals = {
        "h3_master_sha256": fingerprint(path),
        "frames": len(frames), "rgb_dimensions": [width, height],
        "vision_frames": len(detections), "car_track_anchor_frames": len(anchors),
        "car_frames_tracked": int(np.count_nonzero(masks["car"].sum(axis=(1, 2)))),
        "paint_pixels_median": int(np.median((masks["paint"] > 0).sum(axis=(1, 2)))),
        "body_observation_frames_raw": sum(bool(r.get("bones")) for r in detections),
        "face_observation_frames_raw": sum(bool(r.get("faces")) for r in detections),
        "reliable_body_frames": sum(bool(r.get("calibrated_body_joints")) for r in records),
        "reliable_face_frames": sum(bool(r.get("calibrated_face")) for r in records),
        "mask_sha256": fingerprint(archive), "frame_observations": records,
    }
    evidence.mkdir(exist_ok=True, parents=True)
    (evidence / "master-structure.json").write_text(json.dumps(totals, indent=2) + "\n")
    make_sheet(thumbs, evidence)
    print(archive)
    print(json.dumps({k: v for k, v in totals.items() if k != "frame_observations"}, indent=2))


def make_sheet(thumbs, evidence):
    if not thumbs:
        raise ValueError("No selected frames for the structure visualization")
    selected = {k: thumbs[k] for k in [0, 48, 96, 143] if k in thumbs}
    labels = ("新 H3 母版抽帧", "轮廓曲面代理", "漆面编辑区域", "人体骨架通道", "面部方向通道")
    w, h, gap, margin = 270, 180, 9, 15
    paper = Image.new("RGB", (margin*2 + 5*(w+gap)-gap, 111+len(selected)*(h+gap)), "#eef4f2")
    draw = ImageDraw.Draw(paper)
    font = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    def set_font(size):
        return ImageFont.truetype(str(font), size, index=1) if font.exists() else ImageFont.load_default(size=size)
    draw.text((margin, 10), "新 H3 母版｜结构条件怎样限制潜空间写回", font=set_font(32), fill="#143a40")
    draw.text((margin, 51), "轮廓代理随车移动，绿色只表示漆面编辑范围。人体或面向不可可靠观察时，两路保持空置。", font=set_font(20), fill="#426569")
    for column, label in enumerate(labels):
        draw.text((margin+column*(w+gap), 82), label, font=set_font(20), fill="#19756e")
    for row, (frame, images) in enumerate(selected.items()):
        y = 109 + row*(h+gap)
        for column, picture in enumerate(images):
            tile = picture.resize((w,h))
            x = margin+column*(w+gap)
            paper.paste(tile, (x,y))
            if not column:
                draw.rounded_rectangle((x+6,y+6,x+55,y+27), 3, fill="#174043")
                draw.text((x+10,y+5), f"F{frame:03}", font=set_font(14), fill="white")
    paper.save(evidence / "master-structure.jpg", quality=92, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--evidence", type=Path, default=HERE / "structure-evidence")
    args = parser.parse_args()
    collect(args.master, args.runtime, args.evidence)


if __name__ == "__main__":
    main()
