"""Register a new rim surface to the existing tire, arch, and road geometry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from material import WheelMaterial

PARTS = ("front", "rear")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def illumination(images, mattes):
    # Transfer the slowly changing illumination already visible on the
    # source. Spoke orientation should not drive reference exposure.
    luma = images @ np.array([.2126, .7152, .0722], dtype=np.float32)
    for key in PARTS:
        sampled = []
        for index, frame in enumerate(luma):
            use = mattes[key][index] > .5
            sampled.append(float(np.quantile(frame[use], .84)) if np.any(use) else np.nan)
        positions = np.arange(len(sampled))
        values = np.asarray(sampled, dtype=np.float32)
        valid = np.isfinite(values)
        if not np.any(valid):
            raise ValueError(f"The {key} rim has no visible exposure support.")
        values = np.interp(positions, positions[valid], values[valid]).astype(np.float32)
        values = cv2.GaussianBlur(values[None], (11, 1), sigmaX=2.5)[0]
        yield key, np.clip(.90 + .22 * (values / max(float(np.median(values)), 1.) - 1.), .76, 1.16)


def sample_rim(material, pose, motion, exposure, pixel_box):
    x0, y0, x1, y1 = pixel_box
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    inv = np.linalg.inv(np.asarray(pose["rim_to_image"], dtype=np.float64)).astype(np.float32)
    color = np.zeros((*xx.shape, 3), dtype=np.float32)
    for offset_x, offset_y in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):
        x = xx + offset_x
        y = yy + offset_y
        w = inv[2, 0] * x + inv[2, 1] * y + inv[2, 2]
        u = (inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]) / w
        v = (inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]) / w
        color += .25 * material.render(u, v, float(motion["phase_rad"]), exposure=float(exposure),
                                        angular_blur=float(motion["angular_blur_rad"]))
    return color


def render_wheels(images, positions, masks, rotation):
    poses = json.loads(positions.read_text())
    motion = json.loads(rotation.read_text())
    count, h, w, _ = images.shape
    if (poses["width"], poses["height"]) != (w, h) or len(poses["frames"]) != count or len(motion["frames"]) != count:
        raise ValueError("Wheel geometry, motion, and the original must share the same timeline.")
    with np.load(masks, allow_pickle=False) as fields:
        matte = {key: fields[key].astype(np.float32) for key in PARTS}
    if any(m.shape != (count, h, w) or not np.isfinite(m).all() or m.min() < 0 or m.max() > 1
           for m in matte.values()):
        raise ValueError("A wheel matte does not conform to the original raster.")
    strength = dict(illumination(images, matte))
    material = WheelMaterial()
    edited = images.copy()
    full = np.maximum(matte["front"], matte["rear"])
    for index, (pose, step) in enumerate(zip(poses["frames"], motion["frames"], strict=True)):
        if pose["frame"] != index or step.get("frame", index) != index:
            raise ValueError("The wheel records must preserve native frame numbers.")
        frame = edited[index]
        for key in PARTS:
            alpha = matte[key][index]
            ys, xs = np.where(alpha > 0)
            if not len(ys):
                continue
            if not pose[key]["visible"]:
                raise ValueError("An invisible rim has a nonempty compositing matte.")
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            xmin, ymin, xmax, ymax = box
            rgb = sample_rim(material, pose[key], step[key], strength[key][index], box)
            original = images[index, ymin:ymax, xmin:xmax].astype(np.float32)
            mixed = original + alpha[ymin:ymax, xmin:xmax, None] * (rgb - original)
            frame[ymin:ymax, xmin:xmax] = np.rint(mixed.clip(0, 255)).astype(np.uint8)
    if not np.array_equal(edited[full == 0], images[full == 0]):
        raise ValueError("The wheel guide modified original tire, road, or protected body pixels.")
    return edited, full, {"design": "original forged graphite five split-spoke wheel",
                          "asset_provenance": "project-owned procedural rim material, no third-party asset",
                          "poses_sha256": digest(positions), "mattes_sha256": digest(masks),
                          "motion_sha256": digest(rotation),
                          "rim_pixels_touched_by_frame": np.count_nonzero(full > 0, axis=(1, 2)).tolist(),
                          "protected_pixels_changed_before_encoding": 0}
