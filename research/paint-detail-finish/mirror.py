"""Track the painted near-mirror cap on the six-second coastal master."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
TRACK = ROOT / "research/fresh100/structure-evidence/master-structure.json"
DEFAULT_OUT = ROOT / ".runtime/paint-detail-finish/mirror"
LUMA = np.asarray((.2126, .7152, .0722), dtype=np.float32)

# Measured on enlarged frames of this master in source-pixel coordinates.
# Eight corresponding contour points run clockwise from the lower-left
# edge. Prior to frame 24 the cap cannot be separated confidently from the
# small window reflection. Fade into the stable, larger view after that.
CAP_KEYFRAMES = {
    16: (0.0, ((88,126.7),(89,124.1),(94,122.0),(98,122.4),(101,124.0),(104,128.6),(101.3,129.5),(94,127.5))),
    24: (.44, ((82,125.6),(85,122.8),(89,120.8),(94,120.7),(98,123.3),(99,126.8),(96.5,127.9),(89,126.9))),
    32: (.65, ((78.8,124.6),(81,122.4),(85,120.1),(90,120.0),(94,122.0),(98,126.1),(95.4,127.4),(87.5,126.5))),
    40: (.84, ((77.3,123.8),(80.4,121.3),(84.6,119.4),(89.4,119.4),(94,122.0),(97,126.0),(95,127.3),(86,125.8))),
    48: (.95, ((82.6,124.2),(86.3,120.4),(91,118.8),(96.4,119.1),(100.2,120.5),(103.3,125.5),(100.2,126.2),(91,124.9))),
    56: (1.0, ((94.3,123.6),(97.5,119.4),(102,117.9),(107.4,117.6),(111.4,119.3),(114.5,124.8),(111.6,125.4),(102,124.4))),
    64: (1.0, ((102.7,123.6),(106,119.8),(111.7,117.4),(117.3,117.3),(122,119.3),(125.3,124.8),(122.4,125.6),(112,124.6))),
    72: (1.0, ((118.8,123.9),(121.6,119.7),(126.3,117.5),(131.8,117.4),(136.0,120.0),(140.3,125.6),(137.5,126.1),(127.8,124.8))),
    80: (1.0, ((129.1,124.2),(130.8,120.4),(134.6,117.5),(141.3,117.3),(146.6,119.5),(150.1,125.3),(148.3,126.0),(137.8,124.9))),
    88: (1.0, ((135.4,124.1),(137.0,120.3),(140.9,117.5),(148.0,117.3),(153.9,119.0),(159.1,125.3),(156.9,126.0),(145.1,124.9))),
    96: (1.0, ((139.0,123.9),(141.5,119.9),(146.0,117.5),(152.1,117.4),(157.5,119.2),(161.9,124.5),(159.3,125.6),(148.8,124.8))),
    104: (1.0, ((132.9,123.5),(135.4,119.0),(140.7,116.1),(147.0,115.8),(151.8,117.9),(155.4,123.8),(152.8,124.5),(142.5,124.0))),
    112: (1.0, ((123.9,122.1),(126.1,117.7),(132.6,115.0),(138.5,114.7),(143.3,116.9),(147.1,122.2),(144.9,123.5),(133.7,122.8))),
    120: (1.0, ((120.1,121.4),(122.1,116.9),(127.7,114.5),(134.6,114.0),(139.6,115.8),(143.5,121.4),(140.8,122.4),(129.9,122.0))),
    128: (1.0, ((120.7,120.1),(122.9,116.1),(128.3,113.7),(134.2,113.4),(139.4,115.3),(143.4,120.6),(140.9,122.0),(130.6,121.2))),
    136: (1.0, ((122.6,120.4),(124.9,115.7),(130.7,113.4),(136.2,113.2),(142.1,115.1),(145.9,120.8),(143.2,121.8),(132.8,121.2))),
    143: (1.0, ((124.4,119.5),(126.6,115.3),(132.0,112.9),(137.6,112.7),(142.7,114.8),(146.0,119.4),(143.6,121.1),(134.7,120.5))),
}


def smoothstep(values, low, high):
    t = np.clip((values - low) / (high - low), 0, 1)
    return t*t*(3 - 2*t)


def contours(boxes):
    """Interpolate a small hand-labeled part in tracked vehicle coordinates."""
    boxes = np.asarray(boxes, dtype=np.float32)
    top_left = boxes[:,None,:2]
    dimensions = (boxes[:,2:] - boxes[:,:2])[:,None,:]
    if np.any(dimensions <= 0):
        raise ValueError("Invalid vehicle tracking boxes.")
    keys = list(CAP_KEYFRAMES)
    confidence, points = zip(*CAP_KEYFRAMES.values())
    normalized = (np.asarray(points, dtype=np.float32) - top_left[keys]) / dimensions[keys]
    positions = np.arange(len(boxes))
    flattened = normalized.reshape(len(keys), -1)
    path = np.stack([np.interp(positions, keys, value) for value in flattened.T], axis=-1)
    path = path.reshape(len(boxes), -1, 2) * dimensions + top_left
    strength = np.interp(positions, keys, confidence)
    return path, strength


def polygon_matte(points, shape):
    """Accurate partial coverage at edges, using a small supersampled patch."""
    lower = np.maximum(np.floor(np.min(points, axis=0)).astype(int)-2, 0)
    upper = np.minimum(np.ceil(np.max(points, axis=0)).astype(int)+3, shape[::-1])
    width, height = upper - lower
    scale = 8
    patch = Image.new("L", (width*scale, height*scale))
    ImageDraw.Draw(patch).polygon([tuple(p) for p in (points - lower)*scale], fill=255)
    data = np.asarray(patch.resize((width, height), Image.Resampling.BOX), dtype=np.float32)/255
    return slice(lower[1], upper[1]), slice(lower[0], upper[0]), data


def base_contour(path):
    """Approximate support for the dark trim immediately below the cap."""
    left, right, bottom_right = path[0], path[5], path[6]
    width = right[0] - left[0]
    bottom = bottom_right[1]
    return np.asarray((
        left + (.3, .7), bottom_right + (.3, .1),
        (right[0] + .6, bottom + 2.5), (right[0] + 1.15, bottom + .32*width),
        (right[0] - .14*width, bottom + .39*width),
        (right[0] - .29*width, bottom + 3.1), (left[0]+1.5,left[1]+2.5),
    ), dtype=np.float32)


def masks(frames, boxes):
    """Return independent soft mattes for the cap and its dark attachment."""
    if frames.shape != (144, 256, 384, 3) or len(boxes) != len(frames):
        raise ValueError("Expected the original coastal master geometry.")
    paths, strengths = contours(boxes)
    shell = np.zeros(frames.shape[:-1], dtype=np.float32)
    core = np.zeros_like(shell)
    for frame, (path, strength) in enumerate(zip(paths, strengths, strict=True)):
        if strength <= 0:
            continue
        rows, cols, coverage = polygon_matte(path, frames.shape[1:3])
        luminance = frames[frame, rows, cols] @ LUMA
        # The black trim must stay black even with a slight tracing error.
        shell[frame,rows,cols] = coverage * strength * smoothstep(luminance, 37.0, 63.0)
        rows, cols, coverage = polygon_matte(base_contour(path), frames.shape[1:3])
        luminance = frames[frame, rows, cols] @ LUMA
        core[frame,rows,cols] = coverage * strength * (1 - smoothstep(luminance, 43.0, 72.0))
        core[frame,rows,cols] *= shell[frame,rows,cols] == 0
    return {"mirror_paint": shell, "mirror_core": core}


def make_evidence(out, frames, boxes, result):
    paths, confidence = contours(boxes)
    indices = (24, 48, 80, 113, 143)
    board = Image.new("RGB", (580, 895), (22, 30, 39))
    draw = ImageDraw.Draw(board)
    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    text = ImageFont.truetype(font_path, 16, index=1)
    title = ImageFont.truetype(font_path, 24, index=1)
    draw.text((17, 15), "近侧后视镜外壳与底座", font=title, fill="white")
    for j, label in enumerate(("母版原帧", "外壳（粉）　底座和支臂（青）")):
        draw.text((16+j*283, 48), label, font=text, fill="white")
    for i, f in enumerate(indices):
        left, top = np.floor(paths[f].min(axis=0)).astype(int) - (5, 3)
        right, bottom = np.ceil(paths[f].max(axis=0)).astype(int) + (7, 11)
        rgb = frames[f,top:bottom,left:right].astype(np.float32)
        paint = result["mirror_paint"][f,top:bottom,left:right,None]
        guard = result["mirror_core"][f,top:bottom,left:right,None]
        overlay = rgb*(1-.57*paint-.48*guard) + paint*np.array((250.,36.,157.))*.57 + guard*np.array((40.,236.,186.))*.48
        y = 78+i*163
        for j, tile in enumerate((rgb, overlay)):
            x = 17+j*283
            zoom = Image.fromarray(np.rint(tile).astype(np.uint8))
            zoom = zoom.resize((zoom.width*5, zoom.height*5), Image.Resampling.NEAREST)
            board.paste(zoom, (x, y+27))
            draw.text((x, y), f"{f/24:.2f} 秒（第 {f} 帧）  强度 {confidence[f]:.2f}", font=text, fill="white")
    board.save(out / "mirror-evidence.jpg", quality=93, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parent / "fresh100"))
    from edit_batch import MASTER_SHA256, digest, read_rgb

    payload = json.loads(TRACK.read_text())
    if digest(MASTER) != MASTER_SHA256 or payload["h3_master_sha256"] != MASTER_SHA256:
        raise ValueError("Mirror anchors were traced for the frozen master.")
    frames = read_rgb(MASTER)
    boxes = [row["track_box"] for row in payload["frame_observations"]]
    result = masks(frames, boxes)
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "mirror-masks.npz"
    np.savez_compressed(archive, **result)
    summary = {"master_sha256": MASTER_SHA256, "mask_sha256": digest(archive), "manual_keys": list(CAP_KEYFRAMES)}
    summary.update({name: {"active_frames": int(np.count_nonzero(value.any(axis=(1,2)))),
                           "median_effective_pixels": float(np.median(value.sum(axis=(1,2))))}
                    for name, value in result.items()})
    (args.out / "mirror-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    make_evidence(args.out, frames, boxes, result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
