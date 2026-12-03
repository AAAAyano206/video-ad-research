"""Project a longer rear roof and side glass using the original hood-shot plate."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


RESEARCH = Path(__file__).resolve().parents[1]
MARKS = RESEARCH / "fresh100/structure-evidence/master-structure.json"
WHEEL = RESEARCH / "replacement-wheel/geometry.py"
PARTS = RESEARCH / "paint-retake/parts.py"
MASTER_SHA256 = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
FRAMES, WIDTH, HEIGHT, FPS = 144, 576, 384, 24


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_module(name: str, path: Path):
    module = importlib.util.spec_from_file_location(name, path)
    item = importlib.util.module_from_spec(module)
    module.loader.exec_module(item)
    return item


def read_source(path: Path) -> np.ndarray:
    media = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-threads", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        timeout=35,
    )
    return np.frombuffer(media, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def eased(amount: np.ndarray) -> np.ndarray:
    value = np.clip(amount, 0., 1.)
    return value*value*(3.-2.*value)


def resize_mask(mask: np.ndarray) -> np.ndarray:
    return cv2.resize((mask > 0).astype(np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)


def component_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)


def tracked_guard(frame: int, bbox: np.ndarray, wheel: dict, parts, xx, yy) -> tuple[np.ndarray, ...]:
    x0, y0, x1, y1 = bbox
    car_w, car_h = x1-x0, y1-y0
    front = xx >= round(x0 + .50*car_w)
    road = yy >= round(y0 + .57*car_h)
    mirror_x, mirror_y, mirror_rx, mirror_ry, mirror_lean = parts.component(parts.ANCHORS, 5, frame)
    local_y = (yy-y0)/car_h
    local_x = (xx-x0)/car_w
    mirror = (((local_x-mirror_x-mirror_lean*(local_y-mirror_y))/(mirror_rx+.009))**2
              + ((local_y-mirror_y)/(mirror_ry+.011))**2) <= 1.
    wheels = np.zeros((HEIGHT, WIDTH), bool)
    for role in ("front", "rear"):
        cx, cy = wheel[role]["center"]
        rx, ry = wheel[role]["axes"]
        radial = ((xx-cx-wheel[role]["lean"]*(yy-cy))/(rx*1.34+3))**2
        radial += ((yy-cy)/(ry*1.23+5))**2
        wheels |= radial <= 1.
    return front, road, mirror, wheels


def source_roof(mask: np.ndarray, bbox: np.ndarray) -> tuple[int, np.ndarray]:
    """Recover the staggered cabin start from the original tracked silhouette."""
    x0, y0, x1, y1 = bbox.astype(int)
    width = x1-x0
    region = mask[max(0, y0-3):min(HEIGHT, y1), max(0, x0):max(1, x0 + round(.51*width))]
    valid = region.any(axis=1)
    poses = np.flatnonzero(valid)
    if not len(poses):
        raise ValueError("Could not localize the original rear cabin edge")
    top = int(poses[0] + max(0, y0-3))
    samples = np.argmax(region[poses], axis=1) + max(0, x0)
    rows = np.interp(np.arange(HEIGHT), poses+max(0, y0-3), samples)
    stable = cv2.GaussianBlur(rows.reshape(-1, 1), (1, 0), sigmaX=0., sigmaY=1.25)[:, 0]
    return top, stable


def project_frame(source: np.ndarray, car: np.ndarray, bbox: np.ndarray, wheel: dict,
                  frame: int, gain: float, parts, grid: tuple[np.ndarray, ...]) -> dict:
    xx, yy = grid
    x0, y0, x1, y1 = bbox
    width, height = x1-x0, y1-y0
    top, left = source_roof(car, bbox)
    freeze_x = x0 + .486*width
    roof_stop = y0 + .375*height
    view = max(wheel["front"]["center"][0] - wheel["rear"]["center"][0], 0.)
    extend = min(view*gain, width*.135)

    # Warp a horizontal strip on the actual silhouette. At the shoulder the
    # deformation drops to zero, preserving the side panel and mirror line.
    roof_height = max(roof_stop-(y0+.195*height), 4.)
    weight = eased((roof_stop-np.arange(HEIGHT, dtype=np.float32))/roof_height)
    tail = x0 + .055*width
    target_left = np.minimum(left, np.maximum(left-extend*weight, tail))
    # Translate the rear section while easing displacement towards the driver.
    # Premultiplication keeps source sky out of the projected metal and glass.
    pillar = x0 + .24*width
    donor = xx + (left-target_left)[:, None]*eased((freeze_x-xx)/max(freeze_x-pillar, 6.))
    scope = (xx >= target_left[:, None]-1.6) & (xx < freeze_x) & (yy >= top-2)
    scope &= (yy < roof_stop) & (left[:, None] < freeze_x-2)
    rgb = source.astype(np.float32)
    coverage = cv2.GaussianBlur(car.astype(np.float32), (0, 0), .78)
    field = np.where(scope, donor, xx).astype(np.float32)
    warped = cv2.remap(rgb*coverage[..., None], field, yy, cv2.INTER_LINEAR)
    warped_alpha = cv2.remap(coverage, field, yy, cv2.INTER_LINEAR)
    donor_rgb = safe_unpremultiply(warped, warped_alpha, source)

    taper_x = eased((freeze_x-xx)/max(width*.026, 3))
    taper_y = eased((roof_stop-yy)/max(height*.046, 3))
    delta = np.abs(field-xx)
    placement = warped_alpha * taper_x * taper_y * eased(delta/.82)
    placement *= scope
    front, road, mirror, wheels = tracked_guard(frame, bbox, wheel, parts, xx, yy)
    mirror_distance = cv2.distanceTransform((~mirror).astype(np.uint8), cv2.DIST_L2, 5)
    placement *= eased(mirror_distance / 9.)
    lock = front | road | mirror | wheels
    placement[lock] = 0.
    guide = np.rint(np.clip(rgb + (donor_rgb-rgb)*placement[..., None], 0, 255)).astype(np.uint8)
    # Support is almost solid within the edit. The direct guide already
    # contains edge antialiasing, so preserve that guide at the interior.
    matte = np.where(placement > .007, np.minimum(placement*2.65, 1.), 0.).astype(np.float32)
    guide[matte == 0] = source[matte == 0]
    changed = np.any(guide != source, axis=2)
    vehicle = car.astype(bool)
    added = (warped_alpha >= .66) & scope & ~vehicle & (placement >= .48)
    if np.any(changed & (lock | (matte == 0))) or np.any(added & lock):
        raise AssertionError("The new geometry crossed a fixed panel, tire or road")

    profile_columns = scope.any(axis=0)
    target_vehicle = vehicle | added
    source_roof_y = np.where(profile_columns & vehicle.any(axis=0), vehicle.argmax(axis=0), -1)
    target_roof_y = np.where(profile_columns & target_vehicle.any(axis=0), target_vehicle.argmax(axis=0), -1)
    return {
        "guide": guide,
        "matte": matte,
        "guard_front": front.astype(np.uint8),
        "guard_road": road.astype(np.uint8),
        "guard_mirror": mirror.astype(np.uint8),
        "guard_wheels": wheels.astype(np.uint8),
        "guard_outside": (matte == 0).astype(np.uint8),
        "added_silhouette": added.astype(np.uint8),
        "source_roof_y": source_roof_y.astype(np.int16),
        "target_roof_y": target_roof_y.astype(np.int16),
        "projected_wheelbase": round(float(view), 4),
        "roof_shift": round(float(np.max(np.where(scope, field-xx, 0.))), 4),
    }


def safe_unpremultiply(pixels: np.ndarray, alpha: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.divide(pixels, np.maximum(alpha[..., None], .001),
                     out=source.astype(np.float32), where=alpha[..., None] > .001)


def evidence_sheet(path: Path, source: np.ndarray, arrays: dict[str, np.ndarray], rows: list[dict]) -> None:
    picks = (0, 30, 60, 90, 118, 134)
    panel_w, h = 392, 258
    sheet = Image.new("RGB", (2*panel_w+25, 86+len(picks)*h), "#142d3e")
    d = ImageDraw.Draw(sheet)
    use_font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    font = ImageFont.truetype(use_font, 16) if use_font.is_file() else ImageFont.load_default()
    d.text((14, 14), "同母版长车顶构造引导", fill="white", font=font)
    d.text((14, 44), "左列为原画面，右列为源纹理重投影。此图用于核对结构条件。", fill="#cfdfeb", font=font)
    for i, index in enumerate(picks):
        left, top, right, bottom = rows[index]["car_box"]
        bounds = (max(0, left-12), max(0, top-13), min(WIDTH, right+13), min(HEIGHT, bottom+8))
        for j, frame in enumerate((source[index], arrays["guide"][index])):
            thumb = Image.fromarray(frame).crop(bounds)
            factor = min((panel_w-23)/thumb.width, (h-45)/thumb.height)
            thumb = thumb.resize((round(thumb.width*factor), round(thumb.height*factor)),
                                 Image.Resampling.BICUBIC)
            x, y = 12+j*panel_w, 84+i*h
            label = "原片" if j == 0 else "长车顶结构引导"
            d.text((x, y), f"{index / FPS:.2f} 秒   {label}", fill="white", font=font)
            sheet.paste(thumb, (x, y+24))
    sheet.save(path, quality=94, subsampling=0)


def run(source: Path, original: Path, structure: Path, output: Path, gain: float) -> None:
    if digest(original) != MASTER_SHA256:
        raise ValueError("Expected the fixed H3 source for these geometry controls")
    marks = json.loads(MARKS.read_text())
    if marks["h3_master_sha256"] != MASTER_SHA256 or digest(structure) != marks["mask_sha256"]:
        raise ValueError("The vehicle silhouette must belong to the frozen master")
    source_rgb = read_source(source)
    with np.load(structure, allow_pickle=False) as package:
        cars = np.stack([resize_mask(mask) for mask in package["car"]])
    wheel = load_module("wheel_landmarks", WHEEL).rim_poses()
    parts = load_module("coastal_body_parts", PARTS)
    grid = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    keys = ("guide", "matte", "guard_front", "guard_road", "guard_mirror", "guard_wheels",
            "guard_outside", "added_silhouette", "source_roof_y", "target_roof_y")
    arrays, table = {key: [] for key in keys}, []
    for i, (frame, car, wheel_pose) in enumerate(zip(source_rgb, cars, wheel, strict=True)):
        box = np.array(component_box(car))
        values = project_frame(frame, car, box, wheel_pose, i, gain, parts, grid)
        for key in keys:
            arrays[key].append(values[key])
        table.append({
            "frame": i, "car_box": box.tolist(),
            "added_silhouette_px": int(np.count_nonzero(values["added_silhouette"])),
            "roof_shift_px": values["roof_shift"], "projected_wheelbase_px": values["projected_wheelbase"],
        })
    arrays = {key: np.stack(rows) for key, rows in arrays.items()}
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "controls.npz"
    np.savez_compressed(artifact, **arrays)
    evidence_sheet(output / "same-time-guide.jpg", source_rgb, arrays, table)
    facts = {
        "source_sha256": MASTER_SHA256, "sized_source_sha256": digest(source),
        "sized_source_kind": "exact fixed Hypit prepare_master input",
        "source_structure_sha256": digest(structure),
        "controls_sha256": digest(artifact),
        "frames": FRAMES, "width": WIDTH, "height": HEIGHT, "fps": FPS,
        "guide_kind": "texture/alpha reprojection for a longer upper rear cabin",
        "scope": "same-wheelbase structural control; final VAE output and new production geometry are separate",
        "growth_gain_wheelbase": gain,
        "guard_fields": "guard_front, guard_road, guard_mirror, guard_wheels, guard_outside",
        "fields": {
            "guide": "uint8 RGB normalized to the exact sized master outside matte support",
            "matte": "float32 local edit weight on the sized master grid",
            "added_silhouette": "new strongly covered pixels outside the tracked original car",
            "source_roof_y": "first tracked source car pixel, per frame and upper-cabin column",
            "target_roof_y": "first union of source car and added silhouette, on the same columns",
            "unsupported_profile_value": -1,
        },
        "appearance_limit": "source-only reprojection can leave a crease or double edge joining the rear glass and rear pillar",
        "rows": table,
    }
    (output / "control.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--original", type=Path, default=Path(".runtime/fresh100/sources/master.mp4"))
    cli.add_argument("--structure", type=Path, default=Path(".runtime/fresh100/structure/structure-masks.npz"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--gain", type=float, default=.22)
    args = cli.parse_args()
    if not 0 < args.gain <= .42:
        cli.error("Cabin growth gain must be positive and below the source projection bound")
    run(args.source, args.original, args.structure, args.out, args.gain)
