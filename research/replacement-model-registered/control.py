"""Register the actual H3 reference rear cabin to supported frames of the silver master."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


RESEARCH = Path(__file__).resolve().parents[1]
ROOT = RESEARCH.parent
BODY_MODULE = RESEARCH / "replacement-body/control.py"
DONOR = RESEARCH / "h3-reference-stills/evidence/scene-only-shooting-brake/reference.png"
SIZED = ROOT / ".runtime/replacement-body/hypit/mother-7q_pkw8e/sized-master.mp4"
SIZED_SHA = "f73ae35b31a5aa4b7f05b34f11976231c9db8c95e434472ad3ee5b66dacf43a2"
STRUCTURE = ROOT / ".runtime/fresh100/structure/structure-masks.npz"
WIDTH, HEIGHT, FRAMES = 576, 384, 144
DONOR_SIZE = 384, 256
REAR = (33.5, 168.)
FRONT = (189., 185.5)
MIRROR = (124., 122.5)
DONOR_ANCHORS = np.array((REAR, FRONT, MIRROR), np.float32)
# Outer glass, roof and upper apron traced on the actual PNG at its native size.
# The polygon ends inside the donor's side panel, below the edit feather.
DONOR_CONTOUR = np.array(((9, 125), (19, 120), (30, 113), (43, 106), (55, 101),
                          (72, 97), (90, 94), (109, 92), (122, 92), (143, 93),
                          (159, 95), (169, 103), (174, 152), (20, 151), (10, 142)), np.float32)
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def eased(value):
    varying = np.clip(value, 0., 1.)
    return varying*varying*(3.-2.*varying)


def alpha_mask():
    width, height = DONOR_SIZE
    hires = np.zeros((height*4, width*4), dtype=np.uint8)
    cv2.fillPoly(hires, [np.rint(4 * DONOR_CONTOUR).astype(np.int32)], 255)
    alpha = cv2.resize(hires, DONOR_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    return cv2.GaussianBlur(alpha, (0, 0), .56)


def target_anchors(box, wheel, parts, frame):
    x0, y0, x1, y1 = box
    mx, my, _, _, _ = parts.component(parts.ANCHORS, 5, frame)
    return np.array((wheel["rear"]["center"], wheel["front"]["center"],
                     (x0+mx*(x1-x0), y0+my*(y1-y0))), np.float32)


def visibility(anchors, wheel, box, match):
    rear, front = anchors[:2]
    delta = front - rear
    projected = float(np.linalg.norm(delta))
    ratio = delta[0] / (box[2]-box[0])
    reference_ratio, reference_slope = match
    slope = delta[1]/max(delta[0], 1.)
    rear_ratio = wheel["rear"]["axes"][0] / wheel["rear"]["axes"][1]
    ready = projected >= 195. and abs(slope-reference_slope) <= .035 and rear_ratio >= .59
    confidence = float(eased((ratio-(reference_ratio-.035))/.028)) if ready else 0.
    return confidence, float(ratio), float(slope)


def background_for_cut(source, extent, rows):
    # Estimate the handful of revealed columns from clean pixels immediately to
    # the left of the original roof. This receives a hard spatial bound below.
    colored = source.astype(np.float32)
    for y in np.flatnonzero(rows):
        left = max(0, int(extent[y])-18)
        right = max(left+1, int(extent[y])-4)
        row = np.median(source[y, left:right], axis=0)
        colored[y, :] = row
    return colored


def compose(body, source, car, box, wheel, parts, frame, donor, alpha, grid, match):
    xx, yy = grid
    x0, y0, x1, y1 = box
    width, height = x1-x0, y1-y0
    anchors = target_anchors(box, wheel, parts, frame)
    confidence, ratio, slope = visibility(anchors, wheel, box, match)
    # Use the determinant to reject an unexpected folded or outsized match.
    affine = cv2.getAffineTransform(DONOR_ANCHORS, anchors)
    determinant = float(np.linalg.det(affine[:, :2]))
    confidence *= float(eased((frame-82)/13.))
    if not 1.15 <= determinant <= 3.3:
        confidence = 0.
    old = car.astype(bool)
    front, road, mirror, wheels = body.tracked_guard(frame, box, wheel, parts, xx, yy)
    # Driver, side mirror and front glass play continuously in the mother.
    lock_x = anchors[2, 0] + .030*width
    driver = xx >= lock_x
    lower = y0 + .366*height + .045*(xx-anchors[2, 0])
    guard_road = road | (yy >= lower)
    lock = front | guard_road | mirror | wheels | driver
    soft = np.zeros((HEIGHT, WIDTH), np.float32)
    added = np.zeros((HEIGHT, WIDTH), bool)
    removed = np.zeros((HEIGHT, WIDTH), bool)
    original = source.astype(np.float32)
    guide = source.copy()
    if confidence > 0.:
        covered = cv2.warpAffine(alpha, affine, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        pixels = cv2.warpAffine(donor*alpha[..., None], affine, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        rgb = np.divide(pixels, np.maximum(covered[..., None], .001), out=original.copy(),
                        where=covered[..., None] > .001)
        rear_limit = x0 + .065*width
        envelope = eased((xx-rear_limit)/max(.034*width, 6.))
        envelope *= eased((lock_x-xx)/max(.045*width, 10.))
        envelope *= eased((lower-yy)/max(.085*height, 7.))
        envelope *= eased(cv2.distanceTransform((~mirror).astype(np.uint8), cv2.DIST_L2, 5)/6.)
        # A trace can reveal a narrow sliver of source background. Reconstruct
        # only the original upper edge and retain the same frame's actual sky.
        _, old_left = body.source_roof(car, np.array(box))
        old_y = old.argmax(axis=0)[None, :]
        edge_band = old.any(axis=0)[None, :] & (yy >= old_y-2) & (yy < old_y+9.)
        edge_band &= xx < anchors[2, 0]-.045*width
        erase = edge_band & (covered < .91) & ~lock & (envelope >= .65) & (yy < y0 + height*.22)
        base = original.copy()
        if erase.any():
            clean = background_for_cut(source, old_left, erase.any(axis=1))
            taper = eased((old_y+9.-yy)/4.)
            base[erase] = original[erase] + (clean[erase]-original[erase])*taper[erase, None]
        prepared = base + (rgb-base)*covered[..., None]
        application = envelope*confidence
        application[lock] = 0.
        soft = np.clip(np.maximum(covered, erase.astype(np.float32))*application, 0., 1.)
        soft[lock] = 0.
        guide = np.rint(np.clip(original + (prepared-original)*application[..., None], 0, 255)).astype(np.uint8)
        added = (covered > .63) & ~old & (soft > .45)
        removed = old & erase & (covered < .20) & (soft > .45)
    matte = np.where(soft > .008, np.minimum(soft*2.4, 1.), 0.).astype(np.float32)
    guide[matte == 0] = source[matte == 0]
    changed = np.any(guide != source, axis=2)
    if np.any(changed & (lock | (matte == 0))) or np.any((added | removed) & lock):
        raise AssertionError("A protected mother pixel was modified")
    projected_car = (old & ~removed) | added
    columns = (matte > .15).any(axis=0)
    source_y = np.where(columns & old.any(axis=0), old.argmax(axis=0), -1).astype(np.int16)
    target_y = np.where(columns & projected_car.any(axis=0), projected_car.argmax(axis=0), -1).astype(np.int16)
    return {"guide": guide, "matte": matte, "guard_front": front, "guard_road": guard_road,
            "guard_mirror": mirror, "guard_wheels": wheels, "guard_driver": driver,
            "guard_outside": matte == 0, "added_silhouette": added, "removed_silhouette": removed,
            "source_roof_y": source_y, "target_roof_y": target_y}, {
        "frame": frame, "contribution": round(confidence, 5), "wheelbase_width_ratio": round(ratio, 5),
        "axle_image_slope": round(slope, 5), "affine_determinant": round(determinant, 5),
        "registered_anchors": anchors.round(3).tolist(), "changed_pixels": int(changed.sum()),
        "visible_added_pixels": int(added.sum()), "removed_pixels": int(removed.sum()),
        "car_box": list(box),
    }


def draw_evidence(path, frames, guides, table, donor):
    font = ImageFont.truetype(FONT, 24) if FONT.is_file() else ImageFont.load_default()
    tiny = ImageFont.truetype(FONT, 19) if FONT.is_file() else ImageFont.load_default()
    canvas = Image.new("RGB", (1116, 1415), "#132736")
    d = ImageDraw.Draw(canvas)
    d.text((18, 15), "H3 车型参考配准 · 同一母版结构引导", fill="white", font=font)
    ref = Image.fromarray(donor.astype(np.uint8)).resize((336, 224), Image.Resampling.BICUBIC)
    canvas.paste(ref, (18, 60))
    d.text((376, 76), "真实原 H3 参考图在左侧", fill="white", font=font)
    d.text((376, 125), "后侧窗和车顶随母版轮轴、后视镜锚点对齐。", fill="#c4d6df", font=tiny)
    d.text((376, 164), "驾驶员、车头、轮毂和道路保留母版像素。", fill="#c4d6df", font=tiny)
    d.text((376, 203), "较早的不同视角缺少可信参考，保持母版。", fill="#c4d6df", font=tiny)
    for row, i in enumerate((60, 91, 110, 134)):
        x0, y0, x1, y1 = table[i]["car_box"]
        b = max(x0-25, 0), max(y0-32, 0), min(x1+25, WIDTH), min(y1+16, HEIGHT)
        for col, img in enumerate((frames[i], guides[i])):
            x, y = 18+550*col, 312+270*row
            role = "母版" if col == 0 else "配准引导"
            d.text((x, y), f"{i/24:.2f} 秒 · {role}", fill="white", font=font)
            crop = Image.fromarray(img).crop(b)
            crop.thumbnail((530, 226), Image.Resampling.BICUBIC)
            canvas.paste(crop, (x, y+36))
    canvas.save(path, quality=94, subsampling=0)


def run(source, output):
    body = module("mother_body", BODY_MODULE)
    if body.digest(source) != SIZED_SHA:
        raise ValueError("Use the exact frozen Hypit sizing basis")
    receipt = json.loads(DONOR.with_name("receipt.json").read_text())
    structure = json.loads(body.MARKS.read_text())
    if (body.digest(STRUCTURE) != structure["mask_sha256"] or body.digest(DONOR) != receipt["reference_png_sha256"]
            or receipt["master_sha256"] != body.MASTER_SHA256):
        raise ValueError("Reference or source-mask evidence differs from the frozen actual artifacts")
    source_frames = body.read_source(source)
    donor = np.asarray(Image.open(DONOR).convert("RGB"), dtype=np.float32)
    mask = alpha_mask()
    with np.load(STRUCTURE, allow_pickle=False) as data:
        cars = np.stack([body.resize_mask(matte) for matte in data["car"]])
    wheels = body.load_module("tracked_wheels", body.WHEEL).rim_poses()
    parts = body.load_module("tracked_parts", body.PARTS)
    bounds = [body.component_box(car) for car in cars]
    rear, front, _ = target_anchors(bounds[134], wheels[134], parts, 134)
    anchor_width = bounds[134][2]-bounds[134][0]
    matching = (float((front[0]-rear[0])/anchor_width), float((front[1]-rear[1])/(front[0]-rear[0])))
    grid = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    per_frame = [compose(body, source_frames[i], cars[i], bounds[i], wheels[i], parts, i, donor, mask, grid,
                         matching) for i in range(FRAMES)]
    frames, table = zip(*per_frame, strict=True)
    arrays = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    output.mkdir(exist_ok=True, parents=True)
    artifact = output/"controls.npz"
    np.savez_compressed(artifact, **arrays)
    draw_evidence(output/"same-time-guide.jpg", source_frames, arrays["guide"], table, donor)
    Image.fromarray(np.rint(255*mask).astype(np.uint8)).save(output/"donor-cabin-alpha.png")
    rows = {"source_span": [0,143], "source_sha256": body.MASTER_SHA256, "sized_source_sha256": SIZED_SHA,
            "structure_sha256": structure["mask_sha256"], "donor_sha256": receipt["reference_png_sha256"],
            "native_reference_prompt_id": receipt["prompt_id"], "controls_sha256": body.digest(artifact),
            "guide_kind": "wheel/mirror-registered reproduction of actual H3 rear cabin RGB; guide before latent work",
            "candidate_frames": [r["frame"] for r in table if r["changed_pixels"] > 0],
            "strongly_edited_frames": [r["frame"] for r in table if r["contribution"] >= .85],
            "raw_donor_anchors_rear_front_mirror": DONOR_ANCHORS.tolist(),
            "guard_fields": [k for k in arrays if k.startswith("guard_")],
            "geometry_limit": "Single reference supports the rear cabin and rear side glass at comparable late angles only. Driver, wheels, contact, hood and camera remain the mother.",
            "rows": table}
    (output/"control.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=SIZED)
    cli.add_argument("--out", required=True, type=Path)
    flags = cli.parse_args()
    run(flags.source, flags.out)
