"""Replace the small hood emblem with a matched local native H3 latent edit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "replacement-wheel"))
from run import MASTER_SHA256 as SOURCE_SHA, deliver, digest, dump, high, native_part, part_picture, prepare_master

CENTER = np.array((high.W / 2., high.H / 2.))
SCALE = 7.5


def raster_crest(frame, pose):
    if not pose["visible"] or pose["blend"] == 0.:
        return frame, np.zeros(frame.shape[:2], np.float32)
    rx, ry = np.asarray(pose["axes"], dtype=np.float32) * SCALE
    yy, xx = np.mgrid[:high.H, :high.W].astype(np.float32)
    u = (xx - CENTER[0]) / rx
    v = (yy - CENTER[1]) / ry
    # Replace an inlaid metal plate. The hood reflection still determines
    # exposure, and a reduced chroma tint keeps the metal edge visible.
    distance = np.abs(u) ** 1.55 + (np.abs(v) * np.clip(1 + .10 * v, .75, 1.25)) ** 1.55
    edge = np.clip((1.08 - distance) / .14, 0., 1.)
    face = np.clip((.73 - distance) / .16, 0., 1.)
    ribbon = np.exp(-((v + .41 + .20 * u) / .27) ** 2)
    hood_sample = frame[148:235, 236:342].astype(np.float32)
    brightness = float(np.clip(np.median(hood_sample) / 151., .67, 1.25))
    metal = np.array((126, 144, 151), np.float32) + ribbon[..., None] * (53., 52., 48.)
    tile = np.array((20, 82, 89), np.float32) + ribbon[..., None] * (42., 48., 49.)
    mark = (np.abs(v + .17 - .64 * np.abs(u)) < .20) & (np.abs(u) < .58)
    tile = np.where(mark[..., None], tile + (86., 112., 105.), tile)
    rgb = brightness * (metal + face[..., None] * (tile - metal))
    matte = (edge * float(pose["blend"])).astype(np.float32)
    return np.rint((frame + matte[..., None]*(rgb-frame)).clip(0, 255)).astype(np.uint8), matte


def register(whole, positions):
    crops, guides, mattes, affines = [], [], [], []
    for frame, pose in zip(whole, positions, strict=True):
        offset = CENTER - SCALE * np.asarray(pose["center"])
        transform = np.array(((SCALE, 0., offset[0]), (0., SCALE, offset[1])))
        image = cv2.warpAffine(frame, transform, (high.W, high.H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT_101)
        guide, matte = raster_crest(image, pose)
        crops.append(image)
        guides.append(guide)
        mattes.append(matte)
        affines.append(transform)
    return np.stack(crops), np.stack(guides), np.stack(mattes), affines


def place(plate, original_crops, reconstructed, mattes, affines):
    result = np.empty_like(plate)
    masks = []
    for i, (frame, source, target, editable, transform) in enumerate(zip(
            plate, original_crops, reconstructed, mattes, affines, strict=True)):
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        residual = cv2.GaussianBlur(target.astype(np.float32) - source, (0, 0), sigmaX=.30*SCALE)
        alpha = cv2.warpAffine(editable, transform, (high.W, high.H), flags=flags)
        change = cv2.warpAffine(residual, transform, (high.W, high.H), flags=flags)
        result[i] = np.rint((frame + np.where(alpha[..., None] > 0, change, 0)).clip(0, 255)).astype(np.uint8)
        masks.append(alpha)
    full = np.stack(masks)
    if not np.array_equal(result[full == 0], plate[full == 0]):
        raise ValueError("The mounted emblem affected pixels outside its matched source footprint.")
    return result, full


def montage(original, result, positions, path):
    canvas = Image.new("RGB", (1230, 640), "#eef4f7")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    small, title = ImageFont.truetype(font_path, 20), ImageFont.truetype(font_path, 26)
    draw.text((18, 12), "同一母版的车标局部验证", fill="#163449", font=title)
    for col, caption in enumerate(("母版", "Hypit 实际替换")):
        draw.text((110+552*col, 54), caption, fill="#163449", font=small)
    for row, frame in enumerate((72, 102, 134)):
        cy = 94 + 178 * row
        draw.text((14, cy+10), f"{frame/24:.2f} 秒", fill="#163449", font=small)
        x, y = positions[frame]["center"]
        for col, sequence in enumerate((original, result)):
            im = Image.fromarray(sequence[frame])
            xx = 110 + 552 * col
            canvas.paste(im.resize((196, 131), Image.Resampling.LANCZOS), (xx, cy))
            crop = im.crop((round(x-24), round(y-16), round(x+24), round(y+16)))
            canvas.paste(crop.resize((222, 148), Image.Resampling.LANCZOS), (xx+208, cy))
    canvas.save(path, quality=94)


def run(work, geometry):
    cv2.setNumThreads(2)
    positions = json.loads(geometry.read_text())
    if (positions["source_sha256"] != SOURCE_SHA
            or (positions["width"], positions["height"], positions["fps"]) != (high.W, high.H, 24)
            or [p["frame"] for p in positions["frames"]] != list(range(high.N))):
        raise ValueError("The hood crest must align to the frozen 144-frame master.")
    frames = positions["frames"]
    whole = high.read(prepare_master(work)[0])
    crops, guides, mattes, affines = register(whole, frames)
    native = native_part(work, crops, {"emblem": guides}, mattes, strength=1.08)
    reconstructed = part_picture(crops, mattes, native["emblem-isolated"], guides, .70)
    picture, full = place(whole, crops, reconstructed, mattes, affines)
    target = work / "badge.mp4"
    high.output(target, picture, 0)
    dump(work / "candidates.json", {"badge": {"sha256": digest(target), "native_decode": "emblem-isolated",
                                                "highpass_guide_share": .70}})
    evidence = deliver(work, target, work / "delivery")
    master, edited = (high.read(work / "delivery" / f"{kind}.mp4") for kind in ("master", "replacement"))
    difference = np.abs(master.astype(np.float32) - edited).mean(axis=-1)
    expected = full > .10
    impact = [float(np.mean(difference[i][mask])) for i, mask in enumerate(expected) if mask.any()]
    locked = [float(np.mean(difference[i][~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)]))
              for i, mask in enumerate(expected)]
    if not impact:
        raise ValueError("There were no supported hood emblem pixels to evaluate.")
    proof = {
        "original_master_sha256": SOURCE_SHA, "geometry_sha256": digest(geometry),
        "native_crop_scale": SCALE, "emblem_style": "original unbranded teal inlay",
        "emblem_supported_frames": int(np.sum(expected.any(axis=(1, 2)))),
        "per_frame_supported_area_p10_p50_p90_px": [float(v) for v in np.percentile(expected.sum(axis=(1, 2))[expected.any(axis=(1, 2))], [10, 50, 90])],
        "inside_emblem_rgb_mae_median": float(np.median(impact)),
        "protected_pixels_rgb_mae_p95": float(np.percentile(locked, 95)),
        "protected_pixels_changed_before_encoding": 0, "hypit_audio_pcm_exact": evidence["audio"]["pcm_identical_to_source"],
        "actual_h3_and_hypit_receipts": {"native": digest(work / "native.json"), "delivery": digest(work / "delivery/delivery.json")},
        "text_to_video_calls": 0,
        "design_limit": "This is a project-owned emblem style; validation concerns same-shot placement and local visible contrast.",
    }
    dump(work / "badge-review.json", proof)
    montage(master, edited, frames, work / "same-time-badge.jpg")
    print(json.dumps(proof, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--geometry", type=Path, required=True)
    args = cli.parse_args()
    run(args.work.resolve(), args.geometry.resolve())
