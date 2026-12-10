"""Expand the camera-shot paint matte and preserve source detail in original-H3 chroma transport."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CASE = runpy.run_path(str(HERE / "run.py"))
ROOT = CASE["ROOT"]
PREVIOUS = CASE["WORK"]
WORK = ROOT / ".runtime/dual-intake-retake"
EXTERNAL = WORK / "external"
FOREST = CASE["forest"]
PAINT = CASE["paint"]
ANCHORS = HERE / "external-front-anchors.json"
LUMA = FOREST.LUMA
DELIVERY = CASE["delivery"]
PAINT_ARCHIVE = ROOT / ".runtime/paint-grid/shared-v3"
ARCHIVED_MASTER = ROOT / "automotive-ad-offline-demo/media/paint/master.mp4"
ARCHIVED_RUBY = ARCHIVED_MASTER.with_name("variant-001.mp4")


def tracked_badges(source, landmarks):
    tracked = []
    for frame, (x, y) in zip(source, landmarks, strict=True):
        x, y = round(x), round(y)
        patch = frame[y - 5:y + 6, x - 12:x + 13].astype(np.float32)
        warm = patch[..., 0] - .5 * (patch[..., 1] + patch[..., 2])
        warm = cv2.GaussianBlur(warm, (3, 3), .7)
        dy, dx = np.unravel_index(warm.argmax(), warm.shape)
        tracked.append((x + dx - 12, y + dy - 5) if warm[dy, dx] >= 4 else (x, y))
    return np.asarray(tracked)


def masks(source=None):
    marks = PAINT.load(ANCHORS)["anchors"]
    times = list(map(int, marks))
    guides = np.asarray(list(marks.values()), dtype=np.float32)
    marks = np.stack([np.interp(np.arange(144), times, col) for col in guides.T], axis=1)
    if source is not None:
        marks[:, -2:] = tracked_badges(source, marks[:, -2:])
    support = np.zeros((144, 256, 384), dtype=np.float32)
    protected = np.zeros_like(support, dtype=bool)
    for i, (left, right, top, bottom, lx, ly, rx, ry, bx, by) in enumerate(marks):
        width, depth = right - left, bottom - top
        inside = np.zeros((256, 384), dtype=np.uint8)
        # The hood and the painted bridge around the lamps end at the dark intake.
        facets = np.array([
            [.02, .52], [.06, .29], [.20, .15], [.38, .19], [.65, .19],
            [.80, .14], [.94, .26], [.98, .52], [.98, .98], [.95, 1.10],
            [.87, 1.04], [.76, 1.02], [.65, 1.02], [.50, 1.04],
            [.34, 1.04], [.23, 1.00], [.12, 1.03], [.04, 1.15], [.02, 1.0],
        ], dtype=np.float32)
        vertices = np.rint(facets * (width, depth) + (left, top)).astype(np.int32)
        cv2.fillPoly(inside, [vertices], 1)
        safety = np.zeros_like(inside)
        for cx, cy, angle in ((lx, ly, 22), (rx, ry, -24)):
            cv2.ellipse(safety, (round(cx), round(cy)), (12, 7), angle, 0, 360, 1, -1)
        cv2.ellipse(safety, (round(bx), round(by)), (3, 2), 0, 0, 360, 1, -1)
        outside = cv2.dilate(inside, np.ones((11, 11), np.uint8)) > inside
        protected[i] = (safety != 0) | outside
        inside[safety != 0] = 0
        support[i] = FOREST.smooth(cv2.distanceTransform(inside, cv2.DIST_L2, 5), .65, 2.7)
    return support, protected


def material_reference(source, alpha):
    # In linear light, derive paint illumination from this shot. Keep local
    # highlight detail and carry warmer body color down to the shaded portion.
    exposure = np.array([1.0, .056, .095], dtype=np.float32)
    lut = np.arange(256, dtype=np.float32) / 255.
    lut = np.where(lut <= .04045, lut / 12.92, ((lut + .055) / 1.055) ** 2.4)
    result = np.empty_like(source)
    for i, (frame, matte) in enumerate(zip(source, alpha, strict=True)):
        linear = lut[frame]
        luma = linear @ LUMA
        weights = cv2.GaussianBlur(matte, (0, 0), 2.2)
        avg = np.divide(cv2.GaussianBlur(luma * matte, (0, 0), 2.2), weights,
                        out=luma.copy(), where=weights > .04)
        spec = np.clip((luma - avg - .006) / (.014 + .37 * avg), 0, 1)
        spec = .075 + .35 * spec + .16 * FOREST.smooth(luma, .10, .45)
        shade = np.power(luma, .83) * 2.35
        target = shade[..., None] * exposure * (1. - spec[..., None]) + linear * spec[..., None]
        srgb = np.where(target <= .0031308, target * 12.92,
                        1.055 * np.maximum(target, 0.) ** (1 / 2.4) - .055)
        result[i] = np.rint(np.clip(frame + matte[..., None] * (255. * srgb - frame), 0, 255))
    return result


def prepare():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    for path in ("source.mp4", "neutral.mp4"):
        shutil.copy2(PREVIOUS / "external" / path, EXTERNAL / path)
    for folder in ("neutral-encode", "neutral-decode"):
        shutil.copytree(PREVIOUS / "external" / folder, EXTERNAL / folder, dirs_exist_ok=True)
    source = FOREST.read(EXTERNAL / "source.mp4")
    alpha, guard = masks()
    guide = material_reference(source, alpha)
    if not np.array_equal(source[alpha == 0], guide[alpha == 0]):
        raise ValueError("The reference altered locked source pixels.")
    np.savez_compressed(EXTERNAL / "mask.npz", alpha=alpha, guard=guard)
    np.save(EXTERNAL / "guide.npy", guide)
    FOREST.cropped_input(EXTERNAL / "guide.mp4", guide)
    preview((source, guide), ("SOURCE", "MATERIAL REFERENCE"), WORK / "reference-preview.jpg")


def chroma(image):
    return image - (image @ LUMA)[..., None]


def transport(source, guide, alpha, delta):
    output = np.empty_like(source)
    control = np.empty_like(source)
    latent_portion = []
    for i, (frame, target, matte, native) in enumerate(zip(source, guide, alpha, delta, strict=True)):
        base = frame.astype(np.float32)
        reference = target.astype(np.float32)
        correction = reference - base
        reference_color = chroma(correction)
        model_color = chroma(cv2.resize(native, (384, 256), interpolation=cv2.INTER_CUBIC))
        # Keep the actual VAE's color direction and deviations, with a cap
        # against shifted carrier luma or blue attenuation from the VAE.
        wanted = np.sqrt(np.sum(reference_color ** 2, axis=-1))
        projection = (model_color * reference_color).sum(axis=-1)
        fit = np.clip(projection / np.maximum(wanted ** 2, 1.), 0., 2.)
        region = (matte > .7) & (wanted > 12.)
        ratio = np.median(fit[region]) if region.any() else .5
        gain = np.clip(.75 / max(ratio, .35), .75, 1.6)
        model_color *= gain * matte[..., None]
        luma_change = correction @ LUMA
        native_color = .55 * model_color
        residual = .66 * reference_color
        chromatic = native_color + residual
        maximum = 1.24 * wanted + 2.
        magnitude = np.linalg.norm(chromatic, axis=-1)
        chromatic *= np.minimum(1., maximum / np.maximum(magnitude, 1.))[..., None]
        output[i] = np.rint(np.clip(base + luma_change[..., None] + chromatic, 0, 255))
        control[i] = np.rint(np.clip(base + luma_change[..., None] + residual, 0, 255))
        latent_portion.append(float(np.mean(np.linalg.norm(native_color[region], axis=-1))) if region.any() else 0.)
    if not np.array_equal(source[alpha == 0], output[alpha == 0]):
        raise ValueError("The decoded color escaped the approved mask.")
    return output, control, latent_portion


def native():
    base_track = EXTERNAL / "neutral-encode/code.latent"
    guide_track, _ = CASE["job"](EXTERNAL, "guide-encode", "encode", EXTERNAL / "guide.mp4")
    FOREST.OUT = EXTERNAL
    with np.load(EXTERNAL / "mask.npz", allow_pickle=False) as archive:
        scope = FOREST.cut(archive["alpha"], pad=True)
    edited, projection = FOREST.fit_code(base_track, guide_track, scope)
    PAINT.save(EXTERNAL / "rank3.json", projection)
    CASE["job"](EXTERNAL, "edited-decode", "decode", edited)


def perceptual(source, edited, alpha, guard):
    """Measure visible red shift and high-pass luma on the same reviewed matte."""
    red, luma, protected, changed, total = [], [], [], [], []
    red_axis = np.array([1., -.5, -.5], dtype=np.float32)
    for a, b, matte, locked in zip(source, edited, alpha, guard, strict=True):
        a, b = a.astype(np.float32), b.astype(np.float32)
        mask = matte >= .85
        red_delta = (b - a)[mask] @ red_axis
        red.append(float(np.median(red_delta)))
        total.append(np.count_nonzero(mask))
        changed.append(np.count_nonzero(red_delta >= 20.) / max(1, total[-1]))
        protected.append(float(np.abs(b - a)[locked].mean()))
        y, z = a @ LUMA, b @ LUMA
        yd, zd = y - cv2.GaussianBlur(y, (0, 0), 1.25), z - cv2.GaussianBlur(z, (0, 0), 1.25)
        luma.append(float(np.corrcoef(yd[mask], zd[mask])[0, 1]))
    return {
        "pixels_in_reviewed_area_p50": int(np.median(total)),
        "red_shift_rgb_codes_p50": round(float(np.median(red)), 4),
        "red_shift_rgb_codes_p10": round(float(np.percentile(red, 10)), 4),
        "paint_area_with_red_shift_at_least_20_p50": round(float(np.median(changed)), 5),
        "frames_with_red_shift_at_least_20_in_median_paint": sum(value >= 20 for value in red),
        "protected_rgb_mae_p95": round(float(np.percentile(protected, 95)), 5),
        "luma_texture_r_p50": round(float(np.median(luma)), 5),
    }


def read_archived(path):
    raw = CASE["call"](CASE["FFMPEG"], "-v", "error", "-i", path, "-an", "-vf", "scale=384:256",
                        "-frames:v", 144, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    return np.frombuffer(raw, np.uint8).reshape(144, 256, 384, 3)


def generated_archive():
    receipt = PAINT.load(PAINT_ARCHIVE / "delivery/delivery.json")
    variant = next(row for row in receipt["variants"] if row["id"] == "variant-001")
    for clip, row in ((ARCHIVED_MASTER, receipt["master"]), (ARCHIVED_RUBY, variant)):
        FOREST.demand_hash(clip, row["file_sha256"])
        DELIVERY.picture_frames(CASE["FFMPEG"], clip, CASE["FPS"], CASE["FRAMES"])
    baseline = PREVIOUS / "generated/baseline.mp4"
    if receipt["original_master_sha256"] != FOREST.digest(CASE["MASTER"]["generated"]):
        raise ValueError("Archived ruby output uses a different original master")
    if len({DELIVERY.pcm(CASE["FFMPEG"], clip) for clip in (baseline, ARCHIVED_MASTER, ARCHIVED_RUBY)}) != 1:
        raise ValueError("Archived ruby clip uses a different audio timeline")
    with np.load(ROOT / ".runtime/fresh100/paint-retake/edge-masks.npz", allow_pickle=False) as fields:
        paintable = fields["paint"].astype(np.float32) / 255.
        guard = fields["guard"] >= 224
    a = FOREST.read(baseline)
    first = FOREST.read(PREVIOUS / "generated/latent.mp4")
    selected = read_archived(ARCHIVED_RUBY)
    report = {
        "mode": "archived Ruby 001 from the same frozen H3 source and audio clock",
        "source_sha256": receipt["original_master_sha256"],
        "published_archive_path": str(ARCHIVED_RUBY.relative_to(ROOT)),
        "native_video_spec": receipt["video"],
        "hypit_original": receipt["master"],
        "hypit_ruby": variant,
        "projection": PAINT.load(PAINT_ARCHIVE / "projection.json"),
        "analysis": {"before": perceptual(a, first, paintable, guard),
                     "ruby001": perceptual(a, selected, paintable, guard)},
    }
    return a, first, selected, report


def finish():
    original = FOREST.read(EXTERNAL / "source.mp4")
    # The encoded guidance and rank fit keep their frozen matte. The delivery
    # matte additionally snaps the small badge exclusion to the photographed emblem.
    alpha, guard = masks(original)
    guide = material_reference(original, alpha)
    base = FOREST.from_cpu(EXTERNAL / "neutral-decode/hero.mp4").astype(np.float32)
    edited = FOREST.from_cpu(EXTERNAL / "edited-decode/hero.mp4").astype(np.float32)
    output, disabled, contribution = transport(original, guide, alpha, edited - base)
    receipt, path = CASE["deliver"](EXTERNAL, "latent-retake", output)
    source = FOREST.read(PREVIOUS / "external/baseline.mp4")
    first = FOREST.read(PREVIOUS / "external/latent.mp4")
    final = FOREST.read(path)
    prior_pcm = PAINT.load(PREVIOUS / "external/result.json")["delivery"]["baseline"]["decoded_pcm_sha256"]
    metrics = {"before": perceptual(source, first, alpha, guard),
               "retake": perceptual(source, final, alpha, guard),
               "retake_no_native_delta": perceptual(original, disabled, alpha, guard)}
    if receipt["decoded_frames"] != 144 or receipt["decoded_pcm_sha256"] != prior_pcm:
        raise ValueError("External retake failed clock or original normalized audio verification")
    if metrics["retake"]["frames_with_red_shift_at_least_20_in_median_paint"] < 140:
        raise ValueError("Retake did not visibly change the painted area across the shot")
    if metrics["retake"]["luma_texture_r_p50"] < .84:
        raise ValueError("Retake lost original high-pass luma texture")
    if metrics["retake"]["protected_rgb_mae_p95"] > 2.7:
        raise ValueError("Retake changed the protected neighborhood")
    a, old, ruby, proof = generated_archive()
    PAINT.save(WORK / "retake-results.json", {
        "generated": proof,
        "external": {
            "source_asset": "https://www.pexels.com/video/sports-car-on-the-road-7727415/",
            "normalization": PAINT.load(PREVIOUS / "external/result.json")["normalized_source_sha256"],
            "annotation_sha256": FOREST.digest(ANCHORS),
            "scope": "expanded front hood and fenders above black intake; glass, optics and badge locked",
            "badge_alignment": "source hue centroids near marked anchors at local finishing",
            "old_hood_scope_pixels_p50": int(np.median(
                (np.load(PREVIOUS / "external/mask.npz", allow_pickle=False)["alpha"] >= .85).sum(axis=(1, 2)))),
            "projection": PAINT.load(EXTERNAL / "rank3.json"),
            "scene_h3_calls": 0, "new_text_tokens": 0,
            "source_vae_operations_reused": {key: PAINT.load(EXTERNAL / key / "receipt.json")
                                             for key in ("neutral-encode", "neutral-decode")},
            "new_vae_jobs": {key: PAINT.load(EXTERNAL / key / "receipt.json")
                             for key in ("guide-encode", "edited-decode")},
            "hypit": receipt,
            "pixels_outside_mask_changed_preencode": 0,
            "decoded_chroma_contribution_norm_p50": round(float(np.median(contribution)), 4),
            "analysis": metrics,
        },
    })
    preview((a, old, ruby), ("SOURCE", "FIRST PASS", "RUBY 001"), WORK / "generated-retake.jpg")
    preview((source, first, final), ("SOURCE", "FIRST PASS", "H3 VAE + HYPIT"), WORK / "external-retake.jpg")
    for name, images in (("generated", (a, old, ruby)), ("external", (source, first, final))):
        detail(images, WORK / f"{name}-detail.jpg", name)


def detail(pictures, target, case):
    stamps = (12, 72, 112, 141)
    tile = (384, 179)
    canvas = Image.new("RGB", (tile[0] * 3, len(stamps) * 205), "#15232f")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for y, frame in enumerate(stamps):
        x0, y0, x1, y1 = (105, 74, 280, 158) if case == "external" else (
            (75, 91, 238, 165) if frame == 12 else (38, 85, 325, 220))
        for x, (name, sequence) in enumerate(zip(("SOURCE", "FIRST PASS", "SELECTED"),
                                                   pictures, strict=True)):
            draw.text((x * tile[0] + 7, y * 205 + 4), f"{name}  {frame / 24:.2f} s",
                      fill="white", font=font)
            zoom = Image.fromarray(sequence[frame]).crop((x0, y0, x1, y1)).resize(tile,
                                                                                  Image.Resampling.LANCZOS)
            canvas.paste(zoom, (x * tile[0], y * 205 + 24))
    canvas.save(target, quality=94)


def preview(pictures, names, target):
    stamps = (0, 36, 72, 96, 112, 141)
    canvas = Image.new("RGB", (384 * len(pictures), len(stamps) * 280), "#15232f")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for y, frame in enumerate(stamps):
        for x, (name, sequence) in enumerate(zip(names, pictures, strict=True)):
            label = f"{name}   {frame / 24:.2f} s"
            draw.text((x * 384 + 7, y * 280 + 4), label, fill="white", font=font)
            canvas.paste(Image.fromarray(sequence[frame]), (x * 384, y * 280 + 24))
    canvas.save(target, quality=93)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "native", "finish"))
    step = parser.parse_args().step
    {"prepare": prepare, "native": native, "finish": finish}[step]()
