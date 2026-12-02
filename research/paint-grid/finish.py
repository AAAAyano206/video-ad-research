"""Regularize native paint residuals while preserving the original shot's optics."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

from render import (COAT_CALIBRATION, MASTER, MASTER_SHA256, PALETTE, REF, digest, dump,
                    grade, high, reconstruct, setup_source)
from quality import PROTOCOL, frame_boxes, read


def opponent(paint):
    rgb = np.asarray(PALETTE[paint][2], np.float32)
    direction = rgb - rgb.mean()
    magnitude = float(np.linalg.norm(direction))
    return direction / magnitude, magnitude


def temporal_coherence(component, alpha, door_track):
    # Estimate short changes in the material layer while the camera moves.
    # Only its chromatic residual is eligible for adjustment.
    sample = np.stack([np.asarray(Image.fromarray(frame[y0:y1, x0:x1]).resize((24, 12), Image.Resampling.BILINEAR))
                       for frame, (x0, y0, x1, y1) in zip(component, door_track, strict=True)])
    trace = np.median(sample, axis=(1, 2))
    smooth = cv2.GaussianBlur(trace[None, :], (7, 1), 1.27, borderType=cv2.BORDER_REFLECT_101)[0]
    adjustment = np.clip(.76 * (smooth - trace), -3.5, 3.5)
    return adjustment[:, None, None] * alpha


def apply_chromatic_shift(pixels, dose, chromatic):
    # Gamut protection scales only the chromatic addition. Perceived luma is
    # conserved even when one channel is already near black or white.
    delta = dose[..., None] * chromatic
    room = np.where(delta >= 0., np.maximum(249. - pixels, 0.), pixels)
    scale = np.minimum(1., np.min(room / np.maximum(np.abs(delta), 1e-6), axis=-1))
    return pixels + scale[..., None] * delta


def preserve_local_lighting(pixels, luma, alpha):
    recovered = pixels.copy()
    candidate = pixels @ REF.LUMA
    for frame, (grade, edited, weight) in enumerate(zip(luma, candidate, alpha, strict=True)):
        influence = cv2.GaussianBlur(weight, (0, 0), 8.5)
        kernel = (0, 0)
        grade_average = cv2.GaussianBlur(grade * weight, kernel, 8.5) / np.maximum(influence, .05)
        edit_average = cv2.GaussianBlur(edited * weight, kernel, 8.5) / np.maximum(influence, .05)
        grade_detail = grade - grade_average
        edit_detail = edited - edit_average
        # Restore local reflections and a bounded broad diffuse component
        # so a dark grade still carries the contour present in the plate.
        broad_fill = .16 * np.maximum(grade - 22., 0.)
        light_detail = weight * weight * (.77 * grade_detail - .20 * edit_detail + broad_fill)
        applied = np.maximum(light_detail, -pixels[frame].min(axis=-1))
        applied = np.minimum(applied, np.maximum(245. - pixels[frame].max(axis=-1), 0.))
        recovered[frame] += applied[..., None]
    return recovered


def finish(pictures, master, alpha, door_track, guard, red_field, paint, light, adaptive=False,
           local_lighting=False):
    calibration_pigment = adaptive and paint == "ruby"
    if calibration_pigment and not local_lighting:
        # This pigment was the calibrated source of the reflection field.
        # Reapplying the chroma corrector would destabilize its native color.
        return pictures
    pixels = pictures.astype(np.float32)
    spectral, strength = opponent(paint)
    _, ruby_strength = opponent("ruby")
    chromatic = spectral - spectral @ REF.LUMA
    plate = np.stack([grade(frame, light, protected) for frame, protected in zip(master, guard, strict=True)])
    grade_luma = plate @ REF.LUMA

    if strength >= 30 and not calibration_pigment:
        tinted = strength / ruby_strength
        intended = (red_field.clip(0, 80) * ((.87 if adaptive else .77) * tinted ** .72))
        current = (pixels - plate) @ spectral
        diffuse = 1. - .66 * REF.smoothstep(grade_luma, 148., 205.)
        deficiency = np.maximum(intended - current, 0.)
        dose = np.minimum((.69 if adaptive else .64) * deficiency, 22. if adaptive else 20.) * diffuse * alpha
        tinted_pixels = apply_chromatic_shift(pixels, dose, chromatic)
        missing = np.maximum(dose - (tinted_pixels - pixels) @ spectral, 0.)
        # Deep cool pigments may need a little luminance headroom to show
        # their chroma through the photographed shadow.
        fill = np.minimum(missing * (.42 if adaptive else .32), 5.4 if adaptive else 3.6) * alpha
        fill *= REF.smoothstep(tinted, .30, .55) * (1. - REF.smoothstep(tinted, .82, .97))
        pixels = apply_chromatic_shift(pixels + fill[..., None], dose, chromatic)
        component = (pixels - plate) @ spectral
        coherence = temporal_coherence(component, alpha, door_track)
        pixels = apply_chromatic_shift(pixels, 1.18 * coherence, chromatic)

    if local_lighting:
        pixels = preserve_local_lighting(pixels, grade_luma, alpha)
    # Give valid reflected shades a smooth toe, leaving the source's real
    # blacks (intakes, gaps and the road) outside the editable paint.
    luminance = pixels @ REF.LUMA
    limit = np.clip(2.5 + .22 * grade_luma, 0, 8.)
    lift = alpha * np.maximum(limit - luminance, 0.) * .87
    pixels += lift[..., None]
    if adaptive:
        # The bright end of the native edit can exhaust headroom on pale
        # paint. Roll off only its top shoulder within the tracked panel.
        peak = pixels.max(axis=-1)
        excess = np.maximum(peak - 226., 0.)
        rolled = 23. * (1. - np.exp(-excess / 23.))
        shoulder = np.maximum(excess - rolled, 0.) * alpha
        pixels *= (1. - (shoulder / np.maximum(peak, 1.)))[..., None]
    return np.rint(pixels.clip(0, 255)).astype(np.uint8)


def run(original, output, selected, workers, adaptive, local_lighting):
    started = time.monotonic()
    cv2.setNumThreads(2)
    source_manifest = original / "decoded/receipts.json"
    previous = json.loads(source_manifest.read_text())
    readme = {key: previous[key] for key in ("master_sha256", "original_h3_vae_native_shape",
              "weight_guard", "text_to_video_calls", "main_model_denoising_steps",
              "basis_receipt_sha256", "resident_processes_unchanged", "clearcoat_calibration_sha256")}
    calibration = COAT_CALIBRATION / "red.mp4"
    if (readme["master_sha256"] != MASTER_SHA256 or not readme["resident_processes_unchanged"]
            or readme["clearcoat_calibration_sha256"] != digest(calibration)
            or previous["material_recipe"] != "calibrated"):
        raise ValueError("The finish requires the verified shared H3 paint and clearcoat run")
    method_file = Path(__file__)
    source_methods = {entry["method_sha256"] for entry in previous["orders"]}
    if len(source_methods) != 1:
        raise ValueError("All edits must have the same upstream render recipe")
    identity = json.dumps({"optical_headroom": adaptive, "local_lighting": local_lighting}, sort_keys=True)
    method = hashlib.sha256((source_methods.pop() + digest(method_file) + identity).encode()).hexdigest()
    if output.exists() and output == original:
        raise ValueError("Keep the original patch and its finished export trace independently")
    output.mkdir(parents=True, exist_ok=True)
    decoded = output / "decoded"
    decoded.mkdir(exist_ok=True)
    for name in ("basis.json", "orders.json"):
        shutil.copyfile(original / name, output / name)
    basis_path = output / "basis.json"
    basis_snapshot = json.loads(basis_path.read_text())
    if basis_snapshot["master_sha256"] != MASTER_SHA256:
        raise ValueError("A different master was used to encode the basis")
    for name, record in basis_snapshot["encodes"].items():
        prepared = output / "basis" / name
        prepared.mkdir(parents=True, exist_ok=True)
        source_reference = original / "basis" / name / "reference.mp4"
        source_latent = original / "basis" / name / "code.latent"
        if digest(source_reference) != record["input_sha256"] or digest(source_latent) != record["output_sha256"]:
            raise ValueError("The same-shot encoder reference or actual latent changed")
        shutil.copyfile(source_reference, prepared / "reference.mp4")
    readme["upstream_basis_receipt_sha256"] = readme["basis_receipt_sha256"]
    readme["basis_receipt_sha256"] = digest(basis_path)

    master, alpha, _, _, _, guard = setup_source()
    protocol = read(PROTOCOL)
    door_track = np.rint(frame_boxes(protocol)["door"] * high.W / protocol["width"]).astype(int)
    anchor = high.read(calibration)
    red_direction, _ = opponent("ruby")
    red_field = (anchor.astype(np.float32) - master) @ red_direction
    neutral = original / "basis" / "neutral-decode" / "hero.mp4"
    if digest(neutral) != basis_snapshot["neutral_decode"]["output_sha256"]:
        raise ValueError("The matched native H3 decoder baseline changed")
    baseline = high.read(neutral).astype(np.float32)
    motion = high.ResizedFlow(REF.flow_maps(REF.read_rgb(MASTER)))
    entries = {row["id"]: row for row in previous["orders"]}
    active = selected or list(entries)
    if len(set(active)) != len(active) or not set(active) <= set(entries):
        raise ValueError("Some requested orders have no actual original H3 output")

    def compose(key):
        row = entries[key]
        picture = original / "decoded" / f"{key}.mp4"
        if digest(picture) != row["source_sha256"]:
            raise ValueError("The verified native residual reconstruction was altered")
        target = decoded / f"{key}.mp4"
        model_result = original / "model" / key / "hero.mp4"
        if digest(model_result) != row["vae_decode"]["output_sha256"]:
            raise ValueError("The actual original H3 decoder result changed")
        raw = reconstruct(model_result, baseline, master, alpha, motion, guard, row["light_id"])
        finished = finish(raw, master, alpha, door_track, guard, red_field, row["paint_id"], row["light_id"],
                          adaptive, local_lighting)
        if not np.array_equal(raw[alpha == 0], finished[alpha == 0]):
            raise ArithmeticError("A paint finish moved into the scene or protected optics")
        if np.array_equal(raw, finished):
            shutil.copyfile(picture, target)
        else:
            high.output(target, finished, 8)
        delta = np.max(np.abs(raw.astype(np.int16) - finished.astype(np.int16)), axis=-1)
        body = delta[alpha > .4]
        print(f"{key} common finish p95={np.percentile(body, 95):.1f} RGB", flush=True)
        return row | {"prefinish_source_sha256": row["source_sha256"], "source_sha256": digest(target),
                      "method_sha256": method, "finish_paint_abs_rgb_p95": float(np.percentile(body, 95))}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(compose, active))
    dump(decoded / "receipts.json", readme | {
        "orders": rows, "shared_finish": "diffuse pigmentation, soft shadow toe, motion chroma stabilization",
        "adaptive_optical_headroom": adaptive,
        "preserve_local_lighting": local_lighting,
        "upstream_render_receipt_sha256": digest(source_manifest),
        "whole_scene_finish": previous["whole_scene_finish"],
        "elapsed_finish_seconds": round(time.monotonic() - started, 3),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ids", nargs="+")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--adaptive", action="store_true")
    cli.add_argument("--local-lighting", action="store_true")
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("Worker count must be positive")
    run(args.input.resolve(), args.out.resolve(), args.ids, args.workers, args.adaptive, args.local_lighting)
