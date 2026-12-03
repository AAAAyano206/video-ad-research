"""Stabilize native-H3 paint chroma along tracked physical surface points."""
from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/paint-grid"))
import delivery
import render
from finish import apply_chromatic_shift

QUALITY_SPEC = importlib.util.spec_from_file_location("paint_grid_quality", ROOT / "research/paint-grid/quality.py")
assert QUALITY_SPEC and QUALITY_SPEC.loader
quality = importlib.util.module_from_spec(QUALITY_SPEC)
QUALITY_SPEC.loader.exec_module(quality)

WORK = ROOT / ".runtime/quality-round/body-paint"
BASE = ROOT / ".runtime/paint-grid-format/mixed"
SPEC = importlib.util.spec_from_file_location(
    "paint_format", ROOT / "research/paint-grid-format/run.py"
)
assert SPEC and SPEC.loader
format_trial = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(format_trial)

STABILIZATION = (.75, 1.0, 1.0)
PAINT_GUARD_LEVEL = .1


def lossless(path, frames):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "2", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", "576x384", "-r", "24", "-i", "-", "-an",
         "-c:v", "libx264rgb", "-preset", "fast", "-crf", "0", "-frames:v", "144", str(path)],
        input=frames.tobytes(), check=True, timeout=90,
    )


def paint_flow(with_motion=True):
    master, alpha, _, _, _, guard = render.setup_source()
    # The flow implementation follows surface points and rejects poor forward–
    # backward matches. Approximate spatial coordinates are then rescaled by 1.5.
    flow = (render.high.ResizedFlow(render.REF.flow_maps(render.REF.read_rgb(render.MASTER)))
            if with_motion else None)
    allowed = alpha * (1 - render.REF.smoothstep(guard, .0, PAINT_GUARD_LEVEL))
    return master, allowed, flow, guard


def carry(pictures, matched, alpha, flow, direction, cycles, mode):
    # Candidate minus same-light mother isolates the material edit layer. Move
    # only its chroma component along the tracked source surface, keeping native
    # VAE luminance and pixel detail in the frame where it was recovered.
    chroma = direction - direction @ render.REF.LUMA
    residual = pictures - matched.astype(np.float32)
    original = residual @ direction
    filtered = original.copy()
    if mode in ("surface", "response"):
        # Suppress block-sized off-axis stains while the source texture at
        # each pixel is carried by luminance. The mask-normalized guide
        # estimates color on the car only, with confidence fading at glass.
        color = original * alpha
        filtered = np.stack([
            cv2.GaussianBlur(value, (0, 0), 2.6)
            / np.maximum(cv2.GaussianBlur(weight, (0, 0), 2.6), .02)
            for value, weight in zip(color, alpha, strict=True)
        ])
    pairs = [(i, j) for i in range(len(pictures))
             for j in (i - 1, i + 1) if 0 <= j < len(pictures)]

    # Cache coordinates using OpenCV's fixed-point map format. The image
    # clock and trajectories come from the source frame, never from a new clip.
    def registration(pair):
        i, j = pair
        x, y, good = flow[pair]
        xy, fractional = cv2.convertMaps(x, y, cv2.CV_16SC2)
        weights = good * np.minimum(alpha[i], cv2.remap(alpha[j], xy, fractional, cv2.INTER_LINEAR))
        return pair, (xy, fractional, weights.astype(np.float16))

    # Images and maps are large. Keep concurrency bounded to one clip.
    with ThreadPoolExecutor(max_workers=2) as workers:
        maps = dict(workers.map(registration, pairs))
    for strength in STABILIZATION[:cycles]:
        revised = np.empty_like(filtered)
        for i, central in enumerate(filtered):
            aggregate = central.copy()
            counts = np.ones_like(central)
            for j in (i - 1, i + 1):
                if not 0 <= j < len(pictures):
                    continue
                xy, fractional, weights = maps[i, j]
                warped = cv2.remap(filtered[j], xy, fractional, cv2.INTER_LINEAR)
                weight = weights * strength
                aggregate += weight * warped
                counts += weight
            revised[i] = aggregate / counts
        filtered = revised
    if mode == "response":
        # Fit an exposure-dependent pigment response from the actual edited
        # VAE material. Sample all frames at identical cadence. This constrains
        # unstable chroma independently of brightness and preserves real source
        # motion and luma. Gate keeps optical parts exactly unchanged.
        light_levels = matched @ render.REF.LUMA
        eligible = alpha[::2] > .82
        sample_luma = light_levels[::2][eligible]
        sample_pigment = filtered[::2][eligible]
        centers = np.arange(15, 256, 20, dtype=np.float32)
        curve = []
        for center in centers:
            near = np.abs(sample_luma - center) < 12.
            curve.append(float(np.median(sample_pigment[near])) if near.sum() >= 100 else np.nan)
        curve = np.asarray(curve)
        valid = np.isfinite(curve)
        if valid.sum() < 3:
            raise ValueError("Insufficient independent material samples by exposure")
        response = np.interp(light_levels, centers[valid], curve[valid]).astype(np.float32)
        correction = (response - original) * .57 + (filtered - original) * .39
        delta = np.clip(correction, -34, 34) * np.minimum(alpha * 1.5, 1.)
    elif mode == "surface":
        mix = .89
        delta = np.clip(mix * (filtered - original), -27, 27) * alpha
    else:
        delta = np.clip(filtered - original, -17, 17) * alpha
    result = apply_chromatic_shift(pictures.astype(np.float32), delta, chroma)
    output = np.rint(result.clip(0, 255)).astype(np.uint8)
    if np.any(output[alpha == 0] != pictures[alpha == 0]):
        raise ValueError("Chroma reached protected pixels")
    return output, delta



def same_material_reference(pictures, donor, neutral, matched, alpha, guard, light_id, direction, stable):
    # A separately verified neutral-light instance already contains the same
    # latent paint and captured panel/time variation. Grade that archive using
    # this order's original light function, then bind only the aligned signed
    # color component. Keep this order's real local brightness untouched.
    if stable:
        # Keep the target light plate and transfer only the stable material
        # difference, rather than applying the grade to the saturated pigment.
        # This avoids shade-on-shade nonlinear gain on deep blues and greens.
        target = matched.astype(np.float32) + donor.astype(np.float32) - neutral
    else:
        target = np.stack([render.grade(rgb, light_id, protect)
                           for rgb, protect in zip(donor, guard, strict=True)])
    difference = (target - pictures) @ direction
    chroma = direction - direction @ render.REF.LUMA
    gain = .96 if stable else .92
    delta = np.clip(gain * difference, -31, 31) * np.minimum(alpha * 1.26, 1.)
    result = apply_chromatic_shift(pictures.astype(np.float32), delta, chroma)
    output = np.rint(result.clip(0,255)).astype(np.uint8)
    if np.any(output[alpha == 0] != pictures[alpha == 0]):
        raise ValueError("Pigment donor reached a protected pixel")
    return output,delta



def tame_brightness_pulse(pictures, light, alpha):
    # Light pumps differently on hood and door as the car turns. Estimate
    # trends on tracked material regions. Keep each bounded correction in the
    # corresponding geodesic neighborhood and protect exterior pixels.
    _, inputs = quality.baseline_source(quality.RED)
    tracks = inputs[1]
    base = pictures.astype(np.float32)
    y, x = np.mgrid[:base.shape[1],:base.shape[2]]
    correction = np.zeros_like(alpha)
    coverage = np.zeros_like(alpha)
    for name in ("door","hood"):
        track = tracks[name]
        measured = np.median((quality.retake.track(pictures, track) -
                              quality.retake.track(light, track)) @ render.REF.LUMA, axis=(1,2))
        smoothed = cv2.GaussianBlur(measured[None,:], (5,1), .94,
                                    borderType=cv2.BORDER_REFLECT_101)[0]
        change = np.clip(.83 * (smoothed-measured), -1.55, 1.55)
        for i,(lx,ly,hx,hy) in enumerate(track):
            cx,cy = .5 * (lx + hx),.5 * (ly + hy)
            a,b = max(hx-lx,3), max(hy-ly,3)
            local = np.exp(-((x-cx)/a)**4 - ((y-cy)/(.92*b))**4)
            local = np.where(local > .1,local,0.).astype(np.float32)
            correction[i] += change[i] * local
            coverage[i] += local
    correction *= np.minimum(alpha * 1.21,1.) / np.maximum(coverage,1.)
    candidate = base + correction[...,None]
    return np.rint(np.clip(candidate,0,255)).astype(np.uint8)


def panel_mask(track, alpha):
    y, x = np.mgrid[:alpha.shape[1], :alpha.shape[2]]
    masks = []
    for lx, ly, hx, hy in track:
        cx, cy = .5 * (lx + hx), .5 * (ly + hy)
        a, b = max(hx - lx, 3), max(hy - ly, 3)
        local = np.exp(-((x-cx)/a)**4 - ((y-cy)/b)**4)
        masks.append(np.where(local > .1, local, 0.))
    return np.ones_like(alpha) * np.stack(masks).astype(np.float32)


def refine_panel_texture(candidate, light, alpha, flow, direction, cycles):
    """Stabilize hood chroma and retain physically present door structure."""
    _, inputs = quality.baseline_source(quality.RED)
    tracks = inputs[1]
    hood = panel_mask(tracks["hood"], alpha)
    candidate, _ = carry(candidate, light, alpha * hood, flow, direction, cycles, "temporal")
    door = panel_mask(tracks["door"], alpha)
    luminance = candidate @ render.REF.LUMA
    local = np.stack([value - cv2.GaussianBlur(value, (0, 0), 2.5) for value in luminance])
    door_measurement = quality.retake.track(candidate, tracks["door"]) @ render.REF.LUMA
    light_measurement = quality.retake.track(light, tracks["door"]) @ render.REF.LUMA
    # Track the whole clip and restore medium-frequency reflection only when
    # the candidate, as a material, lost source door contrast across time.
    predicted = np.percentile(door_measurement, [10,90], axis=(1,2))
    reference = np.percentile(light_measurement, [10,90], axis=(1,2))
    retained = (predicted[1]-predicted[0]) / np.maximum(reference[1]-reference[0], 1.0)
    gain = np.clip((.98 - np.percentile(retained, 10)) * 2.65, 0., .37)
    correction = np.clip(gain * local, -3.6, 3.6) * np.minimum(1.24 * alpha, 1.) * door
    return np.rint(np.clip(candidate + correction[...,None], 0, 255)).astype(np.uint8)


def run(ids, cycles, mode, crf, label=""):
    flavor = f"paint-t{cycles}" if mode == "temporal" else f"paint-{mode}{cycles}"
    if crf is not None:
        flavor += f"-crf{crf}"
    if label:
        if not label.replace("-","").isalnum():
            raise ValueError("Use a simple run label")
        flavor += "-" + label
    work = WORK / flavor
    work.mkdir(parents=True, exist_ok=True)
    decoded = work / "decoded"
    decoded.mkdir(exist_ok=True)
    baseline_path = BASE / "decoded/receipts.json"
    proof = quality.retake.read(baseline_path)
    original = quality.retake.read(BASE / "delivery/delivery.json")
    baseline_rows = {row["id"]: row for row in proof["orders"]}
    if not set(ids) <= set(baseline_rows) or len(set(ids)) != len(ids):
        raise ValueError("Require unique bound original orders")
    if proof["weight_guard"]["rank"] != 3 or proof["weight_guard"]["production_weight_written"]:
        raise ValueError("Unverified weight isolation")
    for name in ("basis", "basis.json"):
        link = work / name
        if not link.exists():
            link.symlink_to(BASE / name)
    basis = quality.retake.read(work / "basis.json")
    cv2.setNumThreads(2)
    method_hash = render.digest(Path(__file__).resolve())
    _, allowed, flow, guard = paint_flow(with_motion=mode not in ("anchor", "delta", "balanced"))
    baseline_audit = quality.retake.read(BASE / "quality-color-stress.json")
    outputs = []
    neutral_modes = ("delta", "balanced", "panel")
    neutral = render.high.read(BASE / "basis/neutral/reference.mp4") if mode in neutral_modes else None
    for key in ids:
        row = dict(baseline_rows[key])
        source = BASE / "decoded" / f"{key}.mp4"
        expect_hash = row["source_sha256"]
        if render.digest(source) != expect_hash:
            raise ValueError(f"{key}: changed native source")
        reference_key = "neutral" if row["light_id"] == "neutral" else "light-" + row["light_id"]
        reference = BASE / "basis" / reference_key / "reference.mp4"
        if render.digest(reference) != basis["encodes"][reference_key]["input_sha256"]:
            raise ValueError(f"{key}: changed lighting reference")
        src, light = render.high.read(source), render.high.read(reference)
        direction, _ = quality.color_direction(row["paint_id"])
        start = time.monotonic()
        if mode == "anchor" or mode in neutral_modes:
            formula = row["paint_id"]
            donor_id = next(k for k,d in baseline_rows.items()
                            if d["paint_id"] == formula and d["light_id"] == "neutral")
            donor_record = baseline_rows[donor_id]
            donor_path = BASE / "decoded" / f"{donor_id}.mp4"
            donor_hash = render.digest(donor_path)
            if not baseline_audit["variants"][donor_id]["automatic_screen_pass"] or donor_hash != donor_record["source_sha256"]:
                raise ValueError(f"{donor_id}: neutral material donor lacks verified lineage")
            candidate, delta = same_material_reference(
                src, render.high.read(donor_path), neutral, light, allowed, guard,
                row["light_id"], direction, mode in neutral_modes)
            if mode == "balanced":
                candidate = tame_brightness_pulse(candidate, light, allowed)
            if mode == "panel":
                candidate = refine_panel_texture(candidate, light, allowed, flow, direction, cycles)

            row["neutral_material_anchor"] = {
                "id":donor_id, "source_sha256":donor_hash,
                "edited_latent_sha256":donor_record["edited_latent_sha256"],
                "vae_decode":donor_record["vae_decode"],
            }
        else:
            candidate, delta = carry(src, light, allowed, flow, direction, cycles, mode)
        rgb = decoded / source.name
        lossless(rgb, candidate)
        # Pixel-exact RGB staging isolates this chroma change from the
        # additional YUV intermediate loss of earlier finishing experiments.
        if format_trial.rgb_bytes(rgb) != candidate.tobytes():
            raise ValueError("RGB staging changed full-clip bytes")
        if np.any(candidate[allowed == 0] != src[allowed == 0]):
            raise ValueError("A correction escaped the frozen supported paint region")
        signed_change = candidate.astype(np.float32) - src
        changes = np.abs(signed_change)
        metrics = {
            "algorithm": ("same-material native-H3 neutral reference, replayed light and bounded chroma"
                          if mode in (*neutral_modes, "anchor") else "source-flow-chroma-only signed edit-layer smoothing"),
            "cycles": cycles, "mode": mode, "before_sha256": expect_hash, "source_sha256": render.digest(rgb),
            "edited_pixel_fraction": round(float(np.any(changes > 0, axis=3).mean()), 7),
            "chroma_delta_max_rgb_levels": round(float(np.max(np.abs(delta))), 5),
            "weighted_average_rgb_change_inside_edit": round(float(np.mean(changes[allowed > .4])), 5),
            "source_luma_change_max_after_rounding": round(float(np.max(np.abs(signed_change @ render.REF.LUMA))), 5),
            "outside_mask_changed_pixels_pre_encode": 0,
            "new_vae_jobs": 0, "new_h3_generations": 0,
            "wall_s": round(time.monotonic() - start, 3),
        }
        row["source_sha256"] = metrics["source_sha256"]
        row["motion_chroma_refinement"] = metrics
        row["method_sha256"] = method_hash
        outputs.append(row)
        print(key, metrics, flush=True)
    render.dump(decoded / "receipts.json", proof | {"orders": outputs})
    if crf is not None:
        for previous in original["variants"]:
            if previous["id"] in ids:
                previous["delivery_crf"] = crf
    format_trial.export(work, ids, original)
    screening = format_trial.score(work, ids)
    for key in ids:
        result = screening["variants"][key]
        print(key, result["automatic_screen_pass"], [k for k,p in result["checks"].items() if not p], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cycles", type=int, default=3, choices=(1, 2, 3))
    cli.add_argument("--mode", choices=("temporal", "surface", "response", "anchor", "delta", "balanced", "panel"), default="temporal")
    cli.add_argument("--crf", type=int, choices=(1,2,4,8))
    cli.add_argument("--label", default="")
    cli.add_argument("ids", nargs="+")
    args = cli.parse_args()
    run(args.ids, args.cycles, args.mode, args.crf, args.label)
