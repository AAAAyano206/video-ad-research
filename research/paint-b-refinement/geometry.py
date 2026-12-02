"""Calibrate the silver reflection proxy with tracked, training-only residuals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paint-physics-ab"))
import physical as prior

ref = prior.ref
DEFAULT_OUT = ROOT / ".runtime/paint-b-refinement/geometry"
GRID_SIZE = (72, 56)
SIDE_BOUNDS = (-.13, 1.27, -.65, 1.4)
HOOD_BOUNDS = (-.35, 1.2, -.40, 1.37)


def normalized(coordinates, bounds):
    lower = np.asarray(bounds)[[0, 2]]
    upper = np.asarray(bounds)[[1, 3]]
    return np.clip((coordinates - lower) / (upper - lower), 0., 1.)


def splat(uv, values, weights):
    width, height = GRID_SIZE
    x, y = (uv * (width - 1, height - 1)).T
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    weighted_sum = np.zeros(width * height)
    support_sum = np.zeros_like(weighted_sum)
    for horizontal, h in ((0, 1. - (x - x0)), (1, x - x0)):
        for vertical, v in ((0, 1. - (y - y0)), (1, y - y0)):
            indices = np.minimum(x0 + horizontal, width - 1) + width * np.minimum(y0 + vertical, height - 1)
            contribution = weights * h * v
            weighted_sum += np.bincount(indices, contribution * values, minlength=width * height)
            support_sum += np.bincount(indices, contribution, minlength=width * height)
    images = [v.reshape(height, width).astype(np.float32) for v in (weighted_sum, support_sum)]
    return np.stack([cv2.GaussianBlur(v, (0, 0), 1.25) for v in images])


def lookup(uv, field):
    width, height = GRID_SIZE
    xy = (uv * (width - 1, height - 1)).astype(np.float32)
    return cv2.remap(field, xy.reshape(-1, 1, 2), None, cv2.INTER_LINEAR).ravel()


def heldout_figure(path, frames, before, repaired, track, panels, masks, results):
    margin, tilew, tileh, step = 24, 360, 140, 169
    img = Image.new("RGB", (tilew * 3 + margin * 4, 91 + step * 3), "#ebf1f4")
    draw = ImageDraw.Draw(img)
    font = prior.presentation_font
    draw.text((margin, 11), "银灰母版留出验证　机盖与门板反光位置", font=font(26), fill="#153746")
    for column, name in enumerate(("原银灰母版", "原 B 照明拟合", "加跟踪曲面残差")):
        draw.text((margin + column * (tilew + margin), 54), name, font=font(18), fill="#254b5f")
    for row, i in enumerate(prior.HOLDOUT):
        y = 78 + row * step
        x0, y0, x1, y1 = track[i]
        box = (max(0, x0 - 3), max(0, y0 - 3), min(384, x1 + 3), min(256, y1 + 3))
        actual = ref.to_linear(frames[i].astype(np.float32) / 255.) @ ref.LUMA
        for column, luma in enumerate((actual, before[i], repaired[i])):
            masked = np.where(masks[i] > .001, luma, actual)
            gray = np.rint(255 * ref.to_rgb(masked)).clip(0, 255).astype(np.uint8)
            tile = Image.fromarray(gray).convert("RGB")
            draw_band = ImageDraw.Draw(tile)
            for part, color in (("hood", "#db893e"), ("door", "#55a6cf")):
                valid = (panels[part][i] > .43) & (masks[i] > .53)
                if np.count_nonzero(valid) < 30:
                    continue
                ys, xs = np.where(valid & (luma >= np.quantile(luma[valid], .85)))
                x0c, y0c = float(np.mean(xs)), float(np.mean(ys))
                draw_band.ellipse((x0c - 4, y0c - 4, x0c + 4, y0c + 4), outline=color, width=2)
            tile = tile.crop(box)
            tile.thumbnail((tilew, tileh))
            x = margin + column * (tilew + margin)
            img.paste(tile, (x, y))
            if column == 0:
                label = f"第 {i} 帧 · {i / 24:.2f} 秒"
            else:
                lane = "prior" if column == 1 else "calibrated"
                row_result = results[str(i)][lane]
                hood, door = (row_result[k]["highlight_centroid_error_px"] for k in ("hood", "door"))
                label = f"机盖 {hood:.1f} px　门板 {door:.1f} px"
            draw.text((x, y + tileh - 2), label, font=font(15), fill="#254b5f")
    img.save(path, quality=94, subsampling=0)


def run(out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    calibration = prior.DEFAULT_OUT / "silver-validation.json"
    report = json.loads(calibration.read_text())
    master = prior.previous.MASTER
    sha = ref.digest(master)
    if sha != ref.MASTER_SHA256 or sha != report["master_sha256"]:
        raise ValueError("Expected original silver master and its existing calibration")
    frames, _, hood, shoulder, door, car, _, _, _ = prior.previous.source_state()
    with np.load(prior.DEFAULT_OUT / "masks.npz", allow_pickle=False) as stored:
        paint = stored["paint"].astype(np.float32)
    track = json.loads((ROOT / "research/fresh100/structure-evidence/master-structure.json").read_text())
    if track["h3_master_sha256"] != sha:
        raise ValueError("Expected matching source tracking")
    track = [row["track_box"] for row in track["frame_observations"]]
    train = np.array(report["trained_frames"])
    if any(np.min(np.abs(train - i)) <= 5 for i in prior.HOLDOUT):
        raise ValueError("Previous training split overlaps the holdout exclusion zone")
    calibrated = report["fit_methods"]["curved"]
    coeff = np.asarray(calibrated["coefficients"])
    parameter = np.asarray(calibrated["parameters"])
    colors = np.asarray(report["calibrated_illumination_linear_rgb_basis"])
    panels = {"hood": hood, "shoulder": shoulder, "door": door}
    old = np.zeros_like(paint)
    new = np.zeros_like(paint)
    diffuse_fraction = np.zeros_like(paint)
    clearcoat_luma = np.zeros_like(paint)
    all_coordinates = []
    measured = np.empty_like(paint)
    maps = []
    for i in range(len(frames)):
        roi = paint[i] > .001
        surface = prior.coordinate_field(track[i], i, frames.shape[1:3], car[i])[roi]
        side = normalized(surface[:, :2], SIDE_BOUNDS)
        bonnet = normalized(surface[:, 2:4], HOOD_BOUNDS)
        hood_weight = surface[:, 4]
        all_coordinates.append((side, bonnet, hood_weight))
        basis = prior.fields(surface, parameter) * coeff
        diffuse = (basis[:, :3] @ colors[:3]) @ ref.LUMA
        environment = (basis[:, 3:] @ colors[3:]) @ ref.LUMA
        luminance = diffuse + environment
        old[i][roi] = np.clip(luminance, 0., 1.)
        diffuse_fraction[i][roi] = diffuse / np.maximum(luminance, 1e-6)
        clearcoat_luma[i][roi] = environment * .73
        measured[i] = ref.to_linear(frames[i].astype(np.float32) / 255.) @ ref.LUMA
        if i not in train:
            continue
        values = measured[i][roi] - old[i][roi]
        weight = ref.smoothstep(paint[i][roi], .12, .65)
        maps.append([
            splat(uv, values, weight * part_weight)
            for uv, part_weight in ((side, 1. - hood_weight), (bonnet, hood_weight))
        ])
    maps = np.asarray(maps, dtype=np.float32)
    for i, (side, bonnet, hood_weight) in enumerate(all_coordinates):
        roi = paint[i] > .001
        # A fixed temporal decay keeps one near keyframe from being copied
        # unchanged across a shot. Held-out pixels play no role in prediction.
        temporal = 1. / (3. + np.abs(train - i)) ** 2
        temporal = (temporal / temporal.sum()).astype(np.float32)
        combined = np.einsum("t,tpcyx->pcyx", temporal, maps)
        correction = np.zeros(np.count_nonzero(roi), dtype=np.float32)
        for index, (uv, part_weight) in enumerate(((side, 1. - hood_weight), (bonnet, hood_weight))):
            numerator, support = combined[index]
            residual = lookup(uv, numerator / (support + .025))
            correction += part_weight * residual
        new[i][roi] = np.clip(old[i][roi] + correction, 0., 1.)

    fields = out / "fields.npz"
    np.savez_compressed(fields, paint=paint.astype(np.float16),
                        silver_luma_prior=old.astype(np.float16), silver_luma_calibrated=new.astype(np.float16),
                        silver_residual_applied=(new - old).astype(np.float16),
                        diffuse_fraction=diffuse_fraction.astype(np.float16),
                        clearcoat_luma=clearcoat_luma.astype(np.float16))
    comparisons = {"prior": old, "calibrated": new}
    per_frame = {}
    for i in sorted({frame + d for frame in prior.HOLDOUT for d in (-1, 0, 1)}):
        per_frame[str(i)] = {
            label: {part: prior.panel_stats(measured[i], value[i], (region[i] > .43) & (paint[i] > .53))
                    for part, region in panels.items()} for label, value in comparisons.items()
        }
    by_part = {label: {part: prior.table([per_frame[str(i)][label][part] for i in prior.HOLDOUT])
                       for part in panels} for label in comparisons}
    motion = {}
    for label in comparisons:
        motion[label] = {}
        for part in panels:
            errors = []
            for i in prior.HOLDOUT:
                a, b = [per_frame[str(t)][label][part] for t in (i - 1, i + 1)]
                if a and b:
                    predicted_motion = np.subtract(b["highlight_xy"], a["highlight_xy"])
                    actual_motion = np.subtract(b["source_highlight_xy"], a["source_highlight_xy"])
                    errors.append(float(np.linalg.norm(predicted_motion - actual_motion)))
            motion[label][part] = float(np.mean(errors)) if errors else None
    heldout_figure(out / "holdout.jpg", frames, old, new, track, panels, paint, per_frame)
    receipt = {
        "master_sha256": sha, "prior_silver_calibration_sha256": ref.digest(calibration),
        "fields_sha256": ref.digest(fields), "held_out_frames": list(prior.HOLDOUT),
        "excluded_neighbor_radius": 5, "trained_frames": train.tolist(),
        "method": "Fit tracked hood and side radiance residual fields from source train frames; normalize local surfaces, apply spatial smoothing and fixed temporal interpolation",
        "held_out_part_summary": by_part, "held_out_motion_error_px": motion,
        "held_out_per_frame": per_frame, "wall_s": round(time.perf_counter() - started, 3),
        "boundary": "Metrics with previous tracked geometry known; held-out measured paint RGB does not enter the fit. This is same-shot interpolation, not cross-shot transfer or a physical material estimate.",
    }
    ref.dump(out / "geometry.json", receipt)
    print(json.dumps(by_part, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().out)
