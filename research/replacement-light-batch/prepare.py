"""Build registered automotive fill-light guides from one original H3 shot."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "replacement-wheel"))
from run import FROZEN_MASTER, digest, dump, high
from render import REF, setup_source
from highres_normal_target import OUT as NORMAL_WORK, TRACK, reflection, side_coordinates

WORK = ROOT / ".runtime/replacement-light-batch"
SOURCE = ROOT / ".runtime/replacement-body/hypit/mother-7q_pkw8e/sized-master.mp4"
SOURCE_SHA = "f73ae35b31a5aa4b7f05b34f11976231c9db8c95e434472ad3ee5b66dacf43a2"
REFERENCE = ROOT / ".runtime/replacement-light/reference"
WHEELS = ROOT / ".runtime/replacement-wheel/geometry"
FRAMES = (16, 36, 64, 84, 104, 118, 134, 143)
HOLDOUT = (64, 104, 134)
ILLUSTRATE = (36, 84, 134)
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
RIG_AZIMUTH = (-72, -48, -24, 0, 24, 48, 72)
RIG_HEIGHT = (18, 37, 58, 76)
RIG_POWER = (.32, .54, .80, 1.08)
SOURCE_DISTANCE = (.86, 1.8)
DIFFUSION = ("soft", "focused")
ORDERS = (
    ("tail-soft", -72, 37, .80, .86, "soft", "车尾侧柔光"),
    ("side-soft", 0, 18, .54, .86, "soft", "低位车侧柔光"),
    ("hood-focus", 72, 37, 1.08, .86, "focused", "车头侧较集中的补光"),
    ("top-soft", 0, 76, .80, 1.8, "soft", "宽幅高位柔光"),
)


def normalized(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1.e-6)


def geometry_source():
    reference_receipt = REFERENCE / "receipt.json"
    receipt = json.loads(reference_receipt.read_text())
    source_ref, target_ref = (REFERENCE / name for name in ("source-f134.png", "reference.png"))
    if (receipt["master_sha256"] != FROZEN_MASTER[1] or digest(FROZEN_MASTER[0]) != FROZEN_MASTER[1]
            or digest(SOURCE) != SOURCE_SHA or digest(source_ref) != receipt["anchor_sha256"]
            or digest(target_ref) != receipt["reference_png_sha256"] or not receipt["production_processes_unchanged"]
            or not receipt["completed"] or receipt["model"] != "minimax_h3_ref2va_pruned_int8_convrot.safetensors"):
        raise ValueError("Lighting reference is not tied to the frozen original H3 mother.")
    source_img, target_img = [np.asarray(Image.open(path).convert("RGB")) for path in (source_ref, target_ref)]
    patches = source_img[132:153, 90:150], target_img[136:154, 47:101]
    lum = [float(np.median(patch.astype(np.float32) @ REF.LUMA)) for patch in patches]
    drive = float(np.diff(REF.to_linear(np.asarray(lum, np.float32) / 255.)).item())
    if not .1 < drive < .5:
        raise ValueError("The reference does not support the ambient dose scale.")
    tracks = json.loads(TRACK.read_text())
    normal_receipt = json.loads((NORMAL_WORK / "receipt.json").read_text())
    wheels = json.loads((WHEELS / "poses.json").read_text())
    if (tracks["h3_master_sha256"] != FROZEN_MASTER[1]
            or normal_receipt["master_sha256"] != FROZEN_MASTER[1]
            or normal_receipt["fixed_silver_tracking_sha256"] != digest(TRACK)
            or not normal_receipt["geometry_checks_passed"]
            or wheels["source_sha256"] != FROZEN_MASTER[1]
            or wheels["mattes_sha256"] != digest(WHEELS / "rim-mattes.npz")):
        raise ValueError("The retained component, wheel or approximate normal tracks changed.")
    evidence = {
        "source_sha256": FROZEN_MASTER[1], "sized_source_sha256": SOURCE_SHA,
        "reference_sha256": digest(target_ref), "reference_receipt_sha256": digest(reference_receipt),
        "reference_anchor_sha256": digest(source_ref), "reference_capture_seconds": receipt["local_transfer_wall_seconds"],
        "reference_patch_luma_8bit": lum, "door_linear_calibration_delta": drive,
        "original_track_sha256": digest(TRACK), "wheel_pose_sha256": digest(WHEELS / "poses.json"),
        "door_normal_receipt_sha256": digest(NORMAL_WORK / "receipt.json"),
        "door_curve_parameters_from_original": normal_receipt["parametric_shape"],
    }
    return drive, high.read(SOURCE), tracks["frame_observations"], wheels["frames"], evidence


def resize(values, shape):
    return cv2.resize(values, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def create_geometry(original, observations, wheels, params):
    _, paint, hood, shoulder, door, optics = setup_source()
    shape = original.shape[1:3]
    yy = np.indices(shape, dtype=np.float32)[0]
    with np.load(WHEELS / "rim-mattes.npz", allow_pickle=False) as tires:
        arch = tires["arch"].astype(bool)
        contact = tires["contact"].astype(bool)
        rim = np.maximum(tires["front"], tires["rear"]) > .05
    wheel_protection = np.stack([cv2.dilate(row.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                                 for row in (arch | contact | rim)])
    glass_lamp = optics > .48
    allowed = paint.copy()
    allowed[wheel_protection | glass_lamp] = 0
    linear = REF.to_linear(original.astype(np.float32) / 255.)
    geometry = []
    for i, (luma, f) in enumerate(zip(linear @ REF.LUMA, wheels, strict=True)):
        u, v, look = side_coordinates(observations[i]["track_box"], i, resize(door[i], (256, 384)), (256, 384))
        normal, _, _ = reflection(u, v, look, params)
        normal = resize(normal, shape)
        u = resize(u, shape)
        rear, front = (np.asarray(f[role]["tire_contact"], np.float32) for role in ("rear", "front"))
        ground = rear[1] + (front[1] - rear[1]) * np.clip(u, -.35, 1.32)
        wheel_diameter = .5 * (f["front"]["axes"][1] + f["rear"]["axes"][1]) * 2.
        z = np.clip((ground - yy) / max(wheel_diameter, 18.) * .28, 0., .69)
        x = np.clip(u - .5, -.86, .85)
        masks = np.stack((door[i], shoulder[i], hood[i]), axis=-1)
        gate = np.zeros(shape, np.float32)
        for coverage in np.moveaxis(masks, -1, 0):
            gate = np.maximum(gate, REF.smoothstep(coverage, .07, .60))
        edge = cv2.distanceTransform((allowed[i] > .10).astype(np.uint8), cv2.DIST_L2, 5)
        matte = allowed[i] * (1. - (1. - gate) * .67) * REF.smoothstep(edge, 0., 4.25)
        y_low = REF.smoothstep(luma, .014, .056)
        bright_rolloff = 1. - .89 * REF.smoothstep(luma, .34, .77)
        line = luma - cv2.GaussianBlur(luma, (0, 0), 2.6)
        existing_clearcoat = 1. - .88 * REF.smoothstep(line, .012, .055)
        matte *= y_low
        matte[wheel_protection[i] | glass_lamp[i]] = 0.
        masks = np.minimum(masks, 1.)
        shoulder_mix = REF.smoothstep(masks[..., 1], .15, .86)
        hood_mix = REF.smoothstep(masks[..., 2], .12, .78)
        top_normal = normalized(np.stack((.30 + .13 * (x - .25),
                                          .89 - .19 * REF.smoothstep(x, .55, .79),
                                          .33 + .28 * (1. - REF.smoothstep(z, .28, .55))), axis=-1))
        shoulder_normal = np.array([.08, .59, .80], dtype=np.float32)
        normal = normal * (1. - shoulder_mix[..., None]) + shoulder_normal * shoulder_mix[..., None]
        normal = normalized(normal * (1. - hood_mix[..., None]) + top_normal * hood_mix[..., None])
        position = np.stack((x, z, .15 - .10 * hood_mix - .04 * shoulder_mix), axis=-1)
        geometry.append((position, normal, look, matte, bright_rolloff * existing_clearcoat))
    outside = np.stack([frame[3] == 0 for frame in geometry])
    if np.any((wheel_protection | glass_lamp) & ~outside):
        raise ArithmeticError("Light footprint escaped the protected wheels and optics.")
    return geometry, np.stack((door, shoulder, hood), axis=-1), linear, {
        "guard_optics": glass_lamp, "guard_tire_contact_and_rims": wheel_protection, "guard_outside": outside,
    }


def rig_parameters(azimuth, elevation, source_distance):
    yaw, pitch = np.deg2rad([azimuth, elevation])
    lighting = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], np.float32)
    center = np.array([0., .26, .02], np.float32)
    return center + source_distance * lighting


def light_response(frame, rig, drive):
    position, normal, camera, matte, rolloff = frame
    _, azimuth, elevation, power, distance, softness, _ = rig
    light = rig_parameters(azimuth, elevation, distance) - position
    length = np.sqrt(np.sum(light**2, axis=-1))
    ray = light / np.maximum(length[..., None], .10)
    diffuse_value = np.sum(normal * ray, axis=-1).clip(0., 1.)
    half = normalized(ray + camera)
    highlight = np.sum(normal * half, axis=-1).clip(0., 1.)
    # This is a bounded soft-box response with a glossy coating. The inverse
    # square term has finite angular-source extent and is normalized to the
    # same rig's center output at the requested distance.
    width = .50 if softness == "soft" else .24
    falloff = np.clip((distance**2 + width**2) / (length**2 + width**2), .22, 1.77)
    glossy = highlight ** (10 if softness == "soft" else 22)
    gain = (diffuse_value * .80 + .20 * glossy) * falloff
    return np.asarray(drive * .43 * power * matte * rolloff * gain, np.float32)


def picture(rgb, linear, change):
    guide = np.rint(255. * REF.to_rgb((linear + change[..., None]).clip(0., 1.))).astype(np.uint8)
    guide[change == 0] = rgb[change == 0]
    return guide


def guard_review(original, guide, mats, guards):
    shift = (guide.astype(np.float32) - original) @ REF.LUMA
    luma_original = original.astype(np.float32) @ REF.LUMA
    guard_pixels = {key: int(np.count_nonzero(np.any(guide != original, axis=-1) & value)) for key, value in guards.items()}
    if any(guard_pixels.values()):
        raise ArithmeticError("The reference changed tracked shadow, wheel, optics or exterior support.")
    frame_stats = []
    for i, (sample, matte) in enumerate(zip(shift, mats, strict=True)):
        row = {"frame": i, "paint_changed_pixels": int(np.count_nonzero(sample >= 2.)),
               "car_panel_luma_delta_p50": {}, "car_panel_luma_delta_p90": {}}
        for j, part in enumerate(("door", "shoulder", "hood")):
            selected = matte[..., j] >= .45
            shift_values = sample[selected]
            row["car_panel_luma_delta_p50"][part] = round(float(np.median(shift_values)), 3) if selected.any() else None
            row["car_panel_luma_delta_p90"][part] = round(float(np.percentile(shift_values, 90)), 3) if selected.any() else None
        highlights = (luma_original[i] > 202) & (np.max(matte, axis=-1) > .50)
        row["existing_highlight_max_8bit_change"] = round(float(sample[highlights].max()), 3) if highlights.any() else None
        frame_stats.append(row)
    return {"preencode_protected_pixels_changed": guard_pixels, "frames": frame_stats}


def make_controls(work, rig, original, linear, drive, geometry, mats, guards, evidence):
    name, azimuth, elev, power, distance, softness, label = rig
    out = work / name
    out.mkdir(exist_ok=True, parents=True)
    dose = np.stack([light_response(row, rig, drive) for row in geometry])
    guide = picture(original, linear, dose)
    matte = np.stack([frame[3] for frame in geometry])
    # VAE edit support includes the shoulders and hood only where the chosen
    # emitter makes a measurable difference.
    matte *= REF.smoothstep(dose, .00038, .006)
    matte[dose == 0] = 0
    guide[matte == 0] = original[matte == 0]
    if not (matte > .60).any():
        raise ValueError("This lighting order is too weak to enter the VAE pipeline.")
    current_guards = guards | {"guard_outside": matte == 0}
    stats = guard_review(original, guide, mats, current_guards)
    controls = out / "controls.npz"
    np.savez_compressed(controls, guide=guide, matte=matte, **current_guards)
    report = evidence | {
        "controls_sha256": digest(controls), "stage": "paired H3 VAE input guide, no new H3 generation",
        "illumination_order": name, "order_label": label, "azimuth_deg_car_relative": azimuth,
        "elevation_deg_car_relative": elev, "relative_power": power, "relative_distance_wheelbase": distance,
        "diffusion": softness, "scope": "car-relative additive neutral fill on painted body only",
        "parent_geometry_scope": "prior calibrated 2.5D side normals; shoulder and hood plane normals are approximations",
        "source_shadow_retained": True, "reference_pixels_copied": False,
        "guard_review": stats,
    }
    dump(out / "control.json", report)
    return guide, report


def cartesian():
    for i, values in enumerate(product(RIG_AZIMUTH, RIG_HEIGHT, RIG_POWER, SOURCE_DISTANCE, DIFFUSION), 1):
        yield f"fill-{i:03d}", *values, "车身补光试配"


def audit_catalog(work, geometry, original, linear, drive):
    # Take a fixed sparse sample from the true tracked pixels. Compare output
    # brightness at the same positions rather than counting numeric controls.
    probe = []
    for i in FRAMES:
        frame = geometry[i]
        chosen = np.flatnonzero((frame[3] > .25).ravel())[::10]
        sample_geometry = tuple(f.reshape(-1, 3)[chosen] if f.shape[-1] == 3 and f.ndim == 3
                                else f.ravel()[chosen] if f.ndim == 2 else f for f in frame)
        before = original[i].reshape(-1, 3)[chosen]
        tx = linear[i].reshape(-1, 3)[chosen]
        probe.append((sample_geometry, before, tx))
    signatures, admitted, effect = [], [], []
    for rig in cartesian():
        order = []
        for frame, before, tx in probe:
            dose = light_response(frame, rig, drive)
            supplied = picture(before, tx, dose)
            order.append(np.rint((supplied.astype(np.float32) - before) @ REF.LUMA).astype(np.int16))
        if sum(np.mean(row >= 6) >= .13 for row in order) >= 5:
            signatures.append(order)
            admitted.append(rig)
            effect.append(float(np.mean([row.mean() for row in order])))
    # Add a rig only when a viewer can distinguish the shape or strength
    # across multiple times on the same body, before running any model jobs.
    distinct = []
    for index in sorted(range(len(admitted)), key=lambda i: -effect[i]):
        order = signatures[index]
        if all(sum(np.mean(np.abs(a - b) >= 5) >= .10 for a, b in zip(order, signatures[other], strict=True)) >= 5
               for other in distinct):
            distinct.append(index)
    summary = {
        "candidate_parameter_combinations": sum(1 for _ in cartesian()),
        "single_order_visible": len(admitted), "separated_greedy_cohort": len(distinct),
        "sampled_master_frames": list(FRAMES),
        "candidate_gate": "At least 13% of tracked sample pixels increase 6/255 or more in five of eight frames",
        "pair_gate": "At least 10% of tracked sample pixels differ by 5/255 or more in five of eight frames",
        "stage": "sparse guide visibility only, no actual encoded variants",
    }
    dump(work / "catalog-audit.json", summary | {"rigs": [admitted[i] for i in distinct]})
    return summary


def summary_figure(path, original, trials, mats):
    font = ImageFont.truetype(FONT, 19)
    big = ImageFont.truetype(FONT, 30)
    w, h = 1475, 700
    canvas = Image.new("RGB", (w, h), "#132331")
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), "单母版补光 · 同光源在车门、肩线与机盖的响应", font=big, fill="#f2f8fa")
    draw.text((14, 55), "原 H3 参考只用来量亮度变化；各列是待送入 VAE 的引导。保留原地面投影和车轮接地。", font=font, fill="#c4d9e9")
    originals = [("原 H3 母版", original)] + [(rig[-1], guide) for rig, (guide, _) in zip(ORDERS, trials, strict=True)]
    cell_w = w // len(originals)
    for j, (label, media) in enumerate(originals):
        x = 14 + cell_w * j
        draw.text((x, 91), label, font=font, fill="#eef8ff")
        for row, i in enumerate(ILLUSTRATE):
            y = 119 + row * 188
            indices = np.nonzero(np.max(mats[i], axis=-1) > .12)
            box = (max(0, int(indices[1].min()) - 26), max(0, int(indices[0].min()) - 34),
                   min(media[i].shape[1], int(indices[1].max()) + 48), min(media[i].shape[0], int(indices[0].max()) + 52))
            image = Image.fromarray(media[i]).crop(box)
            image.thumbnail((cell_w - 19, 156), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y))
            if j == 0:
                draw.text((x, y + 159), f"{i / 24.:.2f} 秒", font=font, fill="#c4d9e9")
    canvas.save(path, quality=93, subsampling=0)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--work", type=Path, default=WORK)
    args.add_argument("--orders", nargs="+", metavar="ID", help="Build selected pilot or audited fill settings only")
    opts = args.parse_args()
    opts.work.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    drive, original, observations, wheel, evidence = geometry_source()
    geometry, masks, linear, guards = create_geometry(
        original, observations, wheel, evidence["door_curve_parameters_from_original"])
    if opts.orders:
        selection = {row[0]: row for row in ORDERS}
        catalog_path = opts.work / "catalog-audit.json"
        if catalog_path.is_file():
            catalog = json.loads(catalog_path.read_text())
            selection.update({row[0]: row for row in catalog["rigs"]})
        for name in opts.orders:
            if name not in selection:
                args.error(f"Order {name} is neither a pilot nor an admitted catalog entry")
            make_controls(opts.work, selection[name], original, linear, drive, geometry, masks, guards, evidence)
        return
    trials = [make_controls(opts.work, rig, original, linear, drive, geometry, masks, guards, evidence) for rig in ORDERS]
    catalog = audit_catalog(opts.work, geometry, original, linear, drive)
    summary_figure(opts.work / "same-time-light-guides.jpg", original, trials, masks)
    proof = evidence | {"stage": "CPU guide only", "guide_count": len(trials), "full_guide_frames_per_order": len(original),
                        "reference_h3_calls_this_trial": 0, "vae_hypit_outputs_this_trial": 0, "catalog": catalog,
                        "earlier_door_geometry_fit_holdout_frame_indices": list(HOLDOUT),
                        "same_time_readings": {rig[0]: [trial[1]["guard_review"]["frames"][i] for i in HOLDOUT]
                                         for rig, trial in zip(ORDERS, trials, strict=True)}}
    dump(opts.work / "pilot-summary.json", proof)
    print(json.dumps(catalog, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
