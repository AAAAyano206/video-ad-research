"""Produce the same-master paint grid using the original H3 VAE on ModelArts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in ("paint-showcase", "fresh100"):
    sys.path.insert(0, str(HERE.parent / folder))

from edit_batch import LIGHTS, MASTER_SHA256, PAINTS, digest, dump, order_rows, projection
from coat_model import calibrated_material, coat_parts
from guided_highres_warm import save_latent
from material_target import observe, tracking
from material_curve import preserve_surface_contrast
from native_vae_budget import bounded_vae, high, state, stock_budget

FRESH = ROOT / ".runtime/fresh100"
MASTER = FRESH / "sources/master.mp4"
COAT_CALIBRATION = ROOT / ".runtime/paint-showcase/highres-hdri/gain-0.86"
PALETTE = {record[0]: record for record in PAINTS}
PROFILES = {record[0]: record for record in LIGHTS}
ABSORPTION = (.76, .69, .54, .70, .57, .37, 1.20, .57, .81, .77)
PIGMENT_LEVEL = dict(zip(PALETTE, ABSORPTION, strict=True))
SHAPE = high.LATENT_SHAPE
SLOTS = [min(143, 17 * (cell // 5) + 4 * (cell % 5)) for cell in range(SHAPE[2])]
REF = tracking.ref
PILOT = (1, 16, 23, 34, 49, 55, 64, 78, 87, 100)


def resize(sequence, interpolation=cv2.INTER_LINEAR):
    return np.stack([cv2.resize(frame, (high.W, high.H), interpolation=interpolation)
                     for frame in sequence])


def setup_source():
    if digest(MASTER) != MASTER_SHA256:
        raise ValueError("Frozen master differs from the approved input")
    source, matte, hood, shoulder, door, car, core, parts, _ = tracking.source_state()
    detail = np.maximum.reduce([parts[name] for name in REF.PAINT_KEYS])
    # The detailed part maps include window chrome, lamp glass and tires.
    guard = REF.smoothstep(core, .06, .57)
    support = np.maximum(matte, .68 * detail * car) * (1. - guard)
    alpha = REF.smoothstep(resize(support), .025, .64)
    alpha[resize(core) >= .57] = 0
    return resize(source, cv2.INTER_LANCZOS4), alpha, resize(hood), resize(shoulder), resize(door), resize(guard)


def projected(mask, boundary):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boundary, boundary))
    cells = [cv2.resize(cv2.dilate(mask[i], kernel), (SHAPE[4], SHAPE[3]),
                        interpolation=cv2.INTER_AREA) for i in SLOTS]
    return REF.smoothstep(np.stack(cells), .012, .63)[None, None].astype(np.float32)


@lru_cache(maxsize=10)
def grade_table(name):
    _, _, tint, exposure, contrast = PROFILES[name]
    levels = np.arange(256, dtype=np.float32)[:, None]
    linear = REF.to_linear(levels / 255.)
    balance = np.asarray(tint, dtype=np.float32) ** 1.65
    # Pivot in linear light. A smooth shoulder keeps cloud and silver
    # highlights from turning into clipped areas under bright treatments.
    pivot = .24
    grade_rgb = pivot * (np.maximum(linear, 0.) / pivot) ** (.33 + .67 * contrast)
    grade_rgb = grade_rgb * (exposure ** 1.60) * balance
    grade_rgb = np.where(grade_rgb <= .76, grade_rgb,
                         .76 + .24 * (1. - np.exp(-(grade_rgb - .76) / .24)))
    return 255. * REF.to_rgb(grade_rgb) - levels


def grade(frame, name, guard):
    if name == "neutral":
        return frame.astype(np.float32)
    # Keep the same geometrical plate and gently attenuate color at optics.
    change = grade_table(name)[frame, np.arange(3)]
    return frame + (1. - .19 * guard[..., None]) * change


def reference(master, alpha, hood, shoulder, door, guard, name, recipe, calibration=None):
    if name.startswith("light-"):
        profile = name.removeprefix("light-")
        return np.stack([grade(frame, profile, g).round().clip(0, 255).astype(np.uint8)
                         for frame, g in zip(master, guard, strict=True)])
    _, _, color, exposure = PALETTE[name]
    pigment = REF.to_linear(np.asarray(color, dtype=np.float32) / 255.)
    level = PIGMENT_LEVEL[name]
    if recipe == "contrast":
        # Lightness and spectral purity distinguish similar color families.
        if name == "ivory":
            level = 1.44
            pigment = .45 * pigment + .55 * pigment.max()
        elif name == "bronze":
            level = .58
        elif name == "orange":
            level = .92
    elif recipe == "calibrated":
        level = {"bronze": .52, "orange": .93, "rose": .83}.get(name, level)
    pigment *= level / pigment.max()
    output = np.empty_like(master)
    for i, source in enumerate(master):
        if calibration is not None:
            clearcoat, diffuse = calibration[i]
            luma = REF.to_linear(source.astype(np.float32) / 255.) @ REF.LUMA
            target = 255. * calibrated_material(name, pigment, luma, clearcoat, diffuse, REF)
            output[i] = np.rint(np.clip(source + alpha[i, ..., None] * (target - source), 0, 255)).astype(np.uint8)
            continue
        y, detail, line, broad, sky, rim = observe(source, alpha[i], hood[i], shoulder[i], i)
        broad *= (.96 + .20 * door[i]) / (1. + .18 * max(PIGMENT_LEVEL[name] - .65, 0))
        line = np.minimum(line * (.97 + .19 * shoulder[i]), .46 * y)
        diffuse = np.maximum(y - .54 * broad - .77 * line, 0.)
        diffuse = diffuse**1.095 * (.77 + .17 * REF.smoothstep(diffuse, .038, .21))
        diffuse = np.maximum(diffuse * (.66 + .34 * exposure) + .16 * np.minimum(detail, 0.), 0.)
        response = diffuse[..., None] * pigment + broad[..., None] * sky + line[..., None] * rim
        rgb = response.clip(0., 1.)
        target = 255. * (preserve_surface_contrast(rgb, y, pigment, REF)
                         if recipe == "contrast" else REF.to_rgb(rgb))
        edited = source + alpha[i, ..., None] * (target - source)
        output[i] = np.rint(np.clip(edited, 0, 255)).astype(np.uint8)
    return output


def latent(path):
    values = high.prior.masked.read_tensor(path)
    if values.shape != SHAPE or not np.isfinite(values).all():
        raise ValueError("Unexpected original H3 latent shape or nonfinite values")
    return values


def model_run(lanes, operation, items, invoke):
    def process(worker, jobs):
        result = []
        for key, source, folder in jobs:
            path, record = invoke(operation, source, folder, worker)
            if record["input_sha256"] != digest(source) or record["output_sha256"] != digest(path):
                raise ValueError(f"ModelArts receipt at {key} does not match its input and output")
            print(f"{operation} {key} on worker {worker}: {record['seconds']:.3f}s", flush=True)
            result.append((key, path, record))
        return result

    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        jobs = [pool.submit(process, worker, items[index::len(lanes)]) for index, worker in enumerate(lanes)]
        return {key: (path, record) for job in jobs for key, path, record in job.result()}


def fit_projection(neutral, paints, paint_gate, guard_gate, layer):
    """Learn one rank-three boundary correction for every order in the grid."""
    weight, bias, mean, scale, sha = layer

    def flatten(z):
        return np.moveaxis(z[0], 0, -1).reshape(-1, SHAPE[1]).astype(np.float64) * scale + mean

    g = (guard_gate * np.minimum(2.8 * paint_gate, 1.)).reshape(-1, 1).astype(np.float64)
    near = g[:, 0] > .025
    times = np.repeat(np.arange(SHAPE[2]), SHAPE[3] * SHAPE[4])
    training = near & (times % 4 != 2)
    testing = near & (times % 4 == 2)
    target = flatten(neutral)
    gram = np.zeros((SHAPE[1], SHAPE[1]))
    product = gram.copy()
    held = []
    for index, differences in enumerate(paints):
        z = flatten(neutral + paint_gate * differences)
        design = (z - target) * g
        desired = ((target - z) @ weight.T) * g
        if index % 3 == 1:
            held.append((design[testing], desired[testing]))
        else:
            gram += design[training].T @ design[training]
            product += design[training].T @ desired[training]
    damping = .035 * np.trace(gram) / len(gram) + 1e-9
    fit = np.linalg.solve(gram + np.eye(len(gram)) * damping, product).T
    u, s, vh = np.linalg.svd(fit, full_matrices=False)
    patch = (u[:, :3] * s[:3]) @ vh[:3]
    patch *= min(1., .034 * np.linalg.norm(weight) / max(np.linalg.norm(patch), 1e-12))
    validation_x = np.concatenate([x for x, _ in held])
    validation_y = np.concatenate([y for _, y in held])
    response = validation_x @ patch.T
    gain = np.clip(np.sum(response * validation_y) / max(np.sum(response**2), 1e-20), 0., 1.)
    patch *= gain
    if np.linalg.matrix_rank(patch) != 3:
        raise ValueError("No shared rank-three correction generalizes to held-out color and time")
    proof = {"projection": "post_quant_conv", "matrix_slice_sha256": sha, "rank": 3,
             "weight_relative_frobenius": float(np.linalg.norm(patch) / np.linalg.norm(weight)),
             "held_out_colors": [key for index, key in enumerate(PALETTE) if index % 3 == 1],
             "held_out_time_cells": list(range(2, SHAPE[2], 4)),
             "held_out_activation_rmse_before": float(np.sqrt(np.mean(validation_y**2))),
             "held_out_activation_rmse_after": float(np.sqrt(np.mean((validation_y - gain * response)**2))),
             "production_weight_written": False}
    equivalent_patch = np.linalg.solve(weight, patch)
    return (weight, scale, patch, equivalent_patch, g), proof


def apply_projection(anchor, changed, intervention):
    weight, scale, patch, equivalent_patch, gate = intervention
    def standard(difference):
        return np.moveaxis(difference[0], 0, -1).reshape(-1, SHAPE[1]).astype(np.float64) * scale

    # Apply the same private weights to both members of the pair. The
    # normalization mean and layer bias cancel in their activation difference.
    changed = np.asarray(changed, dtype=np.float32)
    x = standard(changed)
    expected = x @ weight.T + gate * (x @ patch.T)
    offset = (gate * (x @ equivalent_patch.T)) / scale
    tensor = changed + np.moveaxis(offset.reshape(*SHAPE[2:], SHAPE[1]), -1, 0)[None]
    tensor = np.asarray(tensor, np.float32)
    outside = np.broadcast_to(gate.reshape(1, 1, *SHAPE[2:]) == 0., SHAPE)
    transmitted = anchor + tensor
    error = float(np.max(np.abs(standard(transmitted-anchor) @ weight.T - expected)))
    if not np.array_equal(tensor[outside], changed[outside]) or error > 1e-5:
        raise ArithmeticError(f"Isolated projection fails equivalent forward pass, max error {error:.3g}")
    return transmitted, error


def reconstruct(raw, decoded_neutral, source, alpha, flow, guard, profile):
    decoded_delta = high.read(raw).astype(np.float32) - decoded_neutral
    plate = np.stack([grade(frame, profile, g) for frame, g in zip(source, guard, strict=True)])
    material = decoded_delta - (plate - source)
    tracked = REF.stabilize_difference(material, alpha, flow)
    result = plate + alpha[..., None] * tracked
    return np.rint(result.clip(0, 255)).astype(np.uint8)


def run(work, select, workers, prepare_only, recipe, reuse_light_basis):
    started = time.monotonic()
    cv2.setNumThreads(2)
    work.mkdir(parents=True, exist_ok=True)
    recipe_file = work / "recipe.json"
    calibration = None
    calibration_hash = None
    if recipe == "calibrated":
        previous_trial = json.loads((COAT_CALIBRATION / "lineage.json").read_text())
        calibration_hash = digest(COAT_CALIBRATION / "red.mp4")
        if (previous_trial["master_sha256"] != MASTER_SHA256
                or previous_trial["selected_picture_sha256"] != calibration_hash
                or previous_trial["prior_reflection_rank_three"]["rank"] != 3):
            raise ValueError("The clearcoat calibration must be the verified same-master red result")
    recipe_value = {"material_recipe": recipe}
    if calibration_hash:
        recipe_value["clearcoat_calibration_sha256"] = calibration_hash
    if recipe_file.exists() and json.loads(recipe_file.read_text()) != recipe_value:
        raise ValueError("Choose a new work directory for a different material recipe")
    dump(recipe_file, recipe_value)
    order_document = json.loads((FRESH / "orders.json").read_text())
    rows = order_document["orders"]
    if order_document["master_sha256"] != MASTER_SHA256 or order_rows() != rows:
        raise ValueError("The bound order list does not match the prescribed same-source grid")
    active = [row for row in rows if int(row["id"].split("-")[-1]) in select]
    dump(work / "orders.json", order_document)
    budget = stock_budget()
    snapshots = {worker: state(worker) for worker in workers}
    eligible = [worker for worker, status in snapshots.items()
                if not status["busy"] and len(status["free"]) == 2
                and min(status["free"]) >= budget["encode_required_free_bytes"]]
    if not eligible:
        raise RuntimeError("No research worker can fit the verified stock H3 VAE")
    pids = snapshots[eligible[0]]["pids"]
    if any(record["pids"] != pids for record in snapshots.values()):
        raise RuntimeError("Resident worker state changed during dispatch")

    def invoke(operation, source, folder, worker):
        result = folder / ("code.latent" if operation == "encode" else "hero.mp4")
        if result.is_file() and (folder / f"{operation}.json").is_file():
            return high.ref.vae_job(operation, source, folder, worker)
        for delay in (0, 2, 4):
            time.sleep(delay)
            try:
                return bounded_vae(operation, source, folder, worker, pids, budget)
            except RuntimeError as error:
                if "preflight" not in str(error):
                    raise
        raise RuntimeError(f"Worker {worker} no longer fits the isolated VAE job")

    master, alpha, hood, shoulder, door, guard = setup_source()
    if calibration_hash:
        calibration_frames = high.read(COAT_CALIBRATION / "red.mp4")
        calibration = [coat_parts(frame, source, REF.to_linear(source.astype(np.float32) / 255.) @ REF.LUMA, REF)
                       for frame, source in zip(calibration_frames, master, strict=True)]
    names = ["neutral", *PALETTE, *(f"light-{key}" for key in PROFILES if key != "neutral")]

    def stage(key):
        folder = work / "basis" / key
        folder.mkdir(parents=True, exist_ok=True)
        staged = folder / "reference.mp4"
        if reuse_light_basis and (key == "neutral" or key.startswith("light-")):
            donor = reuse_light_basis / "basis" / key
            for filename in ("reference.mp4", "code.latent", "encode.json"):
                if not (folder / filename).is_file():
                    shutil.copyfile(donor / filename, folder / filename)
        if not staged.is_file():
            pixels = master if key == "neutral" else reference(master, alpha, hood, shoulder, door, guard,
                                                               key, recipe, calibration)
            high.output(staged, pixels, 0, tail=14)
        return key, staged, folder

    with ThreadPoolExecutor(max_workers=2) as pool:
        sources = list(pool.map(stage, names))
    encodes = model_run(eligible, "encode", sources, invoke)
    codes = {key: latent(path) for key, (path, _) in encodes.items()}
    neutral = codes["neutral"]
    neutral_folder = work / "basis" / "neutral-decode"
    if reuse_light_basis and not neutral_folder.exists():
        shutil.copytree(reuse_light_basis / "basis" / "neutral-decode", neutral_folder)
    matched_neutral = model_run(eligible, "decode", [("neutral", encodes["neutral"][0], neutral_folder)], invoke)
    dump(work / "basis.json", {"master_sha256": MASTER_SHA256, "modelarts": snapshots,
                               "encodes": {key: record for key, (_, record) in encodes.items()},
                               "neutral_decode": matched_neutral["neutral"][1]})
    if prepare_only:
        return
    paint_gate = projected(alpha, 15)
    guard_gate = projected(guard, 7)
    colors = {key: codes[key] - neutral for key in PALETTE}
    lights = {"neutral": np.zeros_like(neutral), **{key: codes[f"light-{key}"] - neutral
                                                    for key in PROFILES if key != "neutral"}}
    layer = projection(FRESH)
    adapted, shared = fit_projection(neutral, list(colors.values()), paint_gate, guard_gate, layer)
    dump(work / "projection.json", shared)
    staged = []
    errors = {}
    for row in active:
        key = row["id"]
        folder = work / "model" / key
        folder.mkdir(parents=True, exist_ok=True)
        # Change the pigment through the scope; use the same light direction
        # on paint and scene with an exposure-dependent material interaction.
        gain = np.clip(PROFILES[row["light_id"]][3] ** .24, .94, 1.06)
        old = neutral + lights[row["light_id"]]
        edited, error = apply_projection(old, gain * paint_gate * colors[row["paint_id"]], adapted)
        path = folder / "edited.latent"
        save_latent(path, edited)
        errors[key] = error
        staged.append((key, path, folder))
    outputs = model_run(eligible, "decode", staged, invoke)
    decoded_neutral = high.read(matched_neutral["neutral"][0]).astype(np.float32)
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(MASTER)))
    out = work / "decoded"
    out.mkdir(exist_ok=True)
    book = out / "receipts.json"
    previous = json.loads(book.read_text())["orders"] if book.exists() else []
    by_id = {entry["id"]: entry for entry in previous}
    method_sha = hashlib.sha256(b"".join(bytes.fromhex(digest(HERE / name))
                                for name in ("render.py", "material_curve.py", "coat_model.py"))
                                + json.dumps(recipe_value, sort_keys=True).encode()).hexdigest()

    def finish(row):
        key = row["id"]
        model_path, record = outputs[key]
        output = out / f"{key}.mp4"
        previous = by_id.get(key)
        if previous and record == previous["vae_decode"] and previous["method_sha256"] == method_sha:
            if previous["source_sha256"] != digest(output):
                raise ValueError(f"Output {key} differs from its receipt")
            return previous
        frames = reconstruct(model_path, decoded_neutral, master, alpha, flows, guard, row["light_id"])
        high.output(output, frames, 8)
        print(f"compose {key} using the tracked decoded residual", flush=True)
        return row | {"source_sha256": digest(output), "edited_latent_sha256": record["input_sha256"],
                      "vae_decode": record, "projection_equivalent_abs_max": errors[key],
                      "method_sha256": method_sha}

    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(finish, active):
            by_id[result["id"]] = result
    if any(entry["method_sha256"] != method_sha for entry in by_id.values()):
        raise ValueError("The grid contains different versions of its shared method")
    dump(book, {"master_sha256": MASTER_SHA256, "text_to_video_calls": 0,
                "main_model_denoising_steps": 0, "original_h3_vae_native_shape": SHAPE,
                "weight_guard": shared, "basis_receipt_sha256": digest(work / "basis.json"),
                "resident_processes_unchanged": state(eligible[0])["pids"] == pids,
                "ordered_projection": "one isolated rank-three matrix across all orders",
                "material_recipe": recipe,
                "clearcoat_calibration_sha256": calibration_hash,
                "whole_scene_finish": "common optical grade outside paint; paired native VAE residual inside paint",
                "orders": [by_id[key] for key in sorted(by_id)],
                "elapsed_wall_seconds": round(time.monotonic() - started, 3)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, nargs="+", choices=(2, 3, 4), default=[2, 4])
    cli.add_argument("--ids", type=int, nargs="+", choices=range(1, 101))
    cli.add_argument("--material", choices=("layered", "contrast", "calibrated"), default="layered")
    cli.add_argument("--reuse-light-basis", type=Path)
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--full", action="store_true")
    scope.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    run(args.out.resolve(), range(1, 101) if args.full else args.ids or PILOT,
        tuple(dict.fromkeys(args.workers)), args.prepare_only, args.material, args.reuse_light_basis)


if __name__ == "__main__":
    main()
