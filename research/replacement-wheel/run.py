"""Edit a tracked part in the original H3 latent space and deliver through Hypit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paint-grid"))
from render import FRESH, MASTER, MASTER_SHA256, SHAPE, apply_projection, digest, dump, high, latent
from render import model_run, projected, projection, save_latent
from native_vae_budget import bounded_vae, state, stock_budget

SIZE = (high.N, high.H, high.W)
FROZEN_MASTER = (MASTER, MASTER_SHA256)
DELIVERY = importlib.util.spec_from_file_location("part_hypit", HERE.parent / "paint-grid/delivery.py")
delivery = importlib.util.module_from_spec(DELIVERY)
DELIVERY.loader.exec_module(delivery)


def prepare_master(work, master=FROZEN_MASTER):
    path, fingerprint = master
    if digest(path) != fingerprint:
        raise ValueError("The frozen original H3 master has changed.")
    build = work / "hypit"
    build.mkdir(parents=True, exist_ok=True)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg and ffprobe are required for native Hypit delivery.")
    original = delivery.group_build(build, "mother", {"master": path}, {"master": fingerprint},
                                    ffmpeg, ffprobe, 2, 1, None, None)
    master_path = build / original["run"] / "sized-master.mp4"
    sound = (build / original["run"] / "continuous-audio.m4a", original["audio"])
    return master_path, original, sound


def locked_projection(base, difference, scope, border, layer):
    """Fit a rank-three response that pulls boundary cells toward the original."""
    weight, _bias, _mean, scale, weight_sha = layer
    delta = np.moveaxis((scope * difference)[0], 0, -1).reshape(-1, SHAPE[1]).astype(np.float64) * scale
    gate = border.reshape(-1, 1).astype(np.float64)
    active = gate[:, 0] > .08
    temporal = np.repeat(np.arange(SHAPE[2]), SHAPE[3] * SHAPE[4])
    validation = active & (temporal % 4 == 2)
    training = active & ~validation
    if min(np.count_nonzero(training), np.count_nonzero(validation)) < 6:
        raise ValueError("The tracked boundary is too small to validate an isolated weight fit.")
    design = delta * gate
    observed = delta @ weight.T
    desired = -gate * observed
    gram = design[training].T @ design[training]
    damping = .035 * np.trace(gram) / SHAPE[1] + 1e-9
    target = design[training].T @ desired[training]
    fit = np.linalg.solve(gram + np.eye(SHAPE[1]) * damping, target).T
    left, values, right = np.linalg.svd(fit, full_matrices=False)
    patch = (left[:, :3] * values[:3]) @ right[:3]
    patch *= min(1., .034 * np.linalg.norm(weight) / max(np.linalg.norm(patch), 1e-12))
    correction = design[validation] @ patch.T
    unpatched = desired[validation]
    after = float(np.sqrt(np.mean((unpatched - correction) ** 2)))
    before = float(np.sqrt(np.mean(unpatched ** 2)))
    if not after < before or np.linalg.matrix_rank(patch) != 3:
        raise ValueError("The temporary projection does not improve its held-out boundary target.")
    applied, error = apply_projection(base, scope * difference, (weight, scale, patch, np.linalg.solve(weight, patch), gate))
    return applied, {
        "projection": "post_quant_conv", "rank": 3, "matrix_slice_sha256": weight_sha,
        "production_weight_written": False, "heldout_activation_rmse_before": before,
        "heldout_activation_rmse_after": after, "heldout_cells": int(validation.sum()),
        "training_cells": int(training.sum()), "equivalent_forward_max_abs_error": error,
        "relative_weight_frobenius_change": float(np.linalg.norm(patch) / np.linalg.norm(weight)),
    }


def selected_workers(budget, candidates=(2, 4)):
    observed = {worker: state(worker) for worker in candidates}
    available = [key for key, value in observed.items() if not value["busy"] and len(value["free"]) == 2
                 and min(value["free"]) >= budget["encode_required_free_bytes"]]
    if not available:
        raise RuntimeError("No original H3 research worker meets its isolated tiled memory budget.")
    process_ids = observed[available[0]]["pids"]
    if any(row["pids"] != process_ids for row in observed.values()):
        raise RuntimeError("The original worker processes changed during checks.")
    return available, process_ids


def native_part(work, original, references, matte, *, strength, master_sha=MASTER_SHA256, preferred_worker=None):
    if matte.shape != SIZE or not np.isfinite(matte).all() or matte.min() < 0 or matte.max() > 1:
        raise ValueError("The tracked part matte must align to the entire frozen original H3 shot.")
    budget = stock_budget()
    workers, processes = selected_workers(budget, (preferred_worker,) if preferred_worker else (2, 4))

    def invoke(operation, path, folder, worker):
        return bounded_vae(operation, path, folder, worker, processes, budget)

    files = []
    for key, frames in {"original": original, **references}.items():
        folder = work / "native" / key
        folder.mkdir(parents=True, exist_ok=True)
        prepared = folder / "reference.mp4"
        high.output(prepared, frames, 0, tail=14)
        files.append((key, prepared, folder))
    encoded = model_run(workers, "encode", files, invoke)
    base = latent(encoded["original"][0])
    base_path = encoded["original"][0]
    scope = projected(matte, 25)
    core = projected(matte, 3)
    border = np.clip(1.22 * scope - 1.20 * core, 0., .93).astype(np.float32)
    layer = projection(FRESH)
    jobs = [("original", base_path, work / "native" / "original" / "decode")]
    weight_evidence = {}
    outside = np.broadcast_to(scope == 0., SHAPE)
    for key in references:
        folder = work / "native" / key
        difference = strength * (latent(encoded[key][0]) - base)
        guarded, weight_evidence[key] = locked_projection(base, difference, scope, border, layer)
        for label, variation in (("latent-only", base + scope * difference), ("isolated", guarded)):
            if not np.array_equal(variation[outside], base[outside]):
                raise ValueError("The part edit changed cells outside its permitted latent scope.")
            saved = folder / f"{label}.latent"
            save_latent(saved, variation)
            jobs.append((f"{key}-{label}", saved, folder / label))
    decoded = model_run(workers, "decode", jobs, invoke)
    unchanged = state(workers[0])["pids"] == processes
    if not unchanged:
        raise RuntimeError("Original H3 resident processes changed across this experiment.")
    proof = {"master_sha256": master_sha, "original_h3_vae_native_shape": SHAPE,
             "native_resolution": [high.W, high.H], "variant_text_to_video_calls": 0,
             "main_model_denoising_steps": 0, "resident_processes_unchanged": unchanged,
             "strength": strength, "weight_interventions": weight_evidence,
             "encodes": {key: rows[1] for key, rows in encoded.items()},
             "decodes": {key: rows[1] for key, rows in decoded.items()},
             "latent_changed_cells_outside_support": 0}
    dump(work / "native.json", proof)
    neutral = high.read(decoded["original"][0]).astype(np.float32)
    return {key: high.read(row[0]).astype(np.float32) - neutral
            for key, row in decoded.items() if key != "original"}


def part_picture(original, matte, native_delta, guide=None, detail=0.):
    delta = native_delta.copy()
    if guide is not None and detail:
        # Keep the native VAE's broad change. The matched reference carries
        # only the narrow spoke detail that was lost during compression.
        correction = guide.astype(np.float32) - original - delta
        delta += detail * np.stack([frame - cv2.GaussianBlur(frame, (0, 0), 1.4) for frame in correction])
    edited = np.rint((original + matte[..., None] * delta).clip(0, 255)).astype(np.uint8)
    if not np.array_equal(edited[matte == 0], original[matte == 0]):
        raise ValueError("The replacement changed protected pixels before final encoding.")
    return edited


def deliver(work, source, output, master=FROZEN_MASTER):
    native_receipt = work / "native.json"
    model = json.loads(native_receipt.read_text())
    candidate = json.loads((work / "candidates.json").read_text()).get(source.stem, {})
    expected = digest(source)
    if (model["master_sha256"] != master[1] or not model["resident_processes_unchanged"]
            or candidate.get("sha256") != expected or candidate.get("native_decode") not in model["decodes"]):
        raise ValueError("The target does not match a registered original H3 reconstruction.")
    build = work / "hypit"
    _, mother, sound = prepare_master(work, master)
    key = "replacement"
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    result = delivery.group_build(build, output.name, {key: source}, {key: expected}, ffmpeg, ffprobe, 2, 1,
                                  sound, mother["master_frame_hashes"])
    original, edited = mother["outputs"][0], result["outputs"][0]
    if edited["original_input_sha256"] != expected or original["original_input_sha256"] != master[1]:
        raise ArithmeticError("Unexpected master or part source at Hypit.")
    output.mkdir(parents=True, exist_ok=True)
    for row, record in ((original, mother), (edited, result)):
        src = delivery.verified_output(build / record["run"], row)
        shutil.copyfile(src, output / row["file"])
        delivery.require_hash(output / row["file"], row["file_sha256"])
    receipt = {"scope": "one actual same-shot part replacement and its original Hypit comparison",
               "original_master_sha256": master[1], "master": original, "variant": edited,
               "timeline": delivery.TIMELINE, "hypit_builds": [mother["build"], result["build"]],
               "hypit_local_operations": mother["build"]["local_operations"] + result["build"]["local_operations"],
               "hypit_external_provider_requests": 0, "audio": mother["audio"],
               "native_receipt_sha256": digest(native_receipt), "candidate": candidate}
    dump(output / "delivery.json", receipt)
    return receipt


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--work", type=Path, required=True)
    stage = arguments.add_mutually_exclusive_group(required=True)
    stage.add_argument("--prepare-master", action="store_true")
    stage.add_argument("--wheel", action="store_true")
    stage.add_argument("--publish-source", type=Path)
    arguments.add_argument("--poses", type=Path)
    arguments.add_argument("--mattes", type=Path)
    arguments.add_argument("--motion", type=Path)
    arguments.add_argument("--output-name", default="delivery")
    arguments.add_argument("--strength", type=float, default=1.13)
    arguments.add_argument("--detail", type=float, default=.72)
    opts = arguments.parse_args()
    cv2.setNumThreads(2)
    work = opts.work.resolve()
    if opts.prepare_master:
        print(prepare_master(work)[0])
    elif opts.publish_source:
        deliver(work, opts.publish_source.resolve(), work / opts.output_name)
    else:
        if not (opts.poses and opts.mattes and opts.motion):
            arguments.error("--wheel requires --poses, --mattes and --motion")
        if not 0. <= opts.detail <= 1. or not 0. < opts.strength <= 1.5:
            arguments.error("The wheel experiment requires a bounded native edit and detail share.")
        from guide import render_wheels
        plate = high.read(prepare_master(work)[0])
        guide, matte, guide_proof = render_wheels(plate, opts.poses, opts.mattes, opts.motion)
        high.output(work / "guide.mp4", guide, 0)
        dump(work / "guide.json", guide_proof | {"guide_sha256": digest(work / "guide.mp4")})
        native = native_part(work, plate, {"wheels": guide}, matte, strength=opts.strength)
        arms = {"latent-only": ("wheels-latent-only", 0.),
                "isolated": ("wheels-isolated", 0.), "rim-detail": ("wheels-isolated", opts.detail)}
        for name, (control, detail) in arms.items():
            target = work / f"{name}.mp4"
            high.output(target, part_picture(plate, matte, native[control], guide, detail), 0)
        dump(work / "candidates.json", {key: {"sha256": digest(work / f"{key}.mp4"),
                                             "native_decode": value[0], "highpass_guide_share": value[1]}
                                        for key, value in arms.items()})


if __name__ == "__main__":
    main()
