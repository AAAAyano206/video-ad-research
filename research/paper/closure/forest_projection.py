"""Measure decoder-entry rank on one independently selected forest shot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / ".runtime/transfer-validation/paint/forest-9208-v2"
WORK = ROOT / ".runtime/three-paper-closure/paint/forest-rank"
RANKS = (0, 1, 3, 6)

sys.path.insert(0, str(ROOT / "research/transfer-validation/paint"))
import forest
import repair
from edit_batch import projection


def load(path):
    return json.loads(path.read_text())


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def verified_inputs():
    cv2.setNumThreads(1)
    preflight = load(ARCHIVE / "preflight.json")
    forest.demand_hash(forest.MOTHER, preflight["source_h3_sha256"])
    forest.demand_hash(forest.REFERENCE, preflight["archive_full_replay_sha256"])
    for key in ("neutral", "guide"):
        evidence = load(ARCHIVE / f"{key}-encode/receipt.json")
        forest.demand_hash(ARCHIVE / f"{key}-input.mp4", evidence["input_sha256"])
        forest.demand_hash(ARCHIVE / f"{key}-encode/code.latent", evidence["output_sha256"])
    before = load(ARCHIVE / "neutral-decode/receipt.json")
    forest.demand_hash(ARCHIVE / "neutral-encode/code.latent", before["input_sha256"])
    forest.demand_hash(ARCHIVE / "neutral-decode/hero.mp4", before["output_sha256"])
    source, reference = [forest.read(path) for path in (forest.MOTHER, forest.REFERENCE)]
    guide, alpha, guard, _, _ = forest.make_support(source, reference)
    return source, guide, alpha, guard


def prepare():
    _, _, alpha, _ = verified_inputs()
    z0, zg = [forest.read_crop_latent(ARCHIVE / f"{name}-encode/code.latent") for name in ("neutral", "guide")]
    weight, _, _, scale, fingerprint = projection(forest.FRESH)
    scope = forest.cut(alpha, pad=True)
    _, channels, times, height, width = z0.shape
    frames = [min(forest.COUNT - 1, 17 * (i // 5) + 4 * (i % 5)) for i in range(times)]

    def projected(size):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        planes = [cv2.resize(cv2.dilate(scope[i], kernel), (width, height),
                             interpolation=cv2.INTER_AREA) for i in frames]
        return forest.smooth(np.stack(planes), .012, .63)[None, None]

    region = projected(11)
    gate = np.clip(1.17 * region - 1.05 * projected(3), 0., .93).reshape(-1, 1)
    delta = region * (zg - z0)

    def activation(values):
        return np.moveaxis(values[0], 0, -1).reshape(-1, channels).astype(np.float64) * scale

    paint = activation(delta)
    design = paint * gate
    desired = -(paint @ weight.T) * gate
    usable = gate[:, 0] > .08
    slot = np.repeat(np.arange(times), height * width)
    held = usable & (slot % 4 == 2)
    train = usable & ~held
    features, target = design[train], desired[train]
    gram = features.T @ features
    lam = .035 * np.trace(gram) / channels + 1.e-9
    coef = np.linalg.solve(gram + lam * np.eye(channels), features.T @ target).T
    u, s, v = np.linalg.svd(coef, full_matrices=False)
    blocked = np.broadcast_to(region == 0, z0.shape)
    archive_rank_three = load(ARCHIVE / "isolated-decode/receipt.json")
    forest.demand_hash(ARCHIVE / "isolated-paint-rank3.latent", archive_rank_three["input_sha256"])
    forest.demand_hash(ARCHIVE / "isolated-decode/hero.mp4", archive_rank_three["output_sha256"])
    report = {"ranks": {}, "native_projection_sha256": fingerprint, "shape": list(z0.shape),
              "held_slots": sorted(set(slot[held].tolist())), "held_cells": int(held.sum()),
              "train_cells": int(train.sum()), "zero_rmse": float(np.sqrt(np.mean(desired[held]**2)))}
    for rank in RANKS:
        patch = (u[:, :rank] * s[:rank]) @ v[:rank]
        patch *= min(1., .034 * np.linalg.norm(weight) / max(np.linalg.norm(patch), 1.e-12))
        offset = (design @ np.linalg.solve(weight, patch).T) / scale
        edited = z0 + (delta + np.moveaxis(offset.reshape(times, height, width, channels), -1, 0)[None]).astype(np.float32)
        prediction = design @ patch.T
        error = float(np.max(np.abs(activation(edited - z0) @ weight.T - (paint @ weight.T + prediction))))
        if error > 1.e-5 or np.any(edited[blocked] != z0[blocked]):
            raise ValueError(f"rank {rank} violated the frozen projection equivalence or paint support")
        directory = WORK / f"rank-{rank}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "input.latent"
        forest.write_crop_latent(path, edited)
        if rank == 3:
            strength_error = float(np.max(np.abs(edited - forest.read_crop_latent(ARCHIVE / "isolated-paint-rank3.latent"))))
            if strength_error > 3.e-7:
                raise ValueError(f"rank three does not replay existing original H3 input: {strength_error}")
        else:
            strength_error = None
        report["ranks"][str(rank)] = {
            "held_activation_rmse": float(np.sqrt(np.mean((desired[held] - prediction[held])**2))),
            "weight_relative_frobenius": float(np.linalg.norm(patch) / np.linalg.norm(weight)),
            "projection_equivalence_error": error, "input_sha256": forest.digest(path),
            "archive_rank_3_max_abs_error": strength_error, "outside_support_changed": 0,
        }
    save(WORK / "prepare.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def decode():
    prepared = load(WORK / "prepare.json")
    for rank in RANKS:
        if rank == 3:
            continue
        target = WORK / f"rank-{rank}"
        inp = target / "input.latent"
        forest.demand_hash(inp, prepared["ranks"][str(rank)]["input_sha256"])
        if not (target / "native/receipt.json").exists():
            subprocess.run(
                [sys.executable, forest.CPU, "decode", inp, "--out", target / "native",
                 "--width", str(forest.CPU_W), "--height", str(forest.CPU_H),
                 "--frames", str(forest.COUNT), "--matrix", "dequant", "--timeout", "300"],
                timeout=340, check=True, stdout=subprocess.DEVNULL,
            )
        proof = load(target / "native/receipt.json")
        forest.demand_hash(inp, proof["input_sha256"])
        forest.demand_hash(target / "native/hero.mp4", proof["output_sha256"])
        if not (proof["resident_processes_unchanged"] and proof["checkpoint_disk_identity_unchanged"]
                and not proof["production_weight_written"] and proof["worker_queue_submissions"] == 0):
            raise RuntimeError("Isolated CPU VAE production check failed")
        print(f"rank {rank} finished in {proof['seconds']:.3f} s", flush=True)


def compose(native, neutral, source, guide, alpha, guard):
    box = forest.from_cpu(native).astype(np.float32) - neutral
    residual = np.zeros(source.shape, np.float32)
    for index, frame in enumerate(box):
        residual[index, forest.UPPER:forest.UPPER + forest.CROP_H] = cv2.resize(
            frame, (forest.WIDTH, forest.CROP_H), interpolation=cv2.INTER_LINEAR,
        )
    weight = np.minimum(1., 1.46 * alpha) * (1. - guard)
    base = np.rint(np.clip(source + weight[..., None] * residual, 0., 255.)).astype(np.uint8)
    target_error = guide.astype(np.float32) - base
    chroma = target_error - (target_error @ forest.LUMA)[..., None]
    cap = np.minimum(1., 45. / np.maximum(.78 * np.max(np.abs(chroma), axis=-1), 1.e-6))
    shift = (.78 * cap * np.minimum(1., 1.26 * alpha) * (1. - guard))[..., None] * chroma
    room = np.where(shift >= 0., 249. - base, base)
    gamut = np.minimum(1., np.min(np.maximum(room, 0.) / np.maximum(np.abs(shift), 1.e-6), axis=-1))
    local = np.rint(np.clip(base + shift * gamut[..., None], 0., 255.)).astype(np.uint8)
    entry, _ = repair.anchor_newly_visible(local, source, guide, alpha, guard)
    smooth, _, _ = repair.temporal(entry, source, guide, alpha, guard)
    final, _ = repair.spare_entry_jerk(smooth, source, guide, alpha, guard)
    if np.any(final[alpha == 0] != source[alpha == 0]):
        raise ValueError("Common forest finishing changed protected pre-encode pixels")
    return local, final


def measure():
    start = time.monotonic()
    source, guide, alpha, guard = verified_inputs()
    neutral = forest.from_cpu(ARCHIVE / "neutral-decode/hero.mp4").astype(np.float32)
    evidence = load(WORK / "prepare.json")
    inputs, decoded = {}, {}
    stages = []
    for rank in RANKS:
        directory = ARCHIVE / "isolated-decode" if rank == 3 else WORK / f"rank-{rank}/native"
        receipt = load(directory / "receipt.json")
        clip = directory / "hero.mp4"
        forest.demand_hash(clip, receipt["output_sha256"])
        if rank != 3 and receipt["input_sha256"] != evidence["ranks"][str(rank)]["input_sha256"]:
            raise ValueError("Compare the verified latent inputs only")
        if rank == 3 and evidence["ranks"]["3"]["archive_rank_3_max_abs_error"] > 3.e-7:
            raise ValueError("The reused original H3 rank-three arm does not match its reconstruction")
        decoded[str(rank)] = {name: receipt[name] for name in
                              ("seconds", "load_seconds", "decode_seconds", "max_sampled_gib_rss", "headroom_before_gib",
                               "input_sha256", "output_sha256", "cache_hit", "resident_processes_unchanged",
                               "production_weight_written", "worker_queue_submissions",
                               "checkpoint_disk_identity_unchanged", "checkpoint_header_sha256")}
        local, final = compose(clip, neutral, source, guide, alpha, guard)
        inputs[str(rank)] = {"untracked_entry": forest.metrics(source, local, guide, alpha, guard),
                             "same_tracked_entry": forest.metrics(source, final, guide, alpha, guard)}
        stages.append(final)
    mother = WORK / "matched-mother.mp4"
    repair.normalized_master(mother, source)
    destination = WORK / "rank-group"
    if destination.exists():
        raise FileExistsError("Use a fresh rank-group workspace to avoid stale Hypit output")
    destination.mkdir()
    try:
        videos, ledger = forest.delivery(mother, stages, destination, crf=0)
    finally:
        project = destination / "hypit"
        runtime = project / "runtime.json"
        if runtime.is_file():
            subprocess.run([ROOT / "hypit-upstream-main/hypit", "runtime", "down", "--runtime",
                            runtime, "--json"], cwd=project, timeout=30, check=True, capture_output=True)
    anchor = forest.read(videos[0])
    outputs = {}
    for rank, path in zip(RANKS, videos[1:], strict=True):
        measured = forest.metrics(anchor, forest.read(path), guide, alpha, guard)
        outputs[str(rank)] = {"actual_hypit_metrics": measured, "frozen_gates": forest.numeric_gate(measured),
                              "output_sha256": forest.digest(path), "delivery_file_bytes": path.stat().st_size,
                              "local_artifact": str(path.relative_to(ROOT))}
    report = {
        "evidence": evidence, "native_decode_receipts": decoded, "precodec_metrics": inputs,
        "hypit_outputs": outputs, "hypit_build_ids": [entry["build_id"] for entry in ledger["hypit_builds"]],
        "hypit_pcm": ledger["audio"], "hypit_crf": 0, "local_stage_and_hypit_wall_s": time.monotonic() - start,
        "new_main_model_calls": 0, "new_npu_jobs": 0,
        "new_h3_vae_cpu_decodes": len([rank for rank in RANKS if rank != 3]),
        "reused_original_h3_cpu_outputs": ["neutral", "rank-3"],
    }
    save(HERE / "forest-projection.json", report)
    print(json.dumps(outputs, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "decode", "measure"))
    globals()[parser.parse_args().phase]()
