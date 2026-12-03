"""Reduce excess H3 ridge grain without repeating the weather model jobs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from deliver_batch import control, measure
from prepare import RUNTIME, digest, dump
from run import delivery, high, part_picture
from scene import draw_comparison


def details(image):
    return image - cv2.GaussianBlur(image, (0, 0), 1.15)


def run(work):
    cv2.setNumThreads(2)
    pilot = work / "npu-runs/pilot"
    proof = json.loads((pilot / "result.json").read_text())
    row = next(item for item in proof["rows"] if item["id"] == "mist-072")
    track = pilot / "hypit"
    mother = json.loads((track / "mother.json").read_text())
    master_input = track / mother["run"] / "sized-master.mp4"
    master = high.read(master_input)
    guide, alpha, guards, _ = control(work / "guides/mist-072/controls.npz", master, digest(master_input))
    base = pilot / "native/base-decode/hero.mp4"
    edited = pilot / "native/mist-072/decode/hero.mp4"
    if (digest(base) != proof["mother_vae_decode"]["output_sha256"]
            or digest(edited) != row["model_vae_decode"]["output_sha256"]
            or digest(pilot / "delivery/mist-072.mp4") != row["hypit"]["file_sha256"]):
        raise ValueError("The original H3 and Hypit inputs changed since the verified thick mist pilot.")
    native = high.read(edited).astype(np.float32) - high.read(base)
    baseline = part_picture(master, alpha, native)
    target_change = (guide.astype(np.float32) - master).mean(axis=-1)
    protection = alpha > .6
    # Thicker atmosphere should suppress pre-existing rocky high frequencies.
    # Leave preserved pixels and the original model's broad veil untouched.
    gate = np.clip((target_change - 22.) / 30., 0., 1.) * protection
    output = baseline.copy()
    for index, (picture, desired, weight) in enumerate(zip(baseline, guide, gate, strict=True)):
        source = picture.astype(np.float32)
        residual = details(desired.astype(np.float32)) - details(source)
        corrected = source + .55 * weight[..., None] * np.clip(residual, -13., 13.)
        output[index] = np.rint(np.clip(corrected, 0., 255.)).astype(np.uint8)
    if np.any(output[alpha == 0] != baseline[alpha == 0]):
        raise ValueError("The grain correction escaped the tracked far-region support.")
    destination = work / "fog-detail"
    destination.mkdir(exist_ok=True, parents=True)
    movie = destination / "mist-refined.mp4"
    high.output(movie, output, 0)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    audio = (track / mother["run"] / "continuous-audio.m4a", mother["audio"])
    attempt = delivery.group_build(track, "fog-detail", {"mist-refined": movie}, {"mist-refined": digest(movie)},
                                   ffmpeg, ffprobe, 2, 1, audio, mother["master_frame_hashes"])
    file = delivery.verified_output(track / attempt["run"], attempt["outputs"][0])
    shutil.copyfile(file, destination / "delivered.mp4")
    full_master = high.read(pilot / "delivery/master.mp4")
    actual = high.read(file)
    baseline = high.read(pilot / "delivery/mist-072.mp4")
    early = (gate[:24] > .28) & (master[:24].mean(axis=-1) < 105.)
    magnitudes = []
    for arm in (baseline, actual):
        values = []
        for i, mask in enumerate(early):
            if mask.any():
                error = details(arm[i].astype(np.float32)) - details(guide[i].astype(np.float32))
                values.append(float(np.abs(error)[mask].mean()))
        magnitudes.append(float(np.median(values)))
    controls = measure(full_master, actual, guide, alpha, guards)
    new = attempt["outputs"][0]
    dump(destination/"ablation.json", {"slope_test_frames": len(values), "new_modelarts_jobs": 0,
         "slope_rgb_highpass_mae_original_refined": magnitudes, "technical_checks": controls,
         "before_file_sha256": row["hypit"]["file_sha256"], "refined_file_sha256": new["file_sha256"],
         "hypit_build": attempt["build"], "refined_hypit": new,
         "frozen_pilot_result_sha256": digest(pilot / "result.json"),
         "scope": "Refines the same mist order after original H3 VAE reconstruction. Measured only on the high veiling area."})
    draw_comparison(destination / "ridge-comparison.jpg",
                    {"目标雾纹理": guide, "现有 Hypit 成片": baseline, "颗粒控制 Hypit 成片": actual},
                    [0, 6, 12, 23], (0, 56, 300, 173))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME/"replacement-weather-batch")
    run(cli.parse_args().work.resolve())
