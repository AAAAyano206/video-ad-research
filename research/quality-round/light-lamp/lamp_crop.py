"""Run the same tail-lamp case through a bounded ModelArts CPU original H3 crop."""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys

import cv2
import numpy as np

from experiment import (FRESH, ROOT, high, GATES, digest, dump, projection, prepare, perform_hypit,
                        report_images, lamp_metrics, compose)

X0, Y0, CROP_W, CROP_H = 256, 144, 320, 240
CPU_W, CPU_H = 256, 192
START, COUNT = 14, 107
RUNNER = ROOT / "research/quality-round/cpu-vae/run.py"


def bounds(wa):
    support = wa > .022
    ti, yi, xi = np.where(support)
    if (ti.min() < START or ti.max() >= START + COUNT or xi.min() < X0 or xi.max() >= X0 + CROP_W
            or yi.min() < Y0 or yi.max() >= Y0 + CROP_H):
        raise ValueError("The active source ROI does not fit the isolated crop")
    return ti.min().item(), ti.max().item()


def cut(full, dim=(CPU_W, CPU_H)):
    return np.stack([cv2.resize(p[Y0:Y0 + CROP_H, X0:X0 + CROP_W],
                               dim, interpolation=cv2.INTER_AREA)
                     for p in full[START:START + COUNT]])


def encode_input(path, pictures):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{CPU_W}x{CPU_H}", "-framerate", "24", "-i", "-", "-c:v", "libx264", "-qp", "0",
         "-threads", "2", "-pix_fmt", "yuv420p", str(path)],
        input=pictures.tobytes(), timeout=60, check=True)


def open_latent(file):
    return high.prior.masked.read_tensor(file)


def write_latent(path, data):
    data = np.ascontiguousarray(data, dtype="<f4")
    header = json.dumps(
        {"latent_format_version_0": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
         "latent_tensor": {"dtype": "F32", "shape": list(data.shape), "data_offsets": [0, data.nbytes]}},
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data.tobytes())


def project_response(frame_scope, h, w, count, size):
    selected = [min(COUNT - 1, 17 * (i // 5) + 4 * (i % 5)) for i in range(count)]
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    source = np.stack([cv2.resize(cv2.dilate(frame_scope[i], footprint), (w, h), interpolation=cv2.INTER_AREA)
                       for i in selected])
    t = np.clip((source - .012) / (.63 - .012), 0., 1.)
    return (t * t * (3. - 2. * t))[None, None].astype(np.float32)


def fit(ba, target, mask):
    if ba.shape != target.shape or ba.shape[1] != 24 or not np.isfinite(ba).all() or not np.isfinite(target).all():
        raise ValueError("Unexpected original H3 crop tensor")
    weight, _bias, _mean, scale, fingerprint = projection(FRESH)
    _, _, times, h, w = ba.shape
    scope = project_response(mask, h, w, times, 15)
    core = project_response(mask, h, w, times, 3)
    gate = np.clip(1.17 * scope - 1.05 * core, 0., .93).reshape(-1, 1)
    delta = scope * (target - ba)

    def norm(values):
        return np.moveaxis(values[0], 0, -1).reshape(-1, 24).astype(np.float64) * scale

    matrix = norm(delta)
    timeslots = np.repeat(np.arange(times), h * w)
    eligible = gate[:,0] > .08
    holdout = eligible & (timeslots % 4 == 2)
    learn = eligible & ~holdout
    if min(int(holdout.sum()), int(learn.sum())) < 6:
        raise ValueError("Too few independent active crop cells for the rank-three fit")
    desired = -(matrix @ weight.T) * gate
    input_rows = matrix * gate
    train_x, train_y = input_rows[learn], desired[learn]
    gram = train_x.T @ train_x
    energy = np.trace(gram)
    fit_matrix = np.linalg.solve(gram + np.eye(24) * (.035 * energy / 24 + 1e-9),
                                 train_x.T @ train_y).T
    u, singular_values, v = np.linalg.svd(fit_matrix, full_matrices=False)
    response = (u[:, :3] * singular_values[:3]) @ v[:3]
    response *= min(1., .034 * np.linalg.norm(weight) / max(np.linalg.norm(response), 1e-12))
    predicted = input_rows @ response.T
    before = np.sqrt(np.mean(np.square(desired[holdout])))
    after = np.sqrt(np.mean(np.square(desired[holdout] - predicted[holdout])))
    if not after < before or np.linalg.matrix_rank(response) != 3:
        raise ValueError("A new CPU patch did not improve the held-out boundary")
    equivalent = (input_rows @ np.linalg.solve(weight, response).T) / scale
    offset = np.moveaxis(equivalent.reshape(times, h, w, 24), -1, 0)[None]
    result = ba + (delta + offset).astype(np.float32)
    require = (matrix @ weight.T) + predicted
    error = np.max(np.abs(norm(result - ba) @ weight.T - require))
    out = np.broadcast_to(scope == 0., ba.shape)
    if not np.array_equal(ba[out], result[out]) or error > 1.e-5:
        raise ValueError("New CPU crop changed protected latent cells or broke projection equivalence")
    return result, {"latent_shape": list(ba.shape), "train_cells": int(learn.sum()), "holdout_cells": int(holdout.sum()),
                    "outside_context_cells_changed": 0, "heldout_activation_rmse_before": float(before),
                    "heldout_activation_rmse_after": float(after), "native_post_quant_slice_sha256": fingerprint,
                    "weight_equivalence_error": float(error), "rank": 3, "production_weights_written": False}


def job(operation, source, folder, matrix):
    output = folder / ("code.latent" if operation == "encode" else "hero.mp4")
    receipt = folder / "receipt.json"
    if not output.exists() or not receipt.exists():
        result = subprocess.run([sys.executable, str(RUNNER), operation, str(source), "--out", str(folder),
                                 "--width", str(CPU_W), "--height", str(CPU_H), "--frames", str(COUNT),
                                 "--matrix", matrix, "--timeout", "2400"], check=True)
    entry = json.loads(receipt.read_text())
    if entry["input_sha256"] != digest(source) or entry["output_sha256"] != digest(output):
        raise ValueError("The original CPU VAE encode/decode receipt does not match the staged crop")
    return output, entry


def from_cpu(path):
    data = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-an", "-f",
                                    "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=25)
    return np.frombuffer(data, np.uint8).reshape(COUNT, CPU_H, CPU_W, 3)


def run(matrix, stage_only):
    work, settings, source, mother, sound, guide_file, info = prepare("lamp", 3)
    folder = work / f"cpu-tail-crop-{matrix}"
    folder.mkdir(exist_ok=True)
    controls = np.load(guide_file, allow_pickle=False)
    guide = controls["guide"]
    scope = controls["scope"].astype(np.float32)
    first, last = bounds(scope)
    out_inputs = [folder / f"{tag}.mp4" for tag in ("neutral", "reference")]
    for output, data in zip(out_inputs, (source, guide), strict=True):
        if not output.exists():
            encode_input(output, cut(data))
    staged = {"source_sha256": info["sized_source_sha256"], "full_guide_controls_sha256": info["controls_sha256"],
              "crop": [X0, Y0, CROP_W, CROP_H], "size": [CPU_W, CPU_H],
              "start_frame": START, "frame_count": COUNT,
              "input_sha256s": {path.name: digest(path) for path in out_inputs}}
    stage_info = folder / "staging.json"
    if stage_info.is_file() and json.loads(stage_info.read_text()) != staged:
        raise ValueError("The source-locked CPU crop or staging declaration has changed")
    if not stage_info.is_file():
        dump(stage_info, staged)
    if stage_only:
        print(f"{folder} {len(out_inputs)} verified source-locked 107-frame crop inputs")
        return
    neutral, cae = job("encode", out_inputs[0], folder / "neutral-encode", matrix)
    target, cbe = job("encode", out_inputs[1], folder / "reference-encode", matrix)
    base, ref = open_latent(neutral), open_latent(target)
    fitted, quality = fit(base, ref, cut(scope))
    variant = folder / "actual-rank3.latent"
    write_latent(variant, fitted)
    plain, cad = job("decode", neutral, folder / "neutral-decode", matrix)
    edited, cbd = job("decode", variant, folder / "variant-decode", matrix)
    patch = from_cpu(edited).astype(np.int16) - from_cpu(plain)
    raw_delta = np.zeros(source.shape, np.int16)
    for i, frame in enumerate(patch):
        raw_delta[START+i, Y0:Y0 + CROP_H, X0:X0 + CROP_W] = cv2.resize(
            frame, (CROP_W,CROP_H), interpolation=cv2.INTER_LINEAR)
    final = compose("lamp", source, controls, raw_delta, True)
    final[scope <= .022] = source[scope <= .022]
    out, manifest = perform_hypit(work, final, controls["ab_guide"], settings, mother, sound, f"ab-cpu-{matrix}")
    outputs = [high.read(out / f"{key}.mp4") for key in ("master", "ab", "improved")]
    measures, traces = lamp_metrics(outputs[0], source, outputs[1], outputs[2], controls, final)
    gates = {key: bool(value) for key, value in measures["strict_gates"].items()}
    measures["strict_gates"] = gates
    report_images("lamp", out / "comparison.jpg", outputs)
    summary = {"mode": "lamp", "arm": f"fresh ModelArts original CPU VAE patch ({matrix})",
               "controls": info, "native_proof": {"new_native_model_jobs": 4, "new_original_h3_video_jobs": 0,
                    "new_npu_jobs": 0, "cpu_model": "installed original H3 VAE", "guided_crop_source_rect":
                    [X0,Y0,X0+CROP_W,Y0+CROP_H], "local_inference_size": [CPU_W,CPU_H], "source_crop_start_frame": START,
                    "source_crop_frame_count": COUNT, "full_shot_active_frame_range": [first,last],
                    "isolated_projection": quality, "native_job_evidence": [cae,cbe,cad,cbd], "staging_sha256": digest(stage_info)},
               "manifest": manifest, "numeric_gates": GATES["lamp"], "measurements": measures,
               "numeric_scope_pass": all(gates.values()), "valid_original_h3_latent_hypit_lineage": all(gates.values()),
               "sequence_by_frame": {key: [round(float(n), 4) for n in vals] for key, vals in traces.items()}}
    dump(out / "summary.json", summary)
    print(json.dumps({"arm": matrix, "scope_pass": all(gates.values()), "measures": measures, "path": str(out)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--matrix", default="native", choices=("native","dequant"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.matrix, args.stage_only)
