"""Isolate the delivery codec on fixed original-H3 paint-carrier RGB samples."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from forest_projection import ARCHIVE, HERE, ROOT, forest, load, repair, save, verified_inputs

SIZE = forest.WIDTH, forest.HEIGHT
FRAMES = forest.FRAMES
PROTOCOL = load(HERE / "codec-protocol.json")
WORK = ROOT / ".runtime/three-paper-closure/paint/codec"
PRED = "scale=in_range=full:out_range=limited:out_color_matrix=bt709,format="
DEC = "scale=in_color_matrix=bt709:in_range=limited:out_range=full,format=rgb24"


def run(*options, picture=None):
    return subprocess.run(options, input=picture, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=True, timeout=95).stdout


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def encode(path, rgb, audio, mode, crf):
    path.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    run("ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{SIZE[0]}x{SIZE[1]}",
        "-framerate", "24", "-i", "-", "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
        "-vf", PRED + mode, "-c:v", "libx264", "-threads", "2", "-preset", "medium",
        "-crf", str(crf), "-pix_fmt", mode, "-color_range", "tv",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "copy", path, picture=rgb.tobytes())
    elapsed = time.monotonic() - begin
    payload = load_info(path)
    stream = payload["streams"][0]
    if stream != {"width": SIZE[0], "height": SIZE[1], "pix_fmt": mode,
                  "avg_frame_rate": "24/1", "nb_frames": str(FRAMES)}:
        raise RuntimeError(f"Encoded media clock or chroma routing changed: {stream}")
    samples = [
        int(value) for value in run("ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "packet=size", "-of", "csv=p=0", path).splitlines()
    ]
    if len(samples) != FRAMES:
        raise RuntimeError("The codec did not deliver the registered number of video packets")
    pixels = run("ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "1", "-i", path,
                 "-an", "-vf", DEC, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    return np.frombuffer(pixels, np.uint8).reshape(rgb.shape), sum(samples), elapsed


def load_info(path):
    return json.loads(run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,pix_fmt,avg_frame_rate,nb_frames", "-of", "json", path))


def resize(pictures, interpolation=cv2.INTER_AREA):
    return np.stack([cv2.resize(image, SIZE, interpolation=interpolation) for image in pictures])


def freeze_score(master, variant, policy):
    alpha, guard, direction = policy
    outside = alpha == 0
    optics = outside & (guard >= .65)
    signal, zones, valid = [], [[], []], []
    for index, (baseline, edited) in enumerate(zip(master, variant, strict=True)):
        diff = edited.astype(np.float32) - baseline
        by_pixel = np.abs(diff).mean(axis=-1)
        for values, mask in zip(zones, (outside, optics), strict=True):
            if mask[index].sum() >= 30:
                values.append(float(by_pixel[mask[index]].mean()))
        mask = (alpha[index] >= .42) & (guard[index] < .35)
        if mask.sum() >= 55:
            signal.append(float(np.median(diff[mask] @ direction)))
            valid.append(index)
    contiguous = np.diff(valid) == 1
    jumps = np.abs(np.diff(signal, n=2))[contiguous[:-1] & contiguous[1:]]
    return {"outside_frame_rgb_p95": float(np.percentile(zones[0], 95)),
            "optics_frame_rgb_p95": float(np.percentile(zones[1], 95)),
            "tracked_chroma_shift_median": float(np.median(signal)),
            "tracked_chroma_second_diff_p95": float(np.percentile(jumps, 95)),
            "tracked_chroma_second_diff_max": float(np.max(jumps)),
            "valid_chroma_frames": len(valid), "valid_adjacent_triplets": len(jumps)}


def roundtrip_error(raw, decoded):
    difference = np.abs(decoded.astype(np.int16) - raw).mean(axis=(1, 2, 3))
    return float(np.percentile(difference, 95))


def cross_profiles(name, master, candidate, audio, params, target=None):
    reports = {}
    pcm = repair.pcm(audio)
    pre = freeze_score(master, candidate, params)
    for mode in PROTOCOL["format"]:
        for crf in PROTOCOL["crf"]:
            label = f"{mode}-crf{crf}"
            directory = WORK / name / label
            start_path, edit_path = directory / "master.mp4", directory / "variant.mp4"
            start, _, _ = encode(start_path, master, audio, mode, crf)
            edited, bytes_, duration = encode(edit_path, candidate, audio, mode, crf)
            if any(repair.pcm(path) != pcm for path in (start_path, edit_path)):
                raise RuntimeError("AAC passthrough did not preserve all decoded samples")
            score = freeze_score(start, edited, params)
            data = score | {
                "master_vs_precodec_frame_rgb_p95": roundtrip_error(master, start),
                "variant_vs_precodec_frame_rgb_p95": roundtrip_error(candidate, edited),
                "bitstream_video_bytes": bytes_, "elapsed_variant_encode_seconds": duration,
                "video_file_sha256": forest.digest(edit_path), "pcm_samples_per_channel": len(pcm) // 4,
                "pcm_equals_original": True,
            }
            if target is not None:
                published_measure = forest.metrics(start, edited, target, params[0], params[1])
                data["original_forest_metrics"] = published_measure
                data["original_forest_gates"] = forest.numeric_gate(published_measure)
            reports[label] = data
            print(name, label, round(data["variant_vs_precodec_frame_rgb_p95"], 3), flush=True)
    return {"fixed_precodec_rgb": pre, "profiles": reports}


def forest_cases():
    source, guide, alpha, guard = verified_inputs()
    direction = np.asarray([-1., 0., 1.], np.float32) / np.sqrt(2.)
    paths = [
        ARCHIVE / "strict-final/raw/variant-002.mp4",
        ARCHIVE / "matched-new-surface/raw/variant-002.mp4",
    ]
    lineages = [load(ARCHIVE / "strict-final/report.json")["hypit_output_records"][2]["source_sha256"],
                load(ARCHIVE / "matched-new-surface/delivery/delivery.json")["variants"][1]["source_sha256"]]
    findings = {}
    for label, path, sha in zip(("forest-unrepaired", "forest-repaired"), paths, lineages, strict=True):
        forest.demand_hash(path, sha)
        findings[label] = cross_profiles(label, source, forest.read(path), forest.MOTHER,
                                         (alpha, guard, direction), guide)
        findings[label]["input_sha256"] = sha
    return findings


def coast_cases():
    grid = ROOT / "research/paint-grid"
    sys.path.insert(0, str(grid))
    render = module("closure_grid_render", grid / "render.py")
    quality = module("closure_grid_quality", grid / "quality.py")
    record = load(ROOT / "research/paper/ablation/summary.json")
    source, alpha, _, _, _, guard = render.setup_source()
    alpha_small = resize(alpha)
    guard_small = resize(guard)
    findings = {}
    for key in ("variant-001", "variant-075"):
        row = record["orders"][key]["order"]
        profile = load(ROOT / "research/paper/ablation/summary.json")["measured_orders"][key]["rank-three"]
        path = ROOT / f".runtime/paper-review/ablation/pre-delivery/{key}-rank-three.mp4"
        forest.demand_hash(path, profile["pre_delivery_sha256"])
        grade = np.stack([
            np.rint(render.grade(frame, row["light_id"], matte)).clip(0, 255).astype(np.uint8)
            for frame, matte in zip(source, guard, strict=True)
        ])
        direction = quality.color_direction(row["paint_id"])[0]
        small = resize(render.high.read(path))
        name = "coast-" + key[-3:]
        findings[name] = cross_profiles(name, resize(grade), small, render.MASTER,
                                        (alpha_small, guard_small, direction))
        findings[name]["input_sha256"] = profile["pre_delivery_sha256"]
    return findings


if __name__ == "__main__":
    cv2.setNumThreads(1)
    scratch = WORK
    scratch.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    forest_profiles = forest_cases()
    save(scratch / "forest-results.json", forest_profiles)
    coast_profiles = coast_cases()
    save(HERE / "codec-results.json", {
        "protocol_sha256": forest.digest(HERE / "codec-protocol.json"),
        "ffmpeg": run("ffmpeg", "-version").decode().splitlines()[0],
        "elapsed_wall_seconds": time.monotonic() - start,
        "new_model_jobs": 0, "new_hypit_jobs": 0,
        "cases": forest_profiles | coast_profiles,
    })
