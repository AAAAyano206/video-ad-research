#!/usr/bin/env python3
"""Freeze source geometry, export a controlled pair in Hypit, and read archived clips."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/recheck-scene"
ARCHIVE = ROOT / "lienyu-h3-ad-workbench/r2/results/runs"
BASE = ARCHIVE / "rainy-layby-12107--base"
MATTE = ARCHIVE / "rainy-layby-12107--automatic"
EVIDENCE = HERE / "evidence"
ROLES = ("registered", "delayed")
WIDTH, HEIGHT, FRAMES = 384, 256, 144
DELAY = 26
WINDOWS = ((51, 61), (96, 106))
EXAMPLES = (56, 82, 101, 127)
SOURCE_SHA = "65a410629303391288404568b47586b5bd5f949624f9193c3b273d2cd4408321"
MATTE_SHA = "a57d87bcd960025478f3fdd9ef4e0de8727578d9506e2f5bc878c5ae15037dff"
CONTACT_KEYS = ((0, 198, 255), (12, 204, 255), (24, 213, 255), (36, 222, 251),
                (48, 230, 246), (60, 240, 240), (72, 236, 232), (84, 228, 226),
                (96, 227, 222), (108, 223, 215), (120, 218, 211), (132, 214, 206), (143, 215, 204))
Y, X = np.mgrid[:HEIGHT, :WIDTH]
REGIONS = ("visible_road", "foreground", "rear_contact", "top")


def local_module(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


measure = local_module("scene_measure", "research/followup-scene/measure.py")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")


def chronicle(path):
    return subprocess.check_output([path, "-version"], text=True).splitlines()[0]


def freeze():
    if (measure.digest(BASE / "video.mp4") != SOURCE_SHA
            or measure.load(BASE / "receipt.json")["video_sha256"] != SOURCE_SHA
            or measure.digest(MATTE / "masks.npz") != MATTE_SHA
            or measure.load(MATTE / "receipt.json")["source_sha256"] != SOURCE_SHA):
        raise ValueError("The original H3 source and archived foreground do not match their expected receipts")
    with np.load(MATTE / "masks.npz", allow_pickle=False) as package:
        matte = package["foreground"] > .45
    key, cx, cy = np.array(CONTACT_KEYS).T
    contacts = np.stack((np.interp(np.arange(FRAMES), key, cx), np.interp(np.arange(FRAMES), key, cy)), axis=1)
    core = (X >= 2) & (X < WIDTH - 2) & (Y >= 2) & (Y < HEIGHT - 2)
    anchors, allowed, regions = [], [], {name: [] for name in REGIONS}
    for (x, y), car in zip(contacts, matte, strict=True):
        foreground = cv2.dilate(car.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        contact = (X - x) ** 2 + (Y - y) ** 2 <= 25.
        road = core & (Y >= y - 4.) & ~foreground & ~contact
        visible = road & measure.ellipse(X, Y, x - 21., y + 6., 24., 9.)
        candidate = ((x - 9. - step, y + 1. + .55 * step) for step in range(15))
        anchor = next(((ax, ay) for ax, ay in candidate
                       if 0 <= round(ax) < WIDTH and 0 <= round(ay) < HEIGHT and road[round(ay), round(ax)]), None)
        anchors.append(anchor)
        allowed.append(road)
        for name, value in zip(REGIONS, (visible, foreground, contact, Y < 46), strict=True):
            regions[name].append(value)
    required = [i + delay for lo, hi in WINDOWS for i in range(lo, hi + 1) for delay in (0, DELAY)]
    if not all(anchors[i] is not None and regions["visible_road"][i].sum() >= 30 for i in required):
        raise ValueError("The unedited master fails the protocol visibility floor in a registered window")
    artifact = HERE / "geometry.npz"
    with artifact.open("xb") as encoded:
        np.savez_compressed(encoded, allowed=np.array(allowed), **{k:np.array(v) for k,v in regions.items()})
    write_json(HERE / "frozen-inputs.json", {
        "source_sha256": SOURCE_SHA, "archived_foreground_sha256": MATTE_SHA,
        "geometry_sha256": measure.digest(artifact), "protocol_sha256": measure.digest(HERE / "PROTOCOL.md"),
        "contact_keys": CONTACT_KEYS, "interpolated_rear_contacts": contacts.tolist(), "anchors": anchors,
        "windows": WINDOWS, "delay_frames": DELAY, "examples": EXAMPLES,
        "visible_pixels": [int(region.sum()) for region in regions["visible_road"]],
    })


def masks():
    geometry = HERE / "geometry.npz"
    frozen = measure.load(HERE / "frozen-inputs.json")
    if (measure.digest(geometry) != frozen["geometry_sha256"]
            or measure.digest(HERE / "PROTOCOL.md") != frozen["protocol_sha256"]):
        raise ValueError("Geometry or protocol differs from the source-only freeze")
    with np.load(geometry, allow_pickle=False) as data:
        regions = {name:data[name] for name in (*REGIONS, "allowed")}
    return frozen, regions


def power(frame):
    # The source-only registration provides the stops and the experiment changes timing alone.
    return max(0., *(1. - abs(frame - peak) / 10. for peak in (56, 101)))


def gaussian(x, y, dx, dy):
    return np.exp(-.5 * ((X - x) / dx) ** 2 - .5 * ((Y - y) / dy) ** 2)


def extra_light(anchor, strength, allowed):
    if anchor is None or strength == 0.:
        return np.zeros_like(allowed, dtype=np.float32)
    x, y = anchor
    amount = strength * (9. * gaussian(x, y, 5.3, 2.9) + 4. * gaussian(x - 8., y - 1., 8.2, 4.0))
    return np.where((amount >= .35) & allowed, np.minimum(amount, 11.), 0.)


def decode(path):
    stock = local_module("scene_media", "research/funding-pilot/scene/viaduct.py")
    return stock.read(path, WIDTH, HEIGHT, FRAMES)


def command(*args, env=None):
    done = subprocess.run([str(arg) for arg in args], capture_output=True, check=False, timeout=180, env=env)
    if done.returncode:
        raise RuntimeError(done.stderr.decode(errors="replace")[-3000:])
    return done.stdout.decode()


def export():
    frozen, regions = masks()
    run = WORK / "first"
    run.mkdir()
    inputs = run / "inputs"
    inputs.mkdir()
    master = BASE / "video.mp4"
    if measure.digest(master) != SOURCE_SHA:
        raise ValueError("Source video changed")
    stock = local_module("scene_media_write", "research/funding-pilot/scene/viaduct.py")
    frames = stock.read(master, WIDTH, HEIGHT, FRAMES)
    guard_writes, changed = {}, {}
    begin = perf_counter()
    for index, (role, delay) in enumerate(zip(ROLES, (0, DELAY), strict=True), 1):
        film = np.empty_like(frames)
        guard_writes[role] = 0
        changed[role] = []
        color = np.array((.82, 1.04, 1.13), np.float32)
        for i, frame in enumerate(frames):
            amount = extra_light(frozen["anchors"][i], power(i - delay), regions["allowed"][i])
            film[i] = np.rint(np.clip(frame.astype(np.float32) + amount[..., None] * color, 0, 255)).astype(np.uint8)
            pixels = np.any(film[i] != frame, axis=-1)
            guard = regions["foreground"][i] | regions["rear_contact"][i]
            guard_writes[role] += int(np.count_nonzero(pixels & guard))
            changed[role].append(int(pixels.sum()))
        if guard_writes[role]:
            raise ValueError("The intervention entered a protected pixel")
        stock.write(inputs / f"variant-{index:03d}.mp4", film)
    preparation = perf_counter() - begin
    del frames, film
    wrapper = local_module("fresh_hypit_profile", "research/paint-retake/present.py")
    env, log = wrapper.encoder(run, 0)
    project = run / "hypit"
    output = run / "delivery"
    try:
        print(command(sys.executable, ROOT / "research/fresh100/delivery.py", "--master", master,
                      "--decoded", inputs, "--count", 2, "--group-size", 2, "--jobs", 1,
                      "--media-slots", 2, "--output", output, "--work", project, env=env), end="", flush=True)
    finally:
        profile = project / "runtime.json"
        if profile.is_file():
            shutdown = command(ROOT / "hypit-upstream-main/hypit", "runtime", "down", "--project",
                               project, "--runtime", profile, "--max-wait-ms", 2500, "--json", env=env)
            (run / "runtime-down.json").write_text(shutdown)
    receipt = measure.load(output / "delivery.json")
    if (receipt["status"] != "complete" or receipt["variant_count"] != 2
            or receipt["hypit_local_operations"] != 9 or receipt["hypit_external_provider_requests"]
            or not receipt["audio"]["pcm_identical_to_source"] or receipt["master"]["source_sha256"] != SOURCE_SHA):
        raise ValueError("The Hypit receipt failed the delivery checks")
    EVIDENCE.mkdir()
    shutil.copyfile(master, EVIDENCE / "original-h3.mp4")
    source_pcm = measure.pcm(master)
    for role, item in zip(("unchanged", *ROLES), (receipt["master"], *receipt["variants"]), strict=True):
        source = output / item["file"]
        if measure.digest(source) != item["file_sha256"] or measure.pcm(source) != source_pcm:
            raise ValueError("Hypit output fingerprint or native PCM differs")
        shutil.copyfile(source, EVIDENCE / f"{role}.mp4")
    profiles = [json.loads(line) for line in log.read_text().splitlines()]
    if sum(note["operation"] == "transform" for note in profiles) != 3 or any(note["crf"] != 0 for note in profiles):
        raise ValueError("Hypit scopes differ across the three outputs")
    write_json(HERE / "delivery-receipt.json", {
        "new_h3_generation_jobs": 0, "new_h3_vae_jobs": 0, "new_modelarts_jobs": 0,
        "source_model": "Original H3 #12107", "layer": "two-dimensional visible-road scatter",
        "asset_prep_seconds": round(preparation, 3), "ffmpeg": chronicle("ffmpeg"),
        "hypit_version": command(ROOT / "hypit-upstream-main/hypit", "--version").strip(),
        "input_fingerprint": measure.digest(HERE / "frozen-inputs.json"),
        "protected_pixel_writes": guard_writes, "authored_changed_pixels": changed,
        "hypit_builds": receipt["hypit_builds"], "hypit_local_operations": receipt["hypit_local_operations"],
        "hypit_external_provider_requests": receipt["hypit_external_provider_requests"],
        "input_output_fingerprints": {role: {k: item[k] for k in ("source_sha256", "file_sha256")}
                                      for role, item in zip(("unchanged", *ROLES), (receipt["master"], *receipt["variants"]), strict=True)},
        "pcm_sha256": source_pcm[1], "pcm_samples_per_channel": source_pcm[0],
    })


def matched_export():
    """Replay the unchanged pixels through the same RGB-input profile as the variants."""
    masks()
    run = WORK / "matched-baseline"
    run.mkdir()
    inputs = run / "inputs"
    inputs.mkdir()
    master = EVIDENCE / "original-h3.mp4"
    if measure.digest(master) != SOURCE_SHA:
        raise ValueError("Source video changed")
    stock = local_module("scene_media_match", "research/funding-pilot/scene/viaduct.py")
    stock.write(inputs / "variant-001.mp4", stock.read(master, WIDTH, HEIGHT, FRAMES))
    wrapper = local_module("baseline_hypit_profile", "research/paint-retake/present.py")
    env, log = wrapper.encoder(run, 0)
    project = run / "hypit"
    output = run / "delivery"
    try:
        print(command(sys.executable, ROOT / "research/fresh100/delivery.py", "--master", master,
                      "--decoded", inputs, "--count", 1, "--group-size", 1, "--jobs", 1,
                      "--media-slots", 2, "--output", output, "--work", project, env=env), end="", flush=True)
    finally:
        profile = project / "runtime.json"
        if profile.is_file():
            shutdown = command(ROOT / "hypit-upstream-main/hypit", "runtime", "down", "--project",
                               project, "--runtime", profile, "--max-wait-ms", 2500, "--json", env=env)
            (run / "runtime-down.json").write_text(shutdown)
    delivery = measure.load(output / "delivery.json")
    baseline = delivery["variants"][0]
    reference = output / baseline["file"]
    profile = [json.loads(line) for line in log.read_text().splitlines()]
    if (delivery["status"] != "complete" or delivery["variant_count"] != 1
            or delivery["hypit_external_provider_requests"] or delivery["hypit_local_operations"] != 6
            or not delivery["audio"]["pcm_identical_to_source"]
            or delivery["master"]["file_sha256"] != measure.digest(EVIDENCE / "unchanged.mp4")
            or baseline["file_sha256"] != measure.digest(reference)
            or baseline["source_sha256"] != measure.digest(inputs / "variant-001.mp4")
            or sum(row["operation"] == "transform" for row in profile) != 2
            or any(row["crf"] != 0 for row in profile)):
        raise ValueError("The matched baseline failed one or more Hypit delivery checks")
    with (EVIDENCE / "unchanged-matched.mp4").open("xb") as target, reference.open("rb") as source:
        shutil.copyfileobj(source, target)
    write_json(HERE / "matched-baseline-receipt.json", {
        "purpose": "Post-hoc matched input normalization diagnostic; initial acceptance is unchanged",
        "archived_first_results_sha256": measure.digest(HERE / "results.json"),
        "frozen_input_sha256": measure.digest(HERE / "frozen-inputs.json"),
        "original_variant_file_sha256s": {role: measure.digest(EVIDENCE / f"{role}.mp4") for role in ROLES},
        "matched_baseline": {key: baseline[key] for key in ("source_sha256", "file_sha256", "decoded_pcm_sha256")},
        "builds": delivery["hypit_builds"], "hypit_local_operations": delivery["hypit_local_operations"],
        "new_model_jobs": 0, "local_wall_s": delivery["local_wall_s"],
    })


def readback(matched=False):
    frozen, regions = masks()

    def frame_response(i, frames):
        visible = regions["visible_road"][i]
        result = {"visible_pixels": int(visible.sum())}
        for role in ROLES:
            delta = frames[role].astype(np.float32) - frames["unchanged"]
            luma = measure.luma(delta)
            rgb = measure.rgbmae(delta)
            result[role] = {
                "visible_positive_luma_mean": float(np.maximum(luma[visible], 0.).mean()) if visible.sum() >= 30 else None,
                "whole_frame_positive_luma_mean": float(np.maximum(luma, 0.).mean()),
                "visible_pixels_above_2": int((luma[visible] > 2.).sum()),
                **{f"{name}_rgbmae": float(rgb[regions[name][i]].mean()) for name in REGIONS[1:]},
            }
        if matched:
            profile_delta = measure.rgbmae(frames["direct_baseline"].astype(np.float32) - frames["unchanged"])
            result["baseline_profile_rgbmae"] = {
                name: float(profile_delta[regions[name][i]].mean()) for name in REGIONS[1:]
            }
        return result

    paths = {k: EVIDENCE / f"{k}.mp4" for k in ("unchanged", *ROLES)}
    if matched:
        paths["unchanged"] = EVIDENCE / "unchanged-matched.mp4"
        paths["direct_baseline"] = EVIDENCE / "unchanged.mp4"
    manifest, rows = measure.paired_rows(paths, frame_response)
    direct_pcm = measure.pcm(EVIDENCE / "original-h3.mp4")
    if measure.digest(EVIDENCE / "original-h3.mp4") != SOURCE_SHA or any(
            item["normalized_pcm48k_stereo_sha256"] != direct_pcm[1]
            or item["normalized_pcm48k_stereo_samples_per_channel"] != direct_pcm[0] for item in manifest.values()):
        raise ValueError("Archived PCM or master fingerprint mismatch")
    receipt = measure.load(HERE / "delivery-receipt.json")
    expected = {key: item["file_sha256"] for key, item in receipt["input_output_fingerprints"].items()}
    if matched:
        diagnostic = measure.load(HERE / "matched-baseline-receipt.json")
        if diagnostic["archived_first_results_sha256"] != measure.digest(HERE / "results.json"):
            raise ValueError("Archived first-run results changed after the matched-baseline experiment")
        expected["direct_baseline"] = expected["unchanged"]
        expected["unchanged"] = diagnostic["matched_baseline"]["file_sha256"]
    if any(item["file_sha256"] != expected[key] for key, item in manifest.items()):
        raise ValueError("Evidence output hash differs from the Hypit receipt")
    summaries = []
    for delay, intended in zip((0, DELAY), ROLES, strict=True):
        unwanted = next(role for role in ROLES if role != intended)
        for lo, hi in WINDOWS:
            low, high = lo + delay, hi + delay
            window = [row for row in rows[low:high+1] if row["visible_pixels"] >= 30]
            medians = {role:float(np.median([row[role]["visible_positive_luma_mean"] for row in window])) for role in ROLES}
            summaries.append({
                "start": low, "end": high, "frames": [row["frame"] for row in window], "valid_count": len(window),
                "median_visible_pixels": float(np.median([row["visible_pixels"] for row in window])),
                "intended": intended, "median_visible_positive_luma_mean": medians,
                "pass": len(window) == 11 and medians[intended] >= .20 and medians[intended] - medians[unwanted] >= .10,
            })
    protection = {
        role: {name:float(np.percentile([row[role][f"{name}_rgbmae"] for row in rows], 95)) for name in REGIONS[1:]}
        for role in ROLES
    }
    return {
        "variant_hashes_and_media": manifest, "windows": summaries, "protection_rgbmae_p95": protection,
        "source_audio_sha256": direct_pcm[1], "source_pcm_samples_per_channel": direct_pcm[0], "rows": rows,
        "local_frozen_gates_pass": (all(row["pass"] for row in summaries)
                                    and all(value <= .25 for note in protection.values() for value in note.values())),
        "frozen_protocol_sha256": frozen["protocol_sha256"],
        **({"direct_vs_matched_baseline_rgbmae_p95": {
            key: float(np.percentile([row["baseline_profile_rgbmae"][key] for row in rows], 95))
            for key in REGIONS[1:]
        }} if matched else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export", "verify", "matched-export", "matched-verify"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.chdir(ROOT)
    if args.stage == "freeze":
        freeze()
        return
    if args.stage == "export":
        export()
    if args.stage == "matched-export":
        matched_export()
    matched = args.stage.startswith("matched-")
    result = readback(matched)
    archive = HERE / ("matched-baseline-results.json" if matched else "results.json")
    if args.stage.endswith("export"):
        write_json(archive, result)
    elif result != measure.load(archive):
        raise SystemExit("Fresh readback differs from the archived result")
    print(json.dumps({key:result[key] for key in ("windows", "protection_rgbmae_p95", "local_frozen_gates_pass")}, indent=2))


if __name__ == "__main__":
    main()
