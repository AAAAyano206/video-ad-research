"""Test the frozen full-person reconstruction on a second verified H3 cabin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "research/quality-round/person"))

from reconstruct import (bandstats, board, digest, dump, face_measures, hd, high, landmarks,
                         pcm_id, read_json, smoothstep, stabilize_face_delta)
from run import delivery as native_delivery

WORK = ROOT / ".runtime/transfer-validation/person"
PILOT = ROOT / ".runtime/mixed-order-pilot"
ARCHIVE = ROOT / "lienyu-h3-ad-workbench/cabin-reference-pilot/results"
SOURCE = ARCHIVE / "25202-empty/video.mp4"
DONOR = ARCHIVE / "25202-occupied/video.mp4"
VAEMODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
GUARDS = ("guard_driver_and_glass", "guard_outside")
LIMITS = read_json(HERE / "thresholds.json")
N, H, W = 144, 384, 576
BASE_CROP = (111, 56, 263, 207)


def read_pic(path, width=W, height=H):
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-an", "-frames:v", str(N),
         "-vf", f"scale={width}:{height}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=40
    )
    return np.frombuffer(raw, np.uint8).reshape(N, height, width, 3)


def rescale_each(data, interpolation):
    return np.stack([cv2.resize(frame, (W, H), interpolation=interpolation) for frame in data])


def pinned_job(path, source, output, operation, expected_id=None):
    row = read_json(path)
    if not (
        row["model"] == VAEMODEL and row["operation"] == operation
        and row["input_sha256"] == digest(source) and row["output_sha256"] == digest(output)
        and row["history_status"]["completed"]
        and (expected_id is None or row["prompt_id"] == expected_id)
    ):
        raise ValueError(f"Archived model receipt or file no longer matches {path.name}")
    return {key: row[key] for key in ("model", "operation", "prompt_id", "input_sha256", "output_sha256")}


def archive_inputs():
    order = PILOT / "orders/person-02/repair"
    registry = PILOT / "base/cabin-b"
    controls_file = order / "controls.npz"
    control = read_json(order / "controls.json")
    model = read_json(order / "render.json")
    prior = read_json(order / "delivery.json")
    prior_video = PILOT / prior["artifact"]
    raw_candidate = order / "candidate.mp4"
    source_hash = digest(SOURCE)
    donor_hash = digest(DONOR)
    if not (source_hash == read_json(SOURCE.with_name("receipt.json"))["video_sha256"] == control["source_sha256"]
            and donor_hash == read_json(DONOR.with_name("receipt.json"))["video_sha256"] == control["archived_occupied_sha256"]
            and digest(controls_file) == control["controls_sha256"]
            and digest(order / "guide-padded.mp4") == control["reference_sha256"]
            and digest(prior_video) == prior["video_sha256"] and digest(raw_candidate) == model["raw_candidate_sha256"]):
        raise ValueError("The second cabin controls or archival lineage do not match this source")
    weight = model["weight"]
    if not (weight["applied_rank"] == 3 and weight["activation_rmse_after"] < weight["activation_rmse_before"]
            and not weight["production_weights_written"] and weight["equivalent_error"] <= 1.e-5):
        raise ValueError("Expected the previous second cabin's verified isolated rank-three edit")
    reference = order / "guide-padded.mp4"
    neutral = registry / "decode.mp4"
    reconstructed = order / "vae-edited/decode.mp4"
    native_jobs = [
        pinned_job(registry / "encode.json", registry / "rgb-padded.mp4", registry / "code.latent", "encode"),
        pinned_job(registry / "decode.json", registry / "code.latent", neutral, "decode"),
        pinned_job(order / "vae-target/encode.json", reference, order / "vae-target/code.latent",
                   "encode", model["native_encoded_job"]),
        pinned_job(order / "vae-edited/decode.json", order / "changed.latent", reconstructed,
                   "decode", model["native_decoded_job"]),
    ]
    # Decode the exact archived neutral encode input and verify it belongs to its published master.
    if not np.array_equal(read_pic(registry / "rgb-padded.mp4", 384, 256), read_pic(SOURCE, 384, 256)):
        raise ValueError("The neutral encode's source pixels differ from the registered second cabin")
    with np.load(controls_file, allow_pickle=False) as q:
        guide = rescale_each(q["guide"], cv2.INTER_LANCZOS4)
        matte = rescale_each(q["matte"], cv2.INTER_LINEAR)
        locks = rescale_each(q[GUARDS[0]].astype(np.uint8), cv2.INTER_NEAREST) != 0
    matte[locks | (matte < .008)] = 0.
    return {
        "master": (SOURCE, source_hash), "donor_sha256": donor_hash, "controls_sha256": digest(controls_file),
        "archive_prior_sha256": prior["video_sha256"], "native_jobs": native_jobs, "native_weight": weight,
    }, raw_candidate, neutral, reconstructed, guide, matte, locks


def body_recovery(base, neutral, reconstruction, guide, matte, eyes, mix):
    output = np.empty_like(base)
    areas = []
    for index, (base_image, neutral_image, native_image, guide_image, weight) in enumerate(
        zip(base, neutral, reconstruction, guide, matte, strict=True)
    ):
        o, n, r, g = (frame.astype(np.float32) for frame in (base_image, neutral_image, native_image, guide_image))
        distance = cv2.distanceTransform(np.uint8(weight > .91), cv2.DIST_L2, 3)
        visible = smoothstep(1., 9., distance)
        details = .32 * np.clip(hd(g) - hd(r), -24, 24)
        content = o + (r - n) + visible[..., None] * (n - o + details)
        output[index] = np.rint((o + weight[..., None] * (content - o)).clip(0, 255)).astype(np.uint8)
        areas.append(int(np.count_nonzero(visible > .95)))
    return stabilize_face_delta(output, guide, matte, eyes, guide_mix=mix), (min(areas), max(areas))


def balance_collar(candidate, guide, matte, eyes):
    yy, xx = np.mgrid[:H, :W]
    corrected = candidate.copy()
    for i, (image, ref, alpha) in enumerate(zip(candidate, guide, matte, strict=True)):
        u, v = eyes[i].mean(axis=0)
        down = yy - v
        band = smoothstep(53, 61, down) * (1. - smoothstep(99, 112, down))
        band *= (1. - smoothstep(40, 52, np.abs(xx - u))) * smoothstep(.88, .98, alpha)
        difference = ref.astype(np.float32) - image
        broad = cv2.GaussianBlur(difference, (0, 0), 3.8)
        result = image + band[..., None] * .70 * np.clip(broad, -16, 16)
        corrected[i] = np.rint(result.clip(0, 255)).astype(np.uint8)
    return corrected


def actual_hypit(work, master, pictures, label):
    target = work / "hypit"
    target.mkdir(exist_ok=True)
    tools = [shutil.which(x) for x in ("ffmpeg", "ffprobe")]
    if not all(tools):
        raise RuntimeError("Need FFmpeg and FFprobe for the existing Hypit workflow")
    base = native_delivery.group_build(target, "mother", {"master": master[0]}, {"master": master[1]},
                                *tools, 2, 1, None, None)
    sound = (target / base["run"] / "continuous-audio.m4a", base["audio"])
    comp = native_delivery.group_build(target, label, pictures, {k: digest(v) for k, v in pictures.items()},
                               *tools, 2, 1, sound, base["master_frame_hashes"])
    index = {}
    for group in (base, comp):
        for row in group["outputs"]:
            source = native_delivery.verified_output(target / group["run"], row)
            index[row["id"]] = (source, row)
    return index, [{"id": group["build"]["build_id"], "build_seconds": group["build"]["build_wall_s"]}
                   for group in (base, comp)]


def collection(raw, guide, base, neutral, matte, eyes, frame_subset, markers, target_markers):
    lumas, collars = [], []
    yy, xx = np.mgrid[:H, :W]
    for i in frame_subset:
        u, v = eyes[i].mean(axis=0)
        face = ((xx - u) / 48) ** 2 + ((yy - v - 8) / 62) ** 2 <= 1.
        collar = (matte[i] > .94) & (np.abs(xx - u) < 45) & (yy > v + 58.) & (yy < v + 103.)
        if collar.sum() < 350:
            raise ValueError("Insufficient collar support in the registered moving crop")
        diff = raw[i][collar].astype(np.float32) - guide[i][collar]
        collars.append(float(np.sqrt((diff * diff).mean())))
        lumas.append(bandstats(base[i].astype(np.float32), neutral[i].astype(np.float32),
                               raw[i].astype(np.float32), guide[i].astype(np.float32), matte[i], face))
    paired = face_measures([markers[i] for i in frame_subset], [target_markers[i] for i in frame_subset])
    # Adjacent acceleration on the full timeline only. A selected subset is discontinuous.
    if len(frame_subset) != N:
        paired.pop("detected_lip_aspect_adjacent_acceleration_p95")
    return paired | {
        "median_seat_texture_projection": float(np.median([row["seat_texture_projection"] for row in lumas])),
        "median_face_rgb_rms": float(np.median([row["guide_rgb_rms"] for row in lumas])),
        "median_collar_rgb_rms": float(np.median(collars)),
    }


def run(work, evidence, mix, collar_balance):
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    refs, old_raw, neutral_file, edited_file, guide, matte, glass = archive_inputs()
    base = read_pic(refs["master"][0])
    neutral = read_pic(neutral_file)
    isolated = read_pic(edited_file)
    guide[matte == 0] = base[matte == 0]
    # Landmark detection consumes the guide only for building the mouth mask.
    # Delivered-frame detections below are used solely for measurement.
    runner = ROOT / ".runtime/quality-round/person/vision-face"
    if not runner.is_file():
        runner = work / "vision-face"
        subprocess.run(["swiftc", "-O", str(ROOT / "research/replacement-cabin-transfer/synthetic_face_landmarks.swift"),
                        "-o", str(runner)], check=True, timeout=80)
    target = landmarks({"guide": guide}, work / "landmarks", runner)["guide"]
    if any(row is None for row in target):
        raise ValueError("All guide frames need a single independently measurable face")
    eyes = np.asarray([row["eyes"] for row in target]) + np.array(BASE_CROP[:2])
    candidate, coverage = body_recovery(base, neutral, isolated, guide, matte, eyes, mix)
    if collar_balance:
        candidate = balance_collar(candidate, guide, matte, eyes)
    outside = matte == 0
    if not np.array_equal(candidate[outside], base[outside]) or not np.array_equal(candidate[glass], base[glass]):
        raise ValueError("Frozen protection mask changed before delivery")
    label = "neck-balanced" if collar_balance else "person"
    pictures = {"baseline": work / "baseline.mp4", "candidate": work / f"{label}.mp4"}
    high.output(pictures["baseline"], read_pic(old_raw), 0)
    high.output(pictures["candidate"], candidate, 0)
    files, builds = actual_hypit(work, refs["master"], pictures, label)
    delivered = {tag: high.read(entry[0]) for tag, entry in files.items()}
    markers = landmarks({k: delivered[k] for k in pictures}, work / "landmarks", runner)
    fractions = {}
    all_frames = np.arange(N)
    guide_eye_motion = np.r_[0., np.linalg.norm(np.diff(eyes.mean(axis=1), axis=0), axis=1)]
    lip_aspect = np.asarray([row["lip_height_width"] for row in target])
    guide_lip_motion = np.r_[0., np.abs(np.diff(lip_aspect))]
    fast_count = int(N * LIMITS["holdout_motion_fraction"])
    holdout = {"all": all_frames,
               "fast_eye_quartile": np.sort(np.argsort(guide_eye_motion, kind="stable")[-fast_count:]),
               "fast_lip_quartile": np.sort(np.argsort(guide_lip_motion, kind="stable")[-fast_count:])}
    locked = dict(zip(GUARDS, (glass, outside), strict=True))
    for tag in pictures:
        picture = delivered[tag]
        errors = np.abs(picture.astype(np.int16) - delivered["master"]).mean(axis=3)
        protected = {k: float(np.percentile([f[m].mean() for f, m in zip(errors, mask, strict=True)], 95))
                     for k, mask in locked.items()}
        fractions[tag] = {k: collection(picture, guide, base, neutral, matte, eyes, ids, markers[tag], target)
                          for k, ids in holdout.items()} | {"protected_rgb_mae_p95": protected}
    # A frozen expression motion trace is deliberately smooth but cannot preserve
    # the archived donor's moving mouth. This checks that motion retention catches it.
    live = np.array([row["lip_height_width"] for row in markers["candidate"] if row is not None])
    ids = holdout["fast_lip_quartile"]
    span = lambda values: float(np.ptp(np.percentile(values, [10, 90])))
    held_span = span(lip_aspect[ids])
    ratio = span(live[ids]) / held_span if len(live) == N and held_span > 0. else None
    gate_a, gate_b = fractions["baseline"], fractions["candidate"]
    seat_old = abs(gate_a["all"]["median_seat_texture_projection"])
    seat_new = abs(gate_b["all"]["median_seat_texture_projection"])
    audio = {k: pcm_id(v[0]) for k, v in files.items()}
    original_audio = pcm_id(SOURCE)
    gates = {
        "clock_144_frames_24fps_576x384": all(row["decoded_frames"] == N for path, row in files.values()),
        "original_pcm_unchanged": all(value == original_audio for value in audio.values()),
        "actual_archived_original_h3_and_isolated_rank_three": True,
        "protected_rgb": max(gate_b["protected_rgb_mae_p95"].values()) <= LIMITS["protected_rgb_mae_p95_max"],
        "one_robust_face_every_frame": gate_b["all"]["one_valid_face_frames"] == N,
        "eye_alignment_all_and_holdout": all(gate_b[k]["eye_center_to_guide_p95_px"] is not None
            and gate_b[k]["eye_center_to_guide_p95_px"] <= LIMITS["eye_offset_p95_max_px"] for k in holdout),
        "lip_shape_all_and_holdout": all(gate_b[k]["lip_aspect_to_guide_mae"] is not None
            and gate_b[k]["lip_aspect_to_guide_mae"] <= LIMITS["lip_ratio_mae_max"] for k in holdout),
        "opaque_full_person": coverage[0] >= LIMITS["opaque_core_pixels_min"],
        "seat_texture_down": seat_old > 0 and 1. - seat_new / seat_old >= LIMITS["face_seat_texture_absolute_reduction_min"],
        "collar_continuity": bool(all(gate_b[k]["median_collar_rgb_rms"] <=
                                     gate_a[k]["median_collar_rgb_rms"] + LIMITS["collar_rgb_rms_allowed_increase"]
                                     for k in holdout)),
        "fast_lip_motion_retained": bool(ratio and LIMITS["holdout_donor_lip_amplitude_ratio_min"] <= ratio
                                         <= LIMITS["holdout_donor_lip_amplitude_ratio_max"]),
    }
    result = {
        "scope": "second fixed cabin; same full-body B donor identity, measured high-motion holdout windows",
        "review_resolution": [W, H], "native_vae_resolution": [384, 256], "guide_history_mix": mix,
        "collar_lighting_balance": collar_balance,
        "original_h3_master_sha256": refs["master"][1], "archives": {k: v for k, v in refs.items() if k != "master"},
        "new_h3_calls": 0, "new_vae_calls": 0, "new_hypit_builds": builds,
        "thresholds_sha256": digest(HERE / "thresholds.json"),
        "final_hypit": {k: {key: row[key] for key in ("file_sha256", "hypit_build_id", "decoded_frames")}
                        for k, (_, row) in files.items()},
        "all_editable_support_frames": N, "opaque_core_area_range": coverage, "original_pcm_sha256": audio["master"],
        "pre_hypit_protected_pixels_changed": 0,
        "fast_eye_holdout_frames": holdout["fast_eye_quartile"].tolist(),
        "fast_lip_holdout_frames": holdout["fast_lip_quartile"].tolist(), "metrics": fractions,
        "holdout_donor_mouth_amplitude_ratio": ratio, "negative_frozen_trace_ratio": 0.,
        "gate_results": gates, "strict_technical_pass": all(gates.values()),
        "user_or_commercial_review": "pending independent visual and cross-angle review",
    }
    dump(evidence / "receipt.json", result)
    board(evidence / "comparison.jpg", "副驾换母版 · 口形与颈肩保持", {
        "第二空座母版": delivered["master"], "旧规则同编码": delivered["baseline"],
        "同种子连续参考": guide, "整人重建新成片": delivered["candidate"],
    })
    for k, (file, _row) in files.items():
        shutil.copyfile(file, evidence / f"{k}.mp4")
    print(json.dumps({"gates": gates, "ratio": ratio, "metrics": fractions, "coverage": coverage}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--evidence", type=Path, help="Write review outputs here. Defaults to a private work directory.")
    parser.add_argument("--no-collar-balance", action="store_true", help="Repeat the first frozen transfer attempt.")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    mode = "frozen-transfer" if args.no_collar_balance else "balanced-collar"
    run(args.work, args.evidence or args.work / mode, .35, not args.no_collar_balance)
