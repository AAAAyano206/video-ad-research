"""Run a local portrait compositing A/B using existing H3 and Hypit outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".runtime/remaining-delivery"
WORK = RUNTIME / "person-repair"
SAMPLES = ("p-03f2dfc3fb-12", "passenger-e", "passenger-f")
FRAME_SHAPE = (144, 384, 576, 3)
LUMA = np.float32([.2126, .7152, .0722])
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
TIMES = (12, 72, 120)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    raw = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
         "-map", "0:v:0", "-frames:v", "144", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
         "-threads", "1", "-f", "rawvideo", "-"], timeout=60)
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_SHAPE)


def write(path, frames):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "576x384", "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-crf", "1",
                    "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-threads", "2", str(path)], input=frames.tobytes(), check=True, timeout=120)
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames,avg_frame_rate,duration",
         "-of", "json", str(path)], timeout=15))["streams"]
    stream, = probe
    if (stream["codec_type"], stream["width"], stream["height"], stream["nb_frames"],
            stream["avg_frame_rate"], float(stream["duration"])) != ("video", 576, 384, "144", "24/1", 6.):
        raise ValueError(f"Incorrect video-only export clock: {path}")


def smoothstep(low, high, value):
    t = np.clip((value - low)/(high - low), 0., 1.)
    return t*t*(3. - 2.*t)


def read_batch(run):
    final = run / "result.json"
    if final.is_file():
        receipt = load(final)
        if (receipt["status"] != "complete" or receipt["new_text_to_video_calls"] != 0
                or not receipt["production_processes_unchanged"]):
            raise ValueError(f"Unusable original H3 batch: {run}")
        groups = [(receipt["rows"], receipt["hypit_builds"])]
    else:
        groups = []
        for path in sorted((run / "verified-groups").glob("*.json")):
            item = load(path)
            if not all(group["resident_h3_processes_unchanged"] for group in item["decode_transports"]):
                raise ValueError(f"Unusable original H3 group: {path}")
            groups.append((item["rows"], [item["build"]]))
    inventory = {}
    for rows, builds in groups:
        by_id = {build["build_id"]: build for build in builds}
        for row in rows:
            key, media = row["id"], row["hypit"]
            build = by_id[media["hypit_build_id"]]
            if (key in inventory or media["file"] != f"{key}.mp4" or row["guide_encode_route"] != "original-guide"
                    or key not in build["targets"] or build["external_provider_requests"] != 0):
                raise ValueError(f"Unusable original H3/Hypit row: {key}")
            inventory[key] = {**row, "actual_mp4": str(run / "delivery" / media["file"]), "delivery": media,
                              "control_sha256": row["control"]["controls_sha256"], "build": build}
    if not inventory:
        raise ValueError(f"No actual delivered group checkpoint or final batch: {run}")
    return inventory


def registered(key, staging, batch_inventory=None):
    if batch_inventory is not None and not key.startswith("passenger-"):
        row = batch_inventory[key]
        build = row["build"]
    else:
        audit = load(staging / "person-audit/results.json")
        row = next(item for item in audit["rows"] if item["id"] == key)
        build = next(item for item in audit["hypit_builds"] if item["build_id"] == row["delivery"]["hypit_build_id"])
    before = Path(row["actual_mp4"])
    if sha(before) != row["delivery"]["file_sha256"]:
        raise ValueError(f"Original finished sample no longer matches audit: {key}")
    run = before.parents[1]
    native = run / "native" / key
    mother = load(run / "hypit/mother.json")
    if key.startswith("passenger-"):
        control = staging / "person-synthetic" / key
        blank_vae = run / "native/original/decode/hero.mp4"
        hero = native / "isolated/hero.mp4"
        guide = native / "reference.mp4"
        candidate = run / f"{key}.mp4"
        candidate_record = load(run / "candidates.json")[key]
        if candidate_record["sha256"] != row["delivery"]["original_input_sha256"]:
            raise ValueError(f"Original detail-mix recipe is bound to a different candidate: {key}")
        detail = candidate_record["highpass_guide_share"]
    else:
        control = run.parents[1] / "guides" / key
        if not (control / "controls.npz").is_file():
            control = staging / "person-synthetic/bulk-controls" / key
        blank_vae = run / "native/base-decode/hero.mp4"
        hero = run / "native/group-decoded" / build["name"] / key / "hero.mp4"
        guide = native / "guide.mp4"
        candidate = native / "candidate.mp4"
        detail = 0.
    paths = {"mother": run / "hypit" / mother["run"] / "sized-master.mp4", "blank_vae": blank_vae,
             "guide": guide, "isolated_vae": hero, "candidate": candidate, "before": before}
    if sha(hero) != row["model_vae_decode"]["output_sha256"] or sha(guide) != row["model_vae_encode"]["input_sha256"]:
        raise ValueError(f"Actual original ModelArts lineage changed: {key}")
    if sha(candidate) != row["delivery"]["original_input_sha256"]:
        raise ValueError(f"Actual Hypit input changed: {key}")
    if sha(control / "controls.npz") != row["control_sha256"]:
        raise ValueError(f"Frozen portrait control changed: {key}")
    if (sha(paths["mother"]) != mother["outputs"][0]["source_sha256"]
            or sha(blank_vae) != load(blank_vae.with_name("decode.json"))["output_sha256"]):
        raise ValueError(f"Mother or original blank-seat VAE reconstruction changed: {key}")
    lineage = {"original_hypit_delivery": row["delivery"], "original_hypit_build": build,
               "original_h3_model_vae_encode": row["model_vae_encode"],
               "original_h3_model_vae_decode": row["model_vae_decode"],
               "original_isolated_weights": row["isolated_weights"], "original_control_sha256": row["control_sha256"],
               "original_hypit_master": mother["outputs"][0],
               "original_hypit_master_path": str(run / "delivery/master.mp4")}
    return paths, control, detail, lineage


def repair_collar(rgb, dx, dy, permitted):
    # Keep each identity's own neck color. Remove only excess light in the
    # narrow join and on the bright V of the retained clothing.
    luma = rgb @ LUMA
    local_neck = np.median(luma[(dy >= 50) & (dy <= 55) & (np.abs(dx) < 21)])
    half_width = 31. - .38*np.clip(dy-53., 0., 12.)
    seam = smoothstep(52., 57., dy) * (1. - smoothstep(63., 67., dy))
    seam *= 1. - smoothstep(half_width-11., half_width, np.abs(dx-2.))
    peak = smoothstep(61., 65., dy) * (1. - smoothstep(69., 74., dy))
    peak *= 1. - smoothstep(6., 19., np.abs(dx-3.))
    neck_excess = np.clip(luma - (local_neck + 4.), 0., 72.)
    v_excess = np.clip(luma - (min(local_neck*.84, 67.) + 5.), 0., 84.)
    reduction = np.maximum(.74*seam*neck_excess, .72*peak*v_excess)*permitted
    ratio = 1. - reduction/np.maximum(luma, 1.)
    return rgb * ratio[..., None]


def per_frame(mother, blank_vae, isolated, candidate, before, matte, guard, centre, detail):
    cx, cy = (round(point) for point in centre)
    x0, x1, y0, y1 = cx-67, cx+68, cy-68, cy+84
    region = (slice(y0, y1), slice(x0, x1))
    dy, dx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dy -= centre[1]
    dx -= centre[0]
    m = matte[region]
    permitted = ((m > 0.) & ~guard[region]).astype(np.float32)
    # The original blend writes the isolated reconstruction delta over the
    # original pixels. In the opaque new head that also restores O-D(O).
    # Cancel that measured seat residue locally without filtering face pixels.
    face = (1.-smoothstep(43., 52., np.abs(dx))) * smoothstep(-66., -55., dy)
    face *= (1.-smoothstep(45., 54., dy)) * smoothstep(.43, .90, m) * permitted
    leakage = mother[region].astype(np.float32) - blank_vae[region]
    residual = leakage - detail*(leakage - cv2.GaussianBlur(leakage, (0, 0), 1.4))
    baseline = before[region].astype(np.float32)
    # Use a common conservative gain because final H.264 transfer can
    # attenuate the measured RGB residue before this analysis.
    face_only = np.clip(baseline - (.94*face*m)[..., None]*residual, 0., 255.)
    both = repair_collar(face_only, dx, dy, permitted)
    focused = (np.abs(dx)<30) & (dy>-42) & (dy<44) & (m>.92) & (face>.97)
    collar = (np.abs(dx-2.)<=19) & (dy>=56) & (dy<=69) & (permitted>0.)
    isolated_crop = isolated[region].astype(np.float32)
    candidate_crop = candidate[region].astype(np.float32)

    def hp(rgb):
        y = rgb @ LUMA
        return y - cv2.GaussianBlur(y, (0, 0), 1.5)

    model_residue = hp(leakage)[focused]
    residuals = [hp(image-isolated_crop)[focused] for image in (candidate_crop, baseline, face_only, both)]
    energy = np.dot(model_residue, model_residue)
    return region, np.uint8(np.rint(face_only)), np.uint8(np.rint(both)), {
        "residual_dot": [float(np.dot(model_residue, value)) for value in residuals],
        "residual_energy": float(energy),
        "residual_norm2": [float(np.dot(value, value)) for value in residuals],
        "face_residual_rgb_mae_vs_isolated_vae": [float(np.mean(np.abs(image-isolated_crop)[focused]))
                                                 for image in (baseline, face_only, both)],
        "collar_luma_p90": [float(np.percentile((image@LUMA)[collar], 90.))
                           for image in (baseline, face_only, both)],
        "collar_luma_adjustment_mean": float(np.mean(((both-face_only)@LUMA)[collar])),
    }


def protect(before, raw, decoded, guards):
    delta = np.abs(decoded.astype(np.int16) - before)
    summary = {}
    for name, mask in guards.items():
        pixels = [row[part] for row, part in zip(delta, mask, strict=True)]
        means = [float(np.mean(values)) for values in pixels]
        raw_changes = sum(np.count_nonzero(np.any(a[part] != b[part], axis=-1))
                          for a, b, part in zip(raw, before, mask, strict=True))
        if raw_changes:
            raise ValueError(f"CPU repair leaked to protected area: {name}")
        summary[name] = {"pixels_changed_before_encoding": int(raw_changes),
                         "encoded_frame_rgb_mae_p95_0_to_255": float(np.percentile(means, 95.))}
    return summary


def stage_summary(measurements):
    x = np.array([row["residual_energy"] for row in measurements]).sum()
    products = np.array([row["residual_dot"] for row in measurements]).sum(axis=0)
    y = np.array([row["residual_norm2"] for row in measurements]).sum(axis=0)
    mean_adjustment = [row["collar_luma_adjustment_mean"] for row in measurements]
    correlations = products / np.sqrt(np.maximum(x*y, 1e-6))
    fit = products / max(x, 1e-6)
    return {
        "image_order_for_residual": ["pre_Hypit_candidate", "actual_Hypit_before", "A_face_only", "B_face_and_collar"],
        "opaque_face_seat_residue_highpass_luma_correlation": correlations.round(4).tolist(),
        "opaque_face_seat_residue_regression_coefficient": fit.round(4).tolist(),
        "opaque_face_RGB_MAE_against_isolated_original_VAE_before_A_B": np.median(
            [row["face_residual_rgb_mae_vs_isolated_vae"] for row in measurements], axis=0).round(3).tolist(),
        "collar_luma_p90_before_A_B_0_to_255_median_over_timeline": np.median(
            [row["collar_luma_p90"] for row in measurements], axis=0).round(3).tolist(),
        "collar_mean_luma_adjustment_second_difference_p95": round(float(
            np.percentile(np.abs(np.diff(mean_adjustment, n=2)), 95)), 3),
    }


def review_board(path, records, columns):
    board = Image.new("RGB", (24+236*len(columns), 60+248*len(records)), "#142835")
    draw = ImageDraw.Draw(board)
    title = ImageFont.truetype(FONT, 20)
    normal = ImageFont.truetype(FONT, 16)
    for col, label in enumerate(columns):
        draw.text((16+236*col, 14), label, font=title, fill="#f3f5f7")
    for row, (label, images) in enumerate(records):
        y = 55+248*row
        draw.text((16, y), label, font=normal, fill="#cbe5ed")
        for col, rgb in enumerate(images):
            board.paste(Image.fromarray(rgb).resize((221, 216), Image.Resampling.LANCZOS), (16+236*col, y+22))
    board.save(path, quality=94, subsampling=0)


def run(key, staging, output, batch_inventory=None, delivery_only=False):
    paths, control, detail, lineage = registered(key, staging, batch_inventory)
    positions = load(control / "control.json")["tracked_eye_midpoints_xy"]
    with np.load(control / "controls.npz", allow_pickle=False) as file:
        matte = file["matte"]
        guards = {name: file[name] > 0. for name in file.files if name.startswith("guard_")}
    allowed = np.logical_or.reduce(tuple(guards.values()))
    before = read(paths["before"])
    mother, neutral, isolated, candidate = [read(paths[name]) for name in ("mother", "blank_vae", "isolated_vae", "candidate")]
    result_a, result_b = (None if delivery_only else before.copy()), before.copy()
    measurements = []
    for frame, (m, guard, eye) in enumerate(zip(matte, allowed, positions, strict=True)):
        region, first, second, metrics = per_frame(mother[frame], neutral[frame], isolated[frame],
                                                   candidate[frame], before[frame], m, guard, eye, detail)
        if result_a is not None:
            result_a[frame][region] = first
        result_b[frame][region] = second
        measurements.append(metrics)
    del mother, neutral, isolated, candidate, matte, allowed
    directory = output / key
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"id": key, "stages": {name: str(path) for name, path in paths.items()},
               "source_sha256": sha(paths["before"]), "registered_guide_highpass_share": detail,
               "common_seat_residual_gain": .94, "original_provenance": lineage, **stage_summary(measurements)}
    views = [before]
    for label, video in (("A-face-only", result_a), ("B-face-and-collar", result_b)):
        if video is None:
            continue
        path = directory / f"{label}-video-only.mp4"
        write(path, video)
        decoded = read(path)
        summary[label] = {"path": str(path), "file_sha256": sha(path), "video_only": True,
                          "protected_regions": protect(before, video, decoded, guards)}
        views.append(decoded)
    (directory / "repair-receipt.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if delivery_only:
        return summary, None
    content = []
    for frame in TIMES:
        cx, cy = [round(point) for point in positions[frame]]
        content.append((f"{key}   {frame/24:.2f} 秒",
                        [view[frame, cy-51:cy+77, cx-65:cx+65] for view in views]))
    review_board(directory / "whole-timeline-review.jpg", content, ["原 Hypit 成片", "A 脸部去空座残影", "B 加修领口亮缝"])
    summary["contact_sheet"] = str(directory / "whole-timeline-review.jpg")
    return summary, content[1]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--keys", nargs="+")
    cli.add_argument("--batch-run", type=Path, action="append", help="Original NPU batch directory; may be repeated.")
    cli.add_argument("--delivery-only", action="store_true", help="Emit the B video-only picture and receipt.")
    cli.add_argument("--staging", type=Path, default=RUNTIME)
    cli.add_argument("--output", type=Path, default=WORK)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = None
    if args.batch_run:
        inventory = {}
        for batch in args.batch_run:
            rows = read_batch(batch.resolve())
            if inventory.keys() & rows.keys():
                raise ValueError(f"Duplicate variants across selected source batches: {batch}")
            inventory.update(rows)
    keys = args.keys or (list(inventory) if inventory else SAMPLES)
    reviews, gallery = [], []
    for key in keys:
        state, display = run(key, args.staging.resolve(), args.output.resolve(), inventory, args.delivery_only)
        reviews.append(state)
        gallery.append(display)
        print(json.dumps({name: state[name] for name in ("id", "opaque_face_seat_residue_highpass_luma_correlation",
                                                         "collar_luma_p90_before_A_B_0_to_255_median_over_timeline")},
                         ensure_ascii=False), flush=True)
    if not args.delivery_only:
        review_board(args.output / "repair-3s.jpg", gallery, ["原 Hypit 成片", "A 脸部去空座残影", "B 加修领口亮缝"])
    report = {"scope": "CPU-only repair proposal applied to frozen actual clips; no new ModelArts or Hypit export",
              "frame_clock": {"resolution": [576, 384], "frames": 144, "fps": 24, "seconds": 6},
              "new_H3_calls": 0, "new_Hypit_builds": 0, "video_only": True, "rows": reviews}
    (args.output / "ab-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
