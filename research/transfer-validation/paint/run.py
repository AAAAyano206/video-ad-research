"""Audit same-shot native paint input lineage and export a shared finishing rule through Hypit."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/transfer-validation/paint"
ARCHIVE = ROOT / ".runtime/paint-showcase/alternative"
SOURCE = ROOT / ".runtime/paint-realism-review/red-reference/hero.mp4"
SOURCE_RECEIPT = ROOT / "research/paint-realism-review/evidence/native-reference.json"
FROZEN_SILVER = ROOT / ".runtime/fresh100/sources/master.mp4"
ARMS = {"balanced": ARCHIVE, "royal": ARCHIVE / "royal", "spectral": ARCHIVE / "spectral"}
HEIGHT, WIDTH, FRAMES = 256, 384, 144
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
BLUE_DIRECTION = np.array([-.49, -.11, .86], dtype=np.float32)
BLUE_DIRECTION -= BLUE_DIRECTION @ LUMA
BLUE_DIRECTION /= BLUE_DIRECTION[2] - BLUE_DIRECTION[0]
RUBRIC = json.loads((HERE / "rubric.json").read_text())
cv2.setNumThreads(2)
sys.path.insert(0, str(ROOT / "research/paint-retake"))
import present


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def demand_hash(path, expected):
    current = digest(path)
    if current != expected:
        raise ValueError(f"Archive lineage mismatch at {path.relative_to(ROOT)}")
    return current


def read(path):
    raw = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", path, "-an",
         "-frames:v", str(FRAMES), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=45)
    return np.frombuffer(raw, np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def write(path, pics):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-", "-an",
         "-c:v", "libx264rgb", "-preset", "fast", "-crf", "0", path],
        input=pics.tobytes(), check=True, timeout=90)
    if not np.array_equal(read(path), pics):
        raise RuntimeError(f"Non-exact RGB interchange for {path}")


def verified_arm(name):
    folder = ARMS[name]
    receipt = json.loads((folder / "summary.json").read_text())
    jobs = receipt["original_vae_jobs"]
    shape = ["source", "guide", "source_decode", "edited_decode"]
    bindings = {
        "scope.npz": receipt["scope_sha256"],
        "source/reference.mp4": jobs["source"]["input_sha256"],
        "source/code.latent": jobs["source"]["output_sha256"],
        "source/hero.mp4": jobs["source_decode"]["output_sha256"],
        "guide/reference.mp4": jobs["guide"]["input_sha256"],
        "guide/code.latent": jobs["guide"]["output_sha256"],
        "trial/edited.latent": jobs["edited_decode"]["input_sha256"],
        "trial/hero.mp4": jobs["edited_decode"]["output_sha256"],
        "raw/variant-001.mp4": receipt["candidate_source_sha256"],
        "delivery/variants/variant-001.mp4": receipt["candidate"]["file_sha256"],
    }
    for key, expected in bindings.items():
        demand_hash(folder / key, expected)
    if (receipt["source_sha256"] != digest(SOURCE)
            or jobs["source_decode"]["input_sha256"] != bindings["source/code.latent"]
            or jobs["edited_decode"]["input_sha256"] != bindings["trial/edited.latent"]):
        raise ValueError(f"{name}: chain between inputs and outputs broken")
    rank = receipt["isolated_rank_one_projection"]
    if not (rank["rank"] == 1 and rank["guard_activation_rmse_after"] < rank["guard_activation_rmse_before"]):
        raise ValueError(f"{name}: invalid held-out rank-one guard")
    with np.load(folder / "scope.npz", allow_pickle=False) as fields:
        paint, guard = fields["paint"].astype(np.float32), fields["guard"].astype(np.float32)
    return read(folder / "raw/variant-001.mp4"), read(folder / "guide/reference.mp4"), paint, guard, {
        "validated_input_sha256": bindings,
        "older_hypit_sha256": bindings["delivery/variants/variant-001.mp4"],
        "archive_scope_sha256": receipt["scope_sha256"],
        "rank_one_projection": rank,
        "native_jobs": {key: {k: jobs[key].get(k) for k in ("input_sha256", "output_sha256", "seconds")}
                        for key in shape},
    }


def luma_texture(pictures):
    luma = pictures @ LUMA
    return np.stack([plane - cv2.GaussianBlur(plane, (0, 0), 2.3) for plane in luma])


def pigments(pictures):
    return pictures[..., 2].astype(np.float32) - pictures[..., 0]


def retain_cobalt(source, baseline, target, paint, guard, pass_number):
    # Existing native VAE picture provides exposure, reflection and fine geometry.
    # Anchor only blue-minus-red on the same-shot target decoded at the same scale.
    # A source-guided high-pass step only repairs contrast missing in the native
    # paint, with no fill outside supported paint or on protected optics.
    outside = paint == 0
    alpha = np.clip(1.26 * paint, 0, 1) * np.clip(1 - guard, 0, 1)
    alpha[guard >= .65] = 0
    picture = np.where((guard >= .65)[..., None], source, baseline).astype(np.float32)
    if pass_number >= 2:
        # Compact gamut compression moves the first few levels above dark clipping
        # while preserving original high-frequency reflections. Enforce the total
        # response only within matte, independently of the intensity of the paint.
        source_luma = source @ LUMA
        picture_luma = picture @ LUMA
        source_texture = luma_texture(source)
        picture_texture = luma_texture(picture)
        floor = np.maximum(.55 * source_luma + 3., 16.)
        lift = np.minimum(np.maximum(floor - picture_luma, 0.), 8.) * .63
        detail = np.clip(.53 * (source_texture - picture_texture), -4., 4.)
        picture += (alpha * (lift + detail))[..., None]
    difference = (pigments(target) - pigments(picture))
    correction = np.clip((.82 if pass_number == 1 else .95) * difference, -39., 39.) * alpha
    shift = correction[..., None] * BLUE_DIRECTION
    palette_room = np.where(shift >= 0, np.maximum(249 - picture, 0), np.maximum(picture, 0))
    scale = np.minimum(1., np.min(palette_room / np.maximum(np.abs(shift), 1.e-6), axis=-1))
    edited = np.rint(np.clip(picture + shift * scale[..., None], 0, 255)).astype(np.uint8)
    edited[outside] = source[outside]
    return edited


def quantile(vals, q):
    return round(float(np.percentile(vals, q)), 5)


def metrics(source, candidate, guide, support, guard):
    core = (support >= .42) & (guard < .35)
    guard = guard >= .65
    outside = support == 0
    sp, cp, gp = [pigments(c) for c in (source, candidate, guide)]
    st, ct = [luma_texture(c) for c in (source, candidate)]
    progress, residual, correlations, gains, guard_rgb, exterior_rgb = [], [], [], [], [], []
    frame_ids = []
    for index, mask in enumerate(core):
        delta = np.mean(np.abs(source[index].astype(np.int16) - candidate[index].astype(np.int16)), axis=-1)
        exterior_rgb.append(np.mean(delta[outside[index]]))
        if np.count_nonzero(guard[index]) >= 30:
            guard_rgb.append(np.mean(delta[guard[index]]))
        useful = mask & ((gp[index] - sp[index]) >= 9)
        if useful.sum() < 55:
            continue
        numerator = np.median((cp[index] - sp[index])[useful])
        denominator = np.median((gp[index] - sp[index])[useful])
        progress.append(numerator / denominator)
        residual.append(np.median((cp[index] - gp[index])[useful]))
        frame_ids.append(index)
        a, b = st[index][mask], ct[index][mask]
        correlations.append(np.corrcoef(a, b)[0, 1] if b.std() > .01 else 0.)
        gains.append(b.std() / max(a.std(), .01))
    if not progress or not guard_rgb:
        raise ValueError("Insufficient same-shot material and protected samples")
    acceleration = np.abs(np.diff(residual, n=2))
    consecutive = np.diff(np.asarray(frame_ids), 1) == 1
    acceleration = acceleration[consecutive[:-1] & consecutive[1:]]
    if not len(acceleration):
        raise ValueError("Insufficient adjacent frames for temporal screening")
    return {
        "valid_paint_frames": len(progress), "paint_progress_p10": quantile(progress, 10),
        "paint_progress_median": quantile(progress, 50),
        "paint_relative_color_flicker_p95": quantile(acceleration, 95),
        "paint_relative_color_flicker_max": round(float(acceleration.max()), 5),
        "source_luma_texture_correlation_median": quantile(correlations, 50),
        "source_luma_texture_gain_p10": quantile(gains, 10),
        "source_luma_texture_gain_p90": quantile(gains, 90),
        "exterior_mean_rgb_by_frame_p95": quantile(exterior_rgb, 95),
        "guard_mean_rgb_by_frame_p95": quantile(guard_rgb, 95),
    }


def gates(report):
    values = RUBRIC["axes"]
    checks = {
        "visible_paint_change_all_shot": report["valid_paint_frames"] >= values["paint_min_valid_frames"],
    }
    for raw, threshold in values.items():
        key, _, end = raw.rpartition("_")
        if key in report:
            checks[key] = report[key] <= threshold if end == "max" else report[key] >= threshold
    return checks


def picture_group(work, variants):
    start = time.monotonic()
    raw = work / "raw"
    raw.mkdir(parents=True)
    for index, pictures in enumerate(variants, 1):
        write(raw / f"variant-{index:03}.mp4", pictures)
    env, _ = present.encoder(work, 2)
    subprocess.run([sys.executable, ROOT / "research/fresh100/delivery.py", "--master", SOURCE,
                    "--decoded", raw, "--count", str(len(variants)), "--group-size", "3", "--jobs", "1",
                    "--output", work / "delivery", "--work", work / "hypit"], env=env, check=True, timeout=190)
    ledger = json.loads((work / "delivery/delivery.json").read_text())
    source_proof = ledger["master"]
    assert ledger["video"] == {"frames":144,"fps":24,"duration_s":6.,"width":384,"height":256}
    lead = work / "delivery/master.mp4"
    demand_hash(lead, source_proof["file_sha256"])
    if not ledger["audio"]["pcm_identical_to_source"] or source_proof["source_sha256"] != digest(SOURCE):
        raise ValueError("Hypit did not lock the recorded original shot audio")
    files = []
    for index, row in enumerate(ledger["variants"], 1):
        transferred = work / "delivery" / row["file"]
        demand_hash(transferred, row["file_sha256"])
        demand_hash(raw / f"variant-{index:03}.mp4", row["source_sha256"])
        if row["decoded_pcm_sha256"] != source_proof["decoded_pcm_sha256"] or row["decoded_frames"] != FRAMES:
            raise ValueError("Variant clock or PCM is not identical to the rebuilt master")
        files.append(transferred)
    return lead, files, ledger, time.monotonic() - start


def board(path, paints, name, measurements):
    frames = [24, 64, 110, 134]
    colors = {"dark": "#142432", "ink": "#f6fafc", "soft":"#b7d0da"}
    width, height = 1520, 1110
    picture = Image.new("RGB", (width, height), colors["dark"])
    draw = ImageDraw.Draw(picture)
    draw.text((25, 16), f"同场景备用母版｜{name} 钴蓝", fill=colors["ink"], font=present.font(36, True))
    ordered = ["原 H3 母版", "既有隔离 VAE 成片", "共享规则的新 Hypit 导出", "同镜头目标色引导"]
    for col, (title, rgb) in enumerate(zip(ordered, paints, strict=True)):
        x = 24 + 374 * col
        draw.text((x, 76), title, fill=colors["soft"], font=present.font(24, True))
        for row, frame in enumerate(frames):
            y = 120 + row * 233
            shot = Image.fromarray(rgb[frame]).resize((354, 236), Image.Resampling.LANCZOS)
            picture.paste(shot.crop((0, 4, 354, 221)), (x, y))
            draw.rounded_rectangle((x+6,y+6,x+111,y+35), 5, fill=colors["dark"])
            draw.text((x+13,y+8), f"{frame/24:.2f} 秒", fill=colors["ink"], font=present.font(19))
    draw.text((26, 1060), f"相对目标色跳动 P95 {measurements[0]:.2f} → {measurements[1]:.2f} | 144 帧，母版原声逐样本一致",
              fill=colors["soft"], font=present.font(23))
    picture.save(path, quality=95, subsampling=0)


def run(label, pass_number, publish):
    work = WORK / label
    spec = json.loads(SOURCE_RECEIPT.read_text())
    demand_hash(FROZEN_SILVER, spec["reference_sha256"])
    demand_hash(SOURCE, spec["video_sha256"])
    if digest(SOURCE) == digest(FROZEN_SILVER):
        raise ValueError("A new master is required")
    if work.exists():
        raise FileExistsError(work)
    work.mkdir(parents=True)
    source = read(SOURCE)
    variants = []
    names = list(ARMS)
    unchanged = {}
    for name in names:
        baseraw, guide, support, guard, native = verified_arm(name)
        candidate = retain_cobalt(source, baseraw, guide, support, guard, pass_number)
        changed = int(np.count_nonzero(np.any(candidate != source, axis=-1) & (support == 0)))
        if changed:
            raise ValueError("Finished material escaped physically tracked paint")
        variants.extend([baseraw, candidate])
        unchanged[name] = changed, native
    lead, files, ledger, elapsed = picture_group(work, variants)
    mother = read(lead)
    evidence = {"scope": RUBRIC["scope"], "original_model_receipt_sha256":digest(SOURCE_RECEIPT),
                "original_source_sha256": digest(SOURCE), "related_silver_master_sha256": digest(FROZEN_SILVER),
                "rubric_sha256": digest(HERE / "rubric.json"), "arm": pass_number,
                "media_delivery_seconds_wall": round(elapsed, 3), "new_video_model_calls": 0,
                "new_vae_calls": 0, "actual_hypit_builds": len(ledger["hypit_builds"]),
                "hypit_delivery_sha256": digest(work / "delivery/delivery.json"), "mother":ledger["master"],
                "scope_limits":["related same-coast camera and car, not an independent new location",
                                "one dark base coat, three versions of one cobalt family",
                                "same-shot authored color guides are grade targets, not ground-truth reflectance"],
                "orders": {}}
    for index, name in enumerate(names):
        _, guide, support, guard, _ = verified_arm(name)
        old, fresh = [read(clip) for clip in files[index*2:index*2+2]]
        control, benchmark, result = [metrics(mother, c, guide, support, guard) for c in (mother, old, fresh)]
        row = evidence["orders"][name] = {
            "outside_support_pre_encode_changed_pixels": unchanged[name][0], "native":unchanged[name][1],
            "unchanged_color_negative_control": control, "unchanged_control_gates": gates(control),
            "reissued_archive_baseline": benchmark, "baseline_gates": gates(benchmark),
            "candidate": result, "candidate_gates": gates(result),
            "old_hypit_receipt": ledger["variants"][index*2],
            "new_hypit_receipt": ledger["variants"][index*2+1],
        }
        assert row["unchanged_control_gates"]["paint_progress_median"] is False
        board(work / f"{name}-compare.jpg", [mother, old, fresh,guide], name,
              (benchmark["paint_relative_color_flicker_p95"],result["paint_relative_color_flicker_p95"]))
    evidence["passed"] = sum(all(row["candidate_gates"].values()) for row in evidence["orders"].values())
    evidence["baseline_passed"] = sum(all(row["baseline_gates"].values()) for row in evidence["orders"].values())
    prefix = work / "receipt.json"
    prefix.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    if publish:
        target = HERE / "evidence"
        target.mkdir(exist_ok=True)
        shutil.copyfile(lead, target / "coast-burgundy-master.mp4")
        for index, name in enumerate(names):
            shutil.copyfile(files[index*2], target / f"{name}-before.mp4")
            shutil.copyfile(files[index*2+1], target / f"{name}-after.mp4")
            shutil.copyfile(work / f"{name}-compare.jpg", target / f"{name}-compare.jpg")
        shutil.copyfile(prefix, target / "receipt.json")
    print(f"{label}: baseline {evidence['baseline_passed']}/3, new {evidence['passed']}/3; {prefix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--arm", type=int, choices=(1, 2), default=1)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run(args.label, args.arm, args.publish)
