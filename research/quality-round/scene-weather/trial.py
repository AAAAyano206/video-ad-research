"""Run the coastal environment / wet-road A/B and audit complete Hypit media."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from relight import (ASSET, BODY, ENV, H, N, ROAD, ROOT, RUNTIME, W, calibrated_inputs,
                     environment, read, save_guide, wet_road)

WORK = RUNTIME / "quality-round/scene-weather"
PUBLIC = Path(__file__).resolve().parent / "evidence"
ENV_A = RUNTIME / "remaining-delivery/environment-batches/npu-runs/env-01"
WET_A = ROAD / "npu-runs/pilot"
sys.path.insert(0, str(ROOT / "research/replacement-weather-batch"))
from deliver_batch import control, delivery, dump, high, measure, part_picture  # noqa: E402

A_ARCHIVES = {
    "environment": (ENV_A, "pano-flower-road", ASSET/"controls.npz"),
    "weather": (WET_A, "wet-001", ROAD/"guides/wet-001/controls.npz"),
}
GATE = {
    "rgb_protection_per_frame_mae_p95_max": 1.8,
    "max_reference_error_ratio_vs_mother": .66,
    "min_reference_error_reduction_ratio_vs_already_published_baseline": .15,
    "min_target_rgb_mae_vs_mother": 2.5,
    "min_affected_pixels_per_frame_for_new_local_test": 64,
    "max_second_difference_of_target_residual": 2.0,
}
FRAMES = (8, 36, 72, 112, 134)


def native_archive(kind, original):
    folder, case, old_control = A_ARCHIVES[kind]
    proof = read(folder/"result.json")
    row = next(item for item in proof["rows"] if item["id"] == case)
    raw_candidates = [folder/"native"/case/"decode/hero.mp4"]
    raw_candidates.extend((folder/"native/group-decoded").glob(f"*/{case}/hero.mp4"))
    raw_latents = [folder/"native"/case/"isolated.latent"]
    raw_decode = next(p for p in raw_candidates if p.is_file() and BODY.digest(p) == row["model_vae_decode"]["output_sha256"])
    neutral = folder/"native/base-decode/hero.mp4"
    published = folder/"delivery"/f"{case}.mp4"
    if (proof["original_master_sha256"] != BODY.MASTER_SHA256
            or BODY.digest(folder/"native/base-encode/code.latent") != proof["mother_vae_encode"]["output_sha256"]
            or BODY.digest(neutral) != proof["mother_vae_decode"]["output_sha256"]
            or BODY.digest(published) != row["hypit"]["file_sha256"]
            or BODY.digest(old_control) != row["control"]["controls_sha256"]
            or BODY.digest(raw_latents[0]) != row["model_vae_decode"]["input_sha256"]
            or row["isolated_weights"]["production_weight_written"]
            or not proof["production_processes_unchanged"]
            or not row["quality"]["technical_pass"]):
        raise ValueError(f"The real original H3 VAE or Hypit receipt failed for {case}")
    old_guide, old_mask, _, _ = control(old_control, original, ENV.base.SIZED_SHA)
    residual = high.read(raw_decode).astype(np.float32) - high.read(neutral)
    return folder, case, row, published, residual, old_guide, old_mask


def verify_clock(path, expected_audio):
    ffprobe = shutil.which("ffprobe")
    rows = json.loads(subprocess.check_output(
        [ffprobe, "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,nb_read_frames,width,height,r_frame_rate,duration", "-of", "json", str(path)],
        timeout=16))
    video = next(row for row in rows["streams"] if row["codec_type"] == "video")
    if ((int(video["nb_read_frames"]), video["width"], video["height"], video["r_frame_rate"]) != (144,W,H,"24/1")
            or float(video["duration"]) != 6.):
        raise RuntimeError("Delivered movie differs from the fixed coastal timeline")
    output_pcm = subprocess.check_output(
        [shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-ar", str(delivery.native.SAMPLE_RATE), "-ac", "2",
         "-f", "s16le", "-acodec", "pcm_s16le", "-"], timeout=16)
    import hashlib
    found = hashlib.sha256(output_pcm).hexdigest()
    if found != expected_audio:
        raise ValueError("Actual Hypit result does not reproduce the original source PCM")
    return {"decoded_frames":144, "fps":24, "seconds":6, "decoded_pcm_sha256": found}


def representative_sheet(path, key, original, before, after):
    large = ImageFont.truetype(ENV.base.FONT, 31)
    small = ImageFont.truetype(ENV.base.FONT, 21)
    board = Image.new("RGB", (1494, 90+355*len(FRAMES)), "#142732")
    draw = ImageDraw.Draw(board)
    title = "花田远景与近处反光是否接上" if key == "environment" else "雨后车底及天空反光是否落在路面"
    draw.text((24,12), title, fill="#f4f7f9", font=large)
    draw.text((24,54), "左 原 H3 母版，中 既有 Hypit，右 新 Hypit。全为完整实片的同刻帧。", fill="#bcdbde", font=small)
    for number, time in enumerate(FRAMES):
        top = 96 + number * 355
        for col, (clip, label) in enumerate(((original,"原 H3 母版"),(before,"已有成片 A"),(after,"重新交付 B"))):
            left = 19 + 493 * col
            draw.text((left, top), f"{time / 24:.3f} 秒   {label}", fill="white", font=small)
            image = Image.fromarray(clip[time])
            image = image.resize((475,316), Image.Resampling.LANCZOS)
            board.paste(image,(left, top+30))
    board.save(path, quality=91, subsampling=0)


def crop_sheet(path, key, before, after, guide):
    large = ImageFont.truetype(ENV.base.FONT, 28)
    small = ImageFont.truetype(ENV.base.FONT, 21)
    board = Image.new("RGB", (1370, 72+238*3), "#142732")
    draw = ImageDraw.Draw(board)
    title = "局部复查：车窗、肩线与原接地" if key == "environment" else "局部复查：雨后地面、轮胎接地与白线"
    draw.text((18,10), title, fill="#f4f7f9", font=large)
    for number, i in enumerate((36,72,134)):
        top = 62 + number * 238
        extent = (40,108,490,322) if key == "environment" else (30,175,530,384)
        for column, (clip, label) in enumerate(((before,"已有成片 A"),(after,"重新交付 B"),(guide,"配准目标参考"))):
            left = 17 + 451 * column
            draw.text((left,top), f"{i / 24:.3f} 秒  {label}", fill="white", font=small)
            bitmap = Image.fromarray(clip[i]).crop(extent)
            bitmap.thumbnail((435,198), Image.Resampling.LANCZOS)
            board.paste(bitmap,(left,top+29))
    board.save(path, quality=93, subsampling=0)


def component_gate(kind, source, before, after, reference, components):
    mask_name = ("glass", "coat", "road") if kind == "environment" else ("reflected_vehicle", "directional_sky")
    rows = {}
    for name in mask_name:
        matte = components[name]
        # This comparison is deliberately run only where the B guide asks for a
        # visible local change, or the distant replacement would swamp the score.
        meaningful = (matte >= .12) & (np.abs(reference.astype(np.int16) - source).mean(axis=-1) >= 2.0)
        support_count = meaningful.sum(axis=(1,2))
        a_delta, b_delta = ((images.astype(np.int16) - reference).astype(np.float32)
                            for images in (before,after))
        values_a, values_b, residual = [], [], []
        for i, mask in enumerate(meaningful):
            if not mask.any():
                continue
            values_a.append(float(np.abs(a_delta[i,mask]).mean()))
            values_b.append(float(np.abs(b_delta[i,mask]).mean()))
            residual.append(float(b_delta[i,mask].mean()))
        a_mae = float(np.median(values_a)) if values_a else None
        b_mae = float(np.median(values_b)) if values_b else None
        p95 = float(np.percentile(np.abs(np.diff(residual, n=2)),95)) if len(residual) > 2 else None
        # A weak signal is separately flagged; no failed component is dropped
        # from the pass and missing frames are kept in the denominator.
        checks = {
            "visible_for_full_clip": bool(np.all(support_count >= GATE["min_affected_pixels_per_frame_for_new_local_test"])),
            "improves_local_reference": bool(a_mae is not None and b_mae is not None
                                             and b_mae < .85*a_mae),
            "no_local_brightness_jump": bool(p95 is not None and p95 <= 2.),
        }
        rows[name] = {"minimum_affected_pixels": int(support_count.min()),
                      "affected_frames": int((support_count >= 64).sum()),
                      "median_rgb_mae_to_reference_a_b": [a_mae,b_mae],
                      "p95_signed_residual_second_difference_rgb8": p95,
                      "checks": checks,
                      "passed": all(checks.values())}
    return rows


def run_case(kind, public, route, version):
    original = high.read(ENV.base.SIZED)
    controls = WORK/"guides"/kind/"controls.npz"
    guide, matte, guards, control_info = control(controls, original, ENV.base.SIZED_SHA)
    cached, case, row, before_file, residual, old_guide, old_mask = native_archive(kind, original)
    previous = high.read(before_file)
    mother = read(cached/"hypit/mother.json")
    existing_master = cached/"delivery/master.mp4"
    if BODY.digest(existing_master) != mother["outputs"][0]["file_sha256"]:
        raise ValueError("Comparison mother failed native Hypit receipt verification")
    source = high.read(existing_master)
    lab = WORK/kind/f"{route}-{version}"
    lab.mkdir(parents=True, exist_ok=True)
    (lab/"hypit").mkdir(exist_ok=True)
    if route == "cached":
        if kind == "environment":
            # Preserve precisely the previous H3 reconstruction of the far plate.
            # The registered small, independent material-scatter pass is applied only
            # in the new glass/paint/pavement regions. Neither cache nor weights change.
            native = part_picture(original, old_mask, residual)
            edit_delta = guide.astype(np.int16) - old_guide
            candidate = np.clip(native.astype(np.int16) + edit_delta,0,255).astype(np.uint8)
        else:
            # The old VAE already supplied wet pavement structure. Carry that delta
            # only inside both old and new mattes, then update optical cues with a
            # registered difference. Freeze the footprint and road paint for B.
            supported = np.minimum(matte,old_mask)
            native = part_picture(original, supported, residual)
            optical = guide.astype(np.float32) - old_guide
            correction = (guide.astype(np.float32) - original) - supported[...,None]*(old_guide.astype(np.float32)-original)
            delta = .42*optical + .58*correction
            candidate = np.rint(np.clip(native.astype(np.float32) + delta,0,255)).astype(np.uint8)
        candidate[matte == 0.] = original[matte == 0.]
    else:
        raise ValueError("Use the independently scheduled native job runner for a fresh inference")
    if not np.array_equal(candidate[matte==0.], original[matte==0.]):
        raise AssertionError("B exceeded the fixed protection at the pre-encoding boundary")
    movie = lab/"candidate.mp4"
    if not movie.is_file():
        high.output(movie, candidate, 0)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg","ffprobe"))
    sound = cached/"hypit"/mother["run"]/"continuous-audio.m4a"
    receipt = delivery.group_build(lab/"hypit", f"{kind}-quality", {kind:movie},
                                   {kind:BODY.digest(movie)}, ffmpeg, ffprobe, 2, 1,
                                   (sound,mother["audio"]), mother["master_frame_hashes"])
    member = receipt["outputs"][0]
    result = delivery.verified_output(lab/"hypit"/receipt["run"], member)
    actual = high.read(result)
    checks = measure(source, actual, guide, matte, guards)
    locked_pcm = row["hypit"]["decoded_pcm_sha256"]
    clock = verify_clock(result, locked_pcm)
    with np.load(controls.with_name("components.npz"),allow_pickle=False) as data:
        regional = component_gate(kind, original, previous, actual, guide, {key:data[key] for key in data.files})
        halo = {}
        for key in ("line_boundary","undercar_boundary"):
            if key not in data.files:
                continue
            differences = np.abs(actual.astype(np.int16) - source).mean(axis=-1)
            band = data[key]
            p95 = float(np.percentile([float(delta[scope].mean())
                                      for delta,scope in zip(differences,band,strict=True) if scope.any()],95.))
            halo[key] = {"p95_rgb8":p95,"maximum":7.,"passed":p95 <= 7.}
    public.mkdir(parents=True, exist_ok=True)
    copied = public/f"{kind}-refined.mp4"
    shutil.copyfile(result,copied)
    representative_sheet(public/f"{kind}-whole-frames.jpg",kind,source,previous,actual)
    crop_sheet(public/f"{kind}-close-frames.jpg",kind,previous,actual,guide)
    evidence = {
        "category": kind, "route": "original_H3_cached_isolated_VAE_reconstruction_with_new_registered_CPU_optics",
        "source_sha256": BODY.MASTER_SHA256, "baseline_order": case,
        "baseline_publication_sha256": BODY.digest(before_file), "new_video_sha256": BODY.digest(copied),
        "source_isolated_latent_sha256": row["model_vae_decode"]["input_sha256"],
        "cached_original_h3_decode_sha256": row["model_vae_decode"]["output_sha256"],
        "cached_original_h3_checkpoint": row["model_vae_decode"].get("model"),
        "cached_isolated_weight_rank": row["isolated_weights"]["rank"],
        "cached_original_h3_spent_task_seconds": row["model_vae_decode"].get("seconds"),
        "production_checkpoint_written": False, "new_modelarts_calls": 0, "new_text_to_video_calls": 0,
        "new_hypit_build": {**receipt["build"], "decoded_rgb_frames_sha256": member["decoded_rgb_frames_sha256"],
                            "decoded_pcm_sha256": member["decoded_pcm_sha256"]},
        "media": clock, "controls_sha256": BODY.digest(controls), "input_binding": control_info,
        "full_clip_technical": checks, "local_component_ab": regional, "boundary_paint_and_shadow": halo,
        "strict_technical_and_local_objective_pass": bool(checks["technical_pass"]
                                                        and all(entry["passed"] for entry in regional.values())
                                                        and all(entry["passed"] for entry in halo.values())),
        "visual_scope": "One frozen six-second master and one trial variant. Relative-to-registered-guide checks require separate visual scrutiny.",
    }
    dump(public/f"{kind}-metrics.json", evidence)
    print(json.dumps({k:evidence[k] for k in ("category","full_clip_technical","local_component_ab",
                                             "strict_technical_and_local_objective_pass")},ensure_ascii=False),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=("environment","weather"))
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--publish",type=Path,default=PUBLIC)
    cli.add_argument("--version",choices=("v2","v3"))
    args = cli.parse_args()
    cv2.setNumThreads(2)
    WORK.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        bundle = (environment if args.kind == "environment" else wet_road)(calibrated_inputs())
        save_guide(WORK/"guides"/args.kind,bundle)
        print(f"Registered {args.kind} controls; available for a future scheduled H3 task.", flush=True)
    if args.run:
        version = args.version or ("v3" if args.kind == "weather" else "v2")
        run_case(args.kind,args.publish,"cached",version)


if __name__ == "__main__":
    main()
