"""Compose independently qualified same-shot H3 variants, emit and check actual Hypit media."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = ROOT / ".runtime"
QUALITY = ROOT / "research/quality-round"
ARCHIVES = RUNTIME / "quality-round"
sys.path.insert(0, str(QUALITY / "wheel-badge"))
sys.path.insert(0, str(HERE.parent))
from build_review import pcm_digest
import finish as ref  # noqa: E402

SOURCE = "automotive-ad-offline-demo/media/wheels/master.mp4"
WHEELS = ("wheel-027", "wheel-046")
SCENES = {"weather": "cached-v3", "environment": "cached-v2"}
RUBRIC = json.loads((HERE / "rubric.json").read_text())
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def read(path):
    return json.loads(path.read_text())


def same(path, expected):
    if ref.native.digest(path) != expected:
        raise ValueError(f"Fingerprint mismatch: {path.name}")
    return path


def scene_data(kind, revision, common, sized_sha):
    directory = ARCHIVES / "scene-weather"
    evidence = QUALITY / "scene-weather/evidence"
    receipt = read(evidence / f"{kind}-metrics.json")
    if (not receipt["strict_technical_and_local_objective_pass"] or receipt["cached_isolated_weight_rank"] != 3
            or receipt["production_checkpoint_written"] or receipt["source_sha256"] != ref.native.MASTER_SHA256
            or receipt["input_binding"]["sized_source_sha256"] != sized_sha):
        raise ValueError(f"{kind}: the archived scene branch has incompatible source or isolation evidence")
    actual = same(evidence / f"{kind}-refined.mp4", receipt["new_video_sha256"])
    guide_path = same(directory / "guides" / kind / "controls.npz", receipt["controls_sha256"])
    with np.load(guide_path, allow_pickle=False) as data:
        matte, guide = data["matte"], data["guide"]
        guards = {key: data[key] > 0 for key in data.files if key.startswith("guard_")}
    if not np.array_equal(guide[matte == 0], common[matte == 0]):
        raise ValueError(f"{kind}: the guide changed pixels outside its own mask")
    build_path = directory / kind / revision / "hypit" / f"{kind}-quality.json"
    prior_delivery = read(build_path)
    row = prior_delivery["outputs"][0]
    if row["file_sha256"] != receipt["new_video_sha256"]:
        raise ValueError(f"{kind}: scene result differs from its original Hypit receipt")
    prior_candidate = directory / kind / revision / "candidate.mp4"
    decoded = ref.native.high.read(same(prior_candidate, row["original_input_sha256"]))
    return matte, guards, ref.native.high.read(actual), decoded, receipt


def wheel_data(key, shot, sized_sha):
    directory = ARCHIVES / "wheel-badge" / key
    evidence = QUALITY / "wheel-badge/evidence"
    receipt = read(evidence / f"{key}-summary.json")
    before_receipt = read(ref.WHEEL_REFERENCE / "delivery" / f"{key}.json")
    weight_guard = before_receipt["original_h3"]["weight_guard"]
    if (not receipt["technical_candidate_pass"] or not receipt["reflection_proxy_improves_by_at_least_12pct_both_sides"]
            or before_receipt["sized_master_sha256"] != sized_sha or weight_guard["rank"] != 3
            or weight_guard["production_weight_written"]):
        raise ValueError(f"{key}: the archived wheel branch has incompatible source or isolation evidence")
    same(ref.wheels.MATTES, before_receipt["mattes_sha256"])
    native_guide = same(ref.WHEEL_REFERENCE / "native" / key / "reference.mp4",
                        before_receipt["original_h3"]["guide_sha256"])
    actual = same(evidence / f"{key}.mp4", receipt["hypit"]["output"]["file_sha256"])
    prior_candidate = directory / f"{key}-input.mp4"
    pixels = ref.native.high.read(same(prior_candidate, receipt["hypit"]["output"]["original_input_sha256"]))
    if shot.matte.shape != pixels.shape[:3]:
        raise ValueError(f"{key}: wheel masks don't match the rendered sequence")
    return ref.native.high.read(actual), pixels, ref.native.high.read(native_guide), receipt


def squared_fade(matte):
    fraction = np.clip((matte - 0.10) / 0.60, 0, 1)
    return fraction * fraction * (3 - 2*fraction)


def combine(source, wheel, scene, wheel_matte, scene_matte):
    if np.any((wheel_matte >= .10) & (scene_matte >= .10)):
        raise ValueError("Direct composition requires disjoint substantive supports; route overlapping orders to a joint guide.")
    # Prior candidates already contain their own edge alpha. Use the verified
    # support to zero codec leakage, then assign overlap to the protected rim.
    rim = wheel.astype(np.int16) - source
    distant = scene.astype(np.int16) - source
    rim[wheel_matte == 0] = 0
    distant[scene_matte == 0] = 0
    distant[wheel_matte >= .70] = 0
    fraction = squared_fade(wheel_matte)
    delta = rim + distant * (1. - fraction[..., None])
    return np.rint(np.clip(source + delta, 0, 255)).astype(np.uint8)


def channel_error(first, second):
    return np.abs(first.astype(np.int16)-second).mean(axis=3, dtype=np.float32)


def per_frame(field, selectors):
    return np.array([float(row[selector].mean()) if selector.any() else 0.
                     for row, selector in zip(field, selectors, strict=True)])


def fidelity(master, composite, target, area):
    original_delta = channel_error(master, target)
    active = (original_delta >= RUBRIC["minimum_single_edit_visible_rgb_mae_to_master"]) & area
    count = active.sum(axis=(1,2))
    signal = per_frame(original_delta, active)
    error = per_frame(channel_error(composite, target), active)
    return {"minimum_pixels_per_frame":int(count.min()),
            "target_signal_rgb_mae_median": float(np.median(signal)),
            "candidate_error_rgb_mae_median": float(np.median(error)),
            "p95_error_fraction_vs_edit_signal":float(np.quantile(error/np.maximum(signal, .01), .95))}, active


def summarize(master, candidate, rim, scene, shot, scene_matte, scene_guards, wheel_screen):
    rim_stats, _ = fidelity(master, candidate, rim, shot.matte >= .70)
    scene_stats, pose = fidelity(master, candidate, scene, (scene_matte >= .50) & (shot.matte <= .02))
    peaks = dict()
    error = channel_error(master, candidate)
    for label, matte in scene_guards.items():
        protected = matte & (shot.matte == 0)
        peaks[label] = float(np.quantile(per_frame(error, protected), .95))
    peaks["outside_both_registered_supports"] = float(np.quantile(
        per_frame(error, (scene_matte == 0) & (shot.matte == 0)), .95))
    signed = per_frame((candidate.astype(np.int16)-scene).mean(axis=3, dtype=np.float32), pose)
    jitter = float(np.quantile(np.abs(np.diff(signed, n=2)), .95))
    per_target = {name + "_target_visible_and_retained":
                  stats["minimum_pixels_per_frame"] >= RUBRIC["minimum_measured_pixels_per_target_per_frame"]
                  and stats["p95_error_fraction_vs_edit_signal"] <= RUBRIC["maximum_target_error_to_single_edit_fraction"]
                  for name,stats in (("wheel",rim_stats),("scene",scene_stats))}
    gates = {**per_target,
             "registered_protected_areas":max(peaks.values()) <= RUBRIC["maximum_protected_or_unedited_p95_rgb_mae_to_master"],
             "scene_temporal_residual":jitter <= RUBRIC["maximum_p95_consecutive_second_difference_of_signed_scene_residual"],
             "wheel_contact_rim_and_phase":all(wheel_screen.values()) if wheel_screen else None}
    return {"checks":gates, "wheel":rim_stats, "scene":scene_stats,
            "protection_mean_absolute_rgb_error_p95":peaks, "scene_residual_second_difference_p95":jitter,
            "wheel_checks":wheel_screen, "scope_pass":all(gates.values())}


def board(path, title, clips):
    font = ImageFont.truetype(FONT, 24)
    large = ImageFont.truetype(FONT, 31)
    picture = Image.new("RGB", (1600, 990), "#132632")
    draw = ImageDraw.Draw(picture)
    draw.text((18,12), title, fill="#f4f7f9", font=large)
    for col, (title, frames) in enumerate(clips):
        x = 12 + col*397
        draw.text((x,61),title,fill="#cae3e8",font=font)
        for row, i in enumerate((36, 72, 134)):
            y = 100 + row*292
            draw.text((x,y),f"{i/24:.2f} 秒",fill="white",font=font)
            frame = Image.fromarray(frames[i]).resize((382,255), Image.Resampling.LANCZOS)
            picture.paste(frame,(x,y+28))
    picture.save(path, quality=94, subsampling=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True, help="Unused runtime folder for the native builds.")
    cli.add_argument("--publication",type=Path,default=HERE/"evidence")
    args = cli.parse_args()
    ImageFont.truetype(FONT, 24)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    args.publication.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cv2.setNumThreads(2)
    receipt = read(ref.WHEEL_REFERENCE / "hypit/mother.json")
    stem = ref.WHEEL_REFERENCE / "hypit" / receipt["run"]
    sized_sha = receipt["outputs"][0]["source_sha256"]
    source = ref.native.high.read(same(stem / "sized-master.mp4", sized_sha))
    master_path = same(ROOT / SOURCE, receipt["outputs"][0]["file_sha256"])
    master = ref.native.high.read(master_path)
    size, poses = ref.wheels.wheel_review.geometry(ref.wheels.POSES)
    mattes = ref.wheels.wheel_review.read_masks(ref.wheels.MATTES, size)
    shot = ref.tracked_shot(source, poses, mattes, ref.wheels.PARTS)
    checker = ref.wheel_audit.WheelAudit(shot, master_path)
    audio = same(stem / "continuous-audio.m4a", receipt["audio_file_sha256"])
    expected_audio = pcm_digest(master_path)
    if expected_audio != receipt["outputs"][0]["decoded_pcm_sha256"]:
        raise ValueError("The Hypit mother file and its decoded audio receipt differ")

    rows = []
    for kind, revision in SCENES.items():
        matte, guards, scene_final, scene_in, scene_receipt = scene_data(kind, revision, source, sized_sha)
        for key in WHEELS:
            wheel_final, wheel_in, guide, wheel_receipt = wheel_data(key, shot, sized_sha)
            combined = combine(source, wheel_in, scene_in, shot.matte, matte)
            combined_support = (shot.matte > 0) | (matte > 0)
            before_exact = bool(np.array_equal(combined[~combined_support], source[~combined_support]))
            if not before_exact:
                raise ValueError(f"{kind}/{key}: an unedited pixel changed before encoding")
            identifier = f"{kind}-{key}"
            final, hypit = ref.finish_arm(work/identifier, identifier, combined, ref.WHEEL_REFERENCE)
            actual = ref.native.high.read(final)
            actual_guard = checker.difference(actual)
            motion = ref.wheel_audit.measure_phase(checker, actual, lambda k: checker.phase(guide,k), ref.WHEEL_ARMS[key])
            wheel_checks = ref.wheel_audit.screen(actual_guard, motion)
            del wheel_checks["outside_continuity"]
            metrics = summarize(master, actual, wheel_final, scene_final, shot, matte, guards, wheel_checks)
            # The published single-scene result represents the final whole-frame
            # replacement control. It has the right time/audio and loses choice 1.
            collapsed = summarize(master, scene_final, wheel_final, scene_final, shot, matte, guards, {})
            collapsed["unmeasured_fields"] = ["wheel_contact_rim_and_phase"]
            metrics["phase"] = motion
            pcm_ok = pcm_digest(final) == expected_audio
            if not pcm_ok or hypit["output"]["decoded_frames"] != RUBRIC["clock"]["frames"]:
                raise ValueError(f"{identifier}: Hypit output differs from the original audio or timeline")
            row = {"id":identifier, "strict_pass":bool(metrics["scope_pass"] and before_exact and pcm_ok),
                   "final_sha256":hypit["output"]["file_sha256"], "hypit_build":hypit["build"],
                   "wheel_source_output_sha256":wheel_receipt["hypit"]["output"]["file_sha256"],
                   "scene_source_output_sha256":scene_receipt["new_video_sha256"],
                   "original_local_candidate_sha256":hypit["output"]["original_input_sha256"],
                   "exact_pcm":pcm_ok, "exact_outside_support_pre_encode":before_exact,
                   "mean_overlap_pixels":float(((shot.matte >= .10)&(matte >= .10)).sum(axis=(1,2)).mean()),
                   "actual":metrics, "last_whole_frame_overwrite_control":collapsed}
            rows.append(row)
            print(identifier,row["strict_pass"],metrics["checks"],flush=True)
            if row["strict_pass"]:
                shutil.copyfile(final, args.publication / f"{identifier}.mp4")
            if key == "wheel-027":
                scene_label = "雨后路面" if kind == "weather" else "远景花田"
                board(args.publication / f"{kind}-wheel-comparison.jpg", f"同一订单同时换轮毂和{scene_label}",
                      (("原 H3 母版",master),("仅换轮毂",wheel_final),
                       (f"仅做{scene_label}",scene_final),("同单同时交付",actual)))
    result = {"original_h3_master_sha256":ref.native.MASTER_SHA256, "sized_master_sha256":sized_sha,
              "reference_master":SOURCE, "reference_master_sha256":receipt["outputs"][0]["file_sha256"],
              "source_pcm_sha256":expected_audio, "rubric_sha256":ref.native.digest(HERE/"rubric.json"),
              "new_modelarts_calls":0,"new_text_to_video_calls":0,
              "local_elapsed_s":time.perf_counter()-started, "orders":rows}
    (args.publication/"composition.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
