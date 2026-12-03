"""Deliver one real tail-lamp-state and one coupled twilight study."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guides import (ROOT, FONT, DUSK_MASTER, DUSK_SHA, FROZEN_MASTER, REF, SOURCE_SHA,
                    W, H, high, digest, lamp_guides, read, scene_guides)
from run import (FRESH, SHAPE, bounded_vae, delivery, dump, latent, locked_projection,
                 prepare_master, projected, projection, save_latent, state, stock_budget)

WORK = ROOT / ".runtime/quality-round/light-lamp"
WEIGHT = "minimax_h3_video_vae_int8_convrot.safetensors"
LUMA = np.array([.2126, .7152, .0722], np.float32)
GATES = {
    "lamp": {
        "full_on_lens_min_luma": 11.,
        "full_on_body_min_luma": .70,
        "full_on_road_min_luma": 2.3,
        "lighting_schedule_correlation_min": .93,
        "max_off_frame_p95_visible_error": 1.45,
        "max_protected_p95_rgb": 1.75,
        "max_outside_p95_rgb": 1.35,
        "max_lit_timeseries_p95_second_difference": 4.5,
        "min_distinct_supported_frames": 41,
        "max_pre_hypit_lens_outside_approved_delta": 0,
    },
    "scene": {
        "min_coherent_shadow_frames": 137,
        "min_projected_shadow_luma": 3.7,
        "min_sky_color_temperature_shift": 14.,
        "min_glass_warmth_increase": 2.1,
        "min_paint_warmth_increase_over_ambient": 3.7,
        "min_road_texture_correlation": .95,
        "max_protected_p95_over_ambient": 2.1,
        "max_full_timeline_flicker_p95": 2.8,
        "min_alignment_reference_improvement": .38,
    },
}


def prepare(mode, revision):
    settings = (DUSK_MASTER, DUSK_SHA) if mode == "lamp" else FROZEN_MASTER
    work = WORK / (mode if revision == 1 else f"{mode}-v{revision}")
    work.mkdir(parents=True, exist_ok=True)
    sized, mother, sound = prepare_master(work, settings)
    source = high.read(sized)
    guides_file = work / "controls.npz"
    if not guides_file.exists():
        data, provenance = (lamp_guides(source, revision) if mode == "lamp" else scene_guides(source, revision))
        expected = GATES[mode]
        np.savez_compressed(guides_file, **data)
        dump(work / "control.json", {**provenance, "sized_source_sha256": digest(sized),
                                    "source_h3_sha256": settings[1], "controls_sha256": digest(guides_file),
                                    "prespecified_strict_candidate_gates": expected})
    metadata = read(work / "control.json")
    if metadata["sized_source_sha256"] != digest(sized) or metadata["controls_sha256"] != digest(guides_file):
        raise ValueError("Guide does not match either original H3 plate or its archived controls")
    return work, settings, source, mother, sound, guides_file, metadata


def signed_native(input_path, output_path, note_path, op):
    rec = read(note_path)
    if (rec["operation"] != op or rec["model"] != WEIGHT or rec["input_sha256"] != digest(input_path)
            or rec["output_sha256"] != digest(output_path)):
        raise ValueError(f"Could not verify existing original H3 VAE artifact {output_path.name}")
    return {"operation": op, "input_sha256": rec["input_sha256"],
            "output_sha256": rec["output_sha256"], "seconds": rec["seconds"]}


def coast_reuse():
    prior = ROOT / ".runtime/replacement-light-batch"
    anchor = prior / "actual-side-soft/native/original"
    edition = prior / "stock-h3-worker2/native/fill-116"
    timeline = read(prior / "stock-h3-worker2/full-result.json")
    neutral = anchor / "decode/hero.mp4"
    raw = edition / "decode/hero.mp4"
    neutral_native = signed_native(anchor / "code.latent", neutral, anchor / "decode/decode.json", "decode")
    fill_native = signed_native(edition / "isolated.latent", raw, edition / "decode/decode.json", "decode")
    encode = signed_native(anchor / "reference.mp4", anchor / "code.latent", anchor / "encode.json", "encode")
    records = timeline.get("rows") or timeline.get("orders")
    if not isinstance(records, (dict, list)):
        raise ValueError("Archived fill-light source has no completed indexed rows")
    receipt = (records["fill-116"] if isinstance(records, dict)
               else next(row for row in records if row["id"] == "fill-116"))
    guide_encode = signed_native(edition / "reference.mp4", edition / "encode/code.latent",
                                 edition / "encode/encode.json", "encode")
    patch = receipt["isolated_weight_intervention"]
    if (receipt["batch_recipe"]["registered_master"] != FROZEN_MASTER[1]
            or not receipt["quality"]["technical_pass"] or receipt["production_weights_written"]
            or patch["rank"] != 3 or patch["production_weight_written"]
            or patch["heldout_activation_rmse_after"] >= patch["heldout_activation_rmse_before"]
            or receipt["guide_native"]["output_sha256"] != guide_encode["output_sha256"]
            or receipt["isolated_native"]["output_sha256"] != fill_native["output_sha256"]):
        raise ValueError("The archived fill-light job cannot serve as verified isolated H3 paint input")
    return high.read(raw).astype(np.int16) - high.read(neutral), {
        "reuse": "same coast H3 native fill-116 rank-three projection decode delta, rebound to new calculated paint field",
        "archived_native_model_jobs": 4, "new_native_model_jobs": 0,
        "neutral_encode": encode, "neutral_decode": neutral_native, "fill_guide_encode": guide_encode,
        "edited_decode": fill_native, "archived_isolated_weight_intervention": patch,
        "full_archived_batch_sha256": digest(prior / "stock-h3-worker2/full-result.json"),
        "plate_geometry_sha256": SOURCE_SHA, "original_full_batch_order": "fill-116",
        "archived_scope": str(timeline.get("scope", "")),
        "order_was_published": receipt is not None, "fresh_isolated_weight_job": False,
    }


def run_native(mode, work, original, guide, scope, archive, worker):
    """Actual new jobs, available only with the deployed stock memory guard."""
    out = work / "native"
    out.mkdir(exist_ok=True)
    # Never invoke the worker unless the standard installed budget passes.
    budget = stock_budget()
    initial = state(worker)
    if (initial["busy"] or len(initial["free"]) != 2
            or min(initial["free"]) < max(budget["encode_required_free_bytes"], budget["decode_required_free_bytes"])):
        raise RuntimeError("This original H3 work is waiting for sufficient reserved NPU space")
    pid = initial["pids"]

    def call(op, source, folder):
        note = folder / f"{op}.json"
        output = folder / ("hero.mp4" if op == "decode" else "code.latent")
        if note.is_file() and output.is_file():
            return output, signed_native(source, output, note, op)
        folder.mkdir(parents=True, exist_ok=True)
        path, rec = bounded_vae(op, source, folder, worker, pid, budget)
        return path, {k: rec[k] for k in ("operation", "input_sha256", "output_sha256", "seconds")}

    v0, v1 = out / "neutral.mp4", out / "qualified-guide.mp4"
    for path, picture in ((v0, original), (v1, guide)):
        if not path.is_file():
            high.output(path, picture, 0, tail=14)
    neutral_code, neutral_receipt = call("encode", v0, out / "base")
    guide_code, guide_receipt = call("encode", v1, out / "guide")
    base = latent(neutral_code)
    donor = latent(guide_code)
    write_mask = projected(np.asarray(scope, dtype=np.float32), 17)
    if mode == "scene":
        protected = projected(archive["guard"].astype(np.float32), 5)
        border = protected * .85
    else:
        center = projected(np.asarray(scope, dtype=np.float32), 3)
        border = np.clip(1.15 * write_mask - 1.09 * center, 0, .9)
    fitted, guard_review = locked_projection(base, (donor - base), write_mask, border, projection(FRESH))
    outside = np.broadcast_to(write_mask == 0., SHAPE)
    if not np.array_equal(base[outside], fitted[outside]):
        raise ValueError("A proposed edit changed protected latent geometry")
    staged = out / "isolated.latent"
    save_latent(staged, fitted)
    base_picture, base_result = call("decode", neutral_code, out / "base/decode")
    result, result_receipt = call("decode", staged, out / "guide/decode")
    if state(worker)["pids"] != pid:
        raise RuntimeError("Resident original H3 process identities changed during the study")
    return high.read(result).astype(np.int16) - high.read(base_picture), {
        "new_native_model_jobs": 4, "new_original_h3_text_video_jobs": 0, "archive_replayed": False,
        "source": "new original H3 VAE encode, tracked latent edit with equivalent isolated post-quant rank-three, decoded original H3 VAE",
        "encodes": [neutral_receipt, guide_receipt], "decodes": [base_result, result_receipt],
        "isolated_projection": guard_review, "outside_latent_elements_changed": 0,
        "resident_processes_unchanged": True, "production_weight_written": False,
    }


def isolation_prepare(mode, source, archive, work, worker):
    guide = archive["guide"]
    if worker:
        return run_native(mode, work, source, guide, archive["scope"], archive, worker)
    if mode == "scene":
        return coast_reuse()
    return None, {
        "source": "new local photometric guide + real original H3 mother with native Hypit export",
        "new_native_model_jobs": 0, "archived_native_model_jobs": 0,
        "bypassed_native_latent_edit": True,
        "pending": "new original H3 VAE and an isolated, independently held-out weight fit need reserved capacity",
    }


def compose(mode, current, arrays, delta, fresh):
    guide = arrays["guide"]
    if delta is None:
        return guide.copy()
    rows = []
    ab = arrays["ab_guide"]
    paint_maps = arrays["paint"] if mode == "scene" else None
    support_maps = arrays["scope"]
    for i, (base, planned, carrier) in enumerate(zip(current, guide, delta, strict=True)):
        predicted = np.asarray(planned, np.float32)
        if mode == "scene" and not fresh:
            # Use one actual source-native held-out rank 3 output for paint.
            # Its residual has a different color temperature; use its positive
            # normalized luma with the new source-relative warm spectrum.
            paint = paint_maps[i].astype(np.float32)
            registered_delta = np.minimum(23., np.maximum(0., carrier @ LUMA))
            adjusted = cv2.GaussianBlur(registered_delta, (0, 0), 1.4)
            warm_amount = adjusted[..., None] * np.array([1.18, .96, .62], np.float32)
            target_luma = np.maximum(predicted - ab[i].astype(np.float32), 0.)
            main_glint = np.minimum(target_luma, 34) * (.25 * paint[..., None])
            correction = .21 * paint[..., None] * warm_amount - main_glint
            adjusted_frame = predicted + correction
        else:
            a = np.clip(support_maps[i].astype(np.float32) * 2.2, 0., 1.)
            # The graph owns the low-frequency photo; the narrow registered
            # control guards lens fibers and shadow shape lost at VAE scale.
            broad = cv2.GaussianBlur(carrier.astype(np.float32), (0, 0), .95)
            planned_delta = predicted - base.astype(np.float32)
            change = .60 * broad + .40 * planned_delta
            residual = planned_delta - change
            detail = residual - cv2.GaussianBlur(residual, (0, 0), 1.45)
            adjusted_frame = base + (change + .32 * detail) * a[..., None]
        rows.append(np.rint(np.clip(adjusted_frame, 0, 255)).astype(np.uint8))
    return np.stack(rows)


def perform_hypit(work, variant, control, settings, mother, sound, run_name):
    for label, frames in (("ab", control), ("improved", variant)):
        path = work / f"{run_name}-{label}-before-hypit.mp4"
        high.output(path, frames, 0)
    sources = {label: work / f"{run_name}-{label}-before-hypit.mp4" for label in ("ab", "improved")}
    fingerprints = {key: digest(path) for key, path in sources.items()}
    backend = work / "hypit"
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    result = delivery.group_build(backend, run_name, sources, fingerprints, ffmpeg, ffprobe, 2, 1,
                                  sound, mother["master_frame_hashes"])
    out = work / run_name
    out.mkdir(exist_ok=True)
    outputs = {}
    for row, group in ((mother["outputs"][0], mother), *((r, result) for r in result["outputs"])):
        name = row["file"]
        rendered = delivery.verified_output(backend / group["run"], row)
        final = out / name
        shutil.copyfile(rendered, final)
        if digest(final) != row["file_sha256"]:
            raise ValueError("Copying altered authenticated Hypit output")
        outputs[row["id"]] = row
    if len({row["decoded_pcm_sha256"] for row in outputs.values()}) != 1:
        raise ValueError("Hypit output changed the original H3 sound")
    summary = {key: {field: row[field] for field in (
                        "file", "file_sha256", "decoded_rgb_frames_sha256", "decoded_pcm_sha256", "decoded_frames",
                        "hypit_build_id", "original_input_sha256")}
               for key, row in outputs.items()}
    duration = round(result["build"]["build_wall_s"], 3)
    return out, {"original_h3_master_sha256": settings[1], "outputs": summary,
                 "hypit_external_provider_requests": 0, "hypit_local_operations": result["build"]["local_operations"],
                 "hypit_wall_s": duration, "frames": high.N, "width": W, "height": H, "fps": 24}


def per_frame(values, mask, statistic=np.mean, missing=0.):
    return np.asarray([float(statistic(frame[region])) if np.any(region) else missing
                       for frame, region in zip(values, mask, strict=True)])


def percentile(values, p):
    return round(float(np.percentile(values, p)), 4)


def lamp_metrics(source, raw_plate, ab, actual, archive, final):
    thresholds = GATES["lamp"]
    light = (actual.astype(np.int16) - source) @ LUMA
    change = np.abs(actual.astype(np.int16) - source).mean(axis=-1)
    core = archive["lens"] > .45
    body = archive["body"] > .25
    road = archive["road"] > .23
    guard = archive["guard"]
    power = archive["power"]
    plateau = (power > .91)
    foot = archive["scope"].astype(np.float32) > .022
    outside = ~foot
    lens_signal = per_frame(light, core)
    body_signal = per_frame(light, body)
    road_signal = per_frame(light, road)
    lum_change = {name: percentile(values[plateau], 50) for name, values in (
        ("lens", lens_signal), ("adjacent_body", body_signal), ("ground_reflection", road_signal))}
    eligible = np.count_nonzero(plateau & (lens_signal > 5) & (body_signal > .4) & (road_signal > 1.1))
    no_spill_outside = int(np.count_nonzero(np.any(final != raw_plate, axis=-1) & ~foot))
    trace_p95 = percentile(np.abs(np.diff(lens_signal, n=2))[plateau[1:-1]], 95)
    control_luma = (ab.astype(np.int16) - source) @ LUMA
    data = {
        "full_on_median_luma_delta": lum_change,
        "lens_only_control_median_luma_delta": {
            name: percentile(per_frame(control_luma, mask)[plateau], 50)
            for name, mask in (("lens", core), ("adjacent_body", body), ("ground_reflection", road))
        },
        "supported_interior_frames_with_all_three_changes": int(eligible),
        "activation_correlation": round(float(np.corrcoef(lens_signal, power)[0, 1]), 5),
        "whole_off_frame_mean_rgb_error_p95": percentile(change[power == 0].mean(axis=(1,2)), 95),
        "protected_region_mean_rgb_error_p95": percentile(per_frame(change, guard), 95),
        "unselected_region_mean_rgb_error_p95": percentile(per_frame(change, outside), 95),
        "lit_lens_temporal_second_difference_p95": trace_p95,
        "pre_hypit_pixels_changed_outside_approved_region": no_spill_outside,
    }
    data["strict_gates"] = {
        "lens_measured": lum_change["lens"] >= thresholds["full_on_lens_min_luma"],
        "body_spill_measured": lum_change["adjacent_body"] >= thresholds["full_on_body_min_luma"],
        "ground_spill_measured": lum_change["ground_reflection"] >= thresholds["full_on_road_min_luma"],
        "light_follows_schedule": data["activation_correlation"] >= thresholds["lighting_schedule_correlation_min"],
        "off_frames_match": data["whole_off_frame_mean_rgb_error_p95"] <= thresholds["max_off_frame_p95_visible_error"],
        "non_lamps_held": data["protected_region_mean_rgb_error_p95"] <= thresholds["max_protected_p95_rgb"],
        "outside_local_scope_held": data["unselected_region_mean_rgb_error_p95"] <= thresholds["max_outside_p95_rgb"],
        "enough_lit_frames": eligible >= thresholds["min_distinct_supported_frames"],
        "no_flickering_core": trace_p95 <= thresholds["max_lit_timeseries_p95_second_difference"],
        "no_pre_hypit_lamp_spill_outside_declared_map": no_spill_outside <= thresholds["max_pre_hypit_lens_outside_approved_delta"],
    }
    return data, {"lens_luma": lens_signal, "bumper_luma": body_signal, "ground_luma": road_signal}


def scene_metrics(source, baseline, improved, archive):
    thresholds = GATES["scene"]
    source_f = source.astype(np.float32)
    raw = improved.astype(np.float32)
    base = baseline.astype(np.float32)
    goal = archive["guide"]
    shifted = raw - source_f
    plus = raw - base
    added_luma = plus @ LUMA
    color_change = shifted[..., 0] - shifted[..., 2]
    localized_warmth = plus[..., 0] - plus[..., 2]
    shadow = archive["shadow"] >= .44
    sky = archive["sky"] > .76
    paint = archive["paint"] > .47
    glass = archive["glass"] > .3
    guard = archive["guard"]
    shadow_amount = -per_frame(added_luma, shadow)
    paint_warmth = per_frame(localized_warmth, paint)
    gray_base = base @ LUMA
    gray_ed = raw @ LUMA
    correlation = []
    for i in range(high.N):
        mask = shadow[i]
        if np.count_nonzero(mask) < 30:
            continue
        src = gray_base[i]
        out = gray_ed[i]
        b = (src - cv2.GaussianBlur(src, (0, 0), 1.7))[mask]
        c = (out - cv2.GaussianBlur(out, (0, 0), 1.7))[mask]
        correlation.append(float(np.corrcoef(b, c)[0, 1]))
    optical_goal = np.abs(raw - goal).mean(axis=-1)
    base_goal = np.abs(base - goal).mean(axis=-1)
    scope = np.maximum.reduce((shadow, glass, paint))
    target_error = percentile(per_frame(optical_goal, scope), 50)
    baseline_error = percentile(per_frame(base_goal, scope), 50)
    frame_count = int(np.count_nonzero(shadow_amount > thresholds["min_projected_shadow_luma"]))
    data = {
        "frames_with_measured_projected_road_shadow": frame_count,
        "projected_shadow_luma_median": percentile(shadow_amount, 50),
        "sky_rgb_red_minus_blue_change_median": percentile(per_frame(color_change, sky), 50),
        "glass_rgb_red_minus_blue_change_median": percentile(per_frame(color_change, glass), 50),
        "paint_warmth_added_over_global_grade": percentile(paint_warmth, 50),
        "road_texture_highpass_correlation_median": percentile(correlation, 50),
        "protected_region_p95_rgb_vs_ambient_baseline": percentile(per_frame(np.abs(plus).mean(axis=-1), guard), 95),
        "shadow_luma_frame_second_difference_p95": percentile(np.abs(np.diff(shadow_amount, n=2)), 95),
        "paired_reference_target_rgb_mae": [baseline_error, target_error],
    }
    data["strict_gates"] = {
        "shadow_measured_throughout": frame_count >= thresholds["min_coherent_shadow_frames"],
        "road_shadow_has_depth": data["projected_shadow_luma_median"] >= thresholds["min_projected_shadow_luma"],
        "sky_shifts_warm": data["sky_rgb_red_minus_blue_change_median"] >= thresholds["min_sky_color_temperature_shift"],
        "glass_shifts_warm": data["glass_rgb_red_minus_blue_change_median"] >= thresholds["min_glass_warmth_increase"],
        "paint_has_directional_light_over_general_grade": data["paint_warmth_added_over_global_grade"] >= thresholds["min_paint_warmth_increase_over_ambient"],
        "road_texture_is_kept": data["road_texture_highpass_correlation_median"] >= thresholds["min_road_texture_correlation"],
        "local_protection_properties": data["protected_region_p95_rgb_vs_ambient_baseline"] <= thresholds["max_protected_p95_over_ambient"],
        "projected_road_shadow_has_no_large_flicker": data["shadow_luma_frame_second_difference_p95"] <= thresholds["max_full_timeline_flicker_p95"],
        "matches_expected_local_changes_more_than_global_grade": bool(target_error <= baseline_error * (1. - thresholds["min_alignment_reference_improvement"])),
    }
    return data, {"road_shadow_luma": shadow_amount, "directional_paint_warmth": paint_warmth}


def report_images(mode, target, originals):
    times = (18, 61, 88, 125) if mode == "lamp" else (20, 65, 108, 134)
    names = ("原 H3 母版", "只改灯芯" if mode == "lamp" else "仅全景调色",
             "Hypit 新成片", "实际变化范围")
    frames = np.stack([clip[list(times)] for clip in originals])
    maximum = np.abs(frames[2].astype(np.int16) - frames[0]).mean(axis=-1)
    max_view = np.maximum(23., np.percentile(maximum, 96))
    intensity = np.clip((maximum - 1.0) / max_view, 0, .90)
    diff = np.rint(frames[0] * (1 - intensity[..., None]) +
                   np.array([255, 127, 41], np.float32) * intensity[..., None]).astype(np.uint8)
    frames = np.concatenate((frames, diff[None]))
    font = ImageFont.truetype(FONT, 32)
    small = ImageFont.truetype(FONT, 25)
    guide = Image.new("RGB", (1640, 1274), "#122c37")
    pen = ImageDraw.Draw(guide)
    label = "同一尾灯壳体：灯芯、灯罩与反射溢光" if mode == "lamp" else "同一 H3 镜头：天空、车身和接地投影一起变光"
    pen.text((25, 10), label, font=font, fill="#e8f5f5")
    for j, i in enumerate(times):
        x = 22 + 405 * j
        pen.text((x, 66), f"{i/24.:.2f} 秒", font=font, fill="#a5d9d5")
        for k, title in enumerate(names):
            y = 116 + k * 285
            image = Image.fromarray(frames[k,j]).resize((392, 261), Image.Resampling.LANCZOS)
            guide.paste(image, (x, y))
            pen.text((x, y + 261), title, font=small, fill="#dce8ed")
    guide.save(target, quality=93, subsampling=0)


def run(mode, worker=None, revision=1):
    work, settings, source, mother, sound, guidefile, meta = prepare(mode, revision)
    with np.load(guidefile, allow_pickle=False) as guide:
        name = "native" if worker else "reuse" if mode == "scene" else "local"
        native, evidence = isolation_prepare(mode, source, guide, work, worker)
        candidate = compose(mode, source, guide, native, bool(worker))
        if mode == "lamp":
            allowed = guide["scope"] > .022
            candidate[~allowed] = source[~allowed]
        out, manifest = perform_hypit(work, candidate, guide["ab_guide"], settings, mother, sound, f"ab-{name}")
        originals = [high.read(out / f"{key}.mp4") for key in ("master", "ab", "improved")]
        baseline, ab, result = originals
        if mode == "lamp":
            measured, trace = lamp_metrics(baseline, source, ab, result, guide, candidate)
        else:
            measured, trace = scene_metrics(baseline, ab, result, guide)
        report_images(mode, out / "comparison.jpg", originals)
    gates = {key: bool(value) for key, value in measured["strict_gates"].items()}
    measured["strict_gates"] = gates
    passed = all(gates.values())
    production = passed and bool(worker or mode == "scene")
    record = {"mode": mode, "arm": name, "controls": meta, "native_proof": evidence, "manifest": manifest,
              "strict_test_scope": "one measured complete 144-frame source-shot A/B; review human perception independently",
              "numeric_gates": GATES[mode], "measurements": measured, "numeric_scope_pass": passed,
              "valid_original_h3_latent_hypit_lineage": production,
              "sequence_by_frame": {key: [round(float(n), 4) for n in vals] for key, vals in trace.items()}}
    dump(out / "summary.json", record)
    print(json.dumps({"mode": mode, "candidate": str(out / "improved.mp4"), "gate_counts": dict(Counter(gates.values())),
                      "native": evidence, "metrics": measured}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scene", "lamp"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", choices=(2, 4), type=int)
    parser.add_argument("--revision", default=1, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.prepare_only:
        print(prepare(args.mode, args.revision)[-2])
    else:
        run(args.mode, args.worker, args.revision)


if __name__ == "__main__":
    main()
