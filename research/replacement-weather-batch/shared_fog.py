"""Pair verified H3 fog latents and stage lower-call, two-anchor comparisons."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from deliver_batch import control
from prepare import FROZEN_MASTER, RUNTIME, SIZED, Recipe, digest, dump, encode, high, linear, load_inputs, opacity
from render import SLOTS
from run import FRESH, SHAPE, latent, locked_projection, projected, projection, save_latent
from scene import draw_comparison
from verify_guides import GATE, pairwise, weather_strip

ANCHOR = "mist-072"
TRIALS = ("mist-071", "mist-075-clearing")
FOG_ARCHIVE = RUNTIME / "replacement-weather"


def validated_latent(input_file, latent_file):
    receipt = json.loads(latent_file.with_name("encode.json").read_text())
    if (receipt["operation"] != "encode" or receipt["input_sha256"] != digest(input_file)
            or receipt["output_sha256"] != digest(latent_file)
            or "minimax_h3_video_vae" not in receipt["model"]):
        raise ValueError("Frozen VAE encode receipt does not match its image input and latent.")
    return latent(latent_file), receipt


def optical_plane(amount):
    return np.stack([cv2.GaussianBlur(cv2.resize(frame, (SHAPE[-1], SHAPE[-2]),
                                                interpolation=cv2.INTER_AREA), (0, 0), .60)
                     for frame in amount]).astype(np.float32)


def old_amount(far, peak):
    height = np.arange(high.H, dtype=np.float32)[None, :, None]
    boundary = np.max(np.where(far > .5, height, 0.), axis=1)
    bank = np.exp(-((height - boundary[:, None, :] + 6.) / 44.) ** 2)
    drift = np.linspace(.62, 1., high.W, dtype=np.float32)[None, None, :]
    return far * bank * drift * peak


def physical_gain(target_amount, anchor_amount, floor, maximum=1.45):
    # Continuous at small amplitudes and bounded outside the calibrated band.
    return np.clip((target_amount*anchor_amount)/(anchor_amount**2 + floor**2), 0., maximum)


def relative_error(estimate, expected, region):
    delta = (estimate - expected)[0, :, region]
    return float(np.linalg.norm(delta) / np.linalg.norm(expected[0, :, region]))


def two_anchors(amount, outer_a, outer_b, response_a, response_b):
    a_larger = outer_a >= outer_b
    upper_value, lower_value = np.maximum(outer_a, outer_b), np.minimum(outer_a, outer_b)
    upper = np.where(a_larger, response_a, response_b)
    lower = np.where(a_larger, response_b, response_a)
    low_only = lower * physical_gain(amount, lower_value, .006, 1.)
    width = upper_value - lower_value
    weight = np.ones_like(width)
    np.divide(amount-lower_value, width, out=weight, where=width > 1.e-6)
    between = np.clip(weight, 0., 1.)
    blend = lower + between*(upper-lower)
    above = upper * physical_gain(amount, upper_value, .006, 1.15)
    nearby = np.where(amount < lower_value, low_only, np.where(amount <= upper_value, blend, above))
    return nearby.astype(np.float32)


def coverage_metrics(amount, upper_value):
    active = amount > .015
    weight = amount[active]
    if not weight.size:
        raise ValueError("Target fog has no calibrated model field.")
    outside = active & (amount > upper_value + .012)
    no_anchor = active & (upper_value <= .015)
    return {
        "active_cells": int(active.sum()),
        "extrapolation_radiance_share": float(amount[outside].sum()/weight.sum()),
        "unsupported_radiance_share": float(amount[no_anchor].sum()/weight.sum()),
        "gain_cap_outside_reference": 1.15,
    }


def verify_source_controls(source, guide, amount, ambient):
    # Confirm the computed optical field is the one used for the frozen
    # control before employing it as evidence. The 8-bit guide rounds once.
    radiance = linear(source)
    predicted = encode(radiance*(1. - amount[..., None]) + ambient*amount[..., None])
    return int(np.max(np.abs(predicted.astype(np.int16) - guide)))


def plan_extra_anchors(orders, fields, upper_value):
    matrix = np.stack(fields, axis=0).reshape(len(orders), -1)
    upper = upper_value.reshape(-1)
    relevant = matrix * (matrix > .015)
    weighted_sum = relevant.sum(axis=1)

    def overrun(maximum):
        return (relevant * (matrix > maximum + .012)).sum(axis=1) / weighted_sum

    choices = []
    inserted = {ANCHOR}
    for _ in range(4):
        scores = overrun(upper)
        if (scores <= .08).all():
            break
        best = None
        for index, spec in enumerate(orders):
            if spec.id in inserted:
                continue
            ceiling = np.maximum(upper, matrix[index])
            ratio = overrun(ceiling)
            label = (int((ratio <= .08).sum()), -float(ratio.mean()))
            if best is None or label > best[0]:
                best = (label, spec.id, ceiling, ratio)
        (n, _), key, upper, ratio = best
        inserted.add(key)
        choices.append({"unencoded_reference_proposal": key, "orders_below_8_percent_watch_level": n,
                        "worst_extrapolated_radiance_share": float(ratio.max())})
    return choices


def run(work):
    cv2.setNumThreads(2)
    pilot = work / "npu-runs" / "pilot"
    native = pilot / "native"
    frozen = json.loads((pilot / "result.json").read_text())
    foil = FOG_ARCHIVE / "native"
    controls, legacy_controls = work / "guides", FOG_ARCHIVE / "control" / "controls.npz"
    target_folder = work / "shared-fog"
    target_folder.mkdir(parents=True, exist_ok=True)
    base, base_receipt = validated_latent(native / "base.mp4", native / "base-encode" / "code.latent")
    legacy, legacy_neutral = validated_latent(foil / "original" / "reference.mp4", foil / "original" / "code.latent")
    if (not np.array_equal(base, legacy) or legacy_neutral["input_sha256"] != base_receipt["input_sha256"]
            or legacy_neutral["output_sha256"] != base_receipt["output_sha256"]
            or frozen["original_master_sha256"] != FROZEN_MASTER[1]):
        raise ValueError("The archival thin fog and recent mist use different H3 base inputs.")
    thick, thick_receipt = validated_latent(native / ANCHOR / "guide.mp4", native / ANCHOR / "encode" / "code.latent")
    thin, thin_receipt = validated_latent(foil / "far-coast-mist" / "reference.mp4", foil / "far-coast-mist" / "code.latent")
    if len({entry["model"] for entry in (base_receipt, thick_receipt, thin_receipt)}) != 1:
        raise ValueError("The archived encodings use different H3 VAEs.")
    source = high.read(SIZED)
    sizing = digest(SIZED)
    _, optics, far, _, phase, horizon, ambient = load_inputs()
    scope, core = projected(far, 25), projected(far, 3)
    border = np.clip(1.22*scope - 1.20*core, 0., .93).astype(np.float32)
    span = np.asarray(SLOTS)
    low, high_delta = thin - base, thick - base
    thin_pixels = old_amount(far, optics["peak_atmosphere_weight"])
    thin_guide, _, _, _ = control(legacy_controls, source, sizing)
    thick_guide, _, _, thick_control = control(controls / ANCHOR / "controls.npz", source, sizing)
    basis_recipe = Recipe(**thick_control["recipe"])
    sampled_source = source[span]
    sampled_far, sampled_phase, sampled_horizon = far[span], phase[span], horizon[span]
    source_contrast = np.linalg.norm(ambient - linear(sampled_source), axis=-1)

    def exposure(recipe):
        return opacity(recipe, sampled_phase, sampled_horizon, sampled_far, span)

    thick_sample = exposure(basis_recipe)
    checks = {"thin": verify_source_controls(sampled_source, thin_guide[span], thin_pixels[span], ambient),
              "thick": verify_source_controls(sampled_source, thick_guide[span], thick_sample, ambient)}
    if max(checks.values()) > 1:
        raise ValueError("Optical-plane inputs diverged from the exact frozen guides.")
    low_visibility, high_visibility = optical_plane(thin_pixels[span]), optical_plane(thick_sample)
    gain_optical = physical_gain(low_visibility, high_visibility, .022)
    low_energy = optical_plane(thin_pixels[span] * source_contrast)
    high_energy = optical_plane(thick_sample * source_contrast)
    gain_radiance = physical_gain(low_energy, high_energy, .008)
    evaluated = scope[0,0] > .08
    strong = evaluated & (low_visibility > .10)
    best_fit = (high_delta*low).sum(axis=1)/(high_delta**2).sum(axis=1).clip(1.e-9)
    weights = {"shared_global": np.median(gain_optical[strong]), "shared_optical": gain_optical,
               "shared_radiance": gain_radiance, "best_single_direction_given_the_answer": best_fit.clip(0., 1.45)}
    holdout = {key: {"target_region_relative_l2": relative_error(high_delta*value, low, evaluated),
                     "strong_fog_relative_l2": relative_error(high_delta*value, low, strong)}
               for key, value in weights.items()}
    replay = {}
    for name, energy, truth in (("thick", high_energy, high_delta), ("thin", low_energy, low)):
        reconstructed = two_anchors(energy, high_energy, low_energy, high_delta, low)
        matched = evaluated & (energy > .015) & (np.abs(high_energy - low_energy) > 1.e-6)
        replay[name] = {"tested_grid_cells": int(matched.sum()),
                        "relative_l2": relative_error(reconstructed, truth, matched)}
    del thin_guide, thick_guide, sampled_source, thin_pixels, thick_sample
    support = np.broadcast_to(scope == 0., SHAPE)
    layer = projection(FRESH)
    attempts, registered = {}, {}
    strips = []
    for key in TRIALS:
        guide_path = controls / key / "controls.npz"
        guide, _, _, meta = control(guide_path, source, sizing)
        recipe = Recipe(**meta["recipe"])
        area = exposure(recipe)
        if verify_source_controls(source[span], guide[span], area, ambient) > 1:
            raise ValueError("The staged new target disagrees with registered weather controls.")
        amount = optical_plane(area * source_contrast)
        estimate = two_anchors(amount, high_energy, low_energy, high_delta, low)
        coverage = coverage_metrics(amount, np.maximum(high_energy, low_energy))
        computed, intervention = locked_projection(base, 1.04*estimate, scope, border, layer)
        if not np.array_equal(computed[support], base[support]):
            raise ValueError("The reused latent exceeded the registered far-region support.")
        path = target_folder / f"{key}.latent"
        save_latent(path, computed)
        attempts[key] = {
            "recipe": asdict(recipe), "ref_control_sha256": meta["controls_sha256"],
            "spatial_time_field_sha256": digest(guide_path.with_name("control.json")),
            "candidate_latent_sha256": digest(path), "isolated_rank3_fit": intervention,
            "coverage": coverage, "extrapolation_watch_level": .08,
            "extrapolation_above_watch_level": coverage["extrapolation_radiance_share"] > .08,
            "state": "staged_latent_pending_original_H3_decode",
        }
        strips.append(weather_strip(guide))
        registered[key] = guide
    distances = pairwise(TRIALS, strips)
    if distances[0][0] < GATE:
        raise ValueError("The shared-basis test targets are too similar in their registered controls.")
    candidate_catalog = work / "candidate-pool.json"
    full = [Recipe(**entry) for entry in json.loads(candidate_catalog.read_text())["selected"]]
    fields = [optical_plane(exposure(spec)*source_contrast) for spec in full]
    upper_bound = np.maximum(high_energy, low_energy)
    full_coverage = {spec.id: coverage_metrics(field, upper_bound) for spec, field in zip(full, fields, strict=True)}
    draw_comparison(target_folder / "two-registered-fog-guides.jpg", {
        "原 H3 母版": source, "同位置减浓度 · 引导": registered[TRIALS[0]],
        "右侧雾带消退 · 引导": registered[TRIALS[1]],
    }, [18, 60, 110, 134], (0, 58, 576, 217))
    dump(target_folder / "bank-plan.json", {
        "status": "CPU_evidence_and_two_staged_latents", "original_master_sha256": FROZEN_MASTER[1],
        "sized_master_sha256": sizing, "new_modelarts_calls": 0,
        "original_neutral_encode": base_receipt, "thick_anchor_encode": thick_receipt,
        "thin_reuse_after_holdout_encode": thin_receipt, "verified_field_max_rgb_difference_u8": checks,
        "one_anchor_real_held_out_thin_vae": holdout,
        "two_anchors_interpolation_closure_on_known_endpoints": replay,
        "estimated_latent_dtype_shape": ["float32", list(SHAPE)],
        "trials": attempts, "target_guides_pair": distances[0],
        "frozen_order_catalog_sha256": digest(candidate_catalog),
        "orders_under_8_percent_optical_extrapolation_watch_level": sum(
            entry["extrapolation_radiance_share"] <= .08 for entry in full_coverage.values()
        ),
        "full_batch_optical_coverage_only": full_coverage,
        "unencoded_anchor_plan_only": plan_extra_anchors(full, fields, upper_bound),
        "measured_controls_state": "independently encoded thin fog served as holdout for one-anchor test, then as second anchor",
        "qualification_state": "awaiting matched shared vs direct ModelArts decode and Hypit outcomes",
    })


def render_proxy(work):
    """An RGB stand-in measures gross optical coverage, not a latent decode."""
    _, optics, far, _, phase, horizon, _ = load_inputs()
    folder = work / "npu-runs/pilot"
    anchor_proof = json.loads((folder / "result.json").read_text())
    anchor = next(row["hypit"] for row in anchor_proof["rows"] if row["id"] == ANCHOR)
    master_path = folder / "delivery/master.mp4"
    anchor_path = folder / "delivery" / anchor["file"]
    truth_path = FOG_ARCHIVE / "delivery/replacement.mp4"
    original = json.loads((FOG_ARCHIVE / "delivery/delivery.json").read_text())
    if (digest(anchor_path) != anchor["file_sha256"] or digest(master_path) != anchor_proof["master"]["file_sha256"]
            or digest(truth_path) != original["variant"]["file_sha256"]):
        raise ValueError("Physical proxy comparison must use the real Hypit frames.")
    master = high.read(master_path)
    truth, thick = high.read(truth_path), high.read(anchor_path)
    velocity = Recipe(**json.loads((work / "guides" / ANCHOR / "control.json").read_text())["recipe"])
    output = master.copy()
    before_target, after_target = [], []
    desired_airlight = old_amount(far, optics["peak_atmosphere_weight"])
    for index in range(0, high.N, 12):
        frames = np.arange(index, index + 12)
        anchor_field = opacity(velocity, phase[frames], horizon[frames], far[frames], frames)
        ratio = physical_gain(desired_airlight[frames], anchor_field, .035)
        predicted = master[frames] + ratio[..., None]*(thick[frames].astype(np.float32) - master[frames])
        output[frames] = np.rint(np.clip(predicted, 0., 255.)).astype(np.uint8)
        for i in frames:
            pick = desired_airlight[i] > .18
            before_target.append(float(np.abs(master[i].astype(np.int16) - truth[i])[pick].mean()))
            after_target.append(float(np.abs(output[i].astype(np.int16) - truth[i])[pick].mean()))
    destination = work/"shared-fog"
    draw_comparison(destination / "one-anchor-rgb-proxy.jpg", {
        "原 H3 母版": master, "实测独立薄雾": truth, "RGB 辅助估计 · 非模型解码": output,
    }, [18, 70, 134], (0, 69, 576, 207))
    dump(destination / "one-anchor-rgb-proxy.json", {
        "target_file_sha256": digest(truth_path), "sampled_full_clock_frames": high.N,
        "mean_abs_rgb_error_to_independent_fog_median_per_frame": [float(np.median(before_target)),
                                                                  float(np.median(after_target))],
        "scope": "Local RGB reference scaling of a verified Hypit anchor. Never supplied as a staged VAE or Hypit deliverable.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=RUNTIME/"replacement-weather-batch")
    args = parser.parse_args()
    run(args.work.resolve())
    render_proxy(args.work.resolve())
