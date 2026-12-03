"""Stage shared H3 weather latents for unfinished orders inside the optical envelope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from prepare import FROZEN_MASTER, RUNTIME, SIZED, Recipe, digest, dump, high, linear, load_inputs, opacity
from render import SLOTS
from run import FRESH, SHAPE, locked_projection, projected, projection, save_latent
from shared_fog import (ANCHOR, FOG_ARCHIVE, TRIALS, coverage_metrics, old_amount, optical_plane,
                       two_anchors, validated_latent, verify_source_controls)

MAX_EXTRAPOLATION = .08


def read(path):
    return json.loads(path.read_text())


def existing_orders(run, order_ids):
    complete = {}
    for checkpoint in sorted((run / "verified-groups").glob("weather-*.json")):
        record = read(checkpoint)
        for row in record["rows"]:
            key, movie = row["id"], row["hypit"]
            artifact = run / "delivery" / movie["file"]
            if key not in order_ids or key in complete or digest(artifact) != movie["file_sha256"]:
                raise ValueError(f"Existing Hypit checkpoint does not match the frozen order and file: {key}.")
            complete[key] = {"file_sha256": movie["file_sha256"], "checkpoint": str(checkpoint)}
    authored = {file.stem for file in (run / "delivery").glob("mist-*.mp4")}
    # An unfinished group can have a movie ready before writing its group
    # checkpoint. Keep that order with the direct route as well.
    recover_in_direct = set()
    for key in authored - set(complete):
        if key not in order_ids:
            raise ValueError(f"Unexpected direct Hypit movie: {key}.")
        recover_in_direct.add(key)
    encoded = {}
    for key in order_ids - set(complete) - recover_in_direct:
        directory = run / "native" / key
        tensor = directory / "encode" / "code.latent"
        receipt = tensor.with_name("encode.json")
        if tensor.is_file() and receipt.is_file():
            _, details = validated_latent(directory / "guide.mp4", tensor)
            encoded[key] = {"output_sha256": details["output_sha256"], "receipt": str(receipt)}
        elif tensor.is_file() or receipt.is_file():
            recover_in_direct.add(key)
    return complete, encoded, sorted(recover_in_direct)


def basis_entry(source, tensor, expected):
    code, record = validated_latent(source, tensor)
    if record["output_sha256"] != expected["output_sha256"] or record["input_sha256"] != expected["input_sha256"]:
        raise ValueError("Encoders differ from the two-sample qualified study.")
    return code, {"input": str(source), "latent": str(tensor), "receipt_path": str(tensor.with_name("encode.json")),
                  "job_receipt": record}


def run(work, direct_run):
    started = time.perf_counter()
    cv2.setNumThreads(2)
    bank = work / "shared-fog"
    destination = bank / "eligible"
    direct = work / "npu-runs" / direct_run
    plan_file, judgment = bank / "bank-plan.json", bank / "qualified-pilot.json"
    catalog, inventory = work / "candidate-pool.json", work / "full-guides.json"
    plan, qualification, inventory_data = read(plan_file), read(judgment), read(inventory)
    recipes = {item["id"]: Recipe(**item) for item in read(catalog)["selected"]}
    order_ids = inventory_data["full_motion_guides"]
    if (len(set(order_ids)) != 100 or set(recipes) != set(order_ids) or
            plan["frozen_order_catalog_sha256"] != digest(catalog) or
            inventory_data["original_reference_pool_sha256"] != digest(catalog)):
        raise ValueError("The guide inventory and interpolated bank do not bind to the same 100 orders.")
    if (qualification["bank_plan_sha256"] != digest(plan_file) or qualification["matched_pass_count"] != len(TRIALS)
            or not qualification["shared_pair_pass"]):
        raise ValueError("This readiness pass requires the two verified native VAE and Hypit comparison samples.")
    complete, encoded, recover = existing_orders(direct, set(order_ids))
    allowed = [key for key in order_ids if key not in complete and key not in encoded and key not in recover]
    original_sha, sized_sha = digest(FROZEN_MASTER[0]), digest(SIZED)
    if (original_sha != FROZEN_MASTER[1] or plan["original_master_sha256"] != original_sha
            or plan["sized_master_sha256"] != sized_sha):
        raise ValueError("The registered original scene changed.")
    native = work / "npu-runs" / "pilot" / "native"
    archive = FOG_ARCHIVE / "native" / "far-coast-mist"
    base, base_ref = basis_entry(native / "base.mp4", native / "base-encode/code.latent",
                                plan["original_neutral_encode"])
    thick, thick_ref = basis_entry(native / ANCHOR / "guide.mp4", native / ANCHOR / "encode/code.latent",
                                  plan["thick_anchor_encode"])
    thin, thin_ref = basis_entry(archive / "reference.mp4", archive / "code.latent", plan["thin_reuse_after_holdout_encode"])
    direct_base = direct / "native/base-encode/code.latent"
    archived_base = FOG_ARCHIVE / "native/original/code.latent"
    base_sha = base_ref["job_receipt"]["output_sha256"]
    if digest(direct_base) != base_sha or digest(archived_base) != base_sha:
        raise ValueError("Direct checkpoints and the two optical anchors must share an exact neutral latent.")

    _, optics, far, _, phase, horizon, ambient = load_inputs()
    scope, core = projected(far, 25), projected(far, 3)
    border = np.clip(1.22*scope - 1.20*core, 0., .93).astype(np.float32)
    locked = np.broadcast_to(scope == 0., SHAPE)
    if not (FRESH / "private-projection.json").is_file():
        raise FileNotFoundError("CPU-only staging requires the archived original H3 projection slice.")
    layer = projection(FRESH)
    if any(row["isolated_rank3_fit"]["matrix_slice_sha256"] != layer[-1] for row in plan["trials"].values()):
        raise ValueError("The archived projection slice differs from the matched weather tests.")
    slots = np.asarray(SLOTS)
    source = high.read(SIZED)[slots]
    contrast = np.linalg.norm(ambient - linear(source), axis=-1)
    reduced = far[slots]
    phase, horizon = phase[slots], horizon[slots]

    def optical(recipe):
        veil = opacity(recipe, phase, horizon, reduced, slots)
        return veil, optical_plane(veil*contrast)

    old = old_amount(far, optics["peak_atmosphere_weight"])[slots]
    anchor_thin = optical_plane(old * contrast)
    _, anchor_thick = optical(recipes[ANCHOR])
    ceiling = np.maximum(anchor_thin, anchor_thick)
    delta_thick, delta_thin = thick-base, thin-base
    destination.mkdir(parents=True, exist_ok=True)
    entries, high_extrapolation, failed_fits = {}, {}, {}
    for key in allowed:
        veil, amount = optical(recipes[key])
        coverage = coverage_metrics(amount, ceiling)
        fraction = coverage["extrapolation_radiance_share"]
        if abs(fraction - plan["full_batch_optical_coverage_only"][key]["extrapolation_radiance_share"]) > 1.e-6:
            raise ValueError(f"The optical coverage for {key} changed relative to the frozen bank.")
        if fraction > MAX_EXTRAPOLATION:
            high_extrapolation[key] = fraction
            continue
        controls = work / "guides" / key / "controls.npz"
        metadata = controls.with_name("control.json")
        proof = read(metadata)
        if (proof["source_sha256"] != original_sha or proof["sized_source_sha256"] != sized_sha
                or proof["controls_sha256"] != digest(controls) or Recipe(**proof["recipe"]) != recipes[key]):
            raise ValueError(f"The control, source or exact registered recipe changed for {key}.")
        with np.load(controls, allow_pickle=False) as asset:
            guidance = asset["guide"][slots]
        if verify_source_controls(source, guidance, veil, ambient) > 1:
            raise ValueError(f"The physical fog field does not recreate the frozen guide for {key}.")
        estimate = two_anchors(amount, anchor_thick, anchor_thin, delta_thick, delta_thin)
        try:
            picture, fit = locked_projection(base, 1.04*estimate, scope, border, layer)
        except ValueError as reason:
            failed_fits[key] = str(reason)
            continue
        if not np.array_equal(picture[locked], base[locked]):
            raise ValueError(f"The interpolation changed protected latent cells for {key}.")
        output = destination / f"{key}.latent"
        save_latent(output, picture)
        entries[key] = {"latent_path": str(output), "latent_sha256": digest(output),
                        "controls_path": str(controls), "controls_sha256": proof["controls_sha256"],
                        "control_json_sha256": digest(metadata), "coverage": coverage, "isolated_weights": fit}
        print(f"{key} staged, optical extrapolation {fraction:.3%}", flush=True)
    dump(destination / "manifest.json", {
        "status": "candidates_ready_for_native_decode_and_qualification",
        "original_master_sha256": original_sha, "sized_master_sha256": sized_sha, "base_latent_sha256": base_sha,
        "basis_encodes": {"neutral": base_ref, "thick_fog": thick_ref, "thin_fog": thin_ref},
        "bank_plan_sha256": digest(plan_file), "qualified_pilot_sha256": digest(judgment),
        "frozen_order_catalog_sha256": digest(catalog), "guide_inventory_sha256": digest(inventory),
        "original_vae_latent_shape": list(SHAPE), "strength": 1.04,
        "coverage_ceiling": MAX_EXTRAPOLATION, "new_modelarts_calls": 0,
        "selection": {"direct_run": direct_run, "count": len(entries), "already_delivered": complete,
                      "already_encoded": encoded, "unfinished_direct_artifacts": recover,
                      "outside_calibrated_optical_envelope": high_extrapolation,
                      "isolated_fit_failed": failed_fits},
        "candidates": entries, "preparation_wall_seconds": time.perf_counter()-started,
    })
    print(f"{len(entries)} staged candidates for {direct_run}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    cli.add_argument("--direct-run", default="derived-fog-100")
    args = cli.parse_args()
    if not args.direct_run.replace("-", "").isalnum():
        cli.error("Pass the name of the verified direct weather run.")
    run(args.work.resolve(), args.direct_run)
