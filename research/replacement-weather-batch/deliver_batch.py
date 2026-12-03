"""Run original H3 ModelArts VAE weather edits, then build and check real Hypit outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from prepare import FROZEN_MASTER, RUNTIME, digest, dump
from run import (FRESH, SHAPE, SIZE, bounded_vae, delivery, high, latent, locked_projection,
                 model_run, part_picture, prepare_master, projected, projection, save_latent,
                 state, stock_budget)
from scene import draw_comparison
from verify_guides import GATE, pairwise, weather_strip

INSPECT = [0, 48, 96, 134]


def control(path, original, source_sha):
    description = json.loads(path.with_name("control.json").read_text())
    if (description["source_sha256"] != FROZEN_MASTER[1] or description["sized_source_sha256"] != source_sha
            or description["controls_sha256"] != digest(path)):
        raise ValueError(f"{path}: control is not bound to the original H3 mother.")
    with np.load(path, allow_pickle=False) as data:
        reference, matte = data["guide"], data["matte"]
        guards = {key: data[key] > 0. for key in data.files if key.startswith("guard_")}
    if (matte.shape != SIZE or reference.shape != (*SIZE, 3) or reference.dtype != np.uint8
            or not guards or not np.array_equal(reference[matte == 0.], original[matte == 0.])
            or not all(mask.shape == SIZE and mask.any() and not np.any(mask & (matte > 0.)) for mask in guards.values())):
        raise ValueError(f"{path}: misplaced support or a protected region was changed.")
    return reference, matte, guards, description


def measure(source, candidate, reference, support, guards):
    error = np.abs(candidate.astype(np.int16) - source).mean(axis=-1)
    before = np.abs(source.astype(np.int16) - reference).mean(axis=-1)
    after = np.abs(candidate.astype(np.int16) - reference).mean(axis=-1)
    focus = (support > .58) & (before >= 4.)

    def band(field, masks, percentile):
        values = [base[mask].mean() for base, mask in zip(field, masks, strict=True) if mask.any()]
        return float(np.percentile(values, percentile)) if values else 0.

    before_mae = band(before, focus, 50)
    after_mae = band(after, focus, 50)
    changes = band(error, focus, 50)
    locks = {key: band(error, mask, 95) for key, mask in guards.items()}
    signed = (candidate.astype(np.int16) - reference).mean(axis=-1)
    residual = np.array([plane[mask].mean() if mask.any() else 0. for plane, mask in zip(signed, focus, strict=True)])
    rapid_residual_change = float(np.percentile(np.abs(np.diff(residual, n=2)), 95))
    tests = {
        "target_area_in_every_frame": bool(focus.any(axis=(1, 2)).all()),
        "real_change_in_target": changes >= 2.5,
        "matches_guide_better_than_mother": after_mae < .66*before_mae,
        "protected_vehicle_and_shot": max(locks.values()) <= 1.8,
        "residual_no_abrupt_brightness_jump": rapid_residual_change <= 2.,
    }
    return {"scope": "frozen quantitative comparison of finished media; no independent visual or business sign-off",
            "frames_measured": int(focus.any(axis=(1, 2)).sum()), "original_rgb_mae_vs_reference": before_mae,
            "actual_rgb_mae_vs_reference": after_mae, "actual_edit_rgb_mae": changes,
            "protected_rgb_mae_p95": locks, "p95_target_color_residual_second_difference": rapid_residual_change,
            "technical_checks": tests, "technical_pass": all(tests.values())}


def read_verified_group(checkpoint, master_sha, members, guides, finished):
    previous = json.loads(checkpoint.read_text())
    rows = previous["rows"]
    if (previous["comparison_master_sha256"] != master_sha
            or {item["id"] for item in rows} != set(members) or len(rows) != len(members)):
        raise ValueError("The recovered weather group belongs to a different master or batch.")
    strips = {}
    for row in rows:
        key = row["id"]
        file = finished / f"{key}.mp4"
        if row["hypit"]["file"] != file.name or row["control"]["controls_sha256"] != digest(guides[key]):
            raise ValueError("The recovered weather group has a different registered input or output.")
        delivery.require_hash(file, row["hypit"]["file_sha256"])
        if key.startswith("mist-"):
            strips[key] = weather_strip(high.read(file))
    return previous["build"], rows, strips


def run(work, name, orders, workers):
    start = time.perf_counter()
    cv2.setNumThreads(2)
    work = work.resolve()
    experiment = work / "npu-runs" / name
    guides = {order: work / "guides" / order / "controls.npz" for order in orders}
    if not all(path.is_file() for path in guides.values()):
        raise FileNotFoundError("Create every registered 144-frame control before dispatch.")
    if (experiment / "result.json").is_file():
        raise FileExistsError("This named experiment is already recorded. Use a new named run for a new experiment.")
    budget = stock_budget()
    before = {worker: state(worker) for worker in workers}
    processes = before[workers[0]]["pids"]
    if any(row["pids"] != processes or row["busy"] or len(row["free"]) != 2
           or min(row["free"]) < max(budget["encode_required_free_bytes"], budget["decode_required_free_bytes"])
           for row in before.values()):
        raise RuntimeError("A named research worker is busy or below the original H3 tiled-VAE memory threshold.")

    def invoke(operation, source, output, worker):
        return bounded_vae(operation, source, output, worker, processes, budget)

    master_path, mother, sound = prepare_master(experiment)
    master_hash = digest(master_path)
    original = high.read(master_path)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    record = mother["outputs"][0]
    actual_master_file = delivery.verified_output(experiment / "hypit" / mother["run"], record)
    finished = experiment / "delivery"
    finished.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(actual_master_file, finished / "master.mp4")
    actual_master = high.read(finished / "master.mp4")
    native = experiment / "native"
    native.mkdir(exist_ok=True)
    base_file = native / "base.mp4"
    high.output(base_file, original, 0, tail=14)
    base_path, base_receipt = model_run(workers, "encode", [("base", base_file, native/"base-encode")], invoke)["base"]
    base = latent(base_path)
    base_decoded, base_decode = model_run(workers, "decode",
                                          [("base", base_path, native/"base-decode")], invoke)["base"]
    neutral = high.read(base_decoded).astype(np.float32)
    layer = projection(FRESH)
    results, fog_strips = [], {}
    groups, reused = [], 0
    for low in range(0, len(orders), 6):
        members = orders[low:low+6]
        group_label = f"weather-{low//6 + 1:02d}"
        checkpoint = experiment / "verified-groups" / f"{group_label}.json"
        if checkpoint.is_file():
            build, rows, recovered = read_verified_group(checkpoint, record["file_sha256"], members, guides, finished)
            groups.append(build)
            results.extend(rows)
            fog_strips.update(recovered)
            reused += 1
            print(f"{group_label}: reuse {len(rows)} checksum-verified Hypit outputs", flush=True)
            continue
        batch = {}
        encode_jobs = []
        for key in members:
            ref, matte, guards, description = control(guides[key], original, master_hash)
            order_folder = native / key
            order_folder.mkdir(exist_ok=True)
            path = order_folder / "guide.mp4"
            high.output(path, ref, 0, tail=14)
            batch[key] = (order_folder, ref, matte, guards, description)
            encode_jobs.append((key, path, order_folder/"encode"))
        encoded = model_run(workers, "encode", encode_jobs, invoke)
        jobs = []
        interventions = {}
        for key, (folder, _, matte, _, _) in batch.items():
            search = projected(matte, 25)
            core = projected(matte, 3)
            border = np.clip(1.22*search - 1.20*core, 0., .93).astype(np.float32)
            guarded, fit = locked_projection(base, 1.04*(latent(encoded[key][0]) - base), search, border, layer)
            outside = np.broadcast_to(search == 0., SHAPE)
            if not np.array_equal(guarded[outside], base[outside]):
                raise ValueError("The original H3 result changed outside the tracked latent scope.")
            result = folder / "isolated.latent"
            save_latent(result, guarded)
            jobs.append((key, result, folder/"decode"))
            interventions[key] = fit
        decoded = model_run(workers, "decode", jobs, invoke)
        candidates = {}
        for key, (folder, _, matte, _, _) in batch.items():
            delta = high.read(decoded[key][0]).astype(np.float32) - neutral
            image = part_picture(original, matte, delta)
            candidates[key] = folder / "candidate.mp4"
            high.output(candidates[key], image, 0)
        group = delivery.group_build(experiment / "hypit", group_label, candidates,
                                     {key: digest(path) for key, path in candidates.items()}, ffmpeg, ffprobe,
                                     2, 1, sound, mother["master_frame_hashes"])
        rows = []
        for member in group["outputs"]:
            key = member["id"]
            _, ref, matte, guards, description = batch[key]
            result = finished / member["file"]
            shutil.copyfile(delivery.verified_output(experiment / "hypit" / group["run"], member), result)
            delivery.require_hash(result, member["file_sha256"])
            actual = high.read(result)
            measurements = measure(actual_master, actual, ref, matte, guards)
            if key.startswith("mist-"):
                fog_strips[key] = weather_strip(actual)
            draw_comparison(experiment / f"{key}-comparison.jpg",
                            {"原 H3 母版": actual_master, "配准引导": ref, "Hypit 实际交付": actual},
                            INSPECT, (0, 35, 576, 365))
            rows.append({"id": key, "control": description, "model_vae_encode": encoded[key][1],
                         "isolated_weights": interventions[key], "model_vae_decode": decoded[key][1],
                         "hypit": member, "quality": measurements})
        dump(checkpoint, {"comparison_master_sha256": record["file_sha256"], "build": group["build"], "rows": rows})
        groups.append(group["build"])
        results.extend(rows)
        dump(experiment / "progress.json", {"expected": len(orders), "completed": len(results),
             "technical_pass_count": sum(row["quality"]["technical_pass"] for row in results),
             "wall_seconds": time.perf_counter()-start})
    if any(state(worker)["pids"] != processes for worker in workers):
        raise RuntimeError("A production process changed during research.")
    if len({row["hypit"]["decoded_rgb_frames_sha256"] for row in results}) != len(orders):
        raise ValueError("The weather movies included duplicate decoded output.")
    pairs = pairwise(list(fog_strips), list(fog_strips.values()))
    dump(experiment / "result.json", {
        "status": "complete", "master": record, "original_master_sha256": FROZEN_MASTER[1],
        "actual_hypit_outputs": len(results), "technical_pass_count": sum(row["quality"]["technical_pass"] for row in results),
        "actual_decode_fog_pairwise": {"pairs": len(pairs), "passes": sum(x >= GATE for x, *_ in pairs),
                                      "required": GATE, "weakest_pairs": pairs[:15]},
        "new_text_to_video_calls": 0, "hypit_builds": [mother["build"], *groups],
        "groups_reused_from_verified_file_checkpoint": reused,
        "original_pcm": mother["audio"], "workers": workers, "production_processes_unchanged": True,
        "seconds": time.perf_counter() - start, "mother_vae_encode": base_receipt,
        "mother_vae_decode": base_decode, "rows": results,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME/"replacement-weather-batch")
    cli.add_argument("--name", required=True)
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument("--orders", nargs="+")
    selection.add_argument("--all-fog", action="store_true")
    cli.add_argument("--workers", nargs="+", type=int, choices=(2, 4), required=True)
    args = cli.parse_args()
    if args.all_fog:
        inventory = args.work / "full-guides.json"
        audit = json.loads((args.work / "full-guide-audit.json").read_text())
        args.orders = json.loads(inventory.read_text())["full_motion_guides"]
        if (len(args.orders) != 100 or audit["passes"] != 4950
                or audit.get("full_guide_inventory_sha256") != digest(inventory)):
            cli.error("Full delivery requires 100 prepared weather guides and 4,950 passing full-timeline pairs.")
    if (not args.name.replace("-", "").isalnum() or len(set(args.orders)) != len(args.orders)
            or any(not key.replace("-", "").isalnum() for key in args.orders)
            or len(set(args.workers)) != len(args.workers)):
        cli.error("Use a new experiment name and distinct registered order and research worker IDs.")
    run(args.work, args.name, args.orders, args.workers)
