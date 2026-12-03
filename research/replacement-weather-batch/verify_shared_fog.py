"""Run the matched two-order H3 VAE and Hypit comparison after worker assignment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from deliver_batch import control, measure
from prepare import FROZEN_MASTER, RUNTIME, SIZED, digest, dump, high
from run import bounded_vae, delivery, model_run, part_picture, state, stock_budget
from scene import draw_comparison
from shared_fog import TRIALS
from verify_guides import GATE, pairwise, weather_strip


def ordered_direct(work, baseline, plan):
    root = work / "npu-runs" / baseline
    receipt = json.loads((root / "result.json").read_text())
    if (receipt["original_master_sha256"] != plan["original_master_sha256"] or receipt["actual_hypit_outputs"] != len(TRIALS)
            or receipt["status"] != "complete" or receipt["new_text_to_video_calls"]):
        raise ValueError("Run the matched independent H3 VAE and Hypit control for these two orders first.")
    if receipt["mother_vae_encode"]["output_sha256"] != plan["original_neutral_encode"]["output_sha256"]:
        raise ValueError("The direct control uses a different neutral latent.")
    rows = {item["id"]: item for item in receipt["rows"]}
    if set(rows) != set(TRIALS):
        raise ValueError("Direct ModelArts controls cover different target recipes.")
    for key, row in rows.items():
        if row["control"]["controls_sha256"] != plan["trials"][key]["ref_control_sha256"]:
            raise ValueError("The direct ModelArts control used a different fog guide.")
        code = root / "native" / key / "encode" / "code.latent"
        reconstruction = root / "native" / key / "decode" / "hero.mp4"
        if (digest(code) != row["model_vae_encode"]["output_sha256"]
                or digest(reconstruction) != row["model_vae_decode"]["output_sha256"]
                or digest(root / "delivery" / row["hypit"]["file"]) != row["hypit"]["file_sha256"]):
            raise ValueError("Direct control outputs failed their exact ModelArts and Hypit receipts.")
    return root, receipt, rows


def matched_checks(source, direct, shared, guide, matte, guards):
    ideal = measure(source, direct, guide, matte, guards)
    substitute = measure(source, shared, guide, matte, guards)
    delta = np.abs(shared.astype(np.int16) - direct).mean(axis=-1)
    eligible = (matte > .58) & (np.abs(guide.astype(np.int16) - source).mean(axis=-1) >= 4.)
    errors = [float(frame[region].mean()) for frame, region in zip(delta, eligible, strict=True) if region.any()]
    p95 = float(np.percentile(errors, 95)) if errors else 255.
    ref_regression = substitute["actual_rgb_mae_vs_reference"] - ideal["actual_rgb_mae_vs_reference"]
    decisions = {"same_quality_checks_pass_for_both": ideal["technical_pass"] and substitute["technical_pass"],
                 "shared_reference_mae_regression_at_most_0_75": ref_regression <= .75,
                 "shared_to_direct_target_frame_mean_p95_at_most_3": p95 <= 3.}
    return {
        "direct_checks": ideal, "shared_checks": substitute, "reference_mae_regression": ref_regression,
        "target_shared_to_direct_mean_p95": p95, "paired_frames": len(errors),
        "matched_quality_gate": decisions, "matched_pass": bool(all(decisions.values())),
    }


def read_group(root, jobs, workers):
    summary = json.loads((root / "manifest.json").read_text())
    expected = {key: digest(path) for key, path, _ in jobs}
    current = {key: root / key / "hero.mp4" for key in expected}
    results = {item["order"]: item["receipt"] for item in summary["results"]}
    if (set(results) != set(expected) or summary["worker"] not in workers
            or not summary["resident_h3_processes_unchanged"]):
        raise ValueError("The grouped readback belongs to another run.")
    for key, receipt in results.items():
        if (receipt["operation"] != "decode" or receipt["input_sha256"] != expected[key]
                or receipt["output_sha256"] != digest(current[key])
                or receipt["model"] != "minimax_h3_video_vae_int8_convrot.safetensors"):
            raise ValueError("The grouped decode does not bind the same original H3 VAE input and picture.")
    return {key: (current[key], results[key]) for key in expected}, summary


def run(work, baseline, workers, grouped):
    started = time.perf_counter()
    cv2.setNumThreads(2)
    staged = work / "shared-fog"
    plan_path = staged / "bank-plan.json"
    plan = json.loads(plan_path.read_text())
    source_pilot = work / "npu-runs" / "pilot"
    neutral = source_pilot / "native/base-decode/hero.mp4"
    original = json.loads((source_pilot / "result.json").read_text())
    if (plan["original_master_sha256"] != FROZEN_MASTER[1] or plan["sized_master_sha256"] != digest(SIZED)
            or digest(neutral) != original["mother_vae_decode"]["output_sha256"]):
        raise ValueError("Shared bank lost the frozen H3 subject or its decoded neutral.")
    direct, baseline_receipt, direct_rows = ordered_direct(work, baseline, plan)
    if original["original_pcm"]["source_decoded_pcm_sha256"] != baseline_receipt["original_pcm"]["source_decoded_pcm_sha256"]:
        raise ValueError("The audio clocks differ across the two replay paths.")
    jobs = []
    for key in TRIALS:
        staged_tensor = staged / f"{key}.latent"
        if digest(staged_tensor) != plan["trials"][key]["candidate_latent_sha256"]:
            raise ValueError("A prepared task tensor differs from its staged bytes.")
        jobs.append((key, staged_tensor, staged / key / "decode"))
    group_facts = None
    if grouped:
        decoded, group_facts = read_group(grouped, jobs, workers)
    else:
        budget = stock_budget()
        inspected = {worker: state(worker) for worker in workers}
        pids = inspected[workers[0]]["pids"]
        if any(metric["pids"] != pids or metric["busy"] or len(metric["free"]) != 2
               or min(metric["free"]) < budget["decode_required_free_bytes"] for metric in inspected.values()):
            raise RuntimeError("An assigned research lane is unavailable for a safe original H3 decode.")

        def invoke(operation, source, output, worker):
            return bounded_vae(operation, source, output, worker, pids, budget)

        decoded = model_run(workers, "decode", jobs, invoke)
        if any(state(worker)["pids"] != pids for worker in workers):
            raise RuntimeError("The production worker processes changed during this experiment.")
    master = high.read(SIZED)
    neutral_rgb = high.read(neutral).astype(np.float32)
    edits, controls = {}, {}
    for key in TRIALS:
        path = work / "guides" / key / "controls.npz"
        guide, alpha, guards, meta = control(path, master, plan["sized_master_sha256"])
        if meta["controls_sha256"] != plan["trials"][key]["ref_control_sha256"]:
            raise ValueError("The weather control changed since the shared latent was prepared.")
        picture = part_picture(master, alpha, high.read(decoded[key][0]).astype(np.float32) - neutral_rgb)
        output = staged / key / "picture.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        high.output(output, picture, 0)
        edits[key], controls[key] = output, (guide, alpha, guards)
    hypit = source_pilot / "hypit"
    mother = json.loads((hypit / "mother.json").read_text())
    sound = (hypit / mother["run"] / "continuous-audio.m4a", mother["audio"])
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    result = delivery.group_build(hypit, "fog-bank-shared", edits, {key: digest(path) for key,path in edits.items()},
                                  ffmpeg, ffprobe, 2, 1, sound, mother["master_frame_hashes"])
    finished = staged / "delivery"
    finished.mkdir(exist_ok=True)
    direct_mother = direct / "delivery" / baseline_receipt["master"]["file"]
    if (digest(direct_mother) != baseline_receipt["master"]["file_sha256"]
            or baseline_receipt["master"]["file_sha256"] != original["master"]["file_sha256"]):
        raise ValueError("The shared and direct Hypit comparison masters differ.")
    actual_master = high.read(direct_mother)
    finals, strips = {}, {}
    for row in result["outputs"]:
        key = row["id"]
        archive = finished / row["file"]
        shutil.copyfile(delivery.verified_output(hypit / result["run"], row), archive)
        delivery.require_hash(archive, row["file_sha256"])
        direct_sequence = high.read(direct/"delivery"/direct_rows[key]["hypit"]["file"])
        shared_sequence = high.read(archive)
        finals[key] = {"quality": matched_checks(actual_master, direct_sequence, shared_sequence, *controls[key]),
                       "true_vae_decode": decoded[key][1], "hypit": row}
        strips[key] = weather_strip(shared_sequence)
        draw_comparison(staged/f"{key}-bank-side-by-side.jpg", {
            "独立编码 Hypit 成片": direct_sequence, "共享参考 Hypit 成片": shared_sequence,
        }, [12, 48, 96, 134], (0, 47, 576, 238))
    distinct = pairwise(list(strips), list(strips.values()))[0][0]
    passes = sum(row["quality"]["matched_pass"] for row in finals.values())
    shared_jobs = [item[1] for item in decoded.values()]
    direct_jobs = [row[role] for row in direct_rows.values() for role in ("model_vae_encode", "model_vae_decode")]
    dump(staged/"qualified-pilot.json", {
        "bank_plan_sha256": digest(plan_path), "independent_receipt_sha256": digest(direct/"result.json"),
        "shared_vae_encodes": 0, "shared_vae_decodes": len(decoded),
        "new_text_to_video_calls": 0, "shared_wall_seconds": time.perf_counter()-started,
        "previous_grouped_remote_decode": group_facts,
        "shared_new_vae_graph_executions": sum(not job["cache_hit"] for job in shared_jobs),
        "shared_new_vae_task_seconds": sum(job["seconds"] for job in shared_jobs if not job["cache_hit"]),
        "direct_new_vae_graph_executions_exc_neutral": sum(not job["cache_hit"] for job in direct_jobs),
        "direct_new_vae_task_seconds_exc_neutral": sum(job["seconds"] for job in direct_jobs if not job["cache_hit"]),
        "shared_pair_area_median": distinct, "shared_pair_pass": distinct >= GATE,
        "matched_pass_count": passes, "ready_for_larger_validation": passes == len(TRIALS) and distinct >= GATE,
        "shared_original_pcm_sha256": mother["audio"]["source_decoded_pcm_sha256"],
        "shared_hypit_build": result["build"], "trials": finals,
        "scope": "Two real weather clips through each route. Candidate-bank pair entails no per-order encode; original decoded neutral reused.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=RUNTIME/"replacement-weather-batch")
    parser.add_argument("--direct-run", default="fog-bank-direct")
    parser.add_argument("--workers", nargs="+", choices=(2, 4), type=int, required=True)
    parser.add_argument("--grouped-decodes", type=Path)
    args = parser.parse_args()
    if not args.direct_run.replace("-", "").isalnum() or len(set(args.workers)) != len(args.workers):
        parser.error("Select a named direct run and distinct assigned workers.")
    run(args.work.resolve(), args.direct_run, args.workers, args.grouped_decodes)
