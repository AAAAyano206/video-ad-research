"""Deliver registered fill-light variants via the worker 2 H3 VAE and Hypit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

import full_timeline as audit
from prepare import HERE, REF, SOURCE, SOURCE_SHA, WORK, digest, dump, high
from run import (FRESH, FROZEN_MASTER, SHAPE, bounded_vae, delivery, latent, locked_projection, model_run,
                 part_picture, prepare_master, projected, projection, save_latent, state, stock_budget)
from scene import draw_comparison


WORKER = 2
WEIGHT = "minimax_h3_video_vae_int8_convrot.safetensors"
PILOT = ("fill-107", "fill-219", "fill-411")
STRENGTH = 1.04
NEUTRAL = WORK / "actual-side-soft/native/original"


def read(path):
    return json.loads(path.read_text())


def verified_native(source, out, receipt_path, operation, worker=None):
    receipt = read(receipt_path)
    if (receipt["model"] != WEIGHT or receipt["operation"] != operation
            or receipt["input_sha256"] != digest(source) or receipt["output_sha256"] != digest(out)
            or (worker is not None and receipt["worker"] != worker)):
        raise ValueError(f"Unexpected original H3 {operation} lineage at {receipt_path}")
    return receipt


def orient_pair_proof(proof):
    pp = proof["pair_proof_sha256"]
    return {"guide_catalog": proof["source_catalog_sha256"], "same_time_pair_proof": pp,
            "registered_master": proof["source"]["source_sha256"], "support": proof["support_sha256"],
            "strength": STRENGTH, "ordered_worker": WORKER, "runner_sha256": digest(Path(__file__))}


class Guides:
    def __init__(self, path, original):
        self.path = path
        self.manifest = read(path / "batch-manifest.json")
        if (self.manifest["selected_input_count"] != 100 or self.manifest["qualified_pairs"] != 4950
                or self.manifest["source"]["source_sha256"] != FROZEN_MASTER[1]
                or self.manifest["source"]["sized_source_sha256"] != SOURCE_SHA
                or hashlib.sha256(memoryview(original)).hexdigest() != self.manifest["origin_rgb_sha256"]):
            raise ValueError("Need the verified same-master 100-guide cohort")
        self.rows = {row["id"]: row for row in self.manifest["rows"]}
        if len(self.rows) != 100:
            raise ValueError("Repeated ID in frozen cohort")
        support = path / "support.npz"
        pair_proof = path / "pair-proof.npz"
        if (digest(support) != self.manifest["support_sha256"]
                or digest(pair_proof) != self.manifest["pair_proof_sha256"]):
            raise ValueError("Light support and all-frame sampling must match the frozen cohort")
        with np.load(support, allow_pickle=False) as data:
            self.indices = data["pixel_indices"]
            self.guard = data["road_guard"]
        with np.load(pair_proof, allow_pickle=False) as data:
            self.samples = data["sampled_indices"]
            self.signatures = dict(zip(data["order_ids"], data["signatures"], strict=True))
        self.original = original
        if np.any(self.guard.ravel()[self.indices]):
            raise ValueError("A packed guide overlaps protected geometry")

    def order(self, key):
        row = self.rows[key]
        archive = self.path / "guides" / f"{key}.npz"
        if digest(archive) != row["packed_sha256"]:
            raise ValueError(f"{key} packed guide hash mismatch")
        image = self.original.copy()
        matte = np.zeros(self.original.shape[:-1], np.float32)
        with np.load(archive, allow_pickle=False) as data:
            image.reshape(-1, 3)[self.indices] = data["rgb"]
            matte.ravel()[self.indices] = data["matte"]
        if hashlib.sha256(memoryview(image)).hexdigest() != row["reconstructed_rgb_sha256"]:
            raise ValueError(f"{key} failed complete frame reconstruction")
        return image, matte


def assemble_native_inputs(work, key, guides):
    ref, matte = guides.order(key)
    folder = work / "native" / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "reference.mp4"
    if not path.is_file():
        high.output(path, ref, 0, tail=14)
    recipe = folder / "reference.json"
    note = {"guide_rgb_sha256": guides.rows[key]["reconstructed_rgb_sha256"], "encoded_reference_sha256": digest(path)}
    if recipe.is_file() and read(recipe) != note:
        raise ValueError(f"{key} H3 reference bytes changed")
    dump(recipe, note)
    return path, folder, ref, matte


def average_by_frame(matrix, mask, q):
    collected = [float(row[allowed].mean()) for row, allowed in zip(matrix, mask, strict=True) if allowed.any()]
    return float(np.percentile(collected, q)) if collected else None


def detail_check(original, candidate, reference, matte, guides, key):
    source_to_guide = np.abs(original.astype(np.int16) - reference).mean(axis=-1)
    edit_to_guide = np.abs(candidate.astype(np.int16) - reference).mean(axis=-1)
    difference = candidate.astype(np.int16) - original
    abs_diff = np.abs(difference).mean(axis=-1)
    focus = (matte > .60) & (source_to_guide >= 4)
    original_mae = average_by_frame(source_to_guide, focus, 50)
    candidate_mae = average_by_frame(edit_to_guide, focus, 50)
    visible_change = average_by_frame(abs_diff, focus, 50)
    guard = average_by_frame(abs_diff, guides.guard, 95)
    outside = average_by_frame(abs_diff, matte == 0., 95)
    signature = np.rint(difference.reshape(-1, 3)[guides.samples] @ REF.LUMA).astype(np.int16)
    target = guides.signatures[key]
    correlated = float(np.corrcoef(signature.ravel(), target.ravel())[0, 1])
    qualified_count, quarters, enough = audit.coverage((signature >= 6).mean(axis=-1) >= audit.VISIBILITY_SHARE, 0)
    luma_delta = np.mean(np.abs(signature - target), axis=-1)
    sharp_residual = float(np.percentile(np.abs(np.diff(luma_delta, n=2)), 95))
    tests = {
        "tracked_location_in_every_frame": bool(focus.any(axis=(1, 2)).all()),
        "target_color_improves": candidate_mae is not None and candidate_mae <= .66 * original_mae,
        "actual_change_present": visible_change is not None and visible_change >= 2.5,
        "track_and_outside_protected": max(guard, outside) <= 1.8,
        "spatial_brightness_matches_order": bool(np.isfinite(correlated) and correlated >= .75),
        "full_shot_brightness_visible": bool(enough),
        "no_abrupt_lighting_error": sharp_residual <= 2.,
    }
    result = {"original_rgb_mae_in_target": original_mae, "delivered_rgb_mae_in_target": candidate_mae,
              "delivered_rgb_change_in_target": visible_change, "protected_rgb_mae_p95": guard,
              "outside_edit_rgb_mae_p95": outside, "sampled_luma_shape_correlation": correlated,
              "qualified_visible_frames": int(qualified_count), "qualifying_frames_by_quarter": quarters.tolist(),
              "p95_temporal_luma_residual_second_difference": sharp_residual,
              "gates": tests, "technical_pass": all(tests.values()), "sampled_delivered_luma": signature.tolist()}
    return result


def neutral_reuse(work, original):
    current = work / "neutral-reference.mp4"
    if not current.is_file():
        high.output(current, original, 0, tail=14)
    earlier = NEUTRAL / "reference.mp4"
    if digest(current) != digest(earlier):
        raise ValueError("Existing native control does not match the current original H3 input")
    tensor = NEUTRAL / "code.latent"
    comparison = NEUTRAL / "decode/hero.mp4"
    enc = verified_native(earlier, tensor, NEUTRAL / "encode.json", "encode")
    dec = verified_native(tensor, comparison, NEUTRAL / "decode/decode.json", "decode")
    return latent(tensor), high.read(comparison).astype(np.float32), {"encode": enc, "decode": dec, "reused": True}


def run(work, guide_path, requested, workers, size):
    if workers != [WORKER]:
        raise ValueError("Only original H3 research worker 2 is assigned to this experiment")
    started = time.monotonic()
    budget = stock_budget()
    worker_before = state(WORKER)
    if (worker_before["busy"] or len(worker_before["free"]) != 2
            or min(worker_before["free"]) < max(budget["encode_required_free_bytes"], budget["decode_required_free_bytes"])):
        raise RuntimeError("Research worker 2 does not meet the stock H3 tiled-VA preflight")
    process_ids = worker_before["pids"]

    def invoke(op, src, folder, assigned):
        if assigned != WORKER:
            raise RuntimeError("The batch attempted to assign a different worker")
        result = folder / ("code.latent" if op == "encode" else "hero.mp4")
        note = folder / f"{op}.json"
        if result.is_file() and note.is_file():
            return result, verified_native(src, result, note, op, assigned) | {"reused_by_batch": True}
        for backoff in (0, 2, 4):
            if backoff:
                time.sleep(backoff)
            try:
                path, receipt = bounded_vae(op, src, folder, WORKER, process_ids, budget)
                if receipt["worker"] != WORKER or receipt["model"] != WEIGHT:
                    raise RuntimeError("Original H3 job did not return from research worker 2")
                return path, receipt | {"reused_by_batch": False}
            except RuntimeError as error:
                if "preflight" not in str(error):
                    raise
        raise RuntimeError("Research worker 2 became unavailable after the safe retries")

    normalized, mother, sound = prepare_master(work)
    if digest(normalized) != SOURCE_SHA:
        raise ValueError("Hypit prepared a different mother")
    original = high.read(normalized)
    guides = Guides(guide_path, original)
    orders = list(guides.rows) if requested is None else requested
    if not orders or len(set(orders)) != len(orders) or any(key not in guides.rows for key in orders):
        raise ValueError("Use distinct approved light orders")
    base, neutral, neutral_note = neutral_reuse(work, original)
    layer = projection(FRESH)
    output = work / "delivery"
    output.mkdir(exist_ok=True)
    bound = orient_pair_proof(guides.manifest)
    original_record = mother["outputs"][0]
    src_master = delivery.verified_output(work / "hypit" / mother["run"], original_record)
    if not (output / "master.mp4").is_file():
        shutil.copyfile(src_master, output / "master.mp4")
    delivery.require_hash(output / "master.mp4", original_record["file_sha256"])
    actual_master = high.read(output / "master.mp4")
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    results, pending = {}, []
    for key in orders:
        p = output / f"{key}.json"
        if not p.is_file():
            pending.append(key)
            continue
        entry = read(p)
        if entry["batch_recipe"] != bound or entry["hypit"]["id"] != key:
            raise ValueError(f"Archived {key} uses a different source or pipeline")
        delivery.require_hash(output / entry["hypit"]["file"], entry["hypit"]["file_sha256"])
        results[key] = entry
    print(f"Worker 2 ready. Original H3 neutral cache verified. {len(pending)} of {len(orders)} pending guides.", flush=True)
    job_counts = {"encode": 0, "decode": 0}
    hypit_terms = []
    measurements = {}
    for lo in range(0, len(pending), size):
        portion = pending[lo:lo + size]
        inputs, encoded, isolated_notes, decoded = {}, {}, {}, {}
        # The local feeder builds one guide ahead while the assigned NPU
        # returns its preceding result. One ModelArts request remains active.
        with ThreadPoolExecutor(max_workers=1) as local:
            queued = local.submit(assemble_native_inputs, work, portion[0], guides)
            for index, key in enumerate(portion):
                path, folder, reference, matte = queued.result()
                if index + 1 < len(portion):
                    queued = local.submit(assemble_native_inputs, work, portion[index + 1], guides)
                inputs[key] = (path, folder, matte)
                code, encoded[key] = model_run([WORKER], "encode", [(key, path, folder / "encode")], invoke)[key]
                search = projected(matte, 25)
                inner = projected(matte, 3)
                border = np.clip(1.22 * search - 1.20 * inner, 0., .93).astype(np.float32)
                patch, isolated_notes[key] = locked_projection(base, STRENGTH * (latent(code) - base), search, border, layer)
                outside = np.broadcast_to(search == 0., SHAPE)
                if not np.array_equal(patch[outside], base[outside]):
                    raise ValueError(f"{key} changed protected VAE cells")
                changed = folder / "isolated.latent"
                save_latent(changed, patch)
                picture, decoded[key] = model_run([WORKER], "decode", [(key, changed, folder / "decode")], invoke)[key]
                inputs[key] += (picture,)
                job_counts["encode"] += int(not encoded[key]["reused_by_batch"])
                job_counts["decode"] += int(not decoded[key]["reused_by_batch"])
        local_inputs = {}
        with ThreadPoolExecutor(max_workers=2) as local:
            def compose(item):
                key, (_, folder, matte, picture) = item
                delta = high.read(picture).astype(np.float32) - neutral
                image = part_picture(original, matte, delta)
                candidate = folder / "input-to-hypit.mp4"
                high.output(candidate, image, 0)
                return key, candidate
            local_inputs.update(local.map(compose, inputs.items()))
        group_name = "light-" + hashlib.sha256(",".join(portion).encode()).hexdigest()[:16]
        source_hashes = {key: digest(path) for key, path in local_inputs.items()}
        result = delivery.group_build(work / "hypit", group_name, local_inputs, source_hashes,
                                      ffmpeg, ffprobe, 3, 1, sound, mother["master_frame_hashes"])
        if result["build"]["local_operations"] != 3 * len(portion):
            raise ValueError("Hypit did not finish all assigned light operations")
        hypit_terms.append(result["build"])
        for entry in result["outputs"]:
            key = entry["id"]
            if (entry["original_input_sha256"] != source_hashes[key] or entry["decoded_frames"] != 144
                    or entry["decoded_pcm_sha256"] != original_record["decoded_pcm_sha256"]):
                raise ValueError(f"{key} does not match its actual picture count or source audio")
            mp4 = output / entry["file"]
            src = delivery.verified_output(work / "hypit" / result["run"], entry)
            shutil.copyfile(src, mp4)
            delivery.require_hash(mp4, entry["file_sha256"])
            reference, matte = guides.order(key)
            actual = high.read(mp4)
            stats = detail_check(actual_master, actual, reference, matte, guides, key)
            sig = stats.pop("sampled_delivered_luma")
            proof = {"batch_recipe": bound, "id": key, "fixture": guides.rows[key]["fixture"],
                     "quality": stats, "file_sha256": entry["file_sha256"], "hypit": entry,
                     "hypit_build": result["build"], "guide_native": encoded[key], "isolated_native": decoded[key],
                     "isolated_weight_intervention": isolated_notes[key], "sampled_delivered_luma": sig,
                     "new_text_to_video_calls": 0, "production_weights_written": False}
            dump(output / f"{key}.json", proof)
            results[key] = proof
            print(f"{key} actual Hypit {stats['qualified_visible_frames']}/144 visible; gate {stats['technical_pass']}", flush=True)
            if key in PILOT:
                draw_comparison(work / f"{key}-comparison.jpg",
                                {"原 H3 母版": actual_master, "配准引导": reference, "Hypit 实际交付": actual},
                                [36, 64, 104, 134], (29, 120, 555, 322))
        dump(work / "progress.json", {"requested": len(orders), "actual_hypit_outputs": len(results),
                 "actual_worker_2_new_calls": job_counts, "technical_passes": sum(item["quality"]["technical_pass"]
                                                                               for item in results.values()),
                 "wall_seconds": round(time.monotonic() - started, 3)})
    if state(WORKER)["pids"] != process_ids:
        raise RuntimeError("Production process fingerprints changed during this research")
    ordered = [results[key] for key in orders]
    if len({row["hypit"]["decoded_rgb_frames_sha256"] for row in ordered}) != len(orders):
        raise ValueError("Duplicate delivered images in a light-order cohort")
    sig = np.asarray([row["sampled_delivered_luma"] for row in ordered], np.int16)
    pairs, counts, _ = audit.separation(sig, 0)
    pos = np.triu_indices(len(orders), 1)
    actual_ok = int(pairs[pos].sum())
    total = len(pos[0])
    weakest = min(counts[pos]) if total else None
    summary = {"selected": len(orders), "actual_hypit_outputs": len(orders), "workers": workers,
               "technical_pass_count": sum(row["quality"]["technical_pass"] for row in ordered),
               "original_H3_model": WEIGHT, "resident_processes_unchanged": True,
               "source_master": original_record, "neutral_native_cache": neutral_note,
               "registered_controls": bound, "new_text_to_video_calls": 0, "production_weights_written": False,
               "actual_H3_VAE_calls_in_this_invocation": job_counts, "hypit_constructed_this_invocation": hypit_terms,
               "pair_visibility": {"pairs": total, "passes": actual_ok,
                                   "min_qualifying_visible_frames": int(weakest) if weakest is not None else None,
                                   "rejected_pairs": [[orders[a], orders[b], int(counts[a, b])]
                                                      for a, b in zip(*pos, strict=True) if not pairs[a, b]]},
               "time_including_verification_and_Hypit_seconds": round(time.monotonic() - started, 3),
               "rows": [{k: v for k, v in row.items() if k != "sampled_delivered_luma"} for row in ordered]}
    report = work / ("full-result.json" if requested is None else "pilot-result.json")
    dump(report, summary)
    print(json.dumps({k: v for k, v in summary.items() if k in ("selected", "actual_hypit_outputs",
                    "technical_pass_count", "pair_visibility", "time_including_verification_and_Hypit_seconds")}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=WORK / "stock-h3-worker2")
    cli.add_argument("--guides", type=Path, default=WORK / "full-guides")
    cli.add_argument("--workers", type=int, nargs="+", choices=(WORKER,), required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    cli.add_argument("--group-size", type=int, choices=range(1, 9), default=5)
    args = cli.parse_args()
    if args.workers != [WORKER]:
        cli.error("Set --workers 2 once")
    if args.full:
        pilot = args.work / "pilot-result.json"
        if not pilot.is_file() or not (read(pilot)["technical_pass_count"] == 3
                                      and read(pilot)["pair_visibility"]["passes"] == 3):
            cli.error("Validate all three original H3 pilot outputs and their pair differences before this batch")
    cv2.setNumThreads(2)
    run(args.work, args.guides, list(PILOT) if args.pilot else None, args.workers, args.group_size)
