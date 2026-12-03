"""Generate and deliver real wheel variants from prepared wheel guides."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from batch import CRF, DEFAULT, DETAIL, MODEL, PILOT, PREVIOUS, STRENGTH
from batch import Shot, native, orders, read, recipes


def bind_guide(shot, key):
    path = shot.work / "native" / key
    guide = read(path / "guide.json")
    reference = path / "reference.mp4"
    if (any(guide.get(name) != expected for name, expected in shot.lineage.items())
            or guide["id"] != key or guide["recipe_sha256"] != recipes()
            or guide["guide_sha256"] != native.digest(reference)):
        raise ValueError(f"{key}: reference no longer matches the wheel order")
    return path, reference, guide


def neutral_reference(shot):
    path = shot.work / "native" / "neutral"
    path.mkdir(parents=True, exist_ok=True)
    reference = path / "reference.mp4"
    if not reference.is_file():
        native.high.output(reference, shot.plate, 0, tail=14)
    prior = PREVIOUS / "refined/native/original"
    if (prior / "reference.mp4").is_file() and native.digest(prior / "reference.mp4") == native.digest(reference):
        # The existing control includes the exact same source image sequence,
        # VAE checkpoint, padding and resize. Its receipt is verified again.
        for file in ("code.latent", "encode.json", "decode/hero.mp4", "decode/decode.json"):
            src, dst = prior / file, path / file
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    return path, reference


def completed_delivery(shot, artifact_dir, key, recipe):
    checkpoint = artifact_dir / f"{key}.json"
    if not checkpoint.is_file():
        return False
    actual = read(checkpoint)
    folder, reference, guide = bind_guide(shot, key)
    original = actual["original_h3"]
    row = actual["delivery"]
    if (actual["id"] != key or row["id"] != key
            or any(actual.get(name) != expected for name, expected in shot.lineage.items())
            or actual["delivery_method_sha256"] != recipe
            or original["guide_sha256"] != guide["guide_sha256"]
            or original["encode"]["input_sha256"] != native.digest(reference)
            or original["decode"]["input_sha256"] != native.digest(folder / "isolated.latent")
            or original["encode"]["output_sha256"] != native.digest(folder / "code.latent")
            or original["decode"]["output_sha256"] != native.digest(folder / "isolated/hero.mp4")
            or original["encode"]["model"] != MODEL or original["decode"]["model"] != MODEL
            or original["source_sha256"] != native.digest(folder / "input-to-hypit.mp4")
            or row["original_input_sha256"] != original["source_sha256"]
            or int(row["decoded_frames"]) != 144 or row["delivery_crf"] != CRF
            or row["decoded_pcm_sha256"] != shot.mother["outputs"][0]["decoded_pcm_sha256"]):
        raise ValueError(f"{key}: prior delivery differs from the current method or evidence")
    native.delivery.require_hash(artifact_dir / row["file"], row["file_sha256"])
    return True


def render(shot, active, workers, chunk_size):
    started = time.monotonic()
    budget = native.stock_budget()
    observed = {worker: native.state(worker) for worker in workers}
    eligible = [worker for worker, result in observed.items() if not result["busy"] and len(result["free"]) == 2
                and min(result["free"]) >= budget["encode_required_free_bytes"]]
    if not eligible:
        raise RuntimeError("No assigned H3 worker currently meets the stock VAE inference budget")
    processes = observed[eligible[0]]["pids"]
    if any(result["pids"] != processes for result in observed.values()):
        raise RuntimeError("Production process identity changed before dispatch")
    counts = {"encode": {"fresh": 0, "reused": 0}, "decode": {"fresh": 0, "reused": 0}}
    count_lock = threading.Lock()

    def invoke(operation, source, folder, worker):
        result = folder / ("code.latent" if operation == "encode" else "hero.mp4")
        if result.is_file() and (folder / f"{operation}.json").is_file():
            path, record = native.high.ref.vae_job(operation, source, folder, worker)
            classification = "reused"
        else:
            for delay in (0, 2, 4):
                time.sleep(delay)
                try:
                    path, record = native.bounded_vae(operation, source, folder, worker, processes, budget)
                    break
                except RuntimeError as error:
                    if "preflight" not in str(error):
                        raise
            else:
                raise RuntimeError(f"Assigned research worker {worker} no longer fits the VAE budget")
            classification = "fresh"
        if record["model"] != MODEL or record["operation"] != operation:
            raise RuntimeError(f"{operation} does not use the installed original H3 VAE")
        with count_lock:
            counts[operation][classification] += 1
        return path, record

    neutral_folder, neutral_source = neutral_reference(shot)
    neutral_path, neutral_encode = native.model_run(
        eligible, "encode", [("neutral", neutral_source, neutral_folder)], invoke)["neutral"]
    neutral_clip, neutral_decode = native.model_run(
        eligible, "decode", [("neutral", neutral_path, neutral_folder / "decode")], invoke)["neutral"]
    base = native.latent(neutral_path)
    neutral = native.high.read(neutral_clip).astype(np.float32)
    patched_scope = native.projected(shot.matte, 25)
    center = native.projected(shot.matte, 3)
    border = np.clip(1.22 * patched_scope - 1.20 * center, 0., .93).astype(np.float32)
    layer = native.projection(native.FRESH)
    outside = np.broadcast_to(patched_scope == 0., native.SHAPE)
    artifact_dir = shot.work / "delivery"
    delivery_method = hashlib.sha256(
        (native.digest(Path(__file__)) + native.digest(Path(native.__file__)) + recipes()).encode()
    ).hexdigest()
    if not (artifact_dir / "master.mp4").is_file():
        shutil.copyfile(shot.work / "hypit" / shot.mother["run"] / "master.mp4", artifact_dir / "master.mp4")
    native.delivery.require_hash(artifact_dir / "master.mp4", shot.mother["outputs"][0]["file_sha256"])
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    native.dump(shot.work / "neutral.json", shot.lineage | {"encode": neutral_encode, "decode": neutral_decode})
    pending = [row for row in active if not completed_delivery(shot, artifact_dir, row[0], delivery_method)]
    if pending:
        (shot.work / "model-stage-complete.json").unlink(missing_ok=True)

    for offset in range(0, len(pending), chunk_size):
        chunk = pending[offset: offset + chunk_size]
        source_details = {key: bind_guide(shot, key) for key, _, _ in chunk}
        encodes = native.model_run(eligible, "encode", [
            (key, reference, folder) for key, (folder, reference, _) in source_details.items()
        ], invoke)
        jobs, projection = [], {}
        for key, _, _ in chunk:
            code, _ = encodes[key]
            delta = STRENGTH * (native.latent(code) - base)
            patched, projection[key] = native.locked_projection(base, delta, patched_scope, border, layer)
            if not np.array_equal(patched[outside], base[outside]):
                raise ValueError(f"{key}: edit changed latent cells outside the wheel boundary")
            folder = source_details[key][0]
            edited = folder / "isolated.latent"
            native.save_latent(edited, patched)
            jobs.append((key, edited, folder / "isolated"))
        decodes = native.model_run(eligible, "decode", jobs, invoke)
        if offset + len(chunk) == len(pending):
            # The remaining work is local composition and delivery. Publish
            # the exact completed ModelArts jobs before that phase starts.
            native.dump(shot.work / "model-stage-complete.json", {
                "fresh_call_counts": counts, "workers": eligible,
                "original_h3_vae": MODEL,
                "last_group_outputs": {key: {
                    "decode_prompt_id": record["prompt_id"], "output_sha256": record["output_sha256"],
                } for key, (_, record) in decodes.items()},
                "selected": len(active), "npu_calls_pending": 0,
            })
            print("ModelArts work complete. Remaining wheel composition and Hypit delivery are local.", flush=True)
        sources, verified, upstream = {}, {}, {}
        for key, _, _ in chunk:
            clip, decode_record = decodes[key]
            folder, reference, guide = source_details[key]
            candidate = folder / "input-to-hypit.mp4"
            details = {"guide_sha256": guide["guide_sha256"], "decode_sha256": decode_record["output_sha256"],
                       "strength": STRENGTH, "high_frequency_guide_share": DETAIL,
                       "weight_guard": projection[key],
                       "guide_kind": guide["kind"], "latent_changed_cells_outside_support": 0}
            cached = folder / "composite.json"
            if candidate.is_file() and cached.is_file():
                receipt = read(cached)
                if (any(receipt.get(field) != value for field, value in details.items())
                        or receipt["source_sha256"] != native.digest(candidate)):
                    raise ValueError(f"{key}: composition no longer matches its registered native decode")
            else:
                native_delta = native.high.read(clip).astype(np.float32) - neutral
                pixels = native.part_picture(shot.plate, shot.matte, native_delta, native.high.read(reference), DETAIL)
                native.high.output(candidate, pixels, 0)
                receipt = details | {"source_sha256": native.digest(candidate)}
                native.dump(cached, receipt)
            sources[key] = candidate
            verified[key] = receipt["source_sha256"]
            upstream[key] = receipt | {"encode": encodes[key][1], "decode": decode_record}
        # Filenames are derived from the IDs to keep pilot and batch receipts
        # distinct and allow exact restarts without cross-linking orders.
        identity = hashlib.sha256(",".join(sources).encode()).hexdigest()[:14]
        if not ffmpeg or not ffprobe:
            raise RuntimeError("Hypit delivery requires ffmpeg and ffprobe")
        bundle = native.delivery.group_build(shot.work / "hypit", f"wheel-{identity}", sources, verified,
                                             ffmpeg, ffprobe, 3, CRF, shot.sound, shot.mother["master_frame_hashes"])
        if bundle["build"]["local_operations"] != 3 * len(sources):
            raise ValueError("Hypit operation count does not match the wheel set")
        for item in bundle["outputs"]:
            key = item["id"]
            if item["original_input_sha256"] != verified[key]:
                raise ValueError("Hypit did not construct the verified original H3 wheel candidate")
            source = native.delivery.verified_output(shot.work / "hypit" / bundle["run"], item)
            output = artifact_dir / item["file"]
            shutil.copyfile(source, output)
            native.delivery.require_hash(output, item["file_sha256"])
            native.dump(artifact_dir / f"{key}.json", shot.lineage | {
                "id": key, "hypit": bundle["build"], "variants_in_hypit_build": len(sources),
                "delivery": item, "original_h3": upstream[key], "variant_text_to_video_calls": 0,
                "main_model_denoising_steps": 0, "production_weights_written": False,
                "delivery_method_sha256": delivery_method,
            })

    if native.state(eligible[0])["pids"] != processes:
        raise RuntimeError("Original H3 resident processes changed across the wheel run")
    manifest = [read(artifact_dir / f"{key}.json") for key, _, _ in active]
    if len({row["delivery"]["decoded_rgb_frames_sha256"] for row in manifest}) != len(manifest):
        raise ValueError("Wheel run contains identical decoded pictures")
    native.dump(artifact_dir / ("export-summary-" + manifest[0]["id"] + "-" + manifest[-1]["id"] + ".json"),
                {"source": shot.lineage, "outputs": len(manifest), "workers": eligible,
                 "duration_s": 6, "frames": 144, "actual_vae_calls_in_this_run": counts,
                 "previously_finished_outputs_revalidated": len(active) - len(pending),
                 "resident_processes_unchanged": True,
                 "hypit_provider_requests": 0, "text_to_video_calls": 0,
                 "encode_seconds_sum_including_reused": sum(row["original_h3"]["encode"]["seconds"] for row in manifest),
                 "decode_seconds_sum_including_reused": sum(row["original_h3"]["decode"]["seconds"] for row in manifest),
                 "wall_seconds": round(time.monotonic() - started, 3),
                 "receipts": [entry["id"] + ".json" for entry in manifest]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--ids", type=int, nargs="+", choices=range(1, 101))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, nargs="+", choices=(2, 4), required=True)
    parser.add_argument("--chunk-size", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    if args.full and args.ids:
        parser.error("Use --full or a list of IDs")
    if len(set(args.workers)) != len(args.workers):
        parser.error("Each assigned worker is permitted one inference lane")
    cv2.setNumThreads(1)
    shot = Shot(args.work.resolve())
    (shot.work / "delivery").mkdir(exist_ok=True)
    selected = set(range(1, 101) if args.full else args.ids or PILOT)
    active = [row for index, row in enumerate(orders(), start=1) if index in selected]
    render(shot, active, args.workers, args.chunk_size)


if __name__ == "__main__":
    main()
