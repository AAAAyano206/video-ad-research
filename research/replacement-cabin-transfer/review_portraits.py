"""Verify actual seated-passenger deliveries against the frozen source roster."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / ".runtime/remaining-delivery"
ORIGINAL_MASTER = ROOT / "lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4"
ORIGINAL_RECEIPT = ROOT / ".runtime/replacement-cabin-transfer/master-receipt.json"
H3_MASTER = "minimax_h3_fl2va_int8_convrot.safetensors"
H3_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
PILOTS = ("passenger-e", "passenger-f")
FRAMES = 144
FPS = 24
SIZE = (576, 384)
INSPECT = (12, 72, 120)
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
VAE_GRAPHS = {
    "encode": {"VAELoader", "LoadVideo", "GetVideoComponents", "VAEEncode", "SaveLatent"},
    "decode": {"VAELoader", "LoadLatent", "VAEDecode", "ImageFromBatch", "CreateVideo", "SaveVideo"},
}

sys.path.insert(0, str(HERE.parent / "replacement-environment-library"))
from review_panoramas import extract, load, probe, sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pcm_fingerprint(clip):
    pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-vn",
         "-c:a", "pcm_s16le", "-ac", "2", "-ar", "48000", "-f", "s16le", "-"], timeout=40)
    require(len(pcm) == 288000 * 4, f"Unexpected decoded PCM length: {clip}")
    return hashlib.sha256(pcm).hexdigest()


def picture_hashes(clip, receipt, pcm_sha):
    require(receipt["decoded_frames"] == FRAMES and receipt["decoded_pcm_sha256"] == pcm_sha,
            f"The delivery receipt changes the original clock or audio: {clip}")
    probe(clip, receipt)
    frames = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-map", "0:v:0",
         "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-threads", "1",
         "-f", "framehash", "-hash", "sha256", "-"], text=True, timeout=40)
    tuples = [line.split(",") for line in frames.splitlines() if line and not line.startswith("#")]
    require(f"#tb 0: 1/{FPS}" in frames.splitlines() and len(tuples) == FRAMES,
            f"Actual decoded frame count or time base changed: {clip}")
    require(all([int(field) for field in fields[:-1]] == [0, index, index, 1, SIZE[0]*SIZE[1]*3]
                for index, fields in enumerate(tuples)), f"Actual decoded frame cadence changed: {clip}")
    values = [fields[-1].strip() for fields in tuples]
    fingerprint = hashlib.sha256("".join(values).encode()).hexdigest()
    require(fingerprint == receipt["decoded_rgb_frames_sha256"],
            f"Actual decoded RGB does not match the Hypit receipt: {clip}")
    return values


def read_roster(inputs):
    path = inputs / "bulk-ready.json"
    roster = load(path)
    entries = roster["selected_100_identities"]
    require(len(entries) == len({entry["id"] for entry in entries}) == 100
            and {entry["id"] for entry in entries if entry["id"] in PILOTS} == set(PILOTS)
            and len({entry["control_sha256"] for entry in entries}) == 100,
            "The roster must contain E/F and exactly 98 distinct atlas controls.")
    sheets = {}
    for filename, fingerprint in roster["source_sheets"].items():
        require(re.fullmatch(r"plate-[a-d]\.png", filename), f"Unexpected source sheet: {filename}")
        sheet = inputs / "bulk-sheets" / filename
        require(sha(sheet) == fingerprint, f"Changed synthetic source sheet: {sheet}")
        with Image.open(sheet) as original:
            sheets[filename] = original.convert("RGB")
    file_fingerprints, pixel_fingerprints = set(), set()
    for entry in entries:
        key, source = entry["id"], entry["source"]
        require(source["original_h3_source"] is False, f"Synthetic source lineage was changed: {key}")
        if key in PILOTS:
            require(source["entirely_fictional"] and source["image_id"] == key and source["used_cell"] == "upper-left",
                    f"Incorrect source label for {key}")
            plate = inputs / "sources" / f"{key}.png"
            measured = sha(plate)
            require(measured == source["sha256"], f"Changed source portrait: {key}")
            with Image.open(plate) as original:
                require(list(original.size) == source["plate_resolution"], f"Changed portrait sheet size: {key}")
                pixels = original.convert("RGB").crop((0, 0, original.width//2, original.height//2)).tobytes()
        else:
            filename = source["sheet_file"]
            sheet_sha = roster["source_sheets"][filename]
            row, col = source["row"], source["column"]
            require(1 <= row <= 5 and 1 <= col <= 5 and source["sheet_sha256"] == sheet_sha
                    and key == f"p-{sheet_sha[:10]}-{row}{col}", f"Unexpected atlas slot: {key}")
            sheet = sheets[filename]
            width, height = sheet.size
            bounds = [round((col-1)*width/5), round((row-1)*height/5),
                      round(col*width/5), round(row*height/5)]
            crop = inputs / "bulk-crops" / f"{key}.png"
            measured = sha(crop)
            with Image.open(crop) as actual:
                rgb = actual.convert("RGB")
                correct_crop = ImageChops.difference(sheet.crop(tuple(bounds)), rgb).getbbox() is None
                pixels = rgb.tobytes()
            require(measured == source["crop_sha256"] and source["crop_xyxy"] == bounds and correct_crop,
                    f"Source crop does not match its original sheet cell: {key}")
        pixel_sha = hashlib.sha256(pixels).hexdigest()
        require(measured not in file_fingerprints and pixel_sha not in pixel_fingerprints,
                f"Duplicated source image: {key}")
        file_fingerprints.add(measured)
        pixel_fingerprints.add(pixel_sha)
    return {entry["id"]: entry for entry in entries}, sha(path)


def verify_vae(receipt, operation, original, output):
    fields = ("model", "operation", "worker", "input_sha256", "output_sha256",
              "prompt_id", "graph", "seconds", "cache_hit")
    local = load(output.with_name(f"{operation}.json"))
    classes = {node["class_type"]: node["inputs"] for node in receipt["graph"].values()}
    require(all(local[name] == receipt[name] for name in fields)
            and receipt["operation"] == operation and receipt["model"] == H3_VAE
            and receipt["worker"] in (2, 4) and receipt["seconds"] > 0
            and receipt["prompt_id"] and set(classes) == VAE_GRAPHS[operation]
            and len(receipt["graph"]) == len(classes)
            and classes["VAELoader"]["vae_name"] == H3_VAE
            and sha(original) == receipt["input_sha256"] and sha(output) == receipt["output_sha256"],
            f"The original stock ModelArts VAE {operation} evidence is incomplete: {original}")
    if operation == "decode":
        require(classes["ImageFromBatch"]["length"] == FRAMES and classes["CreateVideo"]["fps"] == FPS,
                f"Original H3 VAE decode graph changes the registered timeline: {original}")


def verify_hypit(run, build, row, candidate):
    key = row["id"]
    local = build["name"]
    require(row["hypit_build_id"] == build["build_id"] and key in build["targets"]
            and build["external_provider_requests"] == 0 and build["local_operations"] == 3*len(build["targets"])
            and Path(local).name == local and re.fullmatch(r"bld_[0-9TZ]+_[A-F0-9]+", build["build_id"]),
            f"Missing local Hypit build lineage: {key}")
    raw = load(run / "hypit" / f"{local}.json")
    require(raw["build"] == build and row in raw["outputs"] and Path(raw["run"]).name == raw["run"]
            and sha(candidate) == row["original_input_sha256"] == row["source_sha256"],
            f"Hypit build does not link the isolated derivative to its final output: {key}")
    path = run / "hypit" / raw["run"]
    project = path / "hypit"
    build_result, = project.glob(f".hypit/results/*/{build['build_id']}/result.json")
    built = load(build_result)
    artifact = built["outputs"][f"{key}.video"]["value"]
    native_picture = build_result.parent / artifact["path"]
    log = build_result.parent / built["executionLog"]["path"]
    events = [json.loads(line) for line in log.read_text().splitlines()]
    require(built["outcome"] == "complete" and built["title"] == local
            and set(built["targets"]) == {f"{name}.video" for name in build["targets"]}
            and {event["endpoint"] for event in events} == {"media.local"}
            and sum(event["kind"] == "completed" for event in events) == build["local_operations"]
            and native_picture.stat().st_size == artifact["size"]
            and sha(native_picture) == row["hypit_picture_archive_sha256"]
            and sha(project / "assets" / f"{key}.mp4") == row["source_sha256"]
            and sha(path / row["file"]) == row["file_sha256"] and (project / "package.json").is_file(),
            f"Missing actual Hypit artifact or package: {key}")


def pilot_rows(staging, roster):
    for key in PILOTS:
        run = staging / f"{key}-actual"
        path = run / "summary.json"
        if not path.is_file():
            continue
        pilot = load(path)
        native, hypit = pilot["native"], pilot["hypit"]
        require(native == load(run / "native.json") and sha(run / "native.json") == hypit["native_receipt_sha256"]
                and native["variant_text_to_video_calls"] == native["main_model_denoising_steps"] == 0
                and native["resident_processes_unchanged"] is True and hypit["hypit_external_provider_requests"] == 0
                and hypit["candidate"]["native_decode"] == f"{key}-isolated"
                and pilot["controls_sha256"] == roster[key]["control_sha256"]
                and pilot["original_master_sha256"] == native["master_sha256"],
                f"Missing frozen original-H3 or Hypit evidence: {key}")
        variant = hypit["variant"]
        clip = run / "delivery/replacement.mp4"
        require(clip == Path(roster[key]["actual_video"]) and variant["file"] == clip.name
                and variant["file_sha256"] == roster[key]["actual_video_sha256"],
                f"Pilot's actual Hypit file changed: {key}")
        yield {"run": run, "key": key, "stage": "pilot-final", "master": hypit["master"],
               "audio": hypit["audio"], "source_sha": pilot["original_master_sha256"],
               "build": next(item for item in hypit["hypit_builds"] if item["build_id"] == variant["hypit_build_id"]),
               "roi": pilot["controls"]["tracked_eye_midpoints_xy"],
               "guide": run / "native" / key / "reference.mp4",
               "hero": run / "native" / key / "isolated/hero.mp4",
               "candidate": run / f"{key}.mp4",
               "row": {"control": pilot["controls"], "model_vae_encode": native["encodes"][key],
                       "model_vae_decode": native["decodes"][f"{key}-isolated"],
                       "isolated_weights": native["weight_interventions"][key], "hypit": variant,
                       "quality": pilot["actual_hypit_delivery"]}}


def grouped_rows(work, allow_partial):
    for run in sorted((work / "npu-runs").glob("person-*")):
        result = run / "result.json"
        try:
            receipt = load(result) if result.is_file() else None
        except json.JSONDecodeError:
            if not allow_partial:
                raise
            receipt = None
        if receipt:
            require(receipt["status"] == "complete" and receipt["production_processes_unchanged"] is True
                    and receipt["new_text_to_video_calls"] == 0
                    and len(receipt["rows"]) == receipt["actual_hypit_outputs"],
                    f"Finished batch lacks proof of its original H3 and zero-T2V lineage: {run.name}")
            groups = [(receipt["rows"], receipt["hypit_builds"], receipt["group_decode_transport"],
                       receipt["master"], receipt["original_pcm"], receipt["original_master_sha256"])]
        elif allow_partial:
            mother_path = run / "hypit/mother.json"
            if not mother_path.is_file():
                continue
            groups = []
            for checkpoint in sorted((run / "verified-groups").glob("*.json")):
                try:
                    group, mother = load(checkpoint), load(mother_path)
                except json.JSONDecodeError:
                    continue
                master, = mother["outputs"]
                require(group["comparison_master_sha256"] == master["file_sha256"],
                        f"Group checkpoint belongs to a different master: {checkpoint}")
                groups.append((group["rows"], [group["build"]], group["decode_transports"],
                               master, mother["audio"], master["original_input_sha256"]))
        else:
            continue
        for rows, builds, transports, master, audio, source_sha in groups:
            build_by_id = {build["build_id"]: build for build in builds}
            decode_by_id = {}
            for transport in transports:
                require(transport["resident_h3_processes_unchanged"] is True,
                        f"Grouped decode did not preserve resident production processes: {run.name}")
                for member in transport["results"]:
                    decode_by_id[member["order"]] = member["receipt"]
            for row in rows:
                key = row["id"]
                require(re.fullmatch(r"p-[a-f0-9]{10}-[1-5][1-5]", key)
                        and row["hypit"]["id"] == key and row["hypit"]["file"] == f"{key}.mp4"
                        and row["guide_encode_route"] == "original-guide"
                        and decode_by_id.get(key) == row["model_vae_decode"],
                        f"Missing a tracked original guide encode or original grouped decode: {key}")
                build = build_by_id[row["hypit"]["hypit_build_id"]]
                folder = run / "native" / key
                yield {"run": run, "key": key, "stage": "batch-final" if receipt else "group-checkpoint",
                       "master": master, "audio": audio, "source_sha": source_sha, "build": build,
                       "roi": row["control"]["tracked_eye_midpoints_xy"], "row": row,
                       "guide": folder / "guide.mp4", "candidate": folder / "candidate.mp4",
                       "hero": run / "native/group-decoded" / build["name"] / key / "hero.mp4"}


def verify_clip(entry, registry, source_sha, pcm_sha, master_frames):
    key, run, row = entry["key"], entry["run"], entry["row"]
    registration = registry[key]
    control = Path(registration["control_path"])
    native = run / "native" / key
    clip = run / "delivery" / row["hypit"]["file"]
    encode_dir = native if key in PILOTS else native / "encode"
    require(row["control"] == load(control.with_name("control.json")) and row["control"]["id"] == key
            and row["control"]["source"] == registration["source"] and row["control"]["source_sha256"] == source_sha
            and sha(control) == row["control"]["controls_sha256"] == registration["control_sha256"],
            f"Delivered variant is bound to a different source/control: {key}")
    verify_vae(row["model_vae_encode"], "encode", entry["guide"], encode_dir / "code.latent")
    verify_vae(row["model_vae_decode"], "decode", native / "isolated.latent", entry["hero"])
    weights = row["isolated_weights"]
    require(weights["projection"] == "post_quant_conv" and weights["rank"] == 3
            and weights["production_weight_written"] is False and bool(weights["matrix_slice_sha256"])
            and weights["heldout_activation_rmse_after"] < weights["heldout_activation_rmse_before"],
            f"Insufficient isolated rank-three evidence: {key}")
    verify_hypit(run, entry["build"], row["hypit"], entry["candidate"])
    frames = picture_hashes(clip, row["hypit"], pcm_sha)
    changed = sum(current != base for current, base in zip(frames, master_frames, strict=True))
    require(changed == row["hypit"]["changed_frames_vs_master"] == FRAMES,
            f"Actual decoded pictures do not match all edited frames in the delivery receipt: {key}")
    return {"id": key, "run": run.name, "status": entry["stage"], "actual_mp4": str(clip),
            "source": registration["source"], "control_sha256": registration["control_sha256"],
            "delivery": row["hypit"], "technical_pass": row["quality"].get("technical_pass"),
            "quality": row["quality"], "model_vae_encode": row["model_vae_encode"],
            "model_vae_decode": row["model_vae_decode"], "isolated_weights": weights}


def visual_review(records, entries, output, contact_sheet, near_identity, workers):
    if not records:
        return {"contact_sheets": [], "near_identity_review": None}
    bounds = (-59, -72, 59, 73)

    def crops(record):
        path = Path(record["actual_mp4"])
        eye = entries[record["id"]]["roi"]
        output_tiles = []
        for frame in INSPECT:
            x, y = (round(point) for point in eye[frame])
            rgb = extract(path, frame)
            output_tiles.append(rgb.crop(tuple(edge + (x if i % 2 == 0 else y) for i, edge in enumerate(bounds))))
        return output_tiles

    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = list(pool.map(crops, records))
    sheets = []
    if contact_sheet:
        font = ImageFont.truetype(FONT, 22)
        small = ImageFont.truetype(FONT, 15)
        for low in range(0, len(samples), 8):
            length = min(8, len(samples) - low)
            board = Image.new("RGB", (610, 100 + 164*length), "#142835")
            draw = ImageDraw.Draw(board)
            draw.text((17, 13), "Hypit 成片 · 同一座位三时刻局部放大", fill="#f1f6fa", font=font)
            for column, frame in enumerate(INSPECT):
                draw.text((17+197*column, 57), f"{frame/FPS:.2f}s · 第 {frame} 帧", fill="#b4d4e7", font=small)
            for index in range(length):
                label = records[low+index]["id"]
                y = 91 + 164*index
                draw.text((17, y), label, fill="#f1f6fa", font=small)
                for column, tile in enumerate(samples[low+index]):
                    board.paste(tile, (17+197*column, y+18))
            path = output / f"actual-passengers-{low//8+1:02d}.jpg"
            board.save(path, quality=92, subsampling=0)
            sheets.append(path.name)
    similarity = None
    if near_identity:
        vectors = np.asarray([[np.asarray(tile.crop((30, 46, 88, 116)).resize((26, 30), Image.Resampling.LANCZOS),
                                           dtype=np.float32) for tile in tiles] for tiles in samples])
        luma = vectors @ np.array([.2126, .7152, .0722], dtype=np.float32)
        luma -= np.mean(luma, axis=(2, 3), keepdims=True)
        ranked = []
        for a, b in combinations(range(len(vectors)), 2):
            rgb_gap = float(np.mean(np.abs(vectors[a]-vectors[b])))
            luma_gap = float(np.mean(np.abs(luma[a]-luma[b])))
            ranked.append({"ids": [records[a]["id"], records[b]["id"]], "mean_rgb_gap": round(rgb_gap, 3),
                           "mean_centered_luma_gap": round(luma_gap, 3),
                           "visually_close_risk": rgb_gap <= 10 and luma_gap <= 10})
        ranked.sort(key=lambda pair: (pair["mean_rgb_gap"] + pair["mean_centered_luma_gap"]))
        similarity = {"method": "frontal inner-head RGB and mean-centered luminance at 0.50, 3.00 and 5.00 s",
                      "scope": "same-view review shortlist, no biometric identity or business decision",
                      "thresholds_0_to_255": {"mean_rgb_gap_max": 10, "mean_centered_luma_gap_max": 10},
                      "pairs_compared": len(ranked), "closest_pairs": ranked[:12],
                      "flagged_pairs": [row for row in ranked if row["visually_close_risk"]]}
        if ranked:
            show = ranked[:8]
            tiles_by_id = {row["id"]: tiles[1] for row, tiles in zip(records, samples, strict=True)}
            board = Image.new("RGB", (560, 68 + 167*len(show)), "#142835")
            draw = ImageDraw.Draw(board)
            font = ImageFont.truetype(FONT, 22)
            small = ImageFont.truetype(FONT, 15)
            draw.text((17, 13), "3.00 秒成片 · 相似外观抽查", fill="#f1f6fa", font=font)
            draw.text((17, 40), "按实际画面差距排序，供人工比较", fill="#b4d4e7", font=small)
            for index, pair in enumerate(show):
                y = 67 + 167*index
                for column, key in enumerate(pair["ids"]):
                    x = 17 + 177*column
                    draw.text((x, y), key, fill="#f1f6fa", font=small)
                    board.paste(tiles_by_id[key], (x, y+18))
                label = "建议复看" if pair["visually_close_risk"] else "相邻抽查"
                draw.text((371, y+38), label, fill="#b4d4e7", font=small)
                draw.text((371, y+65), f"RGB 差距 {pair['mean_rgb_gap']:.1f}", fill="#b4d4e7", font=small)
                draw.text((371, y+92), f"明暗差距 {pair['mean_centered_luma_gap']:.1f}", fill="#b4d4e7", font=small)
            path = output / "closest-passenger-pairs.jpg"
            board.save(path, quality=92, subsampling=0)
            similarity["contact_sheet"] = path.name
    return {"contact_sheets": sheets, "near_identity_review": similarity}


def review(inputs, work, output, allow_partial=False, contact_sheet=False, near_identity=False, workers=3):
    source_sha = sha(ORIGINAL_MASTER)
    frozen = load(ORIGINAL_RECEIPT)
    require(source_sha == frozen["video_sha256"] and frozen["checkpoint"] == H3_MASTER and frozen["remote_completion"],
            "Registered original H3 mother bytes changed.")
    pcm_sha = pcm_fingerprint(ORIGINAL_MASTER)
    registry, roster_sha = read_roster(inputs)
    entries = {}
    for entry in [*pilot_rows(inputs.parent, registry), *grouped_rows(work, allow_partial)]:
        key = entry["key"]
        require(key in registry and key not in entries, f"Unknown or duplicated actual delivery: {key}")
        entries[key] = entry
    normalized, canonical = {}, None
    for entry in entries.values():
        master, audio = entry["master"], entry["audio"]
        require(entry["source_sha"] == source_sha == master["original_input_sha256"]
                and audio["source_decoded_pcm_sha256"] == audio["delivery_decoded_pcm_sha256"] == pcm_sha
                and audio["pcm_identical_to_source"] is True,
                f"Actual delivery does not reference the same H3 mother and original audio: {entry['key']}")
        run = entry["run"]
        if run not in normalized:
            mother = run / "delivery/master.mp4"
            if canonical is None or sha(mother) != canonical["file_sha256"]:
                frames = picture_hashes(mother, master, pcm_sha)
                if canonical is None:
                    canonical = master.copy()
                    canonical["actual_mp4"] = str(mother)
                    master_frames = frames
                else:
                    require(frames == master_frames, f"Runs normalized a different master picture: {run.name}")
            else:
                require(master["file_sha256"] == canonical["file_sha256"]
                        and master["decoded_rgb_frames_sha256"] == canonical["decoded_rgb_frames_sha256"],
                        f"Master receipt does not match audited bytes: {run.name}")
            normalized[run] = master
        else:
            require(normalized[run] == master, f"Conflicting normalized master receipts: {run.name}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda key: verify_clip(entries[key], registry, source_sha, pcm_sha, master_frames),
                                (key for key in registry if key in entries)))
    require(len(records) == len({row["delivery"]["file_sha256"] for row in records})
            == len({row["delivery"]["decoded_rgb_frames_sha256"] for row in records}),
            "Duplicated actual MP4 bytes or decoded RGB sequences across delivered identities.")
    builds = {entry["build"]["build_id"]: entry["build"] for entry in entries.values()}
    missing = [key for key in registry if key not in entries]
    checkpoints = [row["id"] for row in records if row["status"] == "group-checkpoint"]
    output.mkdir(parents=True, exist_ok=True)
    visuals = (visual_review(records, entries, output, contact_sheet, near_identity, workers)
               if contact_sheet or near_identity else {})
    report = {"schema_version": 1, "complete": not missing and not checkpoints, "selected_count": len(registry),
              "completeness_scope": "roster, actual media, original H3 and Hypit lineage",
              "roster_sha256": roster_sha, "verified_distinct_source_count": len(registry),
              "verified_actual_count": len(records), "verified_distinct_decoded_picture_count": len(records),
              "batch_technical_pass_count": sum(row["technical_pass"] is True for row in records),
              "pilot_count_without_same_batch_quality_gate": sum(row["technical_pass"] is None for row in records),
              "missing_ids": missing, "group_checkpoint_ids_pending_batch_final": checkpoints,
              "verified_new_text_to_video_calls_for_variants": 0, "hypit_builds": list(builds.values()),
              "source_master": {"file_sha256": source_sha, "decoded_pcm_sha256": pcm_sha,
                                "actual_original_mp4": str(ORIGINAL_MASTER), "normalized_hypit_master": canonical},
              "actual_video_spec": {"resolution": list(SIZE), "frames": FRAMES, "fps": FPS,
                                    "duration_seconds": FRAMES/FPS,
                                    "original_decoded_pcm": "s16le, 48000 Hz, stereo, 288000 samples per channel"},
              "visual_acceptance": "requires independent review of the actual portraits and full motion",
              **visuals, "rows": records}
    with tempfile.NamedTemporaryFile(dir=output, prefix=".results-", suffix=".json",
                                     mode="w", encoding="utf-8", delete=False) as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    Path(stream.name).replace(output / "results.json")
    print(json.dumps({key: report[key] for key in ("complete", "selected_count", "verified_actual_count",
                                                   "batch_technical_pass_count")}))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=RUNTIME / "person-synthetic")
    cli.add_argument("--work", type=Path, default=RUNTIME / "person-batches")
    cli.add_argument("--output", type=Path, default=RUNTIME / "person-audit")
    cli.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    cli.add_argument("--allow-partial", action="store_true")
    cli.add_argument("--contact-sheet", action="store_true")
    cli.add_argument("--near-identity", action="store_true")
    args = cli.parse_args()
    audit = review(args.inputs.resolve(), args.work.resolve(), args.output.resolve(), args.allow_partial,
                   args.contact_sheet, args.near_identity, args.workers)
    if not audit["complete"] and not args.allow_partial:
        raise SystemExit("Incomplete original H3 / Hypit portrait delivery receipts.")
