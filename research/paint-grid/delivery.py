#!/usr/bin/env python3
"""Deliver a frozen paint grid with native Hypit and the original master audio."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path


RESEARCH = Path(__file__).resolve().parents[1]
NATIVE_SCRIPT = RESEARCH / "fresh100" / "delivery.py"
PROFILE = RESEARCH / "paint-retake" / "present-ffmpeg.py"
WIDTH, HEIGHT, FPS, FRAMES, CRF = 576, 384, 24, 144, 8
TIMELINE = {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": FRAMES, "duration_s": FRAMES / FPS}
ORDER_IDS = [f"variant-{index:03}" for index in range(1, 101)]
ROUTED_CRFS = "use each automatically selected and verified native Hypit encoding profile"
NATIVE_MODULE = importlib.util.spec_from_file_location("fresh100_hypit_delivery", NATIVE_SCRIPT)
native = importlib.util.module_from_spec(NATIVE_MODULE)
NATIVE_MODULE.loader.exec_module(native)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file() or native.sha(path) != expected:
        raise ValueError(f"File does not match its receipt: {path}")


def read_inputs(master: Path, order_path: Path, decoded: Path, receipt_path: Path,
                selected: list[str], crf: int | None = None) -> tuple[dict, dict[str, Path]]:
    ledger_bytes, provenance_bytes = order_path.read_bytes(), receipt_path.read_bytes()
    ledger, provenance = json.loads(ledger_bytes), json.loads(provenance_bytes)
    orders = ledger["orders"]
    if [row["id"] for row in orders] != ORDER_IDS:
        raise ValueError("The original order ledger must contain all 100 ordered variant IDs.")
    selected_ids = set(selected)
    if not selected_ids or len(selected) != len(selected_ids) or not selected_ids <= set(ORDER_IDS):
        raise ValueError("Select each requested variant once by its original variant-NNN ID.")
    source_master_sha = ledger["master_sha256"]
    require_hash(master, source_master_sha)
    text_calls = provenance["text_to_video_calls"]
    if provenance["master_sha256"] != source_master_sha or type(text_calls) is not int or text_calls != 0:
        raise ValueError("The upstream receipt must use the exact frozen master and zero text-to-video calls.")
    if any(provenance.get(key, False) for key in ("comparison_as_donor", "previous_batch_as_donor")):
        raise ValueError("Direct comparisons and prior variants may not replace a newly edited source.")
    routing = provenance.get("hypit_profile_policy")
    if routing is not None and (routing != ROUTED_CRFS or crf is not None):
        raise ValueError("Assembled orders use their verified candidate profiles without a CRF override.")
    master_crf = CRF if crf is None else crf
    upstream_rows = provenance["orders"]
    provided = {row["id"]: row for row in upstream_rows}
    if len(provided) != len(upstream_rows) or not set(provided) <= set(ORDER_IDS):
        raise ValueError("The upstream receipt has unknown or duplicate order IDs.")

    records = []
    sources = {}
    profiles = {}
    for spec in orders:
        key = spec["id"]
        if key not in selected_ids:
            continue
        item = provided.get(key)
        if item is None:
            raise ValueError(f"{key}: no upstream source receipt.")
        recorded_spec = item.get("order", {name: item[name] for name in spec if name in item})
        if any(spec.get(name) != value for name, value in recorded_spec.items()):
            raise ValueError(f"{key}: upstream source order does not match the registered specification.")
        source = decoded / f"{key}.mp4"
        require_hash(source, item["source_sha256"])
        profile = master_crf
        if routing:
            candidate = item["routing_selection"]
            profile = candidate["candidate_video_crf"]
            if (type(profile) is not int or not 0 <= profile <= 51
                    or candidate["candidate_source_sha256"] != item["source_sha256"]
                    or candidate["native_hypit_build_evidence"]["encoder_crf"] != profile):
                raise ValueError(f"{key}: routed encoding profile is not bound to the chosen source.")
        records.append({"order": spec, "upstream_source": item})
        sources[key] = source
        profiles[key] = profile
    hashes = {record["upstream_source"]["source_sha256"] for record in records}
    if len(hashes) != len(records) or source_master_sha in hashes:
        raise ValueError("Each variant requires its own edited picture file.")
    return {
        "original_master_sha256": source_master_sha,
        "orders_sha256": hashlib.sha256(ledger_bytes).hexdigest(),
        "upstream_receipts_sha256": hashlib.sha256(provenance_bytes).hexdigest(),
        "records": records,
        "text_to_video_calls": text_calls,
        "video": TIMELINE,
        "profile_crf": master_crf,
        "variant_profile_crf": profiles,
        "implementation_sha256": [native.sha(path) for path in (Path(__file__), NATIVE_SCRIPT, PROFILE)],
    }, sources


def video_clock(ffprobe: str, path: Path, *, master: bool = False) -> None:
    streams = native.probe(ffprobe, path)["streams"]
    video, audio = native.layout({"streams": streams})
    if ((video["width"], video["height"]) != (WIDTH, HEIGHT)
            or video.get("disposition", {}).get("attached_pic")
            or Fraction(video["avg_frame_rate"]) != FPS or int(video["nb_frames"]) != FRAMES
            or Fraction(video["start_time"]) != 0 or Fraction(video["duration"]) != Fraction(FRAMES, FPS)
            or (audio is not None) != master or len(streams) != (2 if master else 1)):
        raise ValueError(f"Expected {WIDTH}×{HEIGHT}, {FPS}fps, {FRAMES} frames on the authored clock: {path}")


def encoder(work: Path, backend: str, crf: int) -> tuple[Path, Path]:
    executable = work / "ffmpeg"
    log = work / "video-profile.jsonl"
    wrapper = (PROFILE.read_text().replace("__REAL_FFMPEG__", repr(str(Path(backend).resolve())))
               .replace("__LOG_FILE__", repr(str(log))).replace("__CRF__", str(crf)))
    executable.write_text(f"#!{sys.executable}\n{wrapper}")
    executable.chmod(0o700)
    return executable, log


def verified_output(folder: Path, row: dict) -> Path:
    path = folder / row["file"]
    if not path.resolve().is_relative_to(folder):
        raise ValueError(f"Delivery file escapes its output directory: {path}")
    require_hash(path, row["file_sha256"])
    return path


def group_build(work: Path, name: str, sources: dict[str, Path], expected: dict[str, str],
                ffmpeg: str, ffprobe: str, slots: int, crf: int, sound: tuple[Path, dict] | None,
                master_frames: list[str] | None) -> dict:
    checkpoint = work / f"{name}.json"
    if checkpoint.is_file():
        result = read(checkpoint)
        folder = work / result["run"]
        if (folder.parent != work or not folder.name.startswith(name + "-")
                or {row["id"]: row["original_input_sha256"] for row in result["outputs"]} != expected
                or any(row["delivery_crf"] != crf for row in result["outputs"])):
            raise ValueError(f"{name}: checkpoint does not match the requested inputs.")
        for row in result["outputs"]:
            verified_output(folder, row)
        if sound is None:
            require_hash(folder / "continuous-audio.m4a", result["audio_file_sha256"])
        print(f"{name}: verified existing checkpoint", flush=True)
        return result

    folder = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=work))
    wrapper, profile_log = encoder(folder, ffmpeg, crf)
    project = folder / "hypit"
    native.write_project(project, str(wrapper), ffprobe, slots)
    result = {"run": folder.name}
    if sound is None:
        original = folder / "original.mp4"
        shutil.copyfile(sources["master"], original)
        require_hash(original, expected["master"])
        audio, audio_record = native.prepare_audio(ffmpeg, ffprobe, folder, original, FRAMES * native.SAMPLE_RATE // FPS)
        if not audio_record["pcm_identical_to_source"] or audio_record["audio_mode"] != "copy original AAC packets":
            raise ValueError("The master audio cannot be reused with bit-identical decoded PCM and original AAC.")
        result.update(audio=audio_record, audio_file_sha256=native.sha(audio),
                      hypit_version=native.cli(project, "hypit-version", "version")["version"])
        sized = folder / "sized-master.mp4"
        native.run(ffmpeg, "-nostdin", "-v", "error", "-i", original, "-map", "0:v:0", "-map", "0:a:0",
                   "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos", "-c:v", "libx264", "-crf", 10,
                   "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", sized)
        if hashlib.sha256(native.pcm(ffmpeg, sized)).hexdigest() != audio_record["source_decoded_pcm_sha256"]:
            raise ValueError("Resizing the master picture changed the original sound.")
        sources = {"master": sized}
    else:
        audio, audio_record = sound

    staged_hashes = {}
    for key, path in sources.items():
        native.stage(project, key, path)
        staged = project / "assets" / f"{key}.mp4"
        video_clock(ffprobe, staged, master=key == "master")
        staged_hashes[key] = native.sha(staged)
        if key != "master" and staged_hashes[key] != expected[key]:
            raise ValueError(f"{key}: Hypit did not stage the exact edited input.")
    build, artifacts = native.build(project, name, list(sources), FPS, FRAMES)
    encoded = [json.loads(line) for line in profile_log.read_text().splitlines()]
    if (sum(event["operation"] == "transform" for event in encoded) != len(sources)
            or any(event["crf"] != crf for event in encoded)):
        raise ValueError(f"{name}: the local high-quality encoding profile was not applied.")
    result.update(build=build, outputs=[], encoder_events=encoded)
    for key, picture in artifacts.items():
        filename = f"{key}.mp4"
        row, hashes = native.delivery_file(ffmpeg, ffprobe, picture, audio, folder / filename,
                                           WIDTH, HEIGHT, FPS, FRAMES, audio_record)
        row.update(id=key, file=filename, source_sha256=staged_hashes[key],
                   original_input_sha256=expected[key], hypit_build_id=build["build_id"], delivery_crf=crf)
        if master_frames is None:
            result["master_frame_hashes"] = hashes
        else:
            row["changed_frames_vs_master"] = sum(a != b for a, b in zip(master_frames, hashes, strict=True))
            if not row["changed_frames_vs_master"]:
                raise ValueError(f"{key}: the delivered picture is identical to the resized master.")
        result["outputs"].append(row)
    native.save(checkpoint, result)
    return result


def publish(work: Path, output: Path, manifest: dict, fingerprint: str, mother: dict, groups: list[dict]) -> None:
    specs = {record["order"]["id"]: record for record in manifest["records"]}
    variants = []
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-staging-", dir=output.parent) as temp:
        stage = Path(temp) / "delivery"
        (stage / "variants").mkdir(parents=True)
        for run in [mother, *groups]:
            for saved in run["outputs"]:
                row = saved.copy()
                key = row["id"]
                source = verified_output(work / run["run"], row)
                if key == "master":
                    master = row
                else:
                    row["file"] = f"variants/{key}.mp4"
                    row.update(specs[key])
                    variants.append(row)
                shutil.copyfile(source, stage / row["file"])
                verified_output(stage, row)
        count = len(variants)
        unique = len({row["decoded_rgb_frames_sha256"] for row in variants})
        unique_sources = len({row["source_sha256"] for row in variants})
        ordered = {row["id"]: row for row in variants}
        if (unique != count or unique_sources != count or set(ordered) != set(specs) or len(ordered) != count
                or {key: row["delivery_crf"] for key, row in ordered.items()} != manifest["variant_profile_crf"]):
            raise ValueError("Final delivery contains duplicates or does not match the requested order.")
        variants = [ordered[key] for key in specs]
        builds = [run["build"] for run in [mother, *groups]]
        if sum(build["local_operations"] for build in builds) != 3 * (count + 1):
            raise ValueError("Hypit operation counts do not match the authored picture slots.")
        receipt = {
            "status": "complete", "scope": "original 100-order grid" if count == 100 else "selected orders only",
            "format": "Hypit local normalization and source-bound picture trim, followed by original AAC packet copy",
            "input_fingerprint": fingerprint, "hypit_version": mother["hypit_version"],
            "master": master, "original_master_sha256": manifest["original_master_sha256"],
            "orders_sha256": manifest["orders_sha256"], "upstream_receipts_sha256": manifest["upstream_receipts_sha256"],
            "variant_count": count, "registered_order_count": len(ORDER_IDS),
            "unique_variant_input_sha256s": unique_sources, "unique_decoded_variant_picture_sha256s": unique,
            "video": TIMELINE, "audio": mother["audio"], "text_to_video_calls": 0,
            "hypit_builds": builds, "hypit_local_operations": 3 * (count + 1),
            "hypit_external_provider_requests": 0, "variants": variants,
            "provider_video_profile": {
                "codec": "libx264", "crf": manifest["profile_crf"] if all(
                    row["delivery_crf"] == manifest["profile_crf"] for row in variants) else None,
                "master_crf": manifest["profile_crf"],
                "variant_counts_by_crf": {str(crf): sum(row["delivery_crf"] == crf for row in variants)
                                          for crf in sorted(set(manifest["variant_profile_crf"].values()))},
                "applied_calls": sum(len(run["encoder_events"]) for run in [mother, *groups]),
            },
        }
        native.save(stage / "delivery.json", receipt)
        if output.exists():
            raise FileExistsError(f"The delivery output already exists: {output}")
        stage.rename(output)


def reuse_output(output: Path, fingerprint: str, selected: list[str]) -> None:
    existing = read(output / "delivery.json")
    rows = existing["variants"]
    names = {f"variants/{key}.mp4" for key in selected}
    if (existing.get("input_fingerprint") != fingerprint or existing["status"] != "complete"
            or [row["id"] for row in rows] != selected or {row["file"] for row in rows} != names
            or {path.relative_to(output).as_posix() for path in (output / "variants").glob("*.mp4")} != names):
        raise ValueError(f"Existing output belongs to a different delivery; choose a fresh path: {output}")
    for row in [existing["master"], *rows]:
        verified_output(output, row)
    print(f"Verified existing delivery of {len(rows)} variants at {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh delivery directory, published atomically.")
    parser.add_argument("--select", help="Comma-separated original variant-NNN IDs. Default: all 100.")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--media-slots", type=int, default=4)
    parser.add_argument("--crf", type=int,
                        help="Hypit libx264 quality factor, default 8. Assembled inputs use their measured profiles.")
    args = parser.parse_args()
    if min(args.jobs, args.group_size, args.media_slots) < 1:
        parser.error("Jobs, group size and media slots must be positive.")
    if args.crf is not None and not 0 <= args.crf <= 51:
        parser.error("The libx264 CRF must be between 0 and 51.")
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        parser.error("FFmpeg and ffprobe are required.")
    master, orders, decoded, provenance, output = (path.expanduser().resolve() for path in
                                                   (args.master, args.orders, args.decoded, args.provenance, args.output))
    if any(source.is_relative_to(output) for source in (master, orders, decoded, provenance)):
        parser.error("The delivery directory may not contain any of its upstream inputs.")
    selected = [key.strip() for key in args.select.split(",")] if args.select is not None else ORDER_IDS
    manifest, sources = read_inputs(master, orders, decoded, provenance, selected, args.crf)
    manifest["group_size"] = args.group_size
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if output.exists():
        reuse_output(output, fingerprint, list(sources))
        return

    work = output.with_name(f".{output.name}.hypit-work")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            reuse_output(output, fingerprint, list(sources))
            return
        identity = work / "manifest.json"
        if identity.exists() and read(identity) != manifest:
            raise ValueError(f"Work directory contains a different delivery; choose a fresh path: {work}")
        native.save(identity, manifest)
        mother = group_build(work, "mother", {"master": master}, {"master": manifest["original_master_sha256"]},
                             ffmpeg, ffprobe, args.media_slots, manifest["profile_crf"], None, None)
        audio = (work / mother["run"] / "continuous-audio.m4a", mother["audio"])
        expected = {row["order"]["id"]: row["upstream_source"]["source_sha256"] for row in manifest["records"]}
        targets_by_profile = {}
        for key, profile in manifest["variant_profile_crf"].items():
            targets_by_profile.setdefault(profile, []).append(key)
        groups = [(profile, keys[i:i + args.group_size]) for profile, keys in targets_by_profile.items()
                  for i in range(0, len(keys), args.group_size)]

        def deliver_group(task: tuple[int, tuple[int, list[str]]]) -> dict:
            index, (profile, group) = task
            return group_build(work, f"group-{index:03}", {key: sources[key] for key in group},
                               {key: expected[key] for key in group}, ffmpeg, ffprobe, args.media_slots,
                               profile, audio, mother["master_frame_hashes"])

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            completed = list(pool.map(deliver_group, enumerate(groups, 1)))
        publish(work, output, manifest, fingerprint, mother, completed)
        print(f"Verified delivery of {len(sources)} variants at {output}", flush=True)


if __name__ == "__main__":
    main()
