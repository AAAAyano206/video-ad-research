#!/usr/bin/env python3
"""Build independently decoded, current-batch clips through Hypit and lock the mother audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HYPIT = ROOT / "hypit-upstream-main" / "hypit"
SAMPLE_RATE = 48_000


def run(*argv: object, cwd: Path | None = None, timeout: int = 240) -> bytes:
    args = [str(arg) for arg in argv]
    process = subprocess.run(args, cwd=cwd, capture_output=True, timeout=timeout, check=False)
    if process.returncode:
        raise RuntimeError(f"{' '.join(args[:4])} failed (exit {process.returncode}): "
                           f"{process.stderr.decode(errors='replace')[-2400:]}\n"
                           f"{process.stdout.decode(errors='replace')[-2400:]}")
    return process.stdout


def save(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def probe(ffprobe: str, path: Path) -> dict:
    return json.loads(run(ffprobe, "-v", "error", "-show_streams", "-of", "json", path))


def layout(records: dict) -> tuple[dict, dict | None]:
    videos = [stream for stream in records["streams"] if stream["codec_type"] == "video"]
    audios = [stream for stream in records["streams"] if stream["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) > 1:
        raise ValueError("Each source must have one moving-video stream and at most one audio stream.")
    return videos[0], audios[0] if audios else None


def source_info(ffprobe: str, path: Path, fps: int, frames: int) -> tuple[int, int]:
    v, _ = layout(probe(ffprobe, path))
    if v.get("disposition", {}).get("attached_pic"):
        raise ValueError(f"{path.name} is an attached picture.")
    source_fps = Fraction(v["avg_frame_rate"])
    if source_fps <= 0:
        raise ValueError(f"{path.name} has no usable video clock.")
    source_dur = Fraction(v["duration"]) if "duration" in v else Fraction(int(v["nb_frames"]), source_fps)
    if source_dur < Fraction(frames, fps) - Fraction(1, 10**6):
        raise ValueError(f"{path.name} is shorter than the requested {frames}/{fps} seconds.")
    return int(v["width"]), int(v["height"])


def write_project(work: Path, ffmpeg: str, ffprobe: str, slots: int) -> None:
    work.mkdir(parents=True)
    (work / "assets").mkdir()
    (work / "logs").mkdir()
    save(work / "package.json", {"name": "fresh-latent-video-delivery", "private": True,
                                 "hypit": {"project": True}})
    save(work / "runtime.json", {
        "format": "hypit.runtime-local@1", "dataRoot": ".hypit-runtime", "credentials": {},
        "endpoints": {
            "media.local": {
                "use": "@hypit/media-local",
                "config": {"ffmpegPath": ffmpeg, "ffprobePath": ffprobe, "defaultConcurrency": slots},
            },
        },
        "bindings": {},
    })


def stage(work: Path, label: str, source: Path) -> None:
    dest = work / "assets" / (label + ".mp4")
    # Keep the Hypit project self-contained and immune to later writes to the input paths.
    dest_tmp = dest.with_suffix(".incoming")
    shutil.copyfile(source, dest_tmp)
    dest_tmp.replace(dest)


def materialize_run(work: Path, label: str, clips: list[str], fps: int, frames: int) -> Path:
    seconds = f"{frames / fps:.12f}"
    lines = [
        '<?svml using="@hypit/markup@1"?>',
        "<svml>",
        '  <import as="asset" from="@hypit/media@1"/>',
        '  <import as="time" from="@hypit/timeline-author@1"/>',
        '  <import as="media" from="@hypit/media-operations@1"/>',
        f'  <time:Clock id="clock" frame-rate="{fps}"/>',
    ]
    for key in clips:
        lines.extend([
            f'  <asset:Video id="asset-{key}" src="./assets/{key}.mp4"/>',
            f'  <media:Normalize id="prepared-{key}" source={{asset-{key}}} clock={{clock}}',
            '    video="primary-moving" audio="none" span-authority="video"/>',
            f'  <media:Transform id="{key}" source={{prepared-{key}.media}}>',
            f'    <media:Trim start="0" end="{seconds}"/>',
            '  </media:Transform>',
        ])
    lines.append("</svml>")
    (work / (label + ".svml")).write_text("\n".join(lines) + "\n")

    root = ET.Element("svrun", version="1")
    ET.SubElement(root, "author", source=f"./{label}.svml")
    for clip in clips:
        ET.SubElement(root, "target", output=f"{clip}.video")
    ET.indent(root, space="  ")
    dest = work / f"{label}.svrun"
    dest.write_text('<?svml using="@hypit/markup/run@1"?>\n'
                    + ET.tostring(root, encoding="unicode") + "\n")
    return dest


def cli(work: Path, name: str, *args: object, timeout: int = 240) -> dict:
    response = json.loads(run(HYPIT, *args, "--json", cwd=work, timeout=timeout))
    save(work / "logs" / (name + ".json"), response)
    return response


def artifacts(work: Path, build_id: str, outputs: list[str]) -> dict[str, Path]:
    archives = list((work / ".hypit" / "results").glob(f"*/{build_id}/result.json"))
    if len(archives) != 1:
        raise RuntimeError(f"Cannot identify a unique archive for {build_id}")
    archive = archives[0].parent.resolve()
    registered = json.loads(archives[0].read_text())["outputs"]
    exported = {}
    for key in outputs:
        record = registered[f"{key}.video"]["value"]
        file = (archive / record["path"]).resolve()
        if (record["kind"] != "build-file" or record["mediaType"] != "video/mp4"
                or not file.is_relative_to(archive) or not file.is_file()
                or file.stat().st_size != record["size"]):
            raise RuntimeError(f"{key}: incomplete or malformed native build artifact from {build_id}")
        exported[key] = file
    return exported


def build(work: Path, label: str, names: list[str], fps: int, frames: int) -> tuple[dict, dict[str, Path]]:
    rv = materialize_run(work, label, names, fps, frames)
    profile = ("--runtime", "runtime.json")
    plan = cli(work, label + "-plan", "plan", rv.name, *profile)
    expected = 3 * len(names)
    if (not plan["ok"] or plan["localRequestCount"] != expected or plan["providerRequestCount"]
            or plan["unresolvedRequestCount"]
            or {request["endpoint"] for request in plan["providers"]} != {"media.local"}):
        raise RuntimeError(f"{label}: expected only {expected} local operations; inspect logs.")
    start = time.monotonic()
    reply = cli(work, label + "-build", "build", rv.name, *profile, "--title", label,
                "--follow", "--max-wait-ms", "480000", timeout=510)["build"]
    wall = time.monotonic() - start
    if reply["result"]["state"] != "complete":
        raise RuntimeError(f"{label} did not complete in Hypit: {reply['result']}")
    identifier = reply["id"]
    run_logs = cli(work, label + "-execution", "logs", identifier, *profile, "--lines", "2000")
    completed = [row for row in run_logs["records"] if row["kind"] == "completed"]
    if run_logs["omittedRecords"] or len(completed) != expected:
        raise RuntimeError(f"{label} completed log does not match the local plan in {identifier}")

    files = artifacts(work, identifier, names)
    print(f"{label}: {len(names)} targets, {expected} local operations, "
          f"{wall:.2f} s, {identifier}", flush=True)
    return {
        "name": label,
        "build_id": identifier,
        "targets": names,
        "local_operations": expected,
        "external_provider_requests": 0,
        "build_wall_s": round(wall, 3),
        "capabilities": sorted({provider["capability"].split("#")[-1] for provider in plan["providers"]}),
    }, files


def pcm(ffmpeg: str, file: Path) -> bytes:
    return run(ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", file, "-map", "0:a:0", "-ar",
               SAMPLE_RATE, "-ac", 2, "-c:a", "pcm_s16le", "-f", "s16le", "-")


def prepare_audio(ffmpeg: str, ffprobe: str, work: Path, source: Path, samples: int) -> tuple[Path, dict]:
    _, audio = layout(probe(ffprobe, source))
    if audio is None:
        raise ValueError("The fresh master source must have an audio stream to reuse.")
    source_pcm = pcm(ffmpeg, source)
    audio_path = work / "continuous-audio.m4a"
    skip_encode = (audio["codec_name"] == "aac" and audio["channels"] == 2
                   and audio.get("start_time") == "0.000000"
                   and len(source_pcm) == samples * 4
                   and abs(float(audio["duration"]) - samples / SAMPLE_RATE) < 1e-6)
    if skip_encode:
        run(ffmpeg, "-nostdin", "-v", "error", "-i", source, "-map", "0:a:0", "-c", "copy", audio_path)
    else:
        # Only this one shared track is encoded, at the exact duration of the picture clock.
        run(ffmpeg, "-nostdin", "-v", "error", "-i", source, "-map", "0:a:0", "-af",
            f"aresample={SAMPLE_RATE}:async=0:first_pts=0,apad=whole_len={samples},"
            f"atrim=end_sample={samples},asetpts=N/SR/TB", "-ac", 2,
            "-c:a", "aac", "-b:a", "192k", audio_path)
    locked = pcm(ffmpeg, audio_path)
    if len(locked) < samples * 4:
        raise RuntimeError(f"Shared AAC cannot cover the authored duration: {len(locked) // 4} vs {samples}")
    if skip_encode and locked != source_pcm:
        raise RuntimeError("Source packet copy changed the decoded mother audio.")
    # AAC decode can contain encoder tail padding. Hash all decoded bytes to detect alteration.
    return audio_path, {
        "source_decoded_pcm_sha256": hashlib.sha256(source_pcm).hexdigest(),
        "delivery_decoded_pcm_sha256": hashlib.sha256(locked).hexdigest(),
        "pcm_identical_to_source": source_pcm == locked,
        "source_samples_per_channel": len(source_pcm) // 4,
        "delivery_decode_samples_per_channel": len(locked) // 4,
        "timeline_samples_per_channel": samples,
        "verification_pcm_sample_rate": SAMPLE_RATE,
        "delivery_aac_sample_rate": int(audio["sample_rate"]) if skip_encode else SAMPLE_RATE,
        "audio_mode": "copy original AAC packets" if skip_encode else "one AAC encode of original master audio",
    }


def picture_frames(ffmpeg: str, file: Path, fps: int, frames: int) -> list[str]:
    report = run(ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", file, "-map", "0:v:0",
                 "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "framehash", "-hash", "sha256", "-").decode()
    rows = [row.split(",") for row in report.splitlines() if row and not row.startswith("#")]
    if (f"#tb 0: 1/{fps}" not in report.splitlines() or len(rows) != frames
            or [int(row[2]) for row in rows] != list(range(frames))):
        raise RuntimeError(f"{file.name} does not decode onto the expected zero-based frame grid.")
    return [row[-1].strip() for row in rows]


def delivery_file(ffmpeg: str, ffprobe: str, native: Path, audio_path: Path, target: Path, width: int,
                  height: int, fps: int, frames: int, audio_record: dict) -> tuple[dict, list[str]]:
    temp = target.with_name(target.stem + ".part.mp4")
    run(ffmpeg, "-nostdin", "-v", "error", "-i", native, "-i", audio_path, "-map", "0:v:0",
        "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", temp)
    video, audio = layout(probe(ffprobe, temp))
    duration = frames / fps
    if (video["codec_name"] != "h264" or audio is None or audio["codec_name"] != "aac"
            or int(video["width"]) != width or int(video["height"]) != height
            or Fraction(video["avg_frame_rate"]) != fps or int(video["nb_frames"]) != frames
            or any(stream["start_time"] != "0.000000" or abs(float(stream["duration"]) - duration) > 1e-5
                   for stream in (video, audio))):
        raise RuntimeError(f"Final media or start clock mismatch in {target.name}.")
    hashes = picture_frames(ffmpeg, temp, fps, frames)
    track = pcm(ffmpeg, temp)
    audio_sha = hashlib.sha256(track).hexdigest()
    if audio_sha != audio_record["delivery_decoded_pcm_sha256"]:
        raise RuntimeError(f"Decoded PCM changed in {target.name}")
    temp.replace(target)
    return {
        "file_sha256": sha(target),
        "hypit_picture_archive_sha256": sha(native),
        "decoded_rgb_frames_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "decoded_pcm_sha256": audio_sha,
        "decoded_frames": len(hashes),
    }, hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--input-pattern", default="variant-{index:03}.mp4")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--chrome", type=Path, help="Optional compatibility flag. This graph uses no browser.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--frames", type=int, default=144)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--media-slots", type=int, default=4)
    args = parser.parse_args()
    if min(args.count, args.frames, args.fps, args.group_size, args.jobs, args.media_slots) < 1:
        parser.error("Counts, media slots and frame rate must be positive.")
    samples = args.frames * SAMPLE_RATE // args.fps
    if args.frames * SAMPLE_RATE % args.fps:
        parser.error("The chosen frame range does not align with the 48 kHz audio clock.")
    ffmpeg, ffprobe = (shutil.which(name) for name in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        parser.error("FFmpeg and ffprobe are required.")
    master, decoded, output, work = (p.expanduser().resolve() for p in
                                     (args.master, args.decoded, args.output, args.work))
    sources = {f"variant-{idx:03}": decoded / args.input_pattern.format(index=idx)
               for idx in range(1, args.count + 1)}
    if len(set(sources.values())) != args.count:
        parser.error("--input-pattern must select a different input for every index.")
    if not all(path.is_file() for path in (master, *sources.values())):
        missing = [str(path) for path in (master, *sources.values()) if not path.is_file()]
        parser.error(f"{len(missing)} input file(s) missing, first {missing[0]}")
    start = time.monotonic()
    dimensions = source_info(ffprobe, master, args.fps, args.frames)
    for key, source in sources.items():
        if source_info(ffprobe, source, args.fps, args.frames) != dimensions:
            raise ValueError(f"{key}: input dimensions differ from the fresh master.")
    write_project(work, ffmpeg, ffprobe, args.media_slots)
    output.mkdir(parents=True)
    (output / "variants").mkdir()
    for label, source in {"master": master, **sources}.items():
        stage(work, label, source)
    version = cli(work, "hypit-version", "version")["version"]
    master_receipt, master_files = build(work, "mother", ["master"], args.fps, args.frames)
    audio, audio_record = prepare_audio(ffmpeg, ffprobe, work, work / "assets" / "master.mp4", samples)
    common = (dimensions[0], dimensions[1], args.fps, args.frames, audio_record)
    mother_record, master_frame_hash = delivery_file(ffmpeg, ffprobe, master_files["master"], audio,
                                                     output / "master.mp4", *common)
    mother_record.update(source_sha256=sha(work / "assets" / "master.mp4"),
                         hypit_build_id=master_receipt["build_id"], file="master.mp4")
    groups = list(sources)
    groups = [groups[i:i + args.group_size] for i in range(0, len(groups), args.group_size)]

    def process(index_targets: tuple[int, list[str]]) -> tuple[dict, list[dict]]:
        index, targets = index_targets
        build_info, native_files = build(work, f"group-{index:03}", targets, args.fps, args.frames)
        records = []
        for identity, native in native_files.items():
            location = f"variants/{identity}.mp4"
            item, hashes = delivery_file(ffmpeg, ffprobe, native, audio, output / location, *common)
            item.update(id=identity, file=location, source_sha256=sha(work / "assets" / (identity + ".mp4")),
                        hypit_build_id=build_info["build_id"],
                        changed_frames_vs_master=sum(a != b for a, b in zip(hashes, master_frame_hash, strict=True)))
            records.append(item)
        return build_info, records

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        grouped = list(pool.map(process, enumerate(groups, 1)))
    builds = [master_receipt, *(receipt for receipt, _ in grouped)]
    results = [item for _, records in grouped for item in records]
    unique = len({item["decoded_rgb_frames_sha256"] for item in results})
    input_unique = len({item["source_sha256"] for item in results})
    summary = {
        "status": "complete" if unique == input_unique == len(sources) else "duplicate_pictures_or_inputs",
        "hypit_version": version,
        "format": "Hypit local source normalization and authored trim, then stream-copy one continuous audio track",
        "master": mother_record,
        "variant_count": len(results),
        "unique_variant_input_sha256s": input_unique,
        "unique_decoded_variant_picture_sha256s": unique,
        "video": {"frames": args.frames, "fps": args.fps, "duration_s": args.frames / args.fps,
                  "width": dimensions[0], "height": dimensions[1]},
        "audio": audio_record,
        "hypit_builds": builds,
        "hypit_local_operations": sum(receipt["local_operations"] for receipt in builds),
        "hypit_external_provider_requests": 0,
        "local_wall_s": round(time.monotonic() - start, 3),
        "variants": results,
    }
    save(output / "delivery.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"variants", "hypit_builds"}},
                     ensure_ascii=False, indent=2), flush=True)
    if summary["status"] != "complete":
        raise RuntimeError("Delivery completed but the receipt found duplicate picture or source digests.")


if __name__ == "__main__":
    main()
