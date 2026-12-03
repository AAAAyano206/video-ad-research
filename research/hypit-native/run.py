#!/usr/bin/env python3
"""Native local Hypit range/forwarding experiment. Requires Pillow and NumPy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HYPIT = ROOT / "hypit-upstream-main/hypit"
WIDTH, HEIGHT, FPS = 768, 432, 24
RANGES = {"head.video": (0, 132), "patch.video": (132, 300), "tail.video": (300, 432)}
LOCAL = {"html.local", "media.local"}
SOURCES = {"A": "variant-007", "B": "variant-014"}
COLORS = {"A": "#43C5CC", "B": "#F47564"}


def cmd(*args: object, cwd: Path | None = None) -> bytes:
    result = subprocess.run([os.fspath(a) if isinstance(a, Path) else str(a) for a in args],
                            cwd=cwd, capture_output=True, timeout=280, check=False)
    if result.returncode:
        raise RuntimeError(f"{args[0]} {args[1:4]}\n{result.stderr.decode(errors='replace')}\n"
                           f"{result.stdout.decode(errors='replace')}")
    return result.stdout


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path: Path) -> str:
    with path.open("rb") as opened:
        return hashlib.file_digest(opened, "sha256").hexdigest()


def font(size: int, bold: bool = False):
    for path in (
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
             "/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def project(path: Path, input_dir: Path, chrome: Path, ffmpeg: str, ffprobe: str) -> dict:
    path.mkdir(parents=True)
    assets = path / "assets"
    assets.mkdir()
    input_paths = {"master": input_dir / "master.mp4"}
    input_paths.update({key: input_dir / "variants" / (name + ".mp4")
                        for key, name in SOURCES.items()})
    for key, source in input_paths.items():
        shutil.copyfile(source, assets / f"{key}.mp4")
    source = (HERE / "ad.svml").read_text()
    for index, label in SOURCES.items():
        (path / f"{index}.svml").write_text(source.replace("HERO", index))
        card = Image.new("RGBA", (540, 144))
        draw = ImageDraw.Draw(card)
        draw.rounded_rectangle((0, 0, 537, 141), 19, fill=(8, 20, 31, 225))
        draw.rounded_rectangle((15, 19, 22, 124), 3, fill=COLORS[index])
        draw.text((40, 22), "COASTAL DRIVE", font=font(25, True), fill="#D1E4EE")
        draw.text((39, 57), f"LATENT STUDY / {label[-3:]}", font=font(36, True), fill="#FFFFFF")
        card.save(assets / f"{index}.png")

    seconds = np.arange(48000, dtype=np.float64) / 48000.0
    # Calibration cue added downstream to the preserved original bed.
    sound = 0.22 * np.sin(2 * np.pi * 1170 * seconds)
    stereo = np.tile((sound * 32767).astype("<i2")[:, None], (1, 2))
    with wave.open(str(assets / "cue.wav"), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(stereo.tobytes())
    shutil.copyfile(HERE / "look.svs", path / "look.svs")
    save(path / "package.json", {"name": "latent-shot-range-reuse", "private": True,
                                 "hypit": {"project": True}})
    save(path / "runtime.json", {
        "format": "hypit.runtime-local@1", "dataRoot": ".hypit-runtime", "credentials": {},
        "endpoints": {
            "media.local": {"use": "@hypit/media-local",
                            "config": {"ffmpegPath": ffmpeg, "ffprobePath": ffprobe,
                                       "defaultConcurrency": 2}},
            "html.local": {"use": "@hypit/provider-html-local",
                           "config": {"ffmpegPath": ffmpeg, "ffprobePath": ffprobe,
                                      "chromePath": str(chrome), "workers": 3,
                                      "defaultConcurrency": 2, "browserCapacity": 6}},
        },
        "bindings": {},
    })
    return {key: {"file": str(file.relative_to(input_dir)), "sha256": sha(file)}
            for key, file in input_paths.items()}


def cli(path: Path, label: str, *args: object) -> dict:
    output = json.loads(cmd(HYPIT, *args, "--json", cwd=path))
    save(path / f"{label}.json", output)
    return output


def make_run(path: Path, label: str, source: str, targets: list[str], previous: str | None,
             retained: list[str]) -> Path:
    run = ET.Element("svrun", version="1")
    ET.SubElement(run, "author", source=f"./{source}.svml")
    for item in targets:
        ET.SubElement(run, "target", output=item)
    for index, output in enumerate(retained):
        candidate = f"reuse-{index}"
        assert previous is not None
        ET.SubElement(run, "build-record", id=candidate, build=previous, output=output)
        ET.SubElement(run, "satisfy", output=output, candidate=candidate)
    ET.indent(run, space="  ")
    run_path = path / f"{label}.svrun"
    run_path.write_text('<?svml using="@hypit/markup/run@1"?>\n' +
                        ET.tostring(run, encoding="unicode") + "\n")
    return run_path


def runtime_facts(path: Path, label: str, receipt: dict) -> dict:
    captures = {}
    for row in receipt["records"]:
        if row["kind"] != "diagnostic" or row["endpoint"] != "html.local":
            continue
        message = row["message"]
        name = unquote(row["command"]).rsplit("::component::", 1)[-1].split(":")[0]
        capture = re.match(r"Capture (\d+) frames;", message)
        source = re.match(r"Capture source working set: (\d+) unique frames demanded; decoded (\d+) frames;", message)
        if capture:
            captures.setdefault(name, {})["rasterized_frames"] = int(capture[1])
        if source:
            captures.setdefault(name, {}).update(source_unique_frames=int(source[1]),
                                                  source_decodes=int(source[2]))
    archives = list((path / ".hypit" / "results").glob(f"*/{receipt['build']}/result.json"))
    assert len(archives) == 1, label
    archived = json.loads(archives[0].read_text())["outputs"]
    forwards = {name: {"build": out["value"]["build"], "output": out["value"]["output"]}
                for name, out in archived.items() if out["value"]["kind"] == "build-output"}
    return {"renderer_log": captures, "artifact_forwarding": forwards}


def build(path: Path, label: str, source: str, targets: list[str], *, previous: str | None = None,
          retained: list[str] | None = None) -> tuple[dict, dict[str, Path]]:
    retained = retained or []
    run = make_run(path, label, source, targets, previous, retained)
    runtime = ("--runtime", "runtime.json")
    plan = cli(path, label + "-plan", "plan", run.name, *runtime)
    if not plan["ok"] or plan["providerRequestCount"] or plan["unresolvedRequestCount"]:
        raise RuntimeError(f"{label} resolved to an external or unresolved request: {plan}")
    if not {op["endpoint"] for op in plan["providers"]} <= LOCAL:
        raise RuntimeError(f"{label} includes a non-local endpoint.")
    print(label, "planned", plan["localRequestCount"], flush=True)
    start = time.monotonic()
    b = cli(path, label + "-build", "build", run.name, *runtime, "--title", label, "--follow",
            "--max-wait-ms", "240000")["build"]
    wall = time.monotonic() - start
    if b["result"]["state"] != "complete":
        raise RuntimeError(f"{label} did not complete: {b}")
    receipt = cli(path, label + "-log", "logs", b["id"], *runtime, "--lines", "1000")
    jobs = [r for r in receipt["records"] if r["kind"] == "completed"]
    assert len(jobs) == plan["localRequestCount"] and not receipt["omittedRecords"]
    files = {}
    for target in targets:
        file_name = path / f"{label}-{target}.mp4"
        cli(path, f"{label}-{target}-export", "get", b["id"], "--output", target, "--to", file_name)
        files[target] = file_name
    print(label, "complete", round(wall, 3), b["id"], flush=True)
    return {
        "build_id": b["id"], "local_operations": len(jobs),
        "provider_requests": plan["providerRequestCount"], "unresolved_requests": 0,
        "capabilities": sorted(row["capability"].split("#")[-1] for row in plan["providers"]),
        "retained_outputs": retained, "retained_from_build": previous,
        "build_wall_s": round(wall, 3),
        "published_sha256": {target: sha(file_name) for target, file_name in files.items()},
        **runtime_facts(path, label, receipt),
    }, files


def decode(ffmpeg: str, file: Path, *, audio: bool = False):
    if audio:
        raw = cmd(ffmpeg, "-v", "error", "-xerror", "-i", file, "-map", "0:a:0", "-ac", 2,
                  "-ar", 48000, "-c:a", "pcm_s16le", "-f", "s16le", "-")
        return np.frombuffer(raw, "<i2").reshape(-1, 2)
    raw = cmd(ffmpeg, "-v", "error", "-xerror", "-i", file, "-map", "0:v:0", "-f", "rawvideo",
              "-pix_fmt", "rgb24", "-")
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def package_ranges(ffmpeg: str, ffprobe: str, path: Path,
                   ranges: dict[str, Path], sound: Path) -> tuple[Path, dict]:
    started = time.monotonic()
    manifest = ["ffconcat version 1.0"]
    for target, (lo, hi) in RANGES.items():
        name = target.replace(".video", "-picture.mp4")
        # Removing the range AAC before concat prevents its priming delay from
        # becoming the first presentation timestamp of the assembled picture.
        cmd(ffmpeg, "-nostdin", "-v", "error", "-i", ranges[target], "-map", "0:v:0", "-c", "copy", path / name)
        manifest.extend([f"file '{name}'", f"duration {(hi - lo) / FPS:.6f}"])
    concat = path / "video-only.ffconcat"
    concat.write_text("\n".join(manifest) + "\n")
    assembled = path / "B-remux.mp4"
    cmd(ffmpeg, "-nostdin", "-v", "error", "-f", "concat", "-safe", "1", "-i", concat,
        "-i", sound, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", assembled)
    elapsed = time.monotonic() - started
    details = json.loads(cmd(ffprobe, "-v", "error", "-show_streams", "-of", "json", assembled))
    video, audio = details["streams"]
    assert video["codec_type"] == "video" and audio["codec_type"] == "audio"
    assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
    assert set((video["start_time"], audio["start_time"])) == {"0.000000"}
    assert set((video["duration"], audio["duration"])) == {"18.000000"}
    assert (video["width"], video["height"], video["avg_frame_rate"], video["nb_frames"]) == (768, 432, "24/1", "432")
    clock = json.loads(cmd(ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "frame=best_effort_timestamp_time", "-of", "json", assembled))
    timestamps = [float(frame["best_effort_timestamp_time"]) for frame in clock["frames"]]
    assert len(timestamps) == 432 and np.max(np.abs(np.array(timestamps) - np.arange(432) / 24)) < 1e-6
    return assembled, {"method": "stream copy picture subranges and a single continuous Hypit mix",
                       "encoded_video_frames": 432, "timeline_start_s": [0, 0], "duration_s": 18,
                       "stream_copy_wall_s": round(elapsed, 3), "mp4_sha256": sha(assembled)}


def frame_distances(left, right):
    assert left.shape == right.shape
    return np.array([np.abs(a.astype(np.int16) - b).mean() for a, b in
                     zip(left, right, strict=True)])


def sample_image(frames, index: int):
    return Image.fromarray(frames[index]).resize((296, 166), Image.Resampling.LANCZOS)


def make_plate(path: Path, a, b, c) -> None:
    sheet = Image.new("RGB", (1268, 677), "#eff4f5")
    draw = ImageDraw.Draw(sheet)
    draw.text((22, 12), "A latent shot rebuilt inside a declared frame range", font=font(32, True),
              fill="#102235")
    draw.text((22, 55), "Same-time Hypit outputs at each stage. Full and range render use variant 014.",
              font=font(18), fill="#335260")
    frames = [129, 141, 211, 295]
    labels = ["5.375 s / outside", "5.875 s / dissolve", "8.792 s / car", "12.292 s / dissolve"]
    for i, (frame, label) in enumerate(zip(frames, labels, strict=True)):
        x = 24 + 307 * i
        draw.text((x, 90), label, font=font(18, True), fill="#102235")
        for y, stack, row_label in ((118, a, "A  |  007 full"), (298, b, "B  |  014 full"),
                                    (478, c, "B  |  014 with reused ends")):
            sheet.paste(sample_image(stack, frame), (x, y))
            draw.rounded_rectangle((x + 7, y + 9, x + 186, y + 33), 5, fill="#152B3B")
            draw.text((x + 13, y + 13), row_label, font=font(13, True), fill="#FFFFFF")
    sheet.save(path, quality=91, optimize=True)


def measure_cue(mixed, bed):
    window = 2000
    # Project onto the known cue frequency. This measures the authored envelope in
    # the delivered audio while rejecting most unrelated broadband codec residue.
    reference = np.exp(-2j * np.pi * 1170 * np.arange(window) / 48000)
    delta = mixed.astype(np.float32) - bed
    return np.abs(delta.reshape(-1, window, 2).mean(axis=2) @ reference) * (2 / window)


def make_timeline(path: Path, changed, cue) -> None:
    width, height = 1268, 555
    sheet = Image.new("RGB", (width, height), "#F2F6F6")
    draw = ImageDraw.Draw(sheet)
    left, right = 180, width - 45
    stroke = "#244958"
    time_x = lambda n: left + (right - left) * n / 432
    draw.text((25, 14), "Hypit timeline, browser capture and audio mix", font=font(30, True), fill="#112C3F")
    draw.text((25, 57), "Change 007 to 014 inside the same template, with no new video-model request", font=font(18), fill=stroke)
    for frame in range(0, 433, 48):
        x = time_x(frame)
        draw.line((x, 110, x, 518), fill="#CDDADA", width=1)
        draw.text((x, 104), f"{frame / 24:g} s", font=font(15), fill=stroke, anchor="mb")

    for y, name, windows in [
        (122, "Range build", [(0, 132, "#C9E0DC", "reuse 132 f"), (132, 300, "#57BCC2", "build 168 f"), (300, 432, "#C9E0DC", "reuse 132 f")]),
        (173, "Composition", [(132, 144, "#F47564", ""), (144, 288, "#AADDDD", "variant car"), (288, 300, "#F47564", "")]),
        (224, "Graphic", [(138, 180, "#567CA0", "badge")]),
        (275, "Audio", [(0, 432, "#CADBEB", "original bed throughout"), (138, 162, "#F49B67", "")]),
    ]:
        draw.text((25, y + 4), name, font=font(17, True), fill=stroke)
        for lo, hi, color, text in windows:
            draw.rectangle((time_x(lo), y, time_x(hi), y + 33), fill=color)
            if text:
                draw.text(((time_x(lo) + time_x(hi)) / 2, y + 16), text, font=font(14, True),
                          fill="#FFFFFF" if text == "badge" else "#152D38", anchor="mm")
    for baseline, name, series, color in [(403, "RGB change", changed, "#19777E"),
                                           (511, "Cue at 1170 Hz", cue, "#CF6655")]:
        draw.text((25, baseline - 55), name, font=font(17, True), fill=stroke)
        peak = float(series.max())
        units = "/255" if series is changed else "samples"
        draw.text((25, baseline - 30), f"peak {peak:.1f} {units}", font=font(14), fill=stroke)
        draw.line([(time_x(i), baseline - 71 * float(value) / peak)
                   for i, value in enumerate(series)], fill=color, width=3)
        draw.line((left, baseline, right, baseline), fill="#9CAFB2", width=1)
    draw.text((left, 526), "Orange ends show the two dissolve handles. Cue envelope measured from the decoded tracks.",
              font=font(15), fill=stroke)
    sheet.save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True, help="New empty location outside the repo")
    ap.add_argument("--materials", type=Path, default=ROOT / "automotive-ad-latent-demo")
    ap.add_argument("--chrome", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, default=HERE / "evidence")
    args = ap.parse_args()
    ffmpeg, ffprobe = (shutil.which(name) for name in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe or not args.chrome.is_file():
        raise SystemExit("FFmpeg, ffprobe and a local Chrome/Chromium are required.")
    path = args.work.resolve()
    inputs = project(path, args.materials.resolve(), args.chrome.resolve(), ffmpeg, ffprobe)
    version = cli(path, "version", "version")["version"]
    base, a_files = build(path, "A", "A", ["full-export.video", "head.video", "tail.video"])
    full, b_files = build(path, "B-full", "B", ["full-export.video"],
                          previous=base["build_id"], retained=["master.media", "cue.media"])
    patch, patch_files = build(path, "B-range", "B", list(RANGES), previous=base["build_id"],
                               retained=["master.media", "cue.media", "head.video", "tail.video"])
    for edge in ("head.video", "tail.video"):
        assert patch["published_sha256"][edge] == base["published_sha256"][edge]
        assert patch["artifact_forwarding"][edge] == {"build": base["build_id"], "output": edge}
    full_frames = full["renderer_log"]["full-export"]["rasterized_frames"]
    fresh_frames = patch["renderer_log"]["patch"]["rasterized_frames"]
    assert full_frames == 432 and fresh_frames == 168 and set(patch["renderer_log"]) == {"patch"}

    a = decode(ffmpeg, a_files["full-export.video"])
    b = decode(ffmpeg, b_files["full-export.video"])
    parts = []
    for target, (lo, hi) in RANGES.items():
        part = decode(ffmpeg, patch_files[target])
        assert len(part) == hi - lo
        parts.append(part)
    joined = np.concatenate(parts)
    changed = frame_distances(a, b)
    against_full = frame_distances(b, joined)
    assert len(a) == len(b) == len(joined) == 432
    assert float(changed[144:288].mean()) > 2.0 and float(changed[:132].mean()) < 2.0
    assert float(against_full.mean()) < 4.0
    voice_a = decode(ffmpeg, a_files["full-export.video"], audio=True)
    voice_b = decode(ffmpeg, b_files["full-export.video"], audio=True)
    assert np.array_equal(voice_a, voice_b)
    joined_audio = np.concatenate([
        decode(ffmpeg, patch_files[target], audio=True)[:(hi - lo) * 2000]
        for target, (lo, hi) in RANGES.items()
    ])
    voice_b = voice_b[:432 * 2000]
    exact_length = len(voice_b) == len(joined_audio) == 432 * 2000
    assert exact_length
    residual = joined_audio.astype(np.float32) - voice_b
    bed = decode(ffmpeg, path / "assets" / "master.mp4", audio=True)[:len(voice_b)]
    cue = measure_cue(voice_b, bed)
    cue_plateau = float(cue[145:154].mean())
    cue_outside = float(np.r_[cue[:138], cue[162:]].mean())
    assert cue_plateau > 20 * cue_outside and cue[138] < cue_plateau / 3 and cue[161] < cue_plateau / 3
    assembled, packaging = package_ranges(ffmpeg, ffprobe, path, patch_files, a_files["full-export.video"])
    assert np.array_equal(decode(ffmpeg, assembled), joined)
    assembled_audio = decode(ffmpeg, assembled, audio=True)
    assert np.array_equal(assembled_audio, voice_b)
    packaging.update(decoded_picture_identical_to_range_concat=True, pcm_is_identical_to_full_B=True,
                     pcm16_sha256=hashlib.sha256(assembled_audio.tobytes()).hexdigest())
    metrics = {
        "experiment": "Native Hypit ranged rebuild with visual overlaps and independent audio",
        "hypit_version": version, "source_files": inputs, "h3_generation_calls": 0,
        "dimensions": [WIDTH, HEIGHT], "fps": FPS, "whole_frames": 432,
        "edited_source_range": [144, 288], "planned_rebuild_range": [132, 300],
        "graphic_window": [138, 180], "cue_window": [138, 162],
        "rendered_new_frames": fresh_frames, "reused_output_frames": full_frames - fresh_frames,
        "raster_frames_avoided_fraction": (full_frames - fresh_frames) / full_frames,
        "runs": {"frozen_A": base, "full_B": full, "range_B": patch},
        "final_packaging": packaging,
        "quality": {
            "retained_output_digests_match": True,
            "byte_for_byte_pcm_between_full_A_and_full_B": True,
            "joined_pcm_sample_frames_per_channel": len(joined_audio),
            "joined_pcm_vs_full_rmse_pcm16": round(float(np.sqrt(np.mean(residual * residual))), 3),
            "cue_1170hz_pcm16_amplitude": {
                "outside_mean": round(cue_outside, 3), "fade_in_first_frame": round(float(cue[138]), 3),
                "plateau_mean": round(cue_plateau, 3), "fade_out_last_frame": round(float(cue[161]), 3),
            },
            "full_A_to_B_outside_mean_abs_rgb": round(float(np.r_[changed[:132], changed[300:]].mean()), 6),
            "full_A_to_B_inside_mean_abs_rgb": round(float(changed[132:300].mean()), 6),
            "range_to_full_mean_abs_rgb": round(float(against_full.mean()), 6),
            "range_to_full_max_per_frame_mean_abs_rgb": round(float(against_full.max()), 6),
            "range_to_full_per_part_mean_abs_rgb": {
                target: round(float(against_full[lo:hi].mean()), 6) for target, (lo, hi) in RANGES.items()
            },
        },
        "notes": [
            "A and B are existing latent-generated full-ad inputs; the original ad supplies the unchanged picture and bed.",
            "The picture badge and the fixed test tone are local authored controls.",
            "The output ranges are native Hypit build artifacts. Arrays are concatenated for alignment verification.",
            "Pixel/PCM deviations versus full B include independent H.264 and AAC encoding.",
        ],
    }
    args.evidence.mkdir(parents=True, exist_ok=True)
    make_plate(args.evidence / "same-time.jpg", a, b, joined)
    make_timeline(args.evidence / "timeline.png", changed, cue)
    save(args.evidence / "receipt.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
