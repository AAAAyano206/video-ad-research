"""Assemble three six-second native Hypit shots with frame-isolated encoding."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "lienyu-h3-ad-workbench/compose.py"
HYPIT = ROOT / "hypit-upstream-main/hypit"
TARGET = "final.video"
FPS, WIDTH, HEIGHT = 24, 768, 432
SHOT_FRAMES = FPS * 6
TOTAL_FRAMES = SHOT_FRAMES * 3
LOCAL_ENDPOINTS = {"media.local", "html.local"}
SCHEMA = 1


def _load_compose():
    spec = importlib.util.spec_from_file_location("native_ad_compose", COMPOSE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Hypit compose adapter is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data) -> None:
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _command(*args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, capture_output=True,
                          timeout=kwargs.pop("timeout", 55), **kwargs).stdout


def _make_project(project: Path, inputs: tuple[Path, Path, Path], compose) -> None:
    from .render import FFMPEG, FFPROBE, _chrome

    shots = [compose.probe(FFPROBE, path) for path in inputs]
    for shot in shots:
        if shot["fps"] != "24/1" or shot["frames"] != SHOT_FRAMES:
            raise ValueError(f"Mother assets must each be 144 frames at 24 fps: {shot['path']}")
    if not any(shot["audio"] for shot in shots):
        raise ValueError("Mother shots must include an original soundtrack")

    shim = project / "ffmpeg-isolated"
    launch = [sys.executable, str(Path(__file__).resolve()), "--hypit-ffmpeg", str(FFMPEG)]
    shim.write_text("#!/bin/sh\nexec " + shlex.join(launch) + ' "$@"\n', encoding="utf-8")
    shim.chmod(0o700)

    compose.write_project(project, shots, SimpleNamespace(fps=FPS, width=WIDTH,
                                                          height=HEIGHT, chrome=_chrome()),
                          FFMPEG, FFPROBE)
    author = project / "ad.svml"
    text = author.read_text(encoding="utf-8")
    # An independent hero picture input keeps the original hero audio bound to
    # the baseline media. Intro, original hero sound and outro can be pinned.
    visual = '<visual:Clip id="shot-02" media={media-02.media}'
    if text.count(visual) != 1:
        raise RuntimeError("Hypit template no longer exposes the expected middle picture slot")
    text = text.replace(visual, '<visual:Clip id="shot-02" media={edited-hero.media}')
    declarations = (
        '  <h3:TextVideo id="hero-picture" prompt={slot-note} duration="15" aspect-ratio="16:9"/>\n'
        '  <mediaop:Normalize id="edited-hero" source={hero-picture.video} clock={clock} '
        'video="primary-moving" audio="none" span-authority="video"/>\n'
    )
    text = text.replace('  <time:Timeline id="cut"', declarations + '  <time:Timeline id="cut"', 1)
    author.write_text(text, encoding="utf-8")

    runtime_file = project / "runtime.json"
    runtime = _read(runtime_file)
    runtime["endpoints"]["html.local"]["config"].update(
        ffmpegPath=str(shim), workers=3, defaultConcurrency=2, browserCapacity=6,
    )
    _save(runtime_file, runtime)


def _write_run(project: Path, label: str, inputs: tuple[Path, Path, Path],
               picture: Path, base_build: str | None) -> Path:
    run = ET.Element("svrun", {"version": "1"})
    ET.SubElement(run, "author", source="./ad.svml")
    ET.SubElement(run, "target", output=TARGET)
    if base_build:
        for slot in (1, 2, 3):
            for kind in ("media", "extent"):
                output = f"media-{slot:02}.{kind}"
                candidate = f"kept-{slot:02}-{kind}"
                ET.SubElement(run, "build-record", id=candidate, build=base_build, output=output)
                ET.SubElement(run, "satisfy", output=output, candidate=candidate)
    else:
        for slot, source in enumerate(inputs, start=1):
            candidate = f"source-{slot:02}"
            ET.SubElement(run, "file", {"id": candidate, "type": "@hypit/blob@1#Blob",
                                        "from": os.path.relpath(source, project), "media-type": "video/mp4"})
            ET.SubElement(run, "satisfy", output=f"shot-{slot:02}.video", candidate=candidate)
    ET.SubElement(run, "file", {"id": "hero-picture", "type": "@hypit/blob@1#Blob",
                                "from": os.path.relpath(picture, project), "media-type": "video/mp4"})
    ET.SubElement(run, "satisfy", output="hero-picture.video", candidate="hero-picture")
    ET.indent(run)
    path = project / f"{label}.svrun"
    path.write_text('<?svml using="@hypit/markup/run@1"?>\n' + ET.tostring(run, encoding="unicode") + "\n",
                    encoding="utf-8")
    return path


def _encoded_video_check(path: Path):
    from .render import FFMPEG, FFPROBE

    info = json.loads(_command(FFPROBE, "-v", "error", "-show_streams", "-of", "json", path))
    video = next((entry for entry in info["streams"] if entry["codec_type"] == "video"), {})
    audio = next((entry for entry in info["streams"] if entry["codec_type"] == "audio"), {})
    if (video.get("codec_name"), video.get("width"), video.get("height"), video.get("avg_frame_rate"),
        video.get("nb_frames"), video.get("duration")) != ("h264", WIDTH, HEIGHT, "24/1", str(TOTAL_FRAMES), "18.000000"):
        raise RuntimeError(f"Hypit export differs from the 768×432, 432-frame delivery clock: {path}")
    if (audio.get("codec_name"), audio.get("sample_rate"), audio.get("channels")) != ("aac", "48000", 2):
        raise RuntimeError(f"Hypit export must retain the 48 kHz stereo AAC soundtrack: {path}")

    output = _command(FFMPEG, "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
                      "-pix_fmt", "rgb24", "-f", "framehash", "-hash", "sha256", "-").decode()
    lines = output.splitlines()
    frames = [line.split(",") for line in lines if not line.startswith("#")]
    if "#tb 0: 1/24" not in lines or [int(frame[2]) for frame in frames] != list(range(TOTAL_FRAMES)):
        raise RuntimeError(f"Hypit export failed complete video decoding on its 24 fps grid: {path}")
    frame_hashes = [frame[-1].strip() for frame in frames]
    pcm = _command(FFMPEG, "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:a:0",
                   "-c:a", "pcm_s16le", "-f", "s16le", "-")
    expect_samples = 18 * int(audio["sample_rate"])
    if len(pcm) != expect_samples * audio["channels"] * 2:
        raise RuntimeError(f"Hypit export soundtrack does not span exactly 18 seconds: {path}")
    return frame_hashes, hashlib.sha256(pcm).hexdigest(), expect_samples


def _native_run(root: Path, project: Path, label: str, source: tuple[Path, Path, Path],
                picture: Path, target: Path, baseline: dict | None) -> dict:
    from .render import FFPROBE

    compose = _load_compose()
    start = time.monotonic()
    base_build = baseline["build_id"] if baseline else None
    run = _write_run(project, label, source, picture, base_build)
    source_meta = compose.probe(FFPROBE, picture)
    if source_meta["frames"] != SHOT_FRAMES or source_meta["fps"] != "24/1":
        raise ValueError(f"Hero edit must be normalized to 144 frames at 24 fps: {picture}")

    profile = ["--runtime", "runtime.json"]
    roots = [argument for folder in sorted({file.parent for file in (*source, picture)})
             for argument in ("--asset-root", str(folder))]
    plan, plan_s = compose.cli(HYPIT, project, f"{label}.plan", "plan", run.name, *profile, *roots)
    providers = plan.get("providers", [])
    if (not plan["ok"] or plan["providerRequestCount"] or plan["unresolvedRequestCount"]
            or {entry.get("endpoint") for entry in providers} != LOCAL_ENDPOINTS):
        raise RuntimeError("Hypit plan must resolve entirely to the native local picture and media providers")
    build, build_s = compose.cli(HYPIT, project, f"{label}.build", "build", run.name, *profile, *roots,
                                 "--title", f"H3 native ad {label}", "--follow", "--max-wait-ms", "180000",
                                 timeout=205)
    result = build["build"]
    build_id = result["id"]
    if result["result"]["state"] != "complete":
        raise RuntimeError(f"Hypit build {build_id} did not complete")
    logs, _ = compose.cli(HYPIT, project, f"{label}.execution", "logs", build_id, *profile, "--lines", "2000")
    completed = [entry for entry in logs["records"] if entry["kind"] == "completed"]
    if (logs["omittedRecords"] or len(completed) != plan["localRequestCount"]
            or any(entry.get("endpoint") not in LOCAL_ENDPOINTS for entry in logs["records"])):
        raise RuntimeError(f"Hypit build {build_id} execution does not match its local plan")

    partial = target.with_suffix(".part.mp4")
    receipt_path = project / f"{label}.receipt.json"
    partial.unlink(missing_ok=True)
    try:
        _, get_s = compose.cli(HYPIT, project, f"{label}.export", "get", build_id,
                               "--output", TARGET, "--to", partial)
        hashes, audio, sample_frames = _encoded_video_check(partial)
        shared = [SHOT_FRAMES, SHOT_FRAMES]
        changed = 0
        if baseline:
            reference = baseline["decoded_frame_hashes"]
            shared = [
                sum(a == b for a, b in zip(hashes[index:index + SHOT_FRAMES],
                                           reference[index:index + SHOT_FRAMES], strict=True))
                for index in (0, 2 * SHOT_FRAMES)
            ]
            changed = sum(
                a != b for a, b in zip(hashes[SHOT_FRAMES:2 * SHOT_FRAMES],
                                       reference[SHOT_FRAMES:2 * SHOT_FRAMES], strict=True)
            )
            if shared != [SHOT_FRAMES, SHOT_FRAMES] or audio != baseline["decoded_pcm_sha256"]:
                raise RuntimeError(f"Hypit output {label} changes protected frames/audio: {shared}")
            if not changed:
                raise RuntimeError(f"Hypit output {label} contains no changed hero frames")
        payload = {
            "schema_version": SCHEMA, "tool": "Hypit", "tool_version": "0.3.3", "build_id": build_id,
            "baseline_build_id": base_build, "variant": label,
            "source_sha256": [_sha(path) for path in source],
            "hero_picture_sha256": source_meta["sha256"],
            "svml_sha256": _sha(project / "ad.svml"), "svrun_sha256": _sha(run),
            "file": target.relative_to(root).as_posix(), "file_sha256": _sha(partial),
            "width": WIDTH, "height": HEIGHT, "fps": FPS, "seconds": 18, "frames": TOTAL_FRAMES,
            "encoding": "Native Hypit browser frame capture with independent H.264 encoding at frame 144 and 288",
            "hypit_provider_requests": plan["providerRequestCount"],
            "hypit_h3_calls": 0,
            "planned_local_operations": plan["localRequestCount"],
            "executed_local_operations": [
                {"endpoint": entry["endpoint"], "need": unquote(entry["command"])} for entry in completed
            ],
            "camera_review": "pending_review",
            "protected_identical_frames": sum(shared), "protected_frames_by_shot": shared,
            "changed_hero_frames": changed, "decoded_frame_hashes": hashes,
            "decoded_pcm_sha256": audio, "stereo_sample_frames": sample_frames,
            "all_presentation_timestamps_on_grid": True,
            "timings_s": {"plan": plan_s, "build": build_s, "export": get_s,
                          "total_with_validation": round(time.monotonic() - start, 3)},
        }
        _save(receipt_path, payload)
        partial.replace(target)
        return payload
    finally:
        if not receipt_path.is_file():
            partial.unlink(missing_ok=True)


def _cache(project: Path, label: str, target: Path, picture: Path) -> dict | None:
    receipt = project / f"{label}.receipt.json"
    if not receipt.is_file() and not target.is_file():
        return None
    if not receipt.is_file():
        raise RuntimeError(f"Existing Hypit output has no proof of delivery: {label}")
    data = _read(receipt)
    if not target.is_file():
        partial = target.with_suffix(".part.mp4")
        if not partial.is_file() or _sha(partial) != data["file_sha256"]:
            raise RuntimeError(f"The verified output for Hypit delivery {label} is missing")
        partial.replace(target)
    if (data["schema_version"] != SCHEMA or data["file_sha256"] != _sha(target)
            or data["hero_picture_sha256"] != _sha(picture)):
        raise RuntimeError(f"Existing Hypit delivery has a different input or output: {label}")
    return data


def prepare_master(root: Path, intro: Path, hero: Path, outro: Path) -> dict:
    """Build a new 18-second Hypit mother and bind its three source snapshots."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = tuple(file.resolve(strict=True) for file in (intro, hero, outro))
    project = root / "hypit"
    project.mkdir(exist_ok=True)
    with (project / "delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding_path = project / "source-binding.json"
        binding = {"schema_version": SCHEMA, "paths": [str(path) for path in paths],
                   "sha256": [_sha(path) for path in paths]}
        if binding_path.is_file():
            if _read(binding_path) != binding:
                raise ValueError("Another mother already owns this Hypit delivery directory")
        else:
            _save(binding_path, binding)
        target = root / "master.mp4"
        cached = _cache(project, "master", target, paths[1])
        if cached is not None:
            return cached
        compose = _load_compose()
        version, _ = compose.cli(HYPIT, project, "version", "version")
        if version["version"] != "0.3.3":
            raise RuntimeError(f"Expected native Hypit 0.3.3; got {version['version']}")
        _make_project(project, paths, compose)
        return _native_run(root, project, "master", paths, paths[1], target, None)


def build_variant(root: Path, variant_id: str, edited_hero: Path) -> dict:
    """Build the complete Hypit timeline using one edited hero and original sound."""
    if not re.fullmatch(r"variant-[0-9]{3}", variant_id):
        raise ValueError("Variant id must have the form variant-NNN")
    root = root.resolve()
    edited_hero = edited_hero.resolve(strict=True)
    project = root / "hypit"
    with (project / "delivery.lock").open("a") as lock, (project / f"{variant_id}.lock").open("a") as variant_lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        fcntl.flock(variant_lock, fcntl.LOCK_EX)
        binding = _read(project / "source-binding.json")
        sources = tuple(Path(path) for path in binding["paths"])
        if [_sha(path) for path in sources] != binding["sha256"]:
            raise RuntimeError("A protected source changed after the mother was generated")
        baseline = _cache(project, "master", root / "master.mp4", sources[1])
        if baseline is None:
            raise RuntimeError("Build the Hypit master before requesting variants")
        if baseline["svml_sha256"] != _sha(project / "ad.svml"):
            raise RuntimeError("The existing Hypit master uses a different author timeline")
        target = root / "variants" / f"{variant_id}.mp4"
        target.parent.mkdir(exist_ok=True)
        return _cache(project, variant_id, target, edited_hero) or _native_run(
            root, project, variant_id, sources, edited_hero, target, baseline)


def close_runtime(root: Path) -> None:
    """Stop only this delivery's private local Hypit runtime once all jobs finish."""
    project = root.resolve() / "hypit"
    if not (project / "runtime.json").is_file():
        return
    with (project / "delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _command(HYPIT, "runtime", "down", "runtime.json", "--json", cwd=project)


def _copy_png(source, dest) -> None:
    signature = source.read(8)
    if signature != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Hypit encoder did not receive a complete sequential PNG stream")
    dest.write(signature)
    while True:
        header = source.read(8)
        if len(header) != 8:
            raise RuntimeError("Incomplete Hypit PNG header")
        chunk_size = int.from_bytes(header[:4], "big") + 4  # payload and CRC
        data = source.read(chunk_size)
        if len(data) != chunk_size:
            raise RuntimeError("Incomplete Hypit PNG chunk")
        dest.write(header)
        dest.write(data)
        if header[4:] == b"IEND":
            return


def _encoder_shim(ffmpeg: str, args: list[str]) -> int:
    # Proxy every operation except the real HTML provider's final PNG encoder.
    # Frames still come from the full Hypit timeline, including selected windows
    # and cut boundaries. A fresh H.264 stream per shot isolates its lookahead.
    if not all(argument in args for argument in ("image2pipe", "pipe:0", "libx264", "-frames:v")):
        os.execv(ffmpeg, [ffmpeg, *args])
    frame_option = args.index("-frames:v") + 1
    if args[frame_option] != str(TOTAL_FRAMES):
        raise RuntimeError(f"Expected {TOTAL_FRAMES} Hypit picture frames for isolated encoding")
    output = Path(args[-1]).resolve()
    with tempfile.TemporaryDirectory(prefix="hypit-native-segments-", dir=output.parent) as scratch:
        stage = Path(scratch)
        for index in range(3):
            segment = list(args)
            segment[frame_option] = str(SHOT_FRAMES)
            segment[-1] = str(stage / f"{index}.mp4")
            with subprocess.Popen([ffmpeg, *segment], stdin=subprocess.PIPE) as child:
                assert child.stdin is not None
                try:
                    for _ in range(SHOT_FRAMES):
                        _copy_png(sys.stdin.buffer, child.stdin)
                finally:
                    child.stdin.close()
                if child.wait():
                    raise RuntimeError(f"Hypit's independently encoded shot {index + 1} failed")
        if sys.stdin.buffer.read(1):
            raise RuntimeError("Hypit produced more than 432 browser frames")
        playlist = stage / "shots.ffconcat"
        playlist.write_text("ffconcat version 1.0\nfile '0.mp4'\nfile '1.mp4'\nfile '2.mp4'\n", encoding="utf-8")
        _command(ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "1",
                 "-i", playlist, "-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart", output)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] != "--hypit-ffmpeg":
        raise SystemExit("This file is an engine module and a private Hypit FFmpeg shim.")
    raise SystemExit(_encoder_shim(sys.argv[2], sys.argv[3:]))
