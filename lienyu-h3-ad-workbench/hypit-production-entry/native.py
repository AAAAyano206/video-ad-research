#!/usr/bin/env python3
"""Build one Hypit baseline, then compare cold, explicit-reuse and hot executions.

The file also acts as the profile-local FFmpeg shim used by Hypit.  This keeps the
native Chromium PNG stream and the exact encoder argv beside each Build receipt.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import unquote
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parent
ROOT = WORKBENCH.parent
RESULTS = HERE / "results" / "native"
PROJECT = RESULTS / "project"
EXPORTS = RESULTS / "exports"
RECEIPTS = RESULTS / "receipts"
CAPTURES = RESULTS / "captures"
MODELARTS = HERE / "results" / "modelarts" / "protected.mp4"
BASE_SHOTS = (
    WORKBENCH / "r2/results/runs/concrete-studio-12102--base/video.mp4",
    WORKBENCH / "results/runs/river-insert--base/video.mp4",
    WORKBENCH / "r2/results/runs/dusk-service-bay-12104--base/video.mp4",
)
TARGET = "final.video"
LOCAL_ENDPOINTS = {"media.local", "html.local"}
KNOWN_HYPIT = Path("/tmp/h3-hypit-component-runtime/node_modules/.bin/hypit")
REAL_FFMPEG = Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
REAL_FFPROBE = Path(shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ffmpeg_shim() -> int:
    """Capture only Chromium's PNG-to-H.264 stream and proxy every other call."""
    config = read_json(RESULTS / "tap-config.json")
    args = sys.argv[1:]
    ffmpeg = config["ffmpeg"]
    if not ("image2pipe" in args and "pipe:0" in args and "libx264" in args):
        os.execv(ffmpeg, [ffmpeg, *args])
    capture = Path(config["capture"])
    capture.mkdir(parents=True, exist_ok=True)
    write_json(capture / "native-encode-argv.json", args)
    stream_path = capture / "browser.pngstream"
    if stream_path.exists():
        raise RuntimeError(f"refusing to overwrite an earlier browser capture: {stream_path}")
    child = subprocess.Popen([ffmpeg, *args], stdin=subprocess.PIPE)
    assert child.stdin is not None
    try:
        with stream_path.open("xb") as copy:
            while chunk := sys.stdin.buffer.read(1024 * 1024):
                copy.write(chunk)
                child.stdin.write(chunk)
    finally:
        child.stdin.close()
    return child.wait()


def load_compose():
    spec = importlib.util.spec_from_file_location("workbench_compose", WORKBENCH / "compose.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def command(name: str, *arguments: str, timeout: int = 360) -> tuple[dict, float]:
    started = time.perf_counter()
    result = subprocess.run(
        [str(KNOWN_HYPIT), *map(str, arguments), "--json"],
        cwd=PROJECT,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    (PROJECT / f"{name}.stdout.json").write_text(result.stdout, encoding="utf-8")
    if result.stderr:
        (PROJECT / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        payload = {}
    if result.returncode:
        detail = payload.get("error", {}).get("message") or result.stderr or result.stdout
        raise RuntimeError(f"Hypit {name} failed ({result.returncode}): {detail.strip()}")
    if not payload:
        raise RuntimeError(f"Hypit {name} returned no JSON")
    return payload, round(time.perf_counter() - started, 3)


def content_key(paths: tuple[Path, Path, Path]) -> dict:
    return {
        "source_sha256": [digest(path) for path in paths],
        "business_request_sha256": digest(HERE / "request.json"),
        "author_sha256": digest(PROJECT / "ad.svml"),
        "runtime_sha256": digest(PROJECT / "runtime.json"),
        "canvas": {"width": 768, "height": 432, "fps": 24},
        "tool": "Hypit 0.3.3",
    }


def png_frame_count(path: Path) -> int:
    """Validate a concatenated PNG stream and return its complete image count."""
    count = 0
    with path.open("rb") as stream:
        while signature := stream.read(8):
            if signature != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"invalid PNG signature at frame {count}: {path}")
            while True:
                header = stream.read(8)
                if len(header) != 8:
                    raise RuntimeError(f"truncated PNG header at frame {count}: {path}")
                size, kind = struct.unpack(">I4s", header)
                if len(stream.read(size + 4)) != size + 4:
                    raise RuntimeError(f"truncated PNG chunk at frame {count}: {path}")
                if kind == b"IEND":
                    break
            count += 1
    return count


def setup_project() -> None:
    for path in (*BASE_SHOTS, REAL_FFMPEG, REAL_FFPROBE, KNOWN_HYPIT):
        if not path.is_file():
            raise FileNotFoundError(path)
    PROJECT.mkdir(parents=True, exist_ok=True)
    EXPORTS.mkdir(parents=True, exist_ok=True)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    CAPTURES.mkdir(parents=True, exist_ok=True)
    if (PROJECT / "ad.svml").is_file():
        return
    compose = load_compose()
    shots = [compose.probe(REAL_FFPROBE, path) for path in BASE_SHOTS]
    args = SimpleNamespace(
        fps=24,
        width=768,
        height=432,
        chrome=None,
    )
    compose.write_project(PROJECT, shots, args, Path(__file__).resolve(), REAL_FFPROBE)
    os.replace(PROJECT / "ad.svrun", PROJECT / "baseline.svrun")


def relative(path: Path) -> str:
    return os.path.relpath(path, PROJECT)


def write_cold_run() -> Path:
    path = PROJECT / "cold.svrun"
    root = ET.Element("svrun", {"version": "1"})
    ET.SubElement(root, "author", {"source": "./ad.svml"})
    ET.SubElement(root, "target", {"output": TARGET})
    for index, source in enumerate((*BASE_SHOTS[:2], MODELARTS), 1):
        candidate = f"source-{index:02}"
        ET.SubElement(root, "file", {"id": candidate, "type": "@hypit/blob@1#Blob",
                                     "from": relative(source), "media-type": "video/mp4"})
        ET.SubElement(root, "satisfy", {"output": f"shot-{index:02}.video", "candidate": candidate})
    ET.indent(root, space="  ")
    path.write_text('<?svml using="@hypit/markup/run@1"?>\n' + ET.tostring(root, encoding="unicode") + "\n")
    return path


def write_reuse_run(build_id: str) -> Path:
    path = PROJECT / "reuse.svrun"
    root = ET.Element("svrun", {"version": "1"})
    ET.SubElement(root, "author", {"source": "./ad.svml"})
    ET.SubElement(root, "target", {"output": TARGET})
    for index in (1, 2):
        for suffix in ("media", "extent"):
            output = f"media-{index:02}.{suffix}"
            candidate = f"kept-{index:02}-{suffix}"
            ET.SubElement(root, "build-record", {"id": candidate, "build": build_id, "output": output})
            ET.SubElement(root, "satisfy", {"output": output, "candidate": candidate})
    ET.SubElement(root, "file", {"id": "source-03", "type": "@hypit/blob@1#Blob",
                                 "from": relative(MODELARTS), "media-type": "video/mp4"})
    ET.SubElement(root, "satisfy", {"output": "shot-03.video", "candidate": "source-03"})
    ET.indent(root, space="  ")
    path.write_text('<?svml using="@hypit/markup/run@1"?>\n' + ET.tostring(root, encoding="unicode") + "\n")
    return path


def stream_hash(path: Path, stream: str) -> str:
    options = ["-pix_fmt", "rgb24", "-c:v", "rawvideo"] if stream == "video" else ["-c:a", "pcm_s16le"]
    line = subprocess.check_output(
        [str(REAL_FFMPEG), "-nostdin", "-v", "error", "-i", str(path),
         "-map", "0:v:0" if stream == "video" else "0:a:0", *options,
         "-f", "hash", "-hash", "sha256", "-"], text=True,
    ).strip()
    if not line.startswith("SHA256="):
        raise RuntimeError(f"could not hash {stream}: {path}")
    return line.removeprefix("SHA256=")


def inspect_operations(label: str, build_id: str, plan: dict) -> tuple[list[dict], dict]:
    logs, _ = command(f"{label}-execution", "logs", build_id, "--runtime", "runtime.json", "--lines", "2000")
    inspect, _ = command(f"{label}-inspect", "inspect", build_id, "--verbose", "--limit", "400")
    completed = [record for record in logs["records"] if record["kind"] == "completed"]
    if logs.get("omittedRecords") or len(completed) != plan["localRequestCount"]:
        raise RuntimeError(f"{label}: execution log does not cover every planned local operation")
    if any(record.get("endpoint") not in LOCAL_ENDPOINTS for record in logs["records"]):
        raise RuntimeError(f"{label}: execution reached an unexpected endpoint")
    return ([{"endpoint": record["endpoint"], "need": unquote(record["command"])} for record in completed], inspect)


def build(label: str, run: Path, paths: tuple[Path, Path, Path]) -> tuple[dict, bool]:
    receipt_path = RECEIPTS / f"{label}.json"
    key = content_key(paths)
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt["content_key"].get("business_request_sha256") is None:
            receipt["content_key"]["business_request_sha256"] = key["business_request_sha256"]
            write_json(receipt_path, receipt)
        if receipt["content_key"] != key:
            raise RuntimeError(f"{label}: fixed request name collides with different inputs")
        export = EXPORTS / f"{label}.mp4"
        if digest(export) != receipt["final"]["sha256"]:
            raise RuntimeError(f"{label}: completed export changed")
        capture_path = CAPTURES / label / "browser.pngstream"
        frames = png_frame_count(capture_path)
        if frames != 432:
            raise RuntimeError(f"{label}: browser capture has {frames} frames, expected 432")
        if receipt["capture"].get("frames") is None:
            receipt["capture"]["frames"] = frames
            write_json(receipt_path, receipt)
        return receipt, True
    capture = CAPTURES / label
    if capture.exists() and any(capture.iterdir()):
        raise RuntimeError(f"{label}: partial capture needs inspection before retry: {capture}")
    capture.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "tap-config.json", {"capture": str(capture), "ffmpeg": str(REAL_FFMPEG)})
    profile = ("--runtime", "runtime.json")
    asset_roots: list[str] = []
    for folder in sorted({path.parent for path in paths}):
        asset_roots.extend(("--asset-root", str(folder)))
    check, check_s = command(f"{label}-check", "check", run.name, *asset_roots)
    if not check.get("ok"):
        raise RuntimeError(f"{label}: Hypit check failed")
    plan, plan_s = command(f"{label}-plan", "plan", run.name, *profile, *asset_roots)
    if (not plan.get("ok") or plan["providerRequestCount"] != 0 or plan["unresolvedRequestCount"] != 0
            or any(provider.get("endpoint") not in LOCAL_ENDPOINTS for provider in plan.get("providers", []))):
        raise RuntimeError(f"{label}: plan contains unresolved or non-local work")
    built, build_s = command(
        f"{label}-build", "build", run.name, *profile, *asset_roots,
        "--title", f"H3 production entry {label}", "--follow", "--max-wait-ms", "300000", timeout=330,
    )
    record = built["build"]
    build_id = record["id"]
    state = record.get("result", {}).get("state") or record.get("outcome")
    if state != "complete":
        raise RuntimeError(f"{label}: Build {build_id} ended as {state}")
    operations, inspected = inspect_operations(label, build_id, plan)
    export = EXPORTS / f"{label}.mp4"
    if export.exists():
        raise RuntimeError(f"{label}: refusing to overwrite {export}")
    _, get_s = command(f"{label}-get", "get", build_id, "--output", TARGET, "--to", str(export))
    compose = load_compose()
    media = compose.probe(REAL_FFPROBE, export)
    if (media["frames"], media["fps"], media["width"], media["height"]) != (432, "24/1", 768, 432):
        raise RuntimeError(f"{label}: unexpected final media geometry: {media}")
    capture_path = capture / "browser.pngstream"
    if not capture_path.is_file():
        raise RuntimeError(f"{label}: browser PNG stream was not captured")
    frames = png_frame_count(capture_path)
    if frames != 432:
        raise RuntimeError(f"{label}: browser capture has {frames} frames, expected 432")
    version, _ = command(f"{label}-version", "version")
    receipt = {
        "schema_version": 1,
        "label": label,
        "content_key": key,
        "run": run.name,
        "tool_version": version["version"],
        "build_id": build_id,
        "result_outcome": inspected["build"]["outcome"],
        "plan": {
            "local_operations": plan["localRequestCount"],
            "provider_requests": plan["providerRequestCount"],
            "unresolved_requests": plan["unresolvedRequestCount"],
            "choices": plan["choiceCount"],
        },
        "executed_local_operations": operations,
        "hypit_provider_requests": 0,
        "hypit_h3_calls": 0,
        "final": {**media, "sha256": digest(export),
                  "decoded_rgb_sha256": stream_hash(export, "video"),
                  "decoded_pcm_sha256": stream_hash(export, "audio")},
        "capture": {
            "pngstream": str(capture_path.relative_to(HERE)),
            "sha256": digest(capture_path),
            "frames": frames,
            "encoder_argv": read_json(capture / "native-encode-argv.json"),
        },
        "timings_s": {"check": check_s, "plan": plan_s, "build": build_s, "get": get_s},
    }
    write_json(receipt_path, receipt)
    return receipt, False


def build_count() -> int:
    payload, _ = command("hot-builds", "builds", "--limit", "500")
    return len(payload.get("builds", []))


def run(stage: str) -> None:
    setup_project()
    baseline, baseline_hit = build("baseline", PROJECT / "baseline.svrun", BASE_SHOTS)
    if stage == "baseline":
        print(json.dumps({"baseline": baseline["build_id"], "cache_hit": baseline_hit}, ensure_ascii=False))
        return
    if not MODELARTS.is_file():
        raise FileNotFoundError(f"wait for the protected ModelArts third shot: {MODELARTS}")
    write_cold_run()
    write_reuse_run(baseline["build_id"])
    variant_paths = (*BASE_SHOTS[:2], MODELARTS)
    cold, cold_hit = build("cold", PROJECT / "cold.svrun", variant_paths)
    reused, reuse_hit = build("reuse", PROJECT / "reuse.svrun", variant_paths)
    before = build_count()
    hot, hot_hit = build("reuse", PROJECT / "reuse.svrun", variant_paths)
    after = build_count()
    if not hot_hit or hot["build_id"] != reused["build_id"] or before != after:
        raise RuntimeError("strict hot request created work or changed the completed receipt")
    hot_receipt = {
        "request": "same fixed request name and same content key",
        "cache_hit": True,
        "returned_build_id": hot["build_id"],
        "build_count_before": before,
        "build_count_after": after,
        "new_hypit_builds": 0,
        "new_h3_calls": 0,
        "same_final_sha256": hot["final"]["sha256"] == reused["final"]["sha256"],
    }
    write_json(RECEIPTS / "hot-hit.json", hot_receipt)
    summary = {
        "baseline": baseline["build_id"],
        "cold": cold["build_id"],
        "reuse": reused["build_id"],
        "cache_hits_while_resuming": {"baseline": baseline_hit, "cold": cold_hit, "reuse": reuse_hit},
        "local_operations": {name: item["plan"]["local_operations"] for name, item in
                             (("baseline", baseline), ("cold", cold), ("reuse", reused))},
        "hypit_provider_requests": 0,
        "hypit_h3_calls": 0,
        "explicitly_reused_outputs": ["media-01.media", "media-01.extent", "media-02.media", "media-02.extent"],
        "cold_reuse_same_decoded_rgb": cold["final"]["decoded_rgb_sha256"] == reused["final"]["decoded_rgb_sha256"],
        "cold_reuse_same_decoded_pcm": cold["final"]["decoded_pcm_sha256"] == reused["final"]["decoded_pcm_sha256"],
        "hot_hit": hot_receipt,
    }
    summary_path = RECEIPTS / "summary.json"
    if summary_path.is_file():
        previous = read_json(summary_path)
        summary["cache_hits_while_resuming"] = previous["cache_hits_while_resuming"]
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    # The Runtime calls this executable with ordinary FFmpeg flags such as
    # ``-version`` before any Build.  Our own entry point only accepts --stage.
    if sys.argv[1:] and sys.argv[1] != "--stage":
        raise SystemExit(ffmpeg_shim())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "all"), default="all")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "native.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            run(args.stage)
        finally:
            if (PROJECT / "runtime.json").is_file():
                subprocess.run(
                    [str(KNOWN_HYPIT), "runtime", "down", "runtime.json", "--json"],
                    cwd=PROJECT, capture_output=True, text=True, timeout=35,
                )


if __name__ == "__main__":
    main()
