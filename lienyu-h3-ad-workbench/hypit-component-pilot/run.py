#!/usr/bin/env python3
"""Resolve a paint attribute into shot bindings and build four local Hypit compositions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parent
PROJECT = WORKBENCH.parent
TEMPLATE = HERE / "template.json"
RESULTS = HERE / "results"
COMPOSE = WORKBENCH / "compose.py"
BASE_REQUEST = "red-red"
TARGET = "final.video"
HYPIT_ENDPOINTS = {"media.local", "html.local"}


def digest(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def executable(explicit: str | None, name: str) -> Path:
    selected = explicit or shutil.which(name)
    if not selected:
        raise ValueError(f"Provide --{name} or put {name} on PATH")
    path = Path(selected).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Cannot execute {name}: {path}")
    return path


def template_source(path: str) -> Path:
    resolved = (HERE / path).resolve(strict=True)
    if not resolved.is_relative_to(WORKBENCH):
        raise ValueError(f"Template source escapes the workbench: {path}")
    if resolved.suffix.lower() != ".mp4" or not resolved.is_file():
        raise ValueError(f"Template source is not an MP4: {resolved}")
    return resolved


def validate_template(spec: dict) -> None:
    if spec.get("schema_version") != 1:
        raise ValueError("Unsupported template schema")
    shots = spec.get("shots")
    requests = spec.get("requests")
    if not isinstance(shots, list) or len(shots) != 3:
        raise ValueError("This pilot requires exactly three ordered shots")
    if not isinstance(requests, list) or not requests:
        raise ValueError("Template has no requests")
    shot_ids = [shot.get("id") for shot in shots]
    if len(shot_ids) != len(set(shot_ids)) or any(not item for item in shot_ids):
        raise ValueError("Shot IDs must be unique and non-empty")
    request_ids = [request.get("id") for request in requests]
    if len(request_ids) != len(set(request_ids)) or BASE_REQUEST not in request_ids:
        raise ValueError("Request IDs must be unique and include the red-red baseline")
    for shot in shots:
        fixed = "fixed_source" in shot
        variable = "sources" in shot
        if fixed == variable:
            raise ValueError(f"Shot must have exactly one source mode: {shot['id']}")
        if fixed:
            if shot.get("entities"):
                raise ValueError(f"A fixed shot cannot expose editable entities: {shot['id']}")
            template_source(shot["fixed_source"])
        else:
            if not shot.get("entities") or not shot.get("attribute"):
                raise ValueError(f"Variable shot lacks entity or attribute: {shot['id']}")
            for path in shot["sources"].values():
                template_source(path)


def resolve_request(spec: dict, request: dict) -> dict:
    if request["entity"] not in spec["entities"]:
        raise ValueError(f"Unknown request entity: {request['entity']}")
    allowed = spec["entities"][request["entity"]]["editable_attributes"]
    if request["attribute"] not in allowed:
        raise ValueError(f"Attribute is not editable for entity: {request['attribute']}")
    shots = {shot["id"]: shot for shot in spec["shots"]}
    unknown = set(request.get("overrides", {})) - set(shots)
    if unknown:
        raise ValueError(f"Overrides name unknown shots: {sorted(unknown)}")
    bindings = []
    for shot in spec["shots"]:
        if "fixed_source" in shot:
            source = template_source(shot["fixed_source"])
            selected = "fixed"
        elif request["entity"] in shot["entities"] and request["attribute"] == shot["attribute"]:
            selected = request.get("overrides", {}).get(shot["id"], request["value"])
            if selected not in shot["sources"]:
                raise ValueError(f"No source for {shot['id']}={selected}")
            source = template_source(shot["sources"][selected])
        else:
            raise ValueError(f"Editable shot is not covered by the request: {shot['id']}")
        bindings.append({
            "shot_id": shot["id"],
            "role": shot["role"],
            "selected": selected,
            "source": str(source.relative_to(PROJECT)),
            "source_sha256": digest(source),
            "path": source,
        })
    return {"request_id": request["id"], "bindings": bindings}


def compose_command(args: argparse.Namespace, resolved: dict, output: Path) -> list[str]:
    canvas = args.spec["canvas"]
    command = [
        sys.executable, str(COMPOSE),
        *(str(binding["path"]) for binding in resolved["bindings"]),
        "--output-dir", str(output),
        "--title", f"Hypit component pilot - {resolved['request_id']}",
        "--width", str(canvas["width"]), "--height", str(canvas["height"]),
        "--fps", str(args.spec["frame_rate"]), "--timeout", str(args.timeout),
        "--hypit", str(args.hypit), "--ffmpeg", str(args.ffmpeg), "--ffprobe", str(args.ffprobe),
    ]
    if args.chrome:
        command.extend(("--chrome", str(args.chrome)))
    return command


def run_composition(args: argparse.Namespace, resolved: dict) -> dict:
    output = RESULTS / resolved["request_id"]
    receipt_path = output / "receipt.json"
    if output.exists():
        if not receipt_path.is_file():
            raise ValueError(f"Partial output exists and needs inspection: {output}")
        receipt = read_json(receipt_path)
        if digest(output / "final.mp4") != receipt["final"]["sha256"]:
            raise ValueError(f"Existing result hash differs: {output}")
        recorded = [shot["sha256"] for shot in receipt["shots"]]
        expected = [binding["source_sha256"] for binding in resolved["bindings"]]
        if recorded != expected:
            raise ValueError(f"Existing result was built from different source bindings: {output}")
        final = receipt.get("final", {})
        canvas = args.spec["canvas"]
        expected_frames = args.spec["frame_rate"] * 18
        if (receipt.get("tool_version") != "0.3.3"
                or final.get("width") != canvas["width"]
                or final.get("height") != canvas["height"]
                or final.get("fps") != f'{args.spec["frame_rate"]}/1'
                or final.get("frames") != expected_frames):
            raise ValueError(f"Existing result was built with different render settings: {output}")
        return receipt
    command = compose_command(args, resolved, output)
    run = subprocess.run(command, cwd=PROJECT, text=True, capture_output=True, timeout=args.timeout + 90)
    if run.returncode:
        raise RuntimeError(f"Composition failed for {resolved['request_id']}: {run.stderr or run.stdout}")
    return read_json(receipt_path)


def raw_hash(ffmpeg: Path, video: Path, stream: str, start: int | None = None, duration: int | None = None) -> str:
    command = [str(ffmpeg), "-nostdin", "-v", "error"]
    if start is not None:
        command.extend(("-ss", str(start)))
    command.extend(("-i", str(video)))
    if duration is not None:
        command.extend(("-t", str(duration)))
    if stream == "video":
        command.extend(("-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"))
    else:
        command.extend(("-map", "0:a:0", "-acodec", "pcm_s16le", "-f", "s16le", "-"))
    output = subprocess.check_output(command, timeout=50)
    return hashlib.sha256(output).hexdigest()


def raw_video(ffmpeg: Path, video: Path, start: int, duration: int) -> np.ndarray:
    output = subprocess.check_output([
        str(ffmpeg), "-nostdin", "-v", "error", "-ss", str(start), "-i", str(video),
        "-t", str(duration), "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ], timeout=50)
    return np.frombuffer(output, dtype=np.uint8)


def decoded_difference(
    ffmpeg: Path, left: Path, right: Path, start: int, duration: int, width: int, height: int,
) -> dict:
    a = raw_video(ffmpeg, left, start, duration)
    b = raw_video(ffmpeg, right, start, duration)
    if a.shape != b.shape:
        raise RuntimeError("Decoded segment sizes differ")
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    frame_samples = width * height * 3
    if delta.size % frame_samples:
        raise RuntimeError("Decoded segment does not contain whole RGB frames")
    frame_delta = delta.reshape(-1, height, width, 3)
    return {
        "strict_equal": bool(not np.any(delta)),
        "changed_frames": int(np.count_nonzero(np.any(frame_delta, axis=(1, 2, 3)))),
        "decoded_frames": int(frame_delta.shape[0]),
        "changed_pixels": int(np.count_nonzero(np.any(frame_delta, axis=3))),
        "changed_channel_samples": int(np.count_nonzero(delta)),
        "mean_absolute_channel_difference": float(delta.mean()),
        "maximum_channel_difference": int(delta.max(initial=0)),
        "decoded_channel_samples": int(delta.size),
    }


def verify_segments(args: argparse.Namespace, resolved: list[dict]) -> dict:
    durations = [6, 6, 6]
    offsets = [0, 6, 12]
    records = {}
    for item in resolved:
        final = RESULTS / item["request_id"] / "final.mp4"
        records[item["request_id"]] = {
            "audio_pcm_sha256": raw_hash(args.ffmpeg, final, "audio"),
            "segments": {
                binding["shot_id"]: raw_hash(args.ffmpeg, final, "video", offset, duration)
                for binding, offset, duration in zip(item["bindings"], offsets, durations)
            },
        }
    audio_exact = len({record["audio_pcm_sha256"] for record in records.values()}) == 1
    if not audio_exact:
        raise RuntimeError("Audio differs across combinations even though paint sources preserve audio")
    shot_checks = {}
    strict_identity_all = True
    width = args.spec["canvas"]["width"]
    height = args.spec["canvas"]["height"]
    for shot_index, shot in enumerate(args.spec["shots"]):
        by_source = {}
        for item in resolved:
            binding = item["bindings"][shot_index]
            by_source.setdefault(binding["source_sha256"], []).append(item["request_id"])
        groups = []
        for source_sha, request_ids in by_source.items():
            hashes = {records[request_id]["segments"][shot["id"]] for request_id in request_ids}
            baseline_id = request_ids[0]
            comparisons = []
            for request_id in request_ids[1:]:
                comparison = decoded_difference(
                    args.ffmpeg,
                    RESULTS / baseline_id / "final.mp4",
                    RESULTS / request_id / "final.mp4",
                    offsets[shot_index], durations[shot_index],
                    width, height,
                )
                comparisons.append({"against": baseline_id, "request": request_id, **comparison})
                strict_identity_all &= comparison["strict_equal"]
            groups.append({"source_sha256": source_sha, "requests": request_ids,
                           "decoded_segment_sha256_values": sorted(hashes),
                           "same_binding_comparisons": comparisons,
                           "strict_equal_within_group": len(hashes) == 1})
        representative_hashes = {group["decoded_segment_sha256_values"][0] for group in groups}
        if len(representative_hashes) != len(groups):
            raise RuntimeError(f"Different source bindings did not yield distinct segments: {shot['id']}")
        shot_checks[shot["id"]] = groups
    return {"audio_exact_across_all_combinations": audio_exact, "requests": records,
            "same_binding_same_decoded_segment": strict_identity_all, "different_bindings_distinct": True,
            "shot_groups": shot_checks}


def invalid_binding_plan(args: argparse.Namespace, source: Path) -> dict:
    folder = RESULTS / "negative-invalid-binding"
    if folder.exists():
        payload = read_json(folder / "plan.json")
        error = payload.get("error", {})
        receipt = {
            **read_json(folder / "receipt.json"),
            "error_code": error.get("code"),
            "error_message": error.get("message"),
        }
        if not receipt.get("rejected"):
            raise ValueError("Existing negative control was not rejected")
        write_json(folder / "receipt.json", receipt)
        return receipt
    folder.mkdir(parents=True, exist_ok=False)
    baseline = RESULTS / BASE_REQUEST
    shutil.copyfile(baseline / "ad.svml", folder / "ad.svml")
    shutil.copyfile(baseline / "look.svs", folder / "look.svs")
    shutil.copyfile(baseline / "runtime.json", folder / "runtime.json")
    shutil.copyfile(baseline / "package.json", folder / "package.json")
    run = ET.Element("svrun", {"version": "1"})
    ET.SubElement(run, "author", {"source": "./ad.svml"})
    ET.SubElement(run, "target", {"output": TARGET})
    ET.SubElement(run, "file", {"id": "candidate", "type": "@hypit/blob@1#Blob",
                                "from": os.path.relpath(source, folder), "media-type": "video/mp4"})
    ET.SubElement(run, "satisfy", {"output": "shot-99.video", "candidate": "candidate"})
    ET.indent(run, space="  ")
    (folder / "ad.svrun").write_text(
        '<?svml using="@hypit/markup/run@1"?>\n' + ET.tostring(run, encoding="unicode") + "\n",
        encoding="utf-8",
    )
    command = [str(args.hypit), "plan", "ad.svrun", "--runtime", "runtime.json",
               "--asset-root", str(source.parent), "--json"]
    completed = subprocess.run(command, cwd=folder, text=True, capture_output=True, timeout=60)
    (folder / "plan.json").write_text(completed.stdout, encoding="utf-8")
    (folder / "plan.log").write_text(completed.stderr, encoding="utf-8")
    payload = json.loads(completed.stdout) if completed.stdout.strip().startswith("{") else {}
    rejected = completed.returncode != 0 or not payload.get("ok", False)
    if not rejected:
        raise RuntimeError("Hypit accepted a binding for an output absent from the author source")
    receipt = {
        "test": "bind a valid MP4 candidate to missing output shot-99.video",
        "rejected": True,
        "layer": "Hypit native plan/preflight",
        "returncode": completed.returncode,
        "plan_ok": payload.get("ok"),
        "request_issue_count": payload.get("requestIssueCount"),
        "unresolved_request_count": payload.get("unresolvedRequestCount"),
        "stderr": completed.stderr.strip(),
        "error_code": payload.get("error", {}).get("code"),
        "error_message": payload.get("error", {}).get("message"),
    }
    write_json(folder / "receipt.json", receipt)
    return receipt


def contact_sheet(args: argparse.Namespace, resolved: list[dict]) -> Path:
    times = [3, 9, 15]
    labels = ["opening-car", "shared-insert", "closing-car"]
    tile_size = (384, 216)
    label_height = 36
    margin = 10
    temporary = RESULTS / ".contact-frames"
    destination = RESULTS / "contact-sheet.jpg"
    if destination.exists():
        return destination
    temporary.mkdir(exist_ok=False)
    frames = []
    try:
        for row, item in enumerate(resolved):
            row_frames = []
            video = RESULTS / item["request_id"] / "final.mp4"
            for col, second in enumerate(times):
                frame = temporary / f"{row}-{col}.png"
                subprocess.run([str(args.ffmpeg), "-nostdin", "-v", "error", "-ss", str(second),
                                "-i", str(video), "-frames:v", "1", "-y", str(frame)], check=True, timeout=30)
                row_frames.append(Image.open(frame).convert("RGB"))
            frames.append(row_frames)
        width = margin * 4 + tile_size[0] * 3
        height = margin * 5 + (label_height + tile_size[1]) * 4 + label_height
        sheet = Image.new("RGB", (width, height), "#e9eef0")
        draw = ImageDraw.Draw(sheet)
        font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
        font = ImageFont.truetype(str(font_path), 22, index=1)
        small = ImageFont.truetype(str(font_path), 18, index=1)
        for col, label in enumerate(labels):
            x = margin + col * (tile_size[0] + margin)
            draw.text((x + tile_size[0] / 2, 6), label, font=small, fill="#153e56", anchor="ma")
        for row, item in enumerate(resolved):
            y = label_height + margin + row * (label_height + tile_size[1] + margin)
            draw.text((margin, y), item["request_id"], font=font, fill="#153e56")
            for col, frame in enumerate(frames[row]):
                x = margin + col * (tile_size[0] + margin)
                sheet.paste(frame.resize(tile_size, Image.Resampling.LANCZOS), (x, y + label_height))
        sheet.save(destination, quality=94, subsampling=0)
        return destination
    finally:
        for path in temporary.glob("*.png"):
            path.unlink()
        temporary.rmdir()


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypit", help="Hypit 0.3.3 executable")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--chrome")
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    args.hypit = executable(args.hypit, "hypit")
    args.ffmpeg = executable(args.ffmpeg, "ffmpeg")
    args.ffprobe = executable(args.ffprobe, "ffprobe")
    args.chrome = None if not args.chrome else Path(args.chrome).expanduser().resolve(strict=True)
    RESULTS = Path(args.output_dir).expanduser().resolve()
    args.spec = read_json(TEMPLATE)
    validate_template(args.spec)
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        resolved = [resolve_request(args.spec, request) for request in args.spec["requests"]]
        base = next(item for item in resolved if item["request_id"] == BASE_REQUEST)
        base_sources = {item["shot_id"]: item["source_sha256"] for item in base["bindings"]}
        for item in resolved:
            item["affected_shots"] = [binding["shot_id"] for binding in item["bindings"]
                                      if binding["source_sha256"] != base_sources[binding["shot_id"]]]
            item["unaffected_shots"] = [binding["shot_id"] for binding in item["bindings"]
                                        if binding["source_sha256"] == base_sources[binding["shot_id"]]]
        receipts = {item["request_id"]: run_composition(args, item) for item in resolved}
        authors = {digest(RESULTS / item["request_id"] / "ad.svml") for item in resolved}
        if len(authors) != 1:
            raise RuntimeError("Combinations did not use one identical Hypit author source")
        for request_id, receipt in receipts.items():
            if (receipt["tool_version"] != "0.3.3" or receipt["hypit_provider_requests"] != 0
                    or receipt["hypit_h3_calls"] != 0 or len(receipt["shots"]) != 3):
                raise RuntimeError(f"Unexpected Hypit receipt for {request_id}")
        segment_checks = verify_segments(args, resolved)
        negative = invalid_binding_plan(args, resolved[0]["bindings"][0]["path"])
        contact = contact_sheet(args, resolved)
        prior_failure = read_json(RESULTS / "FAILED.json") if (RESULTS / "FAILED.json").exists() else None
        summary = {
            "schema_version": 1,
            "status": ("completed" if segment_checks["same_binding_same_decoded_segment"]
                       else "completed_with_failed_strict_segment_identity"),
            "template_id": args.spec["template_id"],
            "template_sha256": digest(TEMPLATE),
            "hypit_version": "0.3.3",
            "hypit_author_sha256": next(iter(authors)),
            "combination_count": len(resolved),
            "shot_count_per_combination": 3,
            "combinations": [{
                **{key: item[key] for key in ("request_id", "affected_shots", "unaffected_shots")},
                "bindings": [{key: binding[key] for key in
                              ("shot_id", "role", "selected", "source", "source_sha256")}
                             for binding in item["bindings"]],
                "hypit_build_id": receipts[item["request_id"]]["build_id"],
                "final_sha256": receipts[item["request_id"]]["final"]["sha256"],
                "planned_local_operations": receipts[item["request_id"]]["planned_local_operations"],
                "hypit_compose_seconds": receipts[item["request_id"]]["timings_s"]["compose"],
            } for item in resolved],
            "segment_checks": segment_checks,
            "negative_control": negative,
            "initial_run_failure": prior_failure,
            "contact_sheet": str(contact.resolve()),
            "claims": {
                "proven": "one author template, attribute-to-shot propagation, four local composition variants, shared insert source binding, audio preservation, native preflight rejection",
                "not_proven": "two vehicle models, final ad quality, cost reduction, native business-attribute inference, or reuse of prior build records",
            },
        }
        write_json(RESULTS / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
    except Exception as error:
        write_json(RESULTS / "FAILED.json", {
            "status": "incomplete; inspect retained outputs before retry",
            "error_type": type(error).__name__,
            "error": str(error),
        })
        raise


if __name__ == "__main__":
    main()
