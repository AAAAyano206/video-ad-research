#!/usr/bin/env python3
"""Build the frozen half-second dissolve with native Hypit 0.3.3."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
R10 = BENCH / "hypit-transition-pilot"
TEMPLATE = HERE / "template"
VARIANTS = ("red-tail", "blue-tail")
TARGET = "final.video"


def load_r10():
    spec = importlib.util.spec_from_file_location("h3_r10_native", R10 / "run.py")
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the round-10 native helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R10_NATIVE = load_r10()


def sources() -> dict[str, Path]:
    return {
        "opening": BENCH / "r2/results/runs/concrete-studio-12102--base/video.mp4",
        "river": BENCH / "results/runs/river-insert--base/video.mp4",
        "red-tail": BENCH / "r2/results/runs/dusk-service-bay-12104--base/video.mp4",
        "blue-tail": BENCH
        / "r2/results/runs/dusk-service-bay-12104--annotated/video.mp4",
        "soundtrack": BENCH / "hypit-component-pilot/results/red-red/final.mp4",
    }


def write_run(directory: Path, variant: str, inputs: dict[str, Path]) -> None:
    directory.mkdir(parents=True)
    shutil.copyfile(TEMPLATE / "ad.svml", directory / "ad.svml")
    shutil.copyfile(TEMPLATE / "look.svs", directory / "look.svs")
    bindings = {
        "opening": inputs["opening"],
        "river": inputs["river"],
        "tail": inputs[variant],
        "soundtrack": inputs["soundtrack"],
    }
    root = ET.Element("svrun", {"version": "1"})
    ET.SubElement(root, "author", {"source": "./ad.svml"})
    ET.SubElement(root, "target", {"output": TARGET})
    for index, (name, path) in enumerate(bindings.items(), 1):
        file_id = f"source-{index:02}"
        ET.SubElement(
            root,
            "file",
            {
                "id": file_id,
                "type": "@hypit/blob@1#Blob",
                "from": os.path.relpath(path, directory),
                "media-type": "video/mp4",
            },
        )
        ET.SubElement(
            root, "satisfy", {"output": f"{name}.video", "candidate": file_id}
        )
    ET.indent(root, space="  ")
    (directory / "ad.svrun").write_text(
        '<?svml using="@hypit/markup/run@1"?>\n'
        + ET.tostring(root, encoding="unicode")
        + "\n"
    )
    R10_NATIVE.save_json(
        directory / "source-bindings.json",
        {
            name: {"path": str(path), "sha256": R10_NATIVE.digest(path)}
            for name, path in bindings.items()
        },
    )


def write_runtime(directory: Path, ffmpeg: Path, ffprobe: Path) -> None:
    R10_NATIVE.save_json(
        directory / "package.json",
        {
            "name": "h3-half-second-card-test",
            "private": True,
            "hypit": {"project": True},
        },
    )
    shim = directory / "ffmpeg-tap"
    shim.write_text(f"#!{sys.executable}\n" + (R10 / "tap.py").read_text())
    shim.chmod(0o755)
    R10_NATIVE.save_json(
        directory / "tap-config.json",
        {"capture": str(directory), "ffmpeg": str(ffmpeg)},
    )
    R10_NATIVE.save_json(
        directory / "runtime.json",
        {
            "format": "hypit.runtime-local@1",
            "dataRoot": ".hypit-runtime",
            "credentials": {},
            "endpoints": {
                "media.local": {
                    "use": "@hypit/media-local",
                    "config": {
                        "ffmpegPath": str(ffmpeg),
                        "ffprobePath": str(ffprobe),
                        "defaultConcurrency": 2,
                    },
                },
                "html.local": {
                    "use": "@hypit/provider-html-local",
                    "config": {
                        "ffmpegPath": str(shim),
                        "ffprobePath": str(ffprobe),
                        "workers": 2,
                        "defaultConcurrency": 1,
                    },
                },
            },
            "bindings": {},
        },
    )


def build(
    variant: str,
    output: Path,
    inputs: dict[str, Path],
    hypit: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> dict:
    directory = output / variant
    write_run(directory, variant, inputs)
    write_runtime(directory, ffmpeg, ffprobe)
    profile = ["--runtime", "runtime.json"]
    roots: list[object] = []
    for folder in sorted({path.parent for path in inputs.values()}):
        roots += ["--asset-root", folder]
    version = R10_NATIVE.cli(hypit, directory, "version", "version")
    plan = R10_NATIVE.cli(
        hypit, directory, "plan", "plan", "ad.svrun", *profile, *roots
    )
    if not plan["ok"] or plan["providerRequestCount"] or plan["unresolvedRequestCount"]:
        raise RuntimeError(f"invalid native plan for {variant}")
    if any(
        item.get("endpoint") not in R10_NATIVE.LOCAL_ENDPOINTS
        for item in plan["providers"]
    ):
        raise RuntimeError(f"non-local provider in {variant}")
    result = R10_NATIVE.cli(
        hypit,
        directory,
        "build",
        "build",
        "ad.svrun",
        *profile,
        *roots,
        "--title",
        f"H3 half-second card {variant}",
        "--follow",
        "--max-wait-ms",
        "300000",
        timeout=330,
    )
    record = result["build"]
    if record["result"]["state"] != "complete":
        raise RuntimeError(f"native build did not complete for {variant}")
    execution = R10_NATIVE.cli(
        hypit,
        directory,
        "execution",
        "logs",
        record["id"],
        *profile,
        "--lines",
        "2000",
    )
    if execution["omittedRecords"]:
        raise RuntimeError(f"execution log incomplete for {variant}")
    completed = [item for item in execution["records"] if item["kind"] == "completed"]
    if len(completed) != plan["localRequestCount"]:
        raise RuntimeError(f"completed operation count differs from plan for {variant}")
    R10_NATIVE.cli(
        hypit,
        directory,
        "get",
        "get",
        record["id"],
        "--output",
        TARGET,
        "--to",
        "final.mp4",
    )
    if R10_NATIVE.count_pngs(directory / "browser.pngstream") != 420:
        raise RuntimeError(f"browser capture is not 420 frames for {variant}")
    media = R10_NATIVE.probe(ffprobe, directory / "final.mp4")
    video = next(item for item in media["streams"] if item["codec_type"] == "video")
    audio = next(item for item in media["streams"] if item["codec_type"] == "audio")
    if int(video["nb_frames"]) != 420 or video["r_frame_rate"] != "24/1":
        raise RuntimeError(f"final video layout differs for {variant}")
    receipt = {
        "variant": variant,
        "hypit_version": version["version"],
        "design_sha256": R10_NATIVE.digest(HERE / "design.json"),
        "frozen_svml_sha256": R10_NATIVE.digest(TEMPLATE / "ad.svml"),
        "run_svml_sha256": R10_NATIVE.digest(directory / "ad.svml"),
        "svrun_sha256": R10_NATIVE.digest(directory / "ad.svrun"),
        "source_bindings_sha256": R10_NATIVE.digest(directory / "source-bindings.json"),
        "plan": {
            "choice_count": plan["choiceCount"],
            "local_request_count": plan["localRequestCount"],
            "provider_request_count": plan["providerRequestCount"],
            "unresolved_request_count": plan["unresolvedRequestCount"],
        },
        "completed_local_operations": len(completed),
        "build_id": record["id"],
        "browser_png_frames": 420,
        "browser_pngstream_sha256": R10_NATIVE.digest(directory / "browser.pngstream"),
        "native_encode_argv_sha256": R10_NATIVE.digest(
            directory / "native-encode-argv.json"
        ),
        "final": {
            "path": "final.mp4",
            "sha256": R10_NATIVE.digest(directory / "final.mp4"),
            "video_frames": int(video["nb_frames"]),
            "video_rate": video["r_frame_rate"],
            "duration": float(video["duration"]),
            "audio_codec": audio["codec_name"],
            "audio_rate": int(audio["sample_rate"]),
            "audio_channels": audio["channels"],
        },
    }
    R10_NATIVE.save_json(directory / "receipt.json", receipt)
    return receipt


def pcm_hash(ffmpeg: Path, path: Path) -> dict:
    result = subprocess.run(
        [
            str(ffmpeg),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return {
        "sha256": __import__("hashlib").sha256(result.stdout).hexdigest(),
        "bytes": len(result.stdout),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hypit", default="/tmp/h3-hypit-component-runtime/node_modules/.bin/hypit"
    )
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/native")
    args = parser.parse_args()
    hypit = R10_NATIVE.executable(args.hypit, "hypit")
    ffmpeg = R10_NATIVE.executable(args.ffmpeg, "ffmpeg")
    ffprobe = R10_NATIVE.executable(args.ffprobe, "ffprobe")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    design = json.loads((HERE / "design.json").read_text())
    if design["status"] != "svml_frozen_before_prediction_and_render":
        raise ValueError("design was not frozen before rendering")
    inputs = sources()
    expected = design["fixed_inputs"]
    for name, key in (
        ("opening", "opening_sha256"),
        ("river", "river_sha256"),
        ("red-tail", "red_tail_sha256"),
        ("blue-tail", "blue_tail_sha256"),
    ):
        if R10_NATIVE.digest(inputs[name]) != expected[key]:
            raise ValueError(f"frozen source changed: {name}")
    started = time.monotonic()
    receipts = [
        build(item, output, inputs, hypit, ffmpeg, ffprobe) for item in VARIANTS
    ]
    audio = {item: pcm_hash(ffmpeg, output / item / "final.mp4") for item in VARIANTS}
    if audio["red-tail"] != audio["blue-tail"]:
        raise ValueError("formal variants did not preserve identical decoded PCM")
    R10_NATIVE.save_json(
        output / "summary.json",
        {
            "experiment_id": design["experiment_id"],
            "status": "native_builds_complete_after_prediction_freeze",
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "frozen_svml_sha256": R10_NATIVE.digest(TEMPLATE / "ad.svml"),
            "variants": receipts,
            "pcm_s16le": audio,
            "pcm_identical": True,
            "added_h3_calls": 0,
        },
    )


if __name__ == "__main__":
    main()
