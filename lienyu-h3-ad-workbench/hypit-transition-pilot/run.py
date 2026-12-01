#!/usr/bin/env python3
"""Build two native Hypit dissolves and retain their pre-encode browser frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
PROJECT = BENCH.parent
TARGET = "final.video"
VARIANTS = ("red-tail", "blue-tail")
LOCAL_ENDPOINTS = {"media.local", "html.local"}


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run(command: list[object], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def executable(value: str | None, name: str) -> Path:
    selected = value or shutil.which(name)
    if selected is None:
        raise ValueError(f"Cannot find {name}")
    path = Path(shutil.which(selected) or selected).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Cannot execute {name} at {path}")
    return path


def cli(
    hypit: Path, directory: Path, label: str, *arguments: object, timeout: int = 300
) -> dict:
    process = subprocess.run(
        [str(hypit), *map(str, arguments), "--json"],
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    (directory / f"{label}.json").write_text(process.stdout)
    if process.stderr:
        (directory / f"{label}.log").write_text(process.stderr)
    try:
        value = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Hypit {label} returned invalid JSON") from error
    if process.returncode:
        raise RuntimeError(f"Hypit {label} failed: {value}")
    return value


def source_paths() -> dict[str, Path]:
    return {
        "opening": BENCH / "r2/results/runs/concrete-studio-12102--base/video.mp4",
        "river": BENCH / "results/runs/river-insert--base/video.mp4",
        "red-tail": BENCH / "r2/results/runs/dusk-service-bay-12104--base/video.mp4",
        "blue-tail": BENCH
        / "r2/results/runs/dusk-service-bay-12104--annotated/video.mp4",
        "audio": BENCH / "hypit-component-pilot/results/red-red/final.mp4",
    }


def probe(ffprobe: Path, path: Path) -> dict:
    result = run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def write_project(
    directory: Path,
    variant: str,
    sources: dict[str, Path],
    ffmpeg: Path,
    ffprobe: Path,
) -> None:
    directory.mkdir(parents=True)
    design = json.loads((HERE / "design.json").read_text())
    assert design["total_frames"] == 408 and design["fps"] == 24
    declarations = "\n".join(
        f'  <h3:TextVideo id="{name}" prompt={{slot-note}} duration="15" aspect-ratio="16:9"/>\n'
        f'  <mediaop:Normalize id="{name}-media" source={{{name}.video}} clock={{clock}} '
        'video="primary-moving" audio="none" span-authority="video"/>'
        for name in ("opening", "river", "tail")
    )
    svml = f"""<?svml using="@hypit/markup@1"?>
<svml>
  <import as="text" from="@hypit/text@1"/>
  <import as="h3" from="@hypit/minimax-h3@1"/>
  <import as="time" from="@hypit/timeline-author@1"/>
  <import as="space" from="@hypit/spatial@1"/>
  <import as="mediaop" from="@hypit/media-operations@1"/>
  <import as="visual" from="@hypit/visual-track@1"/>
  <import as="audio" from="@hypit/audio-track@1"/>
  <import as="film" from="@hypit/film@1"/>
  <import as="html" from="@hypit/html-video@1"/>
  <import as="look" source="./look.svs"/>
  <text:Value id="slot-note">External H3 shot supplied by the Run.</text:Value>
  <time:Clock id="clock" frame-rate="24"/>
{declarations}
  <h3:TextVideo id="soundtrack" prompt={{slot-note}} duration="15" aspect-ratio="16:9"/>
  <mediaop:Normalize id="soundtrack-media" source={{soundtrack.video}} clock={{clock}}
    video="none" audio="default" span-authority="audio"/>
  <time:Timeline id="cut" clock={{clock}} end="408f">
    <time:Window id="opening" from="0f" for="144f"/>
    <time:Window id="river" from="144f" for="144f"/>
    <time:Window id="tail" from="264f" for="144f"/>
    <time:Window id="soundtrack" from="0f" for="408f"/>
  </time:Timeline>
  <space:Canvas id="canvas" width="768" height="432"/>
  <space:Frame id="full" within={{canvas.bounds}} left="0%" top="0%" right="100%" bottom="100%"/>
  <visual:Motion id="tail-dissolve">
    <visual:Pose at="start" opacity="0.041666666666666664" easing="linear"/>
    <visual:Pose at="23f" opacity="1"/>
    <visual:Pose at="end" opacity="1"/>
  </visual:Motion>
  <visual:Track id="picture" timeline={{cut.timeline}}>
    <visual:Clip id="opening-clip" media={{opening-media.media}} during={{cut.opening}}
      frame={{full}} fit="contain" z="0"/>
    <visual:Clip id="river-clip" media={{river-media.media}} during={{cut.river}}
      frame={{full}} fit="contain" z="0"/>
    <visual:Clip id="tail-clip" media={{tail-media.media}} during={{cut.tail}}
      frame={{full}} fit="contain" z="1" motion={{tail-dissolve}}/>
  </visual:Track>
  <audio:Track id="sound" timeline={{cut.timeline}}>
    <audio:Clip id="soundtrack-clip" source={{soundtrack-media.media}} during={{cut.soundtrack}}/>
  </audio:Track>
  <film:Film id="ad" canvas={{canvas.canvas}} timeline={{cut.timeline}} appearance={{look.film.ad}}>
    <film:Track source={{picture.visual}}/>
    <film:Track source={{sound.audio}}/>
  </film:Film>
  <html:Video id="final" composition={{ad.composition}} timeline={{cut.timeline}}/>
</svml>
"""
    (directory / "ad.svml").write_text(svml)
    (directory / "look.svs").write_text(
        '<?svml using="@hypit/recipe@1"?>\n<sheet version="1">\n'
        "  film.ad { background: #000000; }\n</sheet>\n"
    )
    run_root = ET.Element("svrun", {"version": "1"})
    ET.SubElement(run_root, "author", {"source": "./ad.svml"})
    ET.SubElement(run_root, "target", {"output": TARGET})
    bindings = {
        "opening": sources["opening"],
        "river": sources["river"],
        "tail": sources[variant],
        "soundtrack": sources["audio"],
    }
    for index, (name, path) in enumerate(bindings.items(), 1):
        file_id = f"source-{index:02}"
        ET.SubElement(
            run_root,
            "file",
            {
                "id": file_id,
                "type": "@hypit/blob@1#Blob",
                "from": os.path.relpath(path, directory),
                "media-type": "video/mp4",
            },
        )
        ET.SubElement(
            run_root, "satisfy", {"output": f"{name}.video", "candidate": file_id}
        )
    ET.indent(run_root, space="  ")
    (directory / "ad.svrun").write_text(
        '<?svml using="@hypit/markup/run@1"?>\n'
        + ET.tostring(run_root, encoding="unicode")
        + "\n"
    )
    save_json(
        directory / "package.json",
        {
            "name": "h3-hypit-transition-pilot",
            "private": True,
            "hypit": {"project": True},
        },
    )
    shim = directory / "ffmpeg-tap"
    shim.write_text(f"#!{sys.executable}\n" + (HERE / "tap.py").read_text())
    shim.chmod(0o755)
    save_json(
        directory / "tap-config.json",
        {"capture": str(directory), "ffmpeg": str(ffmpeg)},
    )
    codecs = {"ffmpegPath": str(shim), "ffprobePath": str(ffprobe)}
    save_json(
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
                    "config": {**codecs, "workers": 2, "defaultConcurrency": 1},
                },
            },
            "bindings": {},
        },
    )
    save_json(
        directory / "source-bindings.json",
        {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in bindings.items()
        },
    )


def count_pngs(path: Path) -> int:
    count = 0
    with path.open("rb") as source:
        while signature := source.read(8):
            if signature != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"invalid PNG signature at frame {count}")
            while True:
                header = source.read(8)
                if len(header) != 8:
                    raise ValueError("truncated PNG header")
                size, kind = struct.unpack(">I4s", header)
                if len(source.read(size + 4)) != size + 4:
                    raise ValueError("truncated PNG body")
                if kind == b"IEND":
                    break
            count += 1
    return count


def build_variant(
    variant: str,
    output: Path,
    sources: dict[str, Path],
    hypit: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> dict:
    directory = output / variant
    write_project(directory, variant, sources, ffmpeg, ffprobe)
    profile = ["--runtime", "runtime.json"]
    roots: list[object] = []
    for folder in sorted({path.parent for path in sources.values()}):
        roots += ["--asset-root", folder]
    version = cli(hypit, directory, "version", "version")
    plan = cli(hypit, directory, "plan", "plan", "ad.svrun", *profile, *roots)
    if (
        not plan["ok"]
        or plan["providerRequestCount"] != 0
        or plan["unresolvedRequestCount"] != 0
    ):
        raise RuntimeError("plan did not resolve exclusively to supplied media")
    if any(item.get("endpoint") not in LOCAL_ENDPOINTS for item in plan["providers"]):
        raise RuntimeError("plan includes a non-local endpoint")
    build = cli(
        hypit,
        directory,
        "build",
        "build",
        "ad.svrun",
        *profile,
        *roots,
        "--title",
        f"H3 dissolve {variant}",
        "--follow",
        "--max-wait-ms",
        "300000",
        timeout=330,
    )
    record = build["build"]
    if record["result"]["state"] != "complete":
        raise RuntimeError(f"incomplete build {record['id']}")
    execution = cli(
        hypit, directory, "execution", "logs", record["id"], *profile, "--lines", "2000"
    )
    if execution["omittedRecords"]:
        raise RuntimeError("execution log omitted records")
    cli(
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
    pngs = count_pngs(directory / "browser.pngstream")
    media = probe(ffprobe, directory / "final.mp4")
    video = next(item for item in media["streams"] if item["codec_type"] == "video")
    audio = next(item for item in media["streams"] if item["codec_type"] == "audio")
    if int(video["nb_frames"]) != 408 or video["r_frame_rate"] != "24/1":
        raise RuntimeError("native output does not contain 408 frames at 24 fps")
    if pngs != 408:
        raise RuntimeError(f"captured {pngs} PNGs instead of 408")
    receipt = {
        "variant": variant,
        "hypit_version": version["version"],
        "design_sha256": digest(HERE / "design.json"),
        "svml_sha256": digest(directory / "ad.svml"),
        "svrun_sha256": digest(directory / "ad.svrun"),
        "source_bindings_sha256": digest(directory / "source-bindings.json"),
        "plan": {
            "choice_count": plan["choiceCount"],
            "local_request_count": plan["localRequestCount"],
            "provider_request_count": plan["providerRequestCount"],
            "unresolved_request_count": plan["unresolvedRequestCount"],
        },
        "build_id": record["id"],
        "browser_png_frames": pngs,
        "browser_pngstream_sha256": digest(directory / "browser.pngstream"),
        "native_encode_argv_sha256": digest(directory / "native-encode-argv.json"),
        "final": {
            "path": "final.mp4",
            "sha256": digest(directory / "final.mp4"),
            "video_frames": int(video["nb_frames"]),
            "video_rate": video["r_frame_rate"],
            "duration": float(video["duration"]),
            "audio_codec": audio["codec_name"],
            "audio_rate": int(audio["sample_rate"]),
            "audio_channels": audio["channels"],
        },
    }
    save_json(directory / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hypit", default="/tmp/h3-hypit-component-runtime/node_modules/.bin/hypit"
    )
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/native")
    args = parser.parse_args()
    hypit = executable(args.hypit, "hypit")
    ffmpeg = executable(args.ffmpeg, "ffmpeg")
    ffprobe = executable(args.ffprobe, "ffprobe")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    sources = source_paths()
    design = json.loads((HERE / "design.json").read_text())
    expected = design["fixed_inputs"]
    for name, key in (
        ("opening", "opening_sha256"),
        ("river", "river_sha256"),
        ("red-tail", "red_tail_sha256"),
        ("blue-tail", "blue_tail_sha256"),
    ):
        if digest(sources[name]) != expected[key]:
            raise ValueError(f"frozen source changed: {name}")
    started = time.monotonic()
    receipts = [
        build_variant(item, output, sources, hypit, ffmpeg, ffprobe)
        for item in VARIANTS
    ]
    save_json(
        output / "summary.json",
        {
            "experiment_id": design["experiment_id"],
            "status": "native_builds_complete",
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "variants": receipts,
        },
    )


if __name__ == "__main__":
    main()
