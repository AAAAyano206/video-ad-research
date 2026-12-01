#!/usr/bin/env python3
"""Audit native Hypit reuse and produce a hard-cut, per-shot export comparison."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
WIDTH, HEIGHT = 768, 432
FPS, FRAMES_PER_SHOT, SHOTS = 24, 144, 3
TOTAL_FRAMES = FRAMES_PER_SHOT * SHOTS


def run(argv: list[object], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def relative(path: Path) -> str:
    root = HERE.parents[1]
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


def require_native_build(root: Path, role: str) -> dict[str, Path]:
    files = {
        "video": root / "exports" / f"{role}.mp4",
        "png_stream": root / "captures" / role / "browser.pngstream",
        "encoder_args": root / "captures" / role / "native-encode-argv.json",
        "receipt": root / "receipts" / f"{role}.json",
    }
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise ValueError(f"{root}/{role} lacks required evidence: {', '.join(missing)}")
    return files


def frame_hashes(ffmpeg: str, path: Path, *, png_stream: bool = False) -> list[str]:
    input_options: list[object] = []
    if png_stream:
        input_options = ["-f", "image2pipe", "-framerate", FPS, "-vcodec", "png"]
    output = run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            *input_options,
            "-i",
            path,
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ],
        stdout=subprocess.PIPE,
    ).stdout.decode()
    hashes = [
        line.split(",")[-1].strip()
        for line in output.splitlines()
        if line and not line.startswith("#")
    ]
    if len(hashes) != TOTAL_FRAMES:
        raise ValueError(f"{path} decoded {len(hashes)} frames; expected {TOTAL_FRAMES}")
    return hashes


def compare_frames(reference: list[str], candidate: list[str]) -> dict[str, object]:
    if len(reference) != len(candidate):
        raise ValueError("frame-count mismatch")
    changed = [index for index, pair in enumerate(zip(reference, candidate)) if pair[0] != pair[1]]
    identical = [
        FRAMES_PER_SHOT
        - sum(start <= index < start + FRAMES_PER_SHOT for index in changed)
        for start in range(0, TOTAL_FRAMES, FRAMES_PER_SHOT)
    ]
    return {
        "identical_frames_by_shot": identical,
        "changed_frames_by_shot": [FRAMES_PER_SHOT - value for value in identical],
        "all_identical_frames": TOTAL_FRAMES - len(changed),
    }


def stream_hash(ffmpeg: str, path: Path, kind: str) -> dict[str, object]:
    if kind == "video":
        mapping = ["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"]
        sample_bytes = WIDTH * HEIGHT * 3
    elif kind == "audio":
        mapping = ["-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le"]
        sample_bytes = 4
    else:
        raise ValueError(kind)
    payload = run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", path, *mapping, "-"],
        stdout=subprocess.PIPE,
    ).stdout
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "units": len(payload) // sample_bytes,
        "unit": "rgb_frames" if kind == "video" else "stereo_sample_frames",
    }


def media_info(ffprobe: str, path: Path) -> dict[str, object]:
    data = json.loads(
        run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                path,
            ],
            stdout=subprocess.PIPE,
        ).stdout
    )
    video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in data["streams"] if stream["codec_type"] == "audio")
    timestamps = run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "csv=p=0",
            path,
        ],
        stdout=subprocess.PIPE,
    ).stdout.decode()
    pts = [int(line.split(",")[0]) for line in timestamps.splitlines() if line.strip()]
    time_base = Fraction(video["time_base"])
    on_grid = len(pts) == TOTAL_FRAMES and all(
        Fraction(timestamp) * time_base == Fraction(index, FPS)
        for index, timestamp in enumerate(pts)
    )
    duration = float(video.get("duration") or data["format"]["duration"])
    audio_duration = float(audio.get("duration") or data["format"]["duration"])
    return {
        "video_codec": video["codec_name"],
        "audio_codec": audio["codec_name"],
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": video["r_frame_rate"],
        "frames": int(video.get("nb_frames", len(pts))),
        "duration_s": duration,
        "audio_duration_s": audio_duration,
        "audio_rate": int(audio["sample_rate"]),
        "audio_channels": int(audio["channels"]),
        "timestamps_on_24fps_grid": on_grid,
    }


def split_png_stream(source: Path, output: Path) -> list[Path]:
    targets = [output / f"shot-{number}.pngstream" for number in range(1, SHOTS + 1)]
    count = 0
    with source.open("rb") as stream:
        for target in targets:
            with target.open("wb") as destination:
                for _ in range(FRAMES_PER_SHOT):
                    signature = stream.read(8)
                    if signature != b"\x89PNG\r\n\x1a\n":
                        raise ValueError(f"invalid PNG boundary at frame {count} in {source}")
                    destination.write(signature)
                    while True:
                        header = stream.read(8)
                        if len(header) != 8:
                            raise ValueError(f"truncated PNG header in {source}")
                        size, kind = struct.unpack(">I4s", header)
                        body = stream.read(size + 4)
                        if len(body) != size + 4:
                            raise ValueError(f"truncated PNG body in {source}")
                        destination.write(header + body)
                        if kind == b"IEND":
                            break
                    count += 1
        if stream.read(1):
            raise ValueError(f"extra frames after {TOTAL_FRAMES} in {source}")
    return targets


def encode_segmented(
    ffmpeg: str,
    native_args_path: Path,
    png_stream: Path,
    native_video: Path,
    work: Path,
    destination: Path,
) -> list[Path]:
    work.mkdir(parents=True)
    streams = split_png_stream(png_stream, work)
    native_args = list(read_json(native_args_path))
    if "-i" not in native_args or "-frames:v" not in native_args:
        raise ValueError(f"unexpected native encoder arguments: {native_args_path}")
    parts = []
    for index, stream in enumerate(streams, 1):
        args = list(native_args)
        args[args.index("-i") + 1] = str(stream)
        args[args.index("-frames:v") + 1] = str(FRAMES_PER_SHOT)
        part = work / f"part-{index}.mp4"
        args[-1] = str(part)
        run([ffmpeg, *args])
        parts.append(part)
    concat = work / "parts.txt"
    concat.write_text(
        "".join(f"file '{part.name}'\n" for part in parts), encoding="utf-8"
    )
    run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            concat,
            "-i",
            native_video,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            destination,
        ]
    )
    return parts


def rgb_frame(ffmpeg: str, path: Path, frame: int) -> np.ndarray:
    payload = run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    expected = WIDTH * HEIGHT * 3
    if len(payload) != expected:
        raise ValueError(f"could not extract frame {frame} from {path}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise ValueError("Chinese report font is unavailable")


def comparison_figure(
    ffmpeg: str,
    baseline: Path,
    variant: Path,
    comparisons: dict[str, dict[str, object]],
    control_matches: int,
    audio_equal: bool,
    output: Path,
) -> None:
    canvas = Image.new("RGB", (1500, 860), "white")
    draw = ImageDraw.Draw(canvas)
    ink, green, orange, shade = "#17394A", "#007A78", "#C36A32", "#F2F5F6"
    draw.text((22, 18), "Hypit 局部重算与逐镜隔离核验", font=font(34), fill=ink)
    draw.text(
        (22, 65),
        "同一 18 秒模板只更换收尾镜头。上排为基线，下排为变体，均取各镜头中点。",
        font=font(22),
        fill=ink,
    )
    frames = [72, 216, 360]
    labels = ["开场车（复用）", "河景插镜（复用）", "收尾车（H3 新素材）"]
    for column, (frame, label) in enumerate(zip(frames, labels)):
        x = 20 + column * 493
        draw.text((x + 235, 108), label, font=font(24), fill=ink, anchor="mt")
        for row, (video, row_label) in enumerate(((baseline, "基线"), (variant, "变体"))):
            image = Image.fromarray(rgb_frame(ffmpeg, video, frame)).resize(
                (460, 259), Image.Resampling.LANCZOS
            )
            y = 145 + row * 278
            canvas.paste(image, (x + 18, y))
            draw.rectangle((x + 18, y, x + 86, y + 33), fill="white")
            draw.text((x + 27, y + 4), row_label, font=font(19), fill=ink)
    table_y = 704
    draw.rectangle((15, table_y - 18, 1485, 850), fill=shade)
    rows = [
        ("送入编码器前", comparisons["browser"]["identical_frames_by_shot"]),
        ("Hypit 连续 H.264", comparisons["native"]["identical_frames_by_shot"]),
        ("逐镜独立编码", comparisons["segmented"]["identical_frames_by_shot"]),
    ]
    for row, (label, values) in enumerate(rows):
        y = table_y + row * 32
        draw.text((25, y), label, font=font(21), fill=ink)
        draw.text(
            (300, y),
            "   ".join(f"镜头 {index + 1}  {value}/144" for index, value in enumerate(values)),
            font=font(21),
            fill=green if values[:2] == [144, 144] else orange,
        )
    summary = f"全量构建与复用构建：{control_matches}/432 帧一致    完整 PCM：{'一致' if audio_equal else '不一致'}"
    draw.text((900, 814), summary, font=font(19), fill=green if audio_equal else orange)
    canvas.save(output, quality=94)


def build_record(files: dict[str, Path]) -> dict[str, object]:
    receipt = read_json(files["receipt"])
    return {
        "video_path": relative(files["video"]),
        "capture_directory": relative(files["png_stream"].parent),
        "receipt_path": relative(files["receipt"]),
        "files": {name: sha256(path) for name, path in files.items()},
        "build_id": receipt.get("build_id"),
        "executed_local_operations": len(receipt.get("executed_local_operations", [])),
        "hypit_h3_calls": receipt.get("hypit_h3_calls"),
    }


def audit(args: argparse.Namespace) -> dict[str, object]:
    inputs = {
        "baseline": require_native_build(args.native_dir, "baseline"),
        "variant_full": require_native_build(args.native_dir, "cold"),
        "variant_reuse": require_native_build(args.native_dir, "reuse"),
    }
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError(f"preserve existing evidence and choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".audit-", dir=output.parent) as temporary:
        stage = Path(temporary)
        exports = stage / "exports"
        exports.mkdir()
        part_hashes: dict[str, list[str]] = {}
        for role in ("baseline", "variant_reuse"):
            files = inputs[role]
            parts = encode_segmented(
                args.ffmpeg,
                files["encoder_args"],
                files["png_stream"],
                files["video"],
                stage / role,
                exports / f"{role}.mp4",
            )
            part_hashes[role] = [sha256(path) for path in parts]

        hashes: dict[str, dict[str, list[str]]] = {}
        for role in inputs:
            files = inputs[role]
            hashes[role] = {
                "browser": frame_hashes(args.ffmpeg, files["png_stream"], png_stream=True),
                "native": frame_hashes(args.ffmpeg, files["video"]),
            }
        hashes["baseline"]["segmented"] = frame_hashes(
            args.ffmpeg, exports / "baseline.mp4"
        )
        hashes["variant_reuse"]["segmented"] = frame_hashes(
            args.ffmpeg, exports / "variant_reuse.mp4"
        )
        comparisons = {
            stage_name: compare_frames(
                hashes["baseline"][stage_name], hashes["variant_reuse"][stage_name]
            )
            for stage_name in ("browser", "native", "segmented")
        }
        full_vs_reuse = {
            stage_name: compare_frames(
                hashes["variant_full"][stage_name],
                hashes["variant_reuse"][stage_name],
            )
            for stage_name in ("browser", "native")
        }

        media = {
            role: media_info(args.ffprobe, files["video"])
            for role, files in inputs.items()
        }
        media.update(
            {
                "segmented_baseline": media_info(args.ffprobe, exports / "baseline.mp4"),
                "segmented_variant": media_info(args.ffprobe, exports / "variant_reuse.mp4"),
            }
        )
        audio = {
            role: stream_hash(args.ffmpeg, files["video"], "audio")
            for role, files in inputs.items()
        }
        audio.update(
            {
                "segmented_baseline": stream_hash(
                    args.ffmpeg, exports / "baseline.mp4", "audio"
                ),
                "segmented_variant": stream_hash(
                    args.ffmpeg, exports / "variant_reuse.mp4", "audio"
                ),
            }
        )
        audio_equal = len({record["sha256"] for record in audio.values()}) == 1
        control_matches = full_vs_reuse["native"]["all_identical_frames"]

        checks = {
            "only_closing_shot_changed_before_encoding": comparisons["browser"][
                "identical_frames_by_shot"
            ][:2]
            == [FRAMES_PER_SHOT, FRAMES_PER_SHOT]
            and comparisons["browser"]["identical_frames_by_shot"][2]
            < FRAMES_PER_SHOT,
            "full_and_reuse_builds_have_same_browser_frames": full_vs_reuse["browser"][
                "all_identical_frames"
            ]
            == TOTAL_FRAMES,
            "full_and_reuse_builds_have_same_decoded_video": control_matches
            == TOTAL_FRAMES,
            "segmented_export_preserves_reused_shots": comparisons["segmented"][
                "identical_frames_by_shot"
            ][:2]
            == [FRAMES_PER_SHOT, FRAMES_PER_SHOT],
            "segmented_export_keeps_closing_change": comparisons["segmented"][
                "identical_frames_by_shot"
            ][2]
            < FRAMES_PER_SHOT,
            "decoded_pcm_preserved_everywhere": audio_equal,
            "all_outputs_are_18s_432_frames_on_grid": all(
                record["video_codec"] == "h264"
                and record["audio_codec"] == "aac"
                and record["width"] == WIDTH
                and record["height"] == HEIGHT
                and record["frames"] == TOTAL_FRAMES
                and record["fps"] == f"{FPS}/1"
                and abs(record["duration_s"] - TOTAL_FRAMES / FPS) < 0.0001
                and abs(record["audio_duration_s"] - TOTAL_FRAMES / FPS) < 0.0001
                and record["audio_rate"] == 48000
                and record["audio_channels"] == 2
                and record["timestamps_on_24fps_grid"]
                for record in media.values()
            ),
        }
        status = "passed" if all(checks.values()) else "failed"
        comparison_figure(
            args.ffmpeg,
            exports / "baseline.mp4",
            exports / "variant_reuse.mp4",
            comparisons,
            control_matches,
            audio_equal,
            stage / "comparison.jpg",
        )
        shutil.rmtree(stage / "baseline")
        shutil.rmtree(stage / "variant_reuse")
        result = {
            "status": status,
            "scope": "one 18-second three-shot hard-cut template; only the closing shot changes",
            "measurement": {
                "frame_unit": "decoded RGB24 frame",
                "audio_unit": "decoded stereo PCM s16le sample frame",
                "native": "Hypit whole-timeline H.264 export",
                "segmented": "same captured Hypit browser pixels, each shot encoded independently then stream-concatenated",
            },
            "inputs": {role: build_record(files) for role, files in inputs.items()},
            "comparisons_vs_baseline": comparisons,
            "full_vs_reused_variant": full_vs_reuse,
            "part_file_sha256": part_hashes,
            "media": media,
            "audio": audio,
            "checks": checks,
            "outputs": {
                "comparison": "comparison.jpg",
                "baseline_segmented": {
                    "path": "exports/baseline.mp4",
                    "sha256": sha256(exports / "baseline.mp4"),
                },
                "variant_segmented": {
                    "path": "exports/variant_reuse.mp4",
                    "sha256": sha256(exports / "variant_reuse.mp4"),
                },
            },
            "boundary": "hard cuts only; transitions, cross-shot layers and mixed audio envelopes were not tested",
        }
        write_json(stage / "receipt.json", result)
        with gzip.open(stage / "frame-hashes.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(hashes, stream)
        stage.rename(output)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=RESULTS / "native")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "audit")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    args = parser.parse_args()
    if not args.ffmpeg or not args.ffprobe:
        parser.error("ffmpeg and ffprobe are required")
    return args


if __name__ == "__main__":
    result = audit(parse_args())
    print(json.dumps({"status": result["status"], "checks": result["checks"]}, ensure_ascii=False, indent=2))
