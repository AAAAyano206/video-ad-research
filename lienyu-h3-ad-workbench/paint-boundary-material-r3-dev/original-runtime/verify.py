#!/usr/bin/env python3
"""Verify the downloaded original-runtime media against its frozen receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_hash(path: Path, stream: str, encoder: str) -> str:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", stream]
    command += (
        ["-pix_fmt", "rgb24", "-c:v", encoder]
        if stream == "0:v:0"
        else ["-c:a", encoder]
    )
    command += ["-f", "hash", "-hash", "sha256", "-"]
    return subprocess.check_output(command, text=True).strip()


def media_info(path: Path) -> dict:
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    video = next(item for item in data["streams"] if item["codec_type"] == "video")
    audio = next(item for item in data["streams"] if item["codec_type"] == "audio")
    result = {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": video["avg_frame_rate"],
        "frames": int(video["nb_frames"]),
        "audio_channels": int(audio["channels"]),
        "audio_sample_rate": int(audio["sample_rate"]),
        "duration_s": float(data["format"]["duration"]),
    }
    if (
        result["width"],
        result["height"],
        result["fps"],
        result["frames"],
        result["audio_channels"],
    ) != (384, 256, "24/1", 144, 2):
        raise ValueError(f"unexpected final-media layout: {path}")
    return result


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def verify(args: argparse.Namespace) -> None:
    receipt_path = args.results / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    cases = {}
    for case, data in receipt["cases"].items():
        source = args.cohort / "source-only" / case / "source.mp4"
        if not source.is_file():
            source = args.cohort / "results/runs" / f"{case}--base" / "video.mp4"
        source_pcm = stream_hash(source, "0:a:0", "pcm_s16le")
        rows = {}
        for arm in ("F", "F-plus-boundary"):
            video = args.results / case / arm / "video.mp4"
            expected = data["renders"][arm]
            actual_sha = sha256(video)
            rgb = stream_hash(video, "0:v:0", "rawvideo")
            pcm = stream_hash(video, "0:a:0", "pcm_s16le")
            if actual_sha != expected["video_sha256"] or pcm != source_pcm:
                raise ValueError(f"downloaded final media differs: {video}")
            rows[arm] = {
                "video": str(video.relative_to(args.results.parent)),
                "video_sha256": actual_sha,
                "local_decoder_rgb24_sha256": rgb,
                "local_decoder_pcm_s16le_sha256": pcm,
                "original_ffmpeg_4_2_rgb24_sha256": expected["rgb24_sha256"],
                "original_ffmpeg_4_2_pcm_s16le_sha256": expected["pcm_s16le_sha256"],
                "local_source_audio_identical": True,
                "media": media_info(video),
            }
        saved_f = args.previous / case / "F" / "video.mp4"
        if sha256(saved_f) != rows["F"]["video_sha256"]:
            raise ValueError(f"downloaded F is not byte-identical to round 08: {case}")
        cases[case] = {
            "source": str(source),
            "source_sha256": sha256(source),
            "source_pcm_s16le_sha256": source_pcm,
            "round_08_f_byte_identical": True,
            "renders": rows,
        }
    write_json(
        args.output,
        {
            "status": "passed",
            "scope": "downloaded final MP4 integrity, decoded RGB/PCM hashes, media layout, and round-08 F byte reproduction",
            "decoder_note": "MP4 SHA-256 is checked across hosts. Decoded stream hashes are recorded separately because local FFmpeg and original FFmpeg 4.2 can decode or color-convert the same compressed bytes differently; PCM equality is evaluated within each decoder version.",
            "local_ffmpeg": subprocess.check_output(
                ["ffmpeg", "-version"], text=True
            ).splitlines()[0],
            "receipt_sha256": sha256(receipt_path),
            "figure_sha256": sha256(args.figure),
            "verifier_sha256": sha256(Path(__file__)),
            "cases": cases,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args)


if __name__ == "__main__":
    main()
