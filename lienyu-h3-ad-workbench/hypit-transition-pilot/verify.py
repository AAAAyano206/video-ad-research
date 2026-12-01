#!/usr/bin/env python3
"""Verify native artifacts without rebuilding them."""

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = ("red-tail", "blue-tail")


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def png_hashes(path: Path) -> list[str]:
    values = []
    with path.open("rb") as source:
        while signature := source.read(8):
            if signature != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"invalid PNG signature at frame {len(values)}")
            value = hashlib.sha256(signature)
            while True:
                header = source.read(8)
                if len(header) != 8:
                    raise ValueError("truncated PNG header")
                size, kind = struct.unpack(">I4s", header)
                body = source.read(size + 4)
                if len(body) != size + 4:
                    raise ValueError("truncated PNG body")
                value.update(header + body)
                if kind == b"IEND":
                    break
            values.append(value.hexdigest())
    return values


def pcm_hash(ffmpeg: str, path: Path) -> dict:
    process = subprocess.run(
        [
            ffmpeg,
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
        "sha256": hashlib.sha256(process.stdout).hexdigest(),
        "bytes": len(process.stdout),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results/native")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    results = args.results.resolve()
    report = {"variants": {}, "cross_variant": {}}
    frame_hashes = {}
    audio = {}
    for variant in VARIANTS:
        folder = results / variant
        receipt = json.loads((folder / "receipt.json").read_text())
        if receipt["variant"] != variant or receipt["hypit_version"] != "0.3.3":
            raise ValueError(f"invalid native receipt for {variant}")
        if digest(folder / "final.mp4") != receipt["final"]["sha256"]:
            raise ValueError(f"final MP4 changed for {variant}")
        if digest(folder / "browser.pngstream") != receipt["browser_pngstream_sha256"]:
            raise ValueError(f"browser stream changed for {variant}")
        frames = png_hashes(folder / "browser.pngstream")
        if len(frames) != 408:
            raise ValueError(f"expected 408 browser frames for {variant}")
        plan = json.loads((folder / "plan.json").read_text())
        if (
            not plan["ok"]
            or plan["providerRequestCount"]
            or plan["unresolvedRequestCount"]
        ):
            raise ValueError(f"invalid native plan for {variant}")
        execution = json.loads((folder / "execution.json").read_text())
        if execution["omittedRecords"]:
            raise ValueError(f"execution log is incomplete for {variant}")
        completed = [
            item for item in execution["records"] if item["kind"] == "completed"
        ]
        if len(completed) != plan["localRequestCount"]:
            raise ValueError(
                f"completed operation count differs from plan for {variant}"
            )
        if any(
            item["endpoint"] not in {"media.local", "html.local"}
            for item in execution["records"]
        ):
            raise ValueError(f"non-local operation found for {variant}")
        audio[variant] = pcm_hash(args.ffmpeg, folder / "final.mp4")
        frame_hashes[variant] = frames
        report["variants"][variant] = {
            "final_sha256": receipt["final"]["sha256"],
            "browser_pngstream_sha256": receipt["browser_pngstream_sha256"],
            "browser_frames": len(frames),
            "completed_local_operations": len(completed),
            "pcm_s16le": audio[variant],
        }
    changed = [
        index
        for index, (red, blue) in enumerate(
            zip(frame_hashes["red-tail"], frame_hashes["blue-tail"], strict=True)
        )
        if red != blue
    ]
    report["cross_variant"] = {
        "pcm_identical": audio["red-tail"] == audio["blue-tail"],
        "browser_identical_frames": 408 - len(changed),
        "browser_changed_frames": len(changed),
        "browser_first_changed_frame": min(changed, default=None),
        "browser_last_changed_frame": max(changed, default=None),
    }
    if not report["cross_variant"]["pcm_identical"]:
        raise ValueError("the two native outputs do not have identical decoded PCM")
    (results / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report["cross_variant"], ensure_ascii=False))


if __name__ == "__main__":
    main()
