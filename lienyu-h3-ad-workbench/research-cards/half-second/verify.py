#!/usr/bin/env python3
"""Verify the fresh half-second native outputs without rebuilding them."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
R10 = BENCH / "hypit-transition-pilot"
VARIANTS = ("red-tail", "blue-tail")


def helper():
    spec = importlib.util.spec_from_file_location("h3_r10_verify", R10 / "verify.py")
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the round-10 verifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R10_VERIFY = helper()


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results/native")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    results = args.results.resolve()
    frame_hashes = {}
    audio = {}
    report = {"variants": {}, "cross_variant": {}}
    frozen_svml = digest(HERE / "template/ad.svml")
    for variant in VARIANTS:
        folder = results / variant
        receipt = json.loads((folder / "receipt.json").read_text())
        if (
            receipt["hypit_version"] != "0.3.3"
            or receipt["frozen_svml_sha256"] != frozen_svml
        ):
            raise ValueError(f"wrong native version or SVML for {variant}")
        if digest(folder / "final.mp4") != receipt["final"]["sha256"]:
            raise ValueError(f"final file changed for {variant}")
        if digest(folder / "browser.pngstream") != receipt["browser_pngstream_sha256"]:
            raise ValueError(f"browser stream changed for {variant}")
        frames = R10_VERIFY.png_hashes(folder / "browser.pngstream")
        if len(frames) != 420:
            raise ValueError(f"browser stream is not 420 frames for {variant}")
        plan = json.loads((folder / "plan.json").read_text())
        execution = json.loads((folder / "execution.json").read_text())
        if (
            not plan["ok"]
            or plan["providerRequestCount"]
            or plan["unresolvedRequestCount"]
        ):
            raise ValueError(f"invalid native plan for {variant}")
        if execution["omittedRecords"]:
            raise ValueError(f"incomplete execution log for {variant}")
        completed = [
            item for item in execution["records"] if item["kind"] == "completed"
        ]
        if len(completed) != plan["localRequestCount"]:
            raise ValueError(f"operation count differs from plan for {variant}")
        if any(
            item["endpoint"] not in {"media.local", "html.local"}
            for item in execution["records"]
        ):
            raise ValueError(f"non-local execution found for {variant}")
        frame_hashes[variant] = frames
        audio[variant] = R10_VERIFY.pcm_hash(args.ffmpeg, folder / "final.mp4")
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
        "browser_identical_frames": 420 - len(changed),
        "browser_changed_frames": len(changed),
        "browser_first_changed_frame": min(changed, default=None),
        "browser_last_changed_frame": max(changed, default=None),
        "changed_indices": changed,
    }
    if not report["cross_variant"]["pcm_identical"]:
        raise ValueError("the two native outputs have different decoded PCM")
    (results / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report["cross_variant"], ensure_ascii=False))


if __name__ == "__main__":
    main()
