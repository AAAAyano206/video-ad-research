"""Render all paint masks with the original R3 postprocessor and check the archived delivery."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def content_hash(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stream_hash(path, stream, encoder):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", stream]
    command += (
        ["-pix_fmt", "rgb24", "-c:v", encoder]
        if stream == "0:v:0"
        else ["-c:a", encoder]
    )
    command += ["-f", "hash", "-hash", "sha256", "-"]
    return subprocess.check_output(command, text=True).strip()


def run(args):
    sys.path.insert(0, str(args.r2))
    import paint_parts
    import paint_v2

    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.design.read_text())["cases"]
    report = {
        "programs": {
            p: content_hash(args.r2 / p) for p in ("paint_parts.py", "paint_v2.py")
        },
        "runner": content_hash(Path(__file__)),
        "design": content_hash(args.design),
        "encoder": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "cases": {},
    }
    for case in cases:
        exp_mask = args.inputs / case / "masks.npz"
        archive = args.cohort / "results/runs" / f"{case}--annotated"
        src = args.cohort / "source-only" / case / "source.mp4"
        if not src.exists():
            src = args.cohort / "results/runs" / f"{case}--base" / "video.mp4"
        archive_mask = args.cohort / "masks" / case / "revised.npz"
        original = json.loads((archive / "receipt.json").read_text())
        assert original["source_sha256"] == content_hash(src)
        assert original["mask_input_sha256"] == content_hash(archive_mask)
        frozen_rules = json.loads((archive_mask.parent / "receipt.json").read_text())[
            "rules"
        ]
        for program, digest in report["programs"].items():
            assert frozen_rules[program] == digest
        source_frames, rate = paint_parts.decode(src)
        assert len(source_frames) == 144 and rate.numerator == 24 * rate.denominator
        source_pcm = stream_hash(src, "0:a:0", "pcm_s16le")
        archive_frames, arate = paint_parts.decode(archive / "video.mp4")
        assert arate == rate and len(archive_frames) == 144
        archive_rgb = stream_hash(archive / "video.mp4", "0:v:0", "rawvideo")
        base_image = None
        rows = {}
        with (
            np.load(exp_mask, allow_pickle=False) as proposed,
            np.load(archive_mask, allow_pickle=False) as locked,
        ):
            base_paint = proposed["baseline_paint"].astype(bool)
            assert np.array_equal(base_paint, locked["paint"]) and np.array_equal(
                proposed["frozen_protected"], locked["protected"]
            )
            for arm, field in (
                ("B0", None),
                ("F", "added_reflection"),
                ("N", "added_control"),
            ):
                extra = (
                    np.zeros_like(base_paint)
                    if field is None
                    else proposed[field].astype(bool)
                )
                enabled = base_paint | extra
                protected = locked["protected"].astype(bool) & ~extra
                out = root / case / arm
                out.mkdir(parents=True, exist_ok=True)
                changed_frames, changed_pixels = paint_v2.render(
                    src,
                    source_frames,
                    {"paint": enabled, "protected": protected},
                    rate,
                    original["target_hue"],
                    out,
                )
                file = out / "video.mp4"
                paint_v2.check_encoded_video(source_frames, rate, file)
                frames, frame_rate = paint_parts.decode(file)
                pcm = stream_hash(file, "0:a:0", "pcm_s16le")
                rgb = stream_hash(file, "0:v:0", "rawvideo")
                assert (
                    pcm == source_pcm
                    and frame_rate == rate
                    and len(frames) == len(archive_frames)
                )
                if arm == "B0":
                    assert (
                        int(original["changed_pixels_before_encode"]) == changed_pixels
                    )
                    base_image = frames
                same_as_base_frames = sum(
                    np.array_equal(a, b) for a, b in zip(base_image, frames)
                )
                same_as_archive_frames = sum(
                    np.array_equal(a, b) for a, b in zip(archive_frames, frames)
                )
                rows[arm] = {
                    "preencode_edited_frames_vs_source": changed_frames,
                    "preencode_edited_pixels_vs_source": changed_pixels,
                    "decoded_frames_identical_to_archive": same_as_archive_frames,
                    "decoded_frames_identical_to_B0": same_as_base_frames,
                    "rgb24_identical_to_archive": rgb == archive_rgb,
                    "source_audio_identical": pcm == source_pcm,
                    "rgb24_sha": rgb,
                    "pcm_s16le_sha": pcm,
                    "sha256": content_hash(file),
                }
            assert (
                rows["B0"]["decoded_frames_identical_to_archive"] == 144
                and rows["B0"]["rgb24_identical_to_archive"]
            )
        report["cases"][case] = {
            "source_sha256": content_hash(src),
            "source_pcm_sha": source_pcm,
            "input_mask_sha256": content_hash(exp_mask),
            "archive_rgb24_sha": archive_rgb,
            "archive_mp4_sha": content_hash(archive / "video.mp4"),
            "renders": rows,
        }
        print(
            case,
            [v["decoded_frames_identical_to_B0"] for v in rows.values()],
            flush=True,
        )
    (root / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r2", "cohort", "inputs", "out", "design"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
