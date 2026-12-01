#!/usr/bin/env python3
"""Render frozen F and boundary-expanded masks with the original R3 CPU pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ARMS = ("F", "F-plus-boundary")
REQUIRED_KEYS = {
    "previous_f_paint",
    "foreground",
    "frozen_protected",
    "glass_label",
    "wheels_label",
    "glass_ring",
    "wheels_ring",
    "strong_red",
    "near_f_paint",
    "remaining_protection",
    "added_glass",
    "added_wheels",
    "combined_paint",
}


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


def decoded_difference(
    reference: list[np.ndarray], candidate: list[np.ndarray]
) -> dict:
    if len(reference) != len(candidate):
        raise ValueError("decoded videos have different frame counts")
    changed_frames = 0
    changed_pixels = 0
    absolute_sum = 0
    channel_samples = 0
    maximum = 0
    first_changed = None
    for index, (before, after) in enumerate(zip(reference, candidate, strict=True)):
        if before.shape != after.shape:
            raise ValueError("decoded frames have different shapes")
        delta = np.abs(before.astype(np.int16) - after.astype(np.int16))
        changed = np.any(delta != 0, axis=2)
        count = int(changed.sum())
        if count:
            changed_frames += 1
            changed_pixels += count
            if first_changed is None:
                first_changed = index
        absolute_sum += int(delta.sum())
        channel_samples += int(delta.size)
        maximum = max(maximum, int(delta.max()))
    return {
        "decoded_changed_frames": changed_frames,
        "decoded_changed_pixels": changed_pixels,
        "first_changed_frame_0_based": first_changed,
        "rgb_mae_255_units": float(absolute_sum / channel_samples),
        "rgb_mae_normalized_0_to_1": float(absolute_sum / channel_samples / 255.0),
        "rgb_max_abs_255_units": maximum,
        "rgb_channel_samples": channel_samples,
    }


def scalar_hashes(saved: np.lib.npyio.NpzFile) -> dict[str, str]:
    values = {}
    for key in saved.files:
        item = saved[key]
        if "sha256" not in key or item.shape != ():
            continue
        value = item.item()
        if isinstance(value, bytes):
            value = value.decode()
        if isinstance(value, str):
            values[key] = value
    return values


def run(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.r2))
    import paint_parts
    import paint_v2

    design = json.loads(args.design.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    previous_receipt = json.loads(args.previous_receipt.read_text(encoding="utf-8"))
    cases = design["cases"]
    if set(selection["cases"]) != set(cases):
        raise ValueError("figure selection and design cover different cases")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "h3-paint-boundary-original-runtime.v1",
        "compute": "original ModelArts downstream environment; CPU-only R3 paint postprocessor; no H3/model inference",
        "python": sys.version,
        "platform": platform.platform(),
        "encoder": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "programs": {
            name: sha256(args.r2 / name) for name in ("paint_parts.py", "paint_v2.py")
        },
        "runner_sha256": sha256(Path(__file__)),
        "design_sha256": sha256(args.design),
        "selection_sha256": sha256(args.selection),
        "previous_receipt_sha256": sha256(args.previous_receipt),
        "cases": {},
    }
    for case in cases:
        mask_path = args.inputs / case / "masks.npz"
        prior_f = args.previous / case / "F" / "video.mp4"
        archive = args.cohort / "results/runs" / f"{case}--annotated"
        source = args.cohort / "source-only" / case / "source.mp4"
        if not source.is_file():
            source = args.cohort / "results/runs" / f"{case}--base" / "video.mp4"
        for path in (mask_path, prior_f, archive / "receipt.json", source):
            if not path.is_file():
                raise ValueError(f"missing frozen input: {path}")
        original = json.loads((archive / "receipt.json").read_text(encoding="utf-8"))
        if original["source_sha256"] != sha256(source):
            raise ValueError(f"source differs from the frozen R3 receipt: {case}")
        prior_expected = previous_receipt["cases"][case]["renders"]["F"]["sha256"]
        if prior_expected != sha256(prior_f):
            raise ValueError(f"saved round-08 F differs from its receipt: {case}")

        source_frames, rate = paint_parts.decode(source)
        prior_frames, prior_rate = paint_parts.decode(prior_f)
        if not (
            len(source_frames) == len(prior_frames) == 144
            and rate == prior_rate
            and rate.numerator == 24 * rate.denominator
        ):
            raise ValueError(f"unexpected source or prior-F media layout: {case}")
        source_pcm = stream_hash(source, "0:a:0", "pcm_s16le")
        prior_pcm = stream_hash(prior_f, "0:a:0", "pcm_s16le")
        if source_pcm != prior_pcm:
            raise ValueError(f"saved round-08 F did not preserve source PCM: {case}")

        with np.load(mask_path, allow_pickle=False) as saved:
            if not REQUIRED_KEYS <= set(saved.files):
                missing = sorted(REQUIRED_KEYS - set(saved.files))
                raise ValueError(f"incomplete boundary masks for {case}: {missing}")
            arrays = {key: saved[key].astype(bool) for key in REQUIRED_KEYS}
            shapes = {array.shape for array in arrays.values()}
            if len(shapes) != 1 or shapes.pop()[0] != 144:
                raise ValueError(f"boundary masks have inconsistent layouts: {case}")
            previous = arrays["previous_f_paint"]
            combined = arrays["combined_paint"]
            added_glass = arrays["added_glass"]
            added_wheels = arrays["added_wheels"]
            expected_combined = previous | added_glass | added_wheels
            if not np.array_equal(combined, expected_combined):
                raise ValueError(f"combined paint is not F plus both additions: {case}")
            if np.any(added_glass & added_wheels):
                raise ValueError(f"glass and wheels additions overlap: {case}")
            if np.any((added_glass | added_wheels) & arrays["remaining_protection"]):
                raise ValueError(f"new additions overlap remaining protection: {case}")
            if selection["cases"][case]["mask_sha256"] != sha256(mask_path):
                raise ValueError(
                    f"figure selection was not frozen for this mask: {case}"
                )
            input_description = {
                "npz_keys": sorted(saved.files),
                "npz_arrays": {
                    key: {
                        "shape": list(saved[key].shape),
                        "dtype": str(saved[key].dtype),
                    }
                    for key in saved.files
                },
                "embedded_sha256": scalar_hashes(saved),
            }
            embedded = input_description["embedded_sha256"]
            if (
                embedded.get("design_sha256") != sha256(args.design)
                or embedded.get("source_sha256") != sha256(source)
                or embedded.get("round08_masks_sha256")
                != previous_receipt["cases"][case]["input_mask_sha256"]
            ):
                raise ValueError(f"embedded input provenance differs: {case}")

        arm_masks = {
            "F": {
                "paint": previous,
                "protected": arrays["frozen_protected"] & ~previous,
            },
            "F-plus-boundary": {
                "paint": combined,
                # Direct render() checks paint and protected simultaneously. Historical
                # round-08 F pixels take paint precedence; only pixels outside the
                # combined authorization remain protected.
                "protected": arrays["remaining_protection"] & ~combined,
            },
        }
        rendered_frames = {}
        rows = {}
        for arm in ARMS:
            destination = args.out / case / arm
            destination.mkdir(parents=True, exist_ok=True)
            changed_frames, changed_pixels = paint_v2.render(
                source,
                source_frames,
                arm_masks[arm],
                rate,
                original["target_hue"],
                destination,
            )
            video = destination / "video.mp4"
            paint_v2.check_encoded_video(source_frames, rate, video)
            frames, decoded_rate = paint_parts.decode(video)
            if decoded_rate != rate or len(frames) != 144:
                raise ValueError(f"rendered media layout differs: {video}")
            pcm = stream_hash(video, "0:a:0", "pcm_s16le")
            if pcm != source_pcm:
                raise ValueError(f"rendered arm changed source PCM: {video}")
            rendered_frames[arm] = frames
            rows[arm] = {
                "video": f"{case}/{arm}/video.mp4",
                "video_sha256": sha256(video),
                "rgb24_sha256": stream_hash(video, "0:v:0", "rawvideo"),
                "pcm_s16le_sha256": pcm,
                "source_audio_identical": True,
                "preencode_edited_frames_vs_source": int(changed_frames),
                "preencode_edited_pixels_vs_source": int(changed_pixels),
            }
        if rows["F"]["video_sha256"] != prior_expected:
            raise ValueError(f"round-08 F was not byte-identical when replayed: {case}")
        rows["F"]["byte_identical_to_saved_round_08_f"] = True
        rows["F-plus-boundary"]["versus_f"] = decoded_difference(
            rendered_frames["F"], rendered_frames["F-plus-boundary"]
        )
        rows["F-plus-boundary"]["pcm_identical_to_f"] = (
            rows["F"]["pcm_s16le_sha256"] == rows["F-plus-boundary"]["pcm_s16le_sha256"]
        )
        report["cases"][case] = {
            "source": str(source),
            "source_sha256": sha256(source),
            "source_pcm_s16le_sha256": source_pcm,
            "input_masks": str(mask_path),
            "input_masks_sha256": sha256(mask_path),
            "saved_round_08_f": str(prior_f),
            "saved_round_08_f_sha256": prior_expected,
            "figure_frame_0_based": selection["cases"][case]["frame_0_based"],
            "mask_counts": {
                "previous_f_paint": int(previous.sum()),
                "added_glass": int(added_glass.sum()),
                "added_wheels": int(added_wheels.sum()),
                "combined_paint": int(combined.sum()),
                "net_added": int((combined & ~previous).sum()),
            },
            "input_description": input_description,
            "renders": rows,
        }
        print(
            case,
            "F-byte-exact",
            rows["F-plus-boundary"]["versus_f"]["decoded_changed_frames"],
            "changed frames vs F",
            flush=True,
        )
    write_json(args.out / "receipt.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "r2",
        "cohort",
        "inputs",
        "previous",
        "previous-receipt",
        "out",
        "design",
        "selection",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
