#!/usr/bin/env python3
"""Transfer a donor-derived paint color while protecting source pixels and audio."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import av
import cv2
import numpy as np

from paint_parts import audio_hash, decode, digest, dominant_hue, transfer


VERSION = "protected-paint-transfer-v2"
MASK_NAMES = ("paint", "foreground", "protected")


def palette_group(args):
    group = args.palette_group
    if group is None and "--" in args.donor.parent.name:
        group = args.donor.parent.name.rsplit("--", 1)[1]
    if group is not None and not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", group):
        raise ValueError("invalid palette group")
    return group


def valid_hue(hue):
    return type(hue) is int and 0 <= hue < 180


def load_palette(path, expected_group, weights_hash):
    if expected_group is None:
        raise ValueError("use --palette-group to identify the variant when locking a palette")
    anchor = json.loads(path.read_text())
    hue = anchor.get("target_hue")
    confidence = anchor.get("palette_peak_fraction")
    detections = anchor.get("donor_detected_sample_frames")
    donor_hash = anchor.get("donor_sha256", "")
    if (anchor.get("mask_version") != VERSION or anchor.get("palette_mode") != "donor"
            or anchor.get("palette_group") != expected_group
            or anchor.get("weights_sha256") != weights_hash
            or not valid_hue(hue) or type(confidence) not in (int, float)
            or not 0 < confidence <= 1 or type(detections) is not int or detections < 1
            or not re.fullmatch(r"[a-f0-9]{64}", donor_hash)):
        raise ValueError("palette receipt must contain a valid donor-derived palette for this group")
    for filename, field in (("video.mp4", "video_sha256"), ("masks.npz", "mask_sha256")):
        if digest(path.with_name(filename)) != anchor.get(field):
            raise ValueError(f"palette anchor output hash differs: {filename}")
    return hue, confidence, detections, donor_hash, anchor["source_sha256"]


def check_masks(values, frames, height, width):
    fields = {}
    for name in MASK_NAMES:
        array = np.asarray(values[name])
        if array.shape != (frames, height, width) or array.dtype.kind not in "bui":
            raise ValueError(f"invalid {name} mask shape or type")
        fields[name] = (array != 0).astype(np.uint8)
    if np.any(fields["paint"] & (1 - fields["foreground"])):
        raise ValueError("paint mask extends outside the authorized foreground")
    fields["paint"] &= 1 - fields["protected"]
    count = int(values["direct_detections"])
    if not 0 <= count <= frames:
        raise ValueError("invalid number of detected source frames")
    return fields, count


def get_masks(args, frames, identity, create_model):
    source_hash = identity["source_sha256"]
    weights_hash = identity["weights_sha256"]
    if args.mask_input:
        with np.load(args.mask_input, allow_pickle=False) as saved:
            if (saved["source_sha256"].item() != source_hash
                    or saved["mask_version"].item() != VERSION
                    or saved["weights_sha256"].item() != weights_hash):
                raise ValueError("reused masks do not match the source MP4, implementation, or weights")
            table = {key: saved[key] for key in (*MASK_NAMES, "direct_detections")}
            meta = json.loads(saved["metadata_json"].item())
            annotations_hash = saved["annotations_sha256"].item() or None
    else:
        from masks import build_masks, load_mask_annotations

        annotations = load_mask_annotations(args.parts_json, source_hash, len(frames)) if args.parts_json else {}
        table = build_masks(create_model(), frames, annotations)
        meta = table.get("metadata", {})
        annotations_hash = identity["annotations_sha256"]
    masks, detections = check_masks(table, len(frames), *frames[0].shape[:2])
    if args.mask_input and not np.array_equal(masks["paint"], table["paint"] != 0):
        raise ValueError("reused paint mask overlaps protected pixels")
    return masks, detections, meta, annotations_hash


def render(source, frames, masks, rate, hue, staging):
    video = staging / "video.mp4"
    paint, protected = masks["paint"], masks["protected"]
    if hue is None or not paint.any():
        shutil.copyfile(source, video)
        return 0, 0

    track = staging / "paint-track.mp4"
    height, width = frames[0].shape[:2]
    changed_frames = changed_pixels = 0
    with av.open(str(track), mode="w") as clip:
        stream = clip.add_stream("libx264", rate=rate, options={"preset": "fast", "crf": "12"})
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.codec_context.thread_count = 2
        for index, (frame, allowed, keep) in enumerate(zip(frames, paint, protected)):
            edited = transfer(frame, allowed, hue)
            delta = np.any(edited != frame, axis=2)
            if np.any(delta & ((allowed == 0) | (keep != 0))):
                raise RuntimeError(f"paint edited a protected or unauthorized pixel in frame {index}")
            pixels = int(delta.sum())
            changed_frames += int(pixels > 0)
            changed_pixels += pixels
            packet_frame = av.VideoFrame.from_ndarray(edited, format="bgr24")
            packet_frame.pts = index
            packet_frame.time_base = Fraction(1, rate)
            for packet in stream.encode(packet_frame):
                clip.mux(packet)
        for packet in stream.encode():
            clip.mux(packet)
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(track), "-i", str(source),
        "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "-1", "-c", "copy",
        "-movflags", "+faststart", str(video),
    ], check=True)
    return changed_frames, changed_pixels


def check_encoded_video(source_frames, source_rate, video):
    with av.open(str(video)) as clip:
        track = clip.streams.video[0]
        height, width = source_frames[0].shape[:2]
        if (track.average_rate, track.height, track.width) != (source_rate, height, width):
            raise RuntimeError("encoded frame rate or dimensions differ from source")
        if sum(1 for _ in clip.decode(track)) != len(source_frames):
            raise RuntimeError("encoded frame count differs from source")


def run(args):
    cv2.setNumThreads(2)
    started = time.monotonic()
    weights = args.weights.resolve(strict=True)
    group = palette_group(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_path = args.output_dir / "video.mp4"
    archive_path = args.output_dir / "masks.npz"
    receipt_path = args.output_dir / "receipt.json"
    output_paths = {path.resolve() for path in (video_path, archive_path, receipt_path)}
    inputs = (args.source, args.donor, weights, args.parts_json, args.mask_input, args.palette_from)
    if any(path is not None and path.resolve() in output_paths for path in inputs):
        raise ValueError("an output path would overwrite an input")

    identity = {
        "source_sha256": digest(args.source), "donor_sha256": digest(args.donor),
        "weights_sha256": digest(weights), "mask_version": VERSION, "palette_group": group,
        "annotations_sha256": digest(args.parts_json) if args.parts_json else None,
        "mask_input_sha256": digest(args.mask_input) if args.mask_input else None,
        "palette_input_sha256": digest(args.palette_from) if args.palette_from else None,
    }
    locked = load_palette(args.palette_from, group, identity["weights_sha256"]) if args.palette_from else None
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_text())
        if (any(prior.get(field) != value for field, value in identity.items())
                or digest(video_path) != prior.get("video_sha256")
                or digest(archive_path) != prior.get("mask_sha256")):
            raise ValueError(f"existing result does not match inputs or outputs in {args.output_dir}")
        return prior

    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output_dir.parent / ".paint-yolo-v2"))
    model = None

    def get_model():
        nonlocal model
        if model is None:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(min(8, torch.get_num_threads()))
            model = YOLO(str(weights))
        return model

    frames, rate = decode(args.source)
    if not frames or any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("source must have a non-empty fixed-resolution video track")
    masks, detections, metadata, annotations_hash = get_masks(args, frames, identity, get_model)
    masked = time.monotonic()
    if locked is None:
        donor_frames, _ = decode(args.donor)
        if not donor_frames:
            raise ValueError("palette donor has no video frames")
        hue, confidence, donor_detections = dominant_hue(get_model(), donor_frames)
        anchor_donor, anchor_source = identity["donor_sha256"], identity["source_sha256"]
    else:
        hue, confidence, donor_detections, anchor_donor, anchor_source = locked
    palette_end = time.monotonic()

    with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary:
        staging = Path(temporary)
        staged_masks, staged_video = staging / "masks.npz", staging / "video.mp4"
        if args.mask_input:
            shutil.copyfile(args.mask_input, staged_masks)
            if digest(staged_masks) != identity["mask_input_sha256"]:
                raise RuntimeError("reused mask changed during processing")
        else:
            np.savez_compressed(
                staged_masks, **masks, direct_detections=detections,
                source_sha256=identity["source_sha256"], mask_version=VERSION,
                weights_sha256=identity["weights_sha256"], annotations_sha256=annotations_hash or "",
                metadata_json=json.dumps(metadata, ensure_ascii=False, allow_nan=False),
            )
        changed_frames, changed_pixels = render(args.source, frames, masks, rate, hue, staging)
        check_encoded_video(frames, rate, staged_video)
        source_audio = audio_hash(args.source)
        if audio_hash(staged_video) != source_audio:
            raise RuntimeError("decoded audio changed during palette transfer")

        coverage = masks["paint"].sum(axis=(1, 2))
        if not coverage.any():
            selection_status = "no_eligible_paint"
        elif hue is None:
            selection_status = "no_usable_donor_hue"
        else:
            selection_status = "transferred"

        receipt = {
            **identity, "source_annotations_sha256": annotations_hash,
            "video_sha256": digest(staged_video), "mask_sha256": digest(staged_masks),
            "source_audio_preserved": True, "source_audio_hashes": source_audio,
            "source_frames": len(frames), "source_rate": str(rate),
            "source_direct_detections": detections, "source_mask_reused": bool(args.mask_input),
            "mask_metadata": metadata, "median_selected_pixels": float(np.median(coverage)),
            "selected_frames": int(np.count_nonzero(coverage)),
            "painted_frames": changed_frames, "changed_pixels_before_encode": changed_pixels,
            "protected_pixels_before_encode": int(masks["protected"].sum()),
            "off_mask_pixels_exact_before_encode": True, "protected_pixels_exact_before_encode": True,
            "target_hue": hue, "palette_peak_fraction": confidence,
            "donor_detected_sample_frames": donor_detections,
            "palette_mode": "locked" if args.palette_from else "donor",
            "palette_anchor_donor_sha256": anchor_donor, "palette_anchor_source_sha256": anchor_source,
            "selection_status": selection_status, "added_h3_calls": 0,
            "mask_seconds": masked - started, "palette_seconds": palette_end - masked,
            "elapsed_s": time.monotonic() - started,
        }
        staged_receipt = staging / "receipt.json"
        staged_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        staged_video.replace(video_path)
        staged_masks.replace(archive_path)
        staged_receipt.replace(receipt_path)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=os.environ.get("H3_YOLO_WEIGHTS"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--parts-json", type=Path)
    inputs.add_argument("--mask-input", type=Path)
    parser.add_argument("--palette-from", type=Path)
    parser.add_argument("--palette-group", help="Set the same group across shots that reuse a donor palette")
    args = parser.parse_args()
    if args.weights is None:
        parser.error("provide --weights or set H3_YOLO_WEIGHTS")
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
