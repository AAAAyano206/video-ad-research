#!/usr/bin/env python3
"""Use one archived H3-Image figure only as an offline video palette donor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parents[1]
PROJECT = WORKBENCH.parent
R2 = WORKBENCH / "r2"
sys.path.insert(0, str(R2))

from paint_parts import audio_hash, decode, digest  # noqa: E402
from paint_v2 import check_encoded_video, render  # noqa: E402


CASE = "concrete-studio-12102"
DONOR_MEMBER = (
    "h3_phase1_1_96pct_reproduction_v2/figures/phase1_1_l49_s1_g15.png"
)
EXPECTED_ARCHIVE_SHA256 = "7b82d7b5990e3c1023eee8e7442635eeab5e124acc41b0579db9a337d88eb69c"
EXPECTED_DONOR_SHA256 = "2c9df5da07a1a5e11ed44ea97ab7c422b218b3ba2342c7936a13f40955e66327"
# A clean rear-quarter paint patch. It is above the rear wheel, behind the
# interior opening, left of the tail lamp, and excludes white specular highlights.
DONOR_ROI = np.asarray([
    (720, 430), (780, 420), (790, 460), (750, 485), (715, 475),
], dtype=np.int32)
PILOT_VERSION = "offline-image-palette-transfer-v1"


def bytes_digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_donor(archive: Path) -> tuple[np.ndarray, str]:
    archive_hash = digest(archive)
    if archive_hash != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("image evidence archive hash differs from the frozen pilot input")
    with tarfile.open(archive, "r:gz") as package:
        member = package.getmember(DONOR_MEMBER)
        handle = package.extractfile(member)
        if handle is None:
            raise ValueError("image palette donor is not a regular archive member")
        encoded = handle.read()
    donor_hash = bytes_digest(encoded)
    if donor_hash != EXPECTED_DONOR_SHA256:
        raise ValueError("image palette donor hash differs from the frozen pilot input")
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (1024, 1024, 3):
        raise ValueError("image palette donor has unexpected dimensions")
    return image, archive_hash


def palette_hue(image: np.ndarray) -> tuple[int, float, int, np.ndarray]:
    roi = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(roi, [DONOR_ROI], 1)
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    eligible = roi.astype(bool) & (saturation >= 66) & (value >= 24)
    if eligible.sum() < 256:
        raise ValueError("fixed donor paint ROI has insufficient chromatic pixels")
    weights = (saturation[eligible].astype(np.float32) / 255) ** 2
    histogram = np.bincount(hue[eligible], weights=weights, minlength=180)
    smoothed = sum(
        (8 - abs(shift)) * np.roll(histogram, shift) for shift in range(-7, 8)
    )
    peak = int(smoothed.argmax())
    support = sum(
        histogram[(peak + offset) % len(histogram)] for offset in range(-7, 8)
    )
    return peak, float(support / histogram.sum()), int(eligible.sum()), roi.astype(bool)


def decoded_difference(first: list[np.ndarray], second: list[np.ndarray]) -> dict:
    if len(first) != len(second) or any(a.shape != b.shape for a, b in zip(first, second)):
        raise ValueError("decoded comparison videos differ in timing or dimensions")
    delta = np.concatenate([
        np.abs(a.astype(np.int16) - b.astype(np.int16)).reshape(-1, 3)
        for a, b in zip(first, second)
    ])
    changed = np.any(delta != 0, axis=1)
    return {
        "changed_pixels": int(changed.sum()),
        "mean_absolute_channel_difference": float(delta.mean()),
        "maximum_channel_difference": int(delta.max()),
    }


def encoded_audio_hash(path: Path) -> str:
    """Hash the copied compressed audio payload without decoder-version effects."""
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
        "-c", "copy", "-f", "hash", "-hash", "sha256", "-",
    ], text=True).strip()


def panel(image: np.ndarray, title: str, width: int = 480, height: int = 390) -> np.ndarray:
    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    cv2.putText(canvas, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX,
                .64, (58, 48, 28), 2, cv2.LINE_AA)
    space_height = height - 58
    scale = min(width / image.shape[1], space_height / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)),
            max(1, round(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    left = (width - resized.shape[1]) // 2
    top = 48 + (space_height - resized.shape[0]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def make_triptych(donor: np.ndarray, archived: np.ndarray, candidate: np.ndarray,
                  hue: int, archived_hue: int, destination: Path) -> None:
    marked = donor.copy()
    cv2.polylines(marked, [DONOR_ROI], True, (0, 255, 255), 7, cv2.LINE_AA)
    top = cv2.hconcat([
        panel(marked, "STATIC IMAGE PALETTE + FIXED ROI"),
        panel(archived, f"ORIGINAL ARCHIVE*  H={archived_hue}"),
        panel(candidate, f"IMAGE PALETTE PILOT  H={hue}"),
    ])
    footer = np.full((82, top.shape[1], 3), 236, dtype=np.uint8)
    cv2.putText(footer,
                f"Development-only palette transfer; hue difference = {hue - archived_hue:+d}; "
                "no video hidden-state injection",
                (24, 32), cv2.FONT_HERSHEY_SIMPLEX, .55, (72, 51, 20), 1, cv2.LINE_AA)
    cv2.putText(footer,
                "* Historic encode is visual reference only; metrics use the same-run matched control.",
                (24, 62), cv2.FONT_HERSHEY_SIMPLEX, .50, (92, 72, 35), 1, cv2.LINE_AA)
    cv2.imwrite(str(destination), cv2.vconcat([top, footer]),
                [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> None:
    archive = PROJECT / ".research-archive" / "collaborator-inputs" / "h3_phase1_1_96pct_reproduction_v2.tar.gz"
    runs = R2 / "results" / "runs"
    source = runs / f"{CASE}--base" / "video.mp4"
    archived_dir = runs / f"{CASE}--annotated"
    archived_video = archived_dir / "video.mp4"
    mask_path = archived_dir / "masks.npz"
    archived_receipt_path = archived_dir / "receipt.json"
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)

    donor, archive_hash = read_donor(archive)
    derived_hue, palette_fraction, eligible_pixels, roi = palette_hue(donor)
    archived_receipt = json.loads(archived_receipt_path.read_text())
    archived_hue = archived_receipt["target_hue"]
    if type(archived_hue) is not int or not 0 <= archived_hue < 180:
        raise ValueError("archived palette hue is invalid")
    if digest(source) != archived_receipt["source_sha256"]:
        raise ValueError("archived receipt does not identify the current source video")
    if digest(mask_path) != archived_receipt["mask_sha256"]:
        raise ValueError("archived receipt does not identify the frozen annotated mask")
    if digest(archived_video) != archived_receipt["video_sha256"]:
        raise ValueError("archived receipt does not identify the archived result video")

    frames, rate = decode(source)
    archived_frames, archived_rate = decode(archived_video)
    if rate != archived_rate or len(frames) != len(archived_frames):
        raise ValueError("archived result timing differs from the source")
    with np.load(mask_path, allow_pickle=False) as saved:
        if saved["source_sha256"].item() != digest(source):
            raise ValueError("frozen mask source hash differs")
        paint = (saved["paint"] != 0).astype(np.uint8)
        protected = (saved["protected"] != 0).astype(np.uint8)
        foreground = (saved["foreground"] != 0).astype(np.uint8)
        annotations_hash = saved["annotations_sha256"].item()
    expected_shape = (len(frames), *frames[0].shape[:2])
    if paint.shape != expected_shape or protected.shape != expected_shape:
        raise ValueError("frozen mask shape differs from source")
    if np.any(paint & protected) or np.any(paint & (1 - foreground)):
        raise ValueError("frozen paint mask violates its archived protection boundary")
    masks = {"paint": paint, "protected": protected}

    with tempfile.TemporaryDirectory(dir=output) as temporary:
        temporary = Path(temporary)
        candidate_stage = temporary / "candidate"
        control_stage = temporary / "control"
        candidate_stage.mkdir()
        control_stage.mkdir()
        candidate_changed_frames, candidate_changed_pixels = render(
            source, frames, masks, rate, derived_hue, candidate_stage)
        control_changed_frames, control_changed_pixels = render(
            source, frames, masks, rate, archived_hue, control_stage)
        candidate_staged = candidate_stage / "video.mp4"
        control_staged = control_stage / "video.mp4"
        check_encoded_video(frames, rate, candidate_staged)
        check_encoded_video(frames, rate, control_staged)
        candidate_path = output / "image-palette-video.mp4"
        control_path = output / "codec-matched-archived-hue-control.mp4"
        candidate_staged.replace(candidate_path)
        control_staged.replace(control_path)

    source_audio = audio_hash(source)
    if (audio_hash(candidate_path) != source_audio
            or audio_hash(control_path) != source_audio
            or audio_hash(archived_video) != source_audio):
        raise RuntimeError("audio differs across source, candidate, or controls")
    source_encoded_audio = encoded_audio_hash(source)
    encoded_audio_hashes = {
        "source": source_encoded_audio,
        "original_archive": encoded_audio_hash(archived_video),
        "candidate": encoded_audio_hash(candidate_path),
        "codec_matched_control": encoded_audio_hash(control_path),
    }
    if any(value != source_encoded_audio for value in encoded_audio_hashes.values()):
        raise RuntimeError("copied compressed audio payload differs")
    candidate_frames, _ = decode(candidate_path)
    control_frames, _ = decode(control_path)
    candidate_vs_control = decoded_difference(candidate_frames, control_frames)
    candidate_vs_archived = decoded_difference(candidate_frames, archived_frames)
    peak_frame = int(paint.sum(axis=(1, 2)).argmax())
    make_triptych(donor, archived_frames[peak_frame], candidate_frames[peak_frame],
                  derived_hue, archived_hue, output / "triptych.jpg")

    receipt = {
        "version": PILOT_VERSION,
        "status": "development_only_single_disclosed_case",
        "case": CASE,
        "purpose": "use a static archived H3-Image output only as an offline color palette for the existing R2 video paint transfer",
        "video_hidden_state_injection": False,
        "retests_original_96_percent_image_claim": False,
        "strict_video_score": None,
        "archive_sha256": archive_hash,
        "archive_expected_sha256": EXPECTED_ARCHIVE_SHA256,
        "donor_archive_member": DONOR_MEMBER,
        "donor_sha256": EXPECTED_DONOR_SHA256,
        "donor_roi_polygon_pixels": DONOR_ROI.tolist(),
        "donor_roi_mask_pixels": int(roi.sum()),
        "donor_roi_eligible_chromatic_pixels": eligible_pixels,
        "palette_peak_fraction": palette_fraction,
        "derived_image_palette_hue": derived_hue,
        "archived_video_palette_hue": archived_hue,
        "hue_difference": derived_hue - archived_hue,
        "hue_identical": derived_hue == archived_hue,
        "source_sha256": digest(source),
        "frozen_source_annotated_mask_sha256": digest(mask_path),
        "source_annotations_sha256": annotations_hash,
        "archived_video_sha256": digest(archived_video),
        "candidate_video_sha256": digest(candidate_path),
        "codec_matched_control_sha256": digest(control_path),
        "candidate_equals_control_file_sha256": digest(candidate_path) == digest(control_path),
        "candidate_equals_archived_file_sha256": digest(candidate_path) == digest(archived_video),
        "frames": len(frames),
        "rate": str(rate),
        "paint_mask_frames": int(np.count_nonzero(paint.sum(axis=(1, 2)))),
        "paint_mask_pixel_frames": int(paint.sum()),
        "paint_mask_median_pixels_per_frame": float(np.median(paint.sum(axis=(1, 2)))),
        "candidate_changed_frames_before_encode": candidate_changed_frames,
        "candidate_changed_pixels_before_encode": candidate_changed_pixels,
        "control_changed_frames_before_encode": control_changed_frames,
        "control_changed_pixels_before_encode": control_changed_pixels,
        "candidate_and_control_coverage_identical": (
            candidate_changed_frames == control_changed_frames
            and candidate_changed_pixels == control_changed_pixels),
        "off_mask_pixels_exact_before_encode": True,
        "protected_pixels_exact_before_encode": True,
        "audio_preserved": True,
        "encoded_audio_payload_hashes": encoded_audio_hashes,
        "encoded_audio_payload_identical": True,
        "source_audio_hashes": source_audio,
        "archived_receipt_audio_hashes": archived_receipt.get("source_audio_hashes"),
        "current_runtime_audio_hashes_match_across_all_videos": True,
        "decoded_candidate_vs_codec_matched_control": candidate_vs_control,
        "decoded_candidate_vs_original_historical_encode_not_codec_matched": (
            candidate_vs_archived),
        "triptych_frame": peak_frame,
        "evidence_boundary": "one disclosed historical case; palette transfer only; no hidden-state video injection, no strict assessment, and no repeat of the archived image improvement claim",
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
