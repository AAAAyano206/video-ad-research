#!/usr/bin/env python3
"""Run a source-only narrow paint-boundary recovery pilot on the archived R2 set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


PILOT_VERSION = "source-boundary-recovery-v2"
CASES = (
    "concrete-studio-12101",
    "concrete-studio-12102",
    "concrete-studio-12103",
    "dusk-service-bay-12104",
    "dusk-service-bay-12105",
    "dusk-service-bay-12106",
    "rainy-layby-12107",
    "rainy-layby-12108",
    "rainy-layby-12109",
)
SENTINEL = "rainy-layby-12109"
LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def decode(path: Path) -> tuple[list[np.ndarray], float]:
    clip = cv2.VideoCapture(str(path))
    if not clip.isOpened():
        raise ValueError(f"cannot open {path}")
    rate = clip.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = clip.read()
        if not ok:
            break
        frames.append(frame)
    clip.release()
    if not frames or rate <= 0:
        raise ValueError(f"missing video frames or frame rate in {path}")
    return frames, rate


def kernel(radius: int) -> np.ndarray:
    width = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))


def red_support(frame: np.ndarray) -> np.ndarray:
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    blue, green, red = (channel.astype(np.int16) for channel in cv2.split(frame))
    return (((hue <= 16) | (hue >= 163)) & (saturation >= 35) & (value >= 14)
            & (red - green >= 7) & (red - blue >= 5))


def annotation_polygons(spec: list[dict], index: int, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize the same normalized, linearly tracked polygons used by R2."""
    output = np.zeros(shape, dtype=np.uint8)
    for item in spec:
        start, end = item["start_frame"], item["end_frame"]
        if not start <= index <= end:
            continue
        initial = np.asarray(item["polygon"], dtype=np.float32)
        final = np.asarray(item.get("polygon_end", initial), dtype=np.float32)
        progress = (index - start) / max(1, end - start)
        vertices = initial + (final - initial) * progress
        vertices *= (shape[1] - 1, shape[0] - 1)
        cv2.fillPoly(output, [np.rint(vertices).astype(np.int32)], 1)
    return output.astype(bool)


def explicit_tail_lamp_masks(annotation_dir: Path, labels_path: Path, case: str,
                             source_hash: str, frame_count: int,
                             shape: tuple[int, int]) -> tuple[np.ndarray, dict]:
    """Load source-labelled lamp tracks, hash-bound to the source annotations."""
    annotation_path = annotation_dir / f"{case}.json"
    annotations = json.loads(annotation_path.read_text())
    if annotations.get("source_sha256") != source_hash:
        raise ValueError(f"annotation source hash differs for {case}")
    lenses = [item for item in annotations.get("exclude", ()) if any(
        token in item.get("annotation", "").lower()
        for token in ("tail", "rear lens", "rear lamp")
    )]
    label_source = "named source exclude tracks"
    label_map_hash = None
    if not lenses:
        labels = json.loads(labels_path.read_text())
        try:
            mapping = labels[case]
        except KeyError as error:
            raise ValueError(f"no explicit tail-lamp source labels for {case}") from error
        annotation_hash = digest(annotation_path)
        if mapping.get("sha256") != annotation_hash:
            raise ValueError(f"tail-lamp label map is not bound to current annotations for {case}")
        excludes = annotations.get("exclude", ())
        indices = mapping.get("tail_lamp_exclude_indices", ())
        if (not indices or any(type(index) is not int or not 0 <= index < len(excludes)
                               for index in indices)):
            raise ValueError(f"tail-lamp label indices are invalid for {case}")
        lenses = [excludes[index] for index in indices]
        label_source = "hash-bound source exclude indices"
        label_map_hash = digest(labels_path)
    if not lenses:
        raise ValueError(f"explicit tail-lamp labels are empty for {case}")
    masks = np.stack([
        annotation_polygons(lenses, index, shape) for index in range(frame_count)
    ])
    return masks, {
        "annotation_sha256": digest(annotation_path),
        "explicit_tail_lamp_label_source": label_source,
        "explicit_tail_lamp_tracks": len(lenses),
        "tail_lamp_label_map_sha256": label_map_hash,
    }


def luminous_red(frame: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Find compact source-red emitters and their immediate halo without target pixels."""
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    local = cv2.blur(value, (11, 11)).astype(np.int16)
    spike = value.astype(np.int16) - local
    red_hue = (hue <= 16) | (hue >= 163)
    seeds = support & red_hue & (saturation >= 110) & (value >= 160) & (spike >= 28)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    kept = np.zeros_like(seeds)
    for label, (_, _, width, height, area) in enumerate(stats[1:], 1):
        if 2 <= area <= 1100 and width <= 64 and height <= 64:
            kept |= labels == label
    return cv2.dilate(kept.astype(np.uint8), kernel(3)).astype(bool) & support


def boundary_masks(frame: np.ndarray, paint: np.ndarray, foreground: np.ndarray,
                   protected: np.ndarray, explicit_lamp: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select source-red pixels just outside the frozen paint mask.

    Candidate pixels must remain within the archived vehicle foreground, be red in
    the untouched source frame, touch the existing paint region within five pixels,
    and stay outside a source-derived luminous-red safeguard. The wider eight-pixel
    region is fixed before inspecting the edited output and is used only as a proxy.
    """
    red = red_support(frame)
    foreground = foreground.astype(bool)
    paint = paint.astype(bool)
    protected = protected.astype(bool)
    explicit_lamp = explicit_lamp.astype(bool)
    lamp = luminous_red(frame, foreground)
    # If a source-red connected component contains a luminous seed, protect the
    # whole component. This prevents recovery from nibbling the non-luminous edge
    # of a tail-lamp lens or its housing.
    count, labels = cv2.connectedComponents((red & foreground).astype(np.uint8))
    luminous_labels = np.unique(labels[lamp])
    luminous_labels = luminous_labels[luminous_labels != 0]
    if len(luminous_labels):
        lamp |= np.isin(labels, luminous_labels)
    near_three = cv2.dilate(paint.astype(np.uint8), kernel(3)).astype(bool)
    near_eight = cv2.dilate(paint.astype(np.uint8), kernel(8)).astype(bool)
    upper_band = np.zeros_like(foreground)
    locations = cv2.findNonZero(foreground.astype(np.uint8))
    if locations is not None:
        x, y, width, height = cv2.boundingRect(locations)
        upper_band[y:y + max(1, round(height * .60)), x:x + width] = True
    raw_candidate = red & protected & foreground & upper_band & near_three & ~lamp
    proxy = red & protected & foreground & upper_band & near_eight & ~lamp & ~explicit_lamp

    # Remove isolated compression specks while retaining long one-pixel seams.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw_candidate.astype(np.uint8))
    clean = np.zeros_like(raw_candidate)
    for label, (_, _, width, height, area) in enumerate(stats[1:], 1):
        if area >= 3 and max(width, height) >= 2:
            clean |= labels == label
    return clean & ~explicit_lamp, clean, proxy, lamp


def transfer(frame: np.ndarray, mask: np.ndarray, hue: int) -> np.ndarray:
    # This is the exact transfer math used by R2 paint_parts.transfer. Keeping the
    # implementation local avoids importing the detector and video stack.
    if not mask.any():
        return frame.copy()
    target = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)
    target = target.reshape(3).astype(np.float32) / 255
    direction = target - target @ LUMA
    result = frame.copy()
    pixels = frame[mask != 0].astype(np.float32) / 255
    luminance = pixels @ LUMA
    chroma = pixels.max(axis=1) - pixels.min(axis=1)
    strength = chroma * 1.08
    for coefficient in direction:
        if coefficient > .001:
            strength = np.minimum(strength, (1 - luminance) / coefficient)
        if coefficient < -.001:
            strength = np.minimum(strength, luminance / -coefficient)
    color = luminance[:, None] + strength[:, None] * direction
    result[mask != 0] = np.rint(color * 255).clip(0, 255).astype(np.uint8)
    return result


def encode(source: Path, frames: list[np.ndarray], rate: float, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        track = Path(temporary) / "track.mp4"
        height, width = frames[0].shape[:2]
        process = subprocess.Popen([
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{rate:.12g}", "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p",
            str(track),
        ], stdin=subprocess.PIPE)
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg could not encode the pilot video")
        subprocess.run([
            "ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(track), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "-1", "-c", "copy",
            "-movflags", "+faststart", str(destination),
        ], check=True)


def residual_count(frame: np.ndarray, proxy: np.ndarray) -> int:
    return int((red_support(frame) & proxy).sum())


def audio_hash(path: Path) -> list[str]:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
        "-of", "csv=p=0", str(path),
    ], check=True, capture_output=True, text=True)
    streams = [line for line in probe.stdout.splitlines() if line.strip()]
    return [subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:a:{index}",
        "-c:a", "pcm_s16le", "-f", "hash", "-hash", "sha256", "-",
    ], text=True).strip() for index in range(len(streams))]


def case_paths(runs: Path, case: str) -> tuple[Path, Path, Path, Path]:
    source = runs / f"{case}--base" / "video.mp4"
    baseline_dir = runs / f"{case}--annotated"
    return source, baseline_dir / "video.mp4", baseline_dir / "masks.npz", baseline_dir / "receipt.json"


def run_case(runs: Path, annotation_dir: Path, labels_path: Path,
             output: Path, case: str) -> dict:
    source_path, baseline_path, mask_path, baseline_receipt_path = case_paths(runs, case)
    source_frames, source_rate = decode(source_path)
    baseline_frames, baseline_rate = decode(baseline_path)
    if abs(source_rate - baseline_rate) > 1e-6 or len(source_frames) != len(baseline_frames):
        raise ValueError(f"source and baseline timing differ for {case}")
    baseline_receipt = json.loads(baseline_receipt_path.read_text())
    target_hue = baseline_receipt["target_hue"]
    if type(target_hue) is not int or not 0 <= target_hue < 180:
        raise ValueError(f"invalid archived target hue for {case}")

    with np.load(mask_path, allow_pickle=False) as saved:
        paint = saved["paint"].astype(bool)
        foreground = saved["foreground"].astype(bool)
        protected = saved["protected"].astype(bool)
    shape = (len(source_frames), *source_frames[0].shape[:2])
    if paint.shape != shape or foreground.shape != shape or protected.shape != shape:
        raise ValueError(f"archived masks have unexpected shape for {case}")

    explicit_lamp, label_receipt = explicit_tail_lamp_masks(
        annotation_dir, labels_path, case, digest(source_path), len(source_frames),
        source_frames[0].shape[:2])
    if explicit_lamp.shape != shape:
        raise ValueError(f"explicit tail-lamp masks have unexpected shape for {case}")

    candidate = np.zeros(shape, dtype=bool)
    raw_candidate = np.zeros(shape, dtype=bool)
    proxy = np.zeros(shape, dtype=bool)
    lamp = np.zeros(shape, dtype=bool)
    for index, frame in enumerate(source_frames):
        candidate[index], raw_candidate[index], proxy[index], lamp[index] = boundary_masks(
            frame, paint[index], foreground[index], protected[index], explicit_lamp[index])

    is_prior_pass_sentinel = case == SENTINEL
    applied = candidate
    proposed_frames = [transfer(frame, mask, target_hue)
                       for frame, mask in zip(baseline_frames, applied)]
    changed = np.stack([np.any(before != after, axis=2)
                        for before, after in zip(baseline_frames, proposed_frames)])
    if np.any(changed & ~applied):
        raise RuntimeError(f"an exact pre-encode change escaped the candidate mask for {case}")
    if np.any(applied & lamp):
        raise RuntimeError(f"source-derived lamp safeguard overlaps the applied mask for {case}")
    if np.any(applied & explicit_lamp):
        raise RuntimeError(f"explicit tail-lamp safeguard overlaps the applied mask for {case}")
    baseline_residual = sum(residual_count(frame, region)
                            for frame, region in zip(baseline_frames, proxy))
    proposed_residual = sum(residual_count(frame, region)
                            for frame, region in zip(proposed_frames, proxy))
    frame_candidates = candidate.sum(axis=(1, 2))
    peak_frame = int(frame_candidates.argmax()) if frame_candidates.any() else 0
    case_dir = output / "cases" / case
    case_dir.mkdir(parents=True, exist_ok=True)
    video_path = case_dir / "video.mp4"
    codec_control_path = case_dir / "codec-control.mp4"
    encode(baseline_path, proposed_frames, source_rate, video_path)
    encode(baseline_path, baseline_frames, source_rate, codec_control_path)
    decoded_proposed, _ = decode(video_path)
    decoded_control, _ = decode(codec_control_path)
    if len(decoded_proposed) != len(proposed_frames) or len(decoded_control) != len(proposed_frames):
        raise RuntimeError(f"encoded frame count differs for {case}")
    decoded_delta = np.stack([
        np.max(np.abs(control.astype(np.int16) - proposed.astype(np.int16)), axis=2)
        for control, proposed in zip(decoded_control, decoded_proposed)
    ])
    decoded_changed = decoded_delta != 0
    outside = ~applied
    decoded_off_mask = decoded_delta[outside]
    decoded_control_residual = sum(residual_count(frame, region)
                                   for frame, region in zip(decoded_control, proxy))
    decoded_proposed_residual = sum(residual_count(frame, region)
                                    for frame, region in zip(decoded_proposed, proxy))
    baseline_audio = audio_hash(baseline_path)
    if audio_hash(video_path) != baseline_audio or audio_hash(codec_control_path) != baseline_audio:
        raise RuntimeError(f"decoded audio differs for {case}")
    np.savez_compressed(case_dir / "recovery-mask.npz", raw_candidate=raw_candidate,
                        candidate=candidate, applied=applied, proxy=proxy,
                        source_lamp_safeguard=lamp, explicit_tail_lamp=explicit_lamp)
    receipt = {
        "version": PILOT_VERSION,
        "case": case,
        "source_sha256": digest(source_path),
        "baseline_sha256": digest(baseline_path),
        "baseline_mask_sha256": digest(mask_path),
        **label_receipt,
        "output_sha256": digest(video_path),
        "codec_control_sha256": digest(codec_control_path),
        "target_hue": target_hue,
        "frames": len(source_frames),
        "candidate_pixels": int(candidate.sum()),
        "applied_pixels": int(applied.sum()),
        "candidate_frames": int(np.count_nonzero(frame_candidates)),
        "peak_candidate_frame": peak_frame,
        "source_lamp_safeguard_pixels": int(lamp.sum()),
        "candidate_lamp_overlap_pixels": int((candidate & lamp).sum()),
        "explicit_tail_lamp_pixels": int(explicit_lamp.sum()),
        "raw_candidate_explicit_tail_lamp_overlap_pixels": int(
            (raw_candidate & explicit_lamp).sum()),
        "guarded_candidate_explicit_tail_lamp_overlap_pixels": int(
            (candidate & explicit_lamp).sum()),
        "exact_pre_encode_changed_pixels": int(changed.sum()),
        "exact_pre_encode_off_mask_changes": int((changed & ~applied).sum()),
        "decoded_matching_codec_changed_pixels": int(decoded_changed.sum()),
        "decoded_matching_codec_off_mask_changed_pixels": int((decoded_changed & outside).sum()),
        "decoded_matching_codec_off_mask_mean_max_channel_difference": float(decoded_off_mask.mean()),
        "decoded_audio_preserved": True,
        "proxy_pixels": int(proxy.sum()),
        "baseline_residual_red_proxy": baseline_residual,
        "proposed_residual_red_proxy": proposed_residual,
        "proxy_reduction": baseline_residual - proposed_residual,
        "proxy_reduction_fraction": ((baseline_residual - proposed_residual) / baseline_residual
                                     if baseline_residual else 0.0),
        "decoded_control_residual_red_proxy": decoded_control_residual,
        "decoded_proposed_residual_red_proxy": decoded_proposed_residual,
        "decoded_proxy_reduction": decoded_control_residual - decoded_proposed_residual,
        "decoded_proxy_reduction_fraction": (
            (decoded_control_residual - decoded_proposed_residual) / decoded_control_residual
            if decoded_control_residual else 0.0),
        "prior_strict_pass_sentinel": is_prior_pass_sentinel,
        "sentinel_output_unchanged_before_encode": bool(not changed.any()) if is_prior_pass_sentinel else None,
        "evidence_level": "development proxy on previously reviewed R2 cases; no new blind strict-pass score",
    }
    (case_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    return receipt


def make_overview(output: Path, receipts: list[dict]) -> None:
    width, row_height, label_width, cell_width = 1500, 230, 220, 420
    canvas = np.full((62 + row_height * len(receipts), width, 3), 255, dtype=np.uint8)
    for column, label in enumerate(("MATCHED CONTROL", "BOUNDARY PILOT", "CHANGED ROI")):
        cv2.putText(canvas, label, (label_width + column * cell_width + 80, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, .72, (72, 51, 20), 2, cv2.LINE_AA)
    for row, receipt in enumerate(receipts):
        case = receipt["case"]
        frame = receipt["peak_candidate_frame"]
        baseline_frames, _ = decode(output / "cases" / case / "codec-control.mp4")
        proposed_frames, _ = decode(output / "cases" / case / "video.mp4")
        with np.load(output / "cases" / case / "recovery-mask.npz") as masks:
            applied = masks["applied"][frame].astype(bool)
        before, after = baseline_frames[frame], proposed_frames[frame]
        ys, xs = np.where(applied)
        if len(xs):
            left, right = max(0, xs.min() - 36), min(before.shape[1], xs.max() + 37)
            top, bottom = max(0, ys.min() - 28), min(before.shape[0], ys.max() + 29)
        else:
            left, right, top, bottom = 0, before.shape[1], 0, before.shape[0]
        overlay = before.copy()
        overlay[applied] = (0, 235, 255)
        y = 62 + row * row_height
        canvas[y:y + row_height - 6, 0:label_width - 8] = (247, 245, 238)
        parts = case.rsplit("-", 1)
        cv2.putText(canvas, parts[0], (12, y + 50), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (65, 53, 33), 1, cv2.LINE_AA)
        cv2.putText(canvas, parts[-1], (12, y + 80), cv2.FONT_HERSHEY_SIMPLEX,
                    .62, (65, 53, 33), 1, cv2.LINE_AA)
        status = (f"PRIOR PASS, PROXY -{receipt['proxy_reduction_fraction']:.0%}"
                  if receipt["prior_strict_pass_sentinel"]
                  else f"PROXY -{receipt['proxy_reduction_fraction']:.0%}")
        cv2.putText(canvas, status, (12, y + 164), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (115, 111, 0), 1, cv2.LINE_AA)
        for column, frame_image in enumerate((before, after, overlay)):
            crop = frame_image[top:bottom, left:right]
            scale = min((cell_width - 10) / crop.shape[1], (row_height - 12) / crop.shape[0])
            size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
            image = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            x = label_width + column * cell_width + (cell_width - image.shape[1]) // 2
            image_y = y + (row_height - image.shape[0]) // 2
            canvas[image_y:image_y + image.shape[0], x:x + image.shape[1]] = image
    cv2.imwrite(str(output / "overview.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path,
                        default=Path(__file__).resolve().parents[1] / "r2" / "results" / "runs")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--annotations", type=Path,
                        default=Path(__file__).resolve().parents[1] / "r2" / "annotations")
    parser.add_argument("--tail-lamp-labels", type=Path,
                        default=Path(__file__).resolve().parents[1]
                        / "tail-lamp-pilot" / "source-lens-labels.json")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = [run_case(args.runs, args.annotations, args.tail_lamp_labels,
                         args.output, case) for case in CASES]
    total_baseline = sum(item["baseline_residual_red_proxy"] for item in receipts)
    total_proposed = sum(item["proposed_residual_red_proxy"] for item in receipts)
    decoded_total_control = sum(item["decoded_control_residual_red_proxy"] for item in receipts)
    decoded_total_proposed = sum(item["decoded_proposed_residual_red_proxy"] for item in receipts)
    summary = {
        "version": PILOT_VERSION,
        "hypothesis": "a narrow protected source-red band next to the frozen paint mask may contain recoverable paint-boundary pixels; explicit source-labelled off-limit parts are required because position and color alone are not semantic evidence",
        "cases": len(receipts),
        "development_cases_modified": sum(item["applied_pixels"] > 0 for item in receipts),
        "prior_strict_pass_sentinel": SENTINEL,
        "sentinel_changed_pixels": next(item["exact_pre_encode_changed_pixels"] for item in receipts if item["case"] == SENTINEL),
        "aggregate_baseline_residual_red_proxy": total_baseline,
        "aggregate_proposed_residual_red_proxy": total_proposed,
        "aggregate_proxy_reduction": total_baseline - total_proposed,
        "aggregate_proxy_reduction_fraction": ((total_baseline - total_proposed) / total_baseline if total_baseline else 0.0),
        "aggregate_decoded_control_residual_red_proxy": decoded_total_control,
        "aggregate_decoded_proposed_residual_red_proxy": decoded_total_proposed,
        "aggregate_decoded_proxy_reduction": decoded_total_control - decoded_total_proposed,
        "aggregate_decoded_proxy_reduction_fraction": (
            (decoded_total_control - decoded_total_proposed) / decoded_total_control
            if decoded_total_control else 0.0),
        "decoded_cases_proxy_improved": sum(
            item["decoded_proxy_reduction"] > 0 for item in receipts),
        "decoded_cases_proxy_unchanged": sum(
            item["decoded_proxy_reduction"] == 0 for item in receipts),
        "decoded_cases_proxy_worsened": sum(
            item["decoded_proxy_reduction"] < 0 for item in receipts),
        "total_exact_pre_encode_off_mask_changes": sum(item["exact_pre_encode_off_mask_changes"] for item in receipts),
        "total_decoded_matching_codec_off_mask_changed_pixels": sum(item["decoded_matching_codec_off_mask_changed_pixels"] for item in receipts),
        "decoded_matching_codec_off_mask_mean_max_channel_difference": float(np.mean([
            item["decoded_matching_codec_off_mask_mean_max_channel_difference"] for item in receipts
        ])),
        "total_candidate_lamp_overlap_pixels": sum(item["candidate_lamp_overlap_pixels"] for item in receipts),
        "total_raw_candidate_explicit_tail_lamp_overlap_pixels": sum(
            item["raw_candidate_explicit_tail_lamp_overlap_pixels"] for item in receipts),
        "total_guarded_candidate_explicit_tail_lamp_overlap_pixels": sum(
            item["guarded_candidate_explicit_tail_lamp_overlap_pixels"] for item in receipts),
        "strict_pass_score": None,
        "conclusion_scope": "development evidence only; the proxy is source-red coverage in a fixed source-derived boundary ROI and does not establish semantic paint correctness or a new strict-pass result",
        "case_receipts": [str(Path("cases") / item["case"] / "receipt.json") for item in receipts],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    make_overview(args.output, receipts)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
