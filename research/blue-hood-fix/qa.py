"""Read-only blue retake audit of the frozen H3-aligned quality probes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paint-retake"))
import quality as q

FROZEN_HQ_SHA256 = "1dbe89c5d937482b825ea7e465c8b4e9a0b1971b162826ae1b51f267fa84cc77"
WINDOW = (109, 111, 112, 113, 114, 115, 117)
CENTERS = (113, 114)
SAMPLES = (12, 36, 66, 113, 132)


def same_clock(clip, master, *, audio=True):
    return q.expected_clock(clip, audio=audio) and (not audio or (
        clip.audio_sha256 == master.audio_sha256
        and clip.audio_samples_per_channel == master.audio_samples_per_channel
        and clip.audio["sample_rate"] == master.audio["sample_rate"]
    ))


def focal_metrics(master, clip, hood_boxes, direction, gate_limit):
    # Supplement, rather than substitute for, the prior frozen moving-box gate.
    # Keep the central frame's box unchanged across its 3 neighboring samples
    # to quantify the contribution of integer-pixel coordinate updates.
    panel = (clip.pictures.astype(np.float32) - master.pictures) @ direction
    all_fixed = []
    inspected = {}
    for center in range(1, len(panel) - 1):
        x, y, x1, y1 = hood_boxes[center]
        gain = np.median(panel[center-1:center+2, y:y1, x:x1], axis=(1, 2))
        phase = float(gain[0] - 2*gain[1] + gain[2])
        all_fixed.append(phase)
        if center in CENTERS:
            inspected[str(center)] = {
                "time_seconds": round(center / 24, 6),
                "fixed_box_xyxy": hood_boxes[center].tolist(),
                "moving_box_xyxy_triplet": hood_boxes[center-1:center+2].tolist(),
                "fixed_box_directional_gain_triplet_rgb": q.series(gain),
                "fixed_box_signed_second_difference_rgb": round(phase, 6),
            }
    tracked_delta = q.track(clip.pictures, hood_boxes) - q.track(master.pictures, hood_boxes)
    moving_gain = np.median(tracked_delta @ direction, axis=(1, 2))
    moving_second = np.diff(moving_gain, n=2)
    for center in CENTERS:
        item = inspected[str(center)]
        item["moving_box_directional_gain_triplet_rgb"] = q.series(moving_gain[center-1:center+2])
        item["moving_box_signed_second_difference_rgb"] = round(float(moving_second[center-1]), 6)
    return {
        "post_hoc_fixed_triplet_diagnostic": inspected,
        "post_hoc_fixed_triplet_second_difference_abs_p95_rgb": q.q(np.abs(all_fixed), 95),
        "prespecified_moving_box_second_difference_abs_p95_rgb": q.q(np.abs(moving_second), 95),
        "moving_box_centers_above_p95_gate_value": [
            {"frame": int(index + 1), "time_seconds": round((index+1)/24, 6),
             "signed_second_difference_rgb": round(float(moving_second[index]), 6)}
            for index in np.flatnonzero(np.abs(moving_second) > gate_limit)
        ],
    }


def make_focus(pictures, hood_boxes, out):
    cols = len(WINDOW)
    width, height, left = 156, 129, 141
    page = Image.new("RGB", (left + cols*width + 8, len(pictures)*height + 60), "#edf2f4")
    draw = ImageDraw.Draw(page)
    c = "#173545"
    draw.text((8, 7), "蓝色前盖局部｜同一车镜 4.54–4.88 秒", font=q.presentation_font(24, bold=True), fill=c)
    draw.text((8, 37), "白框为冻结取样区。第 114 帧的框向左和向上各移一像素。", font=q.presentation_font(15), fill=c)
    for row, (label, clip) in enumerate(pictures):
        y = 59 + row*height
        draw.text((8, y+40), label, fill=c, font=q.presentation_font(16, bold=True))
        for column, index in enumerate(WINDOW):
            x = left + column*width
            x0, y0, x1, y1 = hood_boxes[index]
            crop = (x0-23, y0-19, x1+19, y1+20)
            img = Image.fromarray(clip.pictures[index]).crop(crop).resize((151, 104), Image.Resampling.LANCZOS)
            page.paste(img, (x, y))
            scale_x, scale_y = 151/(crop[2]-crop[0]), 104/(crop[3]-crop[1])
            draw.rectangle((x+23*scale_x, y+19*scale_y, x+(x1-crop[0])*scale_x, y+(y1-crop[1])*scale_y),
                           outline="white", width=1)
            draw.text((x+1, y+106), f"{index} · {index/24:.3f} s", fill=c, font=q.presentation_font(12))
    page.save(out, quality=92, optimize=True)


def audit(args):
    protocol = q.read(q.PROTOCOL)
    sources = ROOT / ".runtime/fresh100/sources"
    before = ROOT / protocol["baseline_hypit_delivery"] / "variants/variant-002.mp4"
    frozen = ROOT / ".runtime/paint-retake/hq-presentation/delivery/variants/variant-002.mp4"
    master = q.all_frames(sources / "master.mp4")
    last = q.all_frames(before)
    hq = q.all_frames(frozen)
    direct = q.decode(sources / "direct-blue.mp4", SAMPLES)
    blue = protocol["baseline_cases"]["blue"]
    if (
        master.file_sha256 != protocol["source_master_sha256"]
        or last.file_sha256 != blue["sha256"] or hq.file_sha256 != FROZEN_HQ_SHA256
        or direct.file_sha256 != protocol["evaluation_only_direct"]["blue"]["sha256"]
        or any(not same_clock(item, master) for item in (master, last, hq))
    ):
        raise ValueError("Source, last-round material baseline or frozen HQ blue did not match")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    boxes = q.frame_boxes(protocol)
    tracks = {key: q.track(master.pictures, coords) for key, coords in boxes.items()}
    gradient = q.gradient_patches(master.pictures, protocol["fixed_background_xyxy"])
    direction = np.asarray(blue["target_rgb"], dtype=np.float32)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    last_result = q.metrics(tracks, gradient, last, boxes, protocol, direction)
    limits = protocol["thresholds"]
    max_hood = last_result["paint"]["hood"]["flash"]["p95_rgb"] + limits["flash_p95_allowance_vs_baseline_rgb"]

    def analyze(clip):
        measurement = q.metrics(tracks, gradient, clip, boxes, protocol, direction)
        return measurement | {
            "frozen_proxy_gate": q.gate(last_result, measurement, limits),
            "focal_diagnostics": focal_metrics(master, clip, boxes["hood"], direction, max_hood),
        }

    panels = [("银灰母版", master), ("旧 Hypit 蓝", last), ("固定 HQ 蓝", hq)]
    whole_views = [(label, clip.pictures[list(SAMPLES)]) for label, clip in panels]
    result = {
        "source_master_sha256": master.file_sha256, "original_source_pcm48k_stereo_sha256": master.audio_sha256,
        "prior_blue_qa_before_latest_hq": last_result, "old_hq": analyze(hq),
        "independent_direct_blue_sha256": direct.file_sha256,
        "frozen_quality_protocol_sha256": q.file_hash(q.PROTOCOL),
        "frozen_hood_flash_p95_cap_rgb": max_hood,
        "evaluated_all_frames_per_aligned_asset": 144,
        "scope": [
            "Frozen gate and before source stay the same. Additional fixed box triplets are a post-hoc diagnosis only.",
            "Color changes are measured on aligned crops and do not establish original-H3 parity.",
            "The independent H3 blue's geometry and background differ. It appears in visual review only.",
        ],
    }
    if args.candidate:
        candidate = q.all_frames(args.candidate, audio=not args.silent_picture_only)
        if (not same_clock(candidate, master, audio=not args.silent_picture_only)
                or candidate.file_sha256 in {master.file_sha256, last.file_sha256, hq.file_sha256, direct.file_sha256}):
            raise ValueError("Candidate clock/audio changed, or its bytes match a comparison input")
        result["candidate"] = analyze(candidate)
        result["technical_original_pcm_verified"] = not args.silent_picture_only
        result["protected_regions_vs_previous_hq"] = {}
        for region in ("glass", "wheel"):
            old = q.track(hq.pictures, boxes[region])
            revised = q.track(candidate.pictures, boxes[region])
            errors = np.mean(np.abs(revised-old), axis=(1, 2, 3))
            result["protected_regions_vs_previous_hq"][region] = {
                "median_rgb_mae": q.q(errors), "p95_rgb_mae": q.q(errors, 95),
            }
        panels.append(("本轮蓝色修订", candidate))
        whole_views.append(("本轮蓝色修订", candidate.pictures[list(SAMPLES)]))
        if args.full_contact:
            q.full_contact(candidate, "blue", out)
    whole_views.append(("独立原 H3 蓝", direct.pictures))
    make_focus(panels, boxes["hood"], out / "qa-focus.jpg")
    q.make_comparison(whole_views, out / "qa-comparison.jpg")
    q.save(out, "qa-receipt.json", result)
    if "candidate" in result:
        print("Candidate gate", result["candidate"]["frozen_proxy_gate"])
    print("Output:", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--silent-picture-only", action="store_true")
    parser.add_argument("--full-contact", action="store_true")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
