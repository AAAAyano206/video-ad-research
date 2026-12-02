"""Compare every frame of each paint variant to the frozen same-camera source."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "paint-retake"), str(HERE.parent / "blue-hood-fix")]
import quality as q
from qa import focal_metrics, same_clock


RUNTIME = ROOT / ".runtime"
MASTER = RUNTIME / "fresh100/sources/master.mp4"
SHOULDER_MASK = RUNTIME / "fresh100/paint-retake/parts-masks.npz"
HISTORICAL = RUNTIME / "fresh100/material-retakes/delivery/variants"
PRIOR_HQ = RUNTIME / "paint-retake/hq-presentation/delivery/variants"
PRIOR_BLUE = RUNTIME / "blue-hood-fix/presentation/delivery/variants/variant-001.mp4"
OUT = RUNTIME / "paint-material-refine/audit"


def shoulder_metrics(master, frame_data, painted, direction, threshold):
    # Geometry and luma rank come only from the same silver master. Exclude
    # the brightest 20% within each frame so clearcoat/glints are not scored
    # as uncovered pigment. Use the frozen 10-level color-direction gate.
    near_source, preserved_light, contrast, eligible = [], [], [], []
    for frame, result, band in zip(master, frame_data, painted, strict=True):
        frame, result = frame[band].astype(np.float32), result[band].astype(np.float32)
        if len(frame) < 12:
            continue
        luma = frame @ q.LUMA
        low, bright, top = np.percentile(luma, [35, 80, 90])
        diffuse = luma < bright
        if diffuse.sum() < 10 or not np.any(luma >= top):
            continue
        gain = (result - frame) @ direction
        near_source.append(100.0 * np.mean(gain[diffuse] < threshold))
        result_luma = result @ q.LUMA
        contrast.append(np.percentile(result_luma, 90) - np.percentile(result_luma, 10))
        preserved_light.append(np.median(result_luma[luma >= top]) - np.median(result_luma[luma <= low]))
        eligible.append(int(diffuse.sum()))
    return {
        "measured_frames": len(eligible),
        "eligible_diffuse_pixels_per_frame_median": q.q(eligible),
        "weak_target_chroma_fraction_pct_median": q.q(near_source),
        "luma_p90_minus_p10_rgb_median": q.q(contrast),
        "source_bright_minus_shadow_at_same_pixels_rgb_median": q.q(preserved_light),
    }


def focal_peak(data, kind):
    field = f"{kind}_box_signed_second_difference_rgb"
    return max(abs(value[field]) for value in data["post_hoc_fixed_triplet_diagnostic"].values())


def focal_motion(master, previous, candidate, coordinates, direction):
    import cv2

    height, width = master.shape[1:3]
    grid_y, grid_x = np.mgrid[:height, :width].astype(np.float32)
    greys = {i: cv2.cvtColor(master[i], cv2.COLOR_RGB2GRAY) for i in range(112, 116)}

    def flow(i, j):
        return cv2.calcOpticalFlowFarneback(greys[i], greys[j], None, .5, 3, 17, 3, 5, 1.15, 0)

    def register(frames, center, maps, box, mask):
        before, after = (cv2.remap(frames[i].astype(np.float32), *lookup, cv2.INTER_LINEAR)
                         for i, lookup in zip((center - 1, center + 1), maps, strict=True))
        x0, y0, x1, y1 = box
        return np.stack([image[y0:y1, x0:x1][mask] for image in (before, frames[center], after)])

    measurements = {}
    for center in (113, 114):
        box = coordinates[center]
        x0, y0, x1, y1 = box
        maps, consistency = [], []
        for neighbor in (center - 1, center + 1):
            forward = flow(center, neighbor)
            lookup = (grid_x + forward[..., 0], grid_y + forward[..., 1])
            reverse = cv2.remap(flow(neighbor, center), *lookup, cv2.INTER_LINEAR)
            maps.append(lookup)
            consistency.append(np.linalg.norm(forward + reverse, axis=-1) < 1.)
        mask = np.logical_and(*consistency)[y0:y1, x0:x1]
        if not mask.any():
            raise ValueError(f"No source-consistent optical flow pixels at blue frame {center}")
        source = register(master, center, maps, box, mask)
        luminance = source @ q.LUMA
        bright = luminance[1] >= np.percentile(luminance[1], 80)
        details = {}
        for name, frames in (("previous", previous), ("after", candidate)):
            pixels = register(frames, center, maps, box, mask)
            chroma = (pixels - source) @ direction
            details[name] = {
                "bright_luma_median_abs_second_difference_rgb":
                    q.q(np.abs(np.diff(np.median((pixels @ q.LUMA)[:, bright], axis=1), n=2))),
                "target_chroma_median_abs_second_difference_rgb":
                    q.q(np.abs(np.diff(np.median(chroma, axis=1), n=2))),
                "target_chroma_pixel_abs_second_difference_p95_rgb":
                    q.q(np.abs(np.diff(chroma, axis=0, n=2)), 95),
            }
        measurements[str(center)] = {
            "time_seconds": round(center / 24, 6), "consistent_pixel_count": int(mask.sum()), **details,
        }
    return {
        "method": "Master-only Farneback flow, bilinear warp to the center frame and <1px forward/reverse "
                  "error in both neighboring frames. Bright = source's top 20% within aligned region.",
        "scope": "Post-hoc diagnostic of two known focal centers; independent of the moving- and fixed-box checks.",
        "frames": measurements,
    }


def summary(result, track_bound):
    report = {}
    for color, row in result.items():
        previous, after = row["previous"], row["after"]
        paint = {
            name: {
                "coverage_pct_median_before_after": [
                    clip["paint"][name]["median_coverage_pct"] for clip in (previous, after)
                ],
                "flash_p95_rgb_before_after": [clip["paint"][name]["flash"]["p95_rgb"] for clip in (previous, after)],
            }
            for name in q.PAINT_REGIONS
        }
        guards = {
            name: [clip["guards"][name]["median_rgb_mae"] for clip in (previous, after)]
            for name in q.GUARD_REGIONS
        }
        shoulder = row["shoulder_diagnostics"]
        report[color] = {
            "source_clock_and_protection": row["protection_checks"],
            "raw_to_delivery_verified": bool(row["verified_native_delivery"]),
            "frozen_checks_passed_before_after": [
                sum(row[f"{mode}_frozen_gate"]["checks"].values()) for mode in ("previous", "after")
            ],
            "background_zero_translation_frames": after["camera"]["zero_translation_count"],
            "background_p05_gradient_cosine_before_after": [
                clip["camera"]["p05_gradient_cosine"] for clip in (previous, after)
            ],
            "glass_wheel_median_rgb_mae_before_after": guards,
            "paint": paint,
            "shoulder_weak_target_chroma_fraction_pct_median_before_after": [
                shoulder[mode]["weak_target_chroma_fraction_pct_median"] for mode in ("previous", "after")
            ],
            "shoulder_source_bright_minus_shadow_rgb_before_after": [
                shoulder[mode]["source_bright_minus_shadow_at_same_pixels_rgb_median"]
                for mode in ("previous", "after")
            ],
        }
        if color == "blue":
            focus = row["blue_4_71_and_4_75_seconds"]
            report[color]["focal_4_71_and_4_75_seconds"] = {
                "hood_p95_cap_rgb": focus["frozen_full_shot_hood_p95_cap_rgb"],
                "moving_box_abs_max_rgb_before_after": [
                    focus[f"{mode}_focal_moving_abs_max_rgb"] for mode in ("previous", "after")
                ],
                "fixed_box_abs_max_rgb_before_after": [
                    focus[f"{mode}_focal_fixed_abs_max_rgb"] for mode in ("previous", "after")
                ],
            }
            if "post_hoc_master_motion_registered" in focus:
                report[color]["focal_4_71_and_4_75_seconds"]["post_hoc_master_motion_registered"] = (
                    focus["post_hoc_master_motion_registered"]["frames"]
                )
    return {"frames_each": track_bound, "cases": report}


def audit(args):
    protocol = q.read(q.PROTOCOL)
    limits = protocol["thresholds"]
    master = q.all_frames(MASTER)
    if master.file_sha256 != protocol["source_master_sha256"] or not same_clock(master, master):
        raise ValueError("Frozen same-camera master differs from its recorded source")
    boxes = q.frame_boxes(protocol)
    tracks = {name: q.track(master.pictures, coords) for name, coords in boxes.items()}
    gradient = q.gradient_patches(master.pictures, protocol["fixed_background_xyxy"])
    with np.load(SHOULDER_MASK, allow_pickle=False) as pack:
        shoulder = pack["shoulder"] >= 153
    if shoulder.shape != master.pictures.shape[:-1]:
        raise ValueError("The frozen shoulder mask has a different video geometry")

    before_hq = q.read(HERE.parent / "paint-retake/quality-hypit-hq.json")["colors"]
    before_blue = q.read(HERE.parent / "blue-hood-fix/qa-final.json")["candidate"]
    args.out.mkdir(parents=True, exist_ok=True)
    is_delivery = not args.silent_picture_only
    delivery_file = args.candidates / "delivery.json"
    if is_delivery and not delivery_file.is_file():
        raise ValueError("The final candidate directory must contain its actual Hypit delivery receipt")
    if is_delivery and args.lineage is None:
        raise ValueError("Pass --lineage to bind the delivered output to the VAE source")
    native = q.read(delivery_file) if is_delivery else None
    lineage = q.read(args.lineage) if args.lineage else None
    if native and (native["status"] != "complete" or native["variant_count"] != 3
                   or native["master"]["source_sha256"] != master.file_sha256
                   or native["audio"]["source_decoded_pcm_sha256"] != master.audio_sha256):
        raise ValueError("Hypit receipt does not match the stored source or expected three variants")

    result = {}
    for color, reference in protocol["baseline_cases"].items():
        filename = reference["file"]
        previous_path = PRIOR_BLUE if color == "blue" else PRIOR_HQ / filename
        previous_meta = before_blue if color == "blue" else before_hq[color]["after"]
        previous = q.all_frames(previous_path)
        early = q.all_frames(HISTORICAL / filename)
        if (previous.file_sha256 != previous_meta["media"]["file_sha256"]
                or early.file_sha256 != reference["sha256"]
                or not all(same_clock(item, master) for item in (previous, early))):
            raise ValueError(f"Comparison sources do not match their frozen checksums or clocks: {color}")

        relative = Path("variants") / filename if is_delivery else Path(f"{color}.mp4")
        current = q.all_frames(args.candidates / relative, audio=is_delivery)
        if not same_clock(current, master, audio=is_delivery):
            raise ValueError(f"Candidate changed clock or original PCM: {color}")
        forbidden = {master.file_sha256, previous.file_sha256, early.file_sha256,
                     protocol["evaluation_only_direct"][color]["sha256"]}
        if current.file_sha256 in forbidden:
            raise ValueError(f"Candidate reuses unmodified comparison media: {color}")
        proof = {}
        if lineage:
            selected = lineage["variants"][color]["selected_picture_sha256"]
            if native:
                variant = next(row for row in native["variants"] if row["file"] == relative.as_posix())
                if (variant["file_sha256"] != current.file_sha256 or variant["source_sha256"] != selected
                        or variant["decoded_pcm_sha256"] != current.audio_sha256
                        or variant["decoded_rgb_frames_sha256"] != hashlib.sha256(
                            "".join(current.frames).encode()
                        ).hexdigest()):
                    raise ValueError(f"Native Hypit source or output does not match the recorded variant: {color}")
                proof = {"hypit_build_id": variant["hypit_build_id"], "selected_picture_sha256": selected}
            elif selected != current.file_sha256:
                raise ValueError(f"Raw candidate does not match its VAE lineage: {color}")

        tint = np.asarray(reference["target_rgb"], dtype=np.float32)
        direction = tint - tint.mean()
        direction /= np.linalg.norm(direction)
        earlier, older, after = (
            q.metrics(tracks, gradient, item, boxes, protocol, direction) for item in (early, previous, current)
        )
        hood_cap = earlier["paint"]["hood"]["flash"]["p95_rgb"] + limits["flash_p95_allowance_vs_baseline_rgb"]
        frozen_gate = q.gate(earlier, after, limits)
        entry = {
            "previous": older, "after": after, "verified_native_delivery": proof,
            "previous_frozen_gate": q.gate(earlier, older, limits),
            "after_frozen_gate": frozen_gate,
            "protection_checks": {
                "clock_6s_144_frames_24fps": True,
                "original_pcm_matches_sample_for_sample": True if is_delivery else None,
                "background_registered_zero_translation_all_frames":
                    after["camera"]["zero_translation_count"] == protocol["frames"],
                "background_p05_texture_meets_frozen_floor":
                    after["camera"]["p05_gradient_cosine"] >= limits["min_p05_background_edge_cosine"],
                "glass_and_wheel_median_mae_meet_frozen_guard":
                    frozen_gate["checks"]["glass_and_wheel_median_mae_guard"],
            },
            "shoulder_diagnostics": {
                key: shoulder_metrics(master.pictures, item.pictures, shoulder, direction,
                                      limits["directional_paint_rgb_level"])
                for key, item in {"previous": previous, "after": current}.items()
            },
        }
        checks = entry["protection_checks"]
        if color == "blue":
            before_focal, after_focal = (
                focal_metrics(master, item, boxes["hood"], direction, hood_cap) for item in (previous, current)
            )
            entry["blue_4_71_and_4_75_seconds"] = {
                "previous": before_focal, "after": after_focal, "frozen_full_shot_hood_p95_cap_rgb": hood_cap,
                "previous_focal_moving_abs_max_rgb": focal_peak(before_focal, "moving"),
                "after_focal_moving_abs_max_rgb": focal_peak(after_focal, "moving"),
                "previous_focal_fixed_abs_max_rgb": focal_peak(before_focal, "fixed"),
                "after_focal_fixed_abs_max_rgb": focal_peak(after_focal, "fixed"),
            }
            if args.motion_diagnostic:
                entry["blue_4_71_and_4_75_seconds"]["post_hoc_master_motion_registered"] = focal_motion(
                    master.pictures, previous.pictures, current.pictures, boxes["hood"], direction,
                )
        if args.full_contact:
            q.full_contact(current, color, args.out)
        result[color] = entry
        print(f"{color}: frozen {entry['after_frozen_gate']['proxy_gate_pass']}; "
              f"background {after['camera']['zero_translation_count']}/144 zero; "
              f"glass {after['guards']['glass']['median_rgb_mae']:.3f}; "
              f"wheel {after['guards']['wheel']['median_rgb_mae']:.3f}; "
              f"shoulder weak hue {entry['shoulder_diagnostics']['after']['weak_target_chroma_fraction_pct_median']:.2f}%; "
              f"protection {all(value is not False for value in checks.values())}", flush=True)
    q.save(args.out, "audit.json", {
        "master_sha256": master.file_sha256, "source_pcm_sha256": master.audio_sha256,
        "frozen_quality_protocol_sha256": q.file_hash(q.PROTOCOL),
        "frozen_shoulder_mask_sha256": q.file_hash(SHOULDER_MASK),
        "paired_frames_per_color": len(master.frames), "independent_h3_direct_evaluated_in_metrics": False,
        "picture_scope": "same master, previous HQ red/green and latest blue hood fix, current candidate",
        "audio_scope": "final PCM matching" if is_delivery else "raw picture only",
        "shoulder_method": {
            "geometry": "pre-existing source-only shoulder mask with strength at least 153/255",
            "weak_target_chroma": "fraction below frozen 10 RGB directional gain threshold, excluding brightest source luminance quintile",
            "luma_spread": "p90 minus p10 candidate luma inside same mask",
            "highlight_alignment": "candidate luma median at the source top decile minus its median at source lower 35%",
            "interpretation": "diagnostics for uncovered paint and relative highlight layer only; no photorealism or independent H3 parity claim",
        },
        "colors": result,
    })
    q.save(args.out, "audit-summary.json", summary(result, len(master.frames)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="Hypit delivery directory, or raw red.mp4/blue.mp4/green.mp4 directory with --silent-picture-only")
    parser.add_argument("--lineage", type=Path, help="recolor.py lineage.json; required for delivered output")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--silent-picture-only", action="store_true")
    parser.add_argument("--full-contact", action="store_true")
    parser.add_argument("--motion-diagnostic", action="store_true",
                        help="Require OpenCV and include a supplementary blue hood check at frames 113–114")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
