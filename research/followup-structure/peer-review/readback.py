"""Measure frozen wheel frame pairs and three archived badge deliveries."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import audit

WHEEL = ROOT / "research/cross-master-followup/wheel"
BADGE = ROOT / "research/production-proof/badge/evidence"
GEOMETRY = HERE / "badge-roi-geometry.json"
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def direction_pairs(case):
    """Keep the registered pair endpoints and their direction votes."""
    observed = [row for row in case["all_steps"] if row["spoke_has_independent_road_also"]]
    pairs = {tuple(row["actual_road_endpoints"]): row for row in observed}
    if len(pairs) != len(observed):
        raise ValueError("The signed receipt contains duplicate observed endpoints.")
    return pairs


def wheel_readback():
    diagnostic = WHEEL / "native-vae-loss-attribution.json"
    matched = audit.load(diagnostic)["matched_controls"]
    before = direction_pairs(matched["精确条件片"])
    after = direction_pairs(matched["原 VAE 编解码"])
    common = sorted(set(before) & set(after))
    base = WHEEL / "front-wheel-cross-master-delivery.json"
    delivery = audit.load(base)
    source_pairs = direction_pairs(delivery["qualified_assisted_h3_source"])
    source_by_start = {row["frame"]: row for row in source_pairs.values()}
    final = delivery["variation_delivery"]["delivery_quality"]
    final_starts = set(final["source_observed_front_original_phase_pair_indices"])
    if not final_starts.issubset(source_by_start):
        raise ValueError("The derived frame list conflicts with the source phase receipt.")
    missing = sorted(set(source_by_start) - final_starts)
    counts = {
        "condition_observed": len(before),
        "condition_same_direction": sum(row["same_rotation_direction"] for row in before.values()),
        "roundtrip_observed": len(after),
        "roundtrip_same_direction": sum(row["same_rotation_direction"] for row in after.values()),
        "same_endpoint_pair_count": len(common),
        "condition_same_direction_on_common_pairs": sum(before[p]["same_rotation_direction"] for p in common),
        "roundtrip_same_direction_on_common_pairs": sum(after[p]["same_rotation_direction"] for p in common),
        "road_sign_different_on_common_pairs": sum(
            int(np.sign(before[p]["near_front_road_step_rad"]) != np.sign(after[p]["near_front_road_step_rad"]))
            for p in common
        ),
    }
    return {
        "condition_to_vae": {
            "source": str(diagnostic.relative_to(ROOT)),
            "receipt_sha256": audit.digest(diagnostic),
            "counts": counts,
            "common_pair_rows": [{
                "endpoints": list(pair),
                "condition_matches_road": before[pair]["same_rotation_direction"],
                "roundtrip_matches_road": after[pair]["same_rotation_direction"],
            } for pair in common],
        },
        "assisted_master_to_delivered_variant": {
            "source": str(base.relative_to(ROOT)),
            "receipt_sha256": audit.digest(base),
            "fixed_n": len(source_pairs),
            "variant_observed": len(final_starts),
            "source_same_direction_among_variant_observed": sum(
                source_by_start[i]["same_rotation_direction"] for i in final_starts
            ),
            "variant_same_direction_among_observed": round(final["same_direction_share"] * len(final_starts)),
            "starts_unreadable_in_variant": missing,
            "source_same_direction_on_missing_starts": [source_by_start[i]["same_rotation_direction"] for i in missing],
            "scope": "Count unobservable derived pairs against the fixed source denominator for conservative acceptance coverage. Do not infer the actual direction of unobservable pairs.",
        },
    }


def badge_readback():
    receipt_path = BADGE / "review.json"
    record = audit.load(receipt_path)
    geometry = audit.load(GEOMETRY)
    cutout = BADGE / "crest-photo-cutout.png"
    if audit.digest(cutout) != geometry["reference_cutout_sha256"]:
        raise ValueError("Unexpected reference cutout.")
    with Image.open(cutout) as image:
        alpha = np.array(image.convert("RGBA"))[..., 3]
    ys, xs = np.where(alpha > 245)
    alpha = alpha[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.float32) / 255
    h, w = alpha.shape
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    paths = {
        "full": BADGE / "photo-real-badge.mp4",
        "dynamic_guide": BADGE / "without-native-delta.mp4",
        "fixed_guide": BADGE / "fixed-light-control.mp4",
    }
    metadata = {}
    for key, path in paths.items():
        meta = audit.media(path)
        expected = record["published_files"][path.name]
        if meta["file_sha256"] != expected["file_sha256"]:
            raise ValueError(f"{key}: published media hash differs from the receipt.")
        if [meta["width"], meta["height"]] != geometry["resolution"] or meta["frames"] != geometry["frame_count"]:
            raise ValueError(f"{key}: geometry and video disagree.")
        metadata[key] = meta
    if not audit.same_pcm(*metadata.values()):
        raise ValueError("Badge control audio does not align.")
    frames = {key: audit.frames(path, metadata[key]) for key, path in paths.items()}
    width, height = geometry["resolution"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    rows = []
    for i, pose in enumerate(geometry["points_clockwise_top_left_top_right_bottom_right_bottom_left"]):
        transform = cv2.getPerspectiveTransform(corners, np.float32(pose))
        opacity = cv2.warpPerspective(alpha, transform, (width, height), flags=cv2.INTER_LINEAR)
        core = opacity > .66
        expanded = cv2.dilate(np.uint8(opacity > .02), kernel) != 0
        hood_ring = expanded & (opacity <= .02)
        row = {"frame": i, "core_pixels": int(core.sum()), "hood_ring_pixels": int(hood_ring.sum())}
        for high, low in [("full", "dynamic_guide"), ("dynamic_guide", "fixed_guide")]:
            delta = frames[high][i].astype(np.float32) - frames[low][i]
            row[f"{high}_minus_{low}"] = {
                "badge_core_rgb_mae": float(np.abs(delta[core]).mean()),
                "badge_core_signed_luma": float((delta[core] @ LUMA).mean()),
                "nearby_hood_ring_rgb_mae": float(np.abs(delta[hood_ring]).mean()),
            }
        rows.append(row)
    if len(rows) != 144 or min(row["core_pixels"] for row in rows) < 1000:
        raise ValueError("Insufficient aligned badge support.")
    summary = {}
    for pair in ("full_minus_dynamic_guide", "dynamic_guide_minus_fixed_guide"):
        summary[pair] = {}
        for name in rows[0][pair]:
            p50, p95 = np.percentile([row[pair][name] for row in rows], [50, 95])
            summary[pair][name] = {"p50": float(p50), "p95": float(p95)}
    return {
        "geometry_sha256": audit.digest(GEOMETRY),
        "original_receipt_sha256": audit.digest(receipt_path),
        "roi": "Original source-only projected alpha >0.66 defines badge core. The nearby outside ring is alpha <=0.02 within a 21x21 elliptical expansion of alpha >0.02. No metric output determines geometry.",
        "units": "8-bit RGB or Rec.709-weighted digital luma levels. Framewise spatial mean, then temporal quantiles.",
        "scope": "The original same-geometry Hypit contrast. Full minus dynamic guide bundles native decode with the rank-three equivalent input intervention. Dynamic guide minus fixed guide isolates the registered guide's highlight response. No rank-zero native arm or perception judgment.",
        "videos": metadata,
        "summary": summary,
        "rows": rows,
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print(json.dumps({"wheel": wheel_readback(), "badge": badge_readback()}, ensure_ascii=False, indent=2))
