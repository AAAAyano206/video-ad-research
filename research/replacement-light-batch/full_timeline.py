"""Verify car-body fill-light orders on every frame of the frozen mother."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from prepare import HERE, REF, WORK, cartesian, create_geometry, digest, dump, geometry_source, light_response, picture


CATALOG = HERE / "evidence/catalog-audit.json"
POINTS = 384
MIN_FRAMES = 90
QUARTERS = (0, 36, 72, 108, 144)
MIN_PER_QUARTER = 12
TARGET = 100
VISIBILITY_SHARE = .13
PAIR_SHARE = .10


def support_samples(geometry, original, linear):
    probe = []
    for frame, rgb, base in zip(geometry, original, linear, strict=True):
        positions, normals, look, matte, rolloff = frame
        active = np.flatnonzero(matte.ravel() > .25)
        if len(active) < POINTS:
            raise ValueError(f"Only {len(active)} valid paint samples at frame {len(probe)}")
        # Offset the grid fraction half a sample to avoid oversampling the
        # top/bottom of the car while keeping the coordinates order-invariant.
        slots = ((np.arange(POINTS) + .5) * len(active) / POINTS).astype(int)
        index = active[slots]
        sample = (positions.reshape(-1, 3)[index], normals.reshape(-1, 3)[index], look,
                  matte.ravel()[index], rolloff.ravel()[index])
        probe.append((sample, rgb.reshape(-1, 3)[index], base.reshape(-1, 3)[index], index))
    return probe


def rendering_signatures(orders, samples, drive):
    signatures = np.empty((len(orders), len(samples), POINTS), np.int16)
    for j, order in enumerate(orders):
        for i, (geometry, source, linear, _) in enumerate(samples):
            dose = light_response(geometry, order, drive)
            guide = picture(source, linear, dose)
            signatures[j, i] = np.rint((guide.astype(np.float32) - source) @ REF.LUMA).astype(np.int16)
    return signatures


def coverage(active, minimum_per_quarter=MIN_PER_QUARTER):
    active = np.asarray(active, dtype=bool)
    total = active.sum(axis=-1)
    per_quarter = np.stack([active[..., lo:hi].sum(axis=-1) for lo, hi in zip(QUARTERS[:-1], QUARTERS[1:], strict=True)],
                           axis=-1)
    accepted = (total >= MIN_FRAMES) & (per_quarter.min(axis=-1) >= minimum_per_quarter)
    return total, per_quarter, accepted


def separation(signatures, minimum_per_quarter=MIN_PER_QUARTER):
    n = signatures.shape[0]
    pair_frame_totals = np.zeros((n, n), np.uint8)
    pair_quarters = np.zeros((n, n, 4), np.uint8)
    matches = np.zeros((n, n), bool)
    for i in range(n - 1):
        frame_distances = np.mean(np.abs(signatures[i+1:] - signatures[i]) >= 5, axis=-1)
        totals, quarters, approved = coverage(frame_distances >= PAIR_SHARE, minimum_per_quarter)
        matches[i, i+1:] = matches[i+1:, i] = approved
        pair_frame_totals[i, i+1:] = pair_frame_totals[i+1:, i] = totals
        pair_quarters[i, i+1:] = pair_quarters[i+1:, i] = quarters
    return matches, pair_frame_totals, pair_quarters


def family_key(order):
    return order[1], order[2], order[4], order[5]


def pick_orders(candidates, pair_gates, tracks, orders):
    """Choose a stable pairwise separated cohort; retain sampled light geometry."""
    variant_ids = set(map(int, candidates))
    conflicts = {i: variant_ids.difference(set(np.flatnonzero(pair_gates[i])), {i}) for i in variant_ids}
    available = set(variant_ids)
    while any(active & available for i, active in conflicts.items() if i in available):
        degree = {i: len(conflicts[i] & available) for i in available}
        remove = max(available, key=lambda i: (degree[i], -tracks[i], i))
        available.remove(remove)
    # Recover compatible operators discarded early, prioritizing room left
    # in the measured timing/brightness difference.
    for item in sorted(variant_ids - available, key=lambda i: (-tracks[i], i)):
        if not (conflicts[item] & available):
            available.add(item)

    # Different powers at an identical fixture position remain legitimate
    # when measured, but preserve a wide collection of geometrical presets
    # when there are more than 100 passing rows.
    entries = sorted(available)
    while len(entries) > TARGET:
        duplicates = Counter(family_key(orders[i]) for i in entries)
        azimuths = Counter(orders[i][1] for i in entries)
        remove = max(entries, key=lambda i: (duplicates[family_key(orders[i])], azimuths[orders[i][1]], -tracks[i], i))
        entries.remove(remove)
    if any(not pair_gates[i, j] for x, i in enumerate(entries) for j in entries[x+1:]):
        raise AssertionError("A cohort pair misses the full-timeline gate")
    return entries


def analyze(work, extended):
    start = time.monotonic()
    drive, original, tracks, wheels, proof = geometry_source()
    geometry, _, linear, _ = create_geometry(original, tracks, wheels, proof["door_curve_parameters_from_original"])
    sample = support_samples(geometry, original, linear)
    enrolled = json.loads(CATALOG.read_text())["rigs"]
    if len(enrolled) != 122 or len({r[0] for r in enrolled}) != 122:
        raise ValueError("Use the frozen set of 122 original fill-light candidates")
    orders = list(cartesian()) if extended else enrolled
    signatures = rendering_signatures(orders, sample, drive)
    visibility_frames, visibility_quarters, visible = coverage(np.mean(signatures >= 6, axis=-1) >= VISIBILITY_SHARE)
    pair_gates, pair_frames, pair_quarters = separation(signatures)
    selected = pick_orders(np.flatnonzero(visible), pair_gates, visibility_frames, orders)
    pairs = [(i, j) for offset, i in enumerate(selected) for j in selected[offset+1:]]
    fields = work / "full-timeline-signatures.npz"
    np.savez_compressed(fields, source_pixel_indices=np.stack([entry[-1] for entry in sample]),
                        orders=np.array([entry[0] for entry in orders]), signatures=signatures,
                        pair_holds=pair_gates, pair_frames=pair_frames, pair_quarters=pair_quarters)
    report = {
        "stage": "CPU-only picture guide bootstrapping with samples from all frames",
        "source": proof, "source_catalog_sha256": digest(CATALOG), "signature_npz_sha256": digest(fields),
        "catalog_scope": "all 448 combinations from unchanged physical recipe" if extended else "original 122 pre-selected combinations",
        "sample_coordinates_sha256": hashlib.sha256(np.stack([entry[-1] for entry in sample]).tobytes()).hexdigest(),
        "frame_count": int(signatures.shape[1]), "same_paint_sample_count_per_frame": POINTS,
        "candidate_count": len(orders), "candidate_visibility_pass_count": int(visible.sum()),
        "candidate_failures": [r[0] for i, r in enumerate(orders) if not visible[i]],
        "candidate_gate": {"minimum_luma_increase": 6, "minimum_paint_share": VISIBILITY_SHARE,
                           "minimum_frames": MIN_FRAMES, "minimum_each_36_frame_quarter": MIN_PER_QUARTER},
        "pair_gate": {"minimum_luma_difference": 5, "minimum_paint_share": PAIR_SHARE,
                      "minimum_frames": MIN_FRAMES, "minimum_each_36_frame_quarter": MIN_PER_QUARTER},
        "all_pairs_measured": len(orders) * (len(orders) - 1) // 2,
        "all_pairs_passed": int(np.count_nonzero(np.triu(pair_gates, 1))),
        "selected_count": len(selected), "selected_pairs": len(pairs),
        "min_pair_separated_frames": min(int(pair_frames[i, j]) for i, j in pairs) if pairs else None,
        "min_pair_separated_frames_in_each_quarter": [min(int(pair_quarters[i, j, k]) for i, j in pairs)
                                                      for k in range(4)] if pairs else None,
        "selected_geometry_settings": len({family_key(orders[i]) for i in selected}),
        "selected_from_original_122": sum(orders[i][0] in {row[0] for row in enrolled} for i in selected),
        "selected_azimuths": dict(sorted(Counter(orders[i][1] for i in selected).items())),
        "rows": [{"light_order": orders[i], "qualifying_visible_frames": int(visibility_frames[i]),
                  "qualifying_visible_frames_by_quarter": visibility_quarters[i].tolist()} for i in selected],
        "cpu_wall_seconds": round(time.monotonic() - start, 3),
        "new_ModelArts_jobs": 0, "new_Hypit_deliveries": 0,
    }
    dump(work / "full-timeline-audit.json", report)
    print(json.dumps({k: report[k] for k in ("candidate_count", "candidate_visibility_pass_count",
                                            "all_pairs_passed", "selected_count", "selected_pairs",
                                            "min_pair_separated_frames", "min_pair_separated_frames_in_each_quarter",
                                            "selected_geometry_settings", "selected_azimuths", "cpu_wall_seconds")}),
          flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--work", type=Path, default=WORK / "batch")
    args.add_argument("--original-grid", action="store_true", help="Try replacements from the full earlier 448-order grid")
    opts = args.parse_args()
    opts.work.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(2)
    analyze(opts.work, opts.original_grid)
