"""Test whether registered light-guide blending suppresses visible flicker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from prepare import REF, SOURCE, SOURCE_SHA, WORK, digest, dump, high
from review_lighting import footprints, motion_links, projected_road, variation_checks, WHEELS


def full_flow(lookup, height, width):
    x, y = lookup
    small_x, small_y = np.meshgrid(np.arange(x.shape[1], dtype=np.float32),
                                   np.arange(x.shape[0], dtype=np.float32))
    full_x, full_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    return (full_x + 2. * cv2.resize(x - small_x, (width, height), interpolation=cv2.INTER_LINEAR),
            full_y + 2. * cv2.resize(y - small_y, (width, height), interpolation=cv2.INTER_LINEAR))


def stabilize(rgb, guide, alpha, previous, following):
    linear = REF.to_linear(rgb.astype(np.float32) / 255.)
    fixed = REF.to_linear(guide.astype(np.float32) / 255.)
    dose = np.maximum(fixed - linear, 0.) @ REF.LUMA
    before = linear @ REF.LUMA
    h, w = before.shape[1:3]
    candidates = []
    for i, (original, original_dose, matte) in enumerate(zip(linear, dose, alpha, strict=True)):
        total = original_dose.copy()
        mass = np.ones_like(total)
        adjacent = []
        if i > 0:
            adjacent.append((i - 1, previous[i - 1]))
        if i + 1 < len(linear):
            adjacent.append((i + 1, following[i]))
        for j, offset in adjacent:
            map_x, map_y = full_flow(offset, h, w)
            luma = cv2.remap(before[j], map_x, map_y, cv2.INTER_LINEAR)
            old_alpha = cv2.remap(alpha[j], map_x, map_y, cv2.INTER_LINEAR)
            warped = cv2.remap(dose[j], map_x, map_y, cv2.INTER_LINEAR)
            amount = .32 * REF.smoothstep(old_alpha, .20, .65)
            amount *= REF.smoothstep(matte, .15, .70)
            amount *= 1. - REF.smoothstep(np.abs(luma - before[i]), .015, .065)
            total += amount * warped
            mass += amount
        corrected = np.rint(255. * REF.to_rgb((original + (total / mass)[..., None]).clip(0., 1.))).astype(np.uint8)
        corrected[mass == 1] = guide[i, mass == 1]
        corrected[matte == 0] = rgb[i, matte == 0]
        candidates.append(corrected)
    return np.stack(candidates)


def experiment(work, name, master, poses, road, previous, following):
    source = work / name
    dest = work / (name + "-stable")
    dest.mkdir(exist_ok=True)
    original_receipt = json.loads((source / "control.json").read_text())
    input_path = source / "controls.npz"
    if digest(input_path) != original_receipt["controls_sha256"]:
        raise ValueError("The unsmoothed guide does not match its receipt.")
    with np.load(input_path, allow_pickle=False) as fields:
        raw = fields["guide"]
        matte = fields["matte"]
        guards = {key: fields[key] for key in fields.files if key.startswith("guard_")}
    guide = stabilize(master, raw, matte, previous, following)
    output = dest / "controls.npz"
    np.savez_compressed(output, guide=guide, matte=matte, **guards)
    source_review = original_receipt.pop("guard_review")
    receipt = original_receipt | {"controls_sha256": digest(output), "unsmoothed_guide_sha256": digest(input_path),
                                  "unsmoothed_guard_review": source_review,
                                  "illumination_order": name + "-stable",
                                  "temporal": "source optical-flow compensates adjacent linear-light doses; compare matched visibility"}
    dump(dest / "control.json", receipt)
    before, a = variation_checks(source, master, poses, road, previous)
    after, b = variation_checks(dest, master, poses, road, previous)
    shared = matte > .32
    drift = np.abs(after[shared] - before[shared])
    metric = "motion_compensated_p90_consecutive_pair_p95"
    example = (a[metric], b[metric])
    accepted = example[1] < example[0] * .9 and float(np.percentile(drift, 95)) <= 2.75
    evidence = {"original": a, "stabilized": b, "accepted_guide_ablation": accepted,
                "edit_signal_deviation_p95": float(np.percentile(drift, 95)),
                "original_p90_edit": float(np.percentile(before[shared], 90)),
                "stabilized_p90_edit": float(np.percentile(after[shared], 90)),
                "stage": "CPU registered input guides only; no new H3 or Hypit work"}
    dump(dest / "control.json", receipt | {"independent_stabilized_guide_review": evidence})
    print(name, example, accepted, flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--orders", nargs="+", default=["tail-soft", "hood-focus"])
    args = parser.parse_args()
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Expected frozen reference camera and editing grid.")
    cv2.setNumThreads(2)
    original = high.read(SOURCE)
    poses = json.loads((WHEELS / "poses.json").read_text())["frames"]
    road = projected_road(poses, footprints(original.shape[1:3]))
    previous = motion_links(original)
    following = motion_links(original[::-1])[::-1]
    result = {name: experiment(args.work, name, original, poses, road, previous, following) for name in args.orders}
    dump(args.work / "stability-ablation.json", result)


if __name__ == "__main__":
    main()
