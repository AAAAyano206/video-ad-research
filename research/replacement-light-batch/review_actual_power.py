"""Check power-ratio behavior in independently delivered H3 + Hypit images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from full_timeline import family_key
from prepare import REF, WORK, digest, dump, high


def read(path):
    return json.loads(path.read_text())


def run(work, guides, output):
    batch = read(guides / "batch-manifest.json")
    source = read(work / "pilot-result.json")["source_master"]
    master_file = work / "delivery/master.mp4"
    if digest(master_file) != source["file_sha256"]:
        raise ValueError("Delivered mother does not match its verified Hypit bytes")
    pair_proof = guides / "pair-proof.npz"
    if digest(pair_proof) != batch["pair_proof_sha256"]:
        raise ValueError("Use the same all-frame reference locations as the physical light experiment")
    with np.load(pair_proof, allow_pickle=False) as fields:
        samples = fields["sampled_indices"]
    master = high.read(master_file).reshape(-1, 3)[samples]
    linear = REF.to_linear(master.astype(np.float32) / 255.)
    order_map = {row["id"]: row["fixture"] for row in batch["rows"]}
    records = {}
    for path in (work / "delivery").glob("fill-*.json"):
        receipt = read(path)
        if receipt["id"] not in order_map or not receipt["quality"]["technical_pass"]:
            continue
        if (receipt["hypit"]["decoded_pcm_sha256"] != source["decoded_pcm_sha256"]
                or receipt["hypit"]["decoded_frames"] != 144):
            raise ValueError("Batch delivered sequence or original audio does not match")
        records[receipt["id"]] = receipt

    controls = {}
    for key in order_map:
        controls.setdefault(family_key(order_map[key]), []).append(key)
    measures = []
    for cohort in controls.values():
        anchor = max(cohort, key=lambda key: order_map[key][3])
        if anchor not in records:
            continue
        anchor_power = order_map[anchor][3]
        anchor_receipt = records[anchor]
        anchor_path = work / "delivery" / anchor_receipt["hypit"]["file"]
        if digest(anchor_path) != anchor_receipt["file_sha256"]:
            raise ValueError("Anchor movie does not match its original receipt")
        anchor_srgb = high.read(anchor_path).reshape(-1, 3)[samples]
        anchor_dose = REF.to_linear(anchor_srgb.astype(np.float32) / 255.) - linear
        for key in cohort:
            target_receipt = records.get(key)
            if key == anchor or target_receipt is None:
                continue
            target_path = work / "delivery" / target_receipt["hypit"]["file"]
            if digest(target_path) != target_receipt["file_sha256"]:
                raise ValueError("Held-out movie does not match its original receipt")
            native_target = high.read(target_path).reshape(-1, 3)[samples]
            ratio = order_map[key][3] / anchor_power
            predicted = np.rint(255. * REF.to_rgb(np.clip(linear + ratio * anchor_dose, 0., 1.))).astype(np.uint8)
            y_error = np.abs((predicted.astype(np.float32) - native_target) @ REF.LUMA)
            row = {
                "id": key, "same_fixture_anchor": anchor, "power_ratio": ratio,
                "source_media_sha256": target_receipt["file_sha256"], "anchor_media_sha256": anchor_receipt["file_sha256"],
                "whole_shot_luma_p95_rgb_ratio_only": round(float(np.percentile(y_error, 95)), 4),
                "whole_shot_luma_mae_rgb_ratio_only": round(float(y_error.mean()), 4),
            }
            measures.append(row)
    measures.sort(key=lambda row: -row["whole_shot_luma_p95_rgb_ratio_only"])
    report = {
        "stage": "local re-analysis of two independently encoded actual Hypit outputs",
        "measure": "Assume linear brightness scales with real fixture power and compare actual separately encoded media in matched pixels",
        "new_ModelArts_requests": 0, "new_Hypit_outputs": 0,
        "actual_completed_single_order_passes_considered": len(records), "same_fixture_power_comparisons": len(measures),
        "whole_shot_frames": 144, "common_paint_coordinates_per_frame": samples.shape[1],
        "pairs_at_or_below_2_unit_luma_error_p95": sum(row["whole_shot_luma_p95_rgb_ratio_only"] <= 2. for row in measures),
        "source_master_sha256": source["file_sha256"], "summary": measures,
    }
    dump(output, report)
    print(len(records), len(measures), report["pairs_at_or_below_2_unit_luma_error_p95"], measures[:3], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=WORK / "stock-h3-worker2")
    cli.add_argument("--guides", type=Path, default=WORK / "full-guides")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    run(args.work, args.guides, args.output or args.work / "actual-power-study.json")
