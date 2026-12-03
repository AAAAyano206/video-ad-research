"""Reassemble every paint order and recheck all 900 pairs with the old gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
GRID = ROOT / "research/paint-grid"
FORMAT = ROOT / "research/paint-grid-format"
sys.path[:0] = [str(FORMAT), str(GRID)]
import run
from run import delivery
import mixed
from report import same_picture_checks

WORK = ROOT / ".runtime/quality-round/body-paint"
BASE = ROOT / ".runtime/paint-grid-format/mixed"
OUT = Path(__file__).resolve().parent


def check_fixed_inputs(before, after):
    for key in ("orders_sha256", "frozen_reference_file_sha256", "source_track_sha256",
                "automatic_limits", "minimum_sibling_distinction"):
        if before[key] != after[key]:
            raise ValueError(f"Frozen baseline mismatch: {key}")


def choose(paths, original):
    selected = {}
    for source in paths:
        root = WORK / source
        quality = delivery.read(root / "quality-color-stress.json")
        old = root / "delivery/delivery.json"
        delivery.require_hash(old, quality["hypit_receipt_sha256"])
        check_fixed_inputs(original, quality)
        if not all(value for key, value in quality["hypit_receipt_checks"].items()
                   if key != "same_shared_vae_and_isolated_projection_method"):
            raise ValueError(f"Unverified experiment receipt: {source}")
        items = {row["id"]:row for row in delivery.read(old)["variants"]}
        for key, outcome in quality["variants"].items():
            # The partial screen selects picture-qualified candidates. The
            # common-method gate is evaluated on the merged 100-order receipt.
            picture_checks = (value for name, value in outcome["checks"].items()
                              if name != "shared_input_and_method_delivery_receipt")
            if not all(picture_checks) or original["variants"][key]["automatic_screen_pass"]:
                continue
            candidate = items[key]
            delivery.require_hash(root/"delivery"/candidate["file"],candidate["file_sha256"])
            selected[key] = (root, candidate)
    return selected


def compose(work, selected, baseline):
    outputs = {row["id"]:row for row in baseline["variants"]}
    proof = delivery.read(BASE/"decoded/receipts.json")
    prepared = work / "decoded"
    prepared.mkdir(parents=True,exist_ok=True)
    batch_implementation = delivery.native.sha(Path(__file__).resolve())
    for index, before in enumerate(proof["orders"]):
        key = before["id"]
        ancestor, chosen = selected.get(key,(BASE, outputs[key]))
        source = ancestor/"decoded"/f"{key}.mp4"
        expected = chosen["upstream_source"]
        if any(expected[name] != before[name] for name in ("edited_latent_sha256", "vae_decode")):
            raise ValueError(f"{key}: original H3 latent or isolated decode identity changed")
        delivery.require_hash(source, expected["source_sha256"])
        target = prepared / source.name
        if not target.exists():
            target.symlink_to(source)
        delivery.require_hash(target,expected["source_sha256"])
        proof["orders"][index] = expected | {
            "method_sha256": batch_implementation,
            "source_candidate_method_sha256": expected["method_sha256"],
        }
        outputs[key] = outputs[key] | {"delivery_crf":chosen["delivery_crf"]}
    delivery.native.save(prepared/"receipts.json",proof | {"selectively_refined_orders":sorted(selected)})
    for name in ("basis", "basis.json"):
        target = work / name
        if not target.exists():
            target.symlink_to(BASE/name)
    return baseline | {"variants":list(outputs.values())}


def run_grid(arms,label):
    work = WORK / ("paint-all-" + label)
    work.mkdir(parents=True,exist_ok=True)
    old = delivery.read(BASE/"quality-color-stress.json")
    before = delivery.read(BASE/"delivery/delivery.json")
    delivery.require_hash(BASE/"delivery/delivery.json",old["hypit_receipt_sha256"])
    selected = choose(arms,old)
    if not selected:
        raise ValueError("No actual strictly improved delivery candidates")
    trial = compose(work,selected,before)
    mixed.MIXED = BASE
    mixed.assemble(work,trial,set(selected))
    current_path = work/"delivery/delivery.json"
    current = delivery.read(current_path)
    if current["master"]["file_sha256"] != before["master"]["file_sha256"]:
        raise ValueError("Master changed during assembly")
    original = {row["id"]:row for row in before["variants"]}
    for item in current["variants"]:
        key = item["id"]
        expected = selected[key][1] if key in selected else original[key]
        if (item["file_sha256"] != expected["file_sha256"]
                or item["decoded_pcm_sha256"] != original[key]["decoded_pcm_sha256"]):
            raise ValueError(f"{key}: merged actual output does not match accepted Hypit bytes")
        delivery.verified_output(work/"delivery",item)
    score = run.score(work)
    check_fixed_inputs(old,score)
    if not same_picture_checks(old,score,current_path) or not score["all_expected_files_present_without_extra_variants"]:
        raise ValueError("The assembled 100-file grid is not fully audited")
    was_good = {k for k,r in old["variants"].items() if r["automatic_screen_pass"]}
    now_good = {k for k,r in score["variants"].items() if r["automatic_screen_pass"]}
    pairs = sum(map(len,score["pairs"].values()))
    if pairs != 900:
        raise ValueError("Missing sibling comparisons")
    proof = {
        "scope":"actual all-order Hypit release candidate; 900 sibling comparisons, frozen initial gates",
        "initial_strict_pass_count":len(was_good), "actual_strict_pass_count":len(now_good),
        "newly_passed":sorted(now_good-was_good), "regressions":sorted(was_good-now_good),
        "still_flagged":{k:[key for key,v in r["checks"].items() if not v]
                         for k,r in score["variants"].items() if k not in now_good},
        "new_output_orders": {k:d[0].name for k,d in selected.items()},
        "unchanged_previous_video_count":len(original)-len(selected),
        "separation_pairs":pairs,"failed_pairs":score["failed_sibling_pairs"],
        "delivery_sha256":delivery.native.sha(current_path),
        "quality_sha256":delivery.native.sha(work/"quality-color-stress.json"),
        "actual_output_root":str(work.relative_to(ROOT)),
        "new_h3_or_vae_calls":0,
    }
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)
    delivery.native.save(OUT / ("cohort-" + label + ".json"),proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label",required=True)
    cli.add_argument("arms",nargs="+")
    args = cli.parse_args()
    if not args.label.replace("-","").isalnum():
        cli.error("Use an alphanumeric case label")
    run_grid(args.arms,args.label)
