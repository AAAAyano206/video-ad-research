"""Independently bind a fresh ControlNet bypass audit to real Hypit exports."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sound_digest(path):
    audio = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:a:0",
                                     "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", "-f", "s16le", "-"])
    return hashlib.sha256(audio).hexdigest(), len(audio) // 4


def confirm(policy_path, orders_path, delivery_path, raw_variants, master_source):
    control = json.loads(policy_path.read_text())
    order_book = json.loads(orders_path.read_text())
    delivery = json.loads(delivery_path.read_text())
    source = control["original_h3_source"]["sha256"]
    if not source == order_book["master_sha256"] == delivery["master"]["source_sha256"] == sha(master_source):
        raise ValueError("Order, ControlNet audit and Hypit export bind to different source videos.")
    if control["fixed_geometry_order_binding"]["sha256"] != sha(orders_path):
        raise ValueError("The recorded ControlNet bypass order audit is stale.")

    policy = control["batches"]["100_paint_light"]
    if policy["active_control_count"] or policy["deferred_order_count"]:
        raise ValueError("Only the fixed-geometry 100-order bypass policy may be attached.")
    if delivery["status"] != "complete" or delivery["hypit_external_provider_requests"] or not delivery["hypit_builds"]:
        raise ValueError("Hypit must supply verified local completed outputs.")
    orders = {item["id"] for item in order_book["orders"]}
    exports = delivery["variants"]
    ids = {item["id"] for item in exports}
    if not ids or not ids <= orders or not (len(ids) == len(exports) == delivery["variant_count"]):
        raise ValueError("The Hypit delivery has extra or duplicate orders.")
    bindings = []
    master_track = delivery["master"]["decoded_pcm_sha256"]
    exported_master = delivery_path.parent / delivery["master"]["file"]
    if sha(exported_master) != delivery["master"]["file_sha256"]:
        raise ValueError("The exported Hypit master file does not match its receipt.")
    source_track, sample_count = sound_digest(master_source)
    if source_track != master_track or sound_digest(exported_master) != (source_track, sample_count):
        raise ValueError("The fresh master sound changed across Hypit delivery.")
    for item in exports:
        exported = delivery_path.parent / item["file"]
        raw = raw_variants / f'{item["id"]}.mp4'
        good_source = sha(raw) == item["source_sha256"]
        good_export = sha(exported) == item["file_sha256"]
        audio = (master_track == item["decoded_pcm_sha256"]
                 and sound_digest(exported) == (source_track, sample_count))
        if not (good_source and good_export and audio):
            raise ValueError(f"{item['id']} failed source, export or PCM hash verification.")
        bindings.append(item["id"])

    return {
        "scope": "Proof that the fixed paint/lighting orders audited as ControlNet bypass linked to actual local Hypit output. The CPU ControlNet order ablation did not produce these videos or prove image-structure equality.",
        "master_sha256": source,
        "hypit_version": delivery["hypit_version"],
        "hypit_build_ids": [row["build_id"] for row in delivery["hypit_builds"]],
        "actual_hypit_external_provider_requests": delivery["hypit_external_provider_requests"],
        "hypit_delivery_receipt_sha256": sha(delivery_path),
        "eligible_order_count": len(orders),
        "verified_delivered_subset_count": len(bindings),
        "verified_delivered_subset_ids": bindings,
        "all_subset_pcm_matches_master_receipt": True,
        "all_subset_pcm_recomputed_equal_to_h3_source": True,
        "decoded_pcm_samples_per_channel_per_export": sample_count,
        "all_subset_raw_and_hypit_export_file_digests_verified": True,
        "frames_per_file": delivery["video"]["frames"],
        "preservation_scope": "Decoded complete audio track compared by the Hypit delivery. The distinct edited RGB frames and unchanged appearance regions have separate review criteria.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("route-receipt.json"))
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--raw-variants", type=Path, required=True)
    parser.add_argument("--master-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("hypit-bypass-binding.json"))
    args = parser.parse_args()
    result = confirm(args.policy, args.orders, args.delivery, args.raw_variants, args.master_source)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
