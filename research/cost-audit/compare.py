"""Audit completed paint and wheel work from its recorded original H3 and Hypit tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]


def read(name):
    path = ROOT / name
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()}


def time_stats(values):
    return {"count": len(values), "sum_s": round(sum(values), 3), "mean_s": round(mean(values), 5),
            "median_s": round(median(values), 5), "range_s": [min(values), max(values)]}


def audit():
    inputs = {}
    for key, path in {
        "direct": "research/fresh100/inputs/receipt-summary.json",
        "paint": ".runtime/paint-grid/final-grid/decoded/receipts.json",
        "paint_early_wall": ".runtime/paint-grid/shared-v3/decoded/receipts.json",
        "paint_basis": ".runtime/paint-grid/final-grid/basis.json",
        "hypit": ".runtime/paint-grid/final-grid/delivery/delivery.json",
        "wheel_first": ".runtime/replacement-wheel/native.json",
        "wheel": ".runtime/replacement-wheel/refined/native.json",
        "wheel_hypit": ".runtime/replacement-wheel/refined/delivery/delivery.json",
        "wheel_rehearsal": ".runtime/leadership-live/wheel-new-strength/rehearsal-timing.json",
    }.items():
        inputs[key] = read(path)
    direct = [row for row in inputs["direct"][0]["outputs"].values() if row["role"] == "evaluation_only"]
    baseline = time_stats([row["remote_elapsed_seconds"] for row in direct])
    paint = inputs["paint"][0]
    decode = time_stats([order["vae_decode"]["seconds"] for order in paint["orders"]])
    paint_basis = inputs["paint_basis"][0]
    hypit = inputs["hypit"][0]
    if len(direct) != 3 or decode["count"] != hypit["variant_count"] or decode["count"] != 100:
        raise ValueError("Expected the released 100-variant batch and its three measured direct H3 controls")
    if not all(row["output_probe"]["decoded_frames"] == hypit["video"]["frames"] == 144 for row in direct):
        raise ValueError("Timing comparison requires the same six-second frame count")

    def wheel_rows(data):
        return {f"{operation}/{name}": row for operation in ("encodes", "decodes")
                for name, row in data[operation].items()}

    initial = wheel_rows(inputs["wheel_first"][0])
    wheel = wheel_rows(inputs["wheel"][0])
    first_ids = {row["prompt_id"] for row in initial.values()}
    new_tasks = [row["seconds"] for row in wheel.values() if row["prompt_id"] not in first_ids]
    selected = wheel["encodes/wheels"]["seconds"] + wheel["decodes/wheels-isolated"]["seconds"]
    wheel_hypit = inputs["wheel_hypit"][0]
    builds = [[row["build_id"], row["build_wall_s"]] for row in wheel_hypit["hypit_builds"]]
    return {
        "scope": "Observed job time, rehearsal elapsed time and direct H3 call counts; no cloud invoice.",
        "inputs": {key: record for key, (_, record) in inputs.items()},
        "direct_h3_controls": {"details": baseline, "model_resolution": [384, 256], "seconds": 6,
                               "request_to_download": time_stats([row["submit_poll_fetch_seconds"] for row in direct])},
        "released_paint": {
            "decode_seconds": decode, "video": hypit["video"],
            "median_task_seconds_delta_vs_direct": round(baseline["median_s"] - decode["median_s"], 5),
            "median_task_time_reduction_pct": round(100 * (1 - decode["median_s"] / baseline["median_s"]), 3),
            "same_length_not_same_compute_path_or_resolution": True,
            "shared_basis_encode_seconds": time_stats([rec["seconds"] for rec in paint_basis["encodes"].values()]),
            "shared_basis_neutral_decode_seconds": paint_basis["neutral_decode"]["seconds"],
            "hypit_build_count_including_master": len(hypit["hypit_builds"]),
            "hypit_build_seconds_summed_including_master": round(sum(row["build_wall_s"] for row in hypit["hypit_builds"]), 3),
            "hypit_builds_overlap": True, "variant_text_to_video_calls": paint["text_to_video_calls"],
            "earlier_shared_basis_render_wall_s": inputs["paint_early_wall"][0]["elapsed_wall_seconds"],
            "earlier_wall_scope": "Full 100-order render for the earlier shared-v3 using the prepared basis; prior to final routing and delivery",
        },
        "one_wheel_replacement": {
            "initial_native_seconds_summed": round(sum(row["seconds"] for row in initial.values()), 3),
            "refinement_new_native_seconds_summed": round(sum(new_tasks), 3),
            "refinement_new_native_tasks": len(new_tasks),
            "selected_new_guide_encode_and_isolated_decode_s": round(selected, 3),
            "selected_isolated_decode_s": wheel["decodes/wheels-isolated"]["seconds"],
            "hypit_builds_s": builds, "variant_text_to_video_calls": inputs["wheel"][0]["variant_text_to_video_calls"],
            "new_strength_live_rehearsal": inputs["wheel_rehearsal"][0],
            "same_target_direct_control_available": False,
        },
        "billing_and_model_tokens": {"model_invoice_available": False, "cloud_sku_actual_rate_available": False,
                                     "per_request_billable_token_meter_available": False},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    output = cli.parse_args().out
    payload = json.dumps(audit(), ensure_ascii=False, indent=2) + "\n"
    if output:
        output.write_text(payload)
    else:
        print(payload, end="")
