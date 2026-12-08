"""Read the archived task and prompt meters without writing evidence."""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GRAPH = "research/cost-audit/graph-audit.json"
PROMPT = "research/cost-audit/prompt-audit.json"
MODULE = "research/paper/module-attribution/run-receipt.json"
SHOWCASE = "research/paint-showcase-demo/assets/paint-cost.json"


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha256(name):
    with (ROOT / name).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantize(value, digits="0.000001"):
    return str(value.quantize(Decimal(digits)))


def compiled():
    source = load(GRAPH)
    rows = source["rows"]
    execution = {}
    counts = {}
    for row in rows:
        level = row["level"]
        execution[level] = execution.get(level, 0) + row["execution_duration_ms"]
        counts[level] = counts.get(level, 0) + 1
    for key, row in source["summaries"].items():
        if execution[key] != row["execution_sum_ms"] or counts[key] != row["matching_graph_count"]:
            raise ValueError(f"Published graph summary differs from its recorded events: {key}")

    outputs = source["technical_output"]
    exported = outputs["exported"]
    first_pass = outputs["strict_passed"]
    adopted = sum(ms for level, ms in execution.items() if level != "direct_control")
    direct = Decimal(execution["direct_control"]) / counts["direct_control"] * exported + execution["master"]
    adopted_seconds = Decimal(adopted) / 1000
    direct_seconds = direct / 1000
    prompt = load(PROMPT)["observed"]
    common_prompt = prompt["master"]["add_special_tokens_false"]
    direct_words = [record["add_special_tokens_false"] for name, record in prompt.items() if name != "master"]
    text_baseline = Decimal(sum(direct_words)) / len(direct_words) * exported + common_prompt

    module = load(MODULE)
    vae = module["uncompensated_job"]
    hypit = module["hypit_builds"]
    wheel = load(SHOWCASE)["one_wheel_replacement"]["new_strength_live_rehearsal"]
    return {
        "source_sha256": {name: sha256(name) for name in (GRAPH, PROMPT, MODULE, SHOWCASE)},
        "paint_historical_graph_execution": {
            "graph_events_aggregated": len(rows),
            "graph_events_adopted": len(rows) - counts["direct_control"],
            "exported_candidates": exported,
            "first_technical_pass": first_pass,
            "first_technical_fail": outputs["strict_failed"],
            "adopted_graph_seconds": quantize(adopted_seconds, "0.000"),
            "adopted_graph_seconds_per_first_pass": quantize(adopted_seconds / first_pass),
            "adopted_graph_hour_rate_coefficient_per_first_pass": quantize(adopted_seconds / 3600 / first_pass),
            "direct_count_measured": counts["direct_control"],
            "direct_graph_seconds_measured": quantize(Decimal(execution["direct_control"]) / 1000, "0.000"),
            "direct_graph_seconds_one_attempt_per_order_scenario": quantize(direct_seconds, "0.000"),
            "graph_execution_difference_scenario_pct": quantize((1 - adopted_seconds / direct_seconds) * 100, "0.01"),
            "matching_spec_and_approval_rate": False,
        },
        "paint_prompt_only": {
            "master_prompt_tokens": common_prompt,
            "actual_reference_comparison_text_tokens": sum(direct_words),
            "variant_additional_prompt_tokens": 0,
            "per_order_direct_total_prompt_tokens_scenario": int(text_baseline),
            "reduction_scenario_pct": quantize((1 - Decimal(common_prompt) / text_baseline) * 100, "0.01"),
            "billing_token_meter": None,
        },
        "wheel_cached_rehearsal": {
            "elapsed_s_including_staging_hypit_file_checks": wheel["visible_elapsed_s"],
            "new_vae_tasks": len(wheel["new_vae_tasks"]),
            "matched_direct_control": False,
        },
        "wet_road_module_control": {
            "remote_vae_scope_s": vae["seconds"],
            "remote_vae_decode_s": vae["decode_seconds"],
            "remote_vae_load_s": vae["load_seconds"],
            "observed_peak_ram_gib": vae["max_sampled_gib_rss"],
            "allocated_cpu_affinity_cores": vae["cpu_affinity_count"],
            "local_stage_and_delivery_wall_s": module["local_authoring_and_delivery_wall_s"],
            "local_hypit_build_s_sum": round(sum(x["build_wall_s"] for x in hypit), 3),
            "local_hypit_operations": sum(x["local_operations"] for x in hypit),
            "hypit_external_provider_requests": sum(x["external_provider_requests"] for x in hypit),
            "new_vae_cpu_decode_jobs": module["new_h3_vae_cpu_decode_jobs"],
            "new_npu_jobs": module["new_h3_npu_jobs"],
            "new_h3_video_generation_jobs": module["new_h3_video_generation_jobs"],
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="compare the public meter replay with the frozen JSON")
    args = cli.parse_args()
    result = compiled()
    if args.check:
        frozen = json.loads((HERE / "observed-metering.json").read_text(encoding="utf-8"))
        if result != frozen:
            raise SystemExit("Readback differs from the frozen meter replay.")
        print("Matched the published archived metering summary.")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
