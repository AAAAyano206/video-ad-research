#!/usr/bin/env python3
"""Verify the paper's public archive figures without downloading or running a model."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
from itertools import combinations
import json
from operator import ge, le
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PAINT = ROOT / "research/quality-round/body-paint"
COST = ROOT / "research/cost-audit"
FOREST = ROOT / "research/transfer-validation/paint"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_verified_archive(path, sha256):
    raw = gzip.decompress(path.read_bytes())
    require(hashlib.sha256(raw).hexdigest() == sha256, f"Uncompressed SHA-256 mismatch: {path}")
    return json.loads(raw)


def verify_write_example():
    sample = load(Path(__file__).with_name("001-write-example.json"))
    result = load(Path(__file__).parent / "ablation/summary.json")
    archived_hash = result["orders"]["variant-001"]["rank_three_input_sha256"]
    require(sample["model_input_sha256"] == archived_hash, "Example and ablation input identities differ")
    coordinate = sample["tensor_coordinate"]
    indices = [coordinate[key] for key in ("sample", "channel", "slot", "row", "column")]
    require(all(0 <= i < n for i, n in zip(indices, sample["shape"], strict=True)), "Example index outside tensor")
    slot = coordinate["slot"]
    require(sample["representative_frame_zero_based"] == min(143, 17 * (slot // 5) + 4 * (slot % 5)),
            "Example representative frame does not match the archived sampling rule")
    z = sample["latent"]
    value = z["master"] + z["lighting_gain"] * z["gate"] * z["paint_reference_difference"] + z["equivalent_compensation"]
    require(abs(value - z["observed_edited_value"]) < 3e-7, "Example does not reproduce the reported cell value")
    return {"coordinate": coordinate, "recomputed": round(value, 8), "observed": z["observed_edited_value"]}


def verify_pairs(quality, variants):
    report = {}
    for group, axis in (
        ("within_paint_across_lights", "paint_id"),
        ("within_light_across_paints", "light_id"),
    ):
        siblings = defaultdict(list)
        for key, row in variants.items():
            siblings[row["order"][axis]].append(key)
        expected = {tuple(pair) for ids in siblings.values() for pair in combinations(sorted(ids), 2)}
        rows = quality["pairs"][group]
        observed = {tuple(sorted((row["a"], row["b"]))) for row in rows}
        require(observed == expected and len(rows) == len(observed) == 450, f"Incomplete pair set: {group}")
        parts = ("paint", "scene") if axis == "paint_id" else ("paint",)
        for row in rows:
            limits = {part: quality["minimum_sibling_distinction"][part] for part in parts}
            require(row["tested_median_rgb_mae_minimum"] == limits, f"Pair threshold drift: {group}")
            passed = all(row[part]["median_rgb_mae"] >= limit for part, limit in limits.items())
            require(passed and row["pass"] is True, f"Pair below threshold: {group}, {row['a']}, {row['b']}")
        summary = {}
        for part in parts:
            minimum = min(row[part]["median_rgb_mae"] for row in rows)
            limit = quality["minimum_sibling_distinction"][part]
            summary[part] = {"minimum": minimum, "threshold": limit, "margin": round(minimum - limit, 6)}
        report[group] = {"pairs": len(rows), "median_rgb_mae": summary}
    return report


def verify_paint(media_dir):
    final = load(PAINT / "cohort-final.json")
    intermediate = load(PAINT / "cohort-quality-wide.json")
    audit = load(PAINT / "evidence.json")
    quality = load_verified_archive(PAINT / "final-strict-audit.json.gz", final["quality_sha256"])
    delivery = load_verified_archive(PAINT / "final-hypit-delivery.json.gz", final["delivery_sha256"])
    require(quality["hypit_receipt_sha256"] == final["delivery_sha256"], "Quality and delivery identities differ")
    require(quality["orders_sha256"] == delivery["orders_sha256"], "Quality and delivery order sets differ")

    variants = {row["id"]: row for row in delivery["variants"]}
    require(len(variants) == len(delivery["variants"]) == 100, "Expected 100 distinct variant IDs")
    require(set(variants) == set(quality["variants"]), "Quality audit coverage differs from delivery")
    pcm = delivery["audio"]["source_decoded_pcm_sha256"]
    master = delivery["master"]
    require(master["file_sha256"] == quality["delivered_master"]["media"]["file_sha256"], "Master SHA-256 mismatch")
    require(master["decoded_pcm_sha256"] == pcm, "Master PCM SHA-256 mismatch")
    for key, record in variants.items():
        screened = quality["variants"][key]
        require(screened["automatic_screen_pass"] is True and all(screened["checks"].values()),
                f"Variant failed the frozen screen: {key}")
        require(screened["media"]["file_sha256"] == record["file_sha256"], f"File SHA-256 mismatch: {key}")
        require(screened["media"]["decoded_pcm_sha256"] == record["decoded_pcm_sha256"] == pcm,
                f"PCM SHA-256 mismatch: {key}")
        require(screened["media"]["decoded_frames"] == record["decoded_frames"] == delivery["video"]["frames"],
                f"Frame count mismatch: {key}")

    baseline_failures = set(audit["prior_paint_still_flagged_ids"])
    branches = {run["name"]: run["measures"] for run in audit["paint_experiments"]}
    attempts = Counter(key for measures in branches.values() for key in measures)
    require(len(variants) - len(baseline_failures) == audit["prior_paint_strict_pass_count"] == 83,
            "Baseline summary does not account for 83 passes")
    for summary, target in ((intermediate, 97), (final, 100)):
        selected = summary["new_output_orders"]
        require(summary in audit["paint_full_cohort_rechecks"], f"Recheck {target}/100 differs from archived summary")
        require(set(selected) == set(summary["newly_passed"]) == baseline_failures - set(summary["still_flagged"]),
                f"Selected branch and pass sets differ for {target}/100")
        require(not summary["regressions"] and summary["actual_strict_pass_count"] == 83 + len(selected) == target,
                f"Recheck pass counts differ for {target}/100")
        require(summary["unchanged_previous_video_count"] == 100 - len(selected), f"Retention differs for {target}/100")
        for key, name in selected.items():
            candidate = branches[name][key]
            # A partial batch omits the shared receipt gate. The merged audit checks it.
            picture_checks = {k: v for k, v in candidate["checks"].items()
                              if k != "shared_input_and_method_delivery_receipt"}
            require(picture_checks and all(picture_checks.values()), f"Selected candidate failed picture checks: {key}")
            if target == 100:
                require(candidate["after_file_sha256"] == variants[key]["file_sha256"], f"Selected file differs: {key}")

    hash_index = {f"media/paint/{row['id']}.mp4": row["file_sha256"] for row in [master, *variants.values()]}
    offline = load(PAINT / "offline-paint-audit.json")
    require(hash_index == offline["verified_paths"] and offline["hypit_receipt_sha256"] == final["delivery_sha256"],
            "Offline media inventory differs from final receipt")
    media_verified = 0
    if media_dir:
        for published_path, expected in hash_index.items():
            local = media_dir / Path(published_path).name
            require(file_sha256(local) == expected, f"MP4 SHA-256 mismatch: {local}")
            media_verified += 1

    near = quality["variants"]["variant-085"]
    diagnostic = near["motion_aligned_directional_color_diagnostic"]["hood"]
    peak = diagnostic["p95_directional_rgb_second_difference_maximum_frame"]
    value = peak["p95_directional_rgb_second_difference"]
    limit = near["experimental_motion_color_gate"]["hood"]["approved_maximum_frame_value"]
    return {
        "selected_candidates_and_archive_rechecks": [83, 97, 100],
        "unchanged_final_files": final["unchanged_previous_video_count"],
        "unresolved_at_97": sorted(intermediate["still_flagged"]),
        "paired_differences": verify_pairs(quality, variants),
        "variant_085_hood": {"frame": peak["frame"], "pixels": peak["pixels"], "peak": value,
                             "threshold": limit, "margin": round(limit - value, 6)},
        "archived_candidate_measures": {
            "branches": len(branches), "records": sum(attempts.values()), "distinct_orders": len(attempts),
            "records_by_order": dict(sorted(attempts.items())),
            "chosen_final_by_branch": dict(Counter(final["new_output_orders"].values())),
        },
        "checked_archive_hashes": [final["quality_sha256"], final["delivery_sha256"]],
        "available_media_file_hashes": len(hash_index), "actual_media_files_checked": media_verified,
    }, baseline_failures


def verify_forest():
    rubric_path = FOREST / "forest.json"
    limits = load(rubric_path)["strict"]
    receipt = load(FOREST / "evidence/forest-receipt.json")
    require(file_sha256(rubric_path) == receipt["fixed_rubric_sha256"], "Forest rubric SHA-256 mismatch")
    rules = (
        ("color_coverage_all_visible", "valid_paint_frames", ge, "visible_frames_min"),
        ("color_direction_p10", "paint_progress_p10", ge, "paint_progress_p10_min"),
        ("color_direction_median", "paint_progress_median", ge, "paint_progress_median_min"),
        ("color_flicker_p95", "paint_relative_color_flicker_p95", le, "color_flicker_p95_max"),
        ("color_flicker_peak", "paint_relative_color_flicker_max", le, "color_flicker_max"),
        ("tracked_luma_texture", "source_luma_texture_correlation_median", ge, "luma_texture_corr_median_min"),
        ("tracked_luma_gain_low", "source_luma_texture_gain_p10", ge, "luma_texture_gain_p10_min"),
        ("tracked_luma_gain_high", "source_luma_texture_gain_p90", le, "luma_texture_gain_p90_max"),
        ("outside_edit", "exterior_mean_rgb_by_frame_p95", le, "outside_mean_rgb_frame_p95_max"),
        ("protected_glass_and_wheels", "guard_mean_rgb_by_frame_p95", le, "glass_wheels_mean_rgb_frame_p95_max"),
    )
    first = receipt["frozen_attempt"]
    arms = {
        "replay_negative": (first["full_replay_negative"], first["full_replay_checks"]),
        "local_vae_difference": (first["before_original_h3_crop"], first["before_checks"]),
        "early_chroma": (first["after_original_h3_crop_and_shared_chroma"], first["strict_checks"]),
        **{name: (arm["metrics"], arm["strict"]) for name, arm in receipt["arms"].items()},
        "no_edit_negative": (first["no_change_negative"], first["no_change_checks"]),
    }
    output = {}
    for arm, (metrics, archived_checks) in arms.items():
        checks = {name: compare(metrics[key], limits[bound]) for name, key, compare, bound in rules}
        require(checks == archived_checks, f"Forest rubric result mismatch: {arm}")
        output[arm] = {"passed": sum(checks.values()), "checks": checks, "metrics": metrics}
    require([row["passed"] for row in output.values()] == [4, 7, 8, 8, 10, 6], "Forest pass counts changed")
    return output


def verify_resources(baseline_failures):
    graph = load(COST / "graph-audit.json")
    groups = defaultdict(list)
    for row in graph["rows"]:
        groups[row["level"]].append(row["execution_duration_ms"])
    require(set(groups) == set(graph["summaries"]), "Graph stages do not match the summary")
    require(len(graph["rows"]) == 125, "Expected 125 recorded graph events")
    for stage, durations in groups.items():
        expected = graph["summaries"][stage]
        require(len(durations) == expected["matching_graph_count"] and sum(durations) == expected["execution_sum_ms"],
                f"Graph event totals mismatch: {stage}")
    failures = {row["related_item"] for row in graph["rows"] if row.get("strict_output_pass") is False}
    require(failures == baseline_failures, "Historical graph receipts refer to a different passed set")
    direct = groups["direct_control"]
    observed = Decimal(sum(sum(durations) for stage, durations in groups.items() if stage != "direct_control")) / 1000
    extrapolated = (Decimal(sum(groups["master"])) + Decimal(sum(direct)) * 100 / len(direct)) / 1000

    prompt = load(COST / "prompt-audit.json")["observed"]
    for name, row in prompt.items():
        require(file_sha256(ROOT / row["source_receipt"]) == row["source_receipt_sha256"],
                f"Prompt source receipt SHA-256 mismatch: {name}")
    shared = prompt["master"]["add_special_tokens_false"]
    direct_input = [row["add_special_tokens_false"] for name, row in prompt.items() if name.startswith("direct-")]
    require(direct_input and len(set(direct_input)) == 1, "Direct prompt counts differ across controls")
    scenario = shared + 100 * direct_input[0]
    return {
        "historical_graph_execution_s": {"observed": float(observed), "extrapolated": round(float(extrapolated), 3),
                                         "relative_difference_percent": round(float(100 * (1 - observed / extrapolated)), 2),
                                         "direct_control_s": [value / 1000 for value in direct]},
        "archived_prompt_text_token_counts": {"shared": shared, "direct_controls": direct_input, "scenario": scenario,
                                              "relative_difference_percent": round(100 * (1 - shared / scenario), 2)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-dir", type=Path, help="Also hash master.mp4 and 100 variants in this directory")
    args = parser.parse_args()
    try:
        paint, baseline_failures = verify_paint(args.media_dir)
        report = {"paint": paint, "forest": verify_forest(), "resources": verify_resources(baseline_failures),
                  "001_write_example": verify_write_example()}
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evidence verification failed: {error}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
