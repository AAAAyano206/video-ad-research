#!/usr/bin/env python3
"""Route the fixed 100 orders through recorded shared methods in their given order.

Repeat --candidate RUN_DIR DELIVERY_DIR QUALITY_JSON in routing precedence.
Successful assembly stages decoded pictures for a new Hypit delivery and full-grid
quality check. Each --out must be a new directory, including diagnostic runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from delivery import ORDER_IDS, ROUTED_CRFS, TIMELINE, native, require_hash


ROOT = Path(__file__).resolve().parents[2]
FRESH = ROOT / ".runtime/fresh100"
MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
PCM = "5dc2ee94116b4db934a756f4c8c2569a1841c388a572f0585120ababe087a0fd"
PROJECTION_TOLERANCE = 1e-5
MATCHED_BASIS = "same-shot, same-light source paint tracks from the hash-bound H3 lighting guides"
CALIBRATION_KEYS = ("paint_measurement_baseline", "frozen_reference_file_sha256", "source_track_sha256",
                    "original_h3_master_sha256", "frozen_red_measurement", "frozen_red_same_light_ablation_noise",
                    "automatic_limits", "minimum_sibling_distinction", "motion_reflection_calibration_diagnostic")
GRAPH_TYPES = {"VAELoader", "LoadLatent", "VAEDecode", "ImageFromBatch", "CreateVideo", "SaveVideo"}
LOCAL_CAPABILITIES = {"inspect-media", "normalize-media", "transform-media"}


def book(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def indexed(rows: Iterable[dict], order_specs: dict) -> dict[str, dict]:
    rows = list(rows)
    result = {row["id"]: row for row in rows}
    require(len(result) == len(rows) and set(result) <= set(order_specs), "Unexpected or duplicate order identity.")
    return result


def source_contract(source: dict, master: str) -> None:
    weight = source["weight_guard"]
    require(source["master_sha256"] == master and source["original_h3_vae_native_shape"] == [1, 24, 47, 24, 36]
            and source["resident_processes_unchanged"] is True
            and type(source["text_to_video_calls"]) is int and source["text_to_video_calls"] == 0
            and type(source["main_model_denoising_steps"]) is int and source["main_model_denoising_steps"] == 0
            and not any(source.get(key) for key in ("comparison_as_donor", "previous_batch_as_donor"))
            and weight["projection"] == "post_quant_conv" and weight["rank"] == 3
            and weight["production_weight_written"] is False and sha256(weight["matrix_slice_sha256"]),
            "Candidate must derive from isolated native H3 VAE edits and the frozen master.")


def build_proof(folder: Path, build: dict) -> tuple[Path, dict[str, Path], dict]:
    label, identifier = build["name"], build["build_id"]
    require(re.fullmatch(r"mother|group-\d+", label) is not None
            and re.fullmatch(r"bld_[0-9A-Za-z_]+", identifier) is not None,
            "Invalid local Hypit build identity.")
    work = folder.with_name(f".{folder.name}.hypit-work")
    checkpoint, checkpoint_sha = book(work / f"{label}.json")
    name = checkpoint["run"]
    require(Path(name).name == name and name.startswith(label + "-") and checkpoint["build"] == build,
            f"Hypit checkpoint cannot be bound to {identifier}.")
    project = work / name / "hypit"
    plan, plan_sha = book(project / "logs" / f"{label}-plan.json")
    executed, execution_sha = book(project / "logs" / f"{label}-execution.json")
    result, result_sha = book(project / "logs" / f"{label}-build.json")
    names = build["targets"]
    targets = [f"{name}.video" for name in names]
    count = 3 * len(targets)
    require(plan["ok"] is True and plan["targets"] == targets and plan["providerRequestCount"] == 0
            and plan["unresolvedRequestCount"] == 0 and plan["localRequestCount"] == count
            and {record["endpoint"] for record in plan["providers"]} == {"media.local"}
            and result["build"]["id"] == executed["build"] == identifier
            and result["build"]["targets"] == targets and result["build"]["result"]["state"] == "complete"
            and executed["omittedRecords"] == 0
            and sum(row["kind"] == "completed" and row["endpoint"] == "media.local"
                    for row in executed["records"]) == count,
            f"Hypit execution evidence did not close {identifier} through local media targets.")
    profile_bytes = (project.parent / "video-profile.jsonl").read_bytes()
    events = [json.loads(line) for line in profile_bytes.splitlines()]
    qualities = {row["crf"] for row in events}
    require(events == checkpoint["encoder_events"] and len(qualities) == 1
            and all(type(value) is int and 0 <= value <= 51 for value in qualities)
            and sum(event["operation"] == "transform" for event in events) == len(targets),
            f"Hypit encoding profile was not applied to all targets of {identifier}.")
    evidence = {"checkpoint_sha256": checkpoint_sha, "plan_sha256": plan_sha,
                "execution_sha256": execution_sha, "build_result_sha256": result_sha,
                "encoder_crf": next(iter(qualities)), "encoder_log_sha256": hashlib.sha256(profile_bytes).hexdigest()}
    return project, native.artifacts(project, identifier, names), evidence


class Candidate:
    def __init__(self, run: Path, delivery: Path, report: Path, master: str, orders_sha: str, specs: dict):
        self.run, self.delivery, self.report = run, delivery, report
        self.source, self.source_sha = book(run / "decoded/receipts.json")
        self.basis, self.basis_sha = book(run / "basis.json")
        self.hypit, self.hypit_sha = book(delivery / "delivery.json")
        self.quality, self.quality_sha = book(report)
        source_contract(self.source, master)
        self.sources = indexed(self.source["orders"], specs)
        self.delivered = indexed(self.hypit["variants"], specs)
        self.reports = self.quality["variants"]
        methods = {row["method_sha256"] for row in self.sources.values()}
        require(len(methods) == 1 and all(sha256(method) for method in methods), f"Nonuniform source method in {run}.")
        self.method = next(iter(methods))
        self.check_quality(master, orders_sha, specs)
        self.builds = self.check_delivery(master, orders_sha)
        self.active_builds = {}
        self.verify_hypit("master", self.hypit["master"])

    def check_quality(self, master: str, orders_sha: str, specs: dict) -> None:
        report = self.quality
        binding = report.get("bound_native_render_receipt") or {}
        calibration = report.get("motion_reflection_calibration_diagnostic") or {}
        controls = calibration.get("synthetic_controls_only", {})
        targets = self.reports.keys()
        require(report["orders_sha256"] == orders_sha and self.hypit_sha == report["hypit_receipt_sha256"]
                and report["original_h3_master_sha256"] == master == self.basis["master_sha256"]
                and binding.get("source_receipt_sha256") == self.source_sha == self.hypit["upstream_receipts_sha256"]
                and binding.get("basis_receipt_sha256") == self.basis_sha == self.source["basis_receipt_sha256"]
                and binding.get("projection") == self.source["weight_guard"]
                and binding.get("production_weights_written") is False
                and binding.get("frozen_resident_processes_unchanged") is True
                and report["paint_measurement_baseline"] == MATCHED_BASIS
                and bool(report.get("experimental_motion_reflection_gate_audit"))
                and set(controls) == {"whole_probe", "local_strip"}
                and all(item["above_approved_maximum_p95"] is True for item in controls.values())
                and bool(report["hypit_receipt_checks"]) and all(report["hypit_receipt_checks"].values())
                and report["review_required"] is True
                and targets and targets <= self.delivered.keys() and targets <= self.sources.keys()
                and report["requested_variant_count"] == len(targets)
                and all(row["order"] == specs[key] for key, row in self.reports.items())
                and report["automatic_pass_count"] == sum(row["automatic_screen_pass"] is True
                                                           for row in self.reports.values()),
                f"Candidate lacks bound native, matched-light motion-reflection evidence: {self.report}")
        pairs = report["pairs"]
        thresholds = report["minimum_sibling_distinction"]
        require(all(row["tested_median_rgb_mae_minimum"] == thresholds for row in pairs["within_paint_across_lights"])
                and all(row["tested_median_rgb_mae_minimum"] == {"paint": thresholds["paint"]}
                        for row in pairs["within_light_across_paints"]),
                f"Candidate used different sibling test scopes: {self.report}")
        self.calibration_sha = digest({key: report[key] for key in CALIBRATION_KEYS})
        guides = self.basis["encodes"]
        light_names = ["neutral", *(f"light-{light}" for light in sorted({row["light_id"] for row in specs.values()}
                                                                          - {"neutral"}))]
        self.guides = {key: guides[key]["input_sha256"] for key in light_names}
        for key, sha in self.guides.items():
            require_hash(self.run / "basis" / key / "reference.mp4", sha)

    def check_delivery(self, master: str, orders_sha: str) -> dict:
        hypit = self.hypit
        audio = hypit["audio"]
        builds = hypit["hypit_builds"]
        targets = {key: build for build in builds for key in build["targets"]}
        count = len(self.delivered)
        require(hypit["status"] == "complete" and hypit["orders_sha256"] == orders_sha
                and hypit["original_master_sha256"] == hypit["master"]["original_input_sha256"] == master
                and hypit["video"] == TIMELINE
                and hypit["variant_count"] == hypit["unique_variant_input_sha256s"]
                == hypit["unique_decoded_variant_picture_sha256s"] == count
                and sum(len(build["targets"]) for build in builds) == len(targets) == count + 1
                and set(targets) == {"master", *self.delivered}
                and hypit["hypit_local_operations"] == 3 * len(targets)
                and hypit["text_to_video_calls"] == hypit["hypit_external_provider_requests"] == 0
                and hypit["provider_video_profile"]["codec"] == "libx264"
                and all(build["external_provider_requests"] == 0 and set(build["capabilities"]) == LOCAL_CAPABILITIES
                        and build["local_operations"] == 3 * len(build["targets"]) for build in builds)
                and audio["source_decoded_pcm_sha256"] == audio["delivery_decoded_pcm_sha256"] == PCM
                and audio["pcm_identical_to_source"] is True and audio["audio_mode"] == "copy original AAC packets",
                f"Invalid native Hypit delivery or original audio: {self.delivery}")
        return targets

    def verify_hypit(self, key: str, row: dict) -> dict:
        relative = "master.mp4" if key == "master" else f"variants/{key}.mp4"
        quality = self.quality["delivered_master"] if key == "master" else self.reports[key]
        build = self.builds[key]
        require(row["hypit_build_id"] == build["build_id"] and row["file"] == relative
                and row["file_sha256"] == quality["media"]["file_sha256"]
                and row["decoded_frames"] == quality["media"]["decoded_frames"] == TIMELINE["frames"]
                and row["decoded_pcm_sha256"] == quality["media"]["decoded_pcm_sha256"] == PCM,
                f"{key}: assessed file differs from the submitted Hypit receipt.")
        require_hash(self.delivery / relative, row["file_sha256"])
        if build["build_id"] not in self.active_builds:
            self.active_builds[build["build_id"]] = build_proof(self.delivery, build)
        project, artifacts, proof = self.active_builds[build["build_id"]]
        declared = row.get("delivery_crf", self.hypit["provider_video_profile"]["crf"])
        require(proof["encoder_crf"] == declared,
                f"{key}: profile declared by the candidate differs from the actual Hypit encoder.")
        require_hash(project / "assets" / f"{key}.mp4", row["source_sha256"])
        require_hash(artifacts[key], row["hypit_picture_archive_sha256"])
        return proof

    def passing_source(self, key: str, spec: dict, origin_index: dict) -> dict:
        report, delivery, source = self.reports[key], self.delivered[key], self.sources[key]
        checks = report["checks"]
        motion = report["experimental_motion_reflection_gate"]
        required = {"hypit_receipt_matches_decoded_variant_and_vae_input", "scene_light_matches_declared_h3_reference",
                    "original_pcm_48000_stereo_sample_exact", "shared_input_and_method_delivery_receipt",
                    "picture_cfr_576x384_144_at_24_fps_6s", "separable_from_measured_siblings"}
        require(required <= checks.keys() and all(value is True for value in checks.values())
                and set(motion) == {"door", "hood"}
                and all(row["pass"] is True for row in motion.values())
                and delivery["decoded_rgb_frames_sha256"] == report["decoded_rgb_frame_hash_list_sha256"]
                and delivery["order"] == spec and all(source.get(name) == value for name, value in spec.items())
                and delivery["upstream_source"] == source
                and delivery["source_sha256"] == delivery["original_input_sha256"] == source["source_sha256"]
                and source["source_sha256"] not in self.quality["frozen_reference_file_sha256"].values(),
                f"{key}: candidate report cannot be bound to the same order, source and matched-light gate.")
        source_path = self.run / "decoded" / f"{key}.mp4"
        require_hash(source_path, source["source_sha256"])
        build_proofs = self.verify_hypit(key, delivery)
        model_proof = model_origin(self.run, self.source, source, origin_index)
        return {"source": source, "path": source_path, "audit": {
            "candidate": self.run.name, "candidate_report": self.report.name,
            "candidate_method_sha256": self.method, "candidate_report_sha256": self.quality_sha,
            "candidate_delivery_receipt_sha256": self.hypit_sha, "candidate_source_receipt_sha256": self.source_sha,
            "candidate_basis_receipt_sha256": self.basis_sha, "candidate_final_file_sha256": delivery["file_sha256"],
            "candidate_final_picture_sha256": delivery["decoded_rgb_frames_sha256"],
            "candidate_source_sha256": source["source_sha256"], "candidate_hypit_build_id": delivery["hypit_build_id"],
            "candidate_video_crf": build_proofs["encoder_crf"],
            "native_hypit_build_evidence": build_proofs, "native_h3_decode_evidence": model_proof,
            "candidate_automatic_checks": checks,
        }}


def model_origin(run: Path, summary: dict, row: dict, origin_index: dict) -> dict:
    key = row["id"]
    decode = row["vae_decode"]
    graph = [node["class_type"] for node in decode["graph"].values()]
    require(decode["model"] == MODEL and decode["operation"] == "decode" and decode["prompt_id"]
            and decode["input_sha256"] == row["edited_latent_sha256"] and set(graph) == GRAPH_TYPES
            and len(graph) == len(GRAPH_TYPES) and 0 <= row["projection_equivalent_abs_max"] <= PROJECTION_TOLERANCE,
            f"{key}: no actual native VAE-only graph with isolated projection evidence.")
    checked = set()
    predecessors = []
    weight = summary["weight_guard"]
    while True:
        model = run / "model" / key
        if model.is_dir():
            require_hash(model / "edited.latent", decode["input_sha256"])
            require_hash(model / "hero.mp4", decode["output_sha256"])
            local, local_sha = book(model / "decode.json")
            require(all(local[name] == decode[name] for name in ("model", "operation", "input_sha256",
                                                                "output_sha256", "prompt_id", "graph")),
                    f"{key}: local H3 graph receipt differs from the exported source record.")
            return {"original_model_run": run.name, "original_decode_receipt_sha256": local_sha,
                    "edited_latent_sha256": decode["input_sha256"], "model_output_sha256": decode["output_sha256"],
                    "projection_matrix_slice_sha256": weight["matrix_slice_sha256"],
                    "projection_equivalent_abs_max": row["projection_equivalent_abs_max"],
                    "predecessor_receipts": predecessors}
        link, picture_field = ("optical_chroma_predecessor_sha256", "before_chroma_flow_sha256") if (
            "optical_chroma_predecessor_sha256" in summary
        ) else ("upstream_render_receipt_sha256", "prefinish_source_sha256")
        parent_sha = summary.get(link)
        require(parent_sha and parent_sha not in checked and parent_sha in origin_index,
                f"{key}: cannot locate original VAE artifacts for {run}. Add their run with --source-run.")
        checked.add(parent_sha)
        run, parent, entries = origin_index[parent_sha]
        source_contract(parent, summary["master_sha256"])
        ancestor = entries[key]
        require(parent["weight_guard"] == weight and ancestor["vae_decode"] == decode
                and ancestor["edited_latent_sha256"] == row["edited_latent_sha256"]
                and ancestor["projection_equivalent_abs_max"] == row["projection_equivalent_abs_max"]
                and row[picture_field] == ancestor["source_sha256"],
                f"{key}: the finished clip is detached from its original native decode.")
        require_hash(run / "decoded" / f"{key}.mp4", ancestor["source_sha256"])
        predecessors.append({"run": run.name, "receipt_sha256": parent_sha, "source_sha256": ancestor["source_sha256"]})
        summary, row = parent, ancestor


def index_origins(runs: list[Path], explicit: list[Path], specs: dict) -> dict:
    siblings = sorted({path.parents[1] for run in runs for path in run.parent.glob("*/decoded/receipts.json")})
    origins = {}
    for run in dict.fromkeys([*explicit, *runs, *siblings]):
        path = run / "decoded/receipts.json"
        summary, sha = book(path)
        if "orders" in summary:
            origins.setdefault(sha, (run, summary, indexed(summary["orders"], specs)))
    return origins


def copy_verified(path: Path, target: Path, expected: str) -> None:
    shutil.copyfile(path, target)
    require_hash(target, expected)


def assemble(args) -> int:
    ledger, ledger_sha = book(args.orders)
    specs = {order["id"]: order for order in ledger["orders"]}
    require(list(specs) == ORDER_IDS and len(ledger["orders"]) == len(ORDER_IDS), "Expected the original 100 orders.")
    master_sha = ledger["master_sha256"]
    require_hash(args.master, master_sha)
    candidates = [Candidate(*paths, master_sha, ledger_sha, specs) for paths in args.candidate]
    first = candidates[0]
    source_methods = list(dict.fromkeys(candidate.method for candidate in candidates))
    require(all(candidate.calibration_sha == first.calibration_sha and candidate.guides == first.guides
                and candidate.source["weight_guard"] == first.source["weight_guard"] for candidate in candidates),
            "Candidates must use the identical matched-light motion calibration, light guides and weight proof.")
    origins = index_origins([candidate.run for candidate in candidates], args.source_run, specs)
    selected, missing = {}, []
    for key, spec in specs.items():
        for candidate in candidates:
            if candidate.reports.get(key, {}).get("automatic_screen_pass") is True:
                selected[key] = candidate.passing_source(key, spec, origins)
                break
        else:
            missing.append({"order": spec, "attempts": [
                {"candidate": candidate.run.name, "report_sha256": candidate.quality_sha,
                 "failed_checks": [check for check, passed in candidate.reports[key]["checks"].items() if not passed]}
                for candidate in candidates if key in candidate.reports]})
    for field in ("candidate_source_sha256", "candidate_final_picture_sha256"):
        require(len({item["audit"][field] for item in selected.values()}) == len(selected),
                f"Two different orders resolved to the same {field}.")
    require(len({item["source"]["edited_latent_sha256"] for item in selected.values()}) == len(selected),
            "Two different orders resolved to the same edited latent.")
    selector_sha = native.sha(Path(__file__))
    method = digest({"selector_sha256": selector_sha, "ordered_candidate_methods": source_methods,
                     "ordered_candidate_profiles": [candidate.hypit["provider_video_profile"]["crf"]
                                                    for candidate in candidates]})
    selection = {
        "scope": "Automatic candidate routing for a new independent complete-grid audit",
        "status": "all_orders_have_a_screened_candidate" if not missing else "missing_screened_candidates",
        "human_full_video_review_required": True, "new_combined_delivery_and_full_grid_review_required": True,
        "master_sha256": master_sha, "orders_sha256": ledger_sha,
        "shared_method_sha256": method, "selector_sha256": selector_sha,
        "matched_light_motion_calibration_sha256": first.calibration_sha, "matched_light_guide_sha256s": first.guides,
        "candidate_precedence": [{"run": candidate.run.name, "quality_report": candidate.report.name,
                                  "quality_report_sha256": candidate.quality_sha, "method_sha256": candidate.method}
                                 for candidate in candidates],
        "ordered_candidate_method_sha256s": source_methods, "selected_count": len(selected),
        "selected_counts_by_method": dict(Counter(item["audit"]["candidate_method_sha256"] for item in selected.values())),
        "selected_counts_by_video_crf": dict(Counter(item["audit"]["candidate_video_crf"] for item in selected.values())),
        "missing_count": len(missing), "missing": missing,
        "selected": {key: item["audit"] for key, item in selected.items()},
    }
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), f"Choose a fresh assembly or diagnostic output directory: {out}")
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        stage = Path(temp) / "assembly"
        stage.mkdir()
        native.save(stage / "selection.json", selection)
        if not missing and not args.diagnostic_only:
            materialize(stage, args, ledger_sha, master_sha, first, selected, method)
        require(not out.exists(), f"Another process created the assembly output: {out}")
        stage.rename(out)
    print(f"{len(selected)}/100 orders have bound automatic candidates; ledger {out / 'selection.json'}", flush=True)
    return 2 if missing and not args.diagnostic_only else 0


def materialize(stage: Path, args, ledger_sha: str, master_sha: str, basis: Candidate, selected: dict,
                method: str) -> None:
    copy_verified(args.orders, stage / "orders.json", ledger_sha)
    copy_verified(args.master, stage / "master.mp4", master_sha)
    copy_verified(basis.run / "basis.json", stage / "basis.json", basis.basis_sha)
    for key, proof in basis.basis["encodes"].items():
        require(Path(key).name == key and key not in {".", ".."}, "Invalid H3 basis asset name.")
        folder = stage / "basis" / key
        folder.mkdir(parents=True)
        copy_verified(basis.run / "basis" / key / "reference.mp4", folder / "reference.mp4", proof["input_sha256"])
    decoded = stage / "decoded"
    decoded.mkdir()
    rows = []
    for key, picked in selected.items():
        source = picked["source"]
        copy_verified(picked["path"], decoded / f"{key}.mp4", source["source_sha256"])
        rows.append(source | {"method_sha256": method, "source_method_sha256": source["method_sha256"],
                              "routing_selection": picked["audit"]})
    source_fields = ("master_sha256", "text_to_video_calls", "main_model_denoising_steps",
                     "original_h3_vae_native_shape", "weight_guard", "resident_processes_unchanged")
    native.save(decoded / "receipts.json", {key: basis.source[key] for key in source_fields} | {
        "basis_receipt_sha256": basis.basis_sha, "shared_method_sha256": method,
        "selection_receipt_sha256": native.sha(stage / "selection.json"), "hypit_profile_policy": ROUTED_CRFS,
        "orders": rows,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", nargs=3, type=Path, required=True,
                        metavar=("RUN_DIR", "DELIVERY_DIR", "QUALITY_JSON"))
    parser.add_argument("--source-run", action="append", default=[], type=Path,
                        help="Extra native H3 archive providing original VAE artifacts. Sibling runs are discovered automatically.")
    parser.add_argument("--orders", type=Path, default=FRESH / "orders.json")
    parser.add_argument("--master", type=Path, default=FRESH / "sources/master.mp4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostic-only", action="store_true", help="Write only the selection ledger and exit successfully when incomplete.")
    args = parser.parse_args()
    args.candidate = [[path.expanduser().resolve() for path in candidate] for candidate in args.candidate]
    args.source_run = [path.expanduser().resolve() for path in args.source_run]
    args.out = args.out.expanduser().resolve()
    return assemble(args)


if __name__ == "__main__":
    raise SystemExit(main())
