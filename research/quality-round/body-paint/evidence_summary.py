"""Summarize actual rendered research arms without changing any gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".runtime/quality-round/body-paint"
OUT = Path(__file__).resolve().parent
BASE = ROOT / ".runtime/paint-grid-format/mixed"
COLOR = "p95_directional_rgb_second_difference"
REFLECTION = "p95_luma_second_difference"


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_window(row, family, name, metric):
    window = row[f"motion_aligned_{family}_diagnostic"][name]
    peak = window[f"{metric}_maximum_frame"]
    return {"frame_p95":window[f"{metric}_p95_across_frames"], "peak":peak[metric],
            "peak_frame":peak["frame"], "triplets":window["measured_triplets"]}


def summarize_paint(work, base_quality):
    quality = read(work / "quality-color-stress.json")
    delivery = read(work / "delivery/delivery.json")
    if quality["hypit_receipt_sha256"] != sha256(work / "delivery/delivery.json"):
        raise ValueError(f"{work.name}: delivery changed during quality review")
    if any(base_quality[name] != quality[name] for name in (
        "frozen_reference_file_sha256", "automatic_limits", "source_track_sha256", "orders_sha256",
    )):
        raise ValueError(f"{work.name}: threshold/reference drift")
    variants = {v["id"]:v for v in delivery["variants"]}
    result = {"name": work.name, "nominal_scope": str(work.relative_to(ROOT)),
              "called_new_original_vae": 0, "called_new_video_main_model": 0,
              "builds":[{"build_id":b["build_id"],"task_s":b["build_wall_s"]} for b in delivery["hypit_builds"]],
              "delivery_sha256":sha256(work/"delivery/delivery.json"), "measures":{}}
    for key, row in quality["variants"].items():
        original = base_quality["variants"][key]
        delivered = variants[key]
        local = work / "delivery" / delivered["file"]
        if not local.is_file() or sha256(local) != delivered["file_sha256"]:
            raise ValueError(f"{key}: actual Hypit file changed")
        lineage = delivered["upstream_source"]
        review = {}
        for part in ("door", "hood"):
            check = row["experimental_motion_color_gate"][part]
            baseline_measure = gate_window(original, "directional_color", part, COLOR)
            observed_measure = gate_window(row, "directional_color", part, COLOR)
            review[part] = {
                "before_color": baseline_measure, "after_color": observed_measure,
                "approved_p95": check["approved_p95_across_frames"],
                "approved_peak": check["approved_maximum_frame_value"],
                "luma_span_ratio_p10_before":original["paint"][part]["source_luma_span_retained_ratio_p10"],
                "luma_span_ratio_p10_after":row["paint"][part]["source_luma_span_retained_ratio_p10"],
                "motion_luma_before":gate_window(original,"reflection",part,REFLECTION),
                "motion_luma_after":gate_window(row,"reflection",part,REFLECTION),
            }
        result["measures"][key] = {
            "before_strict_pass": original["automatic_screen_pass"],
            "after_strict_pass": row["automatic_screen_pass"],
            "checks": row["checks"], "regions": review,
            "before_file_sha256": original["media"]["file_sha256"],
            "after_file_sha256": delivered["file_sha256"], "audio_pcm_sha256": delivered["decoded_pcm_sha256"],
            "archive_v3_latent_sha256": lineage["edited_latent_sha256"],
            "archive_native_decode_video_sha256": lineage["vae_decode"]["output_sha256"],
            "same_pigment_anchor": lineage.get("neutral_material_anchor",{}).get("id"),
            "method":lineage["motion_chroma_refinement"],
            "full_hypit_receipt":str((work/"delivery/delivery.json").relative_to(ROOT)),
            "frame_count":delivered["decoded_frames"], "hypit_crf":delivered["delivery_crf"],
        }
    return result


def representative_receipts():
    wagon_work = WORK / "wagon-selective-detail4"
    wagon = read(wagon_work / "body-audit.json")
    body_delivery = wagon_work / "delivery/delivery.json"
    wagon_video = OUT / "videos/wagon-refined.mp4"
    if sha256(body_delivery) != wagon["delivery_sha256"] or sha256(wagon_video) != wagon["new_output_sha256"]:
        raise ValueError("Published wagon differs from the reviewed Hypit output")
    cases = [{
        "id":"wagon-tree-texture", "scope":wagon["scope"],
        "after_path":str(wagon_video.relative_to(ROOT)), "hypit_receipt_sha256":wagon["delivery_sha256"],
        "master_video_sha256":wagon["master_output_sha256"], "before_video_sha256":wagon["before_output_sha256"],
        "after_video_sha256":wagon["new_output_sha256"], "checks":wagon["checks"],
        "actual_detail_error":wagon["actual_encoded_detail_mae_before_after"],
    }]
    for key, arm, asset in (
        ("variant-075", "paint-delta3-crf1", "paint-075-refined.mp4"),
        ("variant-003", "paint-delta3-crf1", "paint-003-refined.mp4"),
        ("variant-010", "paint-panel-rescue-v2-crf2", None),
        ("variant-082", "paint-panel-rescue-v1", None),
        ("variant-083", "paint-panel3-crf1", None),
    ):
        experiment = WORK / arm
        hypit_path = experiment / "delivery/delivery.json"
        delivery = read(hypit_path)
        audit = read(experiment / "quality-color-stress.json")
        baseline = read(BASE / "quality-color-stress.json")["variants"][key]
        variant = next(row for row in delivery["variants"] if row["id"] == key)
        material = variant["upstream_source"]
        file = OUT / "videos" / asset if asset else experiment / "delivery" / variant["file"]
        if (sha256(hypit_path) != audit["hypit_receipt_sha256"] or sha256(file) != variant["file_sha256"]
                or not audit["variants"][key]["automatic_screen_pass"]):
            raise ValueError(f"{key} differs from the audited output")
        cases.append({
            "id":key, "scope":"representative strict paint order from original H3 latent and archived rank-three decode",
            "after_path":str(file.relative_to(ROOT)), "hypit_receipt_sha256":audit["hypit_receipt_sha256"],
            "hypit_build_id":variant["hypit_build_id"], "master_video_sha256":delivery["master"]["file_sha256"],
            "before_video_sha256":baseline["media"]["file_sha256"], "after_video_sha256":variant["file_sha256"],
            "edited_latent_sha256":material["edited_latent_sha256"],
            "archived_vae_output_sha256":material["vae_decode"]["output_sha256"],
            "audio_pcm_sha256":variant["decoded_pcm_sha256"], "checks":audit["variants"][key]["checks"],
        })
    path = OUT / "representative-receipts.json"
    path.write_text(json.dumps({"representatives":cases}, ensure_ascii=False, indent=2)+"\n")


def summarize():
    base_quality = read(BASE / "quality-color-stress.json")
    paint, wagon = [], []
    for candidate in sorted(WORK.iterdir()):
        if (candidate.is_dir() and not candidate.name.startswith("paint-all-")
                and (candidate / "quality-color-stress.json").is_file()):
            paint.append(summarize_paint(candidate,base_quality))
        if candidate.is_dir() and (candidate / "body-audit.json").is_file():
            audit = read(candidate/"body-audit.json")
            if sha256(candidate/"delivery/replacement.mp4") != audit["new_output_sha256"]:
                raise ValueError(f"{candidate.name}: actual full-video hash drift")
            wagon.append({"case":candidate.name,"path":str(candidate.relative_to(ROOT)), **audit})
    data = {
        "measurements": "confirmed completed original H3 material lineage plus actual local Hypit review",
        "prior_paint_strict_pass_count": base_quality["automatic_pass_count"],
        "prior_paint_still_flagged_ids": [k for k,v in base_quality["variants"].items() if not v["automatic_screen_pass"]],
        "paint_experiments": paint, "side_view_wagon_experiments": wagon,
        "paint_full_cohort_rechecks": [read(path) for path in sorted(OUT.glob("cohort-*.json"))],
        "reexamination_limits":"Existing gate values are frozen. Separate visual review, held-out masters and commercial signoff remain.",
    }
    (OUT / "evidence.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    representative_receipts()
    for p in paint:
        print(p["name"], [k for k,v in p["measures"].items() if v["after_strict_pass"]],flush=True)
    for w in wagon:
        print(w["case"], "pass" if all(w["checks"].values()) else "failed",flush=True)


if __name__ == "__main__":
    summarize()
