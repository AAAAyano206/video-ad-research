"""Bind genuine H3 stills to a CPU reprojection plan for the 144-frame master."""

import argparse
import json
from pathlib import Path
from uuid import UUID

import numpy as np
from PIL import Image

from late_neutral import review
from register import ANCHOR, HERE, MASTER, MASTER_SHA, REF_DIR, RUNTIME, SIZED, SIZED_SHA, digest


EVIDENCE = HERE / "evidence"
WORK = RUNTIME / "replacement-model-multiview"
FRAME_COUNT = 144
FPS = 24
REQUESTS = {
    8: EVIDENCE / "extra-angles/f008-request.json",
    54: EVIDENCE / "extra-angles/f054-request.json",
    134: EVIDENCE / "late-neutral/late-neutral-control.json",
}
MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
FRAME_PLAN = (8, ANCHOR, 54, 134)
OVERLAP_BLEND = range(40, 46)
WIDTH_HOLDOUT = (39, 43, 47)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_fact(path):
    return {"file": str(path.resolve()), "sha256": digest(path)}


def reference_receipt(run, frame):
    image = run / "reference.png"
    receipt_path = run / "receipt.json"
    receipt = read_json(receipt_path)
    image_sha = digest(image)
    bindings = {
        "provider": "ModelArts",
        "completed": True,
        "model": MODEL,
        "decoded_output": "png",
        "master_sha256": MASTER_SHA,
        "anchor_frame": frame,
        "reference_png_sha256": image_sha,
        "output_sha256": image_sha,
        "source_frame_sha256": digest(run / f"source-f{frame:03d}.png"),
        "production_processes_unchanged": True,
        "new_reference_model_calls": 1,
    }
    if any(receipt.get(key) != value for key, value in bindings.items()):
        raise ValueError("The original H3 PNG, mother, scope or execution receipt does not match")
    UUID(receipt["prompt_id"])
    with Image.open(image) as decoded:
        if decoded.format != "PNG" or decoded.size != (384, 256):
            raise ValueError("Expected the original 384×256 H3 output PNG")
        decoded.load()
    return receipt, {"reference": file_fact(image), "receipt": file_fact(receipt_path),
                     "modelarts_prompt_id": receipt["prompt_id"]}


def check_existing_early(spans):
    evidence = EVIDENCE / "early-registration.json"
    early = read_json(evidence)
    receipt, bound = reference_receipt(REF_DIR, ANCHOR)
    guide = WORK / early["videos"]["registered-guide-early"]["file"]
    if (early["reference_png_sha256"] != receipt["reference_png_sha256"]
            or early["modelarts_reference_prompt_id"] != receipt["prompt_id"]
            or early["original_master_sha256"] != MASTER_SHA or early["sized_master_sha256"] != SIZED_SHA
            or not early["all_original_core_rim_and_contact_guards_exact_before_video_compression"]
            or early["outside_body_union_modified_px"] != 0
            or early["reference_frame"] != ANCHOR or spans != [early["frames_inclusive"]]
            or early["guide_frames"] != 25 or digest(guide) != early["videos"]["registered-guide-early"]["sha256"]):
        raise ValueError("The existing early guide and real f31 source no longer match")
    return bound | {"state": "existing_bounded_cpu_guide", "record": file_fact(evidence),
                    "early_guide": file_fact(guide), "scope": early["scope"]}


def check_annotated_reference(frame, run):
    request_path = REQUESTS[frame]
    request = read_json(request_path)
    trial = request["pending_trial"]
    frozen = trial["retain_for_comparison"]
    expected = {"anchor_sha256": request["picture_1"]["sha256"],
                "secondary_reference_sha256": request["picture_2"]["sha256"]}
    for key in ("picture_1", "picture_2"):
        part = request[key]
        if digest(request_path.parent / part["file"]) != part["sha256"]:
            raise ValueError(f"The approved {key} input board itself changed")
    receipt, bound = reference_receipt(run, frame)
    expected.update(mode=trial["mode"], prompt=trial["prompt"], seed=frozen["seed"], steps=frozen["steps"],
                    extract_frame=frozen["h3_output_extract_frame"], model=frozen["model"])
    mismatch = [key for key, value in expected.items() if receipt.get(key) != value]
    if mismatch:
        raise ValueError(f"Reference used a different frozen request: {', '.join(mismatch)}")
    ann_path = run / "reprojection-annotations.json"
    annotations = read_json(ann_path)
    if annotations.get("reference_png_sha256") != receipt["reference_png_sha256"]:
        raise ValueError("The measurements are not bound to this exact original H3 PNG")
    measured = review(request_path, ann_path)
    links = bound | {"request": file_fact(request_path), "annotations": file_fact(ann_path), "geometry": measured}
    if not measured["passed"]:
        return links | {"state": "rejected", "reason": "The actual H3 photo failed one or more preregistered checks"}

    polygon = np.asarray(annotations["silhouette_polygon_xy"], dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 8 or not np.isfinite(polygon).all():
        raise ValueError("Mark the unretouched sedan silhouette with at least 8 xy polygon points")
    left, top, right, bottom = annotations["bounds_x0_y0_x1_y1_exclusive"]
    actual_bounds = np.r_[polygon.min(axis=0), polygon.max(axis=0) + 1]
    if np.any(abs(actual_bounds - [left, top, right, bottom]) > 2):
        raise ValueError("The hand-marked cutout must agree with the body bounds to within 2 native pixels")
    # A large polygon area and in-frame vertices prevent using blank geometry
    # as a cutout. Human review still checks that the polygon follows the car.
    x, y = polygon.T
    area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
    if area < 0.25 * (right-left) * (bottom-top) or np.any(polygon < 0) or np.any(polygon >= [384, 256]):
        raise ValueError("The sedan cutout must be in frame and cover the marked body")
    return links | {"state": "geometry_and_manual_cutout_accepted", "cutout_area_native_px": round(area, 1)}


def coverage_and_poses():
    full_path = EVIDENCE / "full-geometry/full-geometry.json"
    correction_path = EVIDENCE / "opening-axis/opening-wheel-axis.json"
    full, correction = read_json(full_path), read_json(correction_path)
    track_archive = WORK / "full-geometry" / full["mask_and_position_arrays"]["file"]
    track_sha = digest(track_archive)
    if (digest(MASTER) != MASTER_SHA or digest(SIZED) != SIZED_SHA
            or full["bound_original_master_sha256"] != MASTER_SHA or full["bound_normalized_master_sha256"] != SIZED_SHA
            or full["timebase"] != {"width": 576, "height": 384, "fps": FPS, "frames": FRAME_COUNT}
            or track_sha != full["mask_and_position_arrays"]["sha256"]
            or track_sha != correction["baseline_continuous_white_sha256"]
            or correction["locked_reference_frames"] != list(FRAME_PLAN)
            or correction["new_sparse_axis_result"]["existing_geometry_screen_pass_frames"] != FRAME_COUNT):
        raise ValueError("The corrected geometry, time base or original H3 master changed")
    with np.load(track_archive, allow_pickle=False) as archive:
        poses = archive["camera_pose"]
    if poses.shape != (FRAME_COUNT, 6):
        raise ValueError("Expected one six-value camera pose for every source frame")
    for row in correction["opening_frame_metrics"]:
        frame = row["frame"]
        changed = any(row["addition_from_base_pose"])
        if changed and (frame in FRAME_PLAN or frame > correction["pose_adjustment_last_affected_frame"]):
            raise ValueError("The pose update would change an existing reference camera or extend beyond the correction")
        if changed:
            poses[frame] = row["pose"]
    coverage = correction["view_geometry_after_sparse_correction"]
    spans = {r["reference_frame"]: r["solo_geometry_spans_inclusive"] for r in coverage["reference_ordered_coverage"]}
    if set(spans) != set(FRAME_PLAN):
        raise ValueError("The recorded compatibility screen must include all four named cameras")
    return spans, poses, {"opening_correction": file_fact(correction_path), "base_trajectory": file_fact(track_archive),
                          "max_rotation_from_reference_degrees": coverage["rotation_threshold_degrees"],
                          "min_reference_area_over_target_area": coverage["minimum_reference_raster_area_relative_to_target"]}


def to_spans(frames):
    bounds = []
    for frame in sorted(frames):
        if not bounds or frame > bounds[-1][1] + 1:
            bounds.append([frame, frame])
        else:
            bounds[-1][1] = frame
    return bounds


def create_plan(reference_runs):
    compatible, poses, provenance = coverage_and_poses()
    refs = {ANCHOR: check_existing_early(compatible[ANCHOR])}
    for frame in REQUESTS:
        run = reference_runs.get(frame)
        if run is None:
            refs[frame] = {"state": "pending_actual_h3", "request": file_fact(REQUESTS[frame])}
            continue
        try:
            refs[frame] = check_annotated_reference(frame, run)
        except (OSError, ValueError, TypeError, KeyError) as error:
            refs[frame] = {"state": "rejected", "reason": str(error), "run_directory": str(run)}
    ids = [r["modelarts_prompt_id"] for r in refs.values()
           if r["state"] in {"existing_bounded_cpu_guide", "geometry_and_manual_cutout_accepted"}]
    source_hashes = [r["reference"]["sha256"] for r in refs.values()
                     if r["state"] in {"existing_bounded_cpu_guide", "geometry_and_manual_cutout_accepted"}]
    if len(set(ids)) != len(ids) or len(set(source_hashes)) != len(source_hashes):
        raise ValueError("Each accepted view needs a unique ModelArts job and a distinct original output PNG")

    supported, frames = set(), []
    for frame in range(FRAME_COUNT):
        all_views = [view for view in FRAME_PLAN if any(lo <= frame <= hi for lo, hi in compatible[view])]
        usable = [view for view in all_views if refs[view]["state"] in
                  {"existing_bounded_cpu_guide", "geometry_and_manual_cutout_accepted"}]
        # Only the true overlap can support two-view blending. Where source
        # photography is absent, this plan leaves the frame unsupported.
        primary = 8 if frame < 24 else ANCHOR if frame < 43 else 54 if frame < 81 else 134
        selected = primary if primary in usable else (usable[0] if usable else None)
        fitted = [ANCHOR, 54] if frame in OVERLAP_BLEND and ANCHOR in usable and 54 in usable else []
        if selected is not None:
            supported.add(frame)
        frames.append({"frame": frame, "pts_seconds": round(frame/FPS, 8), "corrected_camera_pose": poses[frame].tolist(),
                       "geometrically_compatible_views": all_views, "accepted_view_candidates": usable,
                       "preferred_view": selected, "blend_eligible_views_if_rgb_checks_pass": fitted})

    pending = set(range(FRAME_COUNT))-supported
    return {
        "scope": "CPU reference intake and reprojection plan only",
        "geometry_pass_frames": FRAME_COUNT, "reference_supported_frames": len(supported),
        "reference_supported_spans_inclusive": to_spans(supported), "remaining_reference_gaps_inclusive": to_spans(pending),
        "ready_for_full_cpu_rgb_trial": not pending and all(
            r["state"] == "geometry_and_manual_cutout_accepted" for frame, r in refs.items() if frame != ANCHOR
        ),
        "already_rendered_early_guide_frames": len(range(24, 49)), "new_frames_rendered": 0,
        "new_h3_vae_hypit_calls": 0, "master": file_fact(MASTER), "geometry": provenance,
        "sources": {frame: links | {"solo_compatibility_spans_inclusive": compatible[frame]}
                    for frame, links in sorted(refs.items())},
        "seam_screen_before_rendering_final_guide": {
            "same_frame_two_source_overlap_inclusive": [38, 48], "reference_pair": [ANCHOR, 54],
            "held_out_from_color_width_and_seam_calibration": list(WIDTH_HOLDOUT),
            "unblended_same_time_views_needed_on_holdouts": True,
            "provisional_max_held_out_width_delta": "max(4 work pixels, 8% of white target width)",
            "provisional_max_held_out_delta_e_76_inside_eroded_common_body": {"median": 6, "p95": 15},
            "adjacent_only_pairs": [{"reference_pair": [8, 31], "left_frame": 23, "right_frame": 24},
                                    {"reference_pair": [54, 134], "left_frame": 80, "right_frame": 81}],
            "adjacent_pairs_have_no_same_frame_photographic_overlap": True,
            "status": "planned; no same-time two-source or adjacent RGB seam results",
        },
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "reprojection-plan")
    parser.add_argument("--reference-run", metavar="FRAME=DIRECTORY", action="append", default=[],
                        help="Completed original H3 run for f8, f54 or f134, with hash-bound manual measurements")
    parser.add_argument("--require-complete", action="store_true",
                        help="Exit 2 unless all 144 frames have eligible genuine references after intake")
    args = parser.parse_args()
    references = {}
    for value in args.reference_run:
        frame, equals, directory = value.partition("=")
        if not equals or not directory or not frame.isdecimal() or int(frame) not in REQUESTS or int(frame) in references:
            parser.error("Each --reference-run must give one unique frame (8, 54, 134) and its directory")
        references[int(frame)] = Path(directory)
    plan = create_plan(references)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "reprojection-plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({key: plan[key] for key in ("reference_supported_frames", "remaining_reference_gaps_inclusive",
                                                  "ready_for_full_cpu_rgb_trial")} | {"plan": str(path)}, indent=2))
    return 2 if args.require_complete and not plan["ready_for_full_cpu_rgb_trial"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
