"""Verify the locked wheel reference or independently screen an original H3 take."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/three-case-followup/wheel"
FROZEN = ROOT / "research/transfer-validation/wheels"
sys.path.insert(0, str(FROZEN))
import long_window
import screen

PLAN = ROOT / "research/production-proof/wheel/reference-plan.json"
REFERENCE_RECORDED_POSES = ROOT / ".runtime/funding-pilot/wheel/screen/zurich-stock/wheel-poses.json"
REFERENCE_STOCK = ROOT / "h3-live-studio/.runtime/archive/realcar-pilot/29/render-and-reference/pexels-shot.mp4"
CLOCK_MARKS = (0, 24, 48, 72, 96, 120, 143)
CONTACT_GAP_LIMIT = 3.0
WHEELS = ("rear", "front")


def verify_timeline(path, frames):
    payload = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate,duration",
        "-of", "json", str(path),
    ])
    stream = json.loads(payload)["streams"][0]
    if (int(stream["nb_read_frames"]), stream["avg_frame_rate"], float(stream["duration"])) != (frames, "24/1", frames / 24):
        raise ValueError("Unexpected source frame count, rate, or displayed duration.")
    return stream


def decode(path, count, filters):
    payload = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1", "-i", str(path), "-an",
        "-vf", filters, "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ], timeout=35)
    return np.frombuffer(payload, dtype=np.uint8).reshape(count, screen.HEIGHT, screen.WIDTH, 3)


def contact_motion(gray, poses, diagnostics):
    """Return image-domain speed from roadway features and both individual tire contacts."""
    metrics = []
    masks = list(map(screen.road_mask, poses))
    stock = screen.motion.original_spoke_check(gray, poses)
    for i, keeps_road in enumerate(diagnostics["road_movers"]):
        if not keeps_road:
            continue
        lo, hi = max(0, i - 1), min(len(poses) - 1, i + 2)
        before, after = np.array([
            [poses[f][key]["tire_contact"] for key in WHEELS] for f in (lo, hi)
        ], dtype=np.float64)
        transform, tracks, inliers, error = screen.motion.road_transform(gray[lo], gray[hi], masks[lo], masks[hi], before)
        if transform is None or error is None or error > .55:
            continue
        direction = after[1] - after[0]
        direction /= np.linalg.norm(direction)
        displacement = (after - cv2.perspectiveTransform(before[None], transform)[0]) @ direction
        road_rate = (displacement * np.sign(direction[0]) / (hi - lo)).tolist()
        note = {}
        for key, road, angular_velocity in zip(WHEELS, road_rate, diagnostics["road_steps"][i], strict=True):
            polar = stock[key]["observations"][i]
            spoke_angle = polar["best_step_rad"] if polar["resolvable"] else None
            note[key] = {
                "start_contact_xy": poses[lo][key]["tire_contact"],
                "end_contact_xy": poses[hi][key]["tire_contact"],
                "road_relative_px_per_frame": float(road),
                "road_implied_rotation_rad_per_frame": float(angular_velocity),
                "measured_spoke_rotation_rad": spoke_angle,
                "spoke_direction_matches": (
                    bool(road * spoke_angle > 0) if spoke_angle is not None and abs(spoke_angle) >= screen.RIM_DEADBAND_RAD
                    else None
                ),
            }
        metrics.append({
            "source_pair_start": i, "motion_fit_endpoints": [lo, hi],
            "road_inliers": int(inliers), "road_point_tracks": int(tracks),
            "median_road_reprojection_error_px": float(error),
            "wheels": note,
        })
    summary = {}
    for key in WHEELS:
        rates = [abs(event["wheels"][key]["road_relative_px_per_frame"]) for event in metrics]
        signs = [event["wheels"][key]["spoke_direction_matches"] for event in metrics
                 if event["wheels"][key]["spoke_direction_matches"] is not None]
        summary[key] = {
            "road_speed_median_abs_px_per_frame": float(np.median(rates)) if rates else None,
            "road_speed_p90_abs_px_per_frame": float(np.quantile(rates, .9)) if rates else None,
            "independent_spoke_and_road_pairs": len(signs),
            "independent_same_direction_pairs": sum(signs),
        }
    return {"road_speed_units": "Pixels per source frame at 576x384. Physical speed requires a calibrated scene scale.",
            "summary": summary, "events": metrics}


def compare_frames(left, right):
    errors = np.empty((len(left), len(right)), dtype=np.float32)
    # Native matching uses absolute picture differences, including the road texture and car silhouette.
    # A nearest original frame is selected independently for each delivered frame.
    prepared = np.stack([cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA) for frame in right]).astype(np.int16)
    for i, picture in enumerate(left):
        current = cv2.resize(picture, (96, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        errors[i] = np.abs(prepared - current).mean(axis=(1, 2, 3))
    return errors


def measure_original_reference(native, poses):
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in native])
    screen.FRAMES = len(native)
    try:
        adjacent, arrays = screen.motion_evidence(gray, poses)
        physical = contact_motion(gray, poses, arrays)
    finally:
        screen.FRAMES = 144
    return {
        "adjacent_native_pairs": len(native) - 1,
        **{key: adjacent[key] for key in ("two_wheel_road_motion_pairs", "nonzero_stock_spoke_pairs",
                                          "joint_pairs", "joint_same_direction_pairs",
                                          "rear_rim_visible_frames", "front_rim_visible_frames")},
        **physical,
    }


def check_reference():
    plan = screen.read(PLAN)
    entry = plan["model_reference_video"]
    reference = ROOT / entry["local_file"]
    sha = screen.sha(reference)
    if sha != entry["sha256"] or screen.sha(REFERENCE_STOCK) != plan["original_camera_asset"]["sha256"]:
        raise ValueError("Reference bytes differ from the archived binding.")
    stream = verify_timeline(reference, 144)
    begin, last = entry["source_frames_inclusive"]
    native_count = last - begin + 1
    crop = ",".join((
        f"trim=start_frame={begin}:end_frame={last+1}",
        "crop=1620:1080:150:0", "scale=576:384:flags=lanczos"
    ))
    native = decode(REFERENCE_STOCK, native_count, crop)
    prepared = decode(reference, 144, "scale=576:384:flags=lanczos")
    distances = compare_frames(prepared, native)
    mapping = distances.argmin(axis=1)
    expected = np.repeat(np.arange(native_count), 2)
    if not np.array_equal(mapping, expected):
        raise ValueError("Prepared cadence is not exactly two adjacent displays per distinct source picture.")
    archive_rows = screen.read(REFERENCE_RECORDED_POSES)["frames"]
    # First complete proof used source-frame 48 as the origin.
    poses = [row | {"frame": j} for j, row in enumerate(archive_rows[begin-48:last-47])]
    if len(poses) != native_count:
        raise ValueError("The source role lacks prior measured wheel poses.")
    measured = measure_original_reference(native, poses)
    conditioning_frames = max(i for i in range(5, 145) if (i - 5) % 17 == 0)
    conditioning_unique = int(mapping[conditioning_frames - 1]) + 1
    measured_conditioning = measure_original_reference(native[:conditioning_unique], poses[:conditioning_unique])
    evidence = {
        "scope": "Authentic stock preflight; the future original H3 output is a separate condition.",
        "raw_reference_sha256": sha,
        "original_stock_sha256": screen.sha(REFERENCE_STOCK),
        "previous_plan_sha256": screen.sha(PLAN),
        "native_reference_poses_sha256": screen.sha(REFERENCE_RECORDED_POSES),
        "frame_stream": stream,
        "chronology": {
            "unique_native_frames": native_count,
            "native_frame_indices": list(range(begin, last + 1)),
            "per_output_frame_best_unique_source_index": (mapping + begin).tolist(),
            "readback_match_mean_rgb_error_p95": float(np.quantile(distances[np.arange(len(mapping)), mapping], .95)),
            "only_native_unrepeated_pairs_count_for_physical_measurements": True,
        },
        "native_72_frame_movement": measured,
        "installed_h3_ref2va_conditioning_clock": {
            "author_reference_frames": 144,
            "reference_frames_retained_by_installed_encoder_rule": conditioning_frames,
            "rule": "The installed original Ref2VA node fits a reference VAE window with frame count congruent to 5 modulo 17.",
            "distinct_authentic_source_frames_retained": conditioning_unique,
            "authentic_source_frames_inclusive": [begin, begin + conditioning_unique - 1],
            "expected_whole_shot_output_frames": 144,
            "retained_authentic_source_preflight": measured_conditioning,
            "generated_motion_results_are_independently_measured": True,
        },
        "original_H3_request": plan["planned_graph"],
        "actual_h3_receipt": None,
        "request_binding_sha256": hashlib.sha256(
            json.dumps({"reference_sha256": sha, "request": plan["planned_graph"]},
                       ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    screen.write(WORK / "reference-preflight.json", evidence)
    print(json.dumps({
        "native_unique_frames": native_count,
        "motion_pairs": {key: evidence["native_72_frame_movement"][key] for key in
                         ("two_wheel_road_motion_pairs", "nonzero_stock_spoke_pairs", "joint_pairs", "joint_same_direction_pairs")},
        "physical": measured["summary"], "reference_sha256": sha,
        "reference_internal_vae_frames": conditioning_frames,
        "reference_internal_unique_source_frames": conditioning_unique,
    }, ensure_ascii=False))


def fixed_anchors(data):
    frames = np.asarray(data["anchor_frames"])
    radii = np.asarray(data["rear_then_front_outer_tire_ellipses"], dtype=np.float64)
    absent = set(data.get("frames_without_both_tire_outlines", []))
    width, height = data.get("native_annotation_size", (384, 256))
    if (frames[0] != 0 or frames[-1] != 143 or np.any(np.diff(frames) <= 0)
            or radii.shape != (len(frames), 2, 4) or not np.all(np.isfinite(radii))
            or np.any(radii[:, :, 2:] <= 0) or any(i < 0 or i > 143 for i in absent)):
        raise ValueError("Bind native frame-zero geometry through frame 143 and record absent wheels explicitly.")
    series = np.column_stack([np.interp(range(144), frames, values)
                              for values in radii.reshape(len(frames), 8).T]).reshape(144, 2, 4)
    angles = np.arange(96) * 2 * np.pi / 96
    outlines = []
    for i, pair in enumerate(series):
        if i in absent:
            continue
        for cx, cy, rx, ry in pair:
            polygon = np.column_stack(((cx + rx * np.cos(angles)) / width,
                                       (cy + ry * np.sin(angles)) / height)).tolist()
            outlines.append({"kind": "wheels", "start_frame": i, "end_frame": i, "polygon": polygon, "polygon_end": polygon})
    return {"exclude": outlines}


def contact_gate(data):
    marks = data["same_frame_contact_audit"]
    scale = screen.WIDTH / data.get("native_annotation_size", (384, 256))[0]
    if tuple(row["frame"] for row in marks) != CLOCK_MARKS:
        raise ValueError("Manually review both original contact points at all predetermined frames.")
    gaps = {}
    for row in marks:
        frame_gaps = {}
        for key in WHEELS:
            view = row[key]
            if not view["both_tire_and_pavement_visible"]:
                frame_gaps[key] = None
                continue
            tire = np.asarray(view["tire_bottom_native_xy"], dtype=np.float64)
            road = np.asarray(view["tire_road_join_native_xy"], dtype=np.float64)
            if tire.shape != (2,) or road.shape != (2,) or not np.all(np.isfinite(np.r_[tire, road])):
                raise ValueError("Use original screen coordinates for actual tire edge and observed pavement join.")
            frame_gaps[key] = float(np.linalg.norm(tire-road)*scale)
        gaps[str(row["frame"])] = frame_gaps
    return {"frames": gaps, "limit_px_at_576_width": CONTACT_GAP_LIMIT,
            "pass": all(value is not None and value <= CONTACT_GAP_LIMIT for row in gaps.values() for value in row.values())}


def generation_isolation_verified(receipt):
    compute = receipt.get("compute")
    private_cpu = compute == "isolated original H3 on CPU"
    private_npu_cpu_vae = compute == "isolated original H3 on capped NPU with CPU VAE and text encoder"
    private_npu_video_vae = compute == "isolated original H3 on capped NPU with native video VAE and CPU text encoder"
    private_npu = private_npu_cpu_vae or private_npu_video_vae
    if private_cpu or private_npu:
        device = "cpu" if private_cpu else "npu"
        resource_guard = private_cpu or (
            receipt.get("npu_fraction") == .125 and receipt.get("production_queue_submissions") == 0
        )
        if private_npu_video_vae and receipt.get("video_vae_device") != "npu":
            return False
        if private_npu_cpu_vae and receipt.get("video_vae_device", "cpu") != "cpu":
            return False
        return (
            receipt.get("provider") == "ModelArts" and receipt.get("devices") == [device]
            and receipt.get("reference_kind") == "video" and receipt.get("source_container") == "mp4"
            and receipt.get("conditioned_duration_s") == 6.0 and bool(receipt.get("conditioned_sha256"))
            and receipt.get("production_weights_unchanged") is True
            and receipt.get("production_processes_unchanged") is True and resource_guard
        )
    return (
        receipt.get("provider") == "ModelArts" and receipt.get("service_pids_unchanged") is True
        and receipt.get("queued_when_idle") is True and receipt.get("conditioned_reference_seconds") == 6.0
        and bool(receipt.get("conditioned_reference_sha256"))
    )


def check_output(source, receipt_file, annotations, reference_variant="locked-576", request_binding=None):
    receipt = screen.read(receipt_file)
    data = screen.read(annotations)
    plan = screen.read(PLAN)
    config = plan["planned_graph"]
    sha = screen.sha(source)
    expected_reference_sha = plan["model_reference_video"]["sha256"]
    expected_prompt = config["prompt"]
    binding_sha = None
    generation_mode = "ordinary H3 Ref2VA generation from the bound reference"
    denoise = None
    expected_raster = (576, 384) if reference_variant == "initialized-minimal-spokes-576" else (384, 256)
    report_path = WORK / "output-preflight.json"
    if reference_variant == "validated-384":
        resized = screen.read(WORK / "reference-native-384-preflight.json")
        alternate = WORK / resized["alternate_file_name"]
        if (resized["source_file_sha256"] != expected_reference_sha
                or len(resized["exact_same_144_output_frame_timestamps"]) != 144
                or not resized["frozen_four_frame_with_distinct_original_source_endpoints"]["pass"]
                or screen.sha(alternate) != resized["alternate_reference_sha256"]):
            raise ValueError("Alternate reference must match the already verified 384x256 input and frozen clock.")
        expected_reference_sha = resized["alternate_reference_sha256"]
        report_path = WORK / "output-preflight-384.json"
    elif reference_variant in ("guided-spokes-384", "initialized-spokes-384", "initialized-low-spokes-384",
                              "initialized-minimal-spokes-384", "initialized-minimal-spokes-576"):
        if request_binding is None:
            raise ValueError("The guided wheel trial requires the original request binding.")
        binding = screen.read(request_binding)
        staged = screen.read(WORK / f"reference-spokes-{expected_raster[0]}-preflight.json")
        atlas = staged["optional_reference_image"]
        actual_ref = WORK / staged["reference_file"]
        actual_atlas = WORK / atlas["file"]
        expected_reference_sha = staged["reference_sha256"]
        expected_prompt = binding["prompt"]
        binding_sha = screen.sha(request_binding)
        expected_denoise = {
            "initialized-spokes-384": .20,
            "initialized-low-spokes-384": .06,
            "initialized-minimal-spokes-384": .02,
            "initialized-minimal-spokes-576": .02,
        }.get(reference_variant)
        report_path = WORK / {
            "guided-spokes-384": "output-preflight-guided-384.json",
            "initialized-spokes-384": "output-preflight-initialized-384.json",
            "initialized-low-spokes-384": "output-preflight-initialized-low-384.json",
            "initialized-minimal-spokes-384": "output-preflight-initialized-minimal-384.json",
            "initialized-minimal-spokes-576": "output-preflight-initialized-minimal-576.json",
        }[reference_variant]
        if (screen.sha(actual_ref) != expected_reference_sha or screen.sha(actual_atlas) != atlas["sha256"]
                or not staged["readback_frozen_four_frame"]["pass"]
                or binding.get("reference_sha256") != expected_reference_sha or binding.get("anchor_sha256") != atlas["sha256"]
                or binding.get("seed") != config["seed"] or binding.get("compute_route") != "bounded-npu"
                or binding.get("video_vae_device") not in ("cpu", "npu")
                or not receipt.get("conditioned_anchor_sha256")
                or any(receipt.get(k) != binding[k] for k in
                       ("anchor_sha256", "video_vae_device", "video_vae_matrix", "compute_route"))):
            raise ValueError("Guided video, authentic wheel atlas and declared VAE placement must all match the bound trial.")
        if expected_denoise is not None:
            denoise = binding.get("denoise")
            if (binding.get("start_mode") != "video-latent" or denoise != expected_denoise
                    or receipt.get("start_mode") != "video-latent" or receipt.get("denoise") != denoise
                    or not receipt.get("video_latent_sha256")):
                raise ValueError("Initialized trial must execute the original H3 VAE initialization and exactly bound denoise.")
            generation_mode = "original H3 Ref2VA conditioned and initialized from the authentic video VAE latent"
        elif binding.get("start_mode") is not None or receipt.get("start_mode") is not None:
            raise ValueError("Keep ordinary guided generation and explicit video-latent initialization as distinct trials.")
    if (sha != receipt.get("video_sha256") or sha != data.get("generated_video_sha256")
            or receipt.get("model") != config["checkpoint"] or receipt.get("graph_count") != 1
            or receipt.get("reference_sha256") != expected_reference_sha
            or receipt.get("seed") != config["seed"] or receipt.get("steps") != config["steps"]
            or receipt.get("prompt") != expected_prompt or not generation_isolation_verified(receipt)):
        raise ValueError("The file, native H3 receipt, frozen request and original-frame wheel anchors disagree.")
    stream = verify_timeline(source, 144)
    if ((stream["width"], stream["height"]) != expected_raster
            or tuple(data.get("native_annotation_size", (384, 256))) != expected_raster):
        raise ValueError("Source and annotations must match the exact planned native raster.")
    source_audio_streams = len(json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
        "-of", "json", str(source),
    ], timeout=15))["streams"])
    absent = set(data.get("frames_without_both_tire_outlines", []))
    if any(not isinstance(i, int) or not 0 <= i < 144 for i in absent):
        raise ValueError("Absent two-wheel annotations must refer to generated frame 0 through 143.")
    both_visible_count = 144 - len(absent)
    if both_visible_count < 100:
        screen.write(report_path, {
            "generated_native_h3_source_receipt_sha256": screen.sha(receipt_file),
            "h3_output_sha256": sha,
            "reference_sha256": expected_reference_sha,
            "request_binding_sha256": binding_sha,
            "generation_mode": generation_mode,
            "denoise": denoise,
            "compute": receipt.get("compute", "deployed native ModelArts graph"),
            "anchor_sha256": screen.sha(annotations),
            "native_picture_count": 144,
            "source_audio_streams": source_audio_streams,
            "frames_with_both_tire_outlines": both_visible_count,
            "raw_motion_measurement_requires_at_least_100_annotatable_frames": True,
            "passes_motion_and_contacts_before_visual_qc": False,
            "whole_shot_visual_qc_required_before_replacement": True,
        })
        print("Insufficient frames with two directly visible tire outlines for the frozen enrollment.")
        return
    if data["facing"] not in ("left", "right"):
        raise ValueError("Declare which way the visible car faces before measuring its motion.")
    annotation = fixed_anchors(data)
    selected = {
        "locked-576": "protected-generated-mother",
        "validated-384": "protected-generated-mother-384",
        "guided-spokes-384": "protected-generated-mother-guided-384",
        "initialized-spokes-384": "protected-generated-mother-initialized-384",
        "initialized-low-spokes-384": "protected-generated-mother-initialized-low-384",
        "initialized-minimal-spokes-384": "protected-generated-mother-initialized-minimal-384",
        "initialized-minimal-spokes-576": "protected-generated-mother-initialized-minimal-576",
    }[reference_variant]
    measured = "covered-ferry-exit" if data["facing"] == "left" else "native-right-travel"
    images = decode(source, 144, "scale=576:384:flags=lanczos")
    gray, poses, _ = screen.fit(measured, images, annotation)
    adjacent, arrays = screen.motion_evidence(gray, poses)
    physical = contact_motion(gray, poses, arrays)
    folder = WORK / "screen" / selected
    folder.mkdir(parents=True, exist_ok=True)
    screen.write(folder / "wheel-poses.json", {"width": 576, "height": 384, "frames": poses})
    long_window.WORK = WORK
    long_window.source_for = lambda _: source
    long_window.old = type("NativeFrames", (), {"read": lambda *_, **__: images})
    four = long_window.observe(selected)
    contacts = contact_gate(data)
    duplicates = [i for i in range(143) if np.array_equal(images[i], images[i+1])]
    # Preserve the released screens' results. Additionally prevent any literal
    # repeated picture from providing independent evidence in a qualified take.
    unique_timeline = len({hashlib.sha256(im).hexdigest() for im in images}) == 144
    scope = {
        "generated_native_h3_source_receipt_sha256": screen.sha(receipt_file),
        "h3_output_sha256": sha,
        "reference_sha256": expected_reference_sha,
        "request_binding_sha256": binding_sha,
        "generation_mode": generation_mode,
        "denoise": denoise,
        "compute": receipt.get("compute", "deployed native ModelArts graph"),
        "anchor_sha256": screen.sha(annotations),
        "native_picture_count": 144,
        "source_audio_streams": source_audio_streams,
        "exact_adjacent_duplicate_sources": duplicates,
        "all_144_frames_are_distinct": unique_timeline,
        "frozen_adjacent": adjacent,
        "frozen_four_frame": four,
        "independent_road_and_original_spokes": physical,
        "ground_registration_check": contacts,
        "passes_motion_and_contacts_before_visual_qc": (
            unique_timeline and adjacent["passed_observability"] and four["pass"] and contacts["pass"]),
        "whole_shot_visual_qc_required_before_replacement": True,
    }
    np.savez_compressed(folder / "motion.npz", **arrays)
    screen.write(report_path, scope)
    print(json.dumps({"adjacent": adjacent, "long": {k: v for k, v in four.items() if k != "measured"},
                      "physical": physical["summary"], "contact": contacts}, ensure_ascii=False))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    mode.add_parser("reference")
    output = mode.add_parser("output")
    output.add_argument("--video", required=True, type=Path)
    output.add_argument("--receipt", required=True, type=Path)
    output.add_argument("--annotations", required=True, type=Path)
    output.add_argument("--reference-variant", default="locked-576",
                        choices=("locked-576", "validated-384", "guided-spokes-384", "initialized-spokes-384",
                                 "initialized-low-spokes-384", "initialized-minimal-spokes-384",
                                 "initialized-minimal-spokes-576"))
    output.add_argument("--request-binding", type=Path)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.mode == "reference":
        check_reference()
    else:
        check_output(args.video, args.receipt, args.annotations, args.reference_variant, args.request_binding)
