"""Audit and render the complete CPU-only white sedan trajectory on the frozen shot."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from register import (
    ANCHOR, FONT, FPS, HEIGHT, HERE, MASTER, MASTER_SHA, RUNTIME, SIZED,
    SIZED_SHA, TRACK, WHITE_FIT, WIDTH, digest, read_source, target_geometry, write_clip,
)
from fit_camera import ASSETS, projection, source_observations
from render_reference import paint_proxy, triangle_data


LATE = 134
FROZEN_KEYFRAMES = np.array((ANCHOR, LATE))
FOCAL = 490.
MAX_CONTACT = 3.
MAX_AXLE = 4.
MIN_FRAME_MARGIN = 2.
SURFACE_INPUT_ANGLE_MAX = 5.
MIN_SOURCE_PROJECTED_AREA_RATIO = .50


def angle(vec):
    return np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))


def deltas(left, right):
    return (left-right+180.) % 360. - 180.


def source_geometry():
    body, rings, contacts, mesh_sha = target_geometry("sedan")
    entry = json.loads(WHITE_FIT.read_text())
    track = json.loads(TRACK.read_text())
    fit = entry["targets"]["sedan"]
    if (mesh_sha != fit["mesh_sha256"] or digest(TRACK) != entry["wheel_trace_sha256"]
            or entry["mother_sha256"] != MASTER_SHA or track["source_sha256"] != MASTER_SHA
            or digest(MASTER) != MASTER_SHA or digest(SIZED) != SIZED_SHA):
        raise ValueError("The ground fit, wheel track and authorized sedan proxy must be the frozen source")
    database = fit["road_first"]["tracks"]
    if [r["frame"] for r in database] != list(range(144)):
        raise ValueError("The stored original ground solution has a missing frame")
    pose = np.asarray([row["pose"] for row in database])
    observed = [source_observations(f) for f in track["frames"]]
    original_wheels = np.stack([value[0][[5, 0]] for value in observed])
    original_feet = np.stack([value[1][[1, 0]] for value in observed])
    points = rings[[5, 0]]
    return pose, body, points, contacts[[1, 0]], original_wheels, original_feet, mesh_sha


def smooth_with_frozen_anchors(original):
    smoothed = savgol_filter(original, 7, 3, axis=0, mode="interp")
    index = np.arange(len(original))[:, None]
    nearest_anchor = np.min(np.abs(index-FROZEN_KEYFRAMES[None]), axis=1)
    weight = np.clip(nearest_anchor/5., 0., 1.)
    corrected = original + (smoothed-original)*weight[:, None]
    if not np.array_equal(corrected[FROZEN_KEYFRAMES], original[FROZEN_KEYFRAMES]):
        raise AssertionError("The two prior reference cameras must stay exact")
    return corrected


def measure(pose, body, wheels, ground, source_wheels, source_ground):
    shell = [projection(body, p, FOCAL) for p in pose]
    rims = np.stack([projection(wheels, p, FOCAL) for p in pose])
    feet = np.stack([projection(ground, p, FOCAL) for p in pose])
    source_angles = angle(source_wheels[:, 1]-source_wheels[:, 0])
    rim_angles = angle(rims[:, 1]-rims[:, 0])
    axis = np.abs(deltas(rim_angles, source_angles))
    clear = np.asarray([min(*x.min(axis=0), *(np.array((WIDTH-1, HEIGHT-1))-x.max(axis=0))) for x in shell])
    err = np.linalg.norm(feet-source_ground, axis=2)
    return {"rims": rims, "feet": feet, "axis": axis, "edge": clear, "ground": err,
            "passes": (axis<=MAX_AXLE) & (err.max(axis=1)<=MAX_CONTACT) & (clear>=MIN_FRAME_MARGIN)}


def temporal(pose):
    rotation = Rotation.from_rotvec(pose[:, :3])
    step = rotation[1:]*rotation[:-1].inv()
    advances = np.degrees(step.magnitude())
    acceleration = np.degrees((step[1:]*step[:-1].inv()).magnitude())
    motion = np.linalg.norm(np.diff(pose[:, 3:], axis=0), axis=1)
    return {"rotation_step_p95_deg": float(np.percentile(advances, 95)),
            "rotation_step_max_deg": float(advances.max()),
            "rotation_step_change_p95_deg_per_frame_squared": float(np.percentile(acceleration, 95)),
            "rotate_step_change_max_deg_per_frame_squared": float(acceleration.max()),
            "camera_translation_per_frame_p95_m": float(np.percentile(motion, 95))}


def summarize(value, pose, subset):
    def p95(v):
        return round(float(np.percentile(v, 95)), 4)
    err = value["ground"][subset].max(axis=1)
    return {
        "frames_scored": len(subset), "existing_geometry_screen_pass_frames": int(value["passes"][subset].sum()),
        "contact_le_3_pixels_frames": int((err<=MAX_CONTACT).sum()),
        "axle_le_4_degrees_frames": int((value["axis"][subset]<=MAX_AXLE).sum()),
        "clear_frame_margin_ge_2_pixels_frames": int((value["edge"][subset]>=MIN_FRAME_MARGIN).sum()),
        "maximum_contact_displacement_px": round(float(err.max()), 4), "contact_displacement_p95_px": p95(err),
        "maximum_axis_angle_difference_deg": round(float(value["axis"][subset].max()), 4),
        "axis_angle_difference_p95_deg": p95(value["axis"][subset]),
        "minimum_shell_frame_margin_px": round(float(value["edge"][subset].min()), 4),
        "temporal": {key: round(number, 4) for key, number in temporal(pose).items()},
    }


def spans(active):
    indices = np.flatnonzero(active)
    if not len(indices):
        return []
    return [[int(group[0]), int(group[-1])] for group in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1)]


def view_plan(pose, sizes, good):
    vectors = Rotation.from_rotvec(pose[:, :3])
    mats = vectors.as_matrix()
    cos_dist = (np.einsum("nij,mij->nm", mats, mats)-1)/2
    near = np.degrees(np.arccos(np.clip(cos_dist, -1., 1.)))
    area_ratio = sizes[None]/sizes[:, None]
    compatible = (near<=SURFACE_INPUT_ANGLE_MAX) & (area_ratio>=MIN_SOURCE_PROJECTED_AREA_RATIO) & good[:, None]
    early = compatible[:, ANCHOR]
    proposed = early | compatible[:, LATE]
    future = proposed.copy()
    steps = []
    while (good & ~future).any():
        gain = (compatible & (~future)[:, None]).sum(axis=0)
        gain[~good] = -1
        index = int(gain.argmax())
        if gain[index] < 1:
            break
        future |= compatible[:, index]
        steps.append({"suggested_frame": index, "seconds": round(index/FPS, 3),
                      "new_geometry_compatible_frames": int(gain[index]),
                      "total_compatible_if_acquired": int(future.sum())})
    plan = {
        "criterion": "Camera-geometry compatibility proposal, not photographic fidelity. Prior target must have at least half the visible area.",
        "camera_rotation_max_difference_deg": SURFACE_INPUT_ANGLE_MAX,
        "minimum_white_reference_area_relative_to_destination": MIN_SOURCE_PROJECTED_AREA_RATIO,
        "early_f31_has_one_actual_h3_still_and_a_local_cpu_guide": True,
        "late_f134_is_proposed_only_because_actual_reference_cropped_rear": True,
        "f31_compatible_frames": int(early.sum()),
        "f31_spans_inclusive": spans(early),
        "f31_and_f134_if_acquired_compatible_frames": int(proposed.sum()),
        "f31_and_f134_if_acquired_spans_inclusive": spans(proposed),
        "unfilled_geometry_passing_spans_even_with_late_f134": spans(good & ~proposed),
        "geometry_screen_fail_spans": spans(~good),
        "greedy_additional_white_anchor_plan": steps,
    }
    return plan, early, proposed, near, area_ratio


def write_figure(path, source, white, masks, numbers, good, early, planned, smooth):
    canvas = Image.new("RGB", (1390, 1128), "#142737")
    d = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 24)
    label = ImageFont.truetype(FONT, 16)
    d.text((16, 10), "同一四门轿车 · 6 秒白模连续配准", fill="white", font=title)
    d.text((16, 47), "左侧为原片，右侧为同时间母版上的几何叠加。此图只诊断轮轴、接地和入画。", fill="#d6e4eb", font=label)
    w = 4.9
    x0 = 18
    for i, (name, field) in enumerate((("几何通过", good), ("只有早参考", early), ("若晚参考通过", planned))):
        y = 83 + 30*i
        for f, flag in enumerate(field):
            color = ("#6bc4a0" if flag else "#50616f") if i else ("#63c4a9" if flag else "#f2af65")
            x = x0 + f*w
            d.rectangle((x, y, x+w-1, y+13), fill=color)
        d.text((739, y-3), f"{name} {int(field.sum())}/144", fill="#e1e9ed", font=label)
    d.text((17, 176), f"固定 4°、3 px 和 2 px 门槛。七帧平滑后旋转步长变化 P95 {smooth['temporal']['rotation_step_change_p95_deg_per_frame_squared']:.3f} 度／帧平方。", fill="white", font=label)
    use = (3, 31, 58, 83, 134, 143)
    for i, f in enumerate(use):
        y = 208 + i//2*304
        x = 18 + i%2*687
        color = "#dce9ef" if good[f] else "#f4b271"
        d.text((x, y), f"{f/FPS:.2f}s · 第 {f} 帧 · 接地残差 {numbers['ground'][f].max():.2f} px · 轮轴角差 {numbers['axis'][f]:.2f}°", fill=color, font=label)
        original = Image.fromarray(source[f])
        # Keep the real background visible. White body is an annotated proxy and
        # the original car remains visible where the newer shell does not occupy it.
        overlay = np.rint(source[f]*(1.-.72*masks[f][..., None]) + white[f]*(.72*masks[f][..., None])).astype(np.uint8)
        probe = Image.fromarray(overlay)
        mark = ImageDraw.Draw(probe)
        for team, tint, radius in ((numbers["rims"], "#ffd880", 5), (numbers["feet"], "#36f8b6", 4)):
            for px, py in team[f]:
                mark.ellipse((px-radius, py-radius, px+radius, py+radius), outline=tint, width=2)
        for j, (item, ident) in enumerate(((original, "原 H3"), (probe, "白模几何"))):
            px = x+j*339
            d.text((px, y+28), ident, fill="#b6cdd9", font=label)
            canvas.paste(item.resize((328, 219), Image.Resampling.LANCZOS),(px,y+54))
    canvas.save(path, quality=95, subsampling=0)


def run(out, evidence):
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    initial, body, wheels, ground, source_wheels, source_ground, shade_sha = source_geometry()
    corrected = smooth_with_frozen_anchors(initial)
    base = measure(initial, body, wheels, ground, source_wheels, source_ground)
    proposed = measure(corrected, body, wheels, ground, source_wheels, source_ground)
    frame_ids = np.arange(len(initial))
    # A 0.25 second camera key interval. The 117 held frames here are neither
    # passed to the spline nor used to change any point predicted at that frame.
    use = np.unique(np.r_[frame_ids[::6], frame_ids[-1], FROZEN_KEYFRAMES])
    left_out = np.setdiff1d(frame_ids, use)
    sparse = CubicSpline(use, initial[use], axis=0, bc_type="natural")(frame_ids)
    holdout = measure(sparse, body, wheels, ground, source_wheels, source_ground)
    triangles, brightness = triangle_data(ASSETS/"sedan.glb")
    blank = np.full((HEIGHT, WIDTH, 3), 100, np.uint8)
    rendered = [paint_proxy(blank, triangles, brightness, pose, FOCAL) for pose in corrected]
    white, masks = zip(*rendered, strict=True)
    masks = np.stack(masks)>0
    if not np.all(masks.any(axis=(1, 2))):
        raise ValueError("A white geometry frame is empty")
    sizes = masks.sum(axis=(1, 2))
    cover, early, planned, view_dist, scale_ratios = view_plan(corrected, sizes, proposed["passes"])
    baseline_report = summarize(base, initial, frame_ids)
    smooth_report = summarize(proposed, corrected, frame_ids)
    holdout_report = summarize(holdout, sparse, left_out)
    source = read_source()
    guide = write_clip(out, "f134-f31-white-geometry-144f.mp4", white)
    npz = out/"full-white-geometry.npz"
    np.savez_compressed(npz, camera_pose=corrected, projected_vehicle_mask=masks,
                        projected_near_rim_xy=proposed["rims"], projected_near_ground_xy=proposed["feet"],
                        measured_original_near_rim_xy=source_wheels, measured_original_near_ground_xy=source_ground,
                        original_geometry_pass=base["passes"], smoothed_geometry_pass=proposed["passes"],
                        compatible_with_f31=early, compatible_if_f134_later_acquired=planned)
    rows = []
    for i in frame_ids:
        i = int(i)
        yy, xx = np.nonzero(masks[i])
        rows.append({"frame": i, "second": round(i/FPS, 6),
                     "shadow_free_cgi_silhouette_box_xyxy_exclusive": [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)],
                     "rim_center_px_rear_then_front": proposed["rims"][i].round(3).tolist(),
                     "tire_contact_px_rear_then_front": proposed["feet"][i].round(3).tolist(),
                     "tire_contact_deviation_px_rear_then_front": proposed["ground"][i].round(4).tolist(),
                     "axis_angle_difference_deg": round(float(proposed["axis"][i]), 4),
                     "minimum_shell_frame_edge_distance_px": round(float(proposed["edge"][i]), 4),
                     "passes_geometry_prescreens": bool(proposed["passes"][i]), "uses_real_f31_reference_candidate": bool(early[i]),
                     "can_use_f134_if_reacquired_candidate": bool(planned[i]), "closest_rotation_to_f31_deg": round(float(view_dist[i, ANCHOR]), 4),
                     "closest_rotation_to_f134_deg": round(float(view_dist[i, LATE]), 4),
                     "white_area_relative_f31_to_frame": round(float(scale_ratios[i, ANCHOR]), 4),
                     "white_area_relative_f134_to_frame": round(float(scale_ratios[i, LATE]), 4)})
    report = {
        "scope": "144-frame CPU white geometry input and trajectory audit, before any appearance transfer or actual VAE processing",
        "bound_original_master_sha256": MASTER_SHA, "bound_normalized_master_sha256": SIZED_SHA,
        "wheel_track_sha256": digest(TRACK), "white_fit_sha256": digest(WHITE_FIT), "authorized_same_sedan_sha256": shade_sha,
        "timebase": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": len(corrected)},
        "frozen_exact_reference_camera_frames": FROZEN_KEYFRAMES.tolist(),
        "thresholds": {"contact_error_max_px": MAX_CONTACT, "axis_angle_difference_max_deg": MAX_AXLE, "minimum_frame_margin_px": MIN_FRAME_MARGIN},
        "existing_ground_first": baseline_report,
        "same_ground_solution_seven_frame_smoothing": smooth_report,
        "temporal_holdout_interpolation": {"scope": "Within-shot recheck; naturally dependent on the same underlying tracked wheels.",
                                           "keyframe_indices": use.tolist(), "held_out_frame_indices": left_out.tolist(), **holdout_report},
        "baseline_fail_frames": np.flatnonzero(~base["passes"]).tolist(),
        "smoothed_fail_frames": np.flatnonzero(~proposed["passes"]).tolist(),
        "view_gating_and_candidate_anchors": cover,
        "fully_rendered_white_geometry_frames": len(white),
        "diagnostic_geometry_mp4": {"file": guide.name, "sha256": digest(guide), "silent": True},
        "mask_and_position_arrays": {"file": npz.name, "sha256": digest(npz)},
        "h3_vae_hypit_new_calls": {"original_h3": 0, "vae": 0, "hypit": 0},
        "visibility_limits": "No reference picture was fabricated, no actual target appearance was painted and no clip is an ad variant.",
        "rows": rows,
    }
    (evidence/"full-geometry.json").write_text(json.dumps(report, indent=2)+"\n")
    write_figure(evidence/"full-geometry.jpg", source, white, masks, proposed, proposed["passes"], early, planned, smooth_report)
    print(json.dumps({k: report[k] for k in ("same_ground_solution_seven_frame_smoothing",
                                            "temporal_holdout_interpolation", "view_gating_and_candidate_anchors")},
                     ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=RUNTIME/"replacement-model-multiview/full-geometry")
    cli.add_argument("--evidence", type=Path, default=HERE/"evidence/full-geometry")
    run(**vars(cli.parse_args()))
