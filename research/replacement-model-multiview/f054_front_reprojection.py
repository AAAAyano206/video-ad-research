"""Test a wheel-locked correction of the real f54 donor's nose on CPU."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from late_neutral import NATIVE_H, NATIVE_W, blank_sweep
from prepare_extra_angles import framed_proxy
from register import FONT, HERE, RUNTIME, digest
from fit_camera import ASSETS
from render_reference import triangle_data


BASE = HERE / "evidence"
WORK = RUNTIME / "replacement-model-multiview/full-geometry/full-white-geometry.npz"
FRAME = 54
LOCK_X = 225
REFINEMENT = BASE / "extra-angle-f054-reprojection"
# Marked on the unwarped actual PNG and exact white PNG at 6×. None of
# these four points, or the grille point, is given to either transform.
HELD_POINTS = {
    "near_lamp_wheel_side_end": ((205, 138), (219, 137)),
    "near_lamp_grille_side_end": ((239, 143), (259, 138)),
    "intake_lobe_wheel_side_tip": ((211, 162), (242, 160)),
    "intake_lobe_grille_side_tip": ((237, 167), (258, 164)),
    "grille_near_top_corner": ((247, 144), (267, 135)),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def two_point_map(annotations, target):
    label = "rim_centers_rear_then_front"
    source, fixed = (np.asarray(data[label], dtype=float) for data in (annotations, target))
    a, b = fixed[1]-fixed[0]
    c, d = source[1]-source[0]
    matrix = np.array(((a, -b), (b, a))) @ np.linalg.inv(np.array(((c, -d), (d, c))))
    offset = fixed[0] - source[0] @ matrix.T
    return matrix, offset


def bow_weight(x, tip_x):
    t = np.clip((np.asarray(x)-LOCK_X)/(tip_x-LOCK_X), 0., 1.)
    return t*t*(3.-2.*t)


def warp_points(base_xy, tip_x, shift):
    return base_xy + bow_weight(base_xy[..., 0], tip_x)[..., None]*shift


def inverse_front_grid(base_grid, tip_x, shift):
    x = np.arange(4*(NATIVE_W+40)+1, dtype=float)/4
    end = np.stack((x, np.zeros_like(x)), axis=1)
    adjusted = warp_points(end, tip_x, shift)
    if np.any(np.diff(adjusted[:, 0]) <= 0):
        raise ValueError("The front warp would fold over")
    from_x = np.interp(base_grid[..., 0], adjusted[:, 0], x)
    from_y = base_grid[..., 1] - bow_weight(from_x, tip_x)*shift[1]
    return np.stack((from_x, from_y), axis=2)


def paint(photo, alpha, base_grid, matrix, offset):
    xy = ((base_grid-offset) @ np.linalg.inv(matrix).T).astype(np.float32)
    matte = cv2.remap(alpha, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    rgb = cv2.remap(photo*alpha[..., None], xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    rgb = np.rint(np.clip(rgb + blank_sweep()*(1.-matte[..., None]), 0, 255)).astype(np.uint8)
    return rgb, matte


def silhouette_metrics(mask, target, region):
    a, b = (m & region for m in (mask, target))
    return {"intersection_over_union": round(np.count_nonzero(a & b)/np.count_nonzero(a | b), 5),
            "target_area_covered_by_donor_fraction": round(np.count_nonzero(a & b)/np.count_nonzero(b), 5),
            "donor_area_outside_white_fraction": round(np.count_nonzero(a & ~b)/np.count_nonzero(a), 5)}


def board(path, white, raw, straight, metrics):
    canvas = Image.new("RGB", (1206, 748), "#142938")
    draw = ImageDraw.Draw(canvas)
    title, text = (ImageFont.truetype(FONT, size) for size in (26, 16))
    muted = "#d5e6ef"
    draw.text((16, 13), "2.25 秒 · 固定轮位，把真实 H3 参考的车头局部对齐", font=title, fill="white")
    draw.text((16, 50), "前保险杠位置用于求变形。灯缘和下进气口留到最后才检查。", font=text, fill=muted)
    scenes = ((white, "① 精确 f54 白模"), (raw, "② 原 H3 参考 · 仅对齐轮心"), (straight, "③ 原 H3 参考 · 车头局部校正"))
    zoom = (201, 110, 333, 180)
    for j, (image, label) in enumerate(scenes):
        x = j*393+16
        draw.text((x, 84), label, font=text, fill=muted)
        photo = Image.fromarray(image)
        canvas.paste(photo, (x, 110))
        zoomed = photo.crop(zoom).resize((370, 196), Image.Resampling.BICUBIC)
        painter = ImageDraw.Draw(zoomed)
        for name, val in metrics["held_out_landmark_errors"].items():
            coord_name = ("white", "wheel_fit", "nose_adjusted")[j] + "_xy"
            px, py = val[coord_name]
            px = (px-zoom[0])*370/(zoom[2]-zoom[0])
            py = (py-zoom[1])*196/(zoom[3]-zoom[1])
            color = "#62f6db" if "lamp" in name else "#ffb77b" if "lobe" in name else "#d5b5ff"
            painter.ellipse((px-4, py-4, px+4, py+4), outline=color, width=2)
        canvas.paste(zoomed, (x, 394))
    draw.text((16, 611), "青色：灯缘　 橙色：下进气口点　 紫色：格栅近侧上沿", font=text, fill=muted)
    limits = metrics["deformation"]
    draw.text((16, 645),
              f"最大前脸局部面积压缩 {(1-limits['minimum_grid_area_ratio'])*100:.1f}% · "
              "轮毂与接地在二次变形前后保持一致", font=text, fill=muted)
    draw.text((16, 680), "这张图只检验单帧。保险杠对齐来自约束，灯和进气口仍需独立核验。", font=text, fill="#ffd292")
    canvas.save(path, quality=95, subsampling=0)


def run(out):
    reality_path = BASE / "extra-angle-f054-actual/f054-actual-review.json"
    request_path = BASE / "extra-angles/f054-request.json"
    baseline, request = read(reality_path), read(request_path)
    target, annotations = request["picture_1"], baseline["manual_annotations"]
    reality = reality_path.parent / "reference.png"
    target_file = request_path.parent / target["file"]
    sedan_mesh = ASSETS / "sedan.glb"
    if (baseline["allowed_to_use_f054_for_full_reprojection"] or baseline["acceptance"]["passed"]
            or digest(reality) != baseline["public_reference_sha256"] or digest(target_file) != target["sha256"]
            or digest(WORK) != request["trajectory_npz_sha256"] or digest(sedan_mesh) != request["same_proxy_mesh_sha256"]):
        raise ValueError("Expected the rejected real f54 photo and immutable white reference")
    with np.load(WORK, allow_pickle=False) as archive:
        pose = archive["camera_pose"][FRAME]
    if not np.array_equal(pose, request["camera_pose_from_full_white_trajectory_preserved"]):
        raise ValueError("The cam pose no longer matches the exact f54 frame")
    white, white_alpha, _, _ = framed_proxy(*triangle_data(sedan_mesh), pose)
    if not np.array_equal(white, np.asarray(Image.open(target_file).convert("RGB"))):
        raise ValueError("A white re-render should match the original request pixel for pixel")

    photo = np.asarray(Image.open(reality).convert("RGB"), dtype=np.float32)
    stamp = Image.new("L", (NATIVE_W*4, NATIVE_H*4))
    specified = annotations["silhouette_polygon_xy"]
    ImageDraw.Draw(stamp).polygon([(round(4*x), round(4*y)) for x,y in specified], fill=255)
    matte = np.asarray(stamp.resize((NATIVE_W,NATIVE_H), Image.Resampling.BOX), dtype=np.float32)/255
    yy, xx = np.indices((NATIVE_H,NATIVE_W), dtype=float)
    grid = np.stack((xx, yy), axis=2)
    similarity, translate = two_point_map(annotations, target)
    tip_xy = np.array(annotations["bumper_extents_rear_then_front"][1]) @ similarity.T + translate
    delta = np.asarray(target["bumper_extents_rear_then_front"][1])-tip_xy
    tip_x = tip_xy[0]
    baseline_rgb, baseline_alpha = paint(photo, matte, grid, similarity, translate)
    rgb, alpha = paint(photo, matte, inverse_front_grid(grid, tip_x, delta), similarity, translate)
    near_wheels = np.asarray(target["rim_centers_rear_then_front"])
    road_contacts = np.asarray(annotations["tire_contacts_rear_then_front"]) @ similarity.T + translate
    protected_points = np.concatenate((near_wheels, road_contacts))
    if (not np.array_equal(protected_points, warp_points(protected_points, tip_x, delta))
            or not np.array_equal(rgb[:, :LOCK_X+1], baseline_rgb[:, :LOCK_X+1])
            or not np.array_equal(alpha[:, :LOCK_X+1], baseline_alpha[:, :LOCK_X+1])):
        raise ValueError("The regional correction altered the wheel-protection side")

    changes = {}
    for name, (found, wanted) in HELD_POINTS.items():
        before = np.asarray(found) @ similarity.T + translate
        after = warp_points(before, tip_x, delta)
        changes[name] = {"original_h3_xy": list(found), "white_xy": list(wanted),
                         "wheel_fit_xy": before.round(3).tolist(), "nose_adjusted_xy": after.round(3).tolist(),
                         "before_error_px": round(float(np.linalg.norm(before-wanted)),3),
                         "after_error_px": round(float(np.linalg.norm(after-wanted)),3)}
    u = np.clip((xx-LOCK_X)/(tip_x-LOCK_X), 0., 1.)
    derivative = 6*u*(1-u)/(tip_x-LOCK_X)
    jacobian = 1.+delta[0]*derivative
    nose = xx >= LOCK_X
    body_area = jacobian[nose & (baseline_alpha > .5)]
    report = {
        "scope": "One CPU-only neutral-view experiment at f54 with original H3 photographic input and exact registered white projection",
        "exact_white_rerender_equals_request_rgb": True, "f054_original_receipt_keeps_rejection": True,
        "source_evidence_sha256": digest(reality_path), "source_h3_png_sha256": digest(reality),
        "white_png_sha256": digest(target_file), "frozen_camera_pose": pose.tolist(),
        "frame": FRAME, "baseline": "two independently marked wheel centers for one common similarity transform",
        "refinement": "monotonic cubic displacement starting ahead of the front tire, reaches the fitted bumper-tip displacement, inverse samples only the original H3 photograph",
        "nose_fit_control": {"raw_aligned_xy": tip_xy.round(3).tolist(), "wanted_xy": target["bumper_extents_rear_then_front"][1],
                             "applied_xy_displacement": delta.round(3).tolist(),
                             "fitted_control_residual_px": round(float(np.linalg.norm(warp_points(tip_xy,tip_x,delta)
                                 -target["bumper_extents_rear_then_front"][1])), 4)},
        "held_out_landmarks_max_native_annotation_uncertainty_px_estimate": 2.0,
        "held_out_landmark_errors": changes,
        "deformation": {"foldover_pixels_on_work_grid": int(np.count_nonzero(jacobian <= 0)),
                        "minimum_grid_area_ratio": round(float(jacobian.min()),5),
                        "front_body_area_ratio_p05_and_median": np.percentile(body_area,[5,50]).round(5).tolist(),
                        "measurement_uses_area_after_initial_similarity_as_baseline": True,
                        "unchanged_output_columns_0_through": LOCK_X,
                        "unchanged_rim_centers_and_contact_xy_relative_to_initial_fit": True},
        "front_mask_vs_exact_white": {"wheel_fit": silhouette_metrics(baseline_alpha>.5,white_alpha>.5,nose),
                                     "nose_adjusted": silhouette_metrics(alpha>.5,white_alpha>.5,nose)},
        "source_usage": "No generated fill. This still compares real texture cutouts against the neutral layout, including uncovered mismatched regions.",
        "partial_video_disposition": "The lamp, intake and grille residuals do not justify an actual whole-car video segment. "
                                     "The protected side texture can serve as a bounded CPU diagnostic input.",
        "whole_vehicle_variant_outputs": 0, "new_modelarts_vae_hypit_calls": 0,
    }
    out.mkdir(parents=True, exist_ok=True)
    for filename, pixels in (("wheel-fit-f054.png",baseline_rgb), ("nose-adjusted-f054.png",rgb)):
        Image.fromarray(pixels).save(out/filename)
    report["files"] = {filename:digest(out/filename) for filename in ("wheel-fit-f054.png","nose-adjusted-f054.png")}
    board_path = out / "f054-nose-reprojection.jpg"
    board(board_path, white, baseline_rgb, rgb, report)
    report["board_sha256"] = digest(board_path)
    (out/"f054-nose-reprojection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({key:report[key] for key in ("nose_fit_control","held_out_landmark_errors","deformation",
                                                  "front_mask_vs_exact_white")},indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=REFINEMENT)
    run(cli.parse_args().out)
