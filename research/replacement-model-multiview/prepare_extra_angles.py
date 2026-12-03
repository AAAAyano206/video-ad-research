"""Prepare f54 and f8 neutral white-model requests with the same genuine f31 appearance."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from register import FONT, FPS, HERE, MASTER_SHA, RUNTIME, read_source, digest
from fit_camera import ASSETS, projection
from render_reference import triangle_data, paint_proxy
from full_geometry import FOCAL, HEIGHT, WIDTH, source_geometry
from late_neutral import (
    BOX_BOTTOM, BOX_WIDTH, NATIVE_H, NATIVE_W, axle_angle, blank_sweep, bumper_markers, bounds_fact, rim_markers,
)


BASE = HERE/"evidence"
LATE = BASE/"late-neutral"
FRAMES = (54, 8)


def request_board(path, images, source, data, appearance):
    sheet = Image.new("RGB", (1222, 749), "#142737")
    draw = ImageDraw.Draw(sheet)
    header = ImageFont.truetype(FONT, 25)
    regular = ImageFont.truetype(FONT, 17)
    draw.text((14, 12), "同款轿车的两个新增机位 · H3 复测条件", fill="white", font=header)
    draw.text((14, 49), "左列是原 H3 母版。中列是保持原机位透视的白模，右列共用一张真实轿车外观。", fill="#d2e4ef", font=regular)
    for i, frame in enumerate(FRAMES):
        y = 99 + i*319
        receipt = data[frame]
        suffix = f"{frame/FPS:.3f} 秒 · 第 {frame} 帧"
        for j, (panel, role) in enumerate(((source[frame], "原 H3 母版"),
                                          (images[frame], "图 1 · 中性白模条件"),
                                          (appearance, "图 2 · f31 实际 H3 外观"))):
            x = 14 + j*400
            draw.text((x, y), f"{suffix} · {role}" if j == 0 else role, fill="white", font=regular)
            panel = panel.copy()
            if j == 1:
                brush = ImageDraw.Draw(panel)
                facts = receipt["picture_1"]
                brush.rectangle(facts["bounds"]["x0_y0_x1_y1_exclusive"], outline="#f5d36e", width=1)
                for kind, color in (("rim_centers_rear_then_front", "#f5d36e"),
                                    ("tire_contacts_rear_then_front", "#77e7ba")):
                    for px, py in facts[kind]:
                        brush.ellipse((px-4, py-4, px+4, py+4), outline=color, width=2)
            sheet.paste(panel, (x, y+28))
    draw.text((14, 724), "两张白模左右留边均为 81 px。黄色为轮心，绿色为接地点。图上标记仅用于审阅。", fill="#d2e4ef", font=regular)
    sheet.save(path, quality=95, subsampling=0)


def framed_proxy(tris, brightness, pose):
    rotation = cv2.Rodrigues(pose[:3])[0]
    camera = tris @ rotation.T + pose[3:]
    native = (FOCAL/1.5) * camera[..., :2]/camera[..., 2, None] + np.array((NATIVE_W/2,NATIVE_H/2))
    right_order = np.argsort(-camera[..., 2].mean(axis=1))
    uv = native.reshape(-1, 2)
    x_min, _ = uv.min(axis=0)
    x_max, y_max = uv.max(axis=0)
    supersampling = 3
    shape = (NATIVE_H*supersampling, NATIVE_W*supersampling)
    for scale_box in (222., 221.8, 222.2, 221.6, 222.4):
        scale = scale_box/(x_max-x_min)
        shift = np.asarray((NATIVE_W/2-scale*(x_min+x_max)/2, BOX_BOTTOM-scale*y_max))
        points = ((scale*native+shift)*supersampling).round().astype(np.int32)
        alpha = np.zeros(shape, np.uint8)
        pre = np.zeros((*shape,3), np.uint8)
        for idx in right_order:
            value = int(brightness[idx])
            cv2.fillConvexPoly(alpha, points[idx], 255)
            cv2.fillConvexPoly(pre, points[idx], (value+1,value+1,value+2))
        coverage = cv2.resize(alpha, (NATIVE_W,NATIVE_H), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        uv_bounds = bounds_fact(coverage)
        if uv_bounds["size_width_height"][0] == BOX_WIDTH:
            native_pre = cv2.resize(pre, (NATIVE_W,NATIVE_H), interpolation=cv2.INTER_AREA)
            result = np.rint(native_pre + blank_sweep()*(1.-coverage[...,None])).astype(np.uint8)
            offset = 81-uv_bounds["margin_left_top_right_bottom"][0]
            shift[0] += offset
            return np.roll(result, offset, axis=1), np.roll(coverage, offset, axis=1), scale, shift
    raise ValueError("Could not draw a neutral matte with both requested margins")


def build(out):
    track = json.loads((BASE/"full-geometry/full-geometry.json").read_text())
    parts = RUNTIME/"replacement-model-multiview/full-geometry"
    archive = parts/track["mask_and_position_arrays"]["file"]
    prev = json.loads((LATE/"late-neutral-control.json").read_text())
    ref2 = LATE/prev["picture_2"]["file"]
    old_mesh = track["authorized_same_sedan_sha256"]
    if (digest(ref2) != prev["picture_2"]["sha256"] or prev["master_sha256"] != MASTER_SHA
            or track["bound_original_master_sha256"] != MASTER_SHA or digest(archive) != track["mask_and_position_arrays"]["sha256"]
            or digest(ASSETS/"sedan.glb") != old_mesh):
        raise ValueError("Expected the material and pose of the frozen genuine H3 path")
    original, _, rims, feet, _, _, _ = source_geometry()
    appearances = Image.open(ref2).convert("RGB")
    suggestions = {r["suggested_frame"]: r for r in track["view_gating_and_candidate_anchors"]["greedy_additional_white_anchor_plan"]}
    if list(suggestions) != list(FRAMES):
        raise ValueError("The planned unfilled anchors changed")
    out.mkdir(parents=True, exist_ok=True)
    common = out/"picture-2-actual-early-appearance.png"
    common.write_bytes(ref2.read_bytes())
    if digest(common) != prev["picture_2"]["sha256"]:
        raise ValueError("Appearance reference changed during staging")
    tris, brightness = triangle_data(ASSETS/"sedan.glb")
    view = []
    image_rows = {}
    source_rows = {}
    decisions = {}
    source = read_source()
    with np.load(archive, allow_pickle=False) as db:
        for frame in FRAMES:
            camera = db["camera_pose"][frame]
            if not db["smoothed_geometry_pass"][frame]:
                raise ValueError("Planned pose no longer meets the frozen geometry screen")
            blank = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
            _, mask = paint_proxy(blank, tris, brightness, camera, FOCAL)
            if not np.array_equal(mask.astype(bool), db["projected_vehicle_mask"][frame]):
                raise ValueError("Rendering must reproduce the exact continuous white trajectory")
            framed, framed_alpha, scale, translation = framed_proxy(tris, brightness, camera)
            result = out/f"picture-1-f{frame:03d}-geometry.png"
            Image.fromarray(framed).save(result)
            bounds = bounds_fact(framed_alpha)
            margin_left, _, margin_right, _ = bounds["margin_left_top_right_bottom"]
            if (margin_left, margin_right, bounds["size_width_height"][0]) != (81, 81, BOX_WIDTH):
                raise ValueError("The neutral white source no longer has the agreed side margins")
            markers = rim_markers({"rim_centers_rear_then_front": projection(rims, camera, FOCAL)/1.5,
                                   "tire_contacts_rear_then_front": projection(feet, camera, FOCAL)/1.5},
                                  scale, translation)
            markers["bumper_extents_rear_then_front"] = bumper_markers(framed_alpha)
            spec = {"state": "CPU-ready request only, zero new H3/VAE/Hypit calls", "mother_frame": frame,
                    "mother_sha256": MASTER_SHA, "mother_seconds": frame/FPS,
                    "same_proxy_mesh_sha256": old_mesh, "trajectory_npz_sha256": digest(archive),
                    "camera_pose_from_full_white_trajectory_preserved": camera.tolist(),
                    "original_ground_first_pose": original[frame].tolist(),
                    "unchanged_world_heading_and_wheelbase_under_neutral_2d_transform": True,
                    "suggested_covered_frames_only_if_a_genuine_reference_passes": suggestions[frame],
                    "picture_1": {"file": result.name, "sha256": digest(result), "bounds": bounds,
                                  "same_matte_as_full_track_before_neutral_transform": True,
                                  "neutral_raster_subpixel_samples_per_axis": 3,
                                  "old_native_to_neutral": {"uniform_scale": scale, "shift_xy": translation.tolist()},
                                  "neutral_to_old_native": {"uniform_scale": 1/scale, "shift_xy": (-translation/scale).tolist()},
                                  "wheel_span_px": round(float(np.linalg.norm(np.diff(markers["rim_centers_rear_then_front"], axis=0))), 3),
                                  "rear_to_front_wheel_axle_angle_deg": round(axle_angle(markers["rim_centers_rear_then_front"]), 3),
                                  **markers},
                    "picture_2": {**prev["picture_2"], "file": common.name},
                    "pending_trial": {**prev["pending_trial"], "mother_frame": frame,
                                      "picture_roles": {"1": f"exact f{frame} white geometry", "2": "actual f31 appearance only"}},
                    "review": prev["review"]}
            q = out/f"f{frame:03d}-request.json"
            q.write_text(json.dumps(spec, indent=2)+"\n")
            source_rows[frame] = Image.fromarray(source[frame]).resize((NATIVE_W, NATIVE_H), Image.Resampling.LANCZOS)
            image_rows[frame] = Image.fromarray(framed)
            decisions[frame] = spec
            view.append({"mother_frame": frame, "request_file": q.name, "request_sha256": digest(q),
                         "picture_1_sha256": spec["picture_1"]["sha256"],
                         "requested_angle_scope_frames": suggestions[frame]["new_geometry_compatible_frames"]})
    board = out/"two-extra-angle-inputs.jpg"
    request_board(board, image_rows, source_rows, decisions, appearances)
    report = {"scope": "Two CPU-prepared H3 still requests, neither submitted nor rendered", "prepared": view,
              "same_appearance_file": common.name, "actual_appearance_source_sha256": prev["picture_2"]["source_reference_sha256"],
              "prepared_shared_appearance_sha256": digest(common), "evidence_board_sha256": digest(board),
              "new_model_calls": 0, "new_output_clips": 0}
    (out/"extra-angle-index.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=BASE/"extra-angles")
    build(cli.parse_args().out)
