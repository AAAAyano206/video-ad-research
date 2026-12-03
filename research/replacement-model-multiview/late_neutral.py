"""Prepare a wide, neutral pair for reacquiring the same sedan's late H3 view."""

import argparse
import json
from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from register import (
    FONT, HERE, MASTER_SHA, REF_GROUND, REF_RIMS, RUNTIME, WHITE_FIT,
    digest, load_reference, project_white, target_geometry,
)
from fit_camera import ASSETS
from render_reference import paint_proxy, triangle_data


NATIVE_W, NATIVE_H = 384, 256
FRAME = 134
GEOMETRY_EVIDENCE = HERE.parent / "replacement-model-geometry/evidence"
ORIGINAL_LATE = RUNTIME / "replacement-model-geometry/late-sedan"
BOX_WIDTH = 222
BOX_BOTTOM = 184
CLOSURE_GATE_PX = (32, 24)
WHEEL_AXLE_ANGLE_LIMIT_DEGREES = 5.
WHEEL_SPAN_RELATIVE_LIMIT = .15
REGISTERED_GROUND_ERROR_LIMIT_PX = 5.0
REGISTERED_END_ERROR_LIMIT_PX = 12.0
PROMPT = (
    "Create a single centered catalogue photograph of one complete silver four-door sedan, isolated on a seamless "
    "light neutral studio sweep. <Picture 1> fixes the camera angle, placement, size and two visible tire positions. "
    "Use the car from <Picture 2> solely as the body-design and material reference. Preserve its grille, headlamp "
    "shape, window outline, four doors, paint and overall design. Match the angle in <Picture 1>. Keep the whole "
    "front bumper, tail, roof and both near-side tires visible at the same small scale as <Picture 1>, with ample "
    "clear blank space across the left and right sides. Both tires touch the implied studio floor with soft local "
    "contact shadows. Crisp realism, "
    "no scene changes, no coastal scenery, no text, no collage, no closeup, no camera zoom."
)


def silhouette_bounds(mask):
    y, x = np.nonzero(mask > .5)
    if not len(x):
        raise ValueError("Empty vehicle silhouette")
    return np.float64((x.min(), y.min(), x.max()+1, y.max()+1))


def blank_sweep():
    gray = np.linspace(194, 158, NATIVE_H, dtype=np.float32)[:, None]
    return np.broadcast_to(gray[..., None], (NATIVE_H, NATIVE_W, 3)).copy()


def placed_texture(rgb, alpha):
    x0, y0, x1, y1 = silhouette_bounds(alpha)
    scale = BOX_WIDTH/(x1-x0)
    shift = np.array((NATIVE_W/2-scale*(x0+x1)/2, BOX_BOTTOM-scale*y1))
    mapping = np.array(((scale, 0., shift[0]), (0., scale, shift[1])))
    pre = np.asarray(rgb, np.float32)*alpha[..., None]
    pixels = cv2.warpAffine(pre, mapping, (NATIVE_W, NATIVE_H), flags=cv2.INTER_LINEAR)
    support = cv2.warpAffine(alpha, mapping, (NATIVE_W, NATIVE_H), flags=cv2.INTER_LINEAR)
    background = blank_sweep()
    image = np.rint(np.clip(pixels + background*(1-support[..., None]), 0, 255)).astype(np.uint8)
    return image, support, scale, shift


def rim_markers(white_wheels, scale, shift):
    return {name: (np.asarray(value)*scale + shift).round(3).tolist() for name, value in white_wheels.items()}


def bounds_fact(alpha):
    box = silhouette_bounds(alpha).astype(int)
    l, t, r, b = box
    return {"x0_y0_x1_y1_exclusive": box.tolist(), "size_width_height": [int(r-l), int(b-t)],
            "margin_left_top_right_bottom": [int(l), int(t), int(NATIVE_W-r), int(NATIVE_H-b)]}


def bumper_markers(alpha):
    y, x = np.nonzero(alpha > .5)
    return [[int(edge), float(np.median(y[x == edge]))] for edge in (x.min(), x.max())]


def axle_angle(points):
    dx, dy = np.asarray(points[1]) - points[0]
    return degrees(atan2(dy, dx))


def registered_white():
    receipt = json.loads((ORIGINAL_LATE/"anchor.json").read_text())
    comparison = json.loads((GEOMETRY_EVIDENCE/"late-reference-review.json").read_text())
    cached = json.loads(WHITE_FIT.read_text())
    mesh = ASSETS / "sedan.glb"
    expected = cached["targets"]["sedan"]
    if (receipt["frame"] != FRAME or receipt["mesh_sha256"] != digest(mesh)
            or expected["mesh_sha256"] != receipt["mesh_sha256"] or cached["mother_sha256"] != MASTER_SHA
            or receipt["anchor_sha256"] != digest(ORIGINAL_LATE/"white-anchor.png")
            or receipt["matte_sha256"] != digest(ORIGINAL_LATE/"white-matte.png")
            or comparison["late_white_anchor_sha256"] != receipt["anchor_sha256"]
            or comparison["late_reference_sha256"] != digest(GEOMETRY_EVIDENCE/"late-reference.png")):
        raise ValueError("The selected f134 geometry or its rejected actual reference no longer matches")

    fit = expected["road_first"]["tracks"][FRAME]
    if fit["frame"] != FRAME or not all(fit["gates"].values()):
        raise ValueError("The selected f134 target geometry failed the original constraints")
    pose = np.array(fit["pose"])
    focal = float(receipt["focal_px"])
    tris, brightness = triangle_data(mesh)
    background = np.zeros((384, 576, 3), np.uint8)
    raster, body = paint_proxy(background, tris, brightness, pose, focal)
    sw = Image.Resampling.NEAREST
    ref_bw = np.asarray(Image.fromarray(body).resize((NATIVE_W, NATIVE_H), sw)) > 127
    origin_bw = np.asarray(Image.open(ORIGINAL_LATE/"white-matte.png").convert("L")) > 127
    same = float((ref_bw & origin_bw).sum()/(ref_bw | origin_bw).sum())
    if same < .998:
        raise ValueError("The rerasterized silhouette no longer matches the fixed f134 anchor")
    # First convert the rendered pixels and exact projected markers to the
    # 384×256 native anchor grid. The second map is a uniform framed crop.
    view_wheels = target_geometry("sedan")
    wheel_points = project_white(view_wheels[1], pose, focal)[[5, 0]]/1.5
    ground_points = project_white(view_wheels[2], pose, focal)[[1, 0]]/1.5
    mark = {"rim_centers_rear_then_front": wheel_points.tolist(),
            "tire_contacts_rear_then_front": ground_points.tolist()}
    rgb = np.asarray(Image.fromarray(raster).resize((NATIVE_W, NATIVE_H), sw), dtype=np.float32)
    return rgb, ref_bw.astype(np.float32), mark, receipt, comparison, same


def figure(out, failed, layout, body, bounds, marks, previous):
    canvas = Image.new("RGB", (1204, 412), "#142938")
    draw = ImageDraw.Draw(canvas)
    main = ImageFont.truetype(FONT, 25)
    secondary = ImageFont.truetype(FONT, 18)
    draw.text((12, 10), "5.58 秒同车型复测 · 把机位和外观分开", fill="white", font=main)
    draw.text((12, 49), "左图是此前原 H3 实际输出。中图和右图是本轮待提交的两张条件。", fill="#d2e3ec", font=secondary)
    panels = ((failed, "上轮实测 · 车尾出框"), (layout, "图 1 · 同角度白模留边"), (body, "图 2 · 首张 H3 的外观"))
    for i, (image, caption) in enumerate(panels):
        xx = 12 + 398*i
        yy = 108
        draw.text((xx, 78), caption, fill="white", font=secondary)
        view = image.copy()
        if i == 1:
            brush = ImageDraw.Draw(view)
            brush.rectangle(bounds["x0_y0_x1_y1_exclusive"], outline="#ffcb6a", width=1)
            for xy in marks["rim_centers_rear_then_front"]:
                x, y = xy
                brush.ellipse((x-4, y-4, x+4, y+4), outline="#ffcf63", width=2)
            for xy in marks["tire_contacts_rear_then_front"]:
                x, y = xy
                brush.ellipse((x-3, y-3, x+3, y+3), outline="#52e5b7", width=2)
        canvas.paste(view, (xx, yy))
    margin = bounds["margin_left_top_right_bottom"]
    left = previous["margin_left_top_right_bottom"][0]
    draw.text((12, 378), f"黄色为轮心，绿色为接地点。白模左留边由 {left} 增至 {margin[0]} px，右留边 {margin[2]} px。", fill="#d5e5ed", font=secondary)
    canvas.save(out, quality=95, subsampling=0)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    out_path = out.resolve()
    approximate, silhouette, wheel_points, old, old_comparison, projected_same = registered_white()
    raw_photo, photo_mask, photo_proof = load_reference()
    if photo_proof["reference_png_sha256"] != old_comparison["early_reference_sha256"]:
        raise ValueError("The early genuine reference changed")
    base_old = bounds_fact(silhouette)
    layout, layout_support, geom_scale, geom_shift = placed_texture(approximate, silhouette)
    photo, photo_support, photo_scale, photo_shift = placed_texture(raw_photo, photo_mask)
    layout_bounds = bounds_fact(layout_support)
    photo_bounds = bounds_fact(photo_support)
    margin = layout_bounds["margin_left_top_right_bottom"]
    if min(margin[0], margin[2]) < 78 or layout_bounds["size_width_height"][0] != BOX_WIDTH:
        raise ValueError("Insufficient explicit horizontal margins on the white anchor")
    markers = rim_markers(wheel_points, geom_scale, geom_shift)
    markers["bumper_extents_rear_then_front"] = bumper_markers(layout_support)
    raw_wheel = markers["rim_centers_rear_then_front"]
    png1 = out/"picture-1-late-geometry.png"
    png2 = out/"picture-2-actual-early-appearance.png"
    Image.fromarray(layout).save(png1)
    Image.fromarray(photo).save(png2)
    actual_label = {
        "rim_centers_rear_then_front": REF_RIMS,
        "tire_contacts_rear_then_front": REF_GROUND,
    }
    facts = {
        "scope": "One CPU-prepared two-image neutral reference experiment. No new H3 output, VAE run or Hypit delivery.",
        "mother_frame": FRAME, "neutral_canvas_width_height": [NATIVE_W, NATIVE_H], "master_sha256": MASTER_SHA,
        "f134_white_layout_source": {"anchor_sha256": old["anchor_sha256"], "mesh_sha256": old["mesh_sha256"],
                                     "white_matte_sha256": old["matte_sha256"], "source_bounds_native": base_old,
                                     "same_camera_rasterized_matte_iou": round(projected_same, 7),
                                     "rim_centers_rear_then_front": wheel_points["rim_centers_rear_then_front"],
                                     "tire_contacts_rear_then_front": wheel_points["tire_contacts_rear_then_front"],
                                     "ground_points_in_source_shot_are_fit_inputs": True},
        "previous_actual_h3": {"reference_sha256": old_comparison["late_reference_sha256"],
                              "has_rear_tire": old_comparison["rear_tire_visible"],
                              "crosses_left_frame": old_comparison["car_body_crosses_left_frame_edge"]},
        "picture_1": {"file": png1.name, "sha256": digest(png1), "bounds": layout_bounds,
                      "old_native_to_neutral": {"uniform_scale": geom_scale, "shift_xy": geom_shift.tolist()},
                      "neutral_to_old_native": {"uniform_scale": 1/geom_scale, "shift_xy": (-geom_shift/geom_scale).tolist()},
                      **markers,
                      "wheel_span_px": round(float(np.linalg.norm(np.diff(raw_wheel, axis=0))), 3),
                      "rear_to_front_wheel_axle_angle_deg": round(axle_angle(raw_wheel), 3)},
        "picture_2": {"file": png2.name, "sha256": digest(png2), "bounds": photo_bounds,
                      "source_reference_sha256": photo_proof["reference_png_sha256"],
                      "source_reference_prompt_id": photo_proof["prompt_id"],
                      "crop_method": "the frozen f31 silhouette with an antialias mask and a uniform similarity transform",
                      "old_native_to_neutral": {"uniform_scale": photo_scale, "shift_xy": photo_shift.tolist()},
                      **rim_markers(actual_label, photo_scale, photo_shift)},
        "pending_trial": {"mode": "png", "mother_frame": FRAME, "prompt": PROMPT,
                          "picture_roles": {"1": "exact f134 view and contact geometry", "2": "actual f31 body appearance only"},
                          "retain_for_comparison": {"seed": 2012134, "h3_output_extract_frame": 48,
                                                     "model": old_comparison["h3_received"]["model"], "steps": 4},
                          "causal_limit": "This joint change replaces both backdrops and the framing prompt."},
        "review": {
            "whole_body_gate": "Both bumpers and the roof fully visible; both near tire centers and bottom contacts independently markable.",
            "minimum_raw_margins_px": {"left_right": CLOSURE_GATE_PX[0], "top_bottom": CLOSURE_GATE_PX[1]},
            "max_axle_angle_difference_deg": WHEEL_AXLE_ANGLE_LIMIT_DEGREES,
            "max_raw_wheel_span_relative_difference": WHEEL_SPAN_RELATIVE_LIMIT,
            "maximum_held_out_contact_displacement_after_registering_wheel_centers_px": REGISTERED_GROUND_ERROR_LIMIT_PX,
            "maximum_held_out_bumper_extent_displacement_after_registering_wheel_centers_px": REGISTERED_END_ERROR_LIMIT_PX,
            "manual_identity_check": ["same grille", "same headlamps", "same four-door side and window outline"],
            "output_annotation_keys": ["rear_tire_visible", "front_tire_visible", "full_silhouette", "same_body_design",
                                       "bounds_x0_y0_x1_y1_exclusive", "rim_centers_rear_then_front",
                                       "tire_contacts_rear_then_front", "bumper_extents_rear_then_front"],
            "pose_and_texture_evaluation_precedes_any_actual_video": True,
        },
    }
    (out/"late-neutral-control.json").write_text(json.dumps(facts, indent=2)+"\n")
    figure(out/"late-neutral-control.jpg", Image.open(GEOMETRY_EVIDENCE/"late-reference.png").convert("RGB"),
           Image.fromarray(layout), Image.fromarray(photo), layout_bounds, markers, base_old)
    print(json.dumps({"directory": str(out_path), "geometry": layout_bounds, "appearance": photo_bounds,
                      "new_geometry_marks": markers, "same_mesh_raster_iou": projected_same}, indent=2))


def marks_pair(ann, name):
    values = np.asarray(ann[name], dtype=float)
    if values.shape != (2, 2) or not np.isfinite(values).all() or not np.all(values >= 0):
        raise ValueError(f"Expected two finite in-frame points for {name}")
    if np.any(values >= np.array((NATIVE_W, NATIVE_H))):
        raise ValueError(f"An annotation point is beyond the frame for {name}")
    return values


def review(control, annotations):
    request = json.loads(control.read_text())
    ann = json.loads(annotations.read_text())
    gated = {key: ann[key] is True for key in ("rear_tire_visible", "front_tire_visible", "full_silhouette", "same_body_design")}
    left, top, right, bottom = (int(value) for value in ann["bounds_x0_y0_x1_y1_exclusive"])
    if not (0 <= left < right <= NATIVE_W and 0 <= top < bottom <= NATIVE_H):
        raise ValueError("The annotated visible silhouette box must stay within the output image")
    gated["horizontal_clearance"] = min(left, NATIVE_W-right) >= CLOSURE_GATE_PX[0]
    gated["vertical_clearance"] = min(top, NATIVE_H-bottom) >= CLOSURE_GATE_PX[1]
    journal = {"stage": "look at the photographed car and manually mark its visible points",
               "gates": gated, "geometry_registration_available": False}
    if not (gated["rear_tire_visible"] and gated["front_tire_visible"] and gated["full_silhouette"]):
        return journal | {"passed": False}

    expected = request["picture_1"]
    name = "rim_centers_rear_then_front"
    wanted = marks_pair(expected, name)
    found = marks_pair(ann, name)
    dx0, dy0 = found[1]-found[0]
    dx1, dy1 = wanted[1]-wanted[0]
    span0 = float(np.linalg.norm((dx0, dy0)))
    if span0 <= 1:
        raise ValueError("Near wheels are indistinguishable or incorrectly marked")
    angle_delta = (axle_angle(found) - float(expected["rear_to_front_wheel_axle_angle_deg"]) + 180) % 360 - 180
    relative_size_delta = span0/float(expected["wheel_span_px"]) - 1
    gated["axle_angle"] = abs(angle_delta) <= WHEEL_AXLE_ANGLE_LIMIT_DEGREES
    gated["wheel_span"] = abs(relative_size_delta) <= WHEEL_SPAN_RELATIVE_LIMIT
    to_layout = np.array(((dx1, -dy1), (dy1, dx1))) @ np.linalg.inv(np.array(((dx0, -dy0), (dy0, dx0))))
    held_back = {}
    for name, limit in (("tire_contacts_rear_then_front", REGISTERED_GROUND_ERROR_LIMIT_PX),
                        ("bumper_extents_rear_then_front", REGISTERED_END_ERROR_LIMIT_PX)):
        fit = (marks_pair(ann, name)-found[0]) @ to_layout.T + wanted[0]
        geom_err = np.linalg.norm(fit - marks_pair(expected, name), axis=1)
        gated[name] = bool(max(geom_err) <= limit)
        held_back[name] = geom_err.round(3).tolist()
    return journal | {"passed": all(gated.values()), "geometry_registration_available": True,
                      "axle_delta_deg": round(angle_delta, 3), "relative_wheel_span_delta": round(relative_size_delta, 5),
                      "wheel_center_fit_is_by_construction": True, "held_back_errors_px_rear_then_front": held_back}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE/"evidence/late-neutral")
    cli.add_argument("--review-annotations", type=Path,
                     help="Use --out to locate the frozen inputs and evaluate one proposed annotated return image")
    args = cli.parse_args()
    if args.review_annotations:
        checked = review(args.out/"late-neutral-control.json", args.review_annotations)
        print(json.dumps(checked, indent=2))
    else:
        prepare(args.out)
