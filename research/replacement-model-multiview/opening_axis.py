"""Test one camera correction for the opening wheel-axis failures, with sparse fitted cues."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from register import FONT, FPS, HERE, RUNTIME, digest, read_source
from full_geometry import (
    FOCAL, HEIGHT, MAX_AXLE, MAX_CONTACT, MIN_FRAME_MARGIN,
    MIN_SOURCE_PROJECTED_AREA_RATIO, SURFACE_INPUT_ANGLE_MAX, WIDTH,
    angle, deltas, measure, projection, source_geometry, spans, summarize,
)
from fit_camera import ASSETS
from render_reference import paint_proxy, triangle_data


KEY_FRAMES = (0, 4, 12, 16)
PIN_FRAMES = (8, 31, 54, 134)
FADE_BEGIN = 12
FADE_END = 24
PIN_RADIUS = 6
REGULARIZATION = np.array((8., 7., 9., 4., 4., 3.))
LIMIT = np.array((.09, .12, .07, .35, .35, .95))
AXLE_PX_WEIGHT = .7


def gentle_transition(v):
    t = np.clip(v, 0., 1.)
    return (t**3)*(10.-15.*t+6.*t*t)


def solve_offsets(original, rims, contact, source_wheels, source_contact):
    axle = source_wheels[:, 1]-source_wheels[:, 0]
    reference_angle = angle(axle)
    width = np.linalg.norm(axle, axis=1)
    per_anchor = []
    for f in KEY_FRAMES:
        def error(delta):
            pose = original[f]+delta
            centers = projection(rims, pose, FOCAL)
            floor = projection(contact, pose, FOCAL)
            axis_error = np.radians(deltas(angle(centers[1]-centers[0]), reference_angle[f]))
            return np.r_[(floor-source_contact[f]).ravel(),
                         AXLE_PX_WEIGHT*axis_error*width[f], delta*REGULARIZATION]

        fit = least_squares(error, np.zeros(6), bounds=(-LIMIT, LIMIT), max_nfev=90)
        if not fit.success:
            raise RuntimeError(f"Opening camera fit did not converge at frame {f}")
        per_anchor.append(fit.x)
    return np.stack(per_anchor)


def adjusted_poses(original, offsets):
    # Use one common opening correction, not ten individual rewrites. The
    # smooth weight goes to zero exactly on the previously prepared f8 PNG.
    representative = np.median(offsets, axis=0)
    time = np.arange(len(original))
    envelope = (1-gentle_transition((time-FADE_BEGIN)/(FADE_END-FADE_BEGIN)))
    pin = gentle_transition(np.abs(time-PIN_FRAMES[0])/PIN_RADIUS)
    scaled = (envelope*pin)[:, None]*representative
    corrected = original+scaled
    if not np.array_equal(original[list(PIN_FRAMES)], corrected[list(PIN_FRAMES)]):
        raise AssertionError("The existing H3 reference cameras must stay fixed")
    return corrected, scaled


def verify_coverage(poses, changed, source_sizes, geometry_passes):
    triangles, shade = triangle_data(ASSETS/"sedan.glb")
    plane = np.zeros((HEIGHT,WIDTH,3),np.uint8)
    for f in np.flatnonzero(np.any(changed != 0,axis=1)):
        _, matte = paint_proxy(plane,triangles,shade,poses[f],FOCAL)
        source_sizes[f] = np.count_nonzero(matte)
    locations = (31,134,54,8)
    rotation = Rotation.from_rotvec(poses[:,:3]).as_matrix()
    cosine = (np.einsum("nij,kij->nk",rotation,rotation[list(locations)])-1)/2
    angle_distance = np.degrees(np.arccos(np.clip(cosine,-1,1)))
    enough_source_area = source_sizes[list(locations)][None] >= MIN_SOURCE_PROJECTED_AREA_RATIO*source_sizes[:,None]
    passing = (angle_distance<=SURFACE_INPUT_ANGLE_MAX) & enough_source_area & geometry_passes[:,None]
    combined = np.zeros(len(poses),bool)
    rows = []
    for f, select in zip(locations,passing.T,strict=True):
        combined |= select
        rows.append({"reference_frame":f,
                     "actual_complete_photo_available_for_pipeline_audit": f==31,
                     "solo_geometry_spans_inclusive":spans(select),
                     "cumulative_only_if_actual_reference_accepted":int(combined.sum())})
    return {"scope":"Estimated geometric compatibility only; assumes complete accepted late and extra-angle H3 reference stills",
            "rotation_threshold_degrees":SURFACE_INPUT_ANGLE_MAX,
            "minimum_reference_raster_area_relative_to_target":MIN_SOURCE_PROJECTED_AREA_RATIO,
            "reference_ordered_coverage":rows,
            "remaining_geometry_gaps_if_all_three_pending_references_pass":spans(~combined)}


def render_board(path, source, observed, base, fixed, facts):
    canvas = Image.new("RGB",(1297, 948),"#152935")
    draw = ImageDraw.Draw(canvas)
    head = ImageFont.truetype(FONT, 26)
    textfont = ImageFont.truetype(FONT, 16)
    draw.text((15,10),"车型开场 · 轮轴校正的稀疏约束试验",fill="white",font=head)
    draw.text((15,55),"蓝线为母版轮轴，黄色为校正前白模，绿色为本轮白模。图证来自同一条真实原 H3 母版。",fill="#cee0eb",font=textfont)
    draw.text((15,86),"只在 f0、f4、f12、f16 求约束。帧 8 和已准备的其他参考机位保持原位置。",fill="#cee0eb",font=textfont)
    for row, i in enumerate((3, 6, 8, 10, 11, 12)):
        x = 15+428*(row%3)
        y = 145+265*(row//3)
        wheel = observed[i]
        left, top = np.min(wheel, axis=0)
        right, bottom = np.max(wheel, axis=0)
        bounds = (int(max(0,left-20)), int(max(0,top-58)),
                  int(min(WIDTH,right+84)), int(min(HEIGHT,bottom+35)))
        overlay = Image.fromarray(source[i])
        probe = ImageDraw.Draw(overlay)
        for line, col in ((observed[i], "#55d8ef"),(base["rims"][i], "#ffbb6d"),(fixed["rims"][i], "#59e9aa")):
            probe.line([tuple(point) for point in line],fill=col,width=2)
            for xx, yy in line:
                probe.ellipse((xx-2,yy-2,xx+2,yy+2), fill=col)
        photo=overlay.crop(bounds)
        photo.thumbnail((409,190),Image.Resampling.LANCZOS)
        factor=190/photo.height
        photo=photo.resize((round(photo.width*factor),190),Image.Resampling.BICUBIC)
        role="保留机位" if i in PIN_FRAMES else ("建立校正" if i in KEY_FRAMES else "未参与校正")
        draw.text((x,y),f"第 {i} 帧 · {i/FPS:.3f} 秒 · {role}",fill="white",font=textfont)
        draw.text((x,y+29),f"轮轴角差 {base['axis'][i]:.2f}° → {fixed['axis'][i]:.2f}°",fill="#d5e8ee",font=textfont)
        canvas.paste(photo,(x,y+56))
    y = 695
    for j, (info,name,c) in enumerate(((base, "原连续白模", "#f1aa5e"), (fixed, "试验校正", "#64d6ae"))):
        draw.text((14,y+30*j),name,fill="white",font=textfont)
        for f in range(25):
            draw.rectangle((166+32*f,y+30*j,193+32*f,y+30*j+13),
                           fill="#4b6976" if info["axis"][f]<=MAX_AXLE else c)
    d = facts["new_sparse_axis_result"]
    hold = facts["within_shot_holdout"]
    draw.text((15,780),
              f"144 帧几何符合 {d['existing_geometry_screen_pass_frames']}/144。"
              f" {len(hold['previous_axis_fail_withheld_frames'])} 个原先失败、没参与此次校正的帧均通过。",
              fill="#d5e8ee",font=textfont)
    draw.text((15,824),"原白模与试验共用母版轮位标注。此图只验证该轨迹的调整与留帧，整车真实外观仍需原 H3 复验。",
              fill="#d5e8ee",font=textfont)
    canvas.save(path, quality=95, subsampling=0)


def build(out):
    tree=HERE/"evidence/full-geometry/full-geometry.json"
    file=RUNTIME/"replacement-model-multiview/full-geometry/full-white-geometry.npz"
    existing=json.loads(tree.read_text())
    if digest(file)!=existing["mask_and_position_arrays"]["sha256"]:
        raise ValueError("The original continuous white trajectory changed")
    with np.load(file,allow_pickle=False) as data:
        original=data["camera_pose"]
        areas=data["projected_vehicle_mask"].sum(axis=(1,2))
    _, body, rims, ground, source_wheels, source_ground, _=source_geometry()
    baseline=measure(original,body,rims,ground,source_wheels,source_ground)
    offsets=solve_offsets(original,rims,ground,source_wheels,source_ground)
    revised, offsets_by_frame=adjusted_poses(original,offsets)
    candidate=measure(revised,body,rims,ground,source_wheels,source_ground)
    indices=np.arange(len(original))
    held=np.setdiff1d(np.arange(FADE_END),(*KEY_FRAMES,*PIN_FRAMES))
    held_failed=held[~baseline["passes"][held]]
    geom_change=np.degrees((Rotation.from_rotvec(revised[:,:3])*Rotation.from_rotvec(original[:,:3]).inv()).magnitude())
    before_summary=summarize(baseline,original,indices)
    after_summary=summarize(candidate,revised,indices)
    planned=verify_coverage(revised,offsets_by_frame,areas,candidate["passes"])
    info={"scope":"CPU-only geometry correction on the frozen same target sedan and one real original H3 master",
          "baseline_continuous_white_sha256": digest(file),
          "calibration_uses_original_wheels_frames": list(KEY_FRAMES), "locked_reference_frames": list(PIN_FRAMES),
          "pose_adjustment_last_affected_frame": FADE_END-1, "median_rotation_update_is_global_with_early_taper": True,
          "axis_error_is_an_input_at_the_four_fit_frames": True,
          "original_trajectory_uses_the_same_source_wheel_trace": True,
          "thresholds_unchanged": {"contact_px": MAX_CONTACT,"axle_angle_deg": MAX_AXLE,"visible_shell_margin_px": MIN_FRAME_MARGIN},
          "baseline_geometry": before_summary,
          "new_sparse_axis_result": after_summary,
          "view_geometry_after_sparse_correction": planned,
          "within_shot_holdout": {"unfitted_evaluation_frames": held.tolist(),
                                  "note": "Reference pose already inherits the same H3 scene's wheel tracking. Independent of the new axle correction fit only.",
                                  "previous_axis_fail_withheld_frames": held_failed.tolist(),
                                  "previous_axis_fail_withheld_now_pass_count": int(candidate["passes"][held_failed].sum()),
                                  "all_unfitted_opening_pass_count_before": int(baseline["passes"][held].sum()),
                                  "all_unfitted_opening_pass_count_after": int(candidate["passes"][held].sum()),
                                  "number_of_unfitted_opening_frames": len(held)},
          "max_rotation_change_from_existing_white_track_deg": round(float(geom_change.max()),4),
          "cohort_max_rotation_change_deg_per_frame_squared_before_after":
              [arm["temporal"]["rotate_step_change_max_deg_per_frame_squared"] for arm in (before_summary,after_summary)],
          "no_new_H3_VAE_Hypit_calls": True,
          "result_is_candidate_geometry_only_and_previous_input_boards_stay_exact": True,
          "opening_frame_metrics": []}
    for f in range(FADE_END+1):
        info["opening_frame_metrics"].append(
            {"frame": f,"baseline_angle_deg": round(float(baseline["axis"][f]),4),
             "after_angle_deg": round(float(candidate["axis"][f]),4),
             "after_contact_error_px_rear_then_front": candidate["ground"][f].round(4).tolist(),
             "passes_after": bool(candidate["passes"][f]),"pose": revised[f].round(8).tolist(),
             "addition_from_base_pose": offsets_by_frame[f].round(8).tolist()
             })
    out.mkdir(parents=True,exist_ok=True)
    (out/"opening-wheel-axis.json").write_text(json.dumps(info,indent=2)+"\n")
    render_board(out/"opening-wheel-axis.jpg",read_source(),source_wheels,baseline,candidate,info)
    print(json.dumps({k:info[k] for k in ("baseline_geometry","new_sparse_axis_result","within_shot_holdout",
                                          "max_rotation_change_from_existing_white_track_deg")},ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE/"evidence/opening-axis")
    build(cli.parse_args().out)
