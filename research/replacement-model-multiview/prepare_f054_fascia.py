"""Prepare one original-H3 condition localized to the exact f54 front fascia."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from f054_front_reprojection import (
    BASE, FRAME, HELD_POINTS, WORK, inverse_front_grid, paint, read, two_point_map,
)
from late_neutral import NATIVE_H, NATIVE_W, blank_sweep
from prepare_extra_angles import framed_proxy
from register import FONT, digest
from fit_camera import ASSETS
from render_reference import triangle_data


OUT = BASE / "extra-angle-f054-fascia-input"
CLIP = ((210, 109), (226, 103), (248, 101), (270, 102), (290, 109), (308, 119),
        (310, 147), (304, 161), (281, 172), (253, 177), (224, 176), (224, 160),
        (220, 147), (210, 141))
SCALE = 2.53
SHIFT = np.array((192.-SCALE*260., 128.-SCALE*138.))
SWATCHES = (
    ("f54_silver_clearcoat", (235, 123, 257, 135), (95, 65)),
    ("f54_grille_mesh", (258, 144, 287, 157), (284, 65)),
    ("f54_lower_intake_material", (210, 160, 237, 172), (95, 186)),
    ("f54_near_headlamp_led_signature", (204, 137, 241, 147), (284, 186)),
)
PROMPT = (
    "Produce one photorealistic close-up of an isolated silver sedan front-fascia panel, on the exact "
    "neutral light-gray canvas of <Picture 1>. <Picture 1> is the only geometry guide: keep its camera angle, "
    "perspective, exact panel silhouette, visual scale and position, the near headlamp position, grille "
    "center, lower intake position and outer bumper corner. Finish exactly the visible white face and hood strip "
    "in <Picture 1>, leaving the surrounding gray blank. Keep the clipped left and lower boundaries, without extending "
    "the painted part beyond them. <Picture 2> contains separate material close-ups from the same silver sedan. "
    "Use its dark honeycomb grille texture, thin white LED headlamp signature, black intake and silver clearcoat, "
    "at the scale of the geometry in <Picture 1>. Do not reproduce the arrangement of the material tiles. "
    "The output contains only this one front panel, never a complete car, wheel, tire, glass, side door, "
    "background scenery, cast shadow, labels or text. No rescaling or reframing."
)


def polygon_matte(polygon):
    large = Image.new("L", (4*NATIVE_W, 4*NATIVE_H))
    ImageDraw.Draw(large).polygon([(round(4*x), round(4*y)) for x, y in polygon], fill=255)
    return np.asarray(large.resize((NATIVE_W, NATIVE_H), Image.Resampling.BOX), dtype=np.float32)/255.


def make_geometry(white, support):
    clip = polygon_matte(CLIP)
    admitted = support*clip
    backdrop = blank_sweep()
    pre = (white.astype(np.float32)-backdrop*(1-support[..., None]))*clip[..., None]
    affine = np.column_stack((np.eye(2)*SCALE, SHIFT))
    to_frame = (NATIVE_W, NATIVE_H)
    placed = cv2.warpAffine(admitted, affine, to_frame, flags=cv2.INTER_LINEAR)
    placed_pre = cv2.warpAffine(pre, affine, to_frame, flags=cv2.INTER_LINEAR)
    target = np.rint(np.clip(placed_pre + backdrop*(1-placed[..., None]), 0, 255)).astype(np.uint8)
    y, x = np.nonzero(placed>.5)
    return target, admitted, [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]


def make_detail(photo, mask):
    canvas = Image.new("RGB", (NATIVE_W, NATIVE_H), (169, 169, 169))
    facts = []
    original = Image.fromarray(photo.astype(np.uint8))
    for label, box, center in SWATCHES:
        left, top, right, bottom = box
        if np.any(mask[top:bottom, left:right] < .99):
            raise ValueError(f"{label} is not wholly inside the manually traced real f54 appearance")
        source = original.crop(box)
        width, height = (4*side for side in source.size)
        x,y = (center[0]-width//2, center[1]-height//2)
        canvas.paste(source.resize((width,height),Image.Resampling.BICUBIC),(x,y))
        facts.append({"label":label,"source_xyxy_exclusive":list(box),
                      "source_crop_rgb_sha256":sha256(source.tobytes()).hexdigest(),
                      "destination_xyxy_exclusive":[x,y,x+width,y+height]})
    return canvas, facts


def draw_board(path, white, output_geometry, swatches, report):
    canvas = Image.new("RGB", (1206, 568), "#142938")
    draw = ImageDraw.Draw(canvas)
    title, body = (ImageFont.truetype(FONT,s) for s in (26,16))
    muted = "#d7e7ef"
    draw.text((16,10),"2.25 秒 · 只请原 H3 补前脸，不再生成整辆车",font=title,fill="white")
    draw.text((16,48),"白模沿用原机位。新参考把车灯、格栅、下进气口与清漆拆成独立材质。",font=body,fill=muted)
    roles = ((Image.fromarray(white), "原 f54 白模 · 仅图证标出截取边"),
             (Image.fromarray(output_geometry), "送 H3 图 1 · 固定的前脸投影"),
             (swatches, "送 H3 图 2 · 真实 H3 局部材质"))
    for i,(image,caption) in enumerate(roles):
        x=16+i*393
        draw.text((x,87),caption,font=body,fill=muted)
        overlay = image.copy()
        painter = ImageDraw.Draw(overlay)
        if i == 0:
            painter.line((*CLIP,CLIP[0]),fill="#63ead5",width=1)
        if i == 1:
            for name,point in report["independent_landmarks"].items():
                px,py=point["request_canvas_xy"]
                color = "#66e9d0" if "lamp" in name else "#ffbb8a" if "lobe" in name else "#ddb9ff"
                painter.ellipse((px-3,py-3,px+3,py+3),outline=color,width=2)
        canvas.paste(overlay,(x,114))
    previous = report["previous_cpu_correction"]
    draw.text((16,398),"原 2D 校正仍缺可信的 3 个部位 · 近侧灯缘、格栅上角、下进气口。",font=body,fill=muted)
    draw.text((16,434),f"本次取景内此前还缺 {previous['layout_pixels_without_actual_donor']} 个实际供体像素，"
              f"分成 {previous['connected_gaps_of_at_least_4_pixels']} 块至少 4 像素的区域。",font=body,fill=muted)
    draw.text((16,476),"只有通过位置和车型风格检查的前脸局部才可替换。图证彩色标记没有写进模型输入。",font=body,fill=muted)
    draw.text((16,517),"这是 CPU 准备的实验条件。尚无新的原 H3 前脸输出。",font=body,fill="#ffd199")
    canvas.save(path,quality=95,subsampling=0)


def run(out):
    request_path = BASE/"extra-angles/f054-request.json"
    receipt_path = BASE/"extra-angle-f054-actual/f054-actual-review.json"
    correction_path = BASE/"extra-angle-f054-reprojection/f054-nose-reprojection.json"
    request, receipt, correction = map(read,(request_path,receipt_path,correction_path))
    src = receipt_path.parent/"reference.png"
    target = request["picture_1"]
    white_path = request_path.parent/target["file"]
    mesh = ASSETS/"sedan.glb"
    if (digest(src) != receipt["public_reference_sha256"] or digest(src) != correction["source_h3_png_sha256"]
            or digest(receipt_path) != correction["source_evidence_sha256"] or digest(white_path) != target["sha256"]
            or digest(WORK) != request["trajectory_npz_sha256"] or digest(mesh) != request["same_proxy_mesh_sha256"]):
        raise ValueError("The known H3 source, immutable f54 view or strong negative evidence changed")
    with np.load(WORK,allow_pickle=False) as arrays:
        pose = arrays["camera_pose"][FRAME]
    if not np.array_equal(pose, request["camera_pose_from_full_white_trajectory_preserved"]):
        raise ValueError("The parent view is no longer exactly f54")
    white, full_support, _, _ = framed_proxy(*triangle_data(mesh),pose)
    if not np.array_equal(white,np.asarray(Image.open(white_path).convert("RGB"))):
        raise ValueError("Reprojection must start from the frozen white layout")

    geometry, admitted, bounds = make_geometry(white,full_support)
    annotation = receipt["manual_annotations"]
    photo = np.asarray(Image.open(src).convert("RGB"),dtype=np.float32)
    donor = polygon_matte(annotation["silhouette_polygon_xy"])
    swatches, tiles = make_detail(photo,donor)
    matrix, offset = two_point_map(annotation,target)
    tip = np.asarray(annotation["bumper_extents_rear_then_front"][1]) @ matrix.T + offset
    shift_tip = np.asarray(target["bumper_extents_rear_then_front"][1])-tip
    yy,xx = np.indices((NATIVE_H,NATIVE_W),dtype=float)
    grid = np.stack((xx,yy),axis=2)
    _, corrected_support = paint(photo,donor,inverse_front_grid(grid,tip[0],shift_tip),matrix,offset)
    missing = (admitted>.5) & (corrected_support<=.5)
    count,_,stats,_ = cv2.connectedComponentsWithStats(missing.astype(np.uint8),connectivity=8)
    independent = {}
    for name,(_,point) in HELD_POINTS.items():
        converted = np.asarray(point)*SCALE+SHIFT
        if admitted[point[1],point[0]]<.5:
            raise ValueError(f"The new crop excludes the independent {name} checkpoint")
        independent[name] = {"original_native_projection_xy":list(point),"request_canvas_xy":converted.round(3).tolist()}

    out.mkdir(parents=True,exist_ok=True)
    picture_1 = out/"picture-1-f054-white-fascia.png"
    picture_2 = out/"picture-2-f054-actual-fascia-materials.png"
    Image.fromarray(geometry).save(picture_1)
    swatches.save(picture_2)
    settings = request["pending_trial"]["retain_for_comparison"]
    report = {
        "scope":"CPU-prepared condition for a single f54 fascia PNG, without whole-car generation",
        "mother_frame":FRAME,"mother_seconds":request["mother_seconds"],"mother_sha256":request["mother_sha256"],
        "projection":{"original_camera_pose":pose.tolist(),"original_full_white_image_sha256":digest(white_path),
          "mesh_sha256":digest(mesh),"native_384x256_clip_polygon_xy":CLIP,
          "native_to_request":{"uniform_scale":SCALE,"shift_xy":SHIFT.tolist()},
          "request_to_native":{"uniform_scale":1/SCALE,"shift_xy":(-SHIFT/SCALE).tolist()},
          "target_bounds_xyxy_exclusive":bounds,"near_bumper_outer_corner_native_xy":target["bumper_extents_rear_then_front"][1],
          "near_bumper_outer_corner_request_xy":(np.asarray(target["bumper_extents_rear_then_front"][1])*SCALE+SHIFT).round(3).tolist()},
        "picture_1":{"file":picture_1.name,"sha256":digest(picture_1),"role":"precise f54 fascia only"},
        "picture_2":{"file":picture_2.name,"sha256":digest(picture_2),"role":"real f54 H3 material swatches only",
          "donor_png_sha256":digest(src),"donor_prompt_id":receipt["source_receipt"]["prompt_id"],
          "material_crops":tiles,"separate_bicubic_tile_scale":4,"whole_vehicle_body_or_wheels_visible":False},
        "previous_cpu_correction":{"prior_evidence_sha256":digest(correction_path),
          "unresolved_parts":["near headlamp inner tip","grille upper corner","lower intake lobe"],
          "layout_pixels_without_actual_donor":int(missing.sum()),"layout_pixels":int((admitted>.5).sum()),
          "connected_gaps_all_sizes":int(count-1),"connected_gaps_of_at_least_4_pixels":int((stats[1:,cv2.CC_STAT_AREA]>=4).sum()),
          "connected_gap_sizes_native_px":sorted(map(int,stats[1:,cv2.CC_STAT_AREA]),reverse=True)},
        "pending_trial":{"mother_frame":FRAME,"mode":"png","prompt":PROMPT,"retain_for_comparison":settings},
        "independent_landmarks":independent,
        "review":{"use_original_output_at_384x256_without_rescaling_or_fit":True,
          "max_landmark_error_request_px":8.,"equivalent_original_native_px":round(8./SCALE,3),
          "required_visible_parts":["near headlamp with both tips","real H3 LED profile","same honeycomb grille",
            "same black lower intake","silver clearcoat","complete approved bumper corner and clean edge"],
          "preserve_exact_native_placement_and_exclude":["wheels","tire contacts","windows","doors","entire car","cast shadow"],
          "test_composite_only_after_local_approval":"Place output at exact inverse affine, retain wheel/body pixels, show front seam and view consistency separately."},
        "new_model_calls":0,"new_generated_outputs":0,
    }
    board = out/"f054-fascia-condition.jpg"
    draw_board(board,white,geometry,swatches,report)
    report["board_sha256"]=digest(board)
    path=out/"f054-fascia-request.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"request":str(path),"request_sha256":digest(path),"bounds":bounds,
                      "actual_material_crops":len(tiles),"missing":report["previous_cpu_correction"]},indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    run(cli.parse_args().out)
