"""Prepare one frozen f134 H3 control using authentic close-ups as image two."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from late_neutral import FRAME, NATIVE_H, NATIVE_W, review
from register import FONT, HERE, MASTER_SHA, REF_DIR, RUNTIME, digest


CONTROL = HERE / "evidence/late-neutral/late-neutral-control.json"
PREVIOUS_RUN = RUNTIME / "replacement-model-geometry/h3-late-neutral"
EVIDENCE = HERE / "evidence/late-appearance-only"
CROPS = (
    ("side_glass_and_trim", "侧窗玻璃和边框", (53, 118, 82, 134), (99, 67)),
    ("grille_pattern", "进气格栅纹理", (166, 157, 204, 177), (284, 67)),
    ("headlamp_light_strip", "前灯签名灯带", (122, 154, 156, 167), (99, 183)),
    ("silver_clearcoat", "银漆明暗与清漆反光", (45, 142, 79, 162), (284, 183)),
)
SWATCH_SCALE = 3
WHOLE_BODY_WORDING = (
    "Use the car from <Picture 2> solely as the body-design and material reference. "
    "Preserve its grille, headlamp shape, window outline, four doors, paint and overall design. "
    "Match the angle in <Picture 1>."
)
SWATCH_WORDING = (
    "<Picture 2> contains four disconnected close-up material samples of a grille, a headlamp, glass and silver "
    "paint. Use only these local materials and details. Take the body proportions, front-to-side view, "
    "perspective, silhouette, both tire centers, wheelbase and window placement exclusively from <Picture 1>. "
    "Never reproduce the arrangement or margins of the four samples. Match the angle in <Picture 1>."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tile_preview(src):
    canvas = Image.new("RGB", (NATIVE_W, NATIVE_H), (169, 169, 169))
    records = []
    for key, label, source_box, center in CROPS:
        crop = src.crop(source_box)
        wh = tuple(size*SWATCH_SCALE for size in crop.size)
        at = (center[0]-wh[0]//2, center[1]-wh[1]//2)
        canvas.paste(crop.resize(wh, Image.Resampling.BICUBIC), at)
        records.append({"key": key, "label": label, "source_box_xyxy_exclusive": list(source_box),
                        "source_crop_rgb_bytes_sha256": sha256(crop.tobytes()).hexdigest(),
                        "destination_box_xyxy_exclusive": [*at, at[0]+wh[0], at[1]+wh[1]]})
    return canvas, records


def board(path, layout, prior_input, prior_output, swatch, source_photo, target):
    canvas = Image.new("RGB", (1200, 722), "#142938")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 27)
    text = ImageFont.truetype(FONT, 17)
    color = "#d4e4ec"
    draw.text((16, 10), "5.58 秒 · 只保留原 H3 局部细节，去掉整车旧机位", fill="white", font=title)
    draw.text((16, 51), "同一张 f134 白模、同一原 H3 模型和 seed。新条件尚未生成结果。", fill=color, font=text)
    pairs = ((layout, "固定图 1  ·  f134 白模与接地"),
             (prior_input, "上轮图 2  ·  f31 整车外观"),
             (swatch, "本轮图 2  ·  只有四处局部材质"))
    for index, (photo, label) in enumerate(pairs):
        x = 16+392*index
        draw.text((x, 85), label, fill=color, font=text)
        canvas.paste(photo, (x, 113))
    source = source_photo.copy()
    overlay = ImageDraw.Draw(source)
    for _, _, bounds, _ in CROPS:
        overlay.rectangle((bounds[0], bounds[1], bounds[2]-1, bounds[3]-1), outline="#63ffd7", width=1)
    draw.text((16, 388), "真实 f31 原 H3 输出与裁剪位置", fill=color, font=text)
    draw.text((408, 388), "上轮 f134 真实结果 · 整车入画", fill=color, font=text)
    canvas.paste(source, (16, 418))
    canvas.paste(prior_output, (408, 418))
    draw.text((800, 391), "固定白模的检查点", fill="white", font=text)
    for line, (x, y) in zip(("后轮中心", "前轮中心"), target["rim_centers_rear_then_front"], strict=True):
        row = 431 if line.startswith("后") else 467
        draw.text((800, row), f"{line}   ({x:.1f}, {y:.1f}) px", fill=color, font=text)
    draw.text((800, 502), f"轮心跨距   {target['wheel_span_px']:.3f} px", fill=color, font=text)
    draw.text((800, 537), "先查原始跨距和近侧接地点", fill=color, font=text)
    draw.text((800, 572), "再查前后保险杠是否对上白模", fill=color, font=text)
    draw.text((16, 690), "绿色方框只用于图证。实际第二张输入没有文字、原片背景、全车轮廓或轮胎。", fill=color, font=text)
    canvas.save(path, quality=95, subsampling=0)


def build(out):
    request = read(CONTROL)
    prior = read(PREVIOUS_RUN / "receipt.json")
    donor = read(REF_DIR / "receipt.json")
    config = request["pending_trial"]
    geometry = CONTROL.parent / request["picture_1"]["file"]
    old_appearance = CONTROL.parent / request["picture_2"]["file"]
    prior_output = PREVIOUS_RUN / "reference.png"
    donor_file = REF_DIR / "reference.png"
    expected_run = {"anchor_frame": FRAME, "master_sha256": MASTER_SHA, "decoded_output": "png",
                    "provider": "ModelArts", "completed": True, "prompt": config["prompt"],
                    "anchor_sha256": digest(geometry), "secondary_reference_sha256": digest(old_appearance),
                    "reference_png_sha256": digest(prior_output)}
    if (any(prior.get(key) != value for key, value in expected_run.items())
            or expected_run["anchor_sha256"] != request["picture_1"]["sha256"]
            or expected_run["secondary_reference_sha256"] != request["picture_2"]["sha256"]
            or donor["provider"] != "ModelArts" or not donor["completed"] or donor["anchor_frame"] != 31
            or donor["master_sha256"] != MASTER_SHA or donor["reference_png_sha256"] != digest(donor_file)
            or donor["reference_png_sha256"] != request["picture_2"]["source_reference_sha256"]):
        raise ValueError("The two original H3 jobs, the fixed white proxy or the previous appearance input changed")
    if prior["prompt"].count(WHOLE_BODY_WORDING) != 1:
        raise ValueError("Expected one material-reference wording to replace")
    kept = {"seed": prior["seed"], "h3_output_extract_frame": prior["extract_frame"],
            "model": prior["model"], "steps": prior["steps"]}
    if kept != config["retain_for_comparison"] or (prior["width"], prior["height"]) != (NATIVE_W, NATIVE_H):
        raise ValueError("The actual reference job and frozen model settings disagree")

    original = Image.open(donor_file).convert("RGB")
    swatches, crop_proof = tile_preview(original)
    out.mkdir(parents=True, exist_ok=True)
    white_path = out / geometry.name
    white_path.write_bytes(geometry.read_bytes())
    crop_path = out / "picture-2-real-h3-detail-swatches.png"
    swatches.save(crop_path)
    board_path = out / "late-appearance-only-control.jpg"
    board(board_path, Image.open(white_path).convert("RGB"), Image.open(old_appearance).convert("RGB"),
          Image.open(prior_output).convert("RGB"), swatches, original, request["picture_1"])
    report = {
        "scope": "CPU-prepared H3 f134 controlled follow-up only; no new generated image",
        "mother_frame": FRAME, "mother_seconds": FRAME/24, "master_sha256": MASTER_SHA,
        "neutral_canvas_width_height": [NATIVE_W, NATIVE_H],
        "previous_neutral_request_sha256": digest(CONTROL),
        "previous_neutral_h3": {"prompt_id": prior["prompt_id"], "receipt_sha256": digest(PREVIOUS_RUN/"receipt.json"),
                                "image_sha256": digest(prior_output), "image_two_sha256": digest(old_appearance)},
        "picture_1": request["picture_1"] | {"sha256": digest(white_path), "byte_identical_to_previous_run": True},
        "picture_2": {"file": crop_path.name, "sha256": digest(crop_path), "source_reference_sha256": digest(donor_file),
                      "source_reference_prompt_id": donor["prompt_id"], "source_receipt_sha256": digest(REF_DIR/"receipt.json"),
                      "source_frame": donor["anchor_frame"], "source_color": "native silver H3 sedan",
                      "source_pixel_origin": "exact bounding crops of the original H3 output, bicubic 3× enlargement only",
                      "neutral_rgb": [169, 169, 169], "crops": crop_proof,
                      "whole_vehicle_wheel_contact_or_road_visible": False},
        "pending_trial": config | {
            "prompt": prior["prompt"].replace(WHOLE_BODY_WORDING, SWATCH_WORDING),
            "picture_roles": {"1": "same exact f134 white geometry", "2": "independent f31 part and material close-ups only"},
            "retain_for_comparison": kept,
            "same_requested_frames_lora_size": {"frames": prior["frames"], "lora": prior["lora"],
                                                "size": [prior["width"], prior["height"]]},
            "causal_limit": "Changes photo two and only its role wording. This is a targeted condition test; "
                            "it cannot isolate changes in pixels from changes in the material instruction.",
        },
        "review": request["review"], "board_sha256": digest(board_path), "new_model_calls": 0,
    }
    spec = out / "late-appearance-only-request.json"
    spec.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"request": str(spec), "request_sha256": digest(spec), "picture_1_sha256": digest(white_path),
                      "picture_2_sha256": digest(crop_path)}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=EVIDENCE)
    cli.add_argument("--review-annotations", type=Path, help="Evaluate annotated output from this new request")
    args = cli.parse_args()
    if args.review_annotations:
        result = review(args.out / "late-appearance-only-request.json", args.review_annotations)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 2)
    build(args.out)
