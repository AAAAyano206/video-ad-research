"""Expand held-out intermediate-photo comparisons to fixed views on both sides."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import audit

RANGES = {"right_rear": (127, 135, "cross-master-followup"), "left_rear": (207, 232, "three-case-followup")}
HALF_GAPS = (1, 2, 3)
LUMA = np.float32([.2126, .7152, .0722])
Y, X = np.mgrid[:288, :512].astype(np.float32)


@lru_cache(maxsize=40)
def inputs(side, angle, assets=None):
    if assets is None:
        root = ROOT/".runtime"/RANGES[side][2]/"model"
        photo, maskfile = root/f"cfv/22/{angle:03}.jpg", root/f"masks-22/{angle:03}.png"
    else:
        photo, maskfile = assets/side/f"{angle:03}.jpg", assets/side/f"{angle:03}.png"
    if not photo.is_file() or not maskfile.is_file():
        raise ValueError(f"Missing prepared photo or matte for {side} {angle}.")
    pixels = cv2.cvtColor(cv2.imread(str(photo), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw = cv2.imread(str(maskfile), cv2.IMREAD_GRAYSCALE)
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(np.uint8(raw>=128))
    if count < 2:
        raise ValueError(f"No vehicle mask for {side} {angle}.")
    index = 1+np.argmax(sizes[1:, cv2.CC_STAT_AREA])
    alpha = cv2.dilate(np.uint8(labels==index), np.ones((3, 3), np.uint8))*np.float32(raw/255.)
    alpha[np.abs(X-260)>242] = 0
    return pixels, alpha, audit.digest(photo)


def reconstruct(side, mid, gap, assets):
    ends = [inputs(side, a, assets)[:2] for a in (mid-gap,mid+gap)]
    planes = [np.dstack((pic.astype(np.float32)*alpha[...,None], alpha)) for pic, alpha in ends]
    gray = [cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY) for pic, _ in ends]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fw = dis.calc(gray[0], gray[1], None)
    bw = dis.calc(gray[1], gray[0], None)
    opt = [cv2.remap(p, X-.5*v[...,0], Y-.5*v[...,1], cv2.INTER_LINEAR) for p,v in zip(planes,(fw,bw),strict=True)]
    return {"equal_blend": (planes[0]+planes[1])*.5, "flow": (opt[0]+opt[1])*.5}


def bands(pixels):
    luma = pixels@LUMA
    return luma-cv2.GaussianBlur(luma, (0,0), 7.5)


def picture(data):
    return np.clip(data[...,:3]/np.maximum(data[...,3,None],.003), 0, 255)


def visual(pixels, alpha):
    bg = np.asarray((48,66,79))
    return Image.fromarray(np.rint(np.clip(pixels*alpha[...,None]+bg*(1-alpha[...,None]),0,255)).astype(np.uint8))


def audit_side(side, low, high, assets):
    rows, examples = [], {}
    middle = (low+high)//2
    for mid in range(low+max(HALF_GAPS), high-max(HALF_GAPS)+1):
        truth, shape, sha = inputs(side, mid, assets)
        baseline = bands(truth)
        methods = [reconstruct(side, mid, off, assets) for off in HALF_GAPS]
        mask = shape>.96
        for grouping in methods:
            for image in grouping.values():
                mask &= image[...,3]>.93
        inner = cv2.distanceTransform(np.uint8(mask),cv2.DIST_L2,3)>4.
        if inner.sum()<1000:
            raise ValueError(f"Common interior too small at {side} {mid}.")
        measurements = []
        for gap, grouping in zip(HALF_GAPS, methods, strict=True):
            result = {}
            for method, plane in grouping.items():
                pixels = picture(plane)
                result[method] = {
                    "interior_rgb_mae": float(np.abs(pixels-truth)[inner].mean()),
                    "interior_highfreq_luma_pearson_r": float(np.corrcoef(baseline[inner],bands(pixels)[inner])[0,1]),
                }
            measurements.append({"angle_label_gap": 2*gap, **result})
        rows.append({"heldout_angle_label": mid, "heldout_real_photo_sha256": sha,
                     "common_interior_pixels": int(inner.sum()), "comparison": measurements})
        if mid==middle:
            examples = {"label": mid, "truth": visual(truth,shape),
                        **{k:visual(picture(v),v[...,3]) for k,v in methods[-1].items()}}
    summary = []
    for i, gap in enumerate(HALF_GAPS):
        cases = [row["comparison"][i] for row in rows]
        before = np.asarray([row["equal_blend"]["interior_rgb_mae"] for row in cases])
        after = np.asarray([row["flow"]["interior_rgb_mae"] for row in cases])
        summary.append({"angle_label_gap": 2*gap, "n": len(cases), "n_flow_better": int((after<before).sum()),
                        "equal_blend_rgb_mae_p50": float(np.median(before)), "flow_rgb_mae_p50": float(np.median(after)),
                        "paired_gain_rgb_mae_p50": float(np.median(before-after)),
                        "flow_highfreq_luma_r_p50": float(np.median([c["flow"]["interior_highfreq_luma_pearson_r"] for c in cases]))})
    return {"same_centers": [r["heldout_angle_label"] for r in rows], "readback": rows, "summary": summary}, examples


def illustrate(examples):
    image = Image.new("RGB",(1210,665),"#f1f5f7")
    draw = ImageDraw.Draw(image)
    fonts = ROOT/"research/report-fonts"
    bold = lambda n: ImageFont.truetype(str(fonts/"NotoSansSC-Bold.ttf"),n)
    font = lambda n: ImageFont.truetype(str(fonts/"NotoSansSC-Regular.ttf"),n)
    draw.text((22,17),"同一真实 Golf 的两侧留出照片",font=bold(35),fill="#234454")
    draw.text((22,64),"中间实拍不进入插补。以下展示两端照片的角度标签间隔为 6° 的压力对照。",font=font(22),fill="#36586a")
    for col,title in enumerate(("未参与插补的真实中间角","两端照片直接平均","两端照片双向配准")):
        draw.text((22+395*col,113),title,font=bold(23),fill="#234454")
    for row,(label, data) in enumerate(zip(("右后侧","左后侧"),examples,strict=True)):
        y=151+240*row
        for c,key in enumerate(("truth","equal_blend","flow")):
            image.paste(data[key].resize((372,209),Image.Resampling.LANCZOS),(22+395*c,y))
        draw.text((22,y+208),f"{label}，留出标签 {data['label']}°",font=font(17),fill="#36586a")
    draw.text((22,630),"角度为资料标签，同一真实车的相邻照片不是相互独立的车辆样本。",font=font(18),fill="#36586a")
    image.save(HERE/"model-photo-comparison.jpg",quality=93,subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="prepared CFV photos and the exact evaluation mattes")
    parser.add_argument("--check", action="store_true", help="verify the published result without replacing its data or figure")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    bound = audit.load(ROOT/"research/three-case-followup/model/real-car-receipt.json")["source"]["photos_sha256"]
    for angle in range(207,233):
        assert inputs("left_rear",angle,args.assets)[2] == bound[str(angle)]
    result, examples = {}, []
    for side,(low,high,_folder) in RANGES.items():
        measured, visual = audit_side(side,low,high,args.assets)
        measured["source_photo_sha256_by_angle"] = {str(k): inputs(side,k,args.assets)[2] for k in range(low,high+1)}
        result[side] = measured
        examples.append(visual)
    output = {"protocol_sha256": audit.digest(HERE/"model-photo-protocol.json"), "per_side": result,
              "new_h3_main_calls": 0, "new_h3_vae_calls": 0, "new_hypit_calls": 0}
    destination = HERE/"model-photo-results.json"
    if args.check:
        if output != audit.load(destination):
            raise ValueError("Measured photo results differ from the frozen result.")
        print("Matched the frozen CFV photo audit.")
    else:
        illustrate(examples)
        destination.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({side:value["summary"] for side,value in result.items()},ensure_ascii=False))


if __name__ == "__main__":
    main()
