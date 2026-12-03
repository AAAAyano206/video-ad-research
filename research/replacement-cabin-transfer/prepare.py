"""Register a second fictional H3 passenger to the existing empty-cabin master."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "replacement-cabin"))
from control import FRAMES, HEIGHT, WIDTH, SIZED_MOTHER, decode, digest, write_guide

ARCHIVE = ROOT / "lienyu-h3-ad-workbench/cabin-reference-pilot/results"
PRIOR = HERE.parent / "replacement-cabin/evidence-v2"
RUNTIME = ROOT / ".runtime/replacement-cabin-transfer"
SIZED_SHA256 = "ba39d7bb1e17961267adbf56aa976c31c8679bd717ecc22110a02f35f3c0307d"
CASE_NAMES = ("25201-empty", "25201-occupied", "25202-empty", "25202-occupied")
HEAD_AND_TORSO = np.int32([
    (158, 54), (175, 47), (187, 47), (196, 61), (215, 61), (224, 82),
    (226, 121), (237, 135), (258, 148), (275, 166), (289, 196),
    (299, 236), (301, 294), (290, 339), (260, 366), (105, 368), (75, 357),
    (62, 329), (55, 284), (55, 260), (60, 230), (76, 189), (100, 163),
    (123, 141), (140, 130), (141, 104), (139, 89), (143, 70),
])
HAIRLINE = np.int32([
    (139, 96), (140, 84), (142, 75), (146, 67), (154, 62), (164, 56), (171, 52),
    (181, 47), (189, 50), (193, 58), (205, 62), (212, 69), (218, 80), (221, 93),
    (217, 105), (144, 105),
])
PERSON_WARP = np.float32([[.92, 0, 23], [0, .94, 9]])
ROOF_PROFILE = ((62, 98, 130, 153, 181, 212, 245, 287, 321),
                (63, 51, 43, 42, 43, 44, 45, 49, 52))
DASH_PROFILE = ((46, 78, 118, 148, 174, 203, 214, 219, 231, 272, 320),
                (312, 311, 315, 316, 316, 317, 316, 304, 285, 282, 282))


def evidence_inputs():
    raw = ARCHIVE / "remote-receipt.json"
    manifest = json.loads(raw.read_text())
    if not manifest["same_service_processes"]:
        raise ValueError("Expected original H3 archival receipts")
    rows = {row["case"]: row for row in manifest["runs"]}
    if digest(SIZED_MOTHER) != SIZED_SHA256:
        raise ValueError("Unexpected Hypit-sized 25201 master")
    for name in CASE_NAMES:
        row = rows[name]
        if row["checkpoint"] != "minimax_h3_fl2va_int8_convrot.safetensors" or not row["remote_completion"]:
            raise ValueError(f"Unexpected H3 lineage for {name}")
        if row["video_sha256"] != digest(ARCHIVE / name / "video.mp4"):
            raise ValueError(f"Archived H3 {name} does not match its receipt")
    finished = json.loads((PRIOR / "summary.json").read_text())
    if finished["original_master_sha256"] != rows["25201-empty"]["video_sha256"]:
        raise ValueError("Previously rendered passenger does not use this master")
    path = PRIOR / "cabin-variant.mp4"
    if finished["hypit"]["variant"]["file_sha256"] != digest(path):
        raise ValueError("Previously rendered passenger differs from its Hypit receipt")
    return rows, raw


def head_motion(donor):
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in donor]
    reference = gray[12][87:127, 155:207]
    shifts = []
    for picture in gray:
        result = cv2.matchTemplate(picture[75:139, 143:219], reference, cv2.TM_CCOEFF_NORMED)
        _minimum, strength, _origin, (dx, dy) = cv2.minMaxLoc(result)
        shifts.append((dx - 12, dy - 12) if strength > .62 else (0, 0))
    return np.rint(cv2.GaussianBlur(np.float32(shifts), (1, 0), 0, sigmaY=1.25)).astype(np.int32)


def donor_support(empty, occupied, shift):
    coarse = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(coarse, [HEAD_AND_TORSO], 1)
    near = cv2.dilate(coarse, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    core = cv2.erode(coarse, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    door_head = np.zeros_like(coarse)
    cv2.fillPoly(door_head, [np.int32([(117, 42), (225, 42), (233, 121), (122, 145)])], 1)
    seed_inside = core & ~door_head.astype(bool)
    # Pin the real eye/nose/cheek region, but let the segmentation choose
    # the outer face and hair. The two source cabin frames help reject trim.
    seed_inside[81:132, 155:206] = True
    difference = cv2.absdiff(empty, occupied).astype(np.float32).mean(axis=2)
    trim_seed = ~near | (~coarse.astype(bool) & (difference < 9))
    owner = np.full(coarse.shape, cv2.GC_PR_BGD, np.uint8)
    owner[(coarse > 0) & (difference >= 14)] = cv2.GC_PR_FGD
    owner[seed_inside] = cv2.GC_FGD
    owner[trim_seed] = cv2.GC_BGD
    x0, x1, y0, y1 = 40, 320, 34, 380
    labels = owner[y0:y1, x0:x1].copy()
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(occupied[y0:y1, x0:x1], labels, None, background_model, foreground_model,
                1, cv2.GC_INIT_WITH_MASK)
    owner[y0:y1, x0:x1] = labels
    person = ((owner == cv2.GC_FGD) | (owner == cv2.GC_PR_FGD)).astype(np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    components, indexes, stats, _ = cv2.connectedComponentsWithStats(person)
    if components < 2:
        raise ValueError("No passenger recovered from donor")
    mask = indexes == int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    # Seat trim and hair are both dark in the donor; the appearance-only
    # partition cut across its forehead. Restore the actual traced outline
    # of the donor hair, tracking the small facial movement across the clip.
    hair = np.zeros_like(coarse)
    cv2.fillPoly(hair, [HAIRLINE + shift], 1)
    alpha = cv2.GaussianBlur((mask | (hair > 0)).astype(np.float32), (0, 0), .95)
    alpha[alpha < .008] = 0
    return alpha, difference


def physical_guards():
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    dash = np.interp(np.arange(WIDTH), *DASH_PROFILE)
    roof = np.interp(np.arange(WIDTH), *ROOF_PROFILE)
    mirror = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mirror, [np.int32([(230, 57), (331, 52), (337, 102), (232, 111), (226, 91)])], 1)
    door = x <= np.interp(y, [0, 65, 112, 158, 206, 272, 315, 383],
                          [145, 115, 108, 101, 87, 72, 59, 57])
    driver = x >= 311
    upper = (y <= roof) | mirror.astype(bool)
    dashboard = y >= dash
    guards = {"guard_driver": driver, "guard_dashboard": dashboard, "guard_glass_trim": upper | door}
    feather = np.clip((dash - y - .25) / 3.5, 0., 1.)
    return guards, feather


def guide_frames(base, clean, donor):
    guards, feather = physical_guards()
    locked = np.logical_or.reduce(tuple(guards.values()))
    guide = base.copy()
    weights = np.zeros(base.shape[:3], np.float32)
    area, face_area, optical_delta = [], [], []
    shifts = head_motion(donor)
    for i, (source, empty, occupied, shift) in enumerate(zip(base, clean, donor, shifts, strict=True)):
        alpha, donor_difference = donor_support(empty, occupied, shift)
        weights[i] = cv2.warpAffine(alpha, PERSON_WARP, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR) * feather
        weights[i][locked | (weights[i] < .008)] = 0.
        color = cv2.warpAffine(occupied, PERSON_WARP, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        selection = weights[i] > 0
        weight = weights[i][selection, None]
        guide[i][selection] = np.rint(source[selection] * (1. - weight) + color[selection] * weight).astype(np.uint8)
        area.append(int(np.count_nonzero(weights[i] > .6)))
        face_area.append(int(np.count_nonzero(weights[i, 85:153, 158:215] > .6)))
        optical_delta.append(float(np.median(donor_difference[alpha > .8])))
    if not np.array_equal(base[weights == 0], guide[weights == 0]) or np.any(weights[:, locked] > 0):
        raise ValueError("Passenger controls changed a protected source region")
    if min(area) < 18_000 or min(face_area) < 2_000:
        raise ValueError("Incomplete head or torso coverage")
    guards = {key: np.broadcast_to(mask, weights.shape) for key, mask in guards.items()}
    guards["guard_outside"] = weights == 0
    result = {"support_pixels_gt_0_6": area, "face_core_pixels_gt_0_6": face_area,
              "hairline_tracking_shift_px": shifts.tolist(),
              "matched_donor_source_rgb_mae_median": round(float(np.median(optical_delta)), 3)}
    return guide, weights, guards, result


def contact_sheet(path, base, first, donor, guide):
    font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 21)
    small = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 16)
    selected = (12, 48, 84, 120)
    names = ("同一座舱空座母版", "既有副驾 A · Hypit 成片", "副驾 B · 归档供体", "副驾 B · 写入引导")
    image = Image.new("RGB", (1344, 1000), "#15242d")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), "同一座舱的两位虚拟乘客 · 副驾 B 为进入 H3 VAE 前的预览", font=font, fill="white")
    for c, (caption, source) in enumerate(zip(names, (base, first, donor, guide), strict=True)):
        x = 8 + c * 334
        draw.text((x, 47), caption, font=small, fill="#e1eff8")
        for r, frame in enumerate(selected):
            y = 77 + r * 228
            picture = Image.fromarray(source[frame]).resize((326, 217), Image.Resampling.LANCZOS)
            image.paste(picture, (x, y))
            if c == 0:
                draw.text((x + 5, y + 4), f"{frame / 24:.2f} 秒", fill="white", font=small,
                          stroke_width=2, stroke_fill="#15242d")
    image.save(path, quality=94, subsampling=0)


def run(work, evidence):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1610)
    rows, remote = evidence_inputs()
    source = decode(SIZED_MOTHER, resize=False)
    empty, donor = [decode(ARCHIVE / name / "video.mp4", resize=True) for name in CASE_NAMES[2:]]
    guide, weights, guards, detail = guide_frames(source, empty, donor)
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    path = work / "controls.npz"
    np.savez_compressed(path, guide=guide, matte=weights, **guards)
    report = {
        "stage": "pre-VAE visual control only",
        "source_sha256": rows["25201-empty"]["video_sha256"],
        "sized_source_sha256": SIZED_SHA256, "original_h3_archive_receipt_sha256": digest(remote),
        "archive_input_cases": rows, "controls_sha256": digest(path), "frames": FRAMES,
        "face_and_jacket_affine": PERSON_WARP.tolist(),
        "hard_source_pixels_changed": {key: int(np.count_nonzero(np.any(source != guide, axis=3) & value))
                                       for key, value in guards.items()},
    } | detail
    (work / "master-receipt.json").write_text(json.dumps(rows["25201-empty"], indent=2) + "\n")
    (work / "control.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (evidence / "guide-proof.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_guide(work / "passenger-b-guide.mp4", guide)
    first = decode(PRIOR / "cabin-variant.mp4", resize=False)
    contact_sheet(evidence / "comparison.jpg", source, first, donor, guide)
    print(json.dumps({"frames": FRAMES, "minimum_person_area": min(detail["support_pixels_gt_0_6"]),
                      "minimum_face_core_area": min(detail["face_core_pixels_gt_0_6"]),
                      "hard_source_pixels_changed": report["hard_source_pixels_changed"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=RUNTIME)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    run(args.work, args.evidence)
