#!/usr/bin/env python3
"""Make the figure from the final full-length Hypit clips and frozen windows."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import HERE, EVIDENCE, EXAMPLES, ROLES, decode, masks, measure

BG = "#f2f5f5"
INK = "#13232a"
TEAL = "#176b70"
GOLD = "#a35b19"
FONT = Path(os.getenv("RAIN_PLOT_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"))


def place(draw, position, text, size=24, color=INK):
    draw.text(position, text, fill=color, font=ImageFont.truetype(str(FONT), size))


def box(cx, cy):
    return (max(0, round(cx) - 56), max(0, min(198, round(cy) - 36)),
            min(384, round(cx) + 24), max(0, min(198, round(cy) - 36)) + 58)


def picture(array, bounds, output=(260, 187)):
    return Image.fromarray(array).crop(bounds).resize(output, Image.Resampling.LANCZOS)


def highlight(original, edit):
    delta = measure.luma(edit.astype(np.float32) - original)
    result = np.asarray(Image.fromarray(edit).convert("L").convert("RGB")).copy()
    result = (0.40 * result).astype(np.uint8)
    selected = delta > 2.
    value = np.clip(np.rint(76. + 14. * delta[selected]), 75, 253).astype(np.uint8)
    result[selected] = np.stack((value, np.clip(value.astype(np.int32) * .59, 0, 225).astype(np.uint8), value // 7), axis=1)
    return result


def plot():
    ratios = measure.load(HERE / "results.json")
    matched = measure.load(HERE / "matched-baseline-results.json")
    frozen, regions = masks()
    clips = {role:decode(EVIDENCE / f"{role}.mp4") for role in ("unchanged", *ROLES)}
    clips["unchanged"] = decode(EVIDENCE / "unchanged-matched.mp4")
    rows = ratios["rows"]
    sheet = Image.new("RGB", (1460, 1760), BG)
    draw = ImageDraw.Draw(sheet)
    place(draw, (36, 24), "原 H3 母版 #12107 的可见路面飞水", 40)
    place(draw, (36, 79), "同一轮位、遮挡、底板和原声。实验只将迟排臂的指令后移 26 帧。", 23)
    columns = [
        ("同输入关闭层／测区", TEAL), ("同步成片", TEAL), ("迟排成片", GOLD),
        ("同步差图", TEAL), ("迟排差图", GOLD),
    ]
    for j, (label, color) in enumerate(columns):
        place(draw, (36 + j * 280, 126), label, 22, color)
    for i, frame in enumerate(EXAMPLES):
        y = 168 + i * 232
        contact = frozen["interpolated_rear_contacts"][frame]
        bounds = box(*contact)
        original = clips["unchanged"][frame]
        shown = original.copy()
        outlines, _ = cv2.findContours(regions["visible_road"][frame].astype(np.uint8),
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown, outlines, -1, (73, 224, 210), 1)
        cv2.circle(shown, tuple(map(round, contact)), 2, (246, 203, 87), -1)
        aligned, delayed = (clips[role][frame] for role in ROLES)
        for j, array in enumerate((shown, aligned, delayed, highlight(original, aligned), highlight(original, delayed))):
            sheet.paste(picture(array, bounds), (36 + j*280, y))
        example = rows[frame]
        left, right = (example[role]["visible_positive_luma_mean"] for role in ROLES)
        place(draw, (36, y + 192),
              f"第 {frame} 帧 / {frame / 24.:.3f} 秒　首轮同步：{left:.2f}　迟排：{right:.2f}　亮度码值", 20)
    left, right, top, bottom = 91, 1416, 1150, 1469
    maximum = max(1., max(row[role]["visible_positive_luma_mean"] or 0. for row in rows for role in ROLES))
    scale = np.ceil(maximum * 2.) / 2.
    for window in ratios["windows"]:
        start, end = (left + (right-left)*window[key]/143 for key in ("start", "end"))
        draw.rectangle((start, top, end, bottom), fill="#d8edec" if window["intended"]=="registered" else "#f0e6d4")
    for fraction in (0., .25, .5, .75, 1.):
        y = bottom - fraction * (bottom-top)
        draw.line((left, y, right, y), fill="#ccd7db", width=2)
        place(draw, (33, y-14), f"{fraction * scale:.1f}", 19)
    for role, color in zip(ROLES, (TEAL, GOLD), strict=True):
        points = [(left + (right-left)*row["frame"]/143,
                   bottom-(bottom-top)*(row[role]["visible_positive_luma_mean"] or 0.)/scale) for row in rows]
        draw.line(points, fill=color, width=4, joint="curve")
    for frame in (0, 24, 48, 72, 96, 120, 143):
        x = left + (right-left) * frame / 143
        place(draw, (x-8, bottom+8), str(frame), 19)
    place(draw, (36, 1510), "曲线为首轮测区正亮度均值。差图标出相对同输入基线增亮超过 2 码值的像素。", 21)
    draw.rounded_rectangle((36, 1554, 1424, 1726), 16, fill="white")
    place(draw, (57, 1568), "实际成片的保护区 RGB MAE P95（码值）", 25)
    place(draw, (545, 1608), "前景", 21)
    place(draw, (750, 1608), "后轮接地", 21)
    place(draw, (1020, 1608), "顶部", 21)
    for index, (heading, data, color) in enumerate((
        ("首轮，基线由原 AVC 直接送入 Hypit", ratios, GOLD),
        ("补验，基线走与变体相同的 RGB 输入", matched, TEAL),
    )):
        y = 1642 + index * 36
        place(draw, (57, y), heading, 20, color)
        for x, region in zip((545, 750, 1020), ("foreground", "rear_contact", "top"), strict=True):
            values = [data["protection_rgbmae_p95"][role][region] for role in ROLES]
            place(draw, (x, y), f"{values[0]:.4f}／{values[1]:.4f}", 20, color)
    sheet.save(HERE / "cross-master-rain.png", optimize=True)


if __name__ == "__main__":
    plot()
