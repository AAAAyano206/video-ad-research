#!/usr/bin/env python3
"""Draw evidence boards directly from Hypit deliveries listed in manifest.json."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


PAPER = "#f1f5f7"
INK = "#162c3c"
MUTED = "#476071"
WHITE = "#ffffff"
BLUE = "#dce9f4"
AMBER = "#f3e4c9"
MARKS = {
    "passed_sample_review": ("样帧通过", "#d9eee3", "#235241"),
    "needs_revision": ("需返修", "#f8e4d9", "#783a24"),
    "pending_review": ("待审核", "#e6ebef", "#465968"),
}
TIMES = ((2, "公共开场"), (8.75, "中间车镜"), (15.5, "公共收尾"))
TIME_CAR = TIMES[1][0]
SAMPLE_IDS = ("variant-001", "variant-014")


@lru_cache(maxsize=None)
def font(size, bold=False):
    family = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if family.is_file():
        return ImageFont.truetype(str(family), size, index=2 if bold else 0)
    if shutil.which("fc-match"):
        style = "Bold" if bold else "Regular"
        candidate = subprocess.check_output([
            "fc-match", "-f", "%{file}\n%{index}\n%{lang}\n",
            f"Noto Sans CJK SC:style={style}:lang=zh-cn",
        ], text=True).splitlines()
        if len(candidate) == 3 and candidate[0] and "zh-cn" in candidate[2].split("|"):
            return ImageFont.truetype(candidate[0], size, index=int(candidate[1] or 0))
    raise RuntimeError("绘制中文图证需要简体中文字体，请安装 Noto Sans CJK SC。")


def label(draw, xy, caption, size, *, bold=False, color=INK, anchor="lt"):
    draw.text(xy, caption, fill=color, font=font(size, bold), anchor=anchor)


def extract(path, time, size):
    if not path.is_file():
        raise FileNotFoundError(path)
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-ss", str(time), "-i", str(path),
        "-map", "0:v:0", "-frames:v", "1", "-filter_threads", "1", "-vf",
        f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease:flags=lanczos",
        "-c:v", "png", "-threads", "1", "-f", "image2pipe", "-",
    ], timeout=30)
    if not data:
        raise ValueError(f"{path.name} 没有 {time:g} 秒的画面。")
    with Image.open(BytesIO(data)) as shot:
        return ImageOps.pad(shot.convert("RGB"), size, color="black")


def timeline(root, manifest, pool):
    indexed = {row["id"]: row for row in manifest["variants"]}
    examples = [indexed[variant_id] for variant_id in SAMPLE_IDS]
    for row in examples:
        checks = row["checks"]
        if checks["common_frames_by_shot"] != [144, 144] or not checks["full_pcm"]:
            raise ValueError(f"{row['id']} 的前后镜头或声音未通过一致性核验。")

    size = (464, 261)
    margin, gap, y0, row_pitch = 32, 16, 202, 321
    width = margin * 2 + size[0] * 3 + gap * 2
    height = y0 + row_pitch * 3 + 64
    board = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(board)
    label(draw, (margin, 26), "同一条广告，只改中间车镜", 52, bold=True)
    label(draw, (margin, 92), "母版三段均由真实 H3 生成。变体由真实 H3 改写车镜，Hypit 封装成片。", 27, color=MUTED)

    paths = [root / manifest["master"], *(root / row["file"] for row in examples)]
    jobs = []
    for col, (seconds, caption) in enumerate(TIMES):
        x = margin + col * (size[0] + gap)
        fill = AMBER if col == 1 else BLUE
        draw.rounded_rectangle((x, 141, x + size[0], 186), radius=8, fill=fill)
        label(draw, (x + size[0] / 2, 150), f"{seconds:g} 秒　{caption}", 29, bold=True, anchor="mt")
        for row_index, path in enumerate(paths):
            y = y0 + row_index * row_pitch + 49
            jobs.append((x, y, pool.submit(extract, path, seconds, size)))

    rows = [("原 H3 母版", "银灰轿跑 ／ 海滨护栏")]
    for row in examples:
        rows.append((f"变体 {row['index']:03d}　{row['vehicle']}", f"{row['paint']} ／ {row['environment']}"))
    for i, (caption, detail) in enumerate(rows):
        y = y0 + i * row_pitch
        draw.line((margin, y + 41, width - margin, y + 41), fill="#cbdce7", width=2)
        label(draw, (margin, y + 5), caption, 29, bold=True)
        label(draw, (width - margin, y + 8), detail, 25, color=MUTED, anchor="rt")
    for x, y, result in jobs:
        board.paste(result.result(), (x, y))
    label(draw, (margin, height - 51), "前后两段共 288 帧逐帧一致　　｜　　18 秒音轨逐采样一致", 27, bold=True)
    return board


def catalog(root, manifest, pool):
    variants = manifest["variants"]
    body = {row["vehicle_id"]: row["vehicle"] for row in variants}
    paints = {row["paint_id"]: row["paint"] for row in variants}
    scenes = {row["environment_id"]: row["environment"] for row in variants}
    by_combo = {(row["vehicle_id"], row["paint_id"], row["environment_id"]): row for row in variants}
    if (manifest["count"], manifest["total_files"], len(variants)) != (50, 51, 50):
        raise ValueError("图录需要读取完整母版和 50 条变体。")
    if (len(body), len(paints), set(scenes), len(by_combo)) != (5, 5, {"rail", "stone"}, 50):
        raise ValueError("图录需要 5 种车身 × 5 种车漆 × 2 种环境的独立组合。")
    count = Counter(row["checks"]["visual_status"] for row in variants)
    if count.keys() - MARKS.keys():
        raise ValueError(f"无法识别的样帧审核状态：{count.keys() - MARKS.keys()}")

    tile_size = (272, 153)
    x0, y0, gap, pair_gap = 169, 202, 7, 23
    pair_width = tile_size[0] * 2 + gap
    row_pitch = tile_size[1] + 48
    width = x0 + 5 * pair_width + 4 * pair_gap + 29
    height = y0 + 5 * row_pitch + 41
    board = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(board)
    label(draw, (30, 25), "50 条真实 H3 变体图录", 53, bold=True)
    label(draw, (30, 89), f"从 Hypit 正式成片取整片第 {TIME_CAR:g} 秒。横向比车漆，每对图对照护栏和石墙。", 26, color=MUTED)
    for i, (status, (caption, fill, ink)) in enumerate(MARKS.items()):
        x = width - 30 - (len(MARKS) - i) * 188
        draw.rounded_rectangle((x, 83, x + 174, 118), radius=8, fill=fill)
        label(draw, (x + 87, 90), f"{caption} {count[status]}", 22, bold=True, color=ink, anchor="mt")
    for i, paint in enumerate(paints.values()):
        pair_x = x0 + i * (pair_width + pair_gap)
        label(draw, (pair_x + pair_width / 2, 134), paint, 30, bold=True, anchor="mt")
        for j, scene in enumerate(("rail", "stone")):
            x = pair_x + j * (tile_size[0] + gap)
            draw.rounded_rectangle((x, 170, x + tile_size[0], 195), radius=6, fill=(AMBER, BLUE)[j])
            label(draw, (x + tile_size[0] / 2, 173), scenes[scene], 19, bold=True, anchor="mt")

    jobs = []
    for i, (body_id, body_label) in enumerate(body.items()):
        y = y0 + i * row_pitch
        draw.rounded_rectangle((30, y, x0 - 12, y + row_pitch - 11), radius=7, fill=WHITE)
        label(draw, ((30 + x0 - 12) / 2, y + row_pitch / 2), body_label, 25, bold=True, anchor="mm")
        for j, paint_id in enumerate(paints):
            for k, scene_id in enumerate(("rail", "stone")):
                x = x0 + j * (pair_width + pair_gap) + k * (tile_size[0] + gap)
                row = by_combo[body_id, paint_id, scene_id]
                jobs.append((x, y, row, pool.submit(extract, root / row["file"], TIME_CAR, tile_size)))

    for x, y, row, result in jobs:
        board.paste(result.result(), (x, y))
        y += tile_size[1]
        draw.rectangle((x, y, x + tile_size[0] - 1, y + 36), fill=WHITE)
        label(draw, (x + 9, y + 8), f"{row['index']:03d}", 22, bold=True)
        caption, fill, ink = MARKS[row["checks"]["visual_status"]]
        draw.rounded_rectangle((x + 143, y + 5, x + tile_size[0] - 7, y + 31), radius=6, fill=fill)
        label(draw, (x + 204, y + 9), caption, 18, bold=True, color=ink, anchor="mt")
    label(draw, (30, height - 35), "审核状态来自车镜三时点抽查，整片第 6.5、8.75、11.5 秒。内容与商业交付仍需复核。", 23, color=MUTED)
    return board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final_folder", type=Path)
    parser.add_argument("evidence_folder", type=Path)
    parser.add_argument("--only", choices=("catalog", "timeline"), help="绘制其中一张图")
    args = parser.parse_args()
    manifest = json.loads((args.final_folder / "manifest.json").read_text(encoding="utf-8"))
    args.evidence_folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, draw in {"timeline": timeline, "catalog": catalog}.items():
            if args.only is not None and args.only != name:
                continue
            board = draw(args.final_folder, manifest, pool)
            output = args.evidence_folder / f"{name}.jpg"
            board.save(output, quality=94, optimize=True, subsampling=0)
            print(f"{output} {board.width}×{board.height}")


if __name__ == "__main__":
    main()
