#!/usr/bin/env python3
"""Create evidence boards by extracting frames from the final 50-video delivery."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


PAPER = "#f2f5f7"
INK = "#162b3b"
MUTED = "#485e70"
STREET = "#d9e6f1"
COAST = "#d5ece5"
LIGHT = "#ffffff"
DIVIDER = "#d3dfe6"
CATALOG_SECOND = 12.5
TIMELINE_STOPS = ((0.5, "车头入镜"), (10, "转到车侧"), (14.5, "车尾收尾"))
TIMELINE_VARIANTS = ("variant-005", "variant-024")


@lru_cache(maxsize=2)
def font_source(bold):
    hiragino = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if hiragino.is_file():
        return str(hiragino), 2 if bold else 0
    if shutil.which("fc-match"):
        style = "Bold" if bold else "Regular"
        match = subprocess.check_output([
            "fc-match", "-f", "%{file}\n%{index}\n%{lang}\n",
            f"Noto Sans CJK SC:style={style}:lang=zh-cn",
        ], text=True).splitlines()
        if len(match) == 3 and match[0] and "zh-cn" in match[2].split("|"):
            return match[0], int(match[1] or 0)
    raise RuntimeError("绘制中文图证需要简体中文字体，请安装 Noto Sans CJK SC。")


@lru_cache(maxsize=None)
def font(size, bold=False):
    filename, index = font_source(bold)
    return ImageFont.truetype(filename, size, index=index)


def text(draw, x, y, label, size, *, bold=False, color=INK, anchor="lt"):
    draw.text((x, y), label, fill=color, font=font(size, bold), anchor=anchor)


def frame(path, seconds, size):
    data = subprocess.check_output([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1",
        "-ss", str(seconds), "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
        "-filter_threads", "1", "-vf",
        f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease:flags=lanczos",
        "-c:v", "png", "-threads", "1", "-f", "image2pipe", "-",
    ], timeout=30)
    if not data:
        raise ValueError(f"{path.name} 没有 {seconds:g} 秒的画面。")
    with Image.open(BytesIO(data)) as image:
        return ImageOps.pad(image.convert("RGB"), size, color=INK)


def variant_number(row):
    return row["id"].removeprefix("variant-")


def catalog_layout(variants):
    vehicles = {row["vehicle_id"]: row["vehicle"] for row in variants}
    paints = {row["paint_id"]: row["paint"] for row in variants}
    environments = {row["environment_id"]: row["environment"] for row in variants}
    rows = {(row["vehicle_id"], row["paint_id"], row["environment_id"]): row for row in variants}
    if (len(vehicles), len(paints), len(environments), len(rows)) != (5, 5, 2, 50):
        raise ValueError("成片清单必须包含 5 种车身 × 5 种车漆 × 2 种环境的 50 个独立组合。")
    # Street is first in each pair, independent of the display labels.
    environments = dict(sorted(environments.items(), key=lambda item: item[0] == "coast"))
    return vehicles, paints, environments, rows


def catalog(root, variants, pool):
    vehicles, paints, environments, rows = catalog_layout(variants)
    tile_size = (272, 153)
    x0, y0, pair_gap, tile_gap, row_gap = 179, 201, 24, 7, 10
    pair_width = tile_size[0] * 2 + tile_gap
    card_height = tile_size[1] + 38
    width = x0 + 5 * pair_width + 4 * pair_gap + 32
    height = y0 + 5 * card_height + 4 * row_gap + 32
    board = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(board)
    text(draw, 32, 28, "50 条派生成片图录", 54, bold=True)
    text(draw, 32, 93, f"每张均为对应成片第 {CATALOG_SECOND:g} 秒。每种车身与车漆都在两个场景中各出一条。", 26, color=MUTED)

    for paint_index, paint in enumerate(paints.values()):
        pair_x = x0 + paint_index * (pair_width + pair_gap)
        text(draw, pair_x + pair_width / 2, 137, paint, 28, bold=True, anchor="mt")
        for environment_index, environment in enumerate(environments.values()):
            x = pair_x + environment_index * (tile_size[0] + tile_gap)
            fill = (STREET, COAST)[environment_index]
            draw.rounded_rectangle((x, 171, x + tile_size[0] - 1, 194), radius=7, fill=fill)
            text(draw, x + tile_size[0] / 2, 175, environment, 18, bold=True, anchor="mt")

    tiles = []
    for vehicle_index, (vehicle_id, vehicle) in enumerate(vehicles.items()):
        y = y0 + vehicle_index * (card_height + row_gap)
        draw.rounded_rectangle((32, y, x0 - 12, y + card_height - 1), radius=10, fill=LIGHT)
        text(draw, (32 + x0 - 12) / 2, y + card_height / 2, vehicle, 25, bold=True, anchor="mm")
        for paint_index, paint_id in enumerate(paints):
            for environment_index, environment_id in enumerate(environments):
                row = rows[vehicle_id, paint_id, environment_id]
                x = x0 + paint_index * (pair_width + pair_gap) + environment_index * (tile_size[0] + tile_gap)
                result = pool.submit(frame, root / row["file"], CATALOG_SECOND, tile_size)
                tiles.append((x, y, row, result))

    for x, y, row, result in tiles:
        board.paste(result.result(), (x, y))
        draw.rectangle((x, y + tile_size[1], x + tile_size[0] - 1, y + card_height - 1), fill=LIGHT)
        label = f"{variant_number(row)}   {row['vehicle']} · {row['paint']}"
        text(draw, x + 11, y + tile_size[1] + 8, label, 20, color=MUTED)
    return board


def timeline(root, master_path, variants, pool):
    by_id = {row["id"]: row for row in variants}
    sample_rows = [by_id[variant_id] for variant_id in TIMELINE_VARIANTS]
    sources = [(master_path, "原 H3 母版", "")]
    for row in sample_rows:
        title = f"变体 {variant_number(row)}　{row['vehicle']}"
        detail = f"{row['paint']} ／ {row['environment']}"
        sources.append((root / row["file"], title, detail))

    tile_size = (464, 261)
    margin, gap, y0, row_height = 32, 16, 192, 322
    width = 2 * margin + 3 * tile_size[0] + 2 * gap
    height = y0 + 3 * row_height + 16
    board = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(board)
    text(draw, margin, 28, "母版与派生视频的同一时间点", 50, bold=True)
    text(draw, margin, 94, "横向看镜头从车头移到车尾，纵向比同一时刻的车型、车漆与场景。", 28, color=MUTED)
    draw.line((margin, 139, width - margin, 139), fill=DIVIDER, width=2)

    jobs = []
    for column, (seconds, action) in enumerate(TIMELINE_STOPS):
        x = margin + column * (tile_size[0] + gap)
        text(draw, x + tile_size[0] / 2, 154, f"{seconds:g} 秒　{action}", 32, bold=True, anchor="mt")
        for row, (path, _, _) in enumerate(sources):
            y = y0 + row * row_height + 48
            jobs.append((x, y, pool.submit(frame, path, seconds, tile_size)))

    for row, (_, title, detail) in enumerate(sources):
        y = y0 + row * row_height
        color = (INK, STREET, COAST)[row]
        draw.rounded_rectangle((margin, y, width - margin, y + 41), radius=8, fill=color)
        text(draw, margin + 15, y + 7, title, 28, bold=True, color=LIGHT if row == 0 else INK)
        if detail:
            text(draw, width - margin - 15, y + 8, detail, 25, color=MUTED, anchor="rt")

    for x, y, result in jobs:
        board.paste(result.result(), (x, y))
    return board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final_folder", type=Path)
    parser.add_argument("evidence_folder", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.final_folder / "manifest.json").read_text(encoding="utf-8"))
    variants = manifest["variants"]
    if (manifest["count"], manifest["total_files"], len(variants)) != (50, 51, 50):
        raise ValueError("成片清单需要列出一条母版和全部 50 条变体。")
    if len({row["id"] for row in variants}) != 50:
        raise ValueError("成片清单中的变体编号重复。")
    master_path = args.final_folder / manifest["master"]
    paths = [master_path, *(args.final_folder / row["file"] for row in variants)]
    if len(set(paths)) != 51:
        raise ValueError("成片清单中的视频路径重复。")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        boards = {
            "catalog.jpg": catalog(args.final_folder, variants, pool),
            "timeline.jpg": timeline(args.final_folder, master_path, variants, pool),
        }
    args.evidence_folder.mkdir(parents=True, exist_ok=True)
    for name, board in boards.items():
        board.save(args.evidence_folder / name, quality=94, subsampling=0, optimize=True)
        print(f"{args.evidence_folder / name} {board.width}×{board.height}")


if __name__ == "__main__":
    main()
