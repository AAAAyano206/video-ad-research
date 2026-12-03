"""Extract three same-frame rows for the delivered quality edits."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".runtime/quality-round/body-paint"
EVIDENCE = ROOT / "research/quality-round/body-paint"
PAINT_BASE = ROOT / ".runtime/paint-grid-format/mixed/delivery"
WAGON_BASE = ROOT / ".runtime/remaining-delivery/station-model/wagon-donor/actual-residual-flare-final/delivery"


def read(path, frame):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf",
            f"select=eq(n\\,{frame})", "-frames:v", "1", "-threads", "1", "-c:v", "png", "-f", "image2pipe", "-"]
    data = subprocess.check_output(args, timeout=25)
    return Image.open(BytesIO(data)).convert("RGB")


def board(name, title, sources, frames, boxes):
    columns = len(sources)
    cell_w, cell_h = 480, 280
    paper = Image.new("RGB",(columns*cell_w+34, 95+len(frames)*cell_h),"#101d25")
    draw = ImageDraw.Draw(paper)
    large = ImageFont.truetype(FONT,30)
    regular = ImageFont.truetype(FONT,22)
    draw.text((18,10),title,font=large,fill="#eff8fc")
    for col, (label, _) in enumerate(sources):
        draw.text((18 + col*cell_w,58),label,font=regular,fill="#9fd1f2")
    for row, (index, box) in enumerate(zip(frames, boxes, strict=True)):
        top = 100 + row*cell_h
        for col, (_, path) in enumerate(sources):
            pic = read(path,index).crop(box)
            pic.thumbnail((cell_w-22,cell_h-38),Image.Resampling.LANCZOS)
            x = 18+col*cell_w + (cell_w-22-pic.width)//2
            y = top + (cell_h-26-pic.height)//2
            paper.paste(pic,(x,y))
        draw.text((18,top+cell_h-34),f"{index/24:.3f} 秒",font=regular,fill="#cde3ef")
    paper.save(EVIDENCE / name,quality=94,subsampling=0)


def body(candidate):
    new = WORK / candidate / "delivery"
    sources = [("原 H3 母版",WAGON_BASE / "master.mp4"),("已有旅行车",WAGON_BASE / "replacement.mp4"),
               ("车顶后树纹修正",new / "replacement.mp4")]
    board("wagon-comparison.jpg", "同一条宽侧视母版  ·  树线与车顶间背景", sources,
          (20,70,134), [(0,14,576,366)] * 3)
    board("wagon-backdrop-crops.jpg", "局部放大  ·  晚段树冠与旅行车车顶仍在原机位", sources,
          (125,134,143), [(74,30,546,242)] * 3)


def paint(candidate):
    new = WORK / candidate / "delivery/variants"
    key = "variant-075.mp4"
    baseline = PAINT_BASE / "variants" / key
    sources = [("同机位银车母版", PAINT_BASE / "master.mp4"),("既有海松青",baseline),
               ("新全段候选",new / key)]
    board("paint-075-early.jpg","同机位海松青 075  ·  最早闪色区域",sources,
          (9,12,15),[(72,140,411,315),(72,140,411,315),(72,140,411,315)])
    board("paint-075-late.jpg","同机位海松青 075  ·  门板、机盖与轮毂",sources,
          (56,96,134),[(45,117,561,340)]*3)
    archived = ROOT / ".runtime/paint-grid-format/mixed"
    donor = archived / "decoded/variant-071.mp4"
    rgb = WORK / candidate / "decoded" / key
    board("paint-075-lineage.jpg", "海松青 075  ·  已有潜空间素材、局部修复与 Hypit 出片", [
          ("同漆中性光 H3 解码 071", donor), ("本单原 H3 解码 075", archived / "decoded" / key),
          ("修复后逐像素 RGB 中间帧", rgb), ("新 Hypit MP4 解码", new / key),
          ], (12,56,134), [(45,117,561,340)] * 3)


def paint_tail():
    before = PAINT_BASE / "variants"
    rows = (
        ("010 宝石红  ·  门板明暗跨度", 12, "paint-panel-rescue-v2-crf2"),
        ("082 橙漆暖光  ·  机盖反光经过的漆面", 84, "paint-panel-rescue-v1"),
        ("083 橙漆冷光  ·  机盖反光经过的漆面", 93, "paint-panel3-crf1"),
    )
    font = ImageFont.truetype(FONT, 24)
    large = ImageFont.truetype(FONT, 31)
    paper = Image.new("RGB", (1126, 1000), "#101d25")
    draw = ImageDraw.Draw(paper)
    draw.text((18,12), "最后三项车漆反光返工  ·  真实成片同刻对照", font=large, fill="#eff8fc")
    draw.text((18,57), "修前 Hypit", font=font, fill="#9fd1f2")
    draw.text((570,57), "修后 Hypit", font=font, fill="#9fd1f2")
    for number, (label, index, arm) in enumerate(rows):
        key = f"variant-{label[:3]}.mp4"
        after = WORK / arm / "delivery/variants" / key
        top = 91 + number*298
        for i, path in enumerate((before/key, after)):
            actual = read(path,index).crop((23,104,552,349))
            paper.paste(actual, (18 + i*552, top))
        draw.text((18, top + 254), f"{label}  ·  {index/24:.3f} 秒", font=font, fill="#cde3ef")
    paper.save(EVIDENCE / "paint-tail-reflection.jpg",quality=94,subsampling=0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("type",choices=("body","paint","paint-tail"))
    parser.add_argument("--paint-candidate",default="paint-delta3-crf1")
    parser.add_argument("--body-candidate",default="wagon-selective-detail4")
    args=parser.parse_args()
    if args.type == "body":
        body(args.body_candidate)
    elif args.type == "paint":
        paint(args.paint_candidate)
    else:
        paint_tail()
