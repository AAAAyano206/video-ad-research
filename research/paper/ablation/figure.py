"""Draw the paper's same-frame ablation from its actual matched Hypit exports."""

import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from run import DEFAULT_WORK, GRID, load

ARMS = {
    "rgb": "RGB 直接改色",
    "no-compensation": "潜差，无补偿",
    "scalar": "等强度标量衰减",
    "rank-three": "潜差，秩三补偿",
    "rank-three-no-flow": "秩三，关闭回写平滑",
}


def frame(path, index, box):
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", f"{index/24:.9f}", "-i", str(path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], timeout=20)
    return Image.frombytes("RGB", (576, 384), data).crop(box)


def draw(work, output, font_file):
    def font(size):
        return ImageFont.truetype(font_file, size)

    def center(drawer, midpoint, y, value, size, color):
        drawer.text((midpoint, y), value, fill=color, font=font(size), anchor="mt")

    report = json.loads((work / "summary.json").read_text())
    run = json.loads((work / "hypit/matched-arms.json").read_text())["run"]
    import sys
    sys.path[:0] = [str(GRID), str(GRID.parent / "fresh100")]
    quality = load("plot_grid_quality", GRID / "quality.py")
    protocol = quality.retake.read(quality.retake.PROTOCOL)
    tracks = quality.retake.frame_boxes(protocol)["door"]

    canvas = Image.new("RGB", (1700, 655), "white")
    painter = ImageDraw.Draw(canvas)
    painter.text((35, 18), "同母版、同编码的两个换漆订单", fill="#142833", font=font(38))
    painter.text((36, 69), "每列来自实际 Hypit 输出，576 × 384、24 帧/秒、CRF 8。白框标示门板探针。", fill="#3f5057", font=font(23))
    x, col, gap = 37, 310, 19
    for i, label in enumerate(ARMS.values()):
        center(painter, x+i*(col+gap)+col//2, 122, label, 25, "#142833")
    for row, (key, index, color) in enumerate((("variant-001",134,"宝石红 001"),("variant-075",12,"海松青 075"))):
        y = 177 + 222*row
        painter.text((39, y-27), f"{color}  ·  {index/24:.3f} 秒", fill="#314953", font=font(22))
        bounds = [int(round(c*576/protocol["width"])) for c in tracks[index]]
        x0,y0,x1,y1 = bounds
        crop_w = min(576,max(230,x1-x0+120))
        crop_h = crop_w//2
        left = max(0,min(576-crop_w,(x0+x1-crop_w)//2))
        top = max(0,min(384-crop_h,(y0+y1-crop_h)//2))
        size = (col, col//2)
        for i, arm in enumerate(ARMS):
            px = x+i*(col+gap)
            image = frame(work / "hypit" / run / f"{key}-{arm}.mp4", index,
                          (left,top,left+crop_w,top+crop_h)).resize(size, Image.Resampling.LANCZOS)
            canvas.paste(image,(px,y))
            sx,sy = col/crop_w, size[1]/crop_h
            painter.rectangle(((px+(x0-left)*sx,y+(y0-top)*sy),(px+(x1-left)*sx,y+(y1-top)*sy)),
                              outline="#f8fafc", width=2)
            value = report["measured_orders"][key][arm]["motion_color"]["door"]["peak"]
            center(painter,px+col//2,y+size[1]+12,f"整段门板峰值  {value:.3f}",20,"#314953")
    painter.text((36, 628),"峰值为运动对齐的方向性色差统计，单位为 8 位 RGB 数字级。", fill="#3f5057", font=font(17))
    canvas.save(output, quality=92, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", default="/System/Library/Fonts/Hiragino Sans GB.ttc")
    args = parser.parse_args()
    draw(args.work, args.out, args.font)
