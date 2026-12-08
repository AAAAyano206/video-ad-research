"""Plot the controlled badge light traces with fixed same-clock frame crops."""
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FONT = ROOT / "research/report-fonts"
PALETTE = {"source": "#233746", "zero": "#007462", "minus-12": "#A44A16", "plus-12": "#405CAF"}
LABELS = {"source": "源机盖光照", "zero": "同秒写入", "minus-12": "滞后 12 帧", "plus-12": "提前 12 帧"}


def font(size, bold=False):
    return ImageFont.truetype(FONT / f"NotoSansSC-{'Bold' if bold else 'Regular'}.ttf", size)


def get_frame(path, source_frame):
    data = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", f"{source_frame / 24:.8f}",
        "-i", str(path), "-frames:v", "1", "-an", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ], timeout=15)
    image = Image.frombytes("RGB", (576, 384), data)
    return image.crop((176, 96, 400, 304)).resize((200, 186), Image.Resampling.LANCZOS)


def main():
    data = json.loads((HERE / "badge-clock-results.json").read_text())
    variants = data["negative_controls"]
    plot = Image.new("RGB", (1630, 1000), "#F5F7F7")
    pen = ImageDraw.Draw(plot)
    pen.text((52,32), "车标反光的时间对齐检验", font=font(48, True), fill="#202B32")
    pen.text((54,104), "车标几何、原 H3 解码差分与原声固定，只移动注册供体光照时间。三个版本均由 Hypit 实际导出。",
             font=font(25), fill="#3B4B55")
    pen.rounded_rectangle((48,156,1582,498), radius=15, fill="white", outline="#D2DDE0", width=2)
    left, top, right, bottom = 143, 230, 1518, 440
    xx = np.arange(12, 132)
    xplot = lambda fr: left + (fr - 12) / 119 * (right - left)
    yplot = lambda value: top + (3 - value) / 6 * (bottom - top)
    for tick in (-3,-2,-1,0,1,2,3):
        yy = int(yplot(tick))
        pen.line((left, yy, right, yy), fill="#ECF0F2" if tick else "#C7D1D6", width=2)
        pen.text((91,yy-15), f"{tick:+d}" if tick else "0", font=font(17), fill="#536773")
    for tick in range(12,132,24):
        xp = int(xplot(tick))
        pen.line((xp,top,xp,bottom),fill="#ECF0F2",width=1)
        pen.text((xp-13,bottom+6),f"{tick/24:.1f}",font=font(17),fill="#536773")
    pen.text((68,170), "标准化亮度", font=font(18), fill="#3B4B55")
    pen.text((1402,456), "镜头时间 / 秒", font=font(18), fill="#3B4B55")
    raw_traces = {"source": data["raw_source_hood_p82_luma_per_frame"],
                  **{key: variants[key]["decoded_badge_p83_luma_per_frame"]
                     for key in ("minus-12", "plus-12", "zero")}}
    for i,key in enumerate(("source", "zero", "minus-12", "plus-12")):
        x = 360+i*295
        pen.line((x,191,x+31,191), fill=PALETTE[key], width=6)
        title = LABELS[key]
        if key != "source":
            title += f"  r={variants[key]['source_vs_treatment_p83_pearson_r']:.3f}"
        pen.text((x+44,177), title, font=font(21), fill=PALETTE[key])
    for key, vals in raw_traces.items():
        arr = np.asarray(vals)[xx]
        normalized = (arr - arr.mean()) / arr.std()
        points = [(xplot(fr), yplot(np.clip(v,-3,3))) for fr,v in zip(xx,normalized,strict=True)]
        pen.line(points, fill=PALETTE[key], width=5 if key in ("source","zero") else 3, joint="curve")
    files = {key: HERE / "evidence" / f"{key}.mp4" for key in variants}
    group_centers = (408, 1222)
    for center, frame in zip(group_centers, (48, 96), strict=True):
        gx = center - 320
        pen.text((gx,520), f"{frame/24:.2f} 秒 · 第 {frame} 帧", font=font(25, True), fill="#202B32")
        for i, key in enumerate(("minus-12", "zero", "plus-12")):
            x = gx + i * 216
            pen.text((x,566), LABELS[key], font=font(20,True), fill=PALETTE[key])
            plot.paste(get_frame(files[key], frame), (x,603))
        pen.line((gx,805,gx+633,805), fill="#C7D1D6", width=2)
    pen.text((54,833), "三条成片均为 144 帧且解码 PCM 一致。图中 Pearson r 在中间 120 帧上计算，排除两端截断。",
             font=font(25), fill="#202B32")
    pen.text((54,884), "保护区逐帧 RGB 平均绝对误差的 P95 约为 0.525 / 255，覆盖本例的同车型、同视角镜头。",
             font=font(25), fill="#202B32")
    pen.text((54,941), "原摄影署名与授权信息见车标实验说明。偏移臂保留同帧的空间分布和 VAE 残差。",
             font=font(21), fill="#536773")
    plot.save(HERE/"badge-clock-figure.png", optimize=True)


if __name__ == "__main__":
    main()
