"""Create the report plate from real output frames."""
from pathlib import Path
import io
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps
from run import HERE, MASTER, font_default

OUT = HERE / "exports"
font_path = font_default()
def font(size):
    return ImageFont.truetype(font_path, size)

def frame(path, sec):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(sec), "-i", path,
                          "-frames:v", "1", "-c:v", "png", "-threads", "1", "-f", "image2pipe", "-"],
                         check=True, capture_output=True).stdout
    return Image.open(io.BytesIO(out)).convert("RGB")

def text(d, xy, s, size, color=(24, 46, 49)):
    d.text(xy, s, font=font(size), fill=color)

def main():
    paper = Image.new("RGB", (1512, 1130), "#f7f8f4")
    d = ImageDraw.Draw(paper)
    text(d, (36, 24), "同一条模板如何变成不同投放版本", 38)
    text(d, (36, 87), "每格取自实际导出的 MP4，依次为开场、河景与收尾。", 24, "#455c61")
    x0, cw, ch, gap = 252, 390, 220, 22
    for col, title in enumerate(("开场镜头与主题", "河景与城市", "收尾与行动引导")):
        text(d, (x0+(cw+gap)*col, 147), title, 24)
    rows = [
        (MASTER, "母版", "横屏，18 秒", [2,8,14]),
        (OUT/"wide-15-orchard-t2-c3-a2.mp4", "变体 A", "横屏，15 秒", [2,7,12]),
        (OUT/"vertical-18-slope-t4-c1-a1.mp4", "变体 B", "竖屏，18 秒", [2,8,14]),
    ]
    for idx,(path, name, spec, secs) in enumerate(rows):
        y = [200,465,735][idx]
        text(d, (36,y+18), name, 30)
        text(d, (36,y+76), spec, 22)
        for col, sec in enumerate(secs):
            x = x0 + col*(cw+gap)
            box_h = ch if idx < 2 else 342
            bg = Image.new("RGB",(cw,box_h), "#e7ede8")
            pic = ImageOps.contain(frame(path,sec),(cw,box_h))
            bg.paste(pic, ((cw-pic.width)//2, (box_h-pic.height)//2))
            paper.paste(bg,(x,y))
            text(d, (x,y+box_h+4),f"{sec} 秒",17,"#476064")
    paper.save(HERE/"comparison.jpg", quality=92)

if __name__ == "__main__":
    main()
