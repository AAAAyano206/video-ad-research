"""Compare actual dissolve frames and the intervals affected by reuse."""

import argparse
import json
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def take(path, frame):
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=eq(n\\,{frame})",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-c:v",
        "png",
        "pipe:1",
    ]
    return Image.open(BytesIO(subprocess.check_output(args))).convert("RGB")


def figure(args):
    q = json.loads(args.score.read_text())
    data = Image.new("RGB", (1460, 754), "white")
    d = ImageDraw.Draw(data)
    f = ImageFont.truetype(FONT, 28, index=1)
    sm = ImageFont.truetype(FONT, 23, index=1)
    for i, j in enumerate((263, 270, 276, 287)):
        x = 140 + i * 327
        d.text(
            (x, 8),
            f"第 {j} 帧　"
            + ("叠化前" if i == 0 else "叠化中" if i < 3 else "叠化末帧"),
            font=f,
            fill="#193b42",
        )
        for k, video in enumerate((args.red, args.blue)):
            data.paste(
                take(video, j).resize((320, 180), Image.Resampling.LANCZOS),
                (x, 54 + 185 * k),
            )
    for i, title in enumerate(("红车收尾", "蓝车收尾")):
        d.text((12, 125 + i * 185), title, font=sm, fill="#225960")
    headings = (
        ("browser", "浏览器画面：红与蓝两版"),
        ("continuous", "连续编码：红与蓝两版"),
        ("overlap_aware_vs_full", "从叠化起重编，对比全量蓝版"),
        ("late_reuse_vs_full", "等叠化结束才重编，对比全量蓝版"),
    )
    x0 = 481
    for i, (key, label) in enumerate(headings):
        y = 478 + i * 50
        d.text((12, y - 7), label.replace("：", "，"), font=sm, fill="#223c45")
        differences = set(q[key]["changed_indices"])
        for j in range(408):
            x = x0 + 2 * j
            d.rectangle(
                (x, y, x + 1, y + 23), fill="#d97939" if j in differences else "#087C75"
            )
        d.text((1310, y - 5), f"{len(differences)} 帧变化", font=sm, fill="#223c45")
    for j, label in ((0, "0"), (144, "144"), (264, "264"), (288, "288"), (408, "408")):
        x = x0 + 2 * j
        for y in (475, 525, 575, 625):
            d.line((x, y, x, y + 29), fill="#354e55", width=1)
        d.text((x, 661), label, font=sm, fill="#445b62", anchor="mt")
    d.rectangle((22, 703, 45, 725), fill="#087c75")
    d.text((57, 696), "解码或合成前像素相同", font=sm, fill="#223c45")
    d.rectangle((405, 703, 428, 725), fill="#d97939")
    d.text((440, 696), "至少一个像素不同", font=sm, fill="#223c45")
    d.text((828, 696), "每一列代表同一时刻的一帧", font=sm, fill="#304d56")
    data.save(args.out, quality=93, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("red", "blue", "score", "out"):
        p.add_argument("--" + s, type=Path, required=True)
    figure(p.parse_args())
