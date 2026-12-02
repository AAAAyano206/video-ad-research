#!/usr/bin/env python3
"""Build the 15-second review master and its annotated frame sheets."""
import argparse
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

LABELS = ("真车实拍", "当前渲染", "原 H3")
COLORS = ("#9ae1cc", "#f3cd8f", "#bacbff")
BACKGROUND = "#111c1b"
WHITE = "#f7f3e8"
MUTED = "#bac8c3"
WIDTH = 1920
MAC_FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def text(draw, x, y, content, size, color=WHITE):
    draw.text((x, y), content, font=ImageFont.truetype(font, size), fill=color)


def band(path, height, draw_band):
    panel = Image.new("RGB", (WIDTH, height), BACKGROUND)
    draw_band(ImageDraw.Draw(panel))
    panel.save(path)


def header(draw):
    subtitles = ("Ferrari 458 Italia · 苏黎世街拍", "近似跟拍 · 街景光照与玻璃重建", "ModelArts · 一次参考视频生成")
    for index, (label, color, sub) in enumerate(zip(LABELS, COLORS, subtitles)):
        x = 640 * index + 26
        text(draw, x, 14, label, 34, color)
        text(draw, x, 59, sub, 20, MUTED)


def footer(draw):
    text(draw, 26, 16, "观察顺序　车漆反光 → 玻璃及座舱 → 轮胎与地面阴影", 27)
    text(draw, 26, 54, "07.5 秒　实拍还在转向，原 H3 已提前露出车尾。　12.5 秒　看阳光落到实拍车头和遮阴线。", 24, MUTED)
    text(draw, 26, 89, "实拍素材：Jarod Barton / Pexels #16976173　·　实拍节奏放慢，三路同秒对照　·　原 H3 384 × 256", 18, MUTED)


def run(*args, capture=False):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE if capture else None).stdout


def probe(path, *, silent=False):
    result = json.loads(run(
        "ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path), capture=True,
    ))
    stream, = [item for item in result["streams"] if item["codec_type"] == "video"]
    assert stream["avg_frame_rate"] == "24/1", (path, result)
    if silent:
        assert result["streams"] == [stream], (path, result)
    assert int(stream["nb_read_frames"]) == 360 and float(stream["duration"]) == 15.0, (path, result)
    return stream


def frame(path, seconds):
    png = run(
        "ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(path),
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-", capture=True,
    )
    return Image.open(io.BytesIO(png)).convert("RGB").resize((960, 640), Image.Resampling.LANCZOS)


def overview(paths, out):
    canvas = Image.new("RGB", (1500, 843), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        text(draw, 500 * index + 18, 14, label, 28, color)
    for index, (second, note) in enumerate((
        (7.5, "07.5 s　实拍与当前渲染都还能看见车头。原 H3 已转到车尾。"),
        (14.5, "14.5 s　实拍被摩托车部分挡住，当前渲染仍在跟拍，原 H3 的车已离开画面。"),
    )):
        y = 58 + index * 386
        text(draw, 18, y + 6, note, 23, MUTED)
        for lane, path in enumerate(paths):
            panel = frame(path, second).resize((492, 328), Image.Resampling.LANCZOS)
            canvas.paste(panel, (lane * 500 + 4, y + 40))
    canvas.save(out, quality=94, subsampling=0)


def details(paths, out):
    canvas = Image.new("RGB", (1500, 837), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    for index, (label, color) in enumerate(zip(LABELS[:2], COLORS)):
        text(draw, 750 * index + 18, 14, label, 28, color)
    rows = (
        (10.0, "10.0 s　看侧窗透光、车厢和门板的反光形状。", ((72, 260, 722, 544), (82, 240, 732, 524))),
        (12.5, "12.5 s　看前轮、路面亮暗边界，以及阳光何时落到车头。", ((100, 253, 750, 537), (102, 248, 752, 532))),
    )
    for index, (second, note, windows) in enumerate(rows):
        y = 62 + index * 380
        text(draw, 18, y + 3, note, 23, MUTED)
        for lane, (path, window) in enumerate(zip(paths, windows)):
            panel = frame(path, second).crop(window).resize((738, 322), Image.Resampling.LANCZOS)
            canvas.paste(panel, (lane * 750 + 6, y + 38))
    canvas.save(out, quality=94, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("render", type=Path)
    cli.add_argument("h3", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--font", default=str(MAC_FONT), help="Path to a font covering Simplified Chinese")
    args = cli.parse_args()
    font = args.font
    inputs = (args.reference, args.render, args.h3)
    args.destination.mkdir(parents=True, exist_ok=True)
    output = args.destination / "comparison.mp4"
    for path in inputs:
        probe(path)
    with TemporaryDirectory() as temp:
        top, bottom = Path(temp) / "head.png", Path(temp) / "foot.png"
        band(top, 96, header)
        band(bottom, 116, footer)
        graph = ";".join(
            f"[{i}:v]scale=640:426:flags=lanczos,setsar=1[lane{i}]" for i in range(3)
        )
        graph += ";[lane0][lane1][lane2]hstack=inputs=3[body];[3:v][body][4:v]vstack=inputs=3[out]"
        run(
            "ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "2",
            "-i", str(inputs[0]), "-i", str(inputs[1]), "-i", str(inputs[2]),
            "-loop", "1", "-framerate", "24", "-i", str(top),
            "-loop", "1", "-framerate", "24", "-i", str(bottom),
            "-filter_complex", graph, "-map", "[out]", "-frames:v", "360", "-an",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-metadata",
            "comment=Comparative study. Footage by Jarod Barton / Pexels 16976173.",
            str(output),
        )
    print(json.dumps(probe(output, silent=True), ensure_ascii=False))
    overview(inputs, args.destination / "comparison.jpg")
    details(inputs, args.destination / "detail.jpg")
