#!/usr/bin/env python3
"""Assemble a silent three-way comparison and a single annotated figure."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1920, 1080
MARGIN, PANEL, GAP = 44, 600, 16
IMAGE_Y, IMAGE_H = 146, 400
DETAIL_Y = 576
BACKGROUND = "#111b1b"
CARD = "#1a2827"
LINE = "#344a45"
TEXT = "#f9f7ef"
MUTED = "#c3d4cd"
LABELS = ("真车实拍", "修前", "修后")
LANE_COLORS = ("#a4e5cb", "#e7c28b", "#bcccff")
ACCENTS = ("#aee7f7", "#f5db86")
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
REFERENCE = "Sports car driving in the streets of Zurich / Jarod Barton / Pexels #16976173"

# All coordinates refer to the 960×640 review frame. Crops use an identical
# aspect ratio so the review sheet compares shape rather than stretched views.
FOCUS = (
    {
        "seconds": 10.0,
        "frame_index": 240,
        "title": "看侧窗与门板",
        "legend": ("侧窗与座舱", "门板反光"),
        "crops": ((230, 226, 730, 466), (200, 226, 700, 466), (200, 226, 700, 466)),
        "marks": (((461, 294), (534, 351)), ((418, 286), (464, 346)), ((442, 274), (468, 351))),
    },
    {
        "seconds": 12.5,
        "frame_index": 300,
        "title": "看车头入光与轮胎接地",
        "legend": ("车头受光", "前轮接地和路面"),
        "crops": ((75, 275, 575, 515), (50, 275, 550, 515), (50, 275, 550, 515)),
        "marks": (((167, 326), (207, 443)), ((134, 347), (201, 473)), ((151, 325), (198, 443))),
    },
)


def run(*commands, capture=False):
    result = subprocess.run(commands, check=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout


def probe(path):
    streams = json.loads(run(
        "ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path), capture=True,
    ))["streams"]
    selected, = [stream for stream in streams if stream["codec_type"] == "video"]
    if selected["avg_frame_rate"] != "24/1" or int(selected["nb_read_frames"]) != 360 or abs(float(selected["duration"]) - 15) > .001:
        raise ValueError(f"需要 15 秒、24 fps、360 帧：{path}")
    return selected | {"audio_streams": sum(stream["codec_type"] == "audio" for stream in streams)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_frame(path, seconds):
    png = run(
        "ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(path),
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-", capture=True,
    )
    return Image.open(io.BytesIO(png)).convert("RGB").resize((960, 640), Image.Resampling.LANCZOS)


def position(lane):
    return MARGIN + lane * (PANEL + GAP)


def writer(draw, family):
    def text(x, y, content, size, color=TEXT):
        draw.text((x, y), content, font=ImageFont.truetype(family, size), fill=color)
    return text


def render_main(family):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    text = writer(draw, family)
    text(MARGIN, 22, "灰色 458 街景复现", 46)
    text(MARGIN, 79, "同一时间轴并排播放，下方为两个观察时点的局部定格。", 25, MUTED)
    for lane, (label, color) in enumerate(zip(LABELS, LANE_COLORS)):
        text(position(lane), 115, label, 25, color)
    text(MARGIN, 1025, "准备后的参考经裁切与慢放。三路各 15 秒 · 24 fps · 360 帧。实拍素材见页面署名与许可。", 23, MUTED)
    return canvas


def frame_marker(draw, text, point, badge, number, color):
    draw.line((*badge, *point), fill="#17201f", width=7)
    draw.line((*badge, *point), fill=color, width=3)
    draw.ellipse((point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5), outline=color, width=3)
    bx, by = badge
    draw.ellipse((bx - 17, by - 17, bx + 17, by + 17), fill="#142120", outline=color, width=2)
    text(bx - 6, by - 13, str(number), 24, color)


def detail_panel(family, focus, images):
    detail_height = 418
    canvas = Image.new("RGB", (WIDTH, detail_height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    text = writer(draw, family)
    draw.rounded_rectangle((26, 5, WIDTH - 27, detail_height - 12), radius=20, fill=CARD, outline=LINE, width=2)
    text(MARGIN + 4, 22, f"{focus['seconds']:g} 秒定格", 36)
    text(274, 27, focus["title"], 32)
    legend_x = (1103, 1391)
    for number, (label, x, color) in enumerate(zip(focus["legend"], legend_x, ACCENTS), 1):
        draw.ellipse((x, 29, x + 27, 56), fill=BACKGROUND, outline=color, width=2)
        text(x + 8, 31, str(number), 19, color)
        text(x + 40, 26, label, 28, color)
    for lane, (frame, crop, marks) in enumerate(zip(images, focus["crops"], focus["marks"])):
        x, y = position(lane), 101
        crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
        tile_height = round(PANEL * crop_height / crop_width)
        tile = frame.crop(crop).resize((PANEL, tile_height), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y))
        text(x + 2, 73, LABELS[lane], 23, LANE_COLORS[lane])
        box_left, box_top = crop[:2]
        scale = PANEL / crop_width
        for number, (point_x, point_y) in enumerate(marks, 1):
            point = (round(x + (point_x - box_left) * scale), round(y + (point_y - box_top) * scale))
            badge = (point[0] + (85 if number == 1 else 104), point[1] + (-45 if number == 1 else 44))
            frame_marker(draw, text, point, badge, number, ACCENTS[number - 1])
    return canvas


def sheet(path, family, panels):
    height = 130 + sum(panel.height for panel in panels) + 97
    canvas = Image.new("RGB", (WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    text = writer(draw, family)
    text(MARGIN, 33, "实拍、修前、修后", 53)
    text(MARGIN, 95, "灰色 458 街景复现 · 同一秒数的局部放大", 32, MUTED)
    for index, panel in enumerate(panels):
        canvas.paste(panel, (0, 145 + index * panel.height))
    text(MARGIN, height - 49, "每行同号表示同一类观察区域。裁切用于呈现细节，完整构图见并排视频。", 28, MUTED)
    canvas.save(path, "JPEG", quality=94, subsampling=0, optimize=True)


def composite(inputs, destination, family, details):
    with TemporaryDirectory() as temporary:
        temp = Path(temporary)
        base = temp / "base.png"
        render_main(family).save(base)
        images = []
        for index, panel in enumerate(details):
            path = temp / f"detail-{index}.png"
            panel.save(path)
            images.append(path)

        filters = [f"[{i}:v]scale={PANEL}:{IMAGE_H}:flags=lanczos,setsar=1[lane{i}]" for i in range(3)]
        previous = "3:v"
        for lane in range(3):
            filters.append(f"[{previous}][lane{lane}]overlay={position(lane)}:{IMAGE_Y}:shortest=1[base{lane}]")
            previous = f"base{lane}"
        filters += [
            f"[{previous}][4:v]overlay=0:{DETAIL_Y}:enable='lt(t,11.25)'[first]",
            f"[first][5:v]overlay=0:{DETAIL_Y}:enable='gte(t,11.25)'[out]",
        ]
        still_inputs = [arg for file in (base, *images) for arg in ("-loop", "1", "-framerate", "24", "-i", str(file))]
        movie_inputs = [arg for file in inputs for arg in ("-i", str(file))]
        run(
            "ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "2",
            *movie_inputs, *still_inputs, "-filter_complex", ";".join(filters),
            "-map", "[out]", "-an", "-frames:v", "360", "-c:v", "libx264",
            "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-metadata", f"comment=Comparative study. Reference: {REFERENCE}.",
            str(destination),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("reference", "before", "after", "destination"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--font", default=FONT, help="Path to a font covering Simplified Chinese")
    args = parser.parse_args()

    inputs = (args.reference, args.before, args.after)
    clips = [probe(path) | {"sha256": sha256(path)} for path in inputs]
    panels = [detail_panel(args.font, focus, [capture_frame(path, focus["seconds"]) for path in inputs]) for focus in FOCUS]
    output = args.destination
    output.mkdir(parents=True, exist_ok=True)
    video = output / "comparison.mp4"
    figure = output / "comparison.jpg"
    composite(inputs, video, args.font, panels)
    sheet(figure, args.font, panels)
    verified = probe(video)
    if verified["audio_streams"] != 0:
        raise ValueError("三路对照片应为静音")
    receipt = {
        "inputs": dict(zip(("reference", "before", "after"), clips)),
        "windows": list(FOCUS),
        "outputs": {
            "video": verified | {"file": video.name, "sha256": sha256(video)},
            "figure": {"file": figure.name, "sha256": sha256(figure)},
        },
    }
    (output / "comparison-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(verified, ensure_ascii=False))


if __name__ == "__main__":
    main()
