"""复算原 H3 参考派生的固定时点、逐帧指纹和邻帧变化。"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CLIPS = [
    (HERE.parent / "prompt50" / "master.mp4", "H3 母版", "画面基线"),
    (HERE / "red-pickup-coast.mp4", "红色皮卡", "海岸命中"),
    (HERE / "white-suv-showroom.mp4", "珠光白 SUV", "仍为外墙"),
]
TIMES = [0.5, 4, 8, 12.5, 14.5]
SIZE = (384, 256)
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def decode(path):
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,duration,nb_frames", "-of", "json", str(path),
    ]))["streams"]
    video, = (stream for stream in meta if stream["codec_type"] == "video")
    if (video["width"], video["height"]) != SIZE or video["avg_frame_rate"] != "24/1":
        raise ValueError(f"Unexpected native video geometry or frame rate in {path.name}")
    data = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path), "-map", "0:v:0",
        "-c:v", "rawvideo", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, SIZE[1], SIZE[0], 3)
    if len(raw) != 360:
        raise ValueError(f"Expected 360 native frames in {path.name}")
    return raw, meta


def metrics(path, raw, metadata, changes):
    largest = [
        [int(i) + 1, round((int(i) + 1) / 24, 3), round(float(changes[i]), 3)]
        for i in np.argsort(-changes)[:10]
    ]
    return {
        "clip": str(path.relative_to(HERE.parent)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "streams": metadata,
        "decoded_frames": len(raw),
        "distinct_rgb_frames": len({hashlib.sha256(frame.tobytes()).digest() for frame in raw}),
        "adjacent_rgb_mae_percentiles": np.round(np.percentile(changes, [50, 90, 95, 99, 100]), 3).tolist(),
        "largest_adjacent_changes": largest,
    }


def font(size):
    return ImageFont.truetype(FONT, size, index=1)


def main():
    panel = Image.new("RGB", (1820, 920), "#f6f7f3")
    labels = ImageDraw.Draw(panel)
    labels.text((30, 20), "同一条母版的运动参考，两条原 H3 实际派生", font=font(44), fill="#163f42")
    labels.text((31, 80), "剧情要求为停车不动，镜头从后侧移动到正侧；每处按 24 帧／秒精确取帧",
                font=font(24), fill="#45625d")
    for i, sample in enumerate(TIMES):
        labels.text((202 + i * 318, 135), str(sample) + " 秒", font=font(25), fill="#315855")
    peaks = Image.new("RGB", (2060, 1050), "#f6f7f3")
    peak_labels = ImageDraw.Draw(peaks)
    results = []
    for row, (path, subject, environment) in enumerate(CLIPS):
        raw, metadata = decode(path)
        changes = np.abs(np.diff(raw.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
        result = metrics(path, raw, metadata, changes)
        results.append(result)
        y = 182 + row * 232
        labels.text((31, y + 55), subject, font=font(30), fill="#163f42")
        labels.text((31, y + 103), environment, font=font(23), fill="#45625d")
        for i, at in enumerate(TIMES):
            image = Image.fromarray(raw[round(at * 24)]).resize((310, 207), Image.Resampling.BICUBIC)
            panel.paste(image, (202 + i * 318, y))
        frame, when, level = result["largest_adjacent_changes"][0]
        y = 12 + row * 350
        peak_labels.text((10, y), f"{subject}　{when:.3f} 秒　最大邻帧 RGB 均差 {level:.3f}/255",
                         font=font(34), fill="#163f42")
        start = max(0, min(len(raw) - 5, frame - 2))
        for idx, source in enumerate(range(start, start + 5)):
            x = 10 + idx * 410
            peak_labels.text((x, y + 56), f"第 {source} 帧", font=font(27), fill="#163f42")
            peaks.paste(Image.fromarray(raw[source]), (x, y + 80))
    panel.save(HERE / "comparison.jpg", quality=94, subsampling=0)
    peaks.save(HERE / "adjacent-peaks.jpg", quality=94, subsampling=0)
    (HERE / "frame-audit.json").write_text(json.dumps({
        "sample_times": TIMES,
        "cases": results,
        "metric_notes": "RGB mean absolute difference between adjacent frames, scale 0–255. Large changes identify review points and can result from lighting rather than a hard cut. Small changes do not certify story preservation.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
