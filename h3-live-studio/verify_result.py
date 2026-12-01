"""Audit an 18-second ad against its master after decoding both with FFmpeg.

Requires NumPy for per-frame RGB differences. The live application has no NumPy dependency.
"""

import argparse
import hashlib
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def video_info(path):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type,width,height,nb_frames,r_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(data)["streams"][0]


def audio_digest(path):
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ]
    )
    return [len(audio), hashlib.sha256(audio).hexdigest()]


def audit(master, export):
    info = video_info(master)
    if info != video_info(export) or (info["nb_frames"], info["r_frame_rate"]) != (
        "432",
        "24/1",
    ):
        raise ValueError("两片的画幅、帧率或帧数未对齐到同一条 18 秒母版")
    size = info["width"] * info["height"] * 3
    segments = [
        {"scene": name, "frames": 144, "pixel_exact": 0, "total_difference": 0}
        for name in ("opening", "river", "closing")
    ]
    changed = []
    with ExitStack() as stack:
        decoders = [
            stack.enter_context(
                subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        "0:v:0",
                        "-pix_fmt",
                        "rgb24",
                        "-f",
                        "rawvideo",
                        "-",
                    ],
                    stdout=subprocess.PIPE,
                )
            )
            for path in (master, export)
        ]
        for index in range(432):
            frames = [p.stdout.read(size) for p in decoders]
            if any(len(frame) != size for frame in frames):
                raise ValueError(f"第 {index} 帧解码不完整")
            segment = segments[index // 144]
            if frames[0] == frames[1]:
                segment["pixel_exact"] += 1
            else:
                changed.append(index)
                a, b = (np.frombuffer(frame, dtype=np.uint8) for frame in frames)
                delta = np.subtract(a, b, dtype=np.int16)
                segment["total_difference"] += int(np.abs(delta).sum())
        for decoder in decoders:
            if decoder.stdout.read(1) or decoder.wait(timeout=20):
                raise RuntimeError("解码器的实际输出与帧数不符")
    for segment in segments:
        segment["mean_abs_diff_rgb_out_of_255"] = round(
            segment.pop("total_difference") / size / 144, 7
        )
    audio = [audio_digest(path) for path in (master, export)]
    return {
        "images": info,
        "segments": segments,
        "first_changed": min(changed, default=None),
        "last_changed": max(changed, default=None),
        "pcm_exact": audio[0] == audio[1],
        "pcm_digests": audio,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    result = (
        json.dumps(
            audit(arguments.baseline, arguments.variant), ensure_ascii=False, indent=2
        )
        + "\n"
    )
    if arguments.out:
        arguments.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
