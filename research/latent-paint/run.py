"""Compare local paint constraints on frozen H3 video latents with VAE-only decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "h3-live-studio"))
from engine.latent_ad_batch import (  # noqa: E402
    SHAPE, edit_latent, read_latent, save_latent, smooth_colour, softness, vae_job,
)


SOURCE_TIMES = np.array([12, 66, 132])
# Paint box, glass box, two wheel circles. Coordinates were read from the
# silver recipient reference at frames 12, 66 and 132. Units are x/129, y/86
# before normalization. These are proxies for this fixed camera path.
CASES = {
    12: ("suv", "blue", 16, [
        [[36, 44, 96, 65], [44, 32, 94, 46], [37, 64, 6], [90, 64, 5]],
        [[12, 43, 105, 67], [27, 30, 94, 45], [20, 63, 8], [68, 68, 11]],
        [[8, 47, 112, 67], [31, 32, 98, 48], [19, 62, 9], [98, 60, 10]],
    ]),
    24: ("pickup", "red", 26, [
        [[34, 43, 95, 62], [48, 31, 86, 44], [36, 62, 6], [85, 63, 6]],
        [[5, 41, 110, 62], [20, 31, 66, 44], [13, 61, 8], [83, 64, 10]],
        [[3, 43, 123, 63], [23, 30, 79, 46], [14, 59, 8], [92, 64, 10]],
    ]),
    44: ("sedan", "red", 46, [
        [[33, 46, 101, 67], [43, 34, 91, 48], [36, 63, 6], [93, 66, 6]],
        [[14, 47, 113, 67], [35, 35, 95, 49], [20, 64, 8], [73, 69, 9]],
        [[6, 45, 113, 65], [32, 36, 97, 50], [15, 62, 8], [95, 61, 10]],
    ]),
}


def regions(case, frame, width, height, smooth=False):
    sx, sy = width / 129, height / 86
    landmarks = []
    for items in zip(*CASES[case][3]):
        points = np.asarray(items)
        landmarks.append([np.interp(frame, SOURCE_TIMES, column) for column in points.T])
    paint, glass, wheel1, wheel2 = landmarks
    protect = Image.new("L", (width, height))
    pen = ImageDraw.Draw(protect)
    pen.rectangle([glass[0]*sx, glass[1]*sy, glass[2]*sx, glass[3]*sy], fill=255)
    for x, y, radius in (wheel1, wheel2):
        pen.ellipse([(x-radius)*sx, (y-radius)*sy, (x+radius)*sx, (y+radius)*sy], fill=255)
    paint_image = Image.new("L", (width, height))
    ImageDraw.Draw(paint_image).rectangle([u*s for u, s in zip(paint, (sx, sy, sx, sy))], fill=255)
    allowed = Image.fromarray(np.minimum(np.asarray(paint_image), 255 - np.asarray(protect)))
    if smooth:
        allowed = allowed.filter(ImageFilter.GaussianBlur(width / 194))
    return allowed, protect


def tensor_mask(case):
    # The 158-frame padded VAE input maps to 47 temporal cells. Source frames
    # past the scored 144-frame interval repeat the last geometry estimate.
    masks = []
    for frame in np.linspace(0, 157, SHAPE[2]):
        allowed, _ = regions(case, frame, 384, 256, smooth=True)
        masks.append(np.asarray(allowed.resize((SHAPE[-1], SHAPE[-2]), Image.Resampling.BOX),
                                dtype=np.float32) / 255)
    return np.asarray(masks)[None, None]


def read_video(path):
    proc = subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=384:256",
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], check=True, capture_output=True)
    frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, 256, 384, 3)
    if len(frames) != 144:
        raise ValueError(f"{path} yielded {len(frames)} frames")
    return frames


def score(case, reference, candidate):
    paint_kind = CASES[case][1]
    desired = {"red": 0, "blue": 2}[paint_kind]
    sides = sorted({0, 1, 2} - {desired})
    values = []
    for frame, (base, changed) in enumerate(zip(reference, candidate, strict=True)):
        area, guard = regions(case, frame, 384, 256)
        paint = np.asarray(area) > 0
        guard = np.asarray(guard) > 0
        base, changed = base.astype(np.float32), changed.astype(np.float32)
        error = np.abs(changed-base)
        contrast = (changed[..., desired] - np.max(changed[..., sides], axis=-1)) - (
            base[..., desired] - np.max(base[..., sides], axis=-1))
        values.append((float(contrast[paint].mean()), float(error[guard].mean()),
                       float(error[:70].mean())))
    totals = np.mean(values, axis=0)
    return dict(zip(("target_colour_margin_gain", "glass_wheel_rgb_mae", "upper_background_rgb_mae"),
                    [round(float(x), 3) for x in totals], strict=True))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def figure(out, videos, facts):
    font_file = "/System/Library/Fonts/STHeiti Medium.ttc"
    fonts = [ImageFont.truetype(font_file, size, index=1) for size in (35, 24, 21, 19)]
    cols = 4
    width = 1368
    sheet = Image.new("RGB", (width, 885), "#F1F5F6")
    draw = ImageDraw.Draw(sheet)
    draw.text((30, 19), "同一银灰车身，局部改潜变量能保住多少玻璃和车轮？", font=fonts[0], fill="#153946")
    column = ["银灰参照与选区", "旧宽区域编辑", "局部保护", "局部保护＋小幅补强"]
    for i, title in enumerate(column):
        draw.text((30 + i*332, 75), title, font=fonts[1], fill="#126A66")
    for row, (case, clips) in enumerate(videos.items()):
        y = 110 + row*251
        for col, (label, frames) in enumerate(clips.items()):
            image = Image.fromarray(frames[66])
            if col == 0:
                paint, protected = regions(case, 66, 384, 256)
                image = Image.composite(Image.blend(image, Image.new("RGB", image.size, "#24BDA0"), .42), image, paint)
                image = Image.composite(Image.blend(image, Image.new("RGB", image.size, "#FFB455"), .36), image, protected)
            x = 30 + col*332
            sheet.paste(image.resize((315, 210), Image.Resampling.LANCZOS), (x, y))
            if col == 0:
                body = {12: "012 深蓝 SUV", 24: "024 红皮卡", 44: "044 红轿车"}[case]
                metrics = f"{body}｜绿色改色，橙色保护"
            else:
                s = facts[str(case)]["arms"][label]["metrics"]
                metrics = f"目标色 +{s['target_colour_margin_gain']:g}　玻璃和轮胎差 {s['glass_wheel_rgb_mae']:g}"
            draw.text((x, y+215), metrics, font=fonts[3], fill="#244B54")
    draw.text((30, 858), "图中同取车镜第 2.75 秒。指标按完整 144 帧汇总，单位为 8 位 RGB 级。", font=fonts[3], fill="#48606b")
    sheet.save(out, quality=92, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--worker", choices=(2, 3, 4), default=2, type=int)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    basis = {path.parent.name: read_latent(path) for path in args.archive.glob("basis/*/code.latent")}
    results, videos = {}, {}
    for case, (vehicle, paint, neutral, _) in CASES.items():
        row = {"vehicle_id": vehicle, "paint_id": "silver", "environment_id": "stone"}
        base = edit_latent(basis, row)
        source = args.archive / f"edits/variant-{neutral:03d}"
        original = args.archive / f"edits/variant-{case:03d}"
        if not np.array_equal(base, read_latent(source / "edited.latent")):
            raise ValueError("Silver anchor does not reproduce the existing latent")
        original_tensor = read_latent(original / "edited.latent")
        expected = edit_latent(basis, row | {"paint_id": paint})
        if not np.array_equal(original_tensor, expected):
            raise ValueError("Original paint edit does not reproduce the existing latent")
        reference_rgb = read_video(source / "hero.mp4")
        delta = basis[f"{paint}_stone"] - basis["stone"]
        mask = tensor_mask(case)
        wide = original_tensor - base
        arms = {"wide": (original / "hero.mp4", wide, None)}
        for label, change in (
            ("protected", .79 * softness()**2 * mask * delta),
            ("boosted", 1.12 * softness()**2 * mask * smooth_colour(delta)),
        ):
            folder = args.scratch / f"{case:03d}" / label
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "edited.latent"
            save_latent(target, base + change)
            print(f"ModelArts VAE decode {case:03d} {label}", flush=True)
            path, receipt = vae_job("decode", target, folder, args.worker)
            arms[label] = (path, (base + change) - base, receipt)
        results[str(case)] = {"neutral": neutral, "paint": paint, "reference_sha256": digest(source / "hero.mp4"),
                              "source_latent_sha256": digest(source / "edited.latent"), "arms": {}}
        videos[case] = {"neutral": reference_rgb}
        for label, (video, change, receipt) in arms.items():
            frames = read_video(video)
            videos[case][label] = frames
            result = {"metrics": score(case, reference_rgb, frames), "video_sha256": digest(video),
                      "delta_l2": round(float(np.linalg.norm(change)), 4),
                      "changed_latent_values": int(np.count_nonzero(change))}
            if receipt:
                result["decode"] = {key: receipt[key] for key in (
                    "model", "input_sha256", "output_sha256", "prompt_id", "seconds")}
                result["decode"]["nodes"] = [n["class_type"] for n in receipt["graph"].values()]
            results[str(case)]["arms"][label] = result
    manifest = {"scope": "three preselected development failures, manual regions; one six-second camera path",
                "frames_per_case_arm": 144, "denoiser_jobs": 0, "text_tokens": 0,
                "new_vae_decodes": 6, "measurement_units": "8-bit RGB levels", "cases": results}
    (args.output / "receipt.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    figure(args.output / "paint-comparison.jpg", videos, results)


if __name__ == "__main__":
    main()
