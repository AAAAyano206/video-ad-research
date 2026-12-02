"""Run the original H3 VAE weight-projection probe on ModelArts research worker 4."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STUDIO = ROOT / "h3-live-studio"
sys.path.insert(0, str(STUDIO))

from engine.latent_ad_batch import SHAPE, prepare_clip, save_latent, vae_job
from engine.modelarts import ssh_argv

BRANCHES = {
    "original": "原始银灰 SUV",
    "fitted_global": "全画面秩一权重",
    "fitted_gated": "车辆区秩一权重",
    "random_gated": "同范数随机对照",
}
WORKER = 4


def source(receipt):
    return {key: receipt[key] for key in ("input_sha256", "output_sha256")}


def load_video(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "144", "-an",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "pipe:1"]
    raw = subprocess.check_output(cmd, timeout=30)
    if len(raw) != 144 * 256 * 384 * 3:
        raise ValueError(f"Expected 144 frames at 384×256: {path}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(144, 256, 384, 3)


def regional_rgb(a, b, mask):
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"vehicle_mean_abs_rgb": float(diff[:, mask].mean()),
            "outside_mean_abs_rgb": float(diff[:, ~mask].mean())}


def write_visual(evidence, clips, reference, rgb):
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/System/Library/Fonts/STHeiti Medium.ttc"
    font = lambda size: ImageFont.truetype(font_path, size, index=1)
    body = font(23)
    small = font(18)
    photo_width, photo_height = 236, 157
    left, gap = 88, 12
    width = left + 5 * (photo_width + gap) + 9
    image = Image.new("RGB", (width, 690), "#F5F8F6")
    draw = ImageDraw.Draw(image)
    draw.text((21, 13), "原 H3 VAE 的一层权重改动", fill="#13313A", font=font(35))
    draw.text((21, 59), "用银灰与红色轿跑拟合权重增量，留出同场景 SUV 测试。", fill="#405957", font=body)

    views = list(clips) + ["reference"]
    labels = list(BRANCHES.values()) + ["旧红色 SUV 参考"]
    for ix, (name, label) in enumerate(zip(views, labels, strict=True)):
        x = left + ix * (photo_width + gap)
        draw.text((x, 96), label, fill="#135A57", font=body)
        video = reference if name == "reference" else clips[name]
        for row, frame in enumerate((18, 66, 126)):
            y = 128 + row * 164
            pic = Image.fromarray(video[frame]).resize((photo_width, photo_height), Image.Resampling.LANCZOS)
            image.paste(pic, (x, y))
            if ix == 0:
                draw.text((13, y + 66), f"{frame/24:.2f} 秒", fill="#405957", font=small)
    draw.text((21, 626), "画面由原 H3 VAE 解码。右栏是旧参考，左侧拟合结果主要把银灰车压暗。", fill="#405957", font=body)
    draw.text((21, 655),
              "相对初始银灰画面，车辆区域外的平均绝对 RGB 差为全局 "
              f"{rgb['fitted_global']['outside_mean_abs_rgb']:.2f}，"
              f"局部 {rgb['fitted_gated']['outside_mean_abs_rgb']:.2f}（0–255）。",
              fill="#405957", font=small)
    image.save(evidence / "same-time-comparison.jpg", quality=91, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--basis", type=Path, default=STUDIO / ".runtime/archive/latent-vae-delivery/34/basis")
    parser.add_argument("--reference", type=Path,
                        default=STUDIO / ".runtime/archive/native-delivery/32/edits/variant-014/hero.mp4")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    args.evidence.mkdir(parents=True, exist_ok=True)

    padded = work / "holdout-red-input.mp4"
    prepare_clip(args.reference, padded)
    _, encoded_target = vae_job("encode", padded, work / "target", WORKER)
    print("Held-out reference encoded using original VAE", flush=True)

    sources = {
        "train_base": source(json.loads((args.basis / "stone/encode.json").read_text())),
        "train_red": source(json.loads((args.basis / "red_stone/encode.json").read_text())),
        "holdout_base": source(json.loads((args.basis / "suv_stone/encode.json").read_text())),
        "holdout_red": source(encoded_target),
    }
    code = (HERE / "projection_remote.py").read_text()
    cmd = shlex.join(["python3", "-c", code])
    response = subprocess.run([*ssh_argv(), cmd], input=json.dumps(sources), capture_output=True,
                              text=True, check=True, timeout=45)
    remote = json.loads(response.stdout)
    print(json.dumps(remote["metrics"], ensure_ascii=False), flush=True)

    decode_receipts = {}
    clips = {}
    for name in BRANCHES:
        folder = work / name
        folder.mkdir(exist_ok=True)
        latent = args.basis / "suv_stone/code.latent"
        if name != "original":
            data = base64.b64decode(remote["tensors"][name], validate=True)
            latent = folder / "equivalent.latent"
            save_latent(latent, np.frombuffer(data, dtype="<f4").reshape(SHAPE))
        clip, receipt = vae_job("decode", latent, folder, WORKER)
        decode_receipts[name] = receipt
        clips[name] = load_video(clip)
        print(f"{name} decoded {receipt['seconds']} s", flush=True)

    reference = load_video(padded)
    yy, xx = np.mgrid[:256, :384]
    vehicle = (np.abs(xx - 192) <= 114) & (np.abs(yy - 152) <= 58)
    original = clips["original"]
    rgb = {name: regional_rgb(original, video, vehicle) for name, video in clips.items()}
    desired = {name: regional_rgb(reference, video, vehicle) for name, video in clips.items()}
    metrics = {
        "scope": "in-memory first video VAE projection patch with equivalent stock H3 decoding",
        "training": "archived silver and red coupe codes from the same wet-stone environment",
        "held_out": "silver SUV code and independently generated archived red SUV reference 014, same environment",
        "sources": sources,
        "direct_projection": remote["metrics"],
        "visual_metric": {
            "sample_frames": 144,
            "fps": 24,
            "width": 384,
            "height": 256,
            "fixed_vehicle_review_rectangle_xyxy": [78, 94, 306, 210],
            "change_from_original_rgb_0_255": rgb,
            "distance_from_independent_reference_rgb_0_255": desired,
        },
        "held_out_encode": encoded_target,
        "stock_npu_decodes": decode_receipts,
        "new_text_to_video_runs": 0,
        "new_denoiser_calls": 0,
        "untracked_media_sha256": {
            name: hashlib.sha256((work / name / "hero.mp4").read_bytes()).hexdigest()
            for name in BRANCHES
        },
    }
    (args.evidence / "receipt.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    write_visual(args.evidence, clips, reference, rgb)
    print(json.dumps(metrics["visual_metric"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
