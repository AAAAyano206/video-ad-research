"""Compare same-seed H3 color strengths and archived localized transfer."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
R2 = ROOT / "lienyu-h3-ad-workbench/r2/results/runs"
KEY = "dusk-service-bay-12104"
JOBS = ROOT / "h3-live-studio/.runtime/jobs"
BASE = R2 / f"{KEY}--base/video.mp4"
POST = R2 / f"{KEY}--annotated"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
THUMB_FRAME = 72


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def decode(path, picture):
    mapping = (
        ["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"]
        if picture
        else [
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
        ]
    )
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), *mapping, "-"]
    )


def pictures(path):
    return np.frombuffer(decode(path, picture=True), dtype=np.uint8).reshape(
        144, 256, 384, 3
    )


def measure(sample, base, paint, protected, background):
    values = sample.astype(np.int16)
    # A conservative blue-channel proxy in coordinates from the source's paint mask.
    blue = (values[..., 2] - values[..., 0] >= 12) & (
        values[..., 2] - values[..., 1] >= 5
    )
    per_frame = np.count_nonzero(blue & paint, axis=(1, 2)) / paint.sum(axis=(1, 2))
    error = np.abs(values - base)
    return {
        "paint_blue_fraction_median": round(float(np.median(per_frame)), 6),
        "paint_blue_fraction_p10": round(float(np.quantile(per_frame, 0.1)), 6),
        "background_rgb_mae": round(float(error[background].mean()), 5),
        "protected_rgb_mae": round(float(error[protected].mean()), 5),
        "off_paint_rgb_mae": round(float(error[~paint].mean()), 5),
        "rgb_exact_frames": int(np.all(error == 0, axis=(1, 2, 3)).sum()),
    }


def draw_comparison(out, panels):
    image = Image.new("RGB", (1264, 735), "#f2f6f5")
    draw = ImageDraw.Draw(image)
    fonts = [ImageFont.truetype(FONT, s, index=1) for s in (38, 25, 20)]
    draw.text(
        (26, 14),
        "同一收尾镜头，在第 72 帧观察换色与背景",
        fill="#183446",
        font=fonts[0],
    )
    for i, (title, pixels, note) in enumerate(panels):
        x = 27 + (i % 3) * 410
        y = 68 + (i // 3) * 332
        draw.rectangle((x, y, x + 389, y + 310), fill="white")
        draw.text((x + 9, y + 6), title, fill="#182e39", font=fonts[1])
        image.paste(Image.fromarray(pixels), (x + 3, y + 37))
        draw.text((x + 9, y + 293), note, fill="#006c68", font=fonts[2])
    image.save(out / "comparison.jpg", quality=94, subsampling=0)


def run(cases, out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(POST / "masks.npz", allow_pickle=False) as masks:
        assert masks["source_sha256"].item() == sha(BASE)
        paint, protected, foreground = (
            masks[key] != 0 for key in ("paint", "protected", "foreground")
        )
    assert np.all(paint.sum(axis=(1, 2))) and not (paint & protected).any()
    original = pictures(BASE)
    reference = original.astype(np.int16)
    pcm = decode(BASE, picture=False)
    rows, panels = [], []
    last = None
    variants = [
        ("母版", BASE, None),
        *[
            (f"H3 强度 {strength:g}", JOBS / cases[strength] / "h3.mp4", strength)
            for strength in sorted(cases)
        ],
        ("生成后局部改色", POST / "video.mp4", None),
    ]
    for title, source, strength in variants:
        frames = pictures(source)
        stats = measure(frames, reference, paint, protected, ~foreground)
        record = {
            "label": title,
            "source": str(source.relative_to(ROOT)),
            "file_sha256": sha(source),
            **stats,
            "pcm_exact": decode(source, picture=False) == pcm,
        }
        if strength is not None:
            receipt = json.loads((source.parent / "modelarts.json").read_text())
            assert receipt["video_sha256"] == record["file_sha256"]
            assert receipt["scene"] == "closing" and receipt["strength"] == strength
            identity = {
                key: receipt[key]
                for key in (
                    "model",
                    "source_package",
                    "seed",
                    "settings",
                    "input_noise_sha256",
                    "input_condition_sha256",
                    "direction_sha256",
                )
            }
            if last is not None:
                assert identity == last
            last = identity
            record.update({"strength": strength, "modelarts": receipt})
        if source == POST / "video.mp4":
            post_receipt = json.loads((POST / "receipt.json").read_text())
            assert post_receipt["video_sha256"] == record["file_sha256"]
            assert post_receipt["mask_sha256"] == sha(POST / "masks.npz")
            record["archived_transfer"] = post_receipt
        rows.append(record)
        note = f"蓝色代理 {stats['paint_blue_fraction_median']:.1%}  |  背景差 {stats['background_rgb_mae']:.2f}"
        panels.append((title, frames[THUMB_FRAME], note))
    assert len(panels) == 6
    draw_comparison(out, panels)
    data = {
        "scope": "one six-second fixed camera source; 144 frames per variant",
        "blue_proxy": "R+12 <= B and G+5 <= B, evaluated in source paint coordinates; median of 144 per-frame shares",
        "rgb_difference": "decoded RGB 0–255 channel-wise MAE, fixed source masks; no registration",
        "regions": {
            "paint_pixels": int(paint.sum()),
            "protected_pixels": int(protected.sum()),
            "background_pixels": int((~foreground).sum()),
            "mask_sha256": sha(POST / "masks.npz"),
        },
        "frame_for_figure": THUMB_FRAME,
        "variants": rows,
    }
    (out / "receipt.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    for row in rows:
        print(
            row["label"],
            row["paint_blue_fraction_median"],
            row["background_rgb_mae"],
            row["protected_rgb_mae"],
            row["rgb_exact_frames"],
            row["pcm_exact"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    run({float(k): v for k, v in json.loads(args.jobs.read_text()).items()}, args.out)
