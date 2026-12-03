"""Review the two actual stills on their native shared pixel grid."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 384, 256
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")


def read_png(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unverified reference evidence in {path.name}")
    with Image.open(path) as raw:
        if raw.size != (WIDTH, HEIGHT):
            raise ValueError("Expected the original 384 by 256 evidence grid")
        return raw.convert("RGB")


def font(size):
    return ImageFont.truetype(FONT, size) if FONT.is_file() else ImageFont.load_default()


def run(work):
    second = work / "scene-only-shooting-brake"
    a, b = [json.loads((i / "receipt.json").read_text()) for i in (work, second)]
    panels = (("A  输入 · 母版 5.58 秒", read_png(work/"source-f134.png", a["anchor_sha256"])),
              ("A  原 H3 输出 · 原车条件", read_png(work/"reference.png", a["reference_png_sha256"])),
              ("B  输入 · 原场景去车", read_png(second/"scene-only-anchor.png", b["anchor_sha256"])),
              ("B  原 H3 输出 · 场景条件", read_png(second/"reference.png", b["reference_png_sha256"])))
    # Coarse image review estimates on the directly rendered 384 by 256 grid.
    source = {"front_x": 192, "rear_x": 52, "left_x": 33}
    ref_a = {"front_x": 150, "rear_x": None, "left_x": 0}
    ref_b = {"front_x": 189, "rear_x": 34, "left_x": 4}
    sheet = Image.new("RGB", (1584, 1234), "#0e2231")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), "同一母版关键帧 · 原 H3 车型参考对照", font=font(30), fill="#ffffff")
    draw.text((20, 54), "原 H3 Ref2VA 在 ModelArts 实跑，四步采样后直接保存单帧 PNG。", font=font(22), fill="#bccfdb")
    for index, (name, picture) in enumerate(panels):
        x, y = (20 + (index % 2)*776, 93 + (index//2)*568)
        timing = {1: a["graph_execution_seconds"], 3: b["graph_execution_seconds"]}.get(index)
        label = f"{name}  ·  {timing:.3f} 秒" if timing else name
        draw.text((x, y), label, font=font(22), fill="#ffffff")
        sheet.paste(picture.resize((WIDTH*2, HEIGHT*2), Image.Resampling.BICUBIC), (x, y+37))
    sheet.save(work/"reference-ab.jpg", quality=94, subsampling=0)
    review = {
        "estimated_pixels": {"method": "manual visual wheel-center and visible car extent on native 384x256 stills",
                             "mother": source, "a": ref_a, "b": ref_b},
        "a": {"graph_execution_s": a["graph_execution_seconds"], "png_sha256": a["reference_png_sha256"],
              "both_wheels_in_frame": False, "front_wheel_x_shift_px_estimate": ref_a["front_x"]-source["front_x"],
              "observed": "silver vehicle and coast recognizable; tail and rear wheel clipped; proposed roof geometry unresolved",
              "status": "reject for current geometry donor"},
        "b": {"graph_execution_s": b["graph_execution_seconds"], "png_sha256": b["reference_png_sha256"],
              "both_wheels_in_frame": True, "front_wheel_x_shift_px_estimate": ref_b["front_x"]-source["front_x"],
              "rear_wheel_x_shift_px_estimate": ref_b["rear_x"]-source["rear_x"],
              "observed": "full plausible alternative fastback silhouette and rear side glass, with tight left margin and displaced rear wheel",
              "status": "usable styling reference; direct source alignment unverified"},
        "comparison_scope": "Each arm is a single image, with measured input and prompt changes and matching nominal model, steps and seed; workers differ. No derived variant video was produced in this experiment.",
    }
    (work/"visual-review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    run(cli.parse_args().work)
