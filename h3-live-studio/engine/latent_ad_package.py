"""Package and verify all 50 latent edits with their H3 and Hypit receipts."""

from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from shutil import copy2
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from .latent_ad_batch import DONORS, RESULT, SHAPE, STUDIO, read_latent, sha
from .modelarts import save
from .native_ad_plan import plan

DEMO = STUDIO.parent / "汽车广告演示-中间段是潜空间生成的"
TEMPLATE = STUDIO / "evidence/native-delivery/index.html"
METHOD = "h3_video_vae_regional_delta"
ORDER_FIELDS = ("id", "index", "title", "vehicle", "vehicle_id", "paint", "paint_id",
                "environment", "environment_id")
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def load(path):
    return json.loads(path.read_text())


def verify_media(final, receipt, master):
    path = final / receipt["file"]
    if sha(path.read_bytes()) != receipt["file_sha256"]:
        raise ValueError(f"Audio/video filename differs from its build: {path}")
    frames = receipt["decoded_frame_hashes"]
    if (len(frames), receipt["seconds"]) != (432, 18):
        raise ValueError(f"Incorrect duration or frame count: {path}")
    if master is not None:
        base = master["decoded_frame_hashes"]
        if frames[:144] != base[:144] or frames[288:] != base[288:]:
            raise ValueError(f"Protected picture changed: {path}")
        if receipt["decoded_pcm_sha256"] != master["decoded_pcm_sha256"]:
            raise ValueError(f"Audio changed: {path}")
        if frames[144:288] == base[144:288]:
            raise ValueError(f"The requested car shot did not change: {path}")
    return path


def video_record(root, row, baseline, annotations, selected_retake):
    key = row["id"]
    final = root / "final"
    source = root / ("color-rework" if selected_retake else "edits") / key
    decoded = load(source / "decode.json")
    built = load(final / f"hypit/{selected_retake or key}.receipt.json")
    nodes = {item["class_type"] for item in decoded["graph"].values()}
    if nodes != {"VAELoader", "LoadLatent", "VAEDecode", "ImageFromBatch", "CreateVideo", "SaveVideo"}:
        raise ValueError(f"Unexpected VAE graph: {key}")
    if sha((source / "edited.latent").read_bytes()) != decoded["input_sha256"]:
        raise ValueError(f"VAE decode used a different latent: {key}")
    if decoded["output_sha256"] != built["hero_picture_sha256"]:
        raise ValueError(f"Hypit received a different VAE output: {key}")
    verify_media(final, built, baseline)
    return {
        **{field: row[field] for field in ORDER_FIELDS},
        "file": f"variants/{key}.mp4", "final_build_file": built["file"],
        "file_sha256": built["file_sha256"],
        "h3_graph_id": decoded["prompt_id"], "h3_model": decoded["model"],
        "edited_latent_sha256": decoded["input_sha256"],
        "edited_tensor_sha256": sha(read_latent(source / "edited.latent").tobytes()),
        "decoded_car_shot_sha256": sha("".join(built["decoded_frame_hashes"][144:288]).encode()),
        "hypit_build_id": built["build_id"], "vae_decode_s": decoded["seconds"],
        "checks": {
            "frames": 432, "common_frames": 288, "full_pcm": True,
            "changed_hero_frames": built["changed_hero_frames"],
            "visual_status": "pending_review", **annotations,
        },
    }


def player(data):
    template = TEMPLATE.read_text()
    substitutions = (
        ("汽车广告演示｜中间段是提示语生成的", "汽车广告演示｜中间段是潜空间生成的"),
        ("中间段是提示语生成的", "中间段是潜空间生成的"),
        ("母版车镜由文字提示语生成。50 条变体用同一个车镜作参考视频，再加每条订单的车型、车漆和环境提示语。",
         "以同一海岸车镜为母版。在 H3 的视频 VAE latent 中编辑车型、车漆和环境，再解码并组回 18 秒广告。"),
        ("6–12 秒，提示语＋参考视频", "6–12 秒，编辑 latent 后解码"),
        ("原 H3 图", "H3 VAE 解码"),
        ('"画面审片：" + visualStatus(row);',
         '"画面审片：" + visualStatus(row) + (checks.visual_notes ? " · " + checks.visual_notes : "");'),
        ("查看生成和组片清单</a></footer>",
         '查看潜空间解码和组片清单</a> · <a href="batch-evidence.json">验证总表</a> · '
         '<a href="research.html">早期逐步 latent 写回对照</a></footer>'),
        ("筛选已生成的广告", "按订单目标筛选样片"),
    )
    for old, new in substitutions:
        template = template.replace(old, new)
    if template.count("__DELIVERY_DATA__") != 1:
        raise ValueError("Offline player expects one manifest")
    return template.replace("__DELIVERY_DATA__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))


def extract_frame(movie, seconds, size):
    output = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(seconds), "-i", str(movie),
         "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        timeout=20,
    )
    return Image.open(BytesIO(output)).convert("RGB").resize(size, Image.Resampling.LANCZOS)


def comparison(folder, variants):
    width, height = 398, 224
    image = Image.new("RGB", (1292, 650), "#eaf3ef")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(FONT, 37, index=1)
    body = ImageFont.truetype(FONT, 25, index=1)
    draw.text((25, 16), "同一母版的潜空间变体", font=heading, fill="#193e43")
    draw.text((25, 67), "原 H3 视频 VAE 潜变量编辑，Hypit 18 秒成片同刻抽帧", font=body, fill="#305d5e")
    refs = [("master.mp4", "母版 · 原车镜 latent 重建")]
    refs += [(variants[i-1]["file"], name) for i, name in (
        (1, "001 · 深蓝轿跑、护栏"),
        (14, "014 · 红色 SUV、石墙"),
    )]
    for column, (file, label) in enumerate(refs):
        x = 25 + column * 420
        draw.text((x, 112), label, font=body, fill="#193e43")
        for row, seconds in enumerate((8.75, 11.5)):
            y = 146 + row * 238
            image.paste(extract_frame(folder / file, seconds, (width, height)), (x, y))
            draw.rounded_rectangle((x + 9, y + 8, x + 125, y + 43), radius=5, fill="#193438")
            draw.text((x + 16, y + 12), f"{seconds} 秒", font=body, fill="white")
    draw.text((25, 614), "标签为订单目标。车漆、构图及部件稳定需结合整段播放判断。", font=body, fill="#305d5e")
    image.save(folder / "batch-comparison.jpg", quality=92)


def catalog(folder, variants):
    image = Image.new("RGB", (1620, 1080), "#eaf3ef")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(FONT, 37, index=1)
    label_font = ImageFont.truetype(FONT, 16, index=1)
    draw.text((20, 13), "50 条潜空间成片 · 各列上 8.75 秒、下 11.5 秒", font=heading, fill="#193e43")
    for index, row in enumerate(variants):
        x = 20 + (index % 10) * 159
        y = 68 + (index // 10) * 199
        frame = extract_frame(folder / row["file"], 8.75, (151, 85))
        tail = extract_frame(folder / row["file"], 11.5, (151, 85))
        image.paste(frame, (x, y))
        image.paste(tail, (x, y+87))
        draw.text((x, y + 176), f"{row['index']:02} {row['vehicle']} · {row['paint']}", font=label_font, fill="#193e43")
    image.save(folder / "batch-catalog.jpg", quality=91)


def package(root, folder, make_figures):
    final = root / "final"
    master = load(final / "master-receipt.json")
    check_file = root / "visual-review.json"
    visual = load(check_file) if check_file.exists() else {}
    rework_file = root / "selected-retakes.json"
    retakes = load(rework_file) if rework_file.exists() else {}
    variants = [video_record(root, row, master, visual.get(row["id"], {}), retakes.get(row["id"]))
                for row in plan()]
    unique = {row["decoded_car_shot_sha256"] for row in variants}
    latent_hashes = {row["edited_tensor_sha256"] for row in variants}
    bases = {sha(read_latent(root / "basis" / name / "code.latent").tobytes())
             for name in ("mother", *DONORS)}
    if latent_hashes & bases:
        raise ValueError("A final latent exactly matches an unedited basis tensor")
    h3_runs = {row["h3_graph_id"] for row in variants}
    hypit_builds = {row["hypit_build_id"] for row in variants}
    if tuple(map(len, (unique, latent_hashes, h3_runs, hypit_builds))) != (50, 50, 50, 50):
        raise ValueError("Expected fifty distinct latents, VAE jobs, car shots and Hypit builds")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "variants").mkdir(exist_ok=True)
    copy2(verify_media(final, master, None), folder / "master.mp4")
    for item in variants:
        copy2(final / item["final_build_file"], folder / item["file"])
    opt = Counter(row["checks"]["visual_status"] for row in variants)
    mode = {"round": 34, "mode": METHOD, "state": "complete", "count": 50,
            "master_ready": True, "zip_ready": False, "master": "master.mp4",
            "width": 768, "height": 432, "fps": 24, "seconds": 18,
            "h3_graphs": 51, "hypit_builds": 51, "business_acceptance": "pending_review",
            "master_hypit_build_id": master["build_id"], "variants": variants,
            "visual_review_counts": dict(opt)}
    basis = load(root / "basis/receipts.json")
    decoder = load(root / "mother/decode.json")
    evidence = {
        "method": METHOD, "latent_shape": SHAPE,
        "basis_source_count": len(basis), "donor_orders": DONORS, "basis": basis,
        "mother": {"file_sha256": master["file_sha256"], "h3_vae_decode": decoder,
                   "hypit_build_id": master["build_id"], "decoded_audio_sha256": master["decoded_pcm_sha256"]},
        "technical_pass_files": 51, "unique_car_latents": len(latent_hashes),
        "exact_matches_with_basis_tensors": len(latent_hashes & bases),
        "unique_car_renders": len(unique), "published_decode_jobs": 51,
        "selected_color_retakes": retakes,
        "shared_frame_matches": 14400, "variants_with_sound_identical": 50,
        "visual_status": dict(opt),
        "visual_review_timestamps_ad_seconds": [6.5, 8.75, 11.5],
        "scope": "No raw order text enters the VAE decode. Archived reference-edited H3 footage supplies the basis.",
    }
    save(folder / "batch-evidence.json", evidence)
    save(folder / "manifest.json", mode)
    save(folder / "index.html", player(mode).encode())
    if make_figures:
        comparison(folder, variants)
        catalog(folder, variants)
    if check_file.exists():
        copy2(check_file, folder / "batch-visual-review.json")
    archive = folder.with_suffix(".zip")
    temporary = archive.with_suffix(".part.zip")
    with ZipFile(temporary, "w") as bundle:
        for file in sorted(folder.rglob("*")):
            if file.is_file() and not file.name.startswith("."):
                codec = ZIP_STORED if file.suffix in (".jpg", ".mp4") else ZIP_DEFLATED
                bundle.write(file, file.relative_to(folder), compress_type=codec)
    with ZipFile(temporary) as bundle:
        if bundle.testzip():
            raise RuntimeError("Failed ZIP CRC")
    temporary.replace(archive)
    print(f"{folder}: 1 mother + 50 variants; {archive.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULT)
    parser.add_argument("--demo", type=Path, default=DEMO)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    package(args.root, args.demo, args.figures)


if __name__ == "__main__":
    main()
