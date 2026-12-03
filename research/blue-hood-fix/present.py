#!/usr/bin/env python3
"""Build and verify the fixed blue-hood shot and its same-frame offline review."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".runtime" / "blue-hood-fix"
BASE_PATH = ROOT / "research" / "paint-retake" / "present.py"
spec = importlib.util.spec_from_file_location("paint_workbench", BASE_PATH)
if spec is None or spec.loader is None:
    raise ImportError("Cannot load the shared paint workbench.")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

FPS, FRAMES, WIDTH, HEIGHT = 24, 144, 384, 256
SAMPLES = (110, 112, 113, 114, 116)
GUARD_FRAMES = (110, 113, 116)
HOOD_BOX = (238, 115, 355, 189)
GUARD_BOX = (138, 91, 237, 215)
SWATCH = "#6d98d5"
SOURCES = {
    "master": (ROOT / ".runtime/fresh100/sources/master.mp4",
               "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"),
    "before": (ROOT / ".runtime/paint-retake/hq-presentation/delivery/variants/variant-002.mp4",
               "1dbe89c5d937482b825ea7e465c8b4e9a0b1971b162826ae1b51f267fa84cc77"),
    "direct": (ROOT / ".runtime/fresh100/sources/direct-blue.mp4",
               "7461afff40b138035a5aef647a0049bebdfe9582ca5ff4fd318fc00da848b96b"),
}


def delivery(work: Path, raw: Path) -> dict:
    input_dir = work / "inputs"
    input_dir.mkdir()
    shutil.copyfile(raw, input_dir / "variant-001.mp4")
    env, log = shared.encoder(work, 8)
    print(shared.run(sys.executable, ROOT / "research/fresh100/delivery.py",
                     "--master", SOURCES["master"][0], "--decoded", input_dir, "--count", 1,
                     "--output", work / "delivery", "--work", work / "hypit", "--jobs", 1,
                     "--group-size", 1, env=env).decode(), end="", flush=True)
    manifest = json.loads((work / "delivery/delivery.json").read_text())
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    if (manifest["status"] != "complete" or manifest["variant_count"] != 1
            or manifest["hypit_local_operations"] != 6 or manifest["hypit_external_provider_requests"]
            or manifest["variants"][0]["source_sha256"] != shared.sha(raw)
            or manifest["master"]["source_sha256"] != SOURCES["master"][1]
            or not manifest["audio"]["pcm_identical_to_source"]
            or len(manifest["hypit_builds"]) != 2
            or sum(item["operation"] == "transform" for item in calls) != 2
            or any(item["crf"] != 8 for item in calls)):
        raise ValueError("The edit is not bound to a complete high-fidelity Hypit delivery.")
    manifest["provider_video_profile"] = {"codec": "libx264", "crf": 8, "applied_calls": calls}
    return manifest


def capture(path: Path) -> dict[int, Image.Image]:
    selector = "+".join(rf"eq(n\,{n})" for n in SAMPLES)
    data = shared.run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
                      "-an", "-vf", f"select={selector}", "-fps_mode", "passthrough",
                      "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    stride = WIDTH * HEIGHT * 3
    if len(data) != len(SAMPLES) * stride:
        raise ValueError(f"Unexpected frame buffer size in {path}")
    return {n: Image.frombytes("RGB", (WIDTH, HEIGHT), data[i*stride:(i+1)*stride])
            for i, n in enumerate(SAMPLES)}


def contact(path: Path, title: str, frames: dict[str, dict[int, Image.Image]],
            indices: tuple[int, ...], box: tuple[int, int, int, int] | None = None) -> None:
    width, gap, margin = 334, 12, 24
    source_width, source_height = (WIDTH, HEIGHT) if box is None else (box[2]-box[0], box[3]-box[1])
    tile_height = round(width * source_height / source_width)
    step = tile_height + 37
    sheet = Image.new("RGB", (margin * 2 + width * 4 + gap * 3, 117 + len(indices) * step), "#101a20")
    draw = ImageDraw.Draw(sheet)
    heading = shared.font(36, True)
    label = shared.font(21, True)
    numbers = shared.font(16)
    draw.rounded_rectangle((24, 20, 40, 56), 4, fill=SWATCH)
    draw.text((55, 15), title, font=heading, fill="#edf6f4")
    caption = "同一母版、上轮交付、本轮交付和独立直出，以 24 fps 的整数帧抽取。"
    if box is not None:
        caption = "四路使用相同像素坐标裁切。独立直出的机位和车身细节可另看整片。"
    draw.text((25, 62), caption, font=numbers, fill="#a9bac2")
    for i, (role, role_name) in enumerate(shared.ROLES):
        x = margin + i * (width + gap)
        draw.text((x, 88), role_name, font=label, fill="#ace9de" if role == "after" else "#dee9ed")
    for i, index in enumerate(indices):
        top = 119 + i * step
        draw.text((margin, top), f"{index/FPS:.2f} 秒  /  第 {index} 帧", font=numbers, fill="#bad3e6")
        for j, (role, _) in enumerate(shared.ROLES):
            x = margin + j * (width + gap)
            image = frames[role][index]
            if box is not None:
                image = image.crop(box)
            sheet.paste(image.resize((width, tile_height), Image.Resampling.LANCZOS), (x, top+25))
    sheet.save(path, quality=95, optimize=True)


def write_page(staging: Path, payload: dict) -> None:
    page = BASE_PATH.with_name("present.html").read_text()
    replacements = (
        ("三色车漆精修", "蓝车机盖精修"),
        ("同一母版的车漆修复。独立 H3 直出保留作对照。",
         "同一母版四路对比。重点看 4.58–4.83 秒的机盖高光。"),
        ('<div class="tabs" role="tablist" aria-label="选择车漆"></div>',
         '<div class="tabs" hidden style="display:none"></div>'),
        ("上一轮车漆版本", "上一轮高保真交付"),
        ("本轮精修候选", "本轮机盖精修"),
        ("展开精确同帧图", "展开四路整帧图"),
        ('<img id="contact" width="1600" height="1228"',
         '<img id="contact"'),
        ("</main>", """  <details class="fig" open><summary>机盖局部放大 · 五个精确时点</summary>
    <a href="frames/hood-zoom.jpg" target="_blank" rel="noopener"><img src="frames/hood-zoom.jpg" alt="五个时点的机盖局部，包含四路同帧对照"></a>
  </details>
  <details class="fig"><summary>查看玻璃和近轮细节</summary>
    <a href="frames/guard-zoom.jpg" target="_blank" rel="noopener"><img src="frames/guard-zoom.jpg" alt="车窗和近轮的三个四路局部对照"></a>
  </details>
</main>"""),
    )
    for old, new in replacements:
        if old not in page:
            raise ValueError(f"Shared preview changed unexpectedly: {old[:80]}")
        page = page.replace(old, new)
    if page.count("__MANIFEST__") != 1:
        raise ValueError("Shared preview data placeholder is invalid.")
    (staging / "index.html").write_text(page.replace("__MANIFEST__", json.dumps(payload, ensure_ascii=False)))


def assemble(staging: Path, work: Path, manifest: dict) -> dict:
    (staging / "media").mkdir()
    (staging / "frames").mkdir()
    originals = {role: path for role, (path, _) in SOURCES.items()}
    originals["after"] = work / "delivery/variants/variant-001.mp4"
    records, frames, clips = {}, {}, []
    for role, _ in shared.ROLES:
        location = f"media/{role}.mp4"
        output = staging / location
        shutil.copyfile(originals[role], output)
        records[role] = {"file": location, **shared.layout(output)}
        frames[role] = capture(output)
        clips.append(output)
    pcm = records["master"]["pcm48k_sha256"]
    if (records["before"]["pcm48k_sha256"] != pcm or records["after"]["pcm48k_sha256"] != pcm
            or records["after"]["file_sha256"] != manifest["variants"][0]["file_sha256"]
            or any(records[role]["file_sha256"] != expected for role, (_, expected) in SOURCES.items())):
        raise ValueError("The staged source copy or protected original audio differs.")
    comparison = "media/blue-comparison.mp4"
    composite = shared.four_way(clips, staging / comparison, work / "comparison-overlay.png",
                               "蓝车机盖精修", SWATCH)
    if composite["pcm48k_sha256"] != pcm:
        raise ValueError("Four-way comparison altered the common master sound.")
    evidence = {
        "contact": "frames/whole-same-time.jpg",
        "hood_zoom": "frames/hood-zoom.jpg",
        "guard_zoom": "frames/guard-zoom.jpg",
    }
    contact(staging / evidence["contact"], "蓝车机盖精修｜四路整帧", frames, SAMPLES)
    contact(staging / evidence["hood_zoom"], "机盖高光｜同秒局部放大", frames, SAMPLES, HOOD_BOX)
    contact(staging / evidence["guard_zoom"], "玻璃与近轮｜同秒局部放大", frames, GUARD_FRAMES, GUARD_BOX)
    payload = {
        "master": records["master"],
        "video": {"fps": FPS, "frames": FRAMES},
        "sample_frames": SAMPLES,
        "guard_frames": GUARD_FRAMES,
        "hood_crop_xyxy": HOOD_BOX,
        "guard_crop_xyxy": GUARD_BOX,
        "colors": [{
            "id": "blue", "label": "钴蓝", "swatch": SWATCH,
            "clips": {role: info for role, info in records.items() if role != "master"},
            "comparison": comparison, "comparison_receipt": composite,
            **evidence,
            "comparison_image_sha256": {item: shared.sha(staging / location)
                                        for item, location in evidence.items()},
        }],
        "hypit": {
            "builds": manifest["hypit_builds"],
            "local_operations": manifest["hypit_local_operations"],
            "external_requests": manifest["hypit_external_provider_requests"],
            "wall_s": manifest["local_wall_s"],
            "pcm_matches_source": manifest["audio"]["pcm_identical_to_source"],
            "provider_video_profile": manifest["provider_video_profile"],
            "raw_edit_sha256": manifest["variants"][0]["source_sha256"],
        },
    }
    write_page(staging, payload)
    shared.save(staging / "presentation.json", payload)
    shared.save(staging / "hypit-delivery.json", manifest)
    (staging / ".gitignore").write_text("*\n")
    return payload


def zip_bundle(bundle: Path, path: Path) -> dict:
    items = [p for p in sorted(bundle.rglob("*")) if p.is_file() and p.name != ".gitignore"]
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for item in items:
            archive.write(item, item.relative_to(bundle))
    with ZipFile(path) as archive:
        if (archive.testzip() is not None or len(items) != len(archive.namelist())
                or any(hashlib.sha256(archive.read(item.relative_to(bundle).as_posix())).hexdigest()
                       != shared.sha(item) for item in items)):
            raise ValueError("Offline ZIP failed its byte-for-byte verification.")
    return {"file": path.name, "file_sha256": shared.sha(path), "files": len(items), "bytes": path.stat().st_size}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=WORK / "selected/blue.mp4")
    cli.add_argument("--work", type=Path, default=WORK / "presentation")
    cli.add_argument("--bundle", type=Path, default=ROOT / ".research-archive/legacy-demos/automotive-ad-blue-hood-demo")
    cli.add_argument("--receipt", type=Path)
    args = cli.parse_args()
    raw, work, bundle = [value.expanduser().resolve() for value in (args.raw, args.work, args.bundle)]
    if not raw.is_file():
        cli.error(f"Missing selected repair: {raw}")
    if work.exists() or bundle.exists():
        cli.error("Use new --work and --bundle paths to keep the previous presentation intact.")
    for role, (path, expected) in SOURCES.items():
        if not path.is_file() or shared.sha(path) != expected:
            raise ValueError(f"Frozen {role} file did not match the registered comparison.")
    work.mkdir(parents=True)
    manifest = delivery(work, raw)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".blue-hood-stage-", dir=bundle.parent))
    try:
        payload = assemble(staging, work, manifest)
        payload["offline_zip"] = zip_bundle(staging, work / "automotive-ad-blue-hood-demo.zip")
        staging.rename(bundle)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    shared.save(work / "present-receipt.json", payload)
    if args.receipt:
        shared.save(args.receipt, payload)
    print(json.dumps({"workbench": str(bundle), "hypit": payload["hypit"], "zip": payload["offline_zip"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
