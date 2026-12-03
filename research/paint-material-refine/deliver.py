#!/usr/bin/env python3
"""Deliver and compare the three same-master paint edits through high-quality Hypit."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAINT = ROOT / "research/paint-retake"
BLUE = ROOT / "research/blue-hood-fix"
RUNTIME = ROOT / ".runtime"
SOURCE = RUNTIME / "fresh100/sources"
WORK = RUNTIME / "paint-material-refine/publish"
PRIOR = RUNTIME / "paint-retake/hq-presentation/delivery/variants"
PRIOR_BLUE = RUNTIME / "blue-hood-fix/presentation/delivery/variants/variant-001.mp4"
DETAIL_FRAMES = (24, 64, 104, 113, 134)
BUNDLE_NAME = "automotive-ad-paint-material-demo"

sys.path.insert(0, str(PAINT))
import present as shared
from quality import PROTOCOL, frame_boxes, read


def sources():
    protocol = read(PROTOCOL)
    previous = read(PAINT / "quality-hypit-hq.json")["colors"]
    previous_blue = read(BLUE / "qa-final.json")["candidate"]["media"]["file_sha256"]
    expected = {SOURCE / "master.mp4": protocol["source_master_sha256"]}
    expected.update({SOURCE / row["file"]: row["sha256"]
                     for row in protocol["evaluation_only_direct"].values()})
    before = {}
    for index, (color, _, _) in enumerate(shared.COLORS, 1):
        identity = f"variant-{index:03}.mp4"
        path = PRIOR_BLUE if color == "blue" else PRIOR / identity
        before[identity] = path
        expected[path] = previous_blue if color == "blue" else previous[color]["after"]["media"]["file_sha256"]
    for path, receipt in expected.items():
        if not path.is_file() or shared.sha(path) != receipt:
            raise ValueError(f"Frozen comparison file does not match its receipt: {path}")
    return before, frame_boxes(protocol)


def detail_tiles(path, snapshots):
    select = "+".join(rf"eq(n\,{frame})" for frame in DETAIL_FRAMES)
    rgb = shared.run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path,
                     "-map", "0:v:0", "-an", "-vf", "select=" + select,
                     "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    stride = shared.W * shared.H * 3
    if len(rgb) != len(DETAIL_FRAMES) * stride:
        raise ValueError(f"Missing exact-match paint detail frames: {path}")
    return [Image.frombytes("RGB", (shared.W, shared.H), rgb[i*stride:(i+1)*stride]).crop(box)
            for i, box in enumerate(snapshots)]


def detail_sheet(bundle, row, boxes):
    # Width and height stay constant while the crop follows the actual car.
    # The independent H3 clip uses a different camera, so only the three
    # same-master clips share this pixel-exact crop; it remains on the full sheet.
    box_width, box_height = 176, 72
    crops = []
    for frame in DETAIL_FRAMES:
        door, hood = (boxes[part][frame] for part in ("door", "hood"))
        center = ((min(door[0], hood[0]) + max(door[2], hood[2])) // 2,
                  (min(door[1], hood[1]) + max(door[3], hood[3])) // 2)
        left = max(0, min(shared.W - box_width, int(center[0]) - box_width // 2))
        top = max(0, min(shared.H - box_height, int(center[1]) - box_height // 2))
        crops.append((left, top, left + box_width, top + box_height))
    paths = (bundle / "media/master.mp4", bundle / row["clips"]["before"]["file"],
             bundle / row["clips"]["after"]["file"])
    tiles = [detail_tiles(path, crops) for path in paths]
    scale = (440, 180)
    margin, stride, height = 24, 456, 211
    report = Image.new("RGB", (1400, 1184), "#101a20")
    draw = ImageDraw.Draw(report)
    draw.text((margin, 15), f"{row['label']}车漆 · 同一母版局部放大", font=shared.font(36, True), fill="#edf6f3")
    draw.text((margin, 61), "每行使用同一裁切位置。看门板、肩线和机盖反光。",
              font=shared.font(19), fill="#bed1d7")
    for i, label in enumerate(("共同母版", "上一轮交付", "本轮交付")):
        draw.text((margin + i * stride, 91), label,
                  font=shared.font(23, True), fill="#a8ecdb" if i == 2 else "#d9e5e9")
    for j, frame in enumerate(DETAIL_FRAMES):
        top = 122 + j * height
        draw.text((margin, top), f"{frame/shared.FPS:.2f} 秒  ·  第 {frame} 帧", font=shared.font(17), fill="#c4dce2")
        for i, pictures in enumerate(tiles):
            report.paste(pictures[j].resize(scale, Image.Resampling.LANCZOS), (margin + i * stride, top + 25))
    target = f"frames/{row['id']}-paint-detail.jpg"
    report.save(bundle / target, quality=94, optimize=True)
    return {"file": target, "sha256": shared.sha(bundle / target), "crop_xyxy": crops}


def write_page(bundle, payload):
    page = (PAINT / "present.html").read_text()
    replacements = {
        "三色车漆精修": "三色车漆同母版对照",
        "同一母版的车漆修复。独立 H3 直出保留作对照。": "对照上一轮、本轮和独立 H3 直出，重点看漆面反光与车身细节。",
        '<div class="clock">6 秒 · 24 fps · 同一时间轴</div>':
            f'<a class="download" href="{payload["showcase"]["file"]}" target="_blank" '
            'rel="noopener">播放展示片　同一母版 · 三种车漆</a>',
        "上一轮车漆版本": "上一轮高保真交付",
        "本轮精修候选": "本轮潜空间换色",
        "</main>": '<details class="fig" open><summary>展开同一母版的车漆局部</summary>'
                   '<a id="paint-detail-open" target="_blank" rel="noopener">'
                   '<img id="paint-detail" alt="同一母版、修前、修后车漆局部"></a></details>\n</main>',
        "document.getElementById('contact').src=row.contact;":
            "document.getElementById('contact').src=row.contact;\n"
            "  link('paint-detail-open',row.paint_detail.file);\n"
            "  document.getElementById('paint-detail').src=row.paint_detail.file;",
    }
    for original, new in replacements.items():
        if original not in page:
            raise ValueError(f"Missing paint workbench template anchor: {original}")
        page = page.replace(original, new)
    if page.count("__MANIFEST__") != 1:
        raise ValueError("Invalid workbench media manifest placeholder.")
    (bundle / "index.html").write_text(page.replace("__MANIFEST__", json.dumps(payload, ensure_ascii=False)),
                                      encoding="utf-8")


def offline_zip(bundle, archive_path):
    files = [path.relative_to(bundle) for path in sorted(bundle.rglob("*"))
             if path.is_file() and path.name != ".gitignore"]
    with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in files:
            archive.write(bundle / path, path)
    with ZipFile(archive_path) as archive:
        if (archive.testzip() is not None or len(archive.namelist()) != len(files)
                or any(archive.read(path.as_posix()) != (bundle / path).read_bytes() for path in files)):
            raise ValueError("The offline package failed byte-for-byte verification.")
    return {"file": archive_path.name, "sha256": shared.sha(archive_path),
            "files": len(files), "bytes": archive_path.stat().st_size}


def showcase(bundle, work, payload):
    title = "同一母版 · 三种车漆"
    filename = "media/three-colors-showcase.mp4"
    sources = [("master", "共同母版", payload["master"]),
               *((row["id"], row["label"], row["clips"]["after"]) for row in payload["colors"])]
    clips = [bundle / record["file"] for _, _, record in sources]
    roles = shared.ROLES
    try:
        shared.ROLES = tuple((key, label) for key, label, _ in sources)
        record = shared.four_way(clips, bundle / filename, work / "showcase-overlay.png", title, "#a8ecdb")
    finally:
        shared.ROLES = roles
    if record["pcm48k_sha256"] != payload["master"]["pcm48k_sha256"]:
        raise ValueError("The showcase does not match the original audio.")
    return {"title": title, "file": filename, **record,
            "source_sha256": {key: item["file_sha256"] for key, _, item in sources}}


def deliver(candidates, work, bundle, crf):
    before, boxes = sources()
    raw = [candidates / f"{color}.mp4" for color, _, _ in shared.COLORS]
    for path in raw:
        if not path.is_file():
            raise FileNotFoundError(f"Missing selected paint variant: {path}")
    work.mkdir(parents=True)
    identity_order = tuple(before)
    for name, asset_list in (("before/variants", before.values()), ("selected", raw)):
        location = work / name
        location.mkdir(parents=True)
        for identity, path in zip(identity_order, asset_list, strict=True):
            shutil.copyfile(path, location / identity)

    master = SOURCE / "master.mp4"
    manifest = shared.hypit(work / "selected", master, work, crf=crf)
    if len(manifest["hypit_builds"]) != 2:
        raise ValueError("The mother and variant group must each have a native Hypit build.")
    variants = {row["id"]: row for row in manifest["variants"]}
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paint-material-", dir=bundle.parent) as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        payload = shared.present(master, work / "before", SOURCE, work, staging, manifest)
        payload["detail_sample_frames"] = DETAIL_FRAMES
        payload["sample_frames"] = sorted(set([*shared.SAMPLES, *DETAIL_FRAMES]))
        for index, (row, selected) in enumerate(zip(payload["colors"], raw, strict=True), 1):
            native = variants[f"variant-{index:03}"]
            if native["source_sha256"] != shared.sha(selected) or native["file_sha256"] != row["clips"]["after"]["file_sha256"]:
                raise ValueError(f"The native Hypit receipt does not bind its selected variant: {row['id']}")
            row["selected_input_sha256"] = native["source_sha256"]
            row["paint_detail"] = detail_sheet(staging, row, boxes)
        payload["showcase"] = showcase(staging, work, payload)
        write_page(staging, payload)
        shared.save(staging / "presentation.json", payload)
        package = offline_zip(staging, work / f"{BUNDLE_NAME}.zip")
        staging.rename(bundle)
    payload["offline_zip"] = package
    shared.save(work / "presentation-receipt.json", payload)
    print(f"Verified paint workbench at {bundle}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="Selected red.mp4, blue.mp4 and green.mp4.")
    parser.add_argument("--work", type=Path, default=WORK / "final")
    parser.add_argument("--bundle", type=Path, help="Optional separate workbench directory. Defaults to --work/bundle.")
    parser.add_argument("--crf", type=int, choices=range(1, 52), default=8, metavar="1–51")
    args = parser.parse_args()
    candidates, work = [path.expanduser().resolve() for path in (args.candidates, args.work)]
    bundle = args.bundle.expanduser().resolve() if args.bundle else work / "bundle"
    if bundle == work or bundle in work.parents:
        parser.error("The workbench directory cannot contain the runtime work directory.")
    if work.exists() or bundle.exists():
        parser.error("Choose new --work and --bundle destinations to preserve existing runs.")
    deliver(candidates, work, bundle, args.crf)


if __name__ == "__main__":
    main()
