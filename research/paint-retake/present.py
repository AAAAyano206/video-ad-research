#!/usr/bin/env python3
"""Build three Hypit paint retakes and their offline same-frame viewing package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = ROOT / ".runtime" / "fresh100"
FPS, FRAMES, W, H = 24, 144, 384, 256
SAMPLES = (24, 64, 104, 134)
COLORS = (("red", "深红", "#a24242"), ("blue", "钴蓝", "#527fd6"), ("green", "翡翠绿", "#509776"))
ROLES = (("master", "共同母版"), ("before", "修前"), ("after", "修后"), ("direct", "H3 直出对照"))


def run(*args: object, env: dict[str, str] | None = None) -> bytes:
    proc = subprocess.run([str(arg) for arg in args], check=False, capture_output=True, timeout=210, env=env)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} {args[1:4]} returned {proc.returncode}\n"
                           f"{proc.stderr.decode(errors='replace')[-5000:]}\n"
                           f"{proc.stdout.decode(errors='replace')[-3000:]}")
    return proc.stdout


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def layout(path: Path, width: int = W, height: int = H) -> dict:
    obj = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-of", "json", path))
    video = next(x for x in obj["streams"] if x["codec_type"] == "video")
    audio = next(x for x in obj["streams"] if x["codec_type"] == "audio")
    assert (video["width"], video["height"], video["avg_frame_rate"], video["nb_frames"]) == (
        width, height, "24/1", "144"), path
    for stream in (video, audio):
        if any(abs(float(stream[name]) - value) > 1e-6 for name, value in
               (("start_time", 0), ("duration", 6))):
            raise ValueError(f"Media clocks differ in {path}")
    pcm = run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:a:0", "-ar", 48000,
              "-ac", 2, "-c:a", "pcm_s16le", "-f", "s16le", "-")
    if len(pcm) != 6 * 48000 * 4:
        raise ValueError(f"Decoded audio span differs in {path}")
    frames = run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
                 "-fps_mode", "passthrough", "-f", "framehash", "-hash", "sha256", "-").decode()
    frame_lines = [row.split(",") for row in frames.splitlines() if row and not row.startswith("#")]
    if "#tb 0: 1/24" not in frames.splitlines() or [int(row[2]) for row in frame_lines] != list(range(FRAMES)):
        raise ValueError(f"Decoded video timestamps differ in {path}")
    return {"file_sha256": sha(path), "pcm48k_sha256": hashlib.sha256(pcm).hexdigest(),
            "frames": FRAMES, "fps": FPS, "seconds": 6, "width": width, "height": height}


def encoder(work: Path, crf: int) -> tuple[dict[str, str], Path]:
    backend = shutil.which("ffmpeg")
    if backend is None:
        raise RuntimeError("FFmpeg is required.")
    path = work / "video-profile"
    path.mkdir()
    executable = path / "ffmpeg"
    log = path / "profile-uses.jsonl"
    wrapper = (HERE / "present-ffmpeg.py").read_text()
    executable.write_text(
        f"#!{sys.executable}\n"
        + wrapper.replace("__REAL_FFMPEG__", repr(str(Path(backend).resolve())))
        .replace("__LOG_FILE__", repr(str(log)))
        .replace("__CRF__", str(crf))
    )
    executable.chmod(0o700)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join((str(path), env.get("PATH", "")))
    return env, log


def hypit(repaired: Path, master: Path, work: Path, crf: int | None) -> dict:
    env, log = encoder(work, crf) if crf is not None else (None, None)
    print(run(sys.executable, ROOT / "research" / "fresh100" / "delivery.py",
              "--master", master, "--decoded", repaired, "--count", 3,
              "--output", work / "delivery", "--work", work / "hypit", "--group-size", 3,
              "--jobs", 1, env=env).decode(), end="", flush=True)
    result = json.loads((work / "delivery" / "delivery.json").read_text())
    if (result["status"] != "complete" or result["variant_count"] != 3
            or result["hypit_external_provider_requests"] or result["hypit_local_operations"] != 12
            or not result["audio"]["pcm_identical_to_source"] or result["master"]["source_sha256"] != sha(master)):
        raise ValueError("Unexpected fresh Hypit delivery ledger.")
    if log is not None:
        calls = [json.loads(row) for row in log.read_text().splitlines()]
        if sum(c["operation"] == "transform" for c in calls) != 4 or any(c["crf"] != crf for c in calls):
            raise ValueError("Hypit FFmpeg did not use the scoped CRF for all four picture outputs.")
        result["provider_video_profile"] = {"codec": "libx264", "crf": crf, "applied_calls": calls}
    return result


def snapshots(path: Path) -> list[Image.Image]:
    pick = "+".join(rf"eq(n\,{frame})" for frame in SAMPLES)
    out = run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
              "-vf", "select=" + pick, "-fps_mode", "passthrough", "-an", "-pix_fmt", "rgb24",
              "-f", "rawvideo", "-")
    one = W * H * 3
    if len(out) != one * len(SAMPLES):
        raise ValueError(f"Could not sample all of {SAMPLES} in {path}")
    return [Image.frombytes("RGB", (W, H), out[i*one:(i+1)*one]) for i in range(len(SAMPLES))]


def font(size: int, bold: bool = False):
    paths = (
        Path("/System/Library/Fonts/STHeiti Medium.ttc" if bold else "/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold
             else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    )
    for path in paths:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size, index=0)
    raise RuntimeError("A CJK TrueType font is required to label the comparison evidence.")


def montage(path: Path, frames_by_role: list[list[Image.Image]], color: str, swatch: str) -> None:
    scale = (374, 249)
    gap, margin = 14, 24
    columns = [margin + (scale[0] + gap) * n for n in range(len(ROLES))]
    sheet = Image.new("RGB", (1600, 1228), "#101a20")
    draw = ImageDraw.Draw(sheet)
    draw.rounded_rectangle((24, 21, 42, 61), 5, fill=swatch)
    draw.text((61, 16), f"{color}车漆同帧对照", fill="#edf6f3", font=font(41, True))
    for x, (role, label) in zip(columns, ROLES, strict=True):
        draw.text((x, 75), label, fill="#a8ecdb" if role == "after" else "#d9e5e9", font=font(24, True))
    for i, frame in enumerate(SAMPLES):
        y = 115 + i * 270
        for x, pictures in zip(columns, frames_by_role, strict=True):
            sheet.paste(pictures[i].resize(scale, Image.Resampling.LANCZOS), (x, y))
        draw.rounded_rectangle((30, y + 6, 238, y + 40), 5, fill="#102329")
        draw.text((40, y + 10), f"{frame/FPS:.2f} 秒  ·  第 {frame} 帧", font=font(20, True), fill="#ffffff")
    sheet.save(path, quality=94, optimize=True)


def four_way(clips: list[Path], output: Path, overlay: Path, title: str, swatch: str) -> dict:
    ww, hh = 816, 632
    positions = ((16, 63), (416, 63), (16, 357), (416, 357))
    plate = Image.new("RGBA", (ww, hh))
    draw = ImageDraw.Draw(plate)
    draw.rectangle((0, 0, ww, 60), fill="#101a20")
    draw.rectangle((0, 320, ww, 356), fill="#101a20")
    draw.rectangle((0, 613, ww, hh), fill="#101a20")
    draw.rounded_rectangle((15, 10, 26, 34), 3, fill=swatch)
    draw.text((34, 7), f"{title}｜完整 6 秒四路对照", font=font(25, True), fill="#edf6f3")
    for i, ((x, y), (role, label)) in enumerate(zip(positions, ROLES, strict=True)):
        draw.text((x, y - 24), label, font=font(16, True), fill="#a9e9d8" if role == "after" else "#cadce3")
    plate.save(overlay)
    inputs = [verb for clip in clips for verb in ("-i", clip)] + ["-i", overlay]
    normalize = ";".join(f"[{i}:v]setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{i}]" for i in range(4))
    grid = "".join(f"[v{i}]" for i in range(4)) + "xstack=inputs=4:shortest=1:fill=0x101A20:layout="
    grid += "|".join(f"{x}_{y}" for x, y in positions)
    graph = f"{normalize};{grid},pad={ww}:{hh}:0:0:color=0x101A20[base];" \
            "[base][4:v]overlay=0:0:eof_action=repeat[out]"
    run("ffmpeg", "-nostdin", "-v", "error", *inputs, "-filter_complex_threads", 1,
        "-filter_complex", graph, "-map", "[out]", "-map", "0:a:0", "-c:v", "libx264",
        "-preset", "fast", "-crf", 16, "-pix_fmt", "yuv420p", "-c:a", "copy",
        "-movflags", "+faststart", output)
    return layout(output, ww, hh)


def present(master: Path, before: Path, direct: Path, work: Path, bundle: Path, result: dict) -> dict:
    (bundle / "media").mkdir()
    (bundle / "frames").mkdir()
    master_file = bundle / "media" / "master.mp4"
    shutil.copyfile(master, master_file)
    master_info = layout(master_file)
    master_frames = snapshots(master_file)
    payload = {
        "master": {"file": "media/master.mp4", **master_info},
        "video": {"fps": FPS, "frames": FRAMES},
        "sample_frames": list(SAMPLES),
        "colors": [],
        "hypit": {
            "builds": result["hypit_builds"],
            "local_operations": result["hypit_local_operations"],
            "external_requests": result["hypit_external_provider_requests"],
            "wall_s": result["local_wall_s"],
            "pcm_matches_source": result["audio"]["pcm_identical_to_source"],
        },
    }
    if "provider_video_profile" in result:
        payload["hypit"]["provider_video_profile"] = result["provider_video_profile"]
    for index, (key, label, swatch) in enumerate(COLORS, start=1):
        ident = f"variant-{index:03}"
        sources = {
            "before": before / "variants" / f"{ident}.mp4",
            "after": work / "delivery" / "variants" / f"{ident}.mp4",
            "direct": direct / f"direct-{key}.mp4",
        }
        record = {"id": key, "label": label, "swatch": swatch, "clips": {}}
        items, frames = [master_file], [master_frames]
        for role, source in sources.items():
            filename = f"media/{key}-{role}.mp4"
            target = bundle / filename
            shutil.copyfile(source, target)
            info = layout(target)
            if role != "direct" and info["pcm48k_sha256"] != master_info["pcm48k_sha256"]:
                raise ValueError(f"{key}-{role} changed the original master sound.")
            record["clips"][role] = {"file": filename, **info}
            items.append(target)
            frames.append(snapshots(target))
        contact = f"frames/{key}-same-time.jpg"
        montage(bundle / contact, frames, label, swatch)
        comparison = f"media/{key}-comparison.mp4"
        composed = four_way(items, bundle / comparison, work / f"{key}-overlay.png", label, swatch)
        if composed["pcm48k_sha256"] != master_info["pcm48k_sha256"]:
            raise ValueError(f"{key} comparison changed the original master sound.")
        record.update(comparison=comparison, contact=contact,
                      comparison_receipt=composed, same_time_jpg_sha256=sha(bundle / contact))
        payload["colors"].append(record)
        print(f"{key} comparison and exact same-frame images archived", flush=True)
    (bundle / "index.html").write_text(
        (HERE / "present.html").read_text().replace("__MANIFEST__", json.dumps(payload, ensure_ascii=False)))
    save(bundle / "presentation.json", payload)
    save(bundle / "hypit-delivery.json", result)
    (bundle / ".gitignore").write_text("*\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--repaired", type=Path, help="Folder containing repaired variant-001..003.mp4.")
    sources.add_argument("--files", type=Path, nargs=3, metavar="MP4", help="Repaired clips in red, blue, green order.")
    parser.add_argument("--master", type=Path, default=LAB / "sources" / "master.mp4")
    parser.add_argument("--before", type=Path, default=LAB / "material-retakes" / "delivery")
    parser.add_argument("--direct", type=Path, default=LAB / "sources")
    parser.add_argument("--work", type=Path, default=ROOT / ".runtime" / "paint-retake" / "presentation")
    parser.add_argument("--bundle", type=Path, default=ROOT / ".research-archive/legacy-demos/automotive-ad-paint-retake-demo")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--hypit-crf", type=int, choices=range(0, 24), metavar="0..23",
                        help="Optional local provider CRF for Hypit Normalize/Transform only.")
    args = parser.parse_args()
    master, before, direct, work, bundle = [
        path.expanduser().resolve() for path in
        (args.master, args.before, args.direct, args.work, args.bundle)
    ]
    input_names = [f"variant-{index:03}.mp4" for index in range(1, 4)]
    repaired = args.repaired.expanduser().resolve() if args.repaired else work / "repaired"
    repaired_paths = args.files or [repaired / name for name in input_names]
    inputs = [master] + [before / "variants" / f"variant-{index:03}.mp4" for index in range(1, 4)]
    inputs += repaired_paths
    inputs += [direct / f"direct-{key}.mp4" for key, _, _ in COLORS]
    if not all(p.is_file() for p in inputs):
        parser.error("Missing media for the comparison: " + ", ".join(str(p) for p in inputs if not p.is_file()))
    if work.exists() or bundle.exists():
        parser.error("Choose new --work and --bundle destinations to preserve earlier runs.")
    work.mkdir(parents=True)
    if args.files:
        repaired.mkdir()
        for name, path in zip(input_names, repaired_paths, strict=True):
            shutil.copyfile(path, repaired / name)
    result = hypit(repaired, master, work, args.hypit_crf)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".paint-retake-showcase-", dir=bundle.parent))
    try:
        payload = present(master, before, direct, work, staging, result)
        staging.replace(bundle)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    if args.receipt:
        save(args.receipt, payload)
    print(bundle)


if __name__ == "__main__":
    main()
