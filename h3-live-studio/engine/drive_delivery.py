"""Export one original-H3 commercial and fifty moving-car scene variations."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from .modelarts import save
from .prompt_batch import sha
from .story_batch import (
    FPS, SECONDS, VISUAL, audio_fingerprint, execute, picture_fingerprint,
    plan, prepare_renderer, render_pictures,
)

STUDIO = Path(__file__).resolve().parents[1]
EVIDENCE = STUDIO / "evidence" / "delivery50"
TRACK = STUDIO / "evidence" / "realcar-refine" / "camera-track.json"
WIDTH, HEIGHT, COUNT = 1280, 720, 50
BEATS = [
    {"start": 0, "end": 4, "label": "从正面迎来"},
    {"start": 4, "end": 9, "label": "车辆左转，镜头跟上"},
    {"start": 9, "end": 12, "label": "掠过驾驶员侧面"},
    {"start": 12, "end": 15, "label": "行至斜后方收尾"},
]
MASTER_FINISH = "原 H3 画面裁至 16:9 并放大，减弱高饱和黄色眩光，完整原声沿用。720p 是交付画幅。"


def driving_plan():
    rows = []
    for row in plan(COUNT):
        street = row["environment_id"] == "studio"
        environment = "城市街道" if street else "海岸车道"
        rows.append({
            **row, "environment_id": "street" if street else "coast", "environment": environment,
            "title": f"{row['vehicle']} / {row['paint']} / {environment}",
            "width": WIDTH, "height": HEIGHT, "motion": "delivery",
        })
    return rows


def inspect_delivery(path):
    content = json.loads(execute([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,channels",
        "-of", "json", str(path),
    ], timeout=40))
    video, audio = content["streams"]
    expected = ("video", "h264", WIDTH, HEIGHT, f"{FPS}/1", FPS * SECONDS)
    actual = (video["codec_type"], video["codec_name"], video["width"], video["height"],
              video["avg_frame_rate"], int(video["nb_read_frames"]))
    if (actual != expected or abs(float(video["duration"]) - SECONDS) > .001
            or audio["codec_type"] != "audio" or audio["codec_name"] != "aac"
            or audio["channels"] != 2 or abs(float(audio["duration"]) - SECONDS) >= 1 / FPS):
        raise RuntimeError(f"音画规格或实际帧数校验失败：{path.name} {content['streams']}")
    return int(video["nb_read_frames"])


def write_highlight_grade(target):
    # Reduce the yellow flashes in the native clip while preserving neutral paint.
    def smooth(low, high, value):
        fraction = max(0, min(1, (value - low) / (high - low)))
        return fraction * fraction * (3 - 2 * fraction)

    size = 33
    with target.open("w") as output:
        output.write(f"LUT_3D_SIZE {size}\n")
        for blue in range(size):
            for green in range(size):
                for red in range(size):
                    r, g, b = (value / (size - 1) for value in (red, green, blue))
                    lightness = .2126 * r + .7152 * g + .0722 * b
                    yellow = smooth(.10, .48, min(r, g) - b) * smooth(.40, .76, min(r, g))
                    yellow *= 1 - smooth(.13, .31, abs(r - g))
                    values = [(value + (lightness - value) * .83 * yellow) * (1 - .34 * yellow)
                              for value in (r, g, b)]
                    output.write(" ".join(f"{value:.6f}" for value in values) + "\n")


def write_master(work, original, receipt, audio):
    target = work / "master.mp4"
    partial = work / "master.part.mp4"
    write_highlight_grade(work / "master-grade.cube")
    execute([
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror", "-i", str(original),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", "lut3d=master-grade.cube,crop=iw:iw*9/16,scale=1280:720:flags=lanczos,setsar=1",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", str(partial),
    ], timeout=60, cwd=work)
    frames = inspect_delivery(partial)
    if audio_fingerprint(partial) != audio:
        raise RuntimeError("交付母版与原 H3 音轨不一致")
    partial.replace(target)
    save(work / "master-receipt.json", {
        **receipt, "delivery_video_sha256": sha(target), "delivery_frames": frames,
        "delivery_native_resolution": False, "delivery_transformation": MASTER_FINISH,
    })
    return frames


def finish_variant(row, work, raw, master_audio, recipe):
    target = work / "variants" / (row["id"] + ".mp4")
    receipt = target.with_suffix(".json")
    if receipt.is_file() and target.is_file():
        record = json.loads(receipt.read_text())
        if record["facts"]["render_recipe"] == recipe and record["file_sha256"] == sha(target):
            return record

    partial = target.with_suffix(".part.mp4")
    picture = raw / (row["id"] + ".h264")
    execute([
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror", "-r", str(FPS), "-i", str(picture),
        "-i", str(work / "master.mp4"), "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-movflags", "+faststart", str(partial),
    ], timeout=45)
    frames = inspect_delivery(partial)
    audio = audio_fingerprint(partial)
    if audio != master_audio:
        raise RuntimeError(f"{row['id']} 的原声与母版不同")
    fingerprint = picture_fingerprint(partial)
    partial.replace(target)
    record = {
        **row, "file": target.relative_to(work).as_posix(), "file_sha256": sha(target),
        "picture_sha256": fingerprint,
        "facts": {
            "frames": frames, "audio_pcm_sha256": audio, "render_recipe": recipe,
            "camera_sha256": sha(work / "story-camera.json"),
        },
        "quality": {"technical_pass": True, "business_status": "pending_review"},
    }
    save(receipt, record)
    return record


def package_delivery(work, manifest):
    template = (EVIDENCE / "index.html").read_text()
    marker = "__DELIVERY_DATA__"
    if template.count(marker) != 1:
        raise RuntimeError("离线播放器缺少唯一清单占位")
    embedded = json.dumps(manifest, ensure_ascii=False).replace("<", r"\u003c")
    save(work / "index.html", template.replace(marker, embedded).encode())
    save(work / "NOTICE.md", (EVIDENCE / "NOTICE.md").read_bytes())
    paths = ["master.mp4", "master-receipt.json", "manifest.json", "story-camera.json", "index.html", "NOTICE.md"]
    paths.extend(row["file"] for row in manifest["variants"])
    output = work / "batch.zip"
    staged = work / "batch.part.zip"
    with ZipFile(staged, "w", ZIP_STORED) as archive:
        for name in paths:
            archive.write(work / name, name)
    with ZipFile(staged) as archive:
        if archive.testzip():
            raise RuntimeError("离线交付包 CRC 校验失败")
    staged.replace(output)
    return output


def build(source, work, emit):
    source, work = Path(source).resolve(), Path(work).resolve()
    original = source / "master.mp4"
    receipt = json.loads((source / "master-receipt.json").read_text())
    if receipt["graph_count"] != 1 or receipt["video_sha256"] != sha(original):
        raise ValueError("输入须来自单作业的完整原 H3 母版")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic()
        asset_digest = prepare_renderer()
        street_assets = [VISUAL / "environments" / ("street." + ext) for ext in ("hdr", "jpg", "json")]
        recipe = hashlib.sha256(":".join([
            asset_digest, *(sha(file) for file in street_assets), sha(TRACK), sha(Path(__file__)),
            receipt["video_sha256"], f"{WIDTH}x{HEIGHT}",
        ]).encode()).hexdigest()
        audio = audio_fingerprint(original)
        master_frames = write_master(work, original, receipt, audio)
        camera = json.loads(TRACK.read_text())
        save(work / "story-camera.json", camera)
        rows = driving_plan()
        (work / "variants").mkdir(exist_ok=True)
        preview = time.monotonic()
        raw = render_pictures(work, recipe, camera, rows, emit, width=WIDTH, height=HEIGHT)
        render_seconds = time.monotonic() - preview
        ready = []
        with ThreadPoolExecutor(max_workers=3) as workers:
            futures = [workers.submit(finish_variant, row, work, raw, audio, recipe) for row in rows]
            for job in as_completed(futures):
                ready.append(job.result())
                emit("verified", f"声音、帧数和画面核验 {len(ready)}/{COUNT} 条。", done=len(ready), total=COUNT)
        variants = sorted(ready, key=lambda row: row["index"])
        unique = len({row["picture_sha256"] for row in variants})
        if unique != COUNT:
            raise RuntimeError(f"有效不同画面只有 {unique}/{COUNT} 条")
        manifest = {
            "version": 3, "mode": "driving_ad_delivery", "count": COUNT, "total_files": COUNT + 1,
            "width": WIDTH, "height": HEIGHT, "fps": FPS, "seconds": SECONDS,
            "prompt": receipt["prompt"], "model": receipt["model"], "platform": receipt["provider"],
            "prompt_id": receipt["prompt_id"], "source_master_sha256": receipt["video_sha256"],
            "h3_requests": 1, "variant_h3_requests": 0, "master": "master.mp4",
            "master_sha256": sha(work / "master.mp4"), "master_seconds": SECONDS,
            "master_description": MASTER_FINISH,
            "master_frames": master_frames, "master_audio_pcm_sha256": audio,
            "story": {"beats": BEATS, "camera_spec": "story-camera.json",
                      "camera_sha256": sha(work / "story-camera.json"),
                      "timeline_mode": "原 H3 与变体共享剧情顺序。变体共用同一轨迹，原 H3 机位用目视比对。"},
            "technical_pass": COUNT + 1, "unique_pictures": unique,
            "local_render_seconds": round(render_seconds, 3),
            "local_video_verify_seconds": round(time.monotonic() - start, 3),
            "variants": variants,
        }
        save(work / "manifest.json", manifest)
        bundle = package_delivery(work, manifest)
        save(work / "package-receipt.json", {
            "zip_sha256": sha(bundle), "zip_size_bytes": bundle.stat().st_size, "video_files": COUNT + 1,
            "local_seconds_including_packaging": round(time.monotonic() - start, 3),
        })
        return manifest


def emit(phase, message, **details):
    print(json.dumps({"phase": phase, "message": message, **details}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Single original H3 job directory")
    cli.add_argument("work", type=Path, help="Output directory for the one-to-fifty delivery")
    args = cli.parse_args()
    build(args.source, args.work, emit)
