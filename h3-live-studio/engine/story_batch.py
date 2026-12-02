"""Render attribute combinations against one automotive camera timeline."""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from .modelarts import save
from .prompt_archive import package
from .prompt_batch import get_master, normalize, sha

ASSETS = Path(__file__).with_name("story_assets")
VISUAL = ASSETS / "visual"
VEHICLES = {"coupe": "双门轿跑", "suv": "SUV", "pickup": "皮卡", "wagon": "旅行车", "sedan": "四门轿车"}
PAINTS = {"blue": "深蓝", "red": "赛车红", "silver": "银灰", "green": "墨绿", "black": "曜石黑"}
ENVIRONMENTS = {"studio": "室内展厅", "coast": "海岸停车台"}
WIDTH, HEIGHT, FPS, SECONDS = 960, 640, 24, 15
BEATS = [
    {"start": 0, "end": 3, "label": "从车尾斜侧开场", "description": "车辆停驻，机位从车尾斜侧开始。"},
    {"start": 3, "end": 12, "label": "沿驾驶员侧缓慢绕拍", "description": "单镜头沿车侧持续移行，逐步展示轮廓。"},
    {"start": 12, "end": 15, "label": "以车侧轮廓收尾", "description": "摄影机以接近侧面的角度结束，车辆依然停驻。"},
]
TEMPLATE_CAMERA = [
    {"time": 0.0, "azimuth": 38.0},
    {"time": 3.0, "azimuth": 49.0},
    {"time": 8.0, "azimuth": 71.0},
    {"time": 12.0, "azimuth": 89.0},
    {"time": 15.0, "azimuth": 94.0},
]


def plan(count):
    normalize({"count": count, "prompt": "汽车"})
    # Put adjacent variants in the two environments so the first two form a direct control.
    combos = product(VEHICLES.items(), PAINTS.items(), ENVIRONMENTS.items())
    return [
        {
            "index": i, "id": f"variant-{i:03d}", "vehicle": car[1], "vehicle_id": car[0],
            "paint": finish[1], "paint_id": finish[0],
            "environment": scene[1], "environment_id": scene[0],
            "title": f"{car[1]} / {finish[1]} / {scene[1]}",
            "width": WIDTH, "height": HEIGHT, "fps": FPS, "seconds": SECONDS,
            "source_ranges": [[0, SECONDS]], "audio_ranges": [[0, SECONDS]],
        }
        for i, (car, finish, scene) in enumerate(combos, 1) if i <= count
    ]


def execute(argv, **kwargs):
    return subprocess.run(argv, check=True, capture_output=True, **kwargs).stdout


def prepare_renderer():
    for command in ("node", "ffmpeg", "ffprobe"):
        if not shutil.which(command):
            raise RuntimeError(f"画面派生需要 {command}，已做好样批可离线回放。")
    if not (VISUAL / "node_modules/three/package.json").is_file() or not (
        VISUAL / "node_modules/playwright-core/package.json"
    ).is_file():
        raise RuntimeError("请在 engine/story_assets/visual 运行 npm ci 安装本机渲染组件。")
    sources = [VISUAL / name for name in (
        "render.mjs", "scene.mjs", "studio-look.mjs", "coast-look.mjs", "realcar-track.mjs",
        "realcar-light.mjs", "realcar-reflection.mjs", "delivery-set.mjs", "render.html", "package-lock.json",
    )]
    sources += [VISUAL / "models" / f"{key}.glb" for key in VEHICLES]
    sources += [VISUAL / "environments" / "studio-light.hdr"]
    sources += [VISUAL / "environments" / f"{key}.{ext}" for key in ENVIRONMENTS for ext in ("json", "hdr", "jpg")]
    sources += [VISUAL / "environments" / f"{key}-{kind}.jpg" for key in ENVIRONMENTS for kind in ("ground", "normal")]
    for source in sources:
        if not source.is_file():
            raise RuntimeError(f"画面素材缺失：{source.name}")
    return hashlib.sha256("".join(sha(source) for source in sources).encode()).hexdigest()


def render_pictures(root, recipe, camera, rows, emit, *, width=WIDTH, height=HEIGHT):
    raw = root / f"pictures-{recipe[:16]}"
    raw.mkdir(exist_ok=True)
    missing = [dict(row, target=f'{row["id"]}.h264') for row in rows if not (raw / f'{row["id"]}.h264').is_file()]
    if not missing:
        return raw
    spec = raw / "spec.json"
    save(spec, {"width": width, "height": height, "fps": FPS, "seconds": SECONDS, "camera": camera, "rows": missing})
    with (raw / "render.log").open("w") as log:
        cmd = ["node", str(VISUAL / "render.mjs"), str(spec)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True) as process:
            for line in process.stdout:
                event = json.loads(line)
                done = sum((raw / f'{row["id"]}.h264').is_file() for row in rows)
                emit("rendering", f"已完成画面渲染 {done}/{len(rows)} 条。", done=done, total=len(rows), variant=event["id"])
            if process.wait():
                detail = (raw / "render.log").read_text().splitlines()[-14:]
                raise RuntimeError("写实画面渲染失败。 " + "\n".join(detail)[-850:])
    return raw

def storyboard(source_bytes_hash):
    profile = ASSETS / "camera-reference.json"
    camera = TEMPLATE_CAMERA
    measured = False
    if profile.is_file():
        reference = json.loads(profile.read_text())
        flipped = reference.get("camera_front_left", {})
        if source_bytes_hash == flipped.get("master_sha256"):
            camera = flipped["camera"]
            measured = True
        elif source_bytes_hash in reference["master_sha256"]:
            camera = reference["camera"]
            measured = True
    return {
        "title": "停驻车辆的连续绕拍",
        "summary": "从车尾斜侧开始，沿驾驶员一侧绕拍，以车身侧面收束。",
        "beats": BEATS,
        "camera": camera,
        "source": "master_review" if measured else "shared_template",
        "timeline_verified": measured,
        "master_sha256": source_bytes_hash,
    }


def audio_fingerprint(path):
    # Hash the complete decoded PCM so muxing discrepancies are measurable.
    output = execute([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-c:a", "pcm_s16le",
        "-f", "hash", "-hash", "sha256", "-",
    ], timeout=15)
    return output.decode().strip().partition("=")[2]


def inspect_video(path):
    report = execute([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,duration", "-of", "json", str(path),
    ], timeout=20)
    return json.loads(report)["streams"][0]


def picture_fingerprint(path):
    return execute([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-pix_fmt", "yuv420p",
        "-f", "hash", "-hash", "sha256", "-",
    ], timeout=20).decode().strip().partition("=")[2]


def render_variant(row, root, raw, camera_file, master_audio, cache_source):
    output = root / "variants" / (row["id"] + ".mp4")
    receipt = output.with_suffix(".json")
    if output.exists() and receipt.exists():
        record = json.loads(receipt.read_text())
        if record["facts"]["render_recipe"] == cache_source and record["file_sha256"] == sha(output):
            return record
    partial = output.with_suffix(".part.mp4")
    picture = raw / (row["id"] + ".h264")
    execute([
        "ffmpeg", "-y", "-v", "error", "-r", str(FPS), "-i", str(picture),
        "-i", str(root / "master.mp4"), "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-movflags", "+faststart", str(partial),
    ], timeout=60)
    image = inspect_video(partial)
    frames = int(image.get("nb_read_frames", 0))
    media_ok = (image["width"], image["height"], image["r_frame_rate"], frames) == (
        WIDTH, HEIGHT, f"{FPS}/1", FPS * SECONDS,
    ) and abs(float(image["duration"]) - SECONDS) < 1 / FPS
    audio = audio_fingerprint(partial)
    audio_ok = audio == master_audio
    if not media_ok or not audio_ok:
        raise RuntimeError(f"{row['title']}未通过画幅、帧数或完整原声核验。")
    picture = picture_fingerprint(partial)
    partial.replace(output)
    record = {
        **row, "file": output.relative_to(root).as_posix(), "file_sha256": sha(output),
        "picture_sha256": picture,
        "facts": {
            "frames": frames, "audio_pcm_sha256": audio, "camera_sha256": sha(camera_file),
            "renderer": "Three.js / WebCodecs", "render_recipe": cache_source,
        },
        "quality": {
            "technical_pass": True, "business_status": "pending_review",
            "checks": [
                {"key": "media", "status": "pass", "detail": f"{frames} 帧，15 秒完整解码。"},
                {"key": "camera", "status": "pass", "detail": "使用同一份连续镜头轨迹。"},
                {"key": "audio", "status": "pass", "detail": "与母版全轨解码声音一致。"},
                {"key": "appearance", "status": "review", "detail": "车身和材质由公开授权资产及实拍环境渲染，商品身份与业务画质待审。"},
            ],
        },
    }
    save(receipt, record)
    return record


def run_story_batch(work, options, emit):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    settings = {**normalize(options), "version": 2}
    with (work / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = work / "batch-options.json"
        if binding.is_file() and json.loads(binding.read_text()) != settings:
            raise ValueError("任务号已绑定不同母版参数。")
        save(binding, settings)
        renderer_digest = prepare_renderer()
        master = get_master(work, settings, emit)
        emit("master_ready", "原 H3 母版已回传，可以先播放。", prompt_id=master["prompt_id"])
        start = time.monotonic()
        story = storyboard(master["video_sha256"])
        camera = work / "story-camera.json"
        save(camera, story["camera"])
        (work / "variants").mkdir(exist_ok=True)
        master_audio = audio_fingerprint(work / "master.mp4")
        recipe = hashlib.sha256(
            ":".join([master["video_sha256"], sha(camera), renderer_digest, f"{WIDTH}x{HEIGHT}", "3"]).encode()
        ).hexdigest()
        rows = plan(settings["count"])
        emit("rendering", "已绑定统一剧情，开始绘制车型、车漆和环境。", done=0, total=len(rows))
        raw = render_pictures(work, recipe, story["camera"], rows, emit)
        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(render_variant, row, work, raw, camera, master_audio, recipe) for row in rows]
            ready = []
            for job in as_completed(jobs):
                ready.append(job.result())
                emit("rendering", f"已渲染并核验 {len(ready)}/{len(rows)} 条。", done=len(ready), total=len(rows))
        variants = sorted(ready, key=lambda row: row["index"])
        unique = len({row["picture_sha256"] for row in variants})
        if unique != len(variants):
            raise RuntimeError("成片仍有相同画面，请核查车型、材质或环境是否正确绑定。")
        manifest = {
            **settings, "platform": master["provider"], "model": master["model"],
            "master": "master.mp4", "master_sha256": master["video_sha256"], "master_seconds": SECONDS,
            "h3_requests": master["graph_count"], "variant_h3_requests": 0,
            "camera_interpolation": "monotone_cubic_between_master_anchors",
            "render_look": "captured_studio_light",
            "credits": ["车身：vinish.dev，CC BY 4.0。重新着色。", "环境：Poly Haven，CC0。摄影环境重采样并用于反射。"],
            "prompt_id": master["prompt_id"], "story": story,
            "local_render_seconds": round(time.monotonic() - start, 3),
            "technical_pass": len(variants), "unique_pictures": unique, "variants": variants,
        }
        save(work / "manifest.json", manifest)
        bundle = package(work, manifest)
        return {"master": work / "master.mp4", "manifest": work / "manifest.json", "video": work / variants[0]["file"], "bundle": bundle}
