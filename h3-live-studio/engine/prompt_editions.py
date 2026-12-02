"""Render five temporal edits of a real H3 master in two screen layouts and five markets."""

import hashlib
import json
import math
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from order_quality import evaluate_order

from .modelarts import save
from .prompt_batch import HERE, sha

FF = [
    "ffmpeg",
    "-nostdin",
    "-v",
    "error",
    "-xerror",
    "-y",
    "-threads",
    "2",
    "-filter_threads",
    "1",
    "-filter_complex_threads",
    "1",
]


def command(args, data=None, timeout=200):
    run = subprocess.run(
        [str(k) for k in args],
        input=data,
        check=False,
        capture_output=True,
        timeout=timeout,
    )
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[-700:] or "媒体处理失败")
    return run.stdout


def probe(file):
    return json.loads(
        command(["ffprobe", "-v", "error", "-of", "json", "-show_streams", file])
    )["streams"]


def pcm(file):
    return command(
        FF
        + [
            "-i",
            file,
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ]
    )


def video_frames(file):
    out = command(
        FF
        + [
            "-i",
            file,
            "-map",
            "0:v",
            "-an",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ]
    )
    return [
        line.rsplit(b",", 1)[1].strip()
        for line in out.splitlines()
        if not line.startswith(b"#")
    ]


def create_edit(master, cache, row, master_frames, master_pcm):
    ident = row["edit"]
    target, sound = cache / f"edit-{ident}.mkv", cache / f"sound-{ident}.m4a"
    ranges = row["source_ranges"]
    filters = []
    pads = ["[0:v]"]
    if len(ranges) > 1:
        pads = [f"[src{i}]" for i in range(len(ranges))]
        filters.append(f"[0:v]split={len(ranges)}" + "".join(pads))
    for i, (a, b) in enumerate(ranges):
        filters.append(
            f"{pads[i]}trim=start_frame={a * 24}:end_frame={b * 24},setpts=PTS-STARTPTS[v{i}]"
        )
    joined = "".join(f"[v{i}]" for i in range(len(ranges)))
    filters.append(joined + f"concat=n={len(ranges)}:v=1:a=0[out]")
    command(
        FF
        + [
            "-i",
            master,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            target,
        ]
    )
    expected_frames = [f for a, b in ranges for f in master_frames[a * 24 : b * 24]]
    if video_frames(target) != expected_frames:
        raise RuntimeError("无损剪辑与登记的原片帧段不符")
    chunks = b"".join(master_pcm[a * 48000 * 4 : b * 48000 * 4] for a, b in ranges)
    if len(chunks) != row["seconds"] * 48000 * 4:
        raise RuntimeError("母版音轨不足以覆盖订单的原声区间")
    command(
        FF
        + [
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            sound,
        ],
        chunks,
    )
    return target, sound, hashlib.sha256(pcm(sound)).hexdigest()


def verify_picture(file, edit, viewport):
    x, y, w, h = viewport
    # Physically compare every encoded viewport against the unscaled losslessly checked cut.
    # The hash covers every decoded pixel, including copy outside the preserved viewport.
    graph = (
        f"[0:v]crop={w}:{h}:{x}:{y},setsar=1,settb=1/24,setpts=N[v];"
        f"[1:v]scale={w}:{h}:flags=lanczos,setsar=1,settb=1/24,setpts=N[r];"
        "[v][r]psnr=shortest=1[comparison]"
    )
    args = [
        *FF,
        "-v",
        "info",
        "-i",
        file,
        "-i",
        edit,
        "-filter_complex",
        graph,
        "-map",
        "[comparison]",
        "-an",
        "-f",
        "null",
        "-",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "rawvideo",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-hash",
        "sha256",
        "-f",
        "hash",
        "pipe:1",
    ]
    run = subprocess.run(
        [str(s) for s in args], check=False, capture_output=True, timeout=150
    )
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[-650:])
    found = re.search(rb"average:(inf|[\d.]+) min:(inf|[\d.]+)", run.stderr)
    digest = re.search(rb"SHA256=([0-9a-f]{64})", run.stdout)
    if not (found and digest):
        raise RuntimeError("逐帧画面对照未返回完整结果")
    mean, low = (float(v) for v in found.groups())
    if mean < 32 or low < 28:
        raise RuntimeError(
            f"成片主体区域与选定母版区间偏差过大：{mean:.1f}/{low:.1f} dB"
        )
    return (
        digest[1].decode(),
        round(mean, 2) if math.isfinite(mean) else "exact",
        round(low, 2) if math.isfinite(low) else "exact",
    )


def edition(row, plate, refs, work, master_sha):
    folder = work / "variants"
    cache = work / "edit-cache"
    file = folder / (row["id"] + ".mp4")
    checkpoint = cache / (row["id"] + ".json")
    if file.is_file() and checkpoint.is_file():
        done = json.loads(checkpoint.read_text())
        if (
            done["file_sha256"] == sha(file)
            and done["facts"]["master_sha256"] == master_sha
            and done["source_ranges"] == row["source_ranges"]
        ):
            return done
    edit, sound, sound_sha = refs[row["edit"]]
    x, y, w, h = plate["viewport"]
    graph = (
        f"[0:v]scale={w}:{h}:flags=lanczos,setsar=1,pad={row['width']}:{row['height']}:{x}:{y}[pic];"
        "[pic][1:v]overlay=x=0:y=0:format=yuv420[out]"
    )
    # static-image inputs are extended by the overlay filter until the primary image stream ends
    temp = folder / (row["id"] + ".part.mp4")
    command(
        FF
        + [
            "-i",
            edit,
            "-i",
            cache / (row["id"] + ".png"),
            "-i",
            sound,
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            temp,
        ]
    )
    streams = probe(temp)
    video = next(s for s in streams if s["codec_type"] == "video")
    audios = [s for s in streams if s["codec_type"] == "audio"]
    rate = video["avg_frame_rate"].split("/")
    picture, mean, low = verify_picture(temp, edit, plate["viewport"])
    finished_pcm = hashlib.sha256(pcm(temp)).hexdigest()
    facts = {
        "width": video["width"],
        "height": video["height"],
        "fps": int(rate[0]) / int(rate[1]),
        "seconds": float(video["duration"]),
        "frames": int(video["nb_frames"]),
        "audio_streams": len(audios),
        "master_sha256": master_sha,
        "video_source_sha256": master_sha,
        "source_ranges": row["source_ranges"],
        "audio_ranges": row["source_ranges"],
        "audio_verified": finished_pcm == sound_sha,
        "audio_pcm_sha256": finished_pcm,
        "viewport_psnr_db": mean,
        "viewport_min_frame_psnr_db": low,
        **plate,
    }
    quality = evaluate_order(row, facts)
    if not quality["technical_pass"]:
        raise RuntimeError(
            "订单技术核验失败："
            + ", ".join(c["key"] for c in quality["checks"] if c["status"] == "fail")
        )
    done = {
        **row,
        "file": "variants/" + file.name,
        "file_sha256": sha(temp),
        "picture_sha256": picture,
        "facts": facts,
        "quality": quality,
    }
    temp.replace(file)
    save(checkpoint, done)
    return done


def render_editions(work, meta, rows, py, font, emit):
    start = time.monotonic()
    cache = work / "edit-cache"
    cache.mkdir(exist_ok=True)
    (work / "variants").mkdir(exist_ok=True)
    master = work / "master.mp4"
    frames = video_frames(master)
    if len(frames) != 360:
        raise RuntimeError(f"原 H3 的十五秒母版应有 360 帧，实际 {len(frames)} 帧")
    raw = pcm(master)
    plates = json.loads(
        command([py, HERE / "prompt_plate.py", cache, font], json.dumps(rows).encode())
    )
    refs = {}
    for row in rows:
        if row["edit"] not in refs:
            refs[row["edit"]] = create_edit(master, cache, row, frames, raw)
    emit(
        "rendering", "原片剪辑已逐帧核对，开始导出订单。", completed=0, total=len(rows)
    )
    variants = []
    with ThreadPoolExecutor(3) as pool:
        for done in pool.map(
            lambda row: edition(
                row, plates[row["id"]], refs, work, meta["video_sha256"]
            ),
            rows,
        ):
            variants.append(done)
            emit(
                "rendering",
                f"派生版 {len(variants)}/{len(rows)} 已核验画面和原声。",
                completed=len(variants),
                total=len(rows),
                variant_id=done["id"],
            )
    save(
        work / "render-times.json",
        {"local_render_and_verify_seconds": round(time.monotonic() - start, 3)},
    )
    return variants
