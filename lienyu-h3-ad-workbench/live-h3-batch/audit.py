"""Check exact decoded outputs and compare three cold leases with one shared lease."""

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[1] / "h3-live-studio/.runtime/jobs"
RAW = HERE / "results"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def ffmpeg(path, *args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), *args, "-"]
    )


def video(path):
    data = ffmpeg(
        path, "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "framehash", "-hash", "sha256"
    )
    return [
        row.rsplit(",", 1)[-1].strip()
        for row in data.decode().splitlines()
        if not row.startswith("#")
    ]


def audio(path):
    return (
        ffmpeg(
            path, "-map", "0:a:0", "-f", "hash", "-hash", "sha256", "-c:a", "pcm_s16le"
        )
        .decode()
        .strip()
    )


def still(path):
    raw = ffmpeg(
        path,
        "-vf",
        "select=eq(n\\,72)",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
    )
    return Image.frombytes("RGB", (384, 256), raw)


def plot(warm, cold, videos, rows, path):
    im = Image.new("RGB", (1320, 635), "#eff5f4")
    draw = ImageDraw.Draw(im)

    def text(pos, s, size, color="#183641"):
        f = ImageFont.truetype(FONT, size, index=1)
        draw.text(pos, s, font=f, fill=color)

    text((32, 14), "三次逐次启动，对照一次启动连续生成", 38)
    text((32, 66), "ModelArts 原 H3    同一收尾母版、噪声和三组强度", 25)
    limit = max(cold, warm)
    for i, (title, sec, color) in enumerate(
        [("逐次启停", cold, "#456678"), ("同进程连续生成", warm, "#087b72")]
    ):
        y = 117 + i * 55
        text((32, y), title, 25)
        edge = 290 + 875 * sec / limit
        draw.rounded_rectangle((290, y, edge, y + 33), 5, fill=color)
        text((edge + 15, y), f"{sec:.1f} 秒", 24)
    for i, (path_i, row) in enumerate(zip(videos, rows, strict=True)):
        x = 32 + 424 * i
        y = 259
        text((x, y - 33), f"强度 {row['strength']:g} · 第 72 帧", 25)
        im.paste(still(path_i), (x, y))
        text((x, 532), f"画面一致 {row['rgb_matches']}/144 帧", 24)
        text((x, 569), "解码音轨" + ("一致" if row["pcm_matches"] else "发生差异"), 24)
    im.save(path, quality=94, subsampling=0)


def analyze():
    raw = json.loads((RAW / "remote.json").read_text())
    assert raw["state"] == "succeeded" and raw["worker_restored"]
    cold_jobs = json.loads((HERE / "../live-color-dose/jobs.json").read_text())
    rows, videos = [], []
    for n, case in enumerate(raw["cases"], 1):
        warm = case["receipt"]
        cold_dir = JOBS / cold_jobs[str(warm["strength"])]
        cold = json.loads((cold_dir / "modelarts.json").read_text())
        assert all(
            cold[key] == warm[key]
            for key in [
                "model",
                "seed",
                "settings",
                "scene",
                "strength",
                "input_noise_sha256",
                "input_condition_sha256",
                "edited_condition_sha256",
                "direction_sha256",
            ]
        )
        events = json.loads((cold_dir / "modelarts-events.json").read_text())
        assert events[0]["message"] == "正在核对原始条件、噪声与远端工作进程。"
        assert events[-1]["message"] == "生成完成，生产进程已恢复，开始回传新镜头。"
        candidate = RAW / f"shot-{n}.mp4"
        former = cold_dir / "h3.mp4"
        a, b = video(former), video(candidate)
        assert len(a) == len(b) == 144
        videos.append(candidate)
        rows.append(
            {
                "strength": warm["strength"],
                "cold_job_id": cold["remote_job_id"],
                "cold_prompt_id": cold["prompt_id"],
                "warm_prompt_id": warm["prompt_id"],
                "cold_remote_elapsed": events[-1]["timestamp"] - events[0]["timestamp"],
                "cold_graph_s": cold["model_seconds"],
                "warm_graph_s": warm["model_seconds"],
                "cold_file_sha256": cold["video_sha256"],
                "warm_file_sha256": warm["video_sha256"],
                "rgb_matches": sum(x == y for x, y in zip(a, b, strict=True)),
                "pcm_matches": audio(former) == audio(candidate),
            }
        )
    cold_total = sum(row["cold_remote_elapsed"] for row in rows)
    warm_total = raw["lease_path_elapsed_s"]
    assert len({row["warm_prompt_id"] for row in rows}) == 3
    score = {
        "rows": rows,
        "one_worker_lease_full_remote_s": warm_total,
        "three_leases_full_remote_s": cold_total,
        "remote_elapsed_reduction": 1 - warm_total / cold_total,
        "includes_local_composition": False,
        "worker_restored": True,
        "batch_id": (RAW / "batch-id.txt").read_text().strip(),
        "quality_scope": "paired same inputs, exact decoded RGB frame hashes and full PCM hashes per shot",
    }
    (RAW / "score.json").write_text(json.dumps(score, indent=2) + "\n")
    plot(warm_total, cold_total, videos, rows, RAW / "comparison.jpg")
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    analyze()
