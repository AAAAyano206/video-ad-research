"""Align local job and ModelArts receipts without subtracting unlike clocks."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[1] / "h3-live-studio/.runtime/jobs"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
PHASES = [
    ("local_queue", "本地排队", "#d6a03c"),
    ("remote_before_h3", "远端准备", "#607789"),
    ("h3_graph", "H3 图执行", "#14786f"),
    ("remote_after_h3", "远端收尾及恢复", "#87aca7"),
    ("other_local_remote", "调度／轮询／回传", "#b9cbca"),
    ("after_download", "Hypit 组片／核验", "#305366"),
]


def local_time(value):
    return datetime.fromisoformat(value).timestamp()


def measure(job):
    work = JOBS / job["id"]
    proof = json.loads((work / "modelarts.json").read_text())
    remote = json.loads((work / "modelarts-events.json").read_text())
    hypit = json.loads((work / "render-receipt.json").read_text())
    assert job["status"] == "succeeded" and proof["workers_restored"]
    (accepted,) = [
        event for event in remote if event["message"] == "ModelArts H3 已接收图任务。"
    ]
    (returned,) = [event for event in job["events"] if event["stage"] == "shot_ready"]
    assert accepted["prompt_id"] == proof["prompt_id"]
    assert remote[-1]["message"] == "生成完成，生产进程已恢复，开始回传新镜头。"
    created, started, finished = (
        local_time(job[key]) for key in ("created_at", "started_at", "finished_at")
    )
    shot = local_time(returned["at"])
    reported_h3 = proof["model_seconds"]
    launch_to_graph = accepted["timestamp"] - remote[0]["timestamp"]
    after_graph = remote[-1]["timestamp"] - accepted["timestamp"] - reported_h3
    residual = shot - started - launch_to_graph - reported_h3 - after_graph
    stages = dict(
        local_queue=started - created,
        remote_before_h3=launch_to_graph,
        h3_graph=reported_h3,
        remote_after_h3=after_graph,
        other_local_remote=residual,
        after_download=finished - shot,
    )
    assert (
        min(stages.values()) >= 0
        and abs(sum(stages.values()) - (finished - created)) < 1e-5
    )
    return {
        "job_id": job["id"],
        "scene": proof["scene"],
        "strength": proof["strength"],
        "h3_prompt_id": proof["prompt_id"],
        "hypit_build_id": hypit["hypit"]["build_id"],
        "phases_s": {k: round(v, 3) for k, v in stages.items()},
        "service_s": round(finished - started, 3),
        "total_s": round(finished - created, 3),
        "h3_share_of_service": round(reported_h3 / (finished - started), 6),
        "if_only_h3_time_halved_service_gain_s": round(reported_h3 / 2, 3),
    }


def plot(rows, out):
    im = Image.new("RGB", (1350, 700), "#f0f5f4")
    draw = ImageDraw.Draw(im)

    def txt(xy, content, size=25, color="#1d3743", anchor="la"):
        draw.text(
            xy,
            content,
            font=ImageFont.truetype(FONT, size, index=1),
            fill=color,
            anchor=anchor,
        )

    txt((30, 13), "五次真实在线制作的时间花在哪里", 41)
    txt((30, 67), "第 13 轮的两笔现场任务与第 14 轮的三笔串行任务", 23)
    left, right = 300, 1230
    maximum = max(row["total_s"] for row in rows)
    step = 30
    limit = (int(maximum / step) + 1) * step
    for tick in range(0, limit + 1, step):
        x = left + (right - left) * tick / limit
        draw.line((x, 130, x, 548), fill="#ccd8d7", width=2)
        txt((x, 562), f"{tick}", 23, anchor="ma")
    txt((1261, 562), "秒", 23)
    for i, row in enumerate(rows):
        y = 147 + i * 83
        txt(
            (26, y + 4),
            f"{'开场' if row['scene'] == 'opening' else '收尾'}  强度 {row['strength']:g}",
            25,
        )
        x = left
        for key, _, color in PHASES:
            span = (right - left) * row["phases_s"][key] / limit
            if span > 1:
                draw.rectangle((x, y, x + span - 1, y + 34), fill=color)
            x += span
        txt((x + 10, y + 6), f"{row['total_s']:.1f}", 24)
    for i, (_, name, color) in enumerate(PHASES):
        x, y = 30 + 440 * (i % 3), 615 + 40 * (i // 3)
        draw.rectangle((x, y, x + 24, y + 24), fill=color)
        txt((x + 35, y - 1), name, 22)
    im.save(out / "latency.jpg", quality=95, subsampling=0)


def run(url, ids, out):
    with urlopen(f"{url.rstrip('/')}/api/jobs", timeout=10) as response:
        jobs = {job["id"]: job for job in json.load(response)["jobs"]}
    rows = [measure(jobs[job_id]) for job_id in ids]
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "rows": rows,
        "range_service_s": [
            min(r["service_s"] for r in rows),
            max(r["service_s"] for r in rows),
        ],
        "median_h3_share_of_service": median(r["h3_share_of_service"] for r in rows),
        "median_s_by_phase": {
            key: median(r["phases_s"][key] for r in rows) for key, _, _ in PHASES
        },
        "notes": [
            "local queue excluded from the H3 share denominator",
            "remote spans use only remote timestamps; the bridge is a residual, not an isolated transfer timer",
            "the H3-only gain is a counterfactual with unchanged remaining stages; no optimization ran",
        ],
    }
    (out / "receipt.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    plot(rows, out)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.url, json.loads(args.jobs.read_text()), args.out)
