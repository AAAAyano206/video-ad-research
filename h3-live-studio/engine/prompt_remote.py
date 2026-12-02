"""ModelArts-side ledger for a single text-to-video graph on a resident H3 worker."""

import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib import parse, request

BASE = "http://127.0.0.1:8188"
DEPLOY = Path.home() / "work/minimax-h3-deployment"
ROOT = Path.home() / "work/h3-studio-prompt-jobs"
MODEL = "minimax_h3_fl2va_int8_convrot.safetensors"


def http(path, body=None, binary=False):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    with request.urlopen(req, timeout=35) as response:
        return response.read() if binary else json.load(response)


def save(file, payload):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False))
    os.replace(temp, file)


def identify_graph(rows, job_id):
    wanted = f"h3-prompt50/{job_id}/master"
    hits = set()
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) < 4:
            continue
        graph, tags = row[2], row[3]
        prefix = (
            graph.get("16", {}).get("inputs", {}).get("filename_prefix")
            if isinstance(graph, dict)
            else None
        )
        tagged = isinstance(tags, dict) and tags.get("h3_local_task_id") == job_id
        if tagged or prefix == wanted:
            hits.add(row[1])
    if len(hits) > 1:
        raise RuntimeError("同一任务存在多份作业回执，请核查远端记录。")
    return next(iter(hits), None)


def match_queue_or_history(job_id):
    # A dropped POST acknowledgement can still leave a live or completed graph.
    queue = http("/queue")
    rows = list(queue["queue_running"]) + list(queue["queue_pending"])
    rows += [item["prompt"] for item in http("/history?max_items=128").values()]
    return identify_graph(rows, job_id)


def service_pids():
    return [
        (DEPLOY / "runtime" / f"worker-{n}.pid").read_text().strip()
        for n in range(1, 5)
    ]


def execute(spec):
    sys.path.insert(0, str(DEPLOY / "h3_bridge"))
    from bridge import make_workflow, validate

    ident = str(uuid.UUID(spec["id"]))
    job = ROOT / ident
    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    bound = {"id": ident, "prompt": spec["prompt"], "seed": spec["seed"]}
    seconds = spec.get("seconds", 15)
    if type(seconds) is not int or seconds not in (6, 15):
        raise ValueError("原 H3 母版支持 6 秒镜头或 15 秒连续片")
    if (
        not isinstance(bound["prompt"], str)
        or not 1 <= len(bound["prompt"].strip()) <= 1200
    ):
        raise ValueError("无效的母版提示词")
    if type(bound["seed"]) is not int or not 0 <= bound["seed"] <= 2147483647:
        raise ValueError("无效的种子")
    with (job / "request.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = job / "request.json"
        if binding.exists() and json.loads(binding.read_text()) != bound:
            raise ValueError("同一批次已绑定另一份母版请求")
        save(binding, bound)
        receipt = job / "accepted.json"
        intent = job / "intent.json"
        if receipt.exists():
            pid = json.loads(receipt.read_text())["prompt_id"]
        elif intent.exists():
            pid = match_queue_or_history(ident)
            if not pid:
                raise RuntimeError(
                    "提交确认丢失且队列尚无匹配记录，保留原任务，避免重复消耗 NPU"
                )
            save(receipt, {"prompt_id": pid})
        else:
            queue = http("/queue")
            if queue["queue_running"] or queue["queue_pending"]:
                return {"state": "waiting"}
            body = validate(
                {
                    "model": "MiniMax-H3",
                    "content": [{"type": "text", "text": bound["prompt"]}],
                    "duration": seconds,
                    "ratio": "16:9",
                    "resolution": "native",
                    "local_options": {
                        "preset": "custom",
                        "ratio": "16:9",
                        "width": 384,
                        "height": 256,
                        "steps": 4,
                        "seed": str(bound["seed"]),
                    },
                }
            )
            workflow = make_workflow(body, ident)
            workflow["prompt"]["16"]["inputs"]["filename_prefix"] = (
                f"h3-prompt50/{ident}/master"
            )
            workflow["number"] = 1000000000
            if workflow["prompt"]["1"]["inputs"]["unet_name"] != MODEL:
                raise RuntimeError("当前工作流未绑定原 H3 权重")
            save(job / "workflow.json", workflow)
            save(intent, {"epoch": time.time(), "service_pids": service_pids()})
            result = http("/prompt", workflow)
            pid = result["prompt_id"]
            save(receipt, {"prompt_id": pid})
        done = http("/history/" + pid).get(pid)
        if not done:
            return {"state": "generating", "prompt_id": pid}
        if not done["status"]["completed"]:
            raise RuntimeError("原 H3 作业失败，服务回执标记未完成：" + pid)
        media = [
            m
            for group in done["outputs"]["16"].values()
            if isinstance(group, list)
            for m in group
            if isinstance(m, dict) and m.get("filename", "").endswith(".mp4")
        ]
        if len(media) != 1 or media[0]["subfolder"] != f"h3-prompt50/{ident}":
            raise RuntimeError("H3 输出与作业不匹配")
        args = {key: media[0][key] for key in ("filename", "subfolder", "type")}
        native = job / "master.mp4"
        if not native.is_file():
            data = http("/view?" + parse.urlencode(args), binary=True)
            temp = job / "master.part"
            temp.write_bytes(data)
            os.replace(temp, native)
        if spec["action"] == "video":
            return native.read_bytes()
        meta = job / "result.json"
        if not meta.is_file():
            submitted = json.loads(intent.read_text())
            save(
                meta,
                {
                    "state": "completed",
                    "provider": "ModelArts",
                    "model": MODEL,
                    "prompt_id": pid,
                    "prompt": bound["prompt"],
                    "seed": bound["seed"],
                    "seconds": seconds,
                    "steps": 4,
                    "width": 384,
                    "height": 256,
                    "video_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                    "graph_count": 1,
                    "queue_observed_empty": True,
                    "service_pids_unchanged": submitted["service_pids"]
                    == service_pids(),
                    "remote_elapsed_seconds": round(
                        time.time() - submitted["epoch"], 3
                    ),
                },
            )
        result = json.loads(meta.read_text())
        if result["seconds"] != seconds:
            raise ValueError("同一母版任务已绑定不同的时长")
        return result
