"""ModelArts-side, resumable six-second Ref2VA research graph."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib import parse, request

DEPLOY = Path.home() / "work/minimax-h3-deployment"
ROOT = Path.home() / "work/h3-studio-native-ad"
MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    temp = path.with_suffix(".part")
    temp.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    os.replace(temp, path)


def processes():
    return tuple((DEPLOY / "runtime" / f"worker-{i}.pid").read_text().strip() for i in range(1, 5))


def client(port):
    def http(path, payload=None, *, binary=False):
        data = None if payload is None else json.dumps(payload).encode()
        url = f"http://127.0.0.1:{port}" + path
        req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with request.urlopen(req, timeout=40) as response:
            return response.read() if binary else json.load(response)
    return http


def find_graph(http, task, prefix):
    queue = http("/queue")
    rows = queue["queue_running"] + queue["queue_pending"]
    rows += [value["prompt"] for value in http("/history?max_items=128").values()]
    found = {
        row[1] for row in rows if isinstance(row, list) and len(row) >= 4
        and ((isinstance(row[3], dict) and row[3].get("h3_local_task_id") == task)
             or (isinstance(row[2], dict) and row[2].get("16", {}).get("inputs", {}).get("filename_prefix") == prefix))
    }
    if len(found) > 1:
        raise RuntimeError("Duplicate H3 graphs for one bound edit")
    return next(iter(found), None)


def submit(http, job, task, prefix, worker, state, reference, anchor):
    sys.path.insert(0, str(DEPLOY / "h3_bridge"))
    from bridge import make_workflow, validate
    from conditioning import prepare_assets, stage_assets

    content = [{"type": "text", "text": state["prompt"]}]
    if anchor:
        content.append({"type": "image_url", "role": "reference_image", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(anchor).decode(),
        }})
    content.append({"type": "video_url", "role": "reference_video", "video_url": {
        "url": "data:video/mp4;base64," + base64.b64encode(reference).decode(),
    }})
    spec = validate({
        "model": "MiniMax-H3", "duration": 6, "resolution": "native", "ratio": "16:9",
        "local_options": {"preset": "custom", "ratio": "16:9", "width": 384, "height": 256,
                          "steps": 4, "seed": str(state["seed"])},
        "content": content,
    })
    staging = job / "staged"
    staging.mkdir(exist_ok=True)
    staged = stage_assets(spec["assets"], staging)
    video_asset = next(item for item in staged if item["role"] == "reference_video")
    spec["assets"] = prepare_assets(staged, staging, DEPLOY / f"instances/worker-{worker}/input", scope=task)
    graph = make_workflow(spec, task)
    nodes = graph["prompt"]
    if nodes["7"]["class_type"] != "MiniMaxH3ReferenceToVideo" or nodes["1"]["inputs"]["unet_name"] != MODEL:
        raise RuntimeError("Unexpected reference-conditioning graph or model")
    nodes["16"]["inputs"]["filename_prefix"] = prefix
    graph["number"] = 1_000_000_000
    until = time.monotonic() + 130
    while time.monotonic() < until:
        queue = http("/queue")
        if not queue["queue_running"] and not queue["queue_pending"]:
            break
        time.sleep(2)
    else:
        raise TimeoutError(f"Worker {worker} never became idle")
    write(job / "intent.json", {
        "start": time.time(), "processes": processes(), "binding": state,
        "conditioned_reference_sha256": video_asset["sha256"],
        "conditioned_reference_seconds": video_asset["duration"],
    })
    return http("/prompt", graph)["prompt_id"]


def remote(payload):
    task = uuid.UUID(payload["task"]).hex
    worker = int(payload["worker"])
    if worker not in (2, 3, 4):
        raise ValueError("Research edits use available worker slots 2–4")
    http = client(8187 + worker)
    reference = base64.b64decode(payload["reference"], validate=True)
    anchor = base64.b64decode(payload["anchor"], validate=True) if payload.get("anchor") else None
    state = {
        "worker": worker, "seed": int(payload["seed"]), "prompt": payload["prompt"],
        "reference_sha256": sha(reference), "anchor_sha256": sha(anchor) if anchor else None,
    }
    job = ROOT / task
    job.mkdir(exist_ok=True, parents=True, mode=0o700)
    prefix = f"h3-ad-native-edit/{task}/shot"
    with (job / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt, target = job / "receipt.json", job / "video.mp4"
        intent, accepted = job / "intent.json", job / "accepted.json"
        if intent.exists() and json.loads(intent.read_text())["binding"] != state:
            raise ValueError("Research edit identifier is bound to different inputs")
        if receipt.is_file():
            result, data = json.loads(receipt.read_text()), target.read_bytes()
            if result["video_sha256"] != sha(data):
                raise ValueError("Research edit artifact fingerprint differs")
            return {**result, "video": base64.b64encode(data).decode()}
        if accepted.exists():
            graph_id = json.loads(accepted.read_text())["prompt_id"]
        elif intent.exists():
            graph_id = find_graph(http, task, prefix)
            if not graph_id:
                raise RuntimeError("Ambiguous submission; refusing to generate a duplicate graph")
        else:
            with (ROOT / f"worker-{worker}-submit.lock").open("a") as slot:
                fcntl.flock(slot, fcntl.LOCK_EX)
                graph_id = submit(http, job, task, prefix, worker, state, reference, anchor)
        write(accepted, {"prompt_id": graph_id})
        until = time.monotonic() + 230
        while time.monotonic() < until:
            done = http("/history/" + graph_id).get(graph_id)
            if done:
                break
            time.sleep(1.7)
        else:
            raise TimeoutError(f"Still waiting for existing graph {graph_id}")
        if not done["status"]["completed"]:
            errors = [str(item[1].get("exception_message", ""))[:500] for item in done["status"]["messages"]
                      if item[0] == "execution_error"]
            raise RuntimeError(f"Native H3 edit failed for {graph_id}: {errors}")
        nodes = done["prompt"][2]
        wire = nodes["7"]["inputs"].get("ref_videos.ref_video_0")
        if not wire or nodes[wire[0]]["class_type"] != "GetVideoComponents":
            raise RuntimeError("Completed H3 edit did not execute its reference video input")
        files = [
            item for group in done["outputs"]["16"].values() if isinstance(group, list)
            for item in group if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
        ]
        if len(files) != 1 or files[0]["subfolder"] != f"h3-ad-native-edit/{task}":
            raise RuntimeError("Completed H3 edit did not return one MP4 in its task directory")
        data = http("/view?" + parse.urlencode({k: files[0][k] for k in ("filename", "subfolder", "type")}), binary=True)
        record = json.loads(intent.read_text())
        result = {
            **state, "model": MODEL, "provider": "ModelArts", "graph_count": 1,
            "prompt_id": graph_id, "task": task, "steps": 4, "requested_seconds": 6,
            "video_sha256": sha(data), "queued_when_idle": True,
            "service_pids_unchanged": tuple(record["processes"]) == processes(),
            "elapsed_seconds": round(time.time() - record["start"], 3),
            "conditioned_reference_sha256": record["conditioned_reference_sha256"],
            "conditioned_reference_seconds": record["conditioned_reference_seconds"],
        }
        write(target, data)
        write(receipt, result)
        return {**result, "video": base64.b64encode(data).decode()}
