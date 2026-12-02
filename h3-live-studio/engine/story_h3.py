"""Run two bounded H3 Ref2VA comparisons against the same complete master.

Run from h3-live-studio: python -m engine.story_h3 master.mp4 proof-directory
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib import parse, request

DEPLOY = Path.home() / "work/minimax-h3-deployment"
WORKER = 3
BASE = "http://127.0.0.1:8190"
ROOT = Path.home() / "work/h3-studio-story-pilot"
CHECKPOINT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
SAMPLES = (0.5, 4, 8, 12.5, 14.5)
SEED = 26001
STORY = (
    "Use <Video 1> as the full fifteen-second choreography and camera reference. "
    "Create the same single, uninterrupted shot. A car remains parked, stationary, wheels still, "
    "while the camera moves slowly from a rear three-quarter angle along the driver's side "
    "to a true side profile at the end. Keep the original direction, timing, smooth motion, framing "
    "and one-car composition. Do not introduce any cut, person, titles, or visible logos."
)
CASES = {
    "red-pickup-coast": (
        "Throughout the entire video replace the car with one bright red four-door pickup truck, "
        "with a visible separate open cargo bed and a tall cab. Change the environment to a concrete "
        "coastal turnout overlooking the blue sea, with the ocean horizon clearly visible behind "
        "the truck. Use the reference solely for story, timing and camera. Replace its body type, paint and setting."
    ),
    "white-suv-showroom": (
        "Throughout the entire video replace the car with one pearl white tall SUV with an enclosed "
        "rear cargo area, upright roof and raised body. Change the environment to the inside of a modern "
        "showroom, with a polished floor, a visibly enclosed ceiling and large windows. "
        "Use the reference solely for story, timing and camera. Replace its body type, paint and setting."
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(target, data):
    if not isinstance(data, bytes):
        data = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    temporary = target.with_suffix(".part")
    temporary.write_bytes(data)
    os.replace(temporary, target)


def http(path, payload=None, *, binary=False):
    data = None if payload is None else json.dumps(payload).encode()
    req = request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=35) as response:
        return response.read() if binary else json.load(response)


def worker_processes():
    return tuple((DEPLOY / "runtime" / f"worker-{i}.pid").read_text().strip() for i in range(1, 5))


def recovered_graph(task, prefix):
    queue = http("/queue")
    rows = queue["queue_running"] + queue["queue_pending"]
    rows += [value["prompt"] for value in http("/history?max_items=128").values()]
    result = set()
    for row in rows:
        if not isinstance(row, list) or len(row) < 4:
            continue
        graph, tags = row[2:4]
        tagged = isinstance(tags, dict) and tags.get("h3_local_task_id") == task
        graph_prefix = graph.get("16", {}).get("inputs", {}).get("filename_prefix") if isinstance(graph, dict) else None
        if tagged or graph_prefix == prefix:
            result.add(row[1])
    if len(result) > 1:
        raise RuntimeError(f"More than one graph recorded for research task {task}")
    return next(iter(result), None)


def submit_graph(job, task, prefix, case, reference):
    sys.path.insert(0, str(DEPLOY / "h3_bridge"))
    from bridge import make_workflow, validate
    from conditioning import prepare_assets, stage_assets

    prompt = STORY + " " + CASES[case]
    body = {
        "model": "MiniMax-H3",
        "duration": 15,
        "resolution": "native",
        "ratio": "16:9",
        "local_options": {
            "preset": "custom", "ratio": "16:9", "width": 384, "height": 256,
            "steps": 4, "seed": str(SEED),
        },
        "content": [
            {"type": "text", "text": prompt},
            {"type": "video_url", "role": "reference_video", "video_url": {
                "url": "data:video/mp4;base64," + base64.b64encode(reference).decode(),
            }},
        ],
    }
    spec = validate(body)
    staging = job / "staged"
    staging.mkdir(exist_ok=True)
    staged = stage_assets(spec["assets"], staging)
    spec["assets"] = prepare_assets(staged, staging, DEPLOY / f"instances/worker-{WORKER}/input", scope=task)
    graph = make_workflow(spec, task)
    nodes = graph["prompt"]
    if nodes["7"]["class_type"] != "MiniMaxH3ReferenceToVideo" or nodes["1"]["inputs"]["unet_name"] != CHECKPOINT:
        raise RuntimeError("Production service reported an unexpected H3 checkpoint or conditioning node")
    nodes["16"]["inputs"]["filename_prefix"] = prefix
    graph["number"] = 1_000_000_000
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        queue = http("/queue")
        if not queue["queue_running"] and not queue["queue_pending"]:
            break
        time.sleep(2)
    else:
        raise TimeoutError("No idle worker slot within the research wait")
    write_atomic(job / "intent.json", {
        "start": time.time(), "processes": worker_processes(), "source_sha256": digest(reference),
        "conditioned_reference_sha256": staged[0]["sha256"], "conditioned_reference_seconds": staged[0]["duration"],
        "prompt": prompt,
    })
    return http("/prompt", graph)["prompt_id"]


def remote_execute(payload):
    task = uuid.UUID(payload["task"]).hex
    case = payload["case"]
    if case not in CASES:
        raise ValueError("Unknown H3 condition")
    reference = base64.b64decode(payload["reference"], validate=True)
    job = ROOT / task
    job.mkdir(exist_ok=True, parents=True, mode=0o700)
    prefix = f"h3-story-ref2va/{task}/{case}"
    with (job / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt, target = job / "receipt.json", job / "video.mp4"
        intent, accepted = job / "intent.json", job / "accepted.json"
        if intent.exists() and json.loads(intent.read_text())["source_sha256"] != digest(reference):
            raise ValueError("Research task identifier is bound to another reference")
        if receipt.is_file():
            result = json.loads(receipt.read_text())
            video = target.read_bytes()
            if result["case"] != case or digest(video) != result["video_sha256"]:
                raise ValueError("Stored H3 artifact and request disagree")
            return {**result, "video": base64.b64encode(video).decode()}
        if accepted.is_file():
            graph_id = json.loads(accepted.read_text())["prompt_id"]
        elif intent.is_file():
            graph_id = recovered_graph(task, prefix)
            if not graph_id:
                raise RuntimeError("Submission acknowledgement absent; retaining task to prevent duplicates")
        else:
            graph_id = submit_graph(job, task, prefix, case, reference)
        write_atomic(accepted, {"prompt_id": graph_id})
        deadline = time.monotonic() + 220
        while time.monotonic() < deadline:
            done = http("/history/" + graph_id).get(graph_id)
            if done:
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"Waiting for existing task {graph_id}; repeat the same research command")
        if not done["status"]["completed"]:
            signals = [m[1].get("exception_message", "")[:500] for m in done["status"].get("messages", [])
                       if m[0] == "execution_error"]
            raise RuntimeError("H3 graph failed: " + str(signals))
        graph = done["prompt"][2]
        reference_wire = graph["7"]["inputs"].get("ref_videos.ref_video_0")
        if not reference_wire or graph[reference_wire[0]]["class_type"] != "GetVideoComponents":
            raise RuntimeError("Executed graph lacks reference video conditioning")
        record = json.loads(intent.read_text())
        files = [m for group in done["outputs"]["16"].values() if isinstance(group, list) for m in group
                 if isinstance(m, dict) and m.get("filename", "").endswith(".mp4")]
        if len(files) != 1 or files[0]["subfolder"] != f"h3-story-ref2va/{task}":
            raise RuntimeError("H3 did not produce one MP4 in the research prefix")
        video = http("/view?" + parse.urlencode({k: files[0][k] for k in ("filename", "subfolder", "type")}),
                     binary=True)
        write_atomic(target, video)
        result = {
            "case": case, "seed": SEED, "steps": 4, "seconds": 15, "width": 384, "height": 256,
            "provider": "ModelArts", "model": CHECKPOINT, "prompt_id": graph_id, "research_task": task,
            "prompt": record["prompt"], "source_sha256": record["source_sha256"],
            "conditioned_reference_sha256": record["conditioned_reference_sha256"],
            "conditioned_reference_seconds": record["conditioned_reference_seconds"],
            "video_sha256": digest(video), "queued_when_idle": True, "graph_count": 1,
            "service_pids_unchanged": tuple(record["processes"]) == worker_processes(),
            "submit_to_fetch_seconds": round(time.time() - record["start"], 3),
        }
        write_atomic(receipt, result)
        return {**result, "video": base64.b64encode(video).decode()}


def run(master, out):
    from .modelarts import ssh_argv

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        reference = Path(scratch) / "reference.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(master), "-map", "0:v:0",
                        "-t", "15", "-c:v", "copy", "-movflags", "+faststart", str(reference)], check=True)
        data = reference.read_bytes()
    master_sha = digest(master.read_bytes())
    preflight = out / "preflight.json"
    if preflight.exists() and json.loads(preflight.read_text())["master_sha256"] != master_sha:
        raise ValueError("The research directory already holds evidence for another master")
    write_atomic(preflight, {
        "master_sha256": master_sha, "source_sha256": digest(data), "sample_times": SAMPLES,
        "cases": CASES, "story": STORY, "seed": SEED,
    })
    bootstrap = (
        "import json,sys;envelope=json.load(sys.stdin);ns={};"
        "exec(compile(envelope['code'],'story_h3.py','exec'),ns);"
        "print(json.dumps(ns['remote_execute'](envelope['request'])))"
    )
    command = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -c ' + shlex.quote(bootstrap)
    results = []
    for case in CASES:
        print(case, "starting", flush=True)
        payload = {
            "case": case,
            "task": str(uuid.uuid5(uuid.NAMESPACE_URL, "h3-story-ref2va/v1/" + master_sha + "/" + case)),
            "reference": base64.b64encode(data).decode(),
        }
        response = subprocess.run([*ssh_argv(), command],
                                  input=json.dumps({"code": Path(__file__).read_text(), "request": payload}).encode(),
                                  capture_output=True, timeout=400)
        if response.returncode:
            raise RuntimeError(response.stderr.decode(errors="replace")[-1500:])
        record = json.loads(response.stdout)
        video = base64.b64decode(record.pop("video"), validate=True)
        if digest(video) != record["video_sha256"]:
            raise ValueError("Downloaded H3 artifact digest differs from remote receipt")
        write_atomic(out / f"{case}.mp4", video)
        results.append(record)
        write_atomic(out / "receipts.json", results)
        print(case, record["submit_to_fetch_seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.master, args.output)
