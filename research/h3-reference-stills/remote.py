"""Execute one scoped image-conditioned H3 Ref2VA reference job on ModelArts."""

import base64
import fcntl
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from urllib import parse


FLOOR_BYTES = 55 * 1024**3
TURBO = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
REFERENCE_ROOT = Path.home() / "work/h3-studio-reference-stills"


def process_fingerprint():
    result = []
    for pid in processes():
        fields = (Path("/proc") / pid / "stat").read_text().rsplit(")", 1)[1].split()
        result.append((pid, fields[19]))
    return tuple(result)


def worker_memory(http, fingerprint, worker):
    pid = fingerprint[worker - 1][0]
    devices = (2*(worker-1), 2*(worker-1)+1)
    affinity = f"ASCEND_RT_VISIBLE_DEVICES={devices[0]},{devices[1]}".encode()
    environ = (Path("/proc") / pid / "environ").read_bytes().split(b"\0")
    if affinity not in environ:
        raise RuntimeError("The selected worker does not own the expected device pair")
    smi = subprocess.check_output(["npu-smi", "info"], encoding="utf-8", timeout=10)
    package, health = -1, None
    physical, resident = {}, set()
    for line in smi.splitlines():
        hardware = re.match(r"^\|\s*(\d+)\s+Ascend\w*\s*\|\s*(\S+)", line)
        if hardware:
            package, health = int(hardware[1]), hardware[2]
        chip = re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*([\dA-Fa-f:.]+)\s*\|.*\s(\d+)\s*/\s*(\d+)\s*\|$", line)
        if chip and package == worker-1 and health == "OK" and int(chip[2]) in devices:
            physical[int(chip[2])] = (int(chip[5])-int(chip[4])) * 1024**2
        process = re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", line)
        if process and int(process[1]) == worker-1 and process[3] == pid:
            resident.add(int(process[2]))
    api = [int(device["vram_free"]) for device in http("/system_stats")["devices"]]
    queue = http("/queue")
    if set(physical) != set(devices) or resident != {0, 1} or len(api) != 2:
        raise RuntimeError("Physical/API mapping is not verified for both devices")
    if min(*physical.values(), *api) < FLOOR_BYTES:
        raise RuntimeError(f"Worker {worker} failed the 55 GiB per-device physical/API preflight")
    if queue["queue_running"] or queue["queue_pending"] or process_fingerprint() != fingerprint:
        raise RuntimeError("Worker queue or service process identity changed before dispatch")
    return {"physical_devices": list(devices), "physical_free_bytes": [physical[i] for i in devices],
            "minimum_free_bytes_per_device": FLOOR_BYTES, "api_free_bytes": api,
            "queue_running": 0, "queue_pending": 0, "service_process_identity_verified": True}


def schema_targets(http):
    node = http("/object_info/MiniMaxH3ReferenceToVideo")["MiniMaxH3ReferenceToVideo"]
    image = http("/object_info/SaveImage")["SaveImage"]
    if "ref_images" not in node["input"]["optional"] or "images" not in image["input"]["required"]:
        raise RuntimeError("The expected native image-reference and still-output schemas changed")


def build(folder, task, state, images, prefix, worker):
    sys.path.insert(0, str(DEPLOY / "h3_bridge"))
    from bridge import make_workflow, validate
    from conditioning import prepare_assets, stage_assets

    content = [{"type": "text", "text": state["prompt"]}]
    content.extend({"type": "image_url", "role": "reference_image", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(image).decode()}} for image in images)
    spec = validate({
        "model": "MiniMax-H3", "duration": 6, "resolution": "native", "ratio": "16:9",
        "local_options": {"preset": "custom", "ratio": "16:9", "width": 384, "height": 256,
                          "steps": 4, "seed": str(state["seed"])},
        "content": content,
    })
    stage = folder / "staged"
    stage.mkdir(exist_ok=True)
    assets = stage_assets(spec["assets"], stage)
    if [(asset["role"], asset["sha256"]) for asset in assets] != [("reference_image", sha(image)) for image in images]:
        raise ValueError("Reference input did not survive media validation unchanged")
    spec["assets"] = prepare_assets(assets, stage, DEPLOY / f"instances/worker-{worker}/input", scope=task)
    graph = make_workflow(spec, task)
    nodes = graph["prompt"]
    seventh = nodes["7"]["inputs"]
    references = [seventh.get(f"ref_images.ref_image_{index}") for index in range(len(images))]
    if (nodes["1"]["inputs"]["unet_name"] != MODEL or nodes["6"]["inputs"]["lora_name"] != TURBO
            or nodes["7"]["class_type"] != "MiniMaxH3ReferenceToVideo"
            or any(not ref or nodes[ref[0]]["class_type"] != "LoadImage" for ref in references)
            or any(key.startswith("ref_videos") for key in seventh)
            or nodes["17"]["inputs"]["image"] != ["13", 0]):
        raise ValueError("The request is not wired to the original H3 Ref2VA image-conditioned route")
    if state["mode"] == "png":
        nodes["17"]["inputs"].update(batch_index=state["extract_frame"], length=1)
        nodes["16"] = {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": prefix}}
        for idx in ("14", "15", "18"):
            nodes.pop(idx, None)
    else:
        nodes["16"]["inputs"]["filename_prefix"] = prefix
    graph["number"] = 1_000_000_000
    return graph, {"frames": seventh["length"], "width": seventh["width"], "height": seventh["height"],
                   "steps": 4, "lora": TURBO, "model": MODEL, "decoded_output": state["mode"],
                   "reference_input": state.get("anchor_kind", "one mother PNG, no reference video")}


def scoped_reference(payload):
    task = uuid.UUID(payload["task"]).hex
    source = base64.b64decode(payload["source"], validate=True)
    state = payload["state"]
    secondary = base64.b64decode(payload["secondary"], validate=True) if "secondary" in payload else None
    images = (source,) if secondary is None else (source, secondary)
    worker = state.get("worker", 4)
    if (any(not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) > 512*1024 for image in images)
            or sha(source) != state["anchor_sha256"]
            or (sha(secondary) if secondary is not None else None) != state.get("secondary_reference_sha256")
            or state["mode"] not in ("png", "mp4")
            or state["extract_frame"] != 48 or worker not in (2, 4)):
        raise ValueError("Expected the verified source PNG and a single two-second reference frame")
    http = client(8187 + worker)
    folder = REFERENCE_ROOT / task
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    prefix = f"h3-reference-stills/{task}/reference"
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding, intent, accepted = (folder / f"{i}.json" for i in ("state", "intent", "accepted"))
        receipt, output = folder / "receipt.json", folder / f"reference.{state['mode']}"
        if binding.is_file() and json.loads(binding.read_text()) != state:
            raise ValueError("Reference task is already bound to different inputs")
        write(binding, state)
        if receipt.is_file():
            result, data = json.loads(receipt.read_text()), output.read_bytes()
            if result.get("output_sha256") != sha(data):
                raise ValueError("Stored H3 reference bytes no longer match their receipt")
            return {"receipt": result, "data": base64.b64encode(data).decode()}
        if accepted.is_file():
            ident = json.loads(accepted.read_text())["prompt_id"]
        elif intent.is_file():
            ident = find_graph(http, task, prefix)
            if not ident:
                raise RuntimeError("Submission state is unresolved; avoiding a duplicate original H3 job")
        else:
            ROOT.mkdir(exist_ok=True, parents=True, mode=0o700)
            with (ROOT / f"worker-{worker}-submit.lock").open("a") as slot:
                fcntl.flock(slot, fcntl.LOCK_EX)
                before = process_fingerprint()
                schema_targets(http)
                graph, spec = build(folder, task, state, images, prefix, worker)
                preflight = worker_memory(http, before, worker)
                write(folder / "graph.json", graph)
                write(intent, {"started": time.time(), "processes": before, "memory": preflight, "spec": spec})
                ident = http("/prompt", graph)["prompt_id"]
        write(accepted, {"prompt_id": ident})
        until = time.monotonic() + 260
        while time.monotonic() < until:
            history = http("/history/" + ident).get(ident)
            if history is not None:
                break
            time.sleep(1.0)
        else:
            raise TimeoutError("Waiting for the already-bound H3 reference graph")
        if not history["status"]["completed"]:
            messages = [str(msg[1].get("exception_message", ""))[:280]
                        for msg in history["status"].get("messages", []) if msg[0] == "execution_error"]
            return {"failure": {"prompt_id": ident, "state": state, "errors": messages,
                               "worker": worker, "completed": False}}
        if history["prompt"][2] != json.loads((folder / "graph.json").read_text())["prompt"]:
            raise RuntimeError("ModelArts completed a different graph from the scoped submission")
        media = [item for group in history["outputs"]["16"].values() if isinstance(group, list)
                 for item in group if isinstance(item, dict) and item.get("filename", "").endswith("."+state["mode"])]
        if len(media) != 1 or media[0].get("subfolder") != f"h3-reference-stills/{task}":
            raise RuntimeError("The scoped native reference did not produce exactly one output file")
        data = http("/view?" + parse.urlencode({k: media[0][k] for k in ("filename", "subfolder", "type")} ), binary=True)
        prior = json.loads(intent.read_text())
        timing = {kind: detail["timestamp"] for kind, detail in history["status"].get("messages", [])
                  if kind in ("execution_start", "execution_success") and "timestamp" in detail}
        seconds = None
        if set(timing) == {"execution_start", "execution_success"}:
            seconds = (timing["execution_success"] - timing["execution_start"]) / 1000
        result = {**state, **prior["spec"], "worker": worker, "task": task, "prompt_id": ident,
                  "provider": "ModelArts", "completed": True, "graph_count": 1,
                  "graph_sha256": sha(json.dumps(history["prompt"][2], sort_keys=True).encode()),
                  "output_sha256": sha(data), "graph_execution_seconds": seconds,
                  "elapsed_seconds_including_queue_and_transfer": round(time.time()-prior["started"], 3),
                  "preflight": prior["memory"], "production_processes_unchanged":
                  [list(i) for i in process_fingerprint()] == prior["processes"]}
        if not result["production_processes_unchanged"]:
            raise RuntimeError("Resident service identity changed across the run")
        write(output, data)
        write(receipt, result)
        return {"receipt": result, "data": base64.b64encode(data).decode()}
