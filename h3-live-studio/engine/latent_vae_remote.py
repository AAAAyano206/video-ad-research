"""Run stock MiniMax H3 video VAE nodes on a resident ModelArts service."""

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from urllib import parse, request

VAE = "minimax_h3_video_vae_int8_convrot.safetensors"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def workflow(operation, source, prefix):
    vae = node("VAELoader", vae_name=VAE)
    if operation == "encode":
        return {
            "1": vae,
            "2": node("LoadVideo", file=source),
            "3": node("GetVideoComponents", video=["2", 0]),
            "4": node("VAEEncode", vae=["1", 0], pixels=["3", 0]),
            "5": node("SaveLatent", samples=["4", 0], filename_prefix=prefix),
        }
    if operation == "decode":
        return {
            "1": vae,
            "2": node("LoadLatent", latent=source),
            "3": node("VAEDecode", vae=["1", 0], samples=["2", 0]),
            "4": node("ImageFromBatch", image=["3", 0], batch_index=0, length=144),
            "5": node("CreateVideo", images=["4", 0], fps=24.0),
            "6": node("SaveVideo", video=["5", 0], filename_prefix=prefix, format="mp4", codec="h264"),
        }
    raise ValueError("Expected encode or decode")


def run(operation, worker, source_bytes):
    if operation not in ("encode", "decode"):
        raise ValueError("Expected encode or decode")
    if worker not in (2, 3, 4):
        raise ValueError("Expected established research worker 2, 3 or 4")
    data_sha = digest(source_bytes)
    key = f"latent-ad-{operation}-{data_sha}"
    cache = Path.home() / "work/lienyu/h3-vae-latent-ad" / key
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (cache / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return execute(operation, worker, source_bytes, data_sha, key, cache)


def execute(operation, worker, source_bytes, data_sha, key, cache):
    base = f"http://127.0.0.1:{8187 + worker}"
    root = Path.home() / "work/minimax-h3-deployment"
    output = cache / ("result.latent" if operation == "encode" else "result.mp4")
    receipt = cache / "receipt.json"
    if receipt.exists() and output.exists():
        info = json.loads(receipt.read_text())
        data = output.read_bytes()
        if digest(data) != info["output_sha256"]:
            raise RuntimeError(f"Invalid cached VAE result for {key}")
        return {**info, "cache_hit": True}, data

    def call(path, body=None):
        message = request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"})
        with request.urlopen(message, timeout=22) as response:
            return json.load(response)

    extension = "mp4" if operation == "encode" else "latent"
    staged = root / f"instances/worker-{worker}/input" / f"{key}.{extension}"
    own_stage = cache / staged.name
    if staged.exists():
        if digest(staged.read_bytes()) != data_sha:
            raise RuntimeError(f"Staged VAE input differs: {key}")
    else:
        own_stage.write_bytes(source_bytes)
        os.link(own_stage, staged)
    try:
        for _ in range(90):
            queue = call("/queue")
            if not queue["queue_running"] and not queue["queue_pending"]:
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"Research worker {worker} remained busy")
        graph = workflow(operation, staged.name, "lienyu-vae-latent-ad/" + key)
        job_path = cache / "job.json"
        if job_path.exists():
            job = json.loads(job_path.read_text())
            if job["worker"] != worker:
                raise RuntimeError(f"Resume this unfinished VAE job on worker {job['worker']}")
            graph_id = job["graph_id"]
        else:
            graph_id = call("/prompt", {"prompt": graph})["prompt_id"]
            job_path.write_text(json.dumps({"graph_id": graph_id, "worker": worker, "started": time.monotonic()}))
        start = json.loads(job_path.read_text())["started"]
        for _ in range(170):
            done = call("/history/" + graph_id).get(graph_id)
            if done:
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"VAE job {graph_id} did not finish")
        if not done["status"]["completed"]:
            errors = [detail for label, detail in done["status"]["messages"] if label == "execution_error"]
            raise RuntimeError(f"VAE job {graph_id}: {errors[0]['exception_message'] if errors else 'failed'}")
        assets = [candidate for group in done["outputs"].values() for results in group.values()
                  if isinstance(results, list) for candidate in results
                  if isinstance(candidate, dict) and candidate.get("filename", "").endswith(output.suffix)]
        asset, = assets
        query = parse.urlencode({name: asset[name] for name in ("filename", "subfolder", "type")})
        with request.urlopen(base + "/view?" + query, timeout=25) as response:
            content = response.read()
        temporary = output.with_suffix(".part")
        temporary.write_bytes(content)
        temporary.replace(output)
        info = {"model": VAE, "operation": operation, "worker": worker, "input_sha256": data_sha,
                "output_sha256": digest(content), "prompt_id": graph_id, "graph": graph,
                "seconds": round(time.monotonic() - start, 3)}
        receipt.write_text(json.dumps(info))
        return {**info, "cache_hit": False}, content
    finally:
        staged.unlink(missing_ok=True)
        own_stage.unlink(missing_ok=True)


def remote(payload):
    receipt, result = run(payload["operation"], payload["worker"], base64.b64decode(payload["source"], validate=True))
    return {"receipt": receipt, "result": base64.b64encode(result).decode()}
