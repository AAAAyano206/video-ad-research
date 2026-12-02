"""Submit four bounded original H3 jobs for one new source and three evaluation-only controls."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "h3-live-studio"))
from engine.modelarts import save, ssh_argv
from engine.realcar_h3 import probe

BOOTSTRAP = (
    "import json,pathlib,sys; e=json.load(sys.stdin); ns={}; "
    "exec(compile(e['code'],'prompt_remote.py','exec'),ns); "
    "ns['BASE']='http://127.0.0.1:8191'; "
    "ns['ROOT']=pathlib.Path.home()/'work/h3-fresh100-sources'; "
    "r=ns['execute'](e['request']); "
    "sys.stdout.buffer.write(r if isinstance(r,bytes) else json.dumps(r).encode())"
)


def invoke(source, request, action):
    command = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -c ' + shlex.quote(BOOTSTRAP)
    request = {"code": source, "request": {**request, "action": action}}
    proc = subprocess.run([*ssh_argv(), command], input=json.dumps(request).encode(),
                          capture_output=True, timeout=85)
    if proc.returncode == 255:
        raise ConnectionError("ModelArts SSH temporarily unavailable")
    if proc.returncode:
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "Original H3 request failed")
    return proc.stdout if action == "video" else json.loads(proc.stdout)


def run_case(plan, key, output, source):
    case = plan["cases"][key]
    prompt = plan["base_prompt"] + f" The car is visibly painted {case['paint']} from first to last frame."
    request = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, "fresh100/v1/" + key + "/" +
                                      str(plan["seed"]) + "/" + prompt)),
               "seed": plan["seed"], "seconds": plan["seconds"], "prompt": prompt}
    file = output / f"{key}.mp4"
    receipt = HERE / f"{key}-receipt.json"

    if file.is_file() and receipt.is_file():
        meta = json.loads(receipt.read_text())
        if (meta["task"] == request["id"] and meta["video_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()):
            print(f"{key} validated existing exact-task source", flush=True)
            return
        raise ValueError("Prior local artifact does not match request binding")

    total_start = time.monotonic()
    previous = None
    while time.monotonic() - total_start < 900:
        try:
            meta = invoke(source, request, "poll")
            if meta["state"] == "completed":
                data = invoke(source, request, "video")
                break
        except (ConnectionError, subprocess.TimeoutExpired):
            meta = {"state": "reconnecting"}
        if meta["state"] != previous:
            print(key, meta["state"], meta.get("prompt_id", ""), flush=True)
            previous = meta["state"]
        time.sleep(2)
    else:
        raise TimeoutError("Wait exceeded; rerun the same binding to resume")
    if (meta["prompt"] != prompt or meta["seed"] != plan["seed"] or meta["graph_count"] != 1
            or meta["video_sha256"] != hashlib.sha256(data).hexdigest()):
        raise ValueError("Provider response did not match exact bound source task")
    save(file, data)
    dimensions = probe(file)
    if dimensions != {"seconds": 6.0, "decoded_frames": 144, "width": 384, "height": 256, "fps": "24"}:
        raise ValueError(f"Unexpected original H3 source dimensions: {dimensions}")
    save(receipt, {**meta, "task": request["id"], "role": case["role"], "worker": plan["worker"],
                   "output_probe": dimensions, "submit_poll_fetch_seconds": round(time.monotonic()-total_start, 3)})
    print(f"READY {file} {meta['video_sha256']} {meta['remote_elapsed_seconds']} s", flush=True)


def main():
    plan = json.loads((HERE / "source-plan.json").read_text())
    if plan["worker"] != 4:
        raise ValueError("This batch is bound to the existing research worker 4")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=plan["cases"])
    args = parser.parse_args()
    output = REPO / ".runtime/fresh100/sources"
    output.mkdir(parents=True, exist_ok=True)
    source = (REPO / "h3-live-studio/engine/prompt_remote.py").read_text()
    for key in [args.case] if args.case else plan["cases"]:
        run_case(plan, key, output, source)


if __name__ == "__main__":
    main()
