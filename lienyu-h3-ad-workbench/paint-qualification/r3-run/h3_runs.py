"""Collect new R3 base clips or prompt-free A0/A1/A2 from the original H3 worker."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import time
from urllib import parse, request

from protocol import CODE, CONFIG, EXP, R2, R2_DIRECTION_SHA256, STATE, cases, check_annotation_freeze, lock_record, read_json, require, sha256, write_json
from vehicle_edit_lab.files import write_new
from vehicle_edit_lab.conditioning import open_package
from vehicle_edit_lab.modelarts import ModelArts


def read_legacy():
    spec = importlib.util.spec_from_file_location("r2_h3_capture", R2 / "h3_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EXP, module.ROOT, module.cases = EXP, STATE, cases
    module.DIRECTION = Path(os.environ.get("R3_DIRECTION", R2 / "assets" / "color.safetensors")).resolve()
    return module


class R3Host(ModelArts):
    """Use the deployed graph builder and package store; download outputs via ComfyUI /view."""
    def __init__(self, url):
        super().__init__(STATE)
        self.url = url
        self.packages = Path(os.environ["R3_PACKAGE_ROOT"]).resolve(strict=True)
        self.inputs = STATE / "inputs"

    def execute(self, directory, job, package, *, prompt=None, media=(), extra=None):
        name = job["id"]
        graph = self.graph(name, package, job["seed"], job["settings"], prompt, media)
        directory.mkdir(parents=True, exist_ok=True)
        reqfile = directory / "request.json"
        submitted = directory / "submission.json"
        completed = directory / "history.json"
        receipt = directory / "receipt.json"
        if reqfile.exists():
            require(read_json(reqfile) == graph and submitted.is_file(), f"unresolved submission or changed graph: {name}")
        else:
            write_json(reqfile, graph)
        if not submitted.exists():
            pid = self.runner.req(self.url + "/prompt", graph)["prompt_id"]
            write_json(submitted, {"prompt_id": pid, "timestamp": time.time()})
        sub = read_json(submitted)
        pid = sub["prompt_id"]
        if not completed.exists():
            deadline = time.monotonic() + int(os.environ.get("R3_REQUEST_TIMEOUT", "1200"))
            while time.monotonic() < deadline:
                hist = self.runner.req(self.url + "/history/" + parse.quote(pid, safe="")).get(pid)
                if hist:
                    require(hist["status"]["status_str"] == "success", f"worker reported failure: {pid}")
                    write_json(completed, hist)
                    break
                time.sleep(2)
            else:
                raise TimeoutError(f"pending worker job {pid}; rerun this stage to resume")
        _, manifest = open_package(self.packages, package)
        target = directory / "video.mp4"
        if receipt.is_file():
            old = read_json(receipt)
            require(old["video_sha256"] == sha256(target) and old["payloads"] == manifest["files"] and old["prompt_id"] == pid,
                    f"archived result changed: {name}")
            return old

        hist = read_json(completed)
        media_items = [item for sequence in hist["outputs"]["16"].values() if isinstance(sequence, list)
                       for item in sequence if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")]
        require(len(media_items) == 1, f"expected one MP4 for {name}")
        item = media_items[0]
        query = {k: item[k] for k in ("filename", "type", "subfolder") if k in item}
        def collect(path):
            with request.urlopen(self.url + "/view?" + parse.urlencode(query), timeout=180) as r, path.open("wb") as f:
                shutil.copyfileobj(r, f)
        if not target.exists():
            write_new(target, collect)
        result = {"status": "completed", "job_id": name, "seed": job["seed"], "variant": job.get("variant"),
                  "package": package, "base_package": job["base_package"], "settings": job["settings"],
                  "attribute_id": job["attribute_id"], "prompt_id": pid, "elapsed_s": time.time() - sub["timestamp"],
                  "payloads": manifest["files"], "replay_received_prompt": None if prompt is not None else False,
                  "video": target.name, "video_sha256": sha256(target), **(extra or {})}
        write_json(receipt, result)
        print(f"{name}: completed", flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["capture", "replay", "list"])
    args = parser.parse_args()
    if args.stage == "list":
        print("\n".join(f"{c['id']}  seed={c['seed']}" for c in cases()))
        return
    url = os.environ.get("R3_WORKER_URL", "http://127.0.0.1:8192").rstrip("/")
    require(parse.urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}, "run on the ModelArts host with a local worker")
    legacy = read_legacy()
    require(sha256(legacy.DIRECTION) == R2_DIRECTION_SHA256, "direction differs from archived R2 target arm")
    state_model = os.environ["H3_EXPERIMENT_BASE"]
    require(Path(state_model, "scripts/run_h3.py").is_file(), "set H3_EXPERIMENT_BASE to the deployed H3 experiment bridge root")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        host = R3Host(url)
        info = host.runner.req(url + "/object_info")
        classes = {"LienyuH3LoadConditionPackage", "LienyuH3ReplayInitialNoise",
                   "LienyuH3ExportConditionPackage", "LienyuH3RecordInitialNoise"}
        require(classes <= info.keys(), f"worker missing H3 capture/replay nodes: {classes - info.keys()}")
        frozen_files = {"config": CONFIG, "runner": Path(__file__), "protocol": CODE / "protocol.py",
                        "source_rules": CODE / "SOURCE_RULES.md", "mask_assembly": CODE / "source_masks.py",
                        "r2_capture": R2 / "h3_runs.py", "conditioning": R2 / "vendor/vehicle_edit_lab/conditioning.py",
                        "r2_masks": R2 / "masks.py", "palette_render": R2 / "paint_v2.py",
                        "media": CODE / "prepare_media.py", "r2_parts": R2 / "paint_parts.py", "boundary": Path(os.environ.get("R3_BOUNDARY_CODE", CODE.parents[1] / "paint-boundary-pilot/run.py")),
                        "direction": legacy.DIRECTION, "bridge_runner": Path(state_model) / "scripts/run_h3.py"}
        lock_record(STATE / "generation-design-freeze.json", {"files": {k: sha256(p) for k, p in frozen_files.items()},
                    "cases": [c["id"] for c in cases()], "model": "MiniMax-H3", "settings": legacy.settings(6)})
        if args.stage == "capture":
            legacy.capture(host)
        else:
            check_annotation_freeze()
            legacy.replay(host)


if __name__ == "__main__":
    main()
