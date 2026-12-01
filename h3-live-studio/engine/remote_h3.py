"""Notebook-side, detached H3 job and live observation of the actual ComfyUI worker."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib import request

LAB = Path.home() / "work/lienyu"
R2 = LAB / "lienyu-h3-ad-workbench/r2"
JOBS = LAB / "h3-live-studio/jobs"
DEPLOY = Path.home() / "work/minimax-h3-deployment"
MODEL = "minimax_h3_fl2va_int8_convrot.safetensors"
DIRECTION_SHA = "69ca4d9228f7bc13dbae36fb5e2b0e9f32c012c9eda55df6a4edcfc9e9a3a918"
SCENES = {
    "opening": ("concrete-studio-12102--base", 12102),
    "closing": ("dusk-service-bay-12104--base", 12104),
}
URL = "http://127.0.0.1:8192"


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2).encode())


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(job, message, **values):
    data = dict(message=message, timestamp=time.time(), **values)
    with (job / "events.jsonl").open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def http(url, timeout=4):
    with request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def health():
    online = []
    for port in range(8188, 8193):
        try:
            if "devices" in http(f"http://127.0.0.1:{port}/system_stats", 1):
                online.append(port)
        except OSError:
            pass
    deps = [
        R2 / "worker.sh",
        R2 / "assets/color.safetensors",
        R2 / "scripts/run_h3.py",
        R2 / "ComfyUI/main.py",
        DEPLOY / "venv/bin/python",
    ]
    deps.extend(R2 / "packages" / name / "manifest.json" for name, _ in SCENES.values())
    ok = (
        all(p.exists() for p in deps)
        and all(p in online for p in [8188, 8189, 8190])
        and any(p in online for p in [8191, 8192])
    )
    return {
        "ok": ok,
        "detail": (
            "ModelArts 可达，原 H3 工作进程与开场／收尾条件包就绪。"
            if ok
            else "ModelArts 可达，部分工作进程或原 H3 研究条件包尚未就绪。"
        ),
        "ports": online,
        "model": MODEL,
        "scenes": list(SCENES),
    }


def launch(job, scene, strength):
    if not math.isfinite(strength) or not 0 <= strength <= 4.5:
        raise ValueError("强度须为 0–4.5")
    payload = {"remote_job_id": job.name, "scene": scene, "strength": strength}
    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (job / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = job / "options.json"
        if binding.exists():
            if read(binding) != payload:
                raise ValueError("同一作业不能更换参数")
            if not (job / "supervisor.pid").exists():
                raise RuntimeError("提交状态未知，请核对该远端作业，禁止重复提交")
            return {"remote_job_id": job.name, "resumed": True}
        save(binding, payload)
        # Save the exact implementation with the run so that a local disconnect has no effect.
        atomic(job / "remote_h3.py", globals()["SOURCE_CODE"].encode())
        with (job / "supervisor.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, str(job / "remote_h3.py"), "supervise", job.name],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        save(job / "supervisor.pid", child.pid)
        return {"remote_job_id": job.name, "resumed": False}


def status(job):
    binding = job / "options.json"
    if not binding.is_file():
        return {"state": "missing", "events": [], "remote_job_id": job.name}
    state = (
        read(job / "terminal.json")
        if (job / "terminal.json").is_file()
        else {"state": "running"}
    )
    events = []
    if (job / "events.jsonl").is_file():
        for line in (job / "events.jsonl").read_text().splitlines(keepends=True):
            if line.endswith("\n"):
                events.append(json.loads(line))
    if state["state"] == "running":
        supervisor = job / "supervisor.pid"
        if supervisor.is_file():
            try:
                os.kill(read(supervisor), 0)
            except ProcessLookupError:
                state = {
                    "state": "failed",
                    "error": "远端监控进程已退出，请检查该作业日志。",
                }
        elif time.time() - binding.stat().st_mtime > 20:
            state = {
                "state": "failed",
                "error": "远端作业已登记，监控进程回执缺失，请核对该作业日志。",
            }
    return {**state, "events": events, "remote_job_id": job.name}


def supervise(job):
    options = read(job / "options.json")
    try:
        record(job, "正在核对原始条件、噪声与远端工作进程。")
        for name in ["scripts", "source", "ComfyUI"]:
            (job / name).symlink_to(R2 / name, target_is_directory=True)
        # The packaged worker leases only the idle fourth service under its shared dispatch locks.
        shutil.copy2(R2 / "worker.sh", job / "worker.sh")
        (job / "h3_runs.py").symlink_to(job / "remote_h3.py")
        basename, _ = SCENES[options["scene"]]
        shutil.copytree(R2 / "packages" / basename, job / "packages" / basename)
        record(job, "请求原研究 worker 的空闲 NPU 槽位，正在启动条件包回放环境。")
        with (job / "worker.log").open("wb") as log:
            code = subprocess.run(
                ["bash", str(job / "worker.sh"), "replay"],
                cwd=job,
                stdout=log,
                stderr=log,
                check=False,
            ).returncode
        if code:
            saved = job / "failure.json"
            reason = (
                read(saved)["error"]
                if saved.exists()
                else "空闲槽位不可用、回放启动或生产 worker 恢复未完成，请检查该任务 worker.log。"
            )
            raise RuntimeError(reason)
        result = read(job / "receipt.json")
        record(
            job,
            "生成完成，生产进程已恢复，开始回传新镜头。",
            prompt_id=result["prompt_id"],
        )
        save(
            job / "terminal.json",
            {"state": "completed", "receipt": result, "workers_restored": True},
        )
    except Exception as err:  # noqa: BLE001 -- detached jobs must persist their terminal status
        save(job / "terminal.json", {"state": "failed", "error": str(err)})


async def run_graph(job, graph):
    import aiohttp

    key = str(uuid.uuid4())
    graph["client_id"] = key
    save(job / "request.json", graph)
    timeout = aiohttp.ClientTimeout(total=25)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.ws_connect(URL + "/ws?clientId=" + key, heartbeat=25) as ws,
    ):
        before = time.time()
        async with session.post(URL + "/prompt", json=graph) as result:
            if result.status != 200:
                raise RuntimeError("H3 拒绝图请求：" + (await result.text())[:1000])
            pid = (await result.json())["prompt_id"]
        save(job / "submission.json", {"prompt_id": pid, "submitted_at": before})
        record(job, "ModelArts H3 已接收图任务。", prompt_id=pid)
        deadline = time.monotonic() + 1200
        nodes = graph["prompt"]
        last = None
        while time.monotonic() < deadline:
            async with session.get(URL + "/history/" + pid) as result:
                history = (await result.json()).get(pid)
            if history:
                save(job / "history.json", history)
                if history["status"].get("status_str") != "success" or not history[
                    "status"
                ].get("completed"):
                    raise RuntimeError(
                        "H3 报告执行失败，详见该作业的 history.json。任务 " + pid
                    )
                return pid, history, before
            if ws.closed:
                await asyncio.sleep(1)
                continue
            # Read multiple websocket events per history poll; node and step are provider data.
            until = time.monotonic() + 1
            while time.monotonic() < until:
                try:
                    msg = await ws.receive(timeout=max(0.05, until - time.monotonic()))
                except TimeoutError:
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if ws.closed:
                        break
                    continue
                ev = json.loads(msg.data)
                data = ev.get("data", {})
                if not isinstance(data, dict) or data.get("prompt_id") != pid:
                    continue
                node = nodes.get(str(data.get("node")), {}).get("class_type")
                if ev["type"] == "executing" and node and node != last:
                    record(job, "H3 执行节点 " + node, prompt_id=pid, node=node)
                    last = node
                if ev["type"] == "progress" and isinstance(data.get("value"), int):
                    record(
                        job,
                        f"H3 节点进度 {data['value']}/{data.get('max')}",
                        prompt_id=pid,
                        node=node,
                        step=data["value"],
                        steps=data.get("max"),
                    )
        raise TimeoutError("等待 H3 超时；原始作业号 " + pid)


def replay(job):
    try:
        sys.path.insert(0, str(R2 / "vendor"))
        sys.path.insert(0, str(job / "scripts"))
        import run_h3
        from vehicle_edit_lab.conditioning import (
            open_package,
            prepare_package,
            verify_replay_package,
        )

        options = read(job / "options.json")
        basename, seed = SCENES[options["scene"]]
        strength = options["strength"]
        record(job, "专用 worker 就绪，准备回放母版音视频噪声。")
        root = job / "packages"
        _, original = open_package(root, basename)
        direction = R2 / "assets/color.safetensors"
        if sha(direction) != DIRECTION_SHA:
            raise ValueError("颜色方向与已核对版本不一致")
        run = "live-" + job.name
        settings = {
            "duration": 6,
            "width": 384,
            "height": 256,
            "steps": 4,
            "reference_model": False,
        }
        spec = {
            "id": run,
            "seed": seed,
            "package": run if strength else basename,
            "base_package": basename,
            "variant": "A1" if strength else "A0",
            "settings": settings,
            "attribute_id": "vehicle.paint_color",
        }
        if strength:
            prepare_package(root, spec, direction, strength, "t000000")
        prepared = verify_replay_package(root, spec)
        graph = run_h3.graph(
            "never-submit-this-placeholder",
            seed,
            spec["package"],
            run,
            6,
            384,
            256,
            "replay",
            steps=4,
        )
        nodes = graph["prompt"]
        if (
            nodes["1"]["inputs"].get("unet_name") != MODEL
            or nodes["7"]["class_type"] != "LienyuH3LoadConditionPackage"
            or nodes["8"]["class_type"] != "LienyuH3ReplayInitialNoise"
        ):
            raise ValueError("原 H3 权重或条件回放图不匹配")
        if any(
            "TextEncode" in n["class_type"] or "prompt" in n["inputs"]
            for n in nodes.values()
        ):
            raise ValueError("变体回放图含非预期文本输入")
        pid, history, before = asyncio.run(run_graph(job, graph))
        files = [
            f
            for group in history["outputs"]["16"].values()
            if isinstance(group, list)
            for f in group
            if isinstance(f, dict) and str(f.get("filename", "")).endswith(".mp4")
        ]
        if len(files) != 1:
            raise ValueError("输出未包含唯一 MP4")
        f = files[0]
        directory = (job / "outputs").resolve()
        source = (directory / f.get("subfolder", "") / f["filename"]).resolve(
            strict=True
        )
        if not source.is_relative_to(directory):
            raise ValueError("H3 输出目录不匹配")
        shutil.copyfile(source, job / "video.mp4")
        stamps = {
            name: data.get("timestamp")
            for name, data in history["status"]["messages"]
            if isinstance(data, dict)
        }
        start, end = stamps.get("execution_start"), stamps.get("execution_success")
        save(
            job / "receipt.json",
            {
                "remote_job_id": job.name,
                "prompt_id": pid,
                "remote_directory": str(job.relative_to(Path.home())),
                "model": MODEL,
                "source_package": basename,
                "seed": seed,
                "scene": options["scene"],
                "strength": strength,
                "settings": settings,
                "input_noise_sha256": original["files"]["noise"]["tensor_sha256"],
                "input_condition_sha256": original["files"]["conditioning"][
                    "tensor_sha256"
                ],
                "edited_condition_sha256": prepared["files"]["conditioning"][
                    "tensor_sha256"
                ],
                "direction_sha256": DIRECTION_SHA,
                "graph_sha256": sha(job / "request.json"),
                "video_sha256": sha(job / "video.mp4"),
                "submitted_at": before,
                "model_seconds": (end - start) / 1000
                if start is not None and end is not None
                else None,
                "received_text_prompt": False,
                "workflow_cache": "none",
                "provider": "ModelArts / MiniMax-H3",
            },
        )
    except Exception as err:
        save(job / "failure.json", {"error": str(err)})
        raise


def main():
    if sys.argv[1:] == ["replay"]:
        replay(Path(os.environ["H3_EXPERIMENT_BASE"]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["health", "launch", "supervise", "status", "video"]
    )
    parser.add_argument("id", nargs="?")
    parser.add_argument("scene", choices=SCENES, nargs="?")
    parser.add_argument("strength", type=float, nargs="?")
    a = parser.parse_args()
    if a.action == "health":
        result = health()
    else:
        job = JOBS / str(uuid.UUID(a.id))
        if a.action == "launch":
            result = launch(job, a.scene, a.strength)
        elif a.action == "supervise":
            supervise(job)
            return
        elif a.action == "status":
            result = status(job)
        else:
            if read(job / "terminal.json")["state"] != "completed":
                raise ValueError("远端镜头尚未完成")
            with (job / "video.mp4").open("rb") as f:
                shutil.copyfileobj(f, sys.stdout.buffer)
            return
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
