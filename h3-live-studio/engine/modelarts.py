"""Live H3 adapter for the team's existing ModelArts Notebook, using its SSH identity."""

import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

REMOTE = Path(__file__).with_name("remote_h3.py")
DEFAULT_HOST = "ma-user@dev.modelarts.cn-north-12.huaweicloud.com"
SCENES = {"opening", "closing"}


def ssh_argv():
    ssh = shutil.which("ssh")
    if not ssh:
        raise RuntimeError("本机未安装 OpenSSH 客户端")
    host = os.getenv("H3_MODELARTS_HOST", DEFAULT_HOST)
    port = os.getenv("H3_MODELARTS_PORT", "30382")
    if host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("ModelArts SSH 主机配置无效")
    if not port.isdigit() or not 0 < int(port) <= 65535:
        raise ValueError("ModelArts SSH 端口无效")
    cmd = [
        ssh,
        "-T",
        "-p",
        port,
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=6",
        "-o",
        "ServerAliveInterval=8",
        "-o",
        "ServerAliveCountMax=2",
    ]
    configured = os.getenv("H3_MODELARTS_KEY")
    keys = (
        [Path(configured).expanduser()]
        if configured
        else [
            Path.home() / "work/credentials/KeyPair-huabei3-1.pem",
            Path.home() / ".ssh/KeyPair-huabei3-1.pem",
        ]
    )
    key = next((p for p in keys if p.is_file()), None)
    if configured and key is None:
        raise RuntimeError("H3_MODELARTS_KEY 指向的 SSH 私钥不存在")
    if key:
        cmd += ["-i", str(key), "-o", "IdentitiesOnly=yes"]
    return [*cmd, host]


def call(action, *arguments, timeout=18):
    bootstrap = "import sys;s=sys.stdin.read();exec(compile(s,'remote_h3.py','exec'),dict(__name__='__main__',SOURCE_CODE=s))"
    command = shlex.join(["python3", "-c", bootstrap, action, *map(str, arguments)])
    run = subprocess.run(
        [*ssh_argv(), command],
        input=REMOTE.read_bytes(),
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if run.returncode == 255:
        info = run.stderr.decode(errors="replace").lower()
        if "permission denied" in info:
            raise ConnectionError(
                "SSH 鉴权失败，请检查 ModelArts Notebook 绑定的密钥。"
            )
        if "host key" in info:
            raise ConnectionError(
                "SSH 主机指纹校验失败，请核对 Notebook 的服务器指纹。"
            )
        raise ConnectionError(
            "ModelArts SSH 暂时不可达，请核对 Notebook 运行状态和 SSH 地址。"
        )
    if run.returncode:
        # Last exception line contains our remote diagnostics, not the environment or source code.
        lines = run.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError((lines[-1] if lines else "ModelArts 远端命令执行失败")[:500])
    return run.stdout if action == "video" else json.loads(run.stdout)


def health():
    try:
        return call("health", timeout=15)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as err:
        return {
            "ok": False,
            "detail": (
                "ModelArts 连接超时。"
                if isinstance(err, subprocess.TimeoutExpired)
                else str(err)
            ),
        }


def save(path, value):
    data = (
        value
        if isinstance(value, bytes)
        else json.dumps(value, ensure_ascii=False, indent=2).encode()
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        name = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(name, path)


def generate(work, options, emit):
    """Submit exactly once per job directory, then retrieve the provider's freshly rendered shot."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    scene = options["scene"]
    raw = options["strength"]
    if scene not in SCENES or isinstance(raw, bool):
        raise ValueError("仅支持开场或收尾镜头，强度须为 0–4.5")
    strength = float(raw)
    if not math.isfinite(strength) or not 0 <= strength <= 4.5:
        raise ValueError("编辑强度须为 0–4.5")
    try:
        job_id = str(uuid.UUID(work.name))
    except ValueError:
        job_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(work)))
    binding = {"remote_job_id": job_id, "scene": scene, "strength": strength}
    with (work / "modelarts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bound = work / "modelarts-job.json"
        if bound.exists() and json.loads(bound.read_text()) != binding:
            raise ValueError("已提交的作业不能更换镜头或强度")
        save(bound, binding)
        target = work / "h3.mp4"
        receiptfile = work / "modelarts.json"
        if receiptfile.exists() and target.exists():
            receipt = json.loads(receiptfile.read_text())
            if (
                hashlib.sha256(target.read_bytes()).hexdigest()
                != receipt["video_sha256"]
            ):
                raise RuntimeError("已下载镜头与远端回执不一致")
            emit(
                "generating",
                "已连接同一任务的确认回执。",
                prompt_id=receipt["prompt_id"],
                remote_job_id=job_id,
            )
            return target
        emit(
            "generating", "连接 ModelArts，登记本次真实生成作业。", remote_job_id=job_id
        )
        try:
            response = call("launch", job_id, scene, strength)
        except (ConnectionError, subprocess.TimeoutExpired):
            emit(
                "generating",
                "提交连接中断，正在核对同一远端作业的登记状态。",
                remote_job_id=job_id,
            )
        else:
            if response["remote_job_id"] != job_id:
                raise RuntimeError("ModelArts 业务标识不匹配")
        tick = time.monotonic()
        consecutive_network_failures = 0
        sent = 0
        while time.monotonic() - tick < 1800:
            try:
                report = call("status", job_id)
            except (ConnectionError, subprocess.TimeoutExpired):
                consecutive_network_failures += 1
                if consecutive_network_failures >= 12:
                    raise ConnectionError(
                        f"与正在处理的 ModelArts 作业断开。可使用同一任务目录续查：{job_id}"
                    )
                if consecutive_network_failures == 1:
                    emit(
                        "generating",
                        "远端监控连接中断，正在重连同一作业。",
                        remote_job_id=job_id,
                    )
                time.sleep(3)
                continue
            consecutive_network_failures = 0
            if report["state"] == "missing":
                if time.monotonic() - tick < 10:
                    time.sleep(1)
                    continue
                raise RuntimeError(
                    f"远端尚无该任务的登记回执，请核对 ModelArts 作业目录 {job_id}。"
                )
            events = report["events"]
            if len(events) > sent:
                save(work / "modelarts-events.json", events)
                for event in events[sent:]:
                    fields = {
                        k: v
                        for k, v in event.items()
                        if k not in {"message", "timestamp"}
                    }
                    emit(
                        "generating",
                        event["message"],
                        remote_job_id=job_id,
                        observed_at=event["timestamp"],
                        **fields,
                    )
                sent = len(events)
            if report["state"] == "failed":
                raise RuntimeError(report["error"])
            if report["state"] == "completed":
                receipt = report["receipt"]
                if (
                    receipt["remote_job_id"] != job_id
                    or receipt["scene"] != scene
                    or receipt["strength"] != strength
                ):
                    raise RuntimeError("H3 回执与本次请求不匹配")
                data = call("video", job_id, timeout=90)
                if hashlib.sha256(data).hexdigest() != receipt["video_sha256"]:
                    raise RuntimeError("新镜头传输校验失败")
                save(target, data)
                receipt["workers_restored"] = report["workers_restored"]
                save(receiptfile, receipt)
                emit(
                    "generating",
                    "已收到本次推理输出，并核对视频 SHA-256。",
                    prompt_id=receipt["prompt_id"],
                    remote_job_id=job_id,
                    model_seconds=receipt["model_seconds"],
                    video_sha256=receipt["video_sha256"],
                )
                return target
            time.sleep(1)
        raise TimeoutError(f"远端任务仍待核验，可使用相同目录续查：{job_id}")
