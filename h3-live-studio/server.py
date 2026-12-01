"""Local HTTP endpoint and one-at-a-time execution of actual H3/Hypit jobs."""

import argparse
import fcntl
import hashlib
import json
import mimetypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from engine import modelarts, render
from jobs import Conflict, Jobs, now

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BASELINE = (
    REPO
    / "lienyu-h3-ad-workbench/hypit-production-entry/results/native/exports/baseline.mp4"
)
SCENES = {"closing": "收尾 · 傍晚车间", "opening": "开场 · 展厅红车"}
ID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def sha(file):
    with file.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def settings(payload):
    if not isinstance(payload, dict) or payload.get("scene") not in SCENES:
        raise ValueError("请选择开场或收尾镜头。")
    value = payload.get("strength")
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not 0 <= value <= 4.5
    ):
        raise ValueError("蓝漆方向强度须在 0 至 4.5 之间。")
    key = payload.get("request_id")
    if not isinstance(key, str) or not re.fullmatch(ID, key):
        raise ValueError("需要有效的 UUID 请求号。")
    return key, {"scene": payload["scene"], "strength": float(value)}


class Studio:
    def __init__(self, runtime):
        self.jobs = Jobs(runtime)
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="h3-live")
        self.health_lock = threading.Lock()
        self.last_health = None
        for job in self.jobs.ids("running"):
            if self.jobs.output(job, "shot"):
                self.jobs.update(
                    job,
                    "render_recovery",
                    "服务重启，将使用本次已生成的镜头继续合成。",
                    status="queued",
                )
            elif (self.jobs.files / job / "modelarts-job.json").is_file():
                self.jobs.update(
                    job,
                    "reconnecting",
                    "服务重启，使用同一远端作业号恢复跟踪。",
                    status="queued",
                )
            else:
                self.jobs.update(
                    job,
                    "reconnecting",
                    "服务重启，继续尚未登记远端作业的本地请求。",
                    status="queued",
                )
        for job in self.jobs.ids("queued"):
            self.executor.submit(self.run, job)

    def submit(self, payload):
        key, options = settings(payload)
        job, fresh = self.jobs.create(key, options)
        if fresh:
            self.executor.submit(self.run, job)
        return self.jobs.get(job), fresh

    def run(self, job):
        work = self.jobs.files / job
        work.mkdir(exist_ok=True)
        options = self.jobs.get(job)["options"]

        def emit(stage, message, **data):
            self.jobs.update(job, str(stage), str(message), data=data)

        try:
            self.jobs.update(job, "starting", "开始制作", status="running")
            shot = self.jobs.output(job, "shot")
            if shot is None:
                # Avoid reserving an NPU when this machine cannot assemble the result.
                local = render.health()
                if not BASELINE.is_file():
                    raise FileNotFoundError(
                        "18 秒对照母版缺失，请检查原研究工程的导出目录。"
                    )
                if not local["ok"]:
                    raise RuntimeError(local["detail"])
                shot = Path(modelarts.generate(work, options, emit))
                self.jobs.update(
                    job,
                    "shot_ready",
                    "本次 H3 生成镜头已回传，可单独预览。",
                    artifact=("shot", shot),
                )
            video = Path(render.render(work, shot, options, emit))
            result = self.jobs.get(job)
            receipt = work / "studio-receipt.json"
            record = {
                "id": job,
                "options": options,
                "model": "MiniMax H3",
                "platform": "ModelArts NPU",
                "template_seconds": 18,
                "source_seconds": 6,
                "generated_sha256": sha(shot),
                "baseline_sha256": sha(BASELINE),
                "export_sha256": sha(video),
                "started_at": result["started_at"],
                "assembled_at": now(),
                "events": result["events"],
            }
            # Save the native model and render receipts when supplied by the adapters.
            record["engine_receipts"] = {}
            for name in ("modelarts.json", "render-receipt.json"):
                file = work / name
                if file.is_file():
                    record["engine_receipts"][name] = json.loads(file.read_text())
            temp = receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
            temp.replace(receipt)
            self.jobs.update(
                job, "verified", "生成和成片回执已保存", artifact=("receipt", receipt)
            )
            self.jobs.update(
                job,
                "complete",
                "本次成片已生成并替换到预览区",
                status="succeeded",
                artifact=("video", video),
            )
        except Exception as error:  # noqa: BLE001 - terminate and persist failure at the task boundary.
            self.jobs.update(
                job,
                "failed",
                str(error)[:1200] or type(error).__name__,
                status="failed",
            )

    def health(self):
        with self.health_lock:
            if self.last_health and time.monotonic() - self.last_health[0] < 10:
                return self.last_health[1]

            def probe(adapter):
                try:
                    return adapter.health()
                except Exception as e:  # noqa: BLE001 - report adapter failures to the operator.
                    return {"ok": False, "detail": str(e)[:350]}

            data = {
                "app": "h3-live-studio",
                "modelarts": probe(modelarts),
                "hypit": probe(render),
                "checked_at": now(),
            }
            if not BASELINE.is_file():
                data["hypit"] = {"ok": False, "detail": "18 秒对照母版缺失。"}
            self.last_health = time.monotonic(), data
            return data


class Handler(BaseHTTPRequestHandler):
    def json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_file(self, file, kind=None):
        if not file or not file.is_file():
            return self.json(404, {"error": "文件尚未生成或不存在"})
        length = file.stat().st_size
        start, end = 0, length - 1
        interval = self.headers.get("Range")
        if interval:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", interval.strip())
            valid = match is not None and any(match.groups())
            if valid:
                left, right = match.groups()
                if left:
                    start = int(left)
                    if right:
                        end = min(end, int(right))
                else:
                    start = max(0, length - int(right))
                valid = start <= end and start < length
            if not valid:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{length}")
                self.end_headers()
                return
        self.send_response(206 if interval else 200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(file.name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if interval:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
        if kind:
            self.send_header(
                "Content-Disposition",
                f'inline; filename="{kind}.{file.suffix.lstrip(".")}"',
            )
        self.end_headers()
        if self.command != "HEAD":
            with file.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    def local(self):
        allowed = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if host not in allowed or (origin and origin != "http://" + host):
            self.json(403, {"error": "请从本机工作台打开"})
            return False
        return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.local():
            return
        path = urlsplit(self.path).path
        studio = self.server.studio
        if path == "/api/config":
            return self.json(
                200,
                {
                    "app": "h3-live-studio",
                    "baseline_url": "/media/baseline.mp4",
                    "shots": [{"id": k, "label": v} for k, v in SCENES.items()],
                    "default_strength": 3.25,
                    "strengths": [0, 1.5, 2.5, 3.25, 3.5, 4.5],
                    "min_strength": 0,
                    "max_strength": 4.5,
                },
            )
        if path == "/api/health":
            return self.json(200, studio.health())
        if path == "/api/jobs":
            return self.json(
                200, {"jobs": [studio.jobs.get(key) for key in studio.jobs.ids()]}
            )
        job = re.fullmatch("/api/jobs/(" + ID + ")", path)
        if job:
            data = studio.jobs.get(job[1])
            return (
                self.json(200, {"job": data})
                if data
                else self.json(404, {"error": "未找到该任务"})
            )
        output = re.fullmatch("/jobs/(" + ID + ")/(video|shot|receipt)", path)
        if output:
            return self.send_file(studio.jobs.output(output[1], output[2]), output[2])
        if path == "/media/baseline.mp4":
            return self.send_file(BASELINE)
        asset = (
            "index.html" if path == "/" else path.removeprefix("/static/").lstrip("/")
        )
        file = (ROOT / "web" / asset).resolve()
        if not file.is_relative_to(ROOT / "web"):
            return self.json(404, {"error": "路径不存在"})
        self.send_file(file)

    def do_POST(self):
        if not self.local():
            return
        if urlsplit(self.path).path != "/api/jobs":
            return self.json(404, {"error": "未知操作"})
        if self.headers.get_content_type() != "application/json":
            return self.json(415, {"error": "需要 application/json"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("无效的请求长度。")
            payload = json.loads(self.rfile.read(size))
            job, fresh = self.server.studio.submit(payload)
        except (ValueError, TypeError) as err:
            return self.json(400, {"error": str(err)})
        except Conflict as err:
            return self.json(409, {"error": str(err)})
        self.json(202 if fresh else 200, {"job": job})

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        if self.command == "POST" or (len(args) >= 2 and str(args[1]).startswith("5")):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("H3_STUDIO_PORT", "8765"))
    )
    parser.add_argument("--runtime", type=Path, default=ROOT / ".runtime")
    args = parser.parse_args()
    args.runtime.mkdir(parents=True, exist_ok=True)
    with (args.runtime / "server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "该制作目录已有工作台服务。\n")
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.studio = Studio(args.runtime.resolve())
            print(f"H3 实时工作台  http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.studio.executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
