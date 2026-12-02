"""Local HTTP endpoint and one-at-a-time execution of actual H3/Hypit jobs."""

import argparse
import fcntl
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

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
SAMPLE = ROOT / "evidence" / "story50" / "batch.zip"
REALCAR_PILOT = ROOT / "evidence" / "realcar-pilot"
REALCAR_REFINEMENT = ROOT / "evidence" / "realcar-refine"
DELIVERY = ROOT / ".runtime" / "archive" / "delivery50" / "31" / "final"
NATIVE_AD = ROOT / ".runtime" / "archive" / "native-delivery" / "32"
RESEARCH_IMAGES = {
    "reflection": ROOT / "evidence/story50/reflection-control.jpg",
    "visual-upgrade": ROOT / "evidence/story50/visual-finish.jpg",
    "story-h3": ROOT / "evidence/story-h3-pilot/comparison.jpg",
    "vehicle": REPO / "lienyu-h3-ad-workbench/vehicle-identity-gate/results/comparison.jpg",
    "cabin": REPO / "lienyu-h3-ad-workbench/cabin-reference-pilot/results/comparison.jpg",
    "orders": ROOT / "order_quality/evidence/batch50-review.jpg",
}


def sha(file):
    with file.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def settings(payload):
    if not isinstance(payload, dict):
        raise ValueError("需要提交制作表单。")
    key = payload.get("request_id")
    if not isinstance(key, str) or not re.fullmatch(ID, key):
        raise ValueError("需要有效的 UUID 请求号。")
    if payload.get("mode") == "prompt50":
        from engine.prompt_batch import normalize
        return key, {**normalize(payload), "version": 2}
    if payload.get("mode") not in (None, "edit") or payload.get("scene") not in SCENES:
        raise ValueError("请选择开场或收尾镜头。")
    value = payload.get("strength")
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not 0 <= value <= 4.5
    ):
        raise ValueError("蓝漆方向强度须在 0 至 4.5 之间。")
    return key, {"scene": payload["scene"], "strength": float(value)}


class Studio:
    def __init__(self, runtime):
        self.jobs = Jobs(runtime)
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="h3-live")
        self.health_lock = threading.Lock()
        self.last_health = None
        for job in self.jobs.ids("running"):
            if self.jobs.get(job)["options"].get("mode") == "prompt50":
                self.jobs.update(job, "reconnecting", "服务重启，恢复同一母版任务及派生队列。", status="queued")
            elif self.jobs.output(job, "shot"):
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
        current = self.jobs.get(key)
        if options.get("mode") == "prompt50" and current:
            original = current["options"]
            if original.get("mode") == "prompt50" and "version" not in original:
                options.pop("version")
        job, fresh = self.jobs.create(key, options)
        if fresh:
            self.executor.submit(self.run, job)
        return self.jobs.get(job), fresh

    def run(self, job):
        work = self.jobs.files / job
        work.mkdir(exist_ok=True)
        options = self.jobs.get(job)["options"]

        def emit(stage, message, **data):
            artifact = ("master", work / "master.mp4") if stage == "master_ready" else None
            self.jobs.update(job, str(stage), str(message), data=data, artifact=artifact)

        try:
            self.jobs.update(job, "starting", "开始制作", status="running")
            if options.get("mode") == "prompt50":
                if options.get("version") == 2:
                    from engine.story_batch import run_story_batch
                    output = run_story_batch(work, options, emit)
                else:
                    # Persisted legacy jobs keep their original artifact contract.
                    from engine.prompt_batch import run_batch
                    output = run_batch(work, options, emit)
                for key, kind in (("master", "master"), ("manifest", "receipt"), ("bundle", "bundle")):
                    self.jobs.update(job, "archived", "保存母版、订单回执与可下载成片包。", artifact=(kind, output[key]))
                self.jobs.update(job, "complete", "本批派生成片已完成，订单回执可查。", status="succeeded", artifact=("video", output["video"]))
                return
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

    def send_file(self, file, kind=None, download=False):
        if not file or not file.is_file():
            return self.json(404, {"error": "文件尚未生成或不存在"})
        self.send_stream(file, file.stat().st_size, lambda: file.open("rb"), kind, download)

    def send_stream(self, file, length, open_stream, kind=None, download=False):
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
                f'{"attachment" if download else "inline"}; filename="{kind}.{file.suffix.lstrip(".")}"',
            )
        self.end_headers()
        if self.command != "HEAD":
            with open_stream() as stream:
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
        if path == "/sample-batch.zip":
            return self.send_file(SAMPLE, "prompt50", True)
        if path == "/native-ad":
            self.send_response(302)
            self.send_header("Location", "/native-ad/")
            self.end_headers()
            return
        if path.startswith("/native-ad/"):
            member = path.removeprefix("/native-ad/") or "index.html"
            work = NATIVE_AD / "final"
            if member == "batch.zip" and (work / "package-receipt.json").is_file():
                return self.send_file(work / member, "h3-hypit-ad-1-plus-50", True)
            if member in {"index.html", "master.mp4", "manifest.json", "progress.json",
                          "master-receipt.json", "visual-review.json", "package-receipt.json"}:
                return self.send_file(work / member)
            if re.fullmatch(r"variants/variant-0(?:0[1-9]|[1-4][0-9]|50)(?:-r2)?\.mp4", member):
                return self.send_file(work / member)
            return self.json(404, {"error": "未找到此批次的材料"})
        if path == "/delivery":
            self.send_response(302)
            self.send_header("Location", "/delivery/")
            self.end_headers()
            return
        if path.startswith("/delivery/"):
            member = path.removeprefix("/delivery/") or "index.html"
            if not (DELIVERY / "package-receipt.json").is_file():
                return self.json(404, {"error": "整批交付包尚未完成"})
            if member == "batch.zip":
                return self.send_file(DELIVERY / member, "h3-driving-ad-1-plus-50", True)
            if member in {"index.html", "master.mp4", "manifest.json", "master-receipt.json", "package-receipt.json", "NOTICE.md"}:
                return self.send_file(DELIVERY / member)
            if re.fullmatch(r"variants/variant-0(?:0[1-9]|[1-4][0-9]|50)\.mp4", member):
                return self.send_file(DELIVERY / member)
            return self.json(404, {"error": "没有找到该交付文件"})
        if path == "/realcar":
            self.send_response(302)
            self.send_header("Location", "/realcar/")
            self.end_headers()
            return
        if path.startswith("/realcar/"):
            member = path.removeprefix("/realcar/") or "index.html"
            if member == "baseline":
                self.send_response(302)
                self.send_header("Location", "/realcar/baseline/")
                self.end_headers()
                return
            if member.startswith("baseline/"):
                old = member.removeprefix("baseline/") or "index.html"
                if old in {"index.html", "comparison.mp4", "comparison.jpg", "detail.jpg", "review.json"}:
                    return self.send_file(REALCAR_PILOT / old)
            if member in {"index.html", "comparison.mp4", "comparison.jpg", "comparison-receipt.json", "review.json"}:
                return self.send_file(REALCAR_REFINEMENT / member)
            return self.json(404, {"error": "未找到该对照材料"})
        if path == "/sample":
            self.send_response(302); self.send_header("Location", "/sample/"); self.end_headers()
            return
        if path.startswith("/sample/"):
            member = path.removeprefix("/sample/") or "index.html"
            allowed = member in ("index.html", "master.mp4", "master-receipt.json", "manifest.json")
            allowed = allowed or re.fullmatch(r"variants/variant-0(?:0[1-9]|[1-4][0-9]|50)\.mp4", member)
            if not allowed or not SAMPLE.is_file():
                return self.json(404, {"error": "样批文件不可用"})
            with ZipFile(SAMPLE) as pack:
                try:
                    entry = pack.getinfo(member)
                except KeyError:
                    return self.json(404, {"error": "样批中不存在此文件"})
                return self.send_stream(Path(member), entry.file_size, lambda: pack.open(entry))
        if path.startswith("/research/"):
            return self.send_file(RESEARCH_IMAGES.get(path.removeprefix("/research/")))
        if path == "/api/config":
            return self.json(
                200,
                {
                    "app": "h3-live-studio",
                    "version": 3,
                    "batch_limit": 50,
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
        download = parse_qs(urlsplit(self.path).query).get("download") == ["1"]
        output = re.fullmatch("/jobs/(" + ID + ")/(video|shot|receipt|master|bundle)", path)
        if output:
            return self.send_file(studio.jobs.output(output[1], output[2]), output[2], download)
        variant = re.fullmatch("/jobs/(" + ID + ")/variants/(variant-0(?:0[1-9]|[1-4][0-9]|50))", path)
        if variant:
            manifest = studio.jobs.output(variant[1], "receipt")
            if manifest and manifest.name == "manifest.json":
                matches = [v for v in json.loads(manifest.read_text())["variants"] if v["id"] == variant[2]]
                base = (studio.jobs.files / variant[1]).resolve()
                if matches:
                    result = (base / matches[0]["file"]).resolve()
                    if result.is_relative_to(base):
                        return self.send_file(result, variant[2], download)
            return self.json(404, {"error": "订单成片尚不可用"})
        if path in ("/", "/edit"):
            old = path == "/edit"
            historic = parse_qs(urlsplit(self.path).query).get("job", [""])[0]
            if not old and re.fullmatch(ID, historic):
                record = studio.jobs.get(historic)
                old = bool(record and record["options"].get("mode") != "prompt50")
            return self.send_file(ROOT / "web" / ("index.html" if old else "batch.html"))
        if path == "/media/baseline.mp4":
            return self.send_file(BASELINE)
        asset = (
            path.removeprefix("/static/").lstrip("/")
        )
        file = (ROOT / "web" / asset).resolve()
        if not file.is_relative_to(ROOT / "web"):
            return self.json(404, {"error": "路径不存在"})
        self.send_file(file)

    def do_POST(self):
        if not self.local():
            return
        path = urlsplit(self.path).path
        if path == "/native-ad/resume":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 128 or json.loads(self.rfile.read(size)) != {"action": "resume"}:
                    return self.json(400, {"error": "只支持继续同一批次"})
                progress = json.loads((NATIVE_AD / "final" / "progress.json").read_text())
            except (OSError, ValueError):
                return self.json(400, {"error": "批次或请求不可用"})
            if progress["state"] != "incomplete":
                return self.json(409, {"error": "批次正在运行或已经完成"})
            with (NATIVE_AD / "resume.log").open("ab") as log:
                subprocess.Popen([sys.executable, "-u", "-m", "engine.native_ad_delivery", "--local-workers", "2"],
                                 cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            return self.json(202, {"message": "正在按同一请求号续跑，已核验的镜头和成片将复用。"})
        retry = re.fullmatch("/api/jobs/(" + ID + ")/resume", path)
        if retry:
            studio = self.server.studio
            try:
                fresh = studio.jobs.requeue_batch(retry[1])
            except ValueError as err:
                return self.json(404, {"error": str(err)})
            if fresh:
                studio.executor.submit(studio.run, retry[1])
            return self.json(202 if fresh else 200, {"job": studio.jobs.get(retry[1])})
        if path != "/api/jobs":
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
