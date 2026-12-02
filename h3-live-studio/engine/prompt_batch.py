"""Create exactly one native H3 master, then deliver at most fifty local editions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .modelarts import save, ssh_argv
from .prompt_archive import package

HERE = Path(__file__).resolve().parent
CITIES = ("上海", "杭州", "成都", "武汉", "广州")
# Intentionally keep the last source frame of each excerpt out of the following range.
# All source times use half-open seconds on the fifteen-second native master.
CUTS = (
    ("完整展映", "感受设计", [(0, 15)]),
    ("开场精选", "探索细节", [(0, 12)]),
    ("收尾精选", "了解更多", [(3, 15)]),
    ("双段剪辑", "查看亮点", [(0, 4), (10, 15)]),
    ("三段剪辑", "发现更多", [(0, 3), (6, 9), (12, 15)]),
)


def normalize(options):
    text = options.get("prompt")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1200:
        raise ValueError("请输入 1 至 1200 字的母版提示词。")
    count = options.get("count", 50)
    seed = options.get("seed", 26001)
    if type(count) is not int or not 1 <= count <= 50:
        raise ValueError("每批支持 1 至 50 条派生视频。")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("种子须为 0 至 2147483647 之间的整数。")
    return {"mode": "prompt50", "prompt": text.strip(), "count": count, "seed": seed}


def plan(count):
    if type(count) is not int or not 1 <= count <= 50:
        raise ValueError("每批支持 1 至 50 份。")
    result = []
    for i in range(count):
        # Alternate layout, rotate through edits and balance city labels even for small batches.
        layout = i % 2
        cut = (i // 2) % 5
        city = CITIES[(i // 10 + cut) % 5]
        width, height = (432, 768) if layout else (768, 432)
        theme, cta, ranges = CUTS[cut]
        spans = [list(r) for r in ranges]
        result.append(
            {
                "index": i + 1,
                "id": f"variant-{i + 1:03d}",
                "format": "vertical" if layout else "wide",
                "width": width,
                "height": height,
                "fps": 24,
                "seconds": sum(b - a for a, b in ranges),
                "city": city,
                "theme": theme,
                "cta": cta,
                "edit": cut,
                "title": f"{theme} · {city} · " + ("竖屏" if layout else "横屏"),
                "source_ranges": spans,
                "audio_ranges": spans,
                "audio_role": "source_sync",
                "city_mode": "target_market",
                "cta_mode": "destination",
            }
        )
    return result


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pillow_python():
    from importlib.util import find_spec

    if find_spec("PIL") is not None:
        return sys.executable
    choices = [
        os.getenv("H3_PILLOW_PYTHON"),
        Path.home()
        / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3",
    ]
    for candidate in choices:
        if candidate and Path(candidate).is_file():
            test = subprocess.run(
                [str(candidate), "-c", "from PIL import Image, ImageFont"],
                check=False,
                capture_output=True,
            )
            if test.returncode == 0:
                return str(candidate)
    raise RuntimeError(
        "文案渲染需要 Pillow。请在启动工作台的 Python 环境安装 Pillow 或设置 H3_PILLOW_PYTHON。"
    )


def font_path():
    for path in (
        os.getenv("H3_STUDIO_FONT"),
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if path and Path(path).is_file():
            return path
    raise RuntimeError("请通过 H3_STUDIO_FONT 配置中文字库。")


def native_call(bound, action):
    bootstrap = (
        "import json,sys;envelope=json.load(sys.stdin);ns={};"
        "exec(compile(envelope['code'],'prompt_remote.py','exec'),ns);"
        "result=ns['execute'](envelope['request']);"
        "sys.stdout.buffer.write(result if isinstance(result,bytes) else json.dumps(result).encode())"
    )
    # Only fixed program text reaches the shell. The user's prompt travels inside a JSON stdin envelope.
    command = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -c ' + shlex.quote(
        bootstrap
    )
    envelope = {
        "code": (HERE / "prompt_remote.py").read_text(),
        "request": {**bound, "action": action},
    }
    run = subprocess.run(
        [*ssh_argv(), command],
        input=json.dumps(envelope).encode(),
        check=False,
        capture_output=True,
        timeout=80,
    )
    if run.returncode == 255:
        raise ConnectionError("ModelArts SSH 暂时不可达")
    if run.returncode:
        tail = run.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(tail[-1][:460] if tail else "远端母版作业未完成")
    return run.stdout if action == "video" else json.loads(run.stdout)


def get_master(work, options, emit):
    bound = {k: options[k] for k in ("prompt", "seed")}
    if "seconds" in options:
        bound["seconds"] = options["seconds"]
    bound["id"] = str(uuid.UUID(work.name))
    target, receipt = work / "master.mp4", work / "master-receipt.json"
    if receipt.exists() and target.is_file():
        meta = json.loads(receipt.read_text())
        if (
            meta["prompt"] == bound["prompt"]
            and meta["seed"] == bound["seed"]
            and ("seconds" not in bound or meta.get("seconds") == bound["seconds"])
            and sha(target) == meta["video_sha256"]
        ):
            return meta
        raise RuntimeError("已保存的母版与作业输入或摘要不符")
    deadline = time.monotonic() + 1800
    previous = None
    while time.monotonic() < deadline:
        try:
            meta = native_call(bound, "poll")
            if meta["state"] == "completed":
                data = native_call(bound, "video")
                if hashlib.sha256(data).hexdigest() != meta["video_sha256"]:
                    raise RuntimeError("母版回传指纹不一致")
                save(target, data)
                save(receipt, meta)
                return meta
        except (ConnectionError, subprocess.TimeoutExpired):
            meta = {"state": "reconnecting"}
        if previous != meta["state"]:
            msg = {
                "waiting": "原 H3 有任务，等待空闲执行位。",
                "generating": "原 H3 正在按本次提示词生成母版。",
                "reconnecting": "正在重新连接同一个母版作业。",
            }
            emit("generating", msg[meta["state"]], prompt_id=meta.get("prompt_id"))
        previous = meta["state"]
        time.sleep(2.5)
    raise TimeoutError("母版作业等待超时，可使用同一任务目录继续跟踪。")


def run_batch(work, options, emit):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    settings = normalize(options)
    # Resolve dependencies before reserving NPU capacity.
    py, font = pillow_python(), font_path()
    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            raise RuntimeError(f"请安装 {binary} 后启动工作台。")
    with (work / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = work / "batch-options.json"
        if record.is_file() and json.loads(record.read_text()) != settings:
            raise ValueError("任务号已绑定不同母版参数。")
        save(record, settings)
        meta = get_master(work, settings, emit)
        emit(
            "master_ready",
            "新母版已回传并校验，可预览。",
            filename="master.mp4",
            prompt_id=meta["prompt_id"],
            master_sha256=meta["video_sha256"],
        )
        from .prompt_editions import render_editions

        variants = render_editions(work, meta, plan(settings["count"]), py, font, emit)
        checks = sum(row["quality"]["technical_pass"] for row in variants)
        pictures = len({row["picture_sha256"] for row in variants})
        if checks != len(variants) or pictures != len(variants):
            raise RuntimeError(
                f"派生核验未通过：技术通过 {checks}，不同解码画面 {pictures}"
            )
        manifest = {
            "version": 1,
            **settings,
            "model": meta["model"],
            "platform": meta["provider"],
            "master": "master.mp4",
            "master_sha256": meta["video_sha256"],
            "master_seconds": 15,
            "h3_requests": meta["graph_count"],
            "prompt_id": meta["prompt_id"],
            "technical_pass": checks,
            "unique_pictures": pictures,
            "variants": variants,
        }
        save(work / "manifest.json", manifest)
        bundle = package(work, manifest)
        return {
            "master": work / "master.mp4",
            "manifest": work / "manifest.json",
            "video": work / variants[0]["file"],
            "bundle": bundle,
        }
