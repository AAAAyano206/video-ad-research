"""Start the local workstation once, or reopen the existing dashboard."""

import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def online(url):
    try:
        with urlopen(url + "api/config", timeout=1.5) as response:
            config = json.load(response)
            if config.get("app") == "h3-live-studio":
                return int(config.get("version", 1))
    except (URLError, TimeoutError, OSError, ValueError):
        pass
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-open", action="store_true")
    p.add_argument(
        "--port", type=int, default=int(os.environ.get("H3_STUDIO_PORT", "8765"))
    )
    args = p.parse_args()
    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/"
    version = online(url)
    if 0 < version < 3:
        # Older workstations can still have a live generation in progress.
        # Leave their queue and PID alone and give this version its own runtime.
        args.port += 1
        runtime = ROOT / ".runtime" / "v3"
        runtime.mkdir(exist_ok=True)
        url = f"http://127.0.0.1:{args.port}/"
        version = online(url)
    if version < 3:
        log = runtime / "server.log"
        with log.open("ab") as stream:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(ROOT / "server.py"),
                    "--port",
                    str(args.port),
                    "--runtime",
                    str(runtime),
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=stream,
                start_new_session=True,
            )
        for _ in range(80):
            if online(url) >= 3:
                if proc.poll() is None:
                    (runtime / "server.pid").write_text(str(proc.pid))
                break
            if proc.poll() is not None:
                raise SystemExit(f"工作台启动失败，请查看 {log}。")
            time.sleep(0.20)
        else:
            raise SystemExit(f"工作台尚未就绪，请查看 {log}。")
    print("H3 实时制作工作台  " + url)
    if not args.no_open:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
