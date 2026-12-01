"""Submit and resume one bounded experiment with the existing ModelArts SSH configuration."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "h3-live-studio"))
from engine import modelarts


def call(action, key, *args):
    wrapper = "import sys;s=sys.stdin.read();exec(compile(s,'remote.py','exec'),dict(__name__='__main__',SOURCE_CODE=s))"
    command = shlex.join(["python3", "-c", wrapper, action, key, *args])
    return subprocess.run(
        [*modelarts.ssh_argv(), command],
        input=(HERE / "remote.py").read_bytes(),
        capture_output=True,
        timeout=35,
        check=True,
    ).stdout


def collect(out, job):
    original = ROOT / "h3-live-studio/engine/remote_h3.py"
    out.mkdir(parents=True, exist_ok=True)
    id_file = out / "batch-id.txt"
    if job is None:
        assert not id_file.exists(), f"Resume with --job {id_file.read_text().strip()}"
        job = str(uuid4())
        id_file.write_text(job + "\n")
        payload = base64.b64encode(original.read_bytes()).decode()
        try:
            call("start", job, payload)
        except (OSError, subprocess.SubprocessError):
            print(f"提交返回未确认，按同一作业继续查看 {job}", flush=True)
    print(job, flush=True)
    until = time.monotonic() + 480
    previous = None
    while time.monotonic() < until:
        state = json.loads(call("status", job))
        if state.get("state") != "running":
            break
        if previous != state["shots_done"]:
            print("done", state["shots_done"], flush=True)
            previous = state["shots_done"]
        time.sleep(3)
    else:
        raise TimeoutError(f"Resume --job {job}")
    (out / "remote.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    )
    if state["state"] != "succeeded":
        raise RuntimeError(json.dumps(state, ensure_ascii=False))
    for index, case in enumerate(state["cases"], 1):
        content = call("video", job, str(index))
        assert hashlib.sha256(content).hexdigest() == case["receipt"]["video_sha256"]
        (out / f"shot-{index}.mp4").write_bytes(content)
    print("remote elapsed", state["lease_path_elapsed_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument(
        "--job", help="Resume an existing experiment without submitting again"
    )
    args = p.parse_args()
    collect(args.out, args.job)
