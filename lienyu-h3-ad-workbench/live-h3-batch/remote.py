"""One bounded ModelArts lease for three real H3 replays, with unchanged worker locks."""

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import UUID

LAB = Path.home() / "work/lienyu"
R2 = LAB / "lienyu-h3-ad-workbench/r2"
JOBS = LAB / "h3-live-batch"
STRENGTHS = (0.0, 1.5, 4.5)
SOURCE = "dusk-service-bay-12104--base"


def write(file, value):
    temp = file.with_suffix(file.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(file)


def load_adapter(root):
    import importlib.util

    spec = importlib.util.spec_from_file_location("h3_live_remote", root / "adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    assert adapter.R2 == R2 and adapter.SCENES["closing"][0] == SOURCE
    return adapter


def replay(root):
    adapter = load_adapter(root)
    for index, strength in enumerate(STRENGTHS, 1):
        child = root / f"batch-shot-{index}"
        child.mkdir()
        for name in ("scripts", "packages", "outputs"):
            (child / name).symlink_to(root / name, target_is_directory=True)
        write(child / "options.json", {"scene": "closing", "strength": strength})
        start = time.time()
        adapter.replay(child)
        write(child / "phase.json", {"replay_start": start, "replay_end": time.time()})


def supervise(root):
    start = time.monotonic()
    try:
        for name in ("scripts", "source", "ComfyUI"):
            (root / name).symlink_to(R2 / name, target_is_directory=True)
        shutil.copytree(R2 / "packages" / SOURCE, root / "packages" / SOURCE)
        shutil.copy2(R2 / "worker.sh", root / "worker.sh")
        (root / "h3_runs.py").symlink_to(root / "remote.py")
        with (root / "worker.log").open("wb") as log:
            subprocess.run(
                ["bash", root / "worker.sh", "replay"],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        adapter = load_adapter(root)
        health = adapter.health()
        assert health["ok"] and set(health["ports"]) == {8188, 8189, 8190, 8191}
        cases = []
        for index in range(1, 4):
            child = root / f"batch-shot-{index}"
            cases.append(
                {
                    name: json.loads((child / f"{name}.json").read_text())
                    for name in ("receipt", "phase")
                }
            )
        write(
            root / "terminal.json",
            {
                "state": "succeeded",
                "worker_restored": True,
                "lease_path_elapsed_s": time.monotonic() - start,
                "cases": cases,
            },
        )
    except Exception as err:
        tail = (
            (root / "worker.log").read_text(errors="replace").splitlines()[-10:]
            if (root / "worker.log").exists()
            else []
        )
        write(
            root / "terminal.json",
            {"state": "failed", "reported_error": str(err), "worker_log_tail": tail},
        )


def start(root, adapter_source):
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    (root / "remote.py").write_text(globals()["SOURCE_CODE"])
    (root / "adapter.py").write_bytes(base64.b64decode(adapter_source, validate=True))
    with (root / "supervisor.log").open("wb") as log:
        child = subprocess.Popen(
            [sys.executable, root / "remote.py", "supervise", root.name],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    write(root / "supervisor.json", {"pid": child.pid})
    print(json.dumps({"id": root.name}))


def main():
    if sys.argv[1:] == ["replay"]:
        replay(Path(os.environ["H3_EXPERIMENT_BASE"]))
        return
    action, key, *args = sys.argv[1:]
    root = JOBS / str(UUID(key))
    if action == "start":
        start(root, args[0])
    elif action == "supervise":
        supervise(root)
    elif action == "status":
        terminal = root / "terminal.json"
        if terminal.is_file():
            print(terminal.read_text())
        else:
            pid = json.loads((root / "supervisor.json").read_text())["pid"]
            os.kill(pid, 0)
            print(
                json.dumps(
                    {
                        "state": "running",
                        "shots_done": len(list(root.glob("batch-shot-*/phase.json"))),
                    }
                )
            )
    elif action == "video":
        assert json.loads((root / "terminal.json").read_text())["state"] == "succeeded"
        index = int(args[0])
        assert index in (1, 2, 3)
        with (root / f"batch-shot-{index}/video.mp4").open("rb") as video:
            shutil.copyfileobj(video, sys.stdout.buffer)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
