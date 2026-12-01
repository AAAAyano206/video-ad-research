"""Submit the frozen twelve-request camera/vehicle pilot to the original H3 worker."""

from __future__ import annotations

import fcntl
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R2 = Path(
    os.environ.get(
        "CAMERA_PILOT_R2", ROOT.parent / "lienyu-h3-ad-workbench" / "r2"
    )
).resolve(strict=True)
sys.path.insert(0, str(R2 / "vendor"))

from vehicle_edit_lab.files import read_json, require, sha256, write_json
from vehicle_edit_lab.modelarts import ModelArts

DESIGN = read_json(ROOT / "design.json")
STATE = ROOT / "results" / "native"
SETTINGS = {
    "duration": DESIGN["settings"]["duration_seconds"],
    "width": DESIGN["settings"]["width"],
    "height": DESIGN["settings"]["height"],
    "steps": DESIGN["settings"]["steps"],
    "reference_model": DESIGN["settings"]["reference_model"],
}


def job_id(arm: str, seed: int) -> str:
    return f"{arm}-{seed}"


def main() -> None:
    require(DESIGN["status"] == "frozen_before_submission", "design is not frozen")
    require(
        len(DESIGN["arms"]) * len(DESIGN["seeds"]) == DESIGN["request_count"] == 12,
        "expected twelve frozen requests",
    )
    require(os.environ["H3_EXPERIMENT_BASE"] == str(ROOT), "experiment root mismatch")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        host = ModelArts(STATE)
        object_info = host.runner.req("http://127.0.0.1:8192/object_info")
        needed = {"LienyuH3ExportConditionPackage", "LienyuH3RecordInitialNoise"}
        require(
            needed <= object_info.keys(),
            f"worker missing capture nodes: {needed - object_info.keys()}",
        )
        submitted = []
        for seed in DESIGN["seeds"]:
            for arm, instruction in DESIGN["arms"].items():
                name = job_id(arm, seed)
                prompt = DESIGN["common_prompt"] + " " + instruction
                job = {"id": name, "seed": seed, "settings": SETTINGS, "variant": arm}
                result = host.execute(
                    STATE / "results" / "runs" / name,
                    job,
                    name,
                    prompt=prompt,
                    extra={
                        "experiment_id": DESIGN["experiment_id"],
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "prompted_generation": True,
                    },
                )
                submitted.append(
                    {
                        "id": name,
                        "seed": seed,
                        "arm": arm,
                        "prompt_id": result["prompt_id"],
                        "video_sha256": result["video_sha256"],
                        "payloads": result["payloads"],
                    }
                )
        summary = {
            "experiment_id": DESIGN["experiment_id"],
            "design_sha256": sha256(ROOT / "design.json"),
            "model": DESIGN["model"],
            "request_count": len(submitted),
            "requests": submitted,
        }
        target = STATE / "submission-summary.json"
        if target.exists():
            require(
                read_json(target) == summary, "completed submission summary changed"
            )
        else:
            write_json(target, summary)


if __name__ == "__main__":
    main()
