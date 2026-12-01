"""Shared paths and immutable records for the prospectively registered R3 cohort."""
import json
import os
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
R2 = Path(os.environ.get("R3_R2_CODE", CODE.parents[1] / "r2")).resolve()
BOUNDARY = Path(os.environ.get("R3_BOUNDARY_CODE", CODE.parents[1] / "paint-boundary-pilot" / "run.py")).resolve()
CONFIG = Path(os.environ.get("R3_CONFIG", CODE.parent / "experiment.json")).resolve()
STATE = Path(os.environ.get("R3_STATE", CODE / "cohort")).resolve()
if STATE == R2 or R2 in STATE.parents:
    raise ValueError("R3 state must be separate from the R2 archive")
RUNS = STATE / "results" / "runs"
LABELS = STATE / "source-annotations"
sys.path.insert(0, str(R2 / "vendor"))
from vehicle_edit_lab.files import read_json, require, sha256, write_json

R2_DIRECTION_SHA256 = "69ca4d9228f7bc13dbae36fb5e2b0e9f32c012c9eda55df6a4edcfc9e9a3a918"
R2_WEIGHTS_SHA256 = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"

EXP = read_json(CONFIG)
require(EXP["id"] == "h3-paint-qualification-r3-predeclared", "incorrect study config")


def cases():
    return [{"id": f"{scene}-{seed + 3 * index}", "seed": seed + 3 * index, "duration": 6,
             "family": "holdout", "previous_frame": False, "affected": True, "prompt": prompt}
            for index, (scene, prompt) in enumerate(EXP["holdout"].items()) for seed in EXP["holdout_seeds"]]


def lock_record(path, record):
    if path.is_file():
        require(read_json(path) == record, f"frozen inputs changed: {path}")
    else:
        write_json(path, record)


def source(case, role="base"):
    folder = RUNS / f"{case}--{role}"
    p = folder / "video.mp4"
    require(read_json(folder / "receipt.json")["video_sha256"] == sha256(p), f"video hash mismatch: {case}/{role}")
    return p


def check_annotation_freeze():
    freeze = read_json(STATE / "source-annotation-freeze.json")
    for case in cases():
        name = case["id"]
        require(freeze["annotations"][name] == sha256(LABELS / f"{name}.json"), f"annotations changed: {name}")
        require(freeze["source_videos"][name] == sha256(source(name)), f"source changed: {name}")
    require(freeze["design_sha256"] == sha256(CONFIG), "study changed since annotation freeze")
    return freeze
