"""Run the three registered Q/K substitutions with the same original H3 target conditions."""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ["H3_TOKEN_WRITE_ROOT"]).resolve(strict=True)
STATE = ROOT / "state"
R2 = ROOT.parent / "lienyu-h3-ad-workbench/r2"
R3 = ROOT.parent / "r3-paint-23101-09"
PILOT = ROOT.parent / "h3-token-probe-v1"
os.environ.update(
    R3_STATE=str(STATE),
    R3_PACKAGE_ROOT=str(ROOT / "packages"),
    R3_R2_CODE=str(R2),
    R3_CONFIG=str(R3 / "experiment.json"),
)
sys.path.insert(0, str(R3 / "code"))
from h3_runs import R3Host
from vehicle_edit_lab.conditioning import open_package
from vehicle_edit_lab.files import read_json, require, sha256, write_json

CASES = [
    "overcast-tram-depot-23101",
    "sunlit-glass-arcade-23104",
    "covered-ferry-exit-23107",
]
ROLES = ["same-target", "early-base", "mid-base"]


def active(identifier, enabled):
    with tempfile.NamedTemporaryFile("w", dir=STATE, delete=False) as staged:
        json.dump({"id": identifier, "enabled": enabled}, staged)
        staged.flush()
        os.fsync(staged.fileno())
    os.replace(staged.name, STATE / "active.json")


def run():
    require(
        ROOT.name == "h3-token-write-v1"
        and Path(os.environ["H3_EXPERIMENT_BASE"]).resolve() == ROOT,
        "private worker required",
    )
    host = R3Host("http://127.0.0.1:8192")
    deployed = ROOT / "ComfyUI/comfy/ldm/minimax/model.py"
    original = R2 / "ComfyUI/comfy/ldm/minimax/model.py"
    require(
        not deployed.samefile(original)
        and sha256(original) == sha256(STATE / "source/model.py"),
        "unexpected source or worker root",
    )
    registered = {
        "cases": CASES,
        "roles": ROLES,
        "step": 0,
        "time_value": 0.0,
        "settings": {
            "duration": 6,
            "width": 384,
            "height": 256,
            "steps": 4,
            "reference_model": False,
        },
        "blocks": {"same-target": 25, "early-base": 0, "mid-base": 25},
        "heads": [0, 28],
        "source_weight_sha256": "7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5",
        "original_model_code": sha256(original),
        "private_model_code": sha256(deployed),
        "override_implementation": sha256(ROOT / "tools/override.py"),
        "driver": sha256(Path(__file__)),
        "purpose": "test numerical impact on output, all original Q/K projections still execute",
    }
    if (STATE / "design.json").exists():
        require(
            read_json(STATE / "design.json") == registered, "registered inputs changed"
        )
    else:
        write_json(STATE / "design.json", registered)
    try:
        for case in CASES:
            pkg = case + "--target"
            _, deployed_package = open_package(host.packages, pkg)
            _, prior = open_package(PILOT / "packages", pkg)
            require(
                deployed_package == prior,
                "target package differs from the reference cohort",
            )
            for role in ROLES:
                identifier = case + "--" + role
                active(identifier, True)
                job = {
                    "id": "qw-" + identifier,
                    "seed": int(case.rsplit("-", 1)[1]),
                    "attribute_id": "vehicle.paint_color",
                    "settings": registered["settings"],
                    "package": pkg,
                    "base_package": case + "--base",
                    "variant": role,
                }
                output = STATE / "runs" / identifier
                rec = host.execute(output, job, pkg, extra={"case": case, "role": role})
                require(rec["replay_received_prompt"] is False, "text reached replay")
                evidence = list((STATE / "overrides" / identifier).glob("*.json"))
                require(
                    len(evidence) == 2,
                    f"expected writeback evidence from both ranks for {identifier}, found {len(evidence)}",
                )
                print(f"writeback {identifier} two ranks verified", flush=True)
    finally:
        active("idle--idle", False)


if __name__ == "__main__":
    run()
