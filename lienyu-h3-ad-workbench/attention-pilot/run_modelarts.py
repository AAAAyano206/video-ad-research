"""Replay frozen H3 conditions in a private worker and collect paired shadow observations."""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ["H3_TOKEN_AUDIT_ROOT"]).resolve(strict=True)
STATE = ROOT / "state"
R2 = ROOT.parent / "lienyu-h3-ad-workbench/r2"
R3 = ROOT.parent / "r3-paint-23101-09"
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
ROLES = ["baseline", "capture-a", "capture-b", "target"]


def set_active(identifier, enabled):
    with tempfile.NamedTemporaryFile(mode="w", dir=STATE, delete=False) as staged:
        json.dump({"id": identifier, "enabled": enabled}, staged)
        staged.flush()
        os.fsync(staged.fileno())
    os.replace(staged.name, STATE / "active.json")


def sample_files(identifier):
    return list((STATE / "samples" / identifier).glob("**/*.npz"))


def run():
    require(
        ROOT.name == "h3-token-probe-v1"
        and Path(os.environ["H3_EXPERIMENT_BASE"]).resolve() == ROOT,
        "original private trial directory required",
    )
    require(
        not (ROOT / "ComfyUI/comfy/ldm/minimax/model.py").samefile(
            R2 / "ComfyUI/comfy/ldm/minimax/model.py"
        ),
        "probe cannot run in shared model source",
    )
    host = R3Host("http://127.0.0.1:8192")
    info = host.runner.req("http://127.0.0.1:8192/object_info")
    require(
        "LienyuH3ReplayInitialNoise" in info,
        "worker does not support original noise replay",
    )
    manifest_path = STATE / "design.json"
    frozen = {
        "scenes": CASES,
        "roles": ROLES,
        "blocks": [0, 25, 49],
        "steps": 4,
        "width": 384,
        "height": 256,
        "baseline_model_source_sha256": sha256(
            R2 / "ComfyUI/comfy/ldm/minimax/model.py"
        ),
        "private_model_source_sha256": sha256(
            ROOT / "ComfyUI/comfy/ldm/minimax/model.py"
        ),
        "capture_script_sha256": sha256(ROOT / "tools/probe.py"),
        "runner_sha256": sha256(Path(__file__)),
        "archive": "R3 predeclared original conditions and target-vector packages",
        "seed_policy": "first fixed seed in each scene",
    }
    if manifest_path.exists():
        require(read_json(manifest_path) == frozen, "generation design changed")
    else:
        write_json(manifest_path, frozen)
    try:
        for case in CASES:
            base_name = case + "--base"
            _, base = open_package(host.packages, base_name)
            for role in ROLES:
                stream = "target" if role == "target" else "base"
                pkg = case + "--" + stream
                ident = case + "--" + role
                _, manifest = open_package(host.packages, pkg)
                _, archived = open_package(R3 / "packages", pkg)
                require(
                    manifest == archived, "observed package differs from R3 original"
                )
                require(
                    all(
                        manifest["files"][k] == base["files"][k]
                        for k in ("latent", "noise")
                    ),
                    "unpaired noise or latent",
                )
                enabled = role != "baseline"
                set_active(ident, enabled)
                directory = STATE / "runs" / ident
                spec = {
                    "id": "qt-" + ident,
                    "seed": int(case.rsplit("-", 1)[1]),
                    "package": pkg,
                    "base_package": base_name,
                    "variant": role,
                    "attribute_id": "vehicle.paint_color",
                    "settings": {
                        "duration": 6,
                        "width": 384,
                        "height": 256,
                        "steps": 4,
                        "reference_model": False,
                    },
                }
                result = host.execute(
                    directory,
                    spec,
                    pkg,
                    extra={"case": case, "shadow_enabled": enabled},
                )
                require(
                    result["replay_received_prompt"] is False, "unexpected text input"
                )
                found = sample_files(ident)
                require(
                    bool(found) == enabled,
                    f"shadow capture availability did not match design for {ident}, found {len(found)}",
                )
                print(f"shadow {ident} sample files {len(found)}", flush=True)
    finally:
        set_active("inactive", False)


if __name__ == "__main__":
    run()
