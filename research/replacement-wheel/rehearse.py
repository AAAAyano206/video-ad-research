"""Run one wheel order with real ModelArts and Hypit, and time the two stages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROL = ROOT / ".runtime/replacement-wheel"


def stage(name, work, *arguments):
    print(f"\n{name}", flush=True)
    start = perf_counter()
    subprocess.run([sys.executable, str(HERE / "run.py"), "--work", str(work), *map(str, arguments)],
                   cwd=ROOT, check=True)
    return round(perf_counter() - start, 3)


def run(work, strength):
    work.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    native = stage("① 读取母版和轮面跟踪，写入 H3 潜变量并做隔离权重对照", work, "--wheel",
                   "--poses", CONTROL / "geometry/poses.json", "--mattes", CONTROL / "geometry/rim-mattes.npz",
                   "--motion", CONTROL / "motion-smoothed.json", "--detail", ".84", "--strength", strength)
    delivery = stage("② 用 Hypit 导出完整六秒，对比母版尺寸、时长和原声", work,
                     "--publish-source", work / "rim-detail.mp4")
    proof = json.loads((work / "native.json").read_text())
    operations = {f"{stage}/{name}": record for stage in ("encodes", "decodes")
                  for name, record in proof[stage].items()}
    clock = {"guide_and_native_ablation_s": native, "hypit_delivery_and_checks_s": delivery,
             "visible_elapsed_s": round(perf_counter() - start, 3),
             "strength": strength,
             "reused_vae_tasks": [name for name, record in operations.items() if record.get("cache_hit") is True],
             "new_vae_tasks": [name for name, record in operations.items() if record.get("cache_hit") is False],
             "vae_cache_state_unavailable": [name for name, record in operations.items() if "cache_hit" not in record],
             "scope": "One wheel order with cached geometry, original H3 inference or verified VAE cache reuse, and new Hypit export"}
    (work / "rehearsal-timing.json").write_text(json.dumps(clock, ensure_ascii=False, indent=2) + "\n")
    print(f"\n③ 完整替换片 {work / 'delivery/replacement.mp4'}")
    print(json.dumps(clock, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    cli.add_argument("--work", type=Path, default=ROOT / ".runtime/leadership-live" / timestamp)
    cli.add_argument("--strength", type=float, default=1.14)
    args = cli.parse_args()
    if not 0 < args.strength <= 1.5:
        cli.error("--strength must be positive and no greater than 1.5")
    run(args.work.resolve(), args.strength)
