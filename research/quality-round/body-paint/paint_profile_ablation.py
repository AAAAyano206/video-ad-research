"""Test Hypit compression on unchanged accepted RGB intermediates."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paint_temporal import BASE, WORK, format_trial, quality, render


def trial(previous, keys, profile):
    origin = WORK / previous
    folder = WORK / (previous + f"-crf{profile}")
    decoded = folder / "decoded"
    decoded.mkdir(parents=True, exist_ok=True)
    evidence = quality.retake.read(origin / "decoded/receipts.json")
    order = {row["id"]:row for row in evidence["orders"]}
    for key in keys:
        source = origin / "decoded" / f"{key}.mp4"
        link = decoded / source.name
        if not link.exists():
            link.symlink_to(source)
        if render.digest(link) != order[key]["source_sha256"]:
            raise ValueError(f"{key}: RGB staging changed before Hypit format ablation")
    for name in ("basis", "basis.json"):
        link = folder / name
        if not link.exists():
            link.symlink_to(BASE / name)
    render.dump(decoded / "receipts.json", evidence | {"orders":[order[key] for key in keys]})
    old = quality.retake.read(BASE / "delivery/delivery.json")
    for row in old["variants"]:
        if row["id"] in keys:
            row["delivery_crf"] = profile
    format_trial.export(folder, keys, old)
    report = format_trial.score(folder, keys)
    print({"arm":folder.name, "outcomes":{key:row["automatic_screen_pass"]
          for key,row in report["variants"].items()}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--profile",type=int,choices=(0,2,4,8),action="append",required=True)
    params = parser.parse_args()
    if Path(params.arm).name != params.arm or not params.arm.startswith("paint-"):
        parser.error("Input must be a completed paint run")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda profile: trial(params.arm, params.ids, profile), params.profile))
