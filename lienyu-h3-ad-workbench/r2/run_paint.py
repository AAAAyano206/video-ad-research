"""Run the paired v2 paint trial after the generation and source-only labeling stages."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from h3_runs import ROOT, cases, read_json, require, sha256, write_json


RUNS = ROOT / "results" / "runs"
ANNOTATIONS = ROOT / "annotations"


def wait_until(files, timeout):
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in files):
        if time.monotonic() >= deadline:
            raise TimeoutError(", ".join(str(path) for path in files if not path.is_file()))
        time.sleep(2)


def folder(case, role):
    return RUNS / f"{case}--{role}"


def video(case, role):
    root = folder(case, role)
    path = root / "video.mp4"
    require(sha256(path) == read_json(root / "receipt.json")["video_sha256"], "unexpected input hash")
    return path


def paint(case, role, donor, *, annotation=None, mask=None, palette=None, group="target"):
    destination = folder(case, role)
    cmd = [sys.executable, str(ROOT / "paint_v2.py"), "--source", str(video(case, "base")),
           "--donor", str(video(case, donor)), "--output-dir", str(destination),
           "--weights", str(ROOT / "assets" / "yolo11n-seg.pt"), "--palette-group", group]
    for flag, path in (("--parts-json", annotation), ("--mask-input", mask), ("--palette-from", palette)):
        if path is not None:
            cmd.extend((flag, str(path)))
    subprocess.run(cmd, check=True)
    return destination


def annotation_path(case):
    path = ANNOTATIONS / f"{case}.json"
    if path.exists():
        require(read_json(path)["source_sha256"] == sha256(video(case, "base")), f"annotation mismatch {case}")
        return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("automatic", "annotated", "seam"))
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "instances" / "segmentation"))
    Path(os.environ["YOLO_CONFIG_DIR"], "Ultralytics").mkdir(parents=True, exist_ok=True)
    if args.stage == "seam":
        shots = [item for item in cases() if item["family"] == "story"]
        first, second = [x["id"] for x in shots]
        wait_until([folder(name, "donor") / "receipt.json" for name in (first, second)], args.wait)
        independent_first = paint(first, "independent", "donor", annotation=annotation_path(first), group="seam")
        independent_second = paint(second, "independent", "donor", annotation=annotation_path(second), group="seam")
        paint(second, "locked", "donor", mask=independent_second / "masks.npz",
              palette=independent_first / "receipt.json", group="seam")
        return
    holdout = [item for item in cases() if item["family"] == "holdout"]
    if args.stage == "annotated":
        freeze = ROOT / "results" / "source-annotation-freeze.json"
        sources = [item["id"] for item in holdout]
        wait_until([ANNOTATIONS / f"{case}.json" for case in sources], args.wait)
        sources = {case: sha256(annotation_path(case)) for case in sources}
        record = {"annotations": sources, "backend": sha256(ROOT / "masks.py"),
                  "render": sha256(ROOT / "paint_v2.py"), "experiment": sha256(ROOT / "experiment.json")}
        if freeze.exists():
            require(read_json(freeze) == record, "frozen source evidence changed")
        else:
            write_json(freeze, record)
    for item in holdout:
        case = item["id"]
        if args.stage == "annotated":
            wait_until([folder(case, role) / "receipt.json" for role in ("target", "random")], args.wait)
            target = paint(case, "annotated", "target", annotation=annotation_path(case))
            paint(case, "annotated-random", "random", mask=target / "masks.npz", group="random")
        else:
            wait_until([folder(case, "target") / "receipt.json"], args.wait)
            paint(case, "automatic", "target")


if __name__ == "__main__":
    main()
