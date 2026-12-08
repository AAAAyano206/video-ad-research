"""Read paint holdout output metrics from the released media without connecting to ModelArts."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
EVIDENCE = HERE / "evidence"
spec = spec_from_file_location("recheck_paint_registered_pipeline", HERE / "run.py")
pipeline = module_from_spec(spec)
spec.loader.exec_module(pipeline)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pcm(path):
    decoded = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", path,
         "-vn", "-f", "s16le", "-ar", "48000", "-ac", "2", "-"], timeout=15,
    )
    if len(decoded) < 500_000:
        raise ValueError(f"Incomplete stereo soundtrack: {path.name}")
    return hashlib.sha256(decoded).hexdigest()


def check():
    cv2.setNumThreads(1)
    config = pipeline.load(pipeline.PROTOCOL)
    frozen = pipeline.load(HERE / "results.json")
    if digest(pipeline.PROTOCOL) != frozen["protocol_sha256"]:
        raise ValueError("The original registration and published study do not match")
    for index, (case, record) in enumerate(frozen["masters"].items(), 1):
        source_file, mask_file = (INPUTS / f"master-{index}-{tail}" for tail in ("source.mp4", "masks.npz"))
        identity = config["masters"][case]
        if digest(source_file) != identity["video"] or digest(mask_file) != identity["mask"]:
            raise ValueError(f"Source and mask fingerprint changed: {case}")
        source = pipeline.forest.read(source_file)
        with np.load(mask_file, allow_pickle=False) as masks:
            guard = masks["protected"].astype(bool)
            paint = masks["paint"].astype(bool) & ~guard
        alpha = np.asarray([pipeline.forest.smooth(cv2.distanceTransform(frame.astype(np.uint8), cv2.DIST_L2, 5),
                                         1, config["recipe"]["matte_feather_px"]) for frame in paint])
        master = EVIDENCE / f"master-{index}-master.mp4"
        if digest(master) != record["hypit"]["master"]["file_sha256"]:
            raise ValueError(f"Delivered mother fingerprint changed: {case}")
        delivered = pipeline.forest.read(master)
        mother_audio = pcm(master)
        for name, row in record["orders"].items():
            clip = EVIDENCE / row["publication_file"]
            if digest(clip) != row["sha256"]:
                raise ValueError(f"Published media fingerprint changed: {case}, {name}")
            guide = pipeline.reference(source, alpha, config["orders"][name], config["recipe"])
            metrics, checks = pipeline.read_metrics(delivered, pipeline.forest.read(clip), guide, alpha, guard, config)
            checks["same_pcm"] = pcm(clip) == mother_audio
            expected_checks = {key: row["checks"][key] for key in checks}
            if checks != expected_checks or metrics != row["measures"]:
                raise ValueError(f"Paint first-pass readback differs: {case}, {name}")
    print(f"Matched the released first-pass paint metrics for {frozen['total_orders']} orders.")


if __name__ == "__main__":
    check()
