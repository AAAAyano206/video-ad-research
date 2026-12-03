"""Retry motion-only wheel screening failures with one fixed high-frequency profile."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from batch import CRF, DEFAULT, DETAIL, HERE, Shot, native, orders, read
from render_delivery import bind_guide


AUDIT = importlib.util.spec_from_file_location("wheel_retry_audit", HERE / "audit.py")
audit = importlib.util.module_from_spec(AUDIT)
AUDIT.loader.exec_module(audit)
MOVING = ("front_rolling_phase", "rear_rolling_phase")
RETRY_DETAIL = 1.


def eligible(checks):
    return (any(not checks[name] for name in MOVING)
            and all(value for name, value in checks.items() if name not in MOVING))


def route(shot, baseline_review, out):
    baseline = shot.work / "delivery"
    neutral_dir = shot.work / "native/neutral"
    neutral_file = neutral_dir / "decode/hero.mp4"
    neutral_record = read(neutral_dir / "decode/decode.json")
    native.delivery.require_hash(neutral_file, neutral_record["output_sha256"])
    neutral = native.high.read(neutral_file).astype(np.float32)
    scores = read(baseline_review)
    ids = [row[0] for row in orders()]
    if scores["source"] != shot.lineage or list(scores["orders"]) != ids or scores["exported_checked"] != 100:
        raise ValueError("Routing requires the exact 100 audited original candidates")
    records = {}
    for key in ids:
        record = read(baseline / f"{key}.json")
        native.delivery.require_hash(baseline / f"{key}.mp4", record["delivery"]["file_sha256"])
        if (record["original_h3"]["high_frequency_guide_share"] != DETAIL
                or scores["orders"][key]["hypit_file_sha256"] != record["delivery"]["file_sha256"]):
            raise ValueError(f"{key}: route inputs do not match the shared original procedure")
        records[key] = record
    delivery = out / "delivery"
    delivery.mkdir(parents=True)
    os.link(baseline / "master.mp4", delivery / "master.mp4")
    all_retry = [key for key in ids if eligible(scores["orders"][key]["screen"])]
    checked = {}
    if all_retry:
        checker = audit.WheelAudit(shot, delivery / "master.mp4")
        ffmpeg, ffprobe = (shutil.which(name) for name in ("ffmpeg", "ffprobe"))
        if not ffmpeg or not ffprobe:
            raise RuntimeError("FFmpeg and FFprobe are required for the local reroute")
        builds = out / "hypit"
        builds.mkdir()
        for offset in range(0, len(all_retry), 12):
            chunk = all_retry[offset:offset + 12]
            sources = {}
            expected = {}
            for key in chunk:
                original = records[key]["original_h3"]
                native_folder, guide, _ = bind_guide(shot, key)
                isolated = native_folder / "isolated/hero.mp4"
                native.delivery.require_hash(isolated, original["decode_sha256"])
                native.delivery.require_hash(guide, original["guide_sha256"])
                trial = native.part_picture(shot.plate, shot.matte, native.high.read(isolated).astype(np.float32) - neutral,
                                            native.high.read(guide), RETRY_DETAIL)
                candidate = out / f"{key}-retry-input.mp4"
                native.high.output(candidate, trial, 0)
                sources[key], expected[key] = candidate, native.digest(candidate)
            run = native.delivery.group_build(builds, f"higher-frequency-{offset // 12 + 1:02}", sources, expected,
                                               ffmpeg, ffprobe, 3, CRF, shot.sound, shot.mother["master_frame_hashes"])
            for row in run["outputs"]:
                key = row["id"]
                _, guide, guide_receipt = bind_guide(shot, key)
                video = native.delivery.verified_output(builds / run["run"], row)
                actual, reference = native.high.read(video), native.high.read(guide)
                groups = guide_receipt["structure"]["groups"]
                phases = audit.measure_phase(checker, actual, lambda number: checker.phase(reference, number), groups)
                guard = checker.difference(actual)
                checks = audit.screen(guard, phases)
                select = all(checks.values())
                checked[key] = {"selected": select, "screen": checks, "phase": phases, "guard": guard,
                                "baseline_screen": scores["orders"][key]["screen"],
                                "baseline_sha256": records[key]["delivery"]["file_sha256"],
                                "retry_sha256": row["file_sha256"], "attempted_detail": RETRY_DETAIL,
                                "hypit": run["build"]}
                if select:
                    original = records[key]
                    original["routing_selection"] = {
                        "rule": "retry the same fixed high-frequency profile only after motion-only screen failures",
                        "unchanged_eight_gate": True, "baseline_media_sha256": checked[key]["baseline_sha256"],
                        "baseline_delivery_method_sha256": original["delivery_method_sha256"],
                    }
                    original["original_h3"]["high_frequency_guide_share"] = RETRY_DETAIL
                    original["original_h3"]["source_sha256"] = expected[key]
                    original["hypit"] = run["build"]
                    original["variants_in_hypit_build"] = len(chunk)
                    original["delivery"] = row
                    original["delivery_method_sha256"] = hashlib.sha256((
                        original["delivery_method_sha256"] + native.digest(Path(__file__))
                    ).encode()).hexdigest()
                    os.link(video, delivery / f"{key}.mp4")
    for key in ids:
        target = delivery / f"{key}.mp4"
        if not target.exists():
            os.link(baseline / f"{key}.mp4", target)
        native.delivery.require_hash(target, records[key]["delivery"]["file_sha256"])
        native.dump(delivery / f"{key}.json", records[key])
    result = {
        "source": shot.lineage, "selected": [key for key, row in checked.items() if row["selected"]],
        "retry_candidates": all_retry, "failed_or_endorsed_attempts_retained": checked,
        "baseline_review_sha256": native.digest(baseline_review), "native_model_calls": 0,
    }
    native.dump(out / "routing.json", result)
    print(f"Selected {len(result['selected'])}/{len(all_retry)} measured retries; 100 delivery files verified in {delivery}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--baseline-review", type=Path, help="Complete review assembled from verified group audits")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out.resolve()
    if path.exists():
        parser.error("Choose a fresh alternate delivery folder")
    cv2.setNumThreads(1)
    shot = Shot(args.work.resolve())
    review = args.baseline_review.resolve() if args.baseline_review else shot.work / "review/summary.json"
    route(shot, review, path)


if __name__ == "__main__":
    main()
