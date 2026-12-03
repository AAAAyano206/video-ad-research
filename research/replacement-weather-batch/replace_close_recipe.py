"""Replace a whole-timeline near-duplicate using the frozen candidate pool."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import numpy as np

from prepare import AUDIT_FRAMES, RUNTIME, SIZED, digest, dump, high, linear, load_inputs, save_guide, target
from select_pool import GATE, distance, library
from verify_guides import weather_strip


def run(work, remove):
    start = time.perf_counter()
    manifest, selected, audit = [work / name for name in ("full-guides.json", "candidate-pool.json", "full-guide-audit.json")]
    before, pool, outcome = [json.loads(path.read_text()) for path in (manifest, selected, audit)]
    occupied = before["full_motion_guides"]
    before_sha = digest(audit)
    if (len(occupied) != 100 or remove not in occupied or outcome["passes"] != outcome["compared_pairs"]-1
            or outcome["worst_pairs"][0][0] >= GATE or remove not in outcome["worst_pairs"][0][1:]
            or digest(selected) != before["original_reference_pool_sha256"]):
        raise ValueError("The audit must identify one frozen close pair among the hundred guides.")
    others = [key for key in occupied if key != remove]
    thumbnails = []
    for key in others:
        with np.load(work / "guides" / key / "controls.npz", allow_pickle=False) as data:
            thumbnails.append(weather_strip(data["guide"]))
    matched = np.asarray(thumbnails)
    source = high.read(SIZED)
    far_meta, fog_meta, far, guards, phase, horizon, lights = load_inputs()
    bottom = int(np.flatnonzero(far.any(axis=(0, 2)))[-1]+1)
    color = linear(source[:, :bottom])
    sample = np.asarray(AUDIT_FRAMES)
    prior = matched[:, sample]

    def simulate(spec, frames):
        return target(spec, source[frames, :bottom], color[frames], phase[frames], horizon[frames],
                      far[frames, :bottom], lights, frames)

    alternatives = []
    for spec in library():
        if spec.id in occupied:
            continue
        proposed, _ = simulate(spec, sample)
        proposed = np.pad(proposed, ((0,0),(0,high.H-bottom),(0,0),(0,0)), mode="edge")
        proposed[:, bottom:] = source[sample, bottom:]
        options = np.concatenate((prior, weather_strip(proposed)[None]), axis=0)
        minimum = float(distance(options, len(options)-1)[:-1].min())
        if minimum >= GATE:
            alternatives.append((minimum, spec))
    used = None
    for sample_min, spec in sorted(alternatives, key=lambda pair: (-pair[0], pair[1].id)):
        output = np.array(source)
        area_px = high.W*high.H
        for index in range(0, high.N, 12):
            region = np.arange(index, index+12)
            data, amount = simulate(spec, region)
            output[region, :bottom] = data
            area_px = min(area_px, int((amount > .10).sum(axis=(1,2)).min()))
        current = np.concatenate((matched, weather_strip(output)[None]), axis=0)
        nearest = float(distance(current, len(current)-1)[:-1].min())
        if nearest >= GATE:
            used = (spec, nearest, sample_min, output, area_px)
            break
    if used is None:
        raise ValueError("The frozen candidate pool produced no qualified replacement for the near-duplicate.")
    spec, nearest, sample_min, output, area_px = used
    if any(np.any(output[mask] != source[mask]) for mask in guards.values()):
        raise ValueError("The replacement guide changed protected pixels.")
    save_guide(work / "guides" / spec.id, spec, output, far, area_px, guards, far_meta, fog_meta)
    for path in (manifest, selected, audit, work / "weakest-pair-comparison.jpg"):
        shutil.copyfile(path, work / f"initial-{path.name}")
    pool["selected"] = [asdict(spec) if row["id"] == remove else row for row in pool["selected"]]
    pool["minimum_pairwise_area"] = min(pool["minimum_pairwise_area"], sample_min)
    revision = {"removed": remove, "added": spec.id, "original_guides_audit_sha256": before_sha,
                "min_new_pairwise_area_full_timeline": nearest, "min_new_pairwise_area_seven_frames": sample_min,
                "preceding_failed_pair": outcome["worst_pairs"][0], "seconds": time.perf_counter()-start}
    pool["one_full_timeline_replacement"] = revision
    dump(selected, pool)
    before["original_reference_pool_sha256"] = digest(selected)
    before["full_motion_guides"] = [spec.id if key == remove else key for key in occupied]
    before["revision"] = revision
    dump(manifest, before)
    dump(work / "full-timeline-adjustment.json", revision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    cli.add_argument("--replace", required=True)
    options = cli.parse_args()
    run(options.work.resolve(), options.replace)
