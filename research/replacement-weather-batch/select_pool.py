"""Select perceptually separated controls before requesting ModelArts time."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import time

import cv2
import numpy as np

from prepare import (AUDIT_FRAMES, PILOTS, RUNTIME, SIZED, Recipe, digest, dump, high,
                     linear, load_inputs, recipes, save_guide, target)

GATE = .05


def library():
    for recipe, motion in product(recipes(), ("steady", "approaching", "clearing")):
        key = recipe.id if motion == "steady" else f"{recipe.id}-{motion}"
        yield Recipe(key, recipe.profile, recipe.center_x_normalized, recipe.peak_weight, motion)


def choose(work):
    cv2.setNumThreads(2)
    start = time.perf_counter()
    far_meta, _, far, _, phase, horizon, lights = load_inputs()
    sample = np.asarray(AUDIT_FRAMES)
    frames = high.read(SIZED)[sample]
    colors = linear(frames)
    pool = list(library())
    vectors = []
    for recipe in pool:
        guide, _ = target(recipe, frames, colors, phase[sample], horizon[sample], far[sample], lights, sample)
        down = np.stack([cv2.resize(frame[:200], (72, 25), interpolation=cv2.INTER_AREA) for frame in guide])
        vectors.append(down.astype(np.int16))
    vectors = np.asarray(vectors)
    chosen = []
    nearest = np.full(len(vectors), np.inf, dtype=np.float32)
    minimum = 1.
    for seed in [next(i for i, item in enumerate(pool) if item.id == key) for key in PILOTS]:
        if nearest[seed] >= GATE:
            minimum = min(minimum, float(nearest[seed]))
            chosen.append(seed)
            nearest = np.minimum(nearest, distance(vectors, seed))
    while len(chosen) < 100:
        index = int(np.argmax(nearest))
        if nearest[index] < GATE:
            break
        minimum = min(minimum, float(nearest[index]))
        chosen.append(index)
        nearest = np.minimum(nearest, distance(vectors, index))
    dump(work / "candidate-pool.json", {
        "status": "distinct_cpu_guides", "frame_ids": list(AUDIT_FRAMES),
        "sized_source_sha256": far_meta["sized_source_sha256"], "initial_recipes": len(vectors),
        "minimum_pairwise_area": minimum, "minimum_area_fraction_required": GATE,
        "minimum_rgb_diff_to_count": 4, "selected": [asdict(pool[i]) for i in chosen],
        "scope": "coastal fog only, coverage in space and time. Numeric guide-level screen, ModelArts output may not stay distinct.",
        "guide_selection_seconds": time.perf_counter() - start,
    })


def distance(vectors, index):
    # Process small groups to avoid allocating hundreds of MB of differences.
    spans = []
    for start in range(0, len(vectors), 30):
        color_difference = np.abs(vectors[start:start+30] - vectors[index]).mean(axis=-1)
        spans.extend(np.median(np.mean(color_difference >= 4., axis=(2, 3)), axis=1))
    return np.asarray(spans, dtype=np.float32)


def build_selected(work, count, jobs):
    start = time.perf_counter()
    far_meta, fog_meta, far, guards, phase, horizon, lights = load_inputs()
    index = work / "candidate-pool.json"
    data = json.loads(index.read_text())
    if data["sized_source_sha256"] != digest(SIZED):
        raise ValueError("The selected 100 recipe controls belong to a different H3 master.")
    source = high.read(SIZED)
    bottom = int(np.flatnonzero(far.any(axis=(0, 2)))[-1]+1)
    color = linear(source[:, :bottom])
    locks = np.logical_or.reduce([guard[:, :bottom] for guard in guards.values()])
    if count > len(data["selected"]):
        raise ValueError("Requested both too many recipe controls and unvalidated differences.")
    def save_one(row):
        candidate = Recipe(**row)
        chosen = work / "guides" / candidate.id
        if (chosen / "control.json").is_file():
            record = json.loads((chosen / "control.json").read_text())
            if record["recipe"] == row and digest(chosen / "controls.npz") == record["controls_sha256"]:
                return candidate.id
        guide = np.array(source)
        qualifying_area = high.H*high.W
        for lower in range(0, high.N, 12):
            selection = np.arange(lower, lower+12)
            region = source[selection, :bottom]
            edit, area = target(candidate, region, color[selection], phase[selection], horizon[selection],
                                far[selection, :bottom], lights, selection)
            if np.any(np.any(edit != region, axis=-1) & locks[selection]):
                raise ValueError("The full registered sequence changed protected pixels.")
            guide[selection, :bottom] = edit
            qualifying_area = min(qualifying_area, int((area > .10).sum(axis=(1, 2)).min()))
        save_guide(chosen, candidate, guide, far, qualifying_area, guards, far_meta, fog_meta)
        return candidate.id

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        ready = list(executor.map(save_one, data["selected"][:count]))
    dump(work / "full-guides.json", {"status": "guides_only", "original_reference_pool_sha256": digest(index),
                                   "full_motion_guides": ready, "seconds": time.perf_counter() - start})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    cli.add_argument("--build-top", type=int, metavar="COUNT")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
    args = cli.parse_args()
    if args.build_top is None:
        choose(args.work.resolve())
    else:
        if args.build_top < 1:
            cli.error("COUNT must be positive.")
        build_selected(args.work.resolve(), args.build_top, args.jobs)
