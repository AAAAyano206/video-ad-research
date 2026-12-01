"""Compare two blind source-only material ratings with masks at frozen points."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from source_points import CASES, HERE, LABELS, frozen, write_json

PAINT = {"paint", "paint_reflection"}


def score(root, input_a, input_b):
    out = HERE / "results"
    key = json.loads((out / "key.json").read_text())
    ids = {i["id"] for i in key}
    ratings = []
    for slot, path in enumerate((input_a, input_b), 1):
        values = json.loads(path.read_text())
        if set(values) != ids or not set(values.values()) <= set(LABELS):
            raise ValueError("every source-only point must have one registered class")
        frozen(out / f"rater-{slot}.json", path.read_bytes())
        ratings.append(values)

    def family(v):
        return "body_paint" if v in PAINT else v

    by_group = defaultdict(Counter)
    by_arm = defaultdict(Counter)
    cross = Counter()
    points = []
    for case in CASES:
        candidates = [p for p in root.rglob("masks.npz") if case in p.parts]
        if len(candidates) != 1:
            raise ValueError(f"expected one audited mask file for {case}: {candidates}")
        with np.load(candidates[0], allow_pickle=False) as data:
            matrices = {
                k: data[k]
                for k in ("baseline_paint", "added_reflection", "added_control")
            }
        for p in [p for p in key if p["case"] == case]:
            question = p["id"]
            a, b = [r[question] for r in ratings]
            cls = family(a) if family(a) == family(b) else "unresolved"
            where = (p["frame"], p["y"], p["x"])
            selected = {k: bool(v[where]) for k, v in matrices.items()}
            if sum(selected.values()) > 1:
                raise ValueError("experimental strata should be disjoint")
            grp = p["stratum"]
            arm = next((k for k, v in selected.items() if v), "unchanged_omitted")
            by_group[grp][cls] += 1
            by_arm[arm][cls] += 1
            cross[f"{a}/{b}"] += 1
            points.append(
                dict(**p, arm=arm, rater_1=a, rater_2=b, material_agreement=cls)
            )
    all_types = Counter(p["material_agreement"] for p in points)
    result = {
        "sites": len(ids),
        "five_way_exact": sum(
            n for pair, n in cross.items() if pair.split("/")[0] == pair.split("/")[1]
        ),
        "broad_category_exact": len(ids) - all_types["unresolved"],
        "broad_classes": all_types,
        "counting": "Two independent AI raters saw only shuffled source-frame crosshairs. "
        "Paint and paint-under-reflection are combined for material agreement; disagreements stay unresolved. "
        "Sampling was stratified on source colour and prior source-only annotations, not on new variant output. "
        "Counts do not estimate clip-wide precision or strict pass rate.",
        "strata": dict(by_group),
        "mask_changes": dict(by_arm),
        "confusion": dict(cross),
        "points": points,
    }
    write_json(out / "consensus.json", result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("points", "confusion", "counting")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask_root", type=Path)
    parser.add_argument("rater_1", type=Path)
    parser.add_argument("rater_2", type=Path)
    args = parser.parse_args()
    score(args.mask_root, args.rater_1, args.rater_2)
