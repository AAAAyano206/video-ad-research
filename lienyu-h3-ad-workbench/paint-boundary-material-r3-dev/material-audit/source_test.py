"""Ask two observers which materials a fixed four-pixel boundary rule reaches."""

import argparse
import hashlib
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT.parent / "paint-mask-causal-r3-dev/material-audit"
OUT = HERE / "results"
spec = importlib.util.spec_from_file_location(
    "material_cards", PREVIOUS / "source_points.py"
)
cards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cards)
TIMES = (18, 57, 96, 135)
SEED = 2310309


def load(path):
    return json.loads(path.read_text())


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    cards.write_json(
        OUT / "protocol.json",
        {
            "times": TIMES,
            "seed": SEED,
            "cases": cards.CASES,
            "stages": "Freeze code/protocol; obtain masks; draw source-material queries; lock both independent blind ratings; score.",
            "strata": {
                "added_glass": 2,
                "added_wheels": 2,
                "prior_paint": 1,
                "other_glass_wheel_interior": 1,
            },
            "draw": "Each of these four fixed frames per clip: random uniform pixel in each stratum, no replacement. "
            "Two from one stratum must be at least six pixels apart. Keep empty draws and disagreements.",
            "decision": "A material error confirmed independently in the new boundary additions counts against using the rule "
            "automatically. A favorable point count on three exposed videos cannot replace fresh strict qualification.",
            "label_classes": cards.LABELS,
            "test_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )


def sample():
    protocol()
    rng = random.Random(SEED)
    all_sites, all_counts, origins = [], [], {}
    for case in cards.CASES:
        src = cards.COHORT / "source-only" / case / "source.mp4"
        mask = ROOT / "results" / case / "masks.npz"
        frames, rate = cards.paint_parts.decode(src)
        assert len(frames) == 144 and rate == 24
        origins[case] = {
            "source_sha256": cards.paint_parts.digest(src),
            "masks_sha256": cards.paint_parts.digest(mask),
        }
        with np.load(mask, allow_pickle=False) as saved:
            mats = {
                k: saved[k].astype(bool)
                for k in (
                    "previous_f_paint",
                    "glass_label",
                    "wheels_label",
                    "glass_ring",
                    "wheels_ring",
                    "added_glass",
                    "added_wheels",
                )
            }
        for t in TIMES:
            interior = (
                (mats["glass_label"][t] | mats["wheels_label"][t])
                & ~(mats["glass_ring"][t] | mats["wheels_ring"][t])
                & ~mats["previous_f_paint"][t]
            )
            groups = (
                ("added_glass", mats["added_glass"][t], 2),
                ("added_wheels", mats["added_wheels"][t], 2),
                ("prior_paint", mats["previous_f_paint"][t], 1),
                ("other_glass_wheel_interior", interior, 1),
            )
            for group, pool, number in groups:
                coords = np.argwhere(pool)
                selected = []
                for _ in range(number):
                    if not len(coords):
                        break
                    y, x = map(int, coords[rng.randrange(len(coords))])
                    selected.append((x, y))
                    coords = coords[
                        (coords[:, 0] - y) ** 2 + (coords[:, 1] - x) ** 2 >= 36
                    ]
                all_counts.append(
                    {
                        "case": case,
                        "frame": t,
                        "group": group,
                        "pool": int(pool.sum()),
                        "selected": len(selected),
                    }
                )
                all_sites.extend((case, t, group, x, y, frames[t]) for x, y in selected)
    rng.shuffle(all_sites)
    key, draws = [], []
    for i, (case, t, group, x, y, frame) in enumerate(all_sites, 1):
        code = f"M{i:03d}"
        key.append(
            {"id": code, "case": case, "frame": t, "group": group, "x": x, "y": y}
        )
        draws.append(cards.card(frame, x, y, code))
    panels = OUT / "panels"
    panels.mkdir(exist_ok=True)
    for start in range(0, len(draws), 6):
        sheet = np.full((582, 824, 3), 248, np.uint8)
        for i, item in enumerate(draws[start : start + 6]):
            row, col = divmod(i, 2)
            sheet[row * 194 : (row + 1) * 194, col * 412 : (col + 1) * 412] = item
        ok, buf = cv2.imencode(".png", sheet)
        assert ok
        cards.frozen(panels / f"sheet-{start // 6 + 1:02d}.png", buf.tobytes())
    cards.write_json(OUT / "key.json", key)
    cards.write_json(
        OUT / "draw.json",
        {
            "inputs": origins,
            "counts": all_counts,
            "sites": len(key),
            "panels": {
                p.name: cards.paint_parts.digest(p)
                for p in sorted(panels.glob("*.png"))
            },
        },
    )
    print(f"{len(key)} blinded source-only sites")


def score(raters):
    key = load(OUT / "key.json")
    data = []
    for i, path in enumerate(raters, 1):
        answers = load(path)
        assert set(answers) == {p["id"] for p in key} and set(answers.values()) <= set(
            cards.LABELS
        )
        cards.frozen(OUT / f"rater-{i}.json", path.read_bytes())
        data.append(answers)

    def family(label):
        return "paint" if label.startswith("paint") else label

    def broad(a, b):
        return family(a) if family(a) == family(b) else "unresolved"

    points = []
    totals = defaultdict(Counter)
    by_case = defaultdict(lambda: defaultdict(Counter))
    for site in key:
        a, b = [r[site["id"]] for r in data]
        outcome = broad(a, b)
        points.append({**site, "rater_a": a, "rater_b": b, "material": outcome})
        totals[site["group"]][outcome] += 1
        by_case[site["case"]][site["group"]][outcome] += 1
    legacy = load(PREVIOUS / "results/consensus.json")
    backcheck = defaultdict(Counter)
    reused = []
    for case in cards.CASES:
        with np.load(
            ROOT / "results" / case / "masks.npz", allow_pickle=False
        ) as saved:
            add = {k: saved[k].astype(bool) for k in ("added_glass", "added_wheels")}
        for p in (p for p in legacy["points"] if p["case"] == case):
            idx = p["frame"], p["y"], p["x"]
            area = next((k for k, v in add.items() if v[idx]), "not_added")
            backcheck[p["material_agreement"]][area] += 1
            reused.append(
                {
                    "id": p["id"],
                    "case": case,
                    "arm_08": p["arm"],
                    "broad_08": p["material_agreement"],
                    "boundary_09": area,
                }
            )
    result = {
        "source_points": points,
        "new_sample_by_group": totals,
        "new_sample_by_case": by_case,
        "five_way_agreements": sum(p["rater_a"] == p["rater_b"] for p in points),
        "broad_agreements": sum(p["material"] != "unresolved" for p in points),
        "prior_development_points": backcheck,
        "prior_point_details": reused,
        "scope": "Stratified at changed and comparison positions. Two independent AI observers. "
        "Point counts do not estimate whole-clip accuracy. Prior development points were already exposed and are reported separately.",
    }
    cards.write_json(OUT / "score.json", result)
    print(json.dumps({"new": totals, "old": backcheck}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "sample", "score"))
    parser.add_argument("ratings", type=Path, nargs="*")
    args = parser.parse_args()
    if args.stage == "freeze":
        protocol()
    elif args.stage == "sample":
        sample()
    else:
        assert len(args.ratings) == 2
        score(args.ratings)
