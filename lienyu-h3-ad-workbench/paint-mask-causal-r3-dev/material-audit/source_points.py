"""Freeze source-only material questions before opening experimental outputs."""

import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parents[1]
COHORT = WORKBENCH / "paint-qualification/r3-run/cohort"
sys.path.insert(0, str(WORKBENCH / "r2"))
import paint_parts

CASES = (
    "overcast-tram-depot-23103",
    "sunlit-glass-arcade-23106",
    "covered-ferry-exit-23107",
)
TIMES = (12, 52, 91, 131)
SEED = 2310308
LABELS = ("paint", "paint_reflection", "physical_part", "background", "uncertain")


def frozen(path, payload):
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"pre-existing file differs: {path}")
    if not path.exists():
        path.write_bytes(payload)


def write_json(path, value):
    frozen(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def marker(image, x, y):
    # Leave the central pixel and its immediate neighbours uncovered.
    for color, width in (((10, 10, 10), 3), ((0, 255, 255), 1)):
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            cv2.line(
                image,
                (x + dx * 4, y + dy * 4),
                (x + dx * 14, y + dy * 14),
                color,
                width,
            )


def card(pic, x, y, code):
    overview = cv2.resize(pic, (240, 160), interpolation=cv2.INTER_AREA)
    marker(overview, round(x * 240 / pic.shape[1]), round(y * 160 / pic.shape[0]))
    pad = 26
    padded = cv2.copyMakeBorder(pic, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    zoom = cv2.resize(
        padded[y : y + 2 * pad + 1, x : x + 2 * pad + 1],
        (159, 159),
        interpolation=cv2.INTER_NEAREST,
    )
    marker(zoom, 79, 79)
    canvas = np.full((194, 412, 3), 248, np.uint8)
    canvas[26:186, 4:244] = overview
    canvas[26:185, 249:408] = zoom
    cv2.putText(
        canvas,
        code,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (25, 25, 30),
        1,
        cv2.LINE_AA,
    )
    return canvas


def sample():
    out = HERE / "results"
    blind = out / "panels"
    blind.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    sites = []
    inputs = {}
    counts = []
    for case in CASES:
        src = COHORT / "source-only" / case / "source.mp4"
        masks = COHORT / "masks" / case / "revised.npz"
        annotation = COHORT / "source-annotations" / f"{case}.json"
        inputs[case] = {p.name: paint_parts.digest(p) for p in (src, masks, annotation)}
        labels = json.loads(annotation.read_text())
        assert labels["source_sha256"] == inputs[case][src.name]
        reflect = [part for part in labels["exclude"] if part["kind"] == "reflection"]
        frames, rate = paint_parts.decode(src)
        assert len(frames) == 144 and rate == 24
        with np.load(masks, allow_pickle=False) as data:
            base = data["paint"].astype(bool)
            fg = data["foreground"].astype(bool)
        for t in TIMES:
            pic = frames[t]
            weak, _ = paint_parts.red_support(pic)
            refl = paint_parts.annotation_polygons(reflect, t, pic.shape[:2])
            outside = weak & fg[t] & ~base[t]
            strata = {
                "red_reflection_omitted": outside & refl,
                "red_elsewhere_omitted": outside & ~refl,
                "frozen_paint": base[t],
            }
            for group, pool in strata.items():
                coords = np.argwhere(pool)
                picks = []
                for _ in range(2):
                    if not len(coords):
                        break
                    y, x = map(int, coords[rng.randrange(len(coords))])
                    picks.append((x, y))
                    coords = coords[
                        ((coords[:, 1] - x) ** 2 + (coords[:, 0] - y) ** 2) >= 6**2
                    ]
                counts.append([case, t, group, int(pool.sum()), len(picks)])
                sites.extend((case, t, group, x, y, pic) for x, y in picks)
    rng.shuffle(sites)
    lookup = []
    cards = []
    for i, (case, t, group, x, y, pic) in enumerate(sites, 1):
        code = f"S{i:03d}"
        lookup.append(
            {"id": code, "case": case, "frame": t, "stratum": group, "x": x, "y": y}
        )
        cards.append(card(pic, x, y, code))
    for start in range(0, len(cards), 6):
        sheet = np.full((3 * 194, 2 * 412, 3), 248, np.uint8)
        for i, item in enumerate(cards[start : start + 6]):
            row, col = divmod(i, 2)
            sheet[row * 194 : (row + 1) * 194, col * 412 : (col + 1) * 412] = item
        ok, buf = cv2.imencode(".png", sheet)
        if not ok:
            raise ValueError("image encoding failed")
        frozen(blind / f"sheet-{start // 6 + 1:02d}.png", buf.tobytes())
    write_json(
        out / "source-design.json",
        {
            "seed": SEED,
            "frames": list(TIMES),
            "inputs": inputs,
            "eligible_and_drawn": counts,
            "source_only": True,
            "design": "Each source, each of four fixed times, up to two uniform points, separated by 6 px, "
            "in each of three strata. No supplemental sites if a pool is empty. Classes externally judged on source alone. "
            "Report counts, not an area-weighted estimate or whole-video score.",
            "classes": LABELS,
            "blind_panels": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(blind.glob("*.png"))
            },
        },
    )
    write_json(out / "key.json", lookup)
    print(len(sites), "frozen source-only sites")


if __name__ == "__main__":
    sample()
