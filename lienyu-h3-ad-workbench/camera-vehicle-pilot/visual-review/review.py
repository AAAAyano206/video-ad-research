"""Prepare anonymous clips and score independently observed vehicle and camera motion."""

import argparse
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RULES = json.loads((HERE / "protocol.json").read_text())
AXES = ("car", "camera", "continuity", "nose", "travel")
TRUTH = {
    "parked": {"car": "parked", "camera": "fixed"},
    "forward": {"car": "forward", "camera": "fixed"},
    "reverse": {"car": "reverse", "camera": "fixed"},
    "dolly": {"car": "parked", "camera": "withdraw"},
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock(path, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen contents changed: {path}")
    else:
        path.write_bytes(data)


def load(path):
    return json.loads(path.read_text())


def packets(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_packets",
        "-show_entries",
        "packet=stream_index,data_hash",
        "-show_data_hash",
        "sha256",
        "-of",
        "compact",
        str(path),
    ]
    return hashlib.sha256(subprocess.check_output(cmd)).hexdigest()


def grid(frames, indices, cols, size, path):
    label = 21
    width, height = size
    rows = (len(indices) + cols - 1) // cols
    board = Image.new("RGB", (cols * width, rows * (height + label)), "#ECF2F3")
    d = ImageDraw.Draw(board)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    for cell, idx in enumerate(indices):
        r, c = divmod(cell, cols)
        x = c * width
        y = r * (height + label)
        board.paste(
            Image.fromarray(frames[idx]).resize(size, Image.Resampling.LANCZOS),
            (x, y + label),
        )
        d.text((x + 4, y + 2), f"{idx:03d}", font=font, fill="#14303a")
    board.save(path, quality=90)


def pack(manifest):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = load(manifest)
    assert len(cases) == 12 and Counter(c["arm"] for c in cases) == Counter(
        {k: 3 for k in TRUTH}
    )
    rng = random.Random(2410311)
    rng.shuffle(cases)
    keys = {}
    for j, case in enumerate(cases, 1):
        src = Path(case["video"]).resolve(strict=True)
        code = f"V{j:02d}"
        public = OUT / "blind" / code
        public.mkdir(parents=True, exist_ok=True)
        movie = public / "clip.mp4"
        if not movie.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(src),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(movie),
                ],
                check=True,
            )
        packet_hash = packets(src)
        assert packets(movie) == packet_hash
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(movie),
                "-map",
                "0:v:0",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 256, 384, 3)
        assert len(frames) == 144
        grid(
            frames,
            [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 143],
            4,
            (256, 171),
            public / "overview.jpg",
        )
        for start in range(0, 144, 36):
            grid(
                frames,
                range(start, start + 36),
                6,
                (196, 131),
                public / f"frames-{start:03d}.jpg",
            )
        keys[code] = {
            "native_id": case["native_id"],
            "arm": case["arm"],
            "seed": case["seed"],
            "source_sha256": sha(src),
            "blind_mp4_sha256": sha(movie),
            "same_packet_payload_digests": packet_hash,
        }
    lock(OUT / "key.json", keys)
    lock(
        OUT / "panel-freeze.json",
        {
            "protocol": sha(HERE / "protocol.json"),
            "mapping_sha256": sha(OUT / "key.json"),
            "blinded_files": {
                str(p.relative_to(OUT / "blind")): sha(p)
                for p in sorted((OUT / "blind").rglob("*"))
                if p.is_file()
            },
        },
    )
    print("frozen", len(keys), "anonymous six-second original H3 clips")


def validate(path, allowed):
    record = load(path)
    assert set(record) == set(allowed), (
        "unreviewed/extra clips",
        set(allowed) ^ set(record),
    )
    for val in record.values():
        assert all(val[a] in RULES[a] for a in AXES)
        assert isinstance(val["evidence"], str) and len(val["evidence"].strip()) >= 8
    return record


def compare(a, b):
    keys = sorted(load(OUT / "key.json"))
    one = validate(a, keys)
    two = validate(b, keys)
    lock(OUT / "reader-1.json", one)
    lock(OUT / "reader-2.json", two)
    disputes = {k: [ax for ax in AXES if one[k][ax] != two[k][ax]] for k in keys}
    disputes = {k: v for k, v in disputes.items() if v}
    lock(OUT / "disputed.json", disputes)
    return disputes


def score(a, b, c):
    disputes = compare(a, b)
    third = validate(c, disputes) if disputes else {}
    if disputes:
        lock(OUT / "reader-3.json", third)
    one, two = load(OUT / "reader-1.json"), load(OUT / "reader-2.json")
    result = []
    totals = defaultdict(Counter)
    camera = Counter()
    car = Counter()
    for key, src in load(OUT / "key.json").items():
        expect = {**TRUTH[src["arm"]], "continuity": "continuous", "nose": "right"}
        observed = {}
        for ax in AXES:
            x, y = one[key][ax], two[key][ax]
            if x == y:
                observed[ax] = x
            else:
                z = third[key][ax]
                observed[ax] = z if z in (x, y) else "uncertain"
        hit = {ax: expected == observed[ax] for ax, expected in expect.items()}
        if src["arm"] in ("forward", "reverse"):
            requested_travel = "right" if src["arm"] == "forward" else "left"
            hit["car"] = hit["car"] and observed["travel"] == requested_travel
        hit["joint"] = all(hit.values())
        result.append({"blind_id": key, **src, "observed": observed, "pass": hit})
        for ax, val in hit.items():
            totals[src["arm"]][ax] += int(val)
            totals["total"][ax] += int(val)
        camera[observed["camera"]] += 1
        car[observed["car"]] += 1
    lock(
        OUT / "score.json",
        {
            "denominator": len(result),
            "per_arm_n": 3,
            "scores": totals,
            "observed_car": car,
            "observed_camera": camera,
            "disputed_axes": sum(map(len, disputes.values())),
            "disputed_clips": len(disputes),
            "rule_sha256": sha(HERE / "protocol.json"),
            "panel_freeze_sha256": sha(OUT / "panel-freeze.json"),
            "ratings_hashes": {
                p.name: sha(p) for p in sorted(OUT.glob("reader-*.json"))
            },
            "per_clip": result,
            "meaning": "Human-interpretable appearance on three seeds in one scene; AI visual reviewers and no measured physical camera pose.",
        },
    )
    print(dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pack", "compare", "score"))
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    if args.stage == "pack":
        pack(*args.files)
    elif args.stage == "compare":
        print(compare(*args.files))
    else:
        score(*args.files)
