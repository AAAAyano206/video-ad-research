"""Build paired Hypit seam variants and a method-masked visual review packet."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
SEAM = RESULTS / "seam"
TIMES = (5.50, 5.75, 5.958333, 6.0, 6.25, 6.50)


def read(path):
    return json.loads(path.read_text())


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    subprocess.run(args, check=True)


def pair(arm):
    shots = (("slope-opening", "independent"), ("slope-continuation", arm))
    videos = [RUNS / f"{name}--{role}" / "video.mp4" for name, role in shots]
    for file in videos:
        if hash_file(file) != read(file.with_name("receipt.json"))["video_sha256"]:
            raise RuntimeError(f"video checksum mismatch: {file}")
    dest = SEAM / arm
    if not (dest / "receipt.json").exists():
        run([sys.executable, str(ROOT.parent / "compose.py"),
             "--output-dir", str(dest), "--title", f"R2 slope - {arm}", *(str(f) for f in videos)])
    receipt = read(dest / "receipt.json")
    if receipt["final"]["frames"] != 288 or receipt["hypit_h3_calls"] or not all(
        shot["audio_check"]["matched"] for shot in receipt["shots"]
    ):
        raise RuntimeError("unexpected Hypit composition result")


def board(ffmpeg, items, path):
    start = [ffmpeg, "-y", "-v", "error", "-nostdin"]
    for clip in items:
        for sec in TIMES:
            start.extend(("-threads", "1", "-ss", str(sec), "-i", str(clip)))
    n = len(items) * len(TIMES)
    layout = "|".join(f"{i%len(TIMES)*240}_{i//len(TIMES)*135}" for i in range(n))
    filters = ";".join(f"[{i}:v]scale=240:135[v{i}]" for i in range(n)) + ";"
    filters += "".join(f"[v{i}]" for i in range(n)) + f"xstack=inputs={n}:layout={layout}[v]"
    run(start + ["-filter_complex_threads", "2", "-filter_complex", filters,
                 "-map", "[v]", "-frames:v", "1", str(path)])


def review(ffmpeg):
    order = ["independent", "locked"]
    random.Random(27500).shuffle(order)
    key = dict(zip("XY", order))
    root = SEAM / "review"
    blind = root / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    films = []
    for name, arm in {"BASE": "base", **key}.items():
        source = SEAM / arm / "final.mp4"
        target = blind / f"{name}.mp4"
        run([ffmpeg, "-y", "-v", "error", "-i", str(source), "-map", "0:v:0", "-c", "copy",
             "-map_metadata", "-1", str(target)])
        films.append(target)
    board(ffmpeg, films, blind / "seam.jpg")
    board(ffmpeg, [SEAM / arm / "final.mp4" for arm in ("base", "independent", "locked")], SEAM / "seam-comparison.jpg")
    (blind / "index.json").write_text(json.dumps({"rows": ["BASE", *key], "columns_s": TIMES,
        "cut_at_s": 6, "review": "Whether adjacent parts of the same car stay blue without a visible shade jump, and cloth/taillights/background/camera remain aligned."}, indent=2) + "\n")
    (root / "group-key.json").write_text(json.dumps({"mapping": key}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg", default="ffmpeg")
    arguments = parser.parse_args()
    for role in ("independent", "locked"):
        pair(role)
    review(arguments.ffmpeg)
