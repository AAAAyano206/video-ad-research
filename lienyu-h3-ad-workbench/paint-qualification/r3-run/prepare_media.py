"""Generate source-only keyframes, render frozen paint arms, or make the blind review panel."""
import argparse
import csv
import importlib.util
import os
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile

from protocol import CODE, EXP, R2, RUNS, STATE, cases, check_annotation_freeze, lock_record, read_json, require, sha256, source, write_json

ARMS = ("target", "automatic", "annotated-reference", "annotated", "annotated-random")


def source_boards():
    from PIL import Image, ImageDraw
    import numpy as np
    help_text = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT)
    keep_timestamps = ["-fps_mode", "vfr"] if b"-fps_mode" in help_text else ["-vsync", "0"]
    for item in cases():
        case = item["id"]
        if not (RUNS / (case + "--base") / "receipt.json").is_file():
            continue
        video = source(case)
        destination = STATE / "source-only" / case
        destination.mkdir(parents=True, exist_ok=True)
        source_file = destination / "source.mp4"
        if not source_file.exists():
            from vehicle_edit_lab.files import write_new
            write_new(source_file, lambda p: shutil.copyfile(video, p))
        require(sha256(source_file) == sha256(video), "source packet drift")
        raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
            "-vf", "select=eq(mod(n\\,12)\\,0)+eq(n\\,143)", *keep_timestamps,
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        numbers = list(range(0, 144, 12)) + [143]
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(len(numbers), 256, 384, 3)
        board = Image.new("RGB", (384 * 3, 280 * 5), "white")
        draw = ImageDraw.Draw(board)
        for j, (n, frame) in enumerate(zip(numbers, frames)):
            x = j % 3 * 384
            y = j // 3 * 280
            board.paste(Image.fromarray(frame), (x, y))
            draw.text((x + 8, y + 258), f"frame {n}  /  {n / 24:.2f}s", fill="black")
        board.save(destination / "frames.jpg", quality=94)
        lock_record(destination / "source.json", {"case": case, "source_sha256": sha256(video),
                   "annotation_coordinates": "normalized original pixels", "frame_numbers": numbers})
        print(case, flush=True)


def render(weights):
    from source_masks import rules
    freeze = check_annotation_freeze()
    require(freeze["rules"] == rules(), "frozen paint implementation changed")
    for item in cases():
        case = item["id"]
        maskdir = STATE / "masks" / case
        record = read_json(maskdir / "receipt.json")
        require(record["weights_sha256"] == sha256(weights), "frozen detector weights changed")
        require(record["annotations_sha256"] == freeze["annotations"][case], "frozen labels do not match masks")
        for role, donor, mask in (("automatic", "target", None),
                                  ("annotated-reference", "target", "reference"),
                                  ("annotated", "target", "revised"),
                                  ("annotated-random", "random", "revised")):
            command = [sys.executable, str(R2 / "paint_v2.py"), "--source", str(source(case)),
                       "--donor", str(source(case, donor)), "--weights", str(weights),
                       "--output-dir", str(RUNS / (case + "--" + role)), "--palette-group", donor]
            if mask:
                path = maskdir / (mask + ".npz")
                require(sha256(path) == record[mask], "source mask content changed")
                command.extend(["--mask-input", str(path)])
            subprocess.run(command, check=True)


def review():
    sys.path.insert(0, str(R2))
    spec = importlib.util.spec_from_file_location("r2_review_pack", R2 / "review_pack.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    target = STATE / "results" / "review"
    if target.exists():
        prior = read_json(target / "panel-hashes.json")
        require(all(sha256(target / p) == digest for p, digest in prior.items()), "anonymous panel drift")
        for entry in read_json(target / "group-key.json")["cases"].values():
            for role, recorded in entry["sha256"].items():
                require(sha256(source(entry["case"], role)) == recorded, "source or variant changed after panel freeze")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "panel"
        public = stage / "blind"
        public.mkdir(parents=True)
        seed = secrets.randbits(128)
        rng = random.Random(seed)
        ordered = cases()
        rng.shuffle(ordered)
        keys, cards = {}, []
        for n, item in enumerate(ordered, 1):
            case = item["id"]
            replay = read_json(RUNS / (case + "--replay") / "decoded-hashes.json")
            require(replay == {"v": True, "a": True}, "A0 comparison missing")
            name = f"Q{n:02}"
            dest = public / name
            dest.mkdir()
            arms = list(ARMS)
            rng.shuffle(arms)
            mapping = dict(zip("JKLMN", arms))
            vids, hashes = {}, {}
            for label, role in {"BASE": "base", **mapping}.items():
                raw = source(case, role)
                out = dest / (label + ".mp4")
                legacy.stripped(raw, out)
                vids[label] = out
                hashes[role] = sha256(raw)
            legacy.board(name, vids, dest / "sequence.jpg")
            keys[name] = {"case": case, "mapping": mapping, "sha256": hashes}
            cards.append({"id": name, "target": legacy.NOTES, "candidates": list(mapping),
                          "board": f"{name}/sequence.jpg"})
        write_json(stage / "group-key.json", {"cases": keys, "randomization_seed": str(seed)})
        write_json(public / "index.json", {"cases": cards, "sample_times_s": [0.25 + j/2 for j in range(12)],
                   "strict_fields": EXP["acceptance"]["strict_fields"], "instructions": "Watch complete videos; mark P/F/U with specific evidence. U fails strict."})
        with (public / "blank-scorecard.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "candidate", "target", "stable", "body", "scene", "camera", "other", "notes"])
            for entry in cards:
                for label in entry["candidates"]:
                    writer.writerow([entry["id"], label] + [""] * 7)
        write_json(stage / "panel-hashes.json", {str(p.relative_to(stage)): sha256(p)
                   for p in stage.rglob("*") if p.is_file()})
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sources", "render", "blind"])
    parser.add_argument("--weights", type=Path, default=os.environ.get("R3_YOLO_WEIGHTS"))
    args = parser.parse_args()
    if args.stage == "sources":
        source_boards()
    elif args.stage == "render":
        require(args.weights and args.weights.is_file(), "supply original R2 detector weights")
        render(args.weights)
    else:
        review()


if __name__ == "__main__":
    main()
