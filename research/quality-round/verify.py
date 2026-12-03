"""Check the selected quality-round MP4s against their frozen media and technical evidence."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
import argparse
import json
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIRECTIONS = frozenset(("person","paint","wheel","badge","vehicle","environment","weather","lighting","taillamp"))


def run_tool(*args, timeout=60):
    return subprocess.check_output(args, timeout=timeout)


def fingerprint(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    from hashlib import file_digest

    return file_digest(stream, "sha256").hexdigest()


def pcm(path):
    data = run_tool("ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
                    "-c:a", "pcm_s16le", "-f", "s16le", "-")
    if not data:
        raise ValueError(f"{path}: source audio is empty")
    return sha256(data).hexdigest()


def field(mapping, keys):
    for key in keys:
        mapping = mapping[key]
    return mapping


def safe_file(relative):
    target = (ROOT / relative).resolve()
    if not target.is_relative_to(ROOT) or not target.is_file():
        raise ValueError(f"Evidence path is unavailable: {relative}")
    return target


def verify_row(row):
    video, master = (safe_file(row[name]) for name in ("video","master"))
    report = safe_file(row["receipt"])
    image = safe_file(row["illustration"])
    proof = json.loads(report.read_text(encoding="utf-8"))
    actual_hash = fingerprint(video)
    expected_sha = field(proof,row["video_sha_field"])
    if expected_sha != actual_hash:
        raise ValueError(f"{row['id']}: final video differs from the technical receipt")
    for acceptance in row["strict_fields"]:
        if field(proof,acceptance) is not True:
            raise ValueError(f"{row['id']}: strict check {acceptance} did not pass")
    clock = json.loads(run_tool("ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                               "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,duration", "-of","json",video))["streams"]
    if len(clock) != 1:
        raise ValueError(f"{row['id']}: unexpected video stream count")
    stream = clock[0]
    if (stream["width"],stream["height"],int(stream["nb_read_frames"]),
        Fraction(stream["r_frame_rate"]),float(stream["duration"])) != (576,384,144,Fraction(24),6.):
        raise ValueError(f"{row['id']}: incorrect output clock")
    source_sound = pcm(master)
    if pcm(video) != source_sound:
        raise ValueError(f"{row['id']}: final audio differs from the registered master")
    return {"id":row["id"],"video_sha256":actual_hash,"receipt_sha256":fingerprint(report),
            "illustration_sha256":fingerprint(image),"decoded_pcm_sha256":source_sound,
            "video": {"width":576,"height":384,"frames":144,"fps":24,"duration_s":6.},
            "strict_scope": row["scope"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "catalog.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["directions"]
    if len(rows) != len(DIRECTIONS) or {row["id"] for row in rows} != DIRECTIONS:
        raise ValueError("The review catalog must list all nine directions exactly once")
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(verify_row, rows))
    proof = {"scope": "one checked representative per direction, source-allotted criteria, independent PCM and full media",
             "passed":len(records),"directions":records}
    if args.out:
        args.out.write_text(json.dumps(proof, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print(f"{len(records)}/{len(DIRECTIONS)} direction representatives matched strict receipts, file SHA, 144 frames and source PCM.")


if __name__ == "__main__":
    main()
