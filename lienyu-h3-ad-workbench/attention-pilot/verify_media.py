"""Check plain and shadow-probed streams against the original R3 RGB and PCM."""

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARCHIVE = HERE.parent / "paint-qualification/r3-run/cohort/results/runs"


def streams(path):
    proc = lambda args: (
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                *args,
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
        )
        .strip()
        .split("=")[1]
    )
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,width,height,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    if (
        probe["nb_frames"],
        probe["width"],
        probe["height"],
        probe["avg_frame_rate"],
    ) != ("144", 384, 256, "24/1"):
        raise ValueError(f"unexpected video format in {path}")
    return {
        "rgb": proc(["-map", "0:v:0", "-pix_fmt", "rgb24", "-c:v", "rawvideo"]),
        "pcm": proc(["-map", "0:a:0", "-c:a", "pcm_s16le"]),
    }


def audit():
    design = json.loads((RESULTS / "design.json").read_bytes())
    identifiers = set()
    results = {}
    for scene in design["scenes"]:
        base = streams(ARCHIVE / (scene + "--base") / "video.mp4")
        edited = streams(ARCHIVE / (scene + "--target") / "video.mp4")
        row = {}
        for role in design["roles"]:
            folder = RESULTS / "runs" / (scene + "--" + role)
            receipt = json.loads((folder / "receipt.json").read_bytes())
            if (
                receipt["prompt_id"] in identifiers
                or receipt["replay_received_prompt"] is not False
            ):
                raise ValueError(f"invalid original request for {scene}/{role}")
            identifiers.add(receipt["prompt_id"])
            if (
                receipt["video_sha256"]
                != hashlib.sha256((folder / "video.mp4").read_bytes()).hexdigest()
            ):
                raise ValueError("mismatched media receipt")
            actual = streams(folder / "video.mp4")
            expected = edited if role == "target" else base
            row[role] = {
                "expected": "original R3 target"
                if role == "target"
                else "original R3 base",
                "streams": actual,
                "rgb_exact": actual["rgb"] == expected["rgb"],
                "pcm_exact": actual["pcm"] == expected["pcm"],
            }
        results[scene] = row
    exact = sum(
        cell["pcm_exact"] and cell["rgb_exact"]
        for r in results.values()
        for cell in r.values()
    )
    summary = {
        "actual_h3_requests": len(identifiers),
        "exact_rgb_pcm": exact,
        "scenes": results,
        "unit": "6s, 144 frames, original audio and video streams decoded afresh",
    }
    (RESULTS / "stream-audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(exact, "verified of", len(identifiers))
    if exact != len(design["scenes"]) * len(design["roles"]):
        raise ValueError("shadow/archived media mismatch")


if __name__ == "__main__":
    audit()
