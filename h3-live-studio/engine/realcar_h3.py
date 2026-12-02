"""Run one original H3 Ref2VA job on a prepared 15-second real-car clip."""

from __future__ import annotations

import argparse
import base64
import json
import shlex
import subprocess
import tempfile
import uuid
from fractions import Fraction
from pathlib import Path

from . import story_h3
from .modelarts import ssh_argv


REFERENCE_INSTRUCTION = "Use <Video 1> as the full fifteen-second reference for this uninterrupted shot."
CASE = "licensed-shot"
BOOTSTRAP = '\n'.join((
    "import json, pathlib, sys",
    "envelope = json.load(sys.stdin)",
    "namespace = {}",
    "exec(compile(envelope['code'], 'story_h3.py', 'exec'), namespace)",
    "namespace.update(STORY=envelope['instruction'], CASES=envelope['conditions'], SEED=envelope['seed'])",
    "namespace['ROOT'] = pathlib.Path.home() / 'work/h3-studio-realcar-pilot'",
    "print(json.dumps(namespace['remote_execute'](envelope['request'])))",
))


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=duration,nb_read_frames,width,height,avg_frame_rate:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    video = data["streams"][0]
    return {
        "seconds": float(video.get("duration") or data["format"]["duration"]),
        "decoded_frames": int(video["nb_read_frames"]),
        "width": video["width"], "height": video["height"],
        "fps": str(Fraction(video["avg_frame_rate"])),
    }


def run(footage: Path, output: Path, description: str, seed: int) -> None:
    description = description.strip()
    if not description:
        raise ValueError("Provide a shot-specific description")
    original = probe(footage)
    if not 14.96 <= original["seconds"] <= 15.04:
        raise ValueError("Provide a pre-trimmed fifteen-second reference clip")

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        reference = Path(scratch) / "reference.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(footage), "-map", "0:v:0",
             "-t", "15", "-c:v", "copy", "-movflags", "+faststart", str(reference)], check=True,
        )
        data = reference.read_bytes()

    source_hash = story_h3.digest(data)
    prompt = REFERENCE_INSTRUCTION + " " + description
    task = str(uuid.uuid5(uuid.NAMESPACE_URL, f"h3-realcar/v1/{source_hash}/{seed}/{prompt}"))
    preflight = output / "preflight.json"
    conditions = {
        "source_file_sha256": story_h3.digest(footage.read_bytes()), "source_probe": original,
        "source_sha256": source_hash, "prompt": prompt, "seed": seed, "task": task,
        "conditioning": "one complete source video, audio removed; no separate still or render",
    }
    if preflight.is_file() and json.loads(preflight.read_text()) != conditions:
        raise ValueError("Output directory already belongs to a different research condition")
    story_h3.write_atomic(preflight, conditions)

    envelope = {
        "code": Path(story_h3.__file__).read_text(), "instruction": REFERENCE_INSTRUCTION,
        "conditions": {CASE: description}, "seed": seed,
        "request": {"case": CASE, "task": task, "reference": base64.b64encode(data).decode()},
    }
    command = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -c ' + shlex.quote(BOOTSTRAP)
    print(f"Tracking research request {task}", flush=True)
    response = subprocess.run(
        [*ssh_argv(), command], input=json.dumps(envelope).encode(), capture_output=True, timeout=400,
    )
    if response.returncode:
        raise RuntimeError(response.stderr.decode(errors="replace")[-1600:])
    result = json.loads(response.stdout)
    artifact = base64.b64decode(result.pop("video"), validate=True)
    if (result["source_sha256"] != source_hash or result["prompt"] != prompt
            or result["graph_count"] != 1 or story_h3.digest(artifact) != result["video_sha256"]):
        raise ValueError("Native H3 artifact and research request disagree")
    target = output / "h3.mp4"
    story_h3.write_atomic(target, artifact)
    result["output_probe"] = probe(target)
    story_h3.write_atomic(output / "receipt.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("footage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--description", required=True)
    parser.add_argument("--seed", type=int, default=29001)
    args = parser.parse_args()
    run(args.footage, args.output, args.description, args.seed)
