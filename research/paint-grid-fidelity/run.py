"""Test a higher-fidelity Hypit encode on unchanged, published H3 VAE picture inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = HERE.parent / "paint-grid"
FINAL = ROOT / ".runtime/paint-grid/final-grid"
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
WORK = ROOT / ".runtime/paint-grid-fidelity"
PILOT = ("variant-002", "variant-012", "variant-014", "variant-071", "variant-075", "variant-083")
CONTROLS = ("variant-001", "variant-016", "variant-087")
sys.path.insert(0, str(GRID))
import delivery


def original_receipts():
    proof = delivery.read(GRID / "evidence/final-summary.json")["proof_sha256"]
    for path in ("delivery/delivery.json", "decoded/receipts.json", "quality-color-stress.json"):
        delivery.require_hash(FINAL / path, proof[path])
    return delivery.read(FINAL / "delivery/delivery.json"), delivery.read(FINAL / "quality-color-stress.json")


def compare(run: Path, ids: list[str], published: dict):
    orders = FINAL / "orders.json"
    manifest, sources = delivery.read_inputs(MASTER, orders, FINAL / "decoded", FINAL / "decoded/receipts.json", ids)
    manifest["variant_profile_crf"] = dict.fromkeys(sources, 1)
    manifest["profile_crf"] = published["provider_video_profile"]["master_crf"]
    target = run / "delivery"
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if target.exists():
        delivery.reuse_output(target, fingerprint, list(sources))
        return
    work = run / ".delivery.hypit-work"
    work.mkdir(parents=True, exist_ok=True)
    last = work / "manifest.json"
    if last.exists() and delivery.read(last) != manifest:
        raise ValueError("Choose a fresh trial directory for different orders.")
    delivery.native.save(last, manifest)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        raise ValueError("FFmpeg and FFprobe are needed by local Hypit delivery.")
    mother = delivery.group_build(work, "mother", {"master": MASTER},
                                 {"master": manifest["original_master_sha256"]}, ffmpeg, ffprobe,
                                 4, manifest["profile_crf"], None, None)
    original = published["master"]
    matched = mother["outputs"][0]
    if any(matched[key] != original[key] for key in ("decoded_rgb_frames_sha256", "decoded_pcm_sha256")):
        raise ValueError("The Hypit baseline master's decoded picture or audio changed.")
    audio = work / mother["run"] / "continuous-audio.m4a", mother["audio"]
    expected = {row["order"]["id"]: row["upstream_source"]["source_sha256"] for row in manifest["records"]}
    keys = list(sources)

    def build_group(batch):
        index, group = batch
        return delivery.group_build(work, f"group-{index:03}", {key: sources[key] for key in group},
                                    {key: expected[key] for key in group}, ffmpeg, ffprobe, 4, 1,
                                    audio, mother["master_frame_hashes"])

    batches = enumerate((keys[start:start + 6] for start in range(0, len(keys), 6)), 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(build_group, batches))
    delivery.publish(work, target, manifest, fingerprint, mother, groups)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sets = cli.add_mutually_exclusive_group()
    sets.add_argument("--remaining", action="store_true", help="Run the other eligible failed clips after a positive pilot.")
    sets.add_argument("--controls", action="store_true", help="Re-export three passing orders to check for regressions.")
    args = cli.parse_args()
    published, strict = original_receipts()
    chosen = {
        row["id"] for row in published["variants"] if row["delivery_crf"] == 8
        and not strict["variants"][row["id"]]["automatic_screen_pass"]
    }
    if not set(PILOT) <= chosen or len(chosen) != 24:
        raise ValueError("Expected the published 24 CRF8 failures, apart from the existing CRF1 order.")
    if args.controls:
        profiles = {row["id"]: row["delivery_crf"] for row in published["variants"]}
        if not all(strict["variants"][key]["automatic_screen_pass"] and profiles[key] == 8 for key in CONTROLS):
            raise ValueError("The regression controls must be published CRF8 clips that already passed.")
        ids, run = list(CONTROLS), WORK / "controls"
    elif args.remaining:
        ids, run = sorted(chosen - set(PILOT)), WORK / "remaining"
    else:
        ids, run = list(PILOT), WORK / "pilot"
    compare(run, ids, published)
    tested = subprocess.run([sys.executable, str(GRID / "quality.py"), "--delivery", str(run / "delivery"),
                             "--orders", str(FINAL / "orders.json"), "--render-work", str(FINAL),
                             "--matched-light", "--motion-reflection-gate", "--motion-color-gate", "--workers", "2",
                             "--ids", *ids, "--out", str(run / "quality-color-stress.json")], check=False)
    if tested.returncode not in (0, 1) or not (run / "quality-color-stress.json").is_file():
        raise RuntimeError("Strict quality evaluation did not complete.")


if __name__ == "__main__":
    main()
