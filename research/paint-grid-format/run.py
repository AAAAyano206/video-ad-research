"""Test an RGB lossless intermediate while holding the Hypit output profile fixed."""

from __future__ import annotations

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
WORK = ROOT / ".runtime/paint-grid-format"
FINAL = ROOT / ".runtime/paint-grid/final-grid"
MIXED = ROOT / ".runtime/paint-grid-fidelity/mixed"
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
sys.path.insert(0, str(GRID))
import delivery


def baseline():
    proof = delivery.read(HERE.parent / "paint-grid-fidelity/evidence/mixed-summary.json")
    paths = {"delivery/delivery.json": "receipt_sha256", "quality-color-stress.json": "strict_report_sha256"}
    for path, key in paths.items():
        delivery.require_hash(MIXED / path, proof[key])
    hypit = delivery.read(MIXED / "delivery/delivery.json")
    strict = delivery.read(MIXED / "quality-color-stress.json")
    failed = [key for key, row in strict["variants"].items() if not row["automatic_screen_pass"]]
    if proof["failed_ids"] != failed or proof["mixed_strict_pass"] != 80 or len(failed) != 20:
        raise ValueError("This test must use the remaining 20 failures of the verified 80/100 batch.")
    return hypit, strict, failed


def rgb_bytes(path):
    frames = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(path), "-map", "0:v:0", "-an",
         "-frames:v", "144", "-vf", "scale=576:384:flags=lanczos", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=90)
    if len(frames) != 144 * 576 * 384 * 3:
        raise ValueError(f"Unexpected source picture clock: {path}.")
    return frames


def prepare(work, ids, baseline_rows):
    original = FINAL / "decoded/receipts.json"
    records = delivery.read(original)
    rows = {row["id"]: row for row in records["orders"]}
    decoded = work / "decoded"
    decoded.mkdir(parents=True, exist_ok=True)
    method = hashlib.sha256((delivery.native.sha(original) + delivery.native.sha(Path(__file__))).encode()).hexdigest()

    def repack(key):
        row = rows[key]
        source = FINAL / "decoded" / f"{key}.mp4"
        digest = baseline_rows[key]["original_input_sha256"]
        if row["source_sha256"] != digest:
            raise ValueError(f"Frozen H3 picture differs from the verified mixed batch: {key}.")
        delivery.require_hash(source, digest)
        before = rgb_bytes(source)
        target = decoded / f"{key}.mp4"
        if not target.exists():
            part = target.with_suffix(".part.mp4")
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror", "-threads", "2",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "576x384", "-r", "24", "-i", "-",
                            "-an", "-preset", "fast", "-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24",
                            "-frames:v", "144", str(part)], input=before, check=True, timeout=120)
            part.replace(target)
        after = rgb_bytes(target)
        if before != after:
            raise ValueError(f"Lossless RGB repacking changed a decoded pixel: {key}.")
        return dict(row, method_sha256=method, source_sha256=delivery.native.sha(target),
                    unchanged_pictures_format_control={"source_before_repack_sha256": digest,
                                                       "rgb24_sha256_each_arm": hashlib.sha256(before).hexdigest(),
                                                       "frames": 144, "decoded_pixels_byte_identical": True})

    with ThreadPoolExecutor(max_workers=3) as pool:
        changed = list(pool.map(repack, ids))
    records.pop("hypit_profile_policy", None)
    records["orders"] = changed
    records["lossless_rgb_intermediate_ab"] = {"no_new_vae_jobs": True, "no_rgb_changes": True,
                                             "mixed_baseline_receipt_sha256": delivery.native.sha(MIXED / "delivery/delivery.json")}
    delivery.native.save(decoded / "receipts.json", records)
    for item in ("basis", "basis.json"):
        target = work / item
        if not target.exists():
            target.symlink_to(FINAL / item)


def export(work, ids, original_delivery):
    expected_sources = {row["id"]: row for row in original_delivery["variants"]}
    manifest, sources = delivery.read_inputs(MASTER, FINAL / "orders.json", work / "decoded",
                                              work / "decoded/receipts.json", ids)
    manifest["variant_profile_crf"] = {key: expected_sources[key]["delivery_crf"] for key in sources}
    manifest["profile_crf"] = original_delivery["provider_video_profile"]["master_crf"]
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    out = work / "delivery"
    if out.exists():
        delivery.reuse_output(out, fingerprint, list(sources))
        return
    cache = work / ".delivery.hypit-work"
    cache.mkdir(exist_ok=True)
    delivery.native.save(cache / "manifest.json", manifest)
    ffmpeg, ffprobe = (shutil.which(name) for name in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        raise ValueError("FFmpeg and FFprobe are required for actual local Hypit export.")
    mother = delivery.group_build(cache, "mother", {"master": MASTER}, {"master": manifest["original_master_sha256"]},
                                 ffmpeg, ffprobe, 4, manifest["profile_crf"], None, None)
    published_master = original_delivery["master"]
    if any(mother["outputs"][0][key] != published_master[key]
           for key in ("decoded_rgb_frames_sha256", "decoded_pcm_sha256")):
        raise ValueError("The decoded master picture or audio changed.")
    audio = cache / mother["run"] / "continuous-audio.m4a", mother["audio"]
    expected = {row["order"]["id"]: row["upstream_source"]["source_sha256"] for row in manifest["records"]}
    profiles = {}
    for key, profile in manifest["variant_profile_crf"].items():
        profiles.setdefault(profile, []).append(key)
    batches = [(profile, keys[start:start+6]) for profile, keys in profiles.items()
               for start in range(0, len(keys), 6)]

    def build_group(task):
        number, (profile, keys) = task
        return delivery.group_build(cache, f"group-{number:03}", {key: sources[key] for key in keys},
                                    {key: expected[key] for key in keys}, ffmpeg, ffprobe, 4, profile,
                                    audio, mother["master_frame_hashes"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(build_group, enumerate(batches, 1)))
    delivery.publish(cache, out, manifest, fingerprint, mother, groups)


def score(work, ids=None):
    path = work / "quality-color-stress.json"
    if not path.is_file():
        command = [sys.executable, str(GRID / "quality.py"), "--delivery", str(work / "delivery"), "--orders",
                   str(FINAL / "orders.json"), "--render-work", str(work), "--matched-light", "--motion-reflection-gate",
                   "--motion-color-gate", "--workers", "3", "--out", str(path)]
        if ids:
            command.extend(["--ids", *ids])
        result = subprocess.run(command, check=False)
        if result.returncode not in (0, 1) or not path.is_file():
            raise RuntimeError("Strict delivery evaluation failed to complete.")
    return delivery.read(path)


def main():
    hypit, _, ids = baseline()
    work = WORK / "trial"
    prepare(work, ids, {row["id"]: row for row in hypit["variants"]})
    export(work, ids, hypit)
    score(work, ids)


if __name__ == "__main__":
    main()
