"""Build a fresh 100-order delivery using the five verified CRF1 repairs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run import FINAL, GRID, HERE, MASTER, WORK, delivery, original_receipts


def retain_group(prior_work: Path, work: Path, build: dict):
    """Retain an actual build only when all of its original targets stay selected."""
    checkpoint = prior_work / f"{build['name']}.json"
    result = delivery.read(checkpoint)
    if result["build"] != build or Path(result["run"]).name != result["run"]:
        raise ValueError(f"Published Hypit build checkpoint is inconsistent: {build['name']}.")
    previous = prior_work / result["run"]
    destination = work / result["run"]
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix="retain-", dir=work) as temporary:
            staged = Path(temporary) / result["run"]
            shutil.copytree(previous, staged)
            staged.rename(destination)
    for row in result["outputs"]:
        delivery.verified_output(destination, row)
    if build["name"] == "mother":
        delivery.require_hash(destination / "continuous-audio.m4a", result["audio_file_sha256"])
    delivery.native.save(work / checkpoint.name, result)
    return result


def main():
    summary = delivery.read(HERE / "evidence/summary.json")
    changed = set(summary["repaired"])
    if len(changed) != 5:
        raise ValueError("The mixed experiment requires the five individually qualified encoding repairs.")
    published, baseline = original_receipts()
    deliveries = {row["id"]: row for row in published["variants"]}
    original_orders = FINAL / "orders.json"
    manifest, sources = delivery.read_inputs(MASTER, original_orders, FINAL / "decoded",
                                              FINAL / "decoded/receipts.json", delivery.ORDER_IDS)
    manifest["variant_profile_crf"].update(dict.fromkeys(changed, 1))
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    trial = WORK / "mixed"
    out = trial / "delivery"
    work = trial / ".delivery.hypit-work"
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "manifest.json"
    if checkpoint.exists() and delivery.read(checkpoint) != manifest:
        raise ValueError("The mixed-build directory belongs to a different experiment.")
    delivery.native.save(checkpoint, manifest)
    if not out.exists():
        ffmpeg, ffprobe = (shutil.which(name) for name in ("ffmpeg", "ffprobe"))
        if not ffmpeg or not ffprobe:
            raise ValueError("FFmpeg and FFprobe are required by local Hypit delivery.")
        prior_work = FINAL / ".delivery.hypit-work"
        retained = []
        rebuild = []
        for build in published["hypit_builds"]:
            keys = build["targets"]
            if changed.isdisjoint(keys):
                retained.append(retain_group(prior_work, work, build))
            else:
                remaining = [key for key in keys if key not in changed]
                if remaining:
                    rebuild.append((build["name"], remaining, 8))
        rebuild.append(("group-015", sorted(changed), 1))
        mother, *groups = retained
        audio = work / mother["run"] / "continuous-audio.m4a", mother["audio"]

        def build_group(task):
            name, keys, profile = task
            return delivery.group_build(work, name, {key: sources[key] for key in keys},
                                        {key: deliveries[key]["original_input_sha256"] for key in keys},
                                        ffmpeg, ffprobe, 4, profile, audio, mother["master_frame_hashes"])

        with ThreadPoolExecutor(max_workers=2) as pool:
            groups.extend(pool.map(build_group, rebuild))
        groups.sort(key=lambda item: item["build"]["name"])
        delivery.publish(work, out, manifest, fingerprint, mother, groups)
    delivery.reuse_output(out, fingerprint, delivery.ORDER_IDS)
    actual = delivery.read(out / "delivery.json")
    for item in actual["variants"]:
        key = item["id"]
        expected = summary["cases"][key]["crf1_file_sha256"] if key in changed else deliveries[key]["file_sha256"]
        if item["file_sha256"] != expected or item["decoded_pcm_sha256"] != deliveries[key]["decoded_pcm_sha256"]:
            raise ValueError(f"Mixed grid did not reproduce the verified picture and audio for {key}.")
    strict_path = trial / "quality-color-stress.json"
    if not strict_path.is_file():
        test = subprocess.run([sys.executable, str(GRID / "quality.py"), "--delivery", str(out), "--orders",
                               str(original_orders), "--render-work", str(FINAL), "--matched-light", "--motion-reflection-gate",
                               "--motion-color-gate", "--workers", "3", "--out", str(strict_path)], check=False)
        if test.returncode not in (0, 1) or not strict_path.is_file():
            raise RuntimeError("Full-grid verification did not finish.")
    strict = delivery.read(strict_path)
    thresholds = "frozen_reference_file_sha256", "automatic_limits", "minimum_sibling_distinction", "source_track_sha256"
    receipt_sha256 = delivery.native.sha(out / "delivery.json")
    pair_count = sum(len(rows) for rows in strict["pairs"].values())
    if (not all(strict[key] == baseline[key] for key in thresholds) or not all(strict["hypit_receipt_checks"].values())
            or not strict["all_expected_files_present_without_extra_variants"] or pair_count != 900
            or strict["hypit_receipt_sha256"] != receipt_sha256):
        raise ValueError("Mixed validation changed the thresholds or does not cover the verified full grid.")
    gained = [key for key, row in strict["variants"].items() if row["automatic_screen_pass"]
              and not baseline["variants"][key]["automatic_screen_pass"]]
    lost = [key for key, row in strict["variants"].items() if not row["automatic_screen_pass"]
            and baseline["variants"][key]["automatic_screen_pass"]]
    old_bytes = sum((FINAL / "delivery" / row["file"]).stat().st_size for row in deliveries.values())
    new_bytes = sum((out / row["file"]).stat().st_size for row in actual["variants"])
    prior_builds = {row["build_id"] for row in published["hypit_builds"]}
    new_builds = [row for row in actual["hypit_builds"] if row["build_id"] not in prior_builds]
    result = {"scope": "100 real Hypit deliveries with selected CRF1 repairs and unchanged H3 picture inputs.",
              "baseline_strict_pass": baseline["automatic_pass_count"],
              "mixed_strict_pass": strict["automatic_pass_count"], "measured_variants": strict["requested_variant_count"],
              "mixed_main_proxy_pass": strict["experimental_motion_color_gate_audit"]["automatic_pass_count_with_legacy_color"],
              "byte_identical_unchanged_files_verified": len(deliveries) - len(changed),
              "byte_identical_accepted_repairs_verified": len(changed), "newly_passed": gained, "regressed": lost,
              "failed_ids": [key for key, row in strict["variants"].items() if not row["automatic_screen_pass"]],
              "pair_count": pair_count,
              "failed_sibling_pairs": strict["failed_sibling_pairs"],
              "old_variant_bytes": old_bytes, "mixed_variant_bytes": new_bytes,
              "variant_bytes_increase_pct": round((new_bytes - old_bytes) * 100 / old_bytes, 2),
              "hypit_artifact_builds_including_master": len(actual["hypit_builds"]),
              "newly_executed_builds": new_builds,
              "new_text_to_video_or_vae_jobs": 0, "published_batch_changed": False,
              "receipt_sha256": receipt_sha256,
              "strict_report_sha256": delivery.native.sha(strict_path)}
    delivery.native.save(HERE / "evidence/mixed-summary.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
