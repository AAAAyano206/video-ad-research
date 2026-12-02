"""Independently decode the published 1+50 Hypit MP4s and audit provenance."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from .modelarts import save
from .native_ad_delivery import ROOT, read
from .native_ad_hypit import _encoded_video_check
from .native_ad_plan import plan
from .prompt_batch import sha


def audit(root):
    work = root / "final"
    current = read(work / "manifest.json")
    master = read(work / "master-receipt.json")
    review = read(work / "visual-review.json")
    package = read(work / "package-receipt.json")
    source_copy = sha(root / "sources" / "hero-reference.mp4")
    rows = current["variants"]
    all_files = {"master.mp4": master["file_sha256"], **{row["file"]: row["file_sha256"] for row in rows}}
    expected = {(row["vehicle_id"], row["paint_id"], row["environment_id"]) for row in plan()}
    actual = {(row["vehicle_id"], row["paint_id"], row["environment_id"]) for row in rows}
    if not (len(rows) == 50 and actual == expected and len(all_files) == 51):
        raise RuntimeError("ZIP manifest does not deliver all fifty attribute combinations")
    if any(row["h3_reference_sha256"] != source_copy for row in rows):
        raise RuntimeError("Some native edits are bound to another hero")
    if sha(work / "batch.zip") != package["zip_sha256"]:
        raise RuntimeError("Offline archive raced a later update")
    with ZipFile(work / "batch.zip") as archive:
        media = {name for name in archive.namelist() if name.endswith(".mp4")}
        if media != set(all_files) or archive.testzip():
            raise RuntimeError("Offline archive media membership or CRC differs")
        for path, expected_sha in all_files.items():
            if not expected_sha == sha(work / path) == hashlib.sha256(archive.read(path)).hexdigest():
                raise RuntimeError(f"Offline member differs from published file: {path}")

    baseline, audio, samples = _encoded_video_check(work / "master.mp4")
    if audio != master["audio_pcm_sha256"]:
        raise RuntimeError("The mother soundtrack differs from its original Hypit receipt")

    def checks(row):
        hashes, pcm, played = _encoded_video_check(work / row["file"])
        if (hashes[:144], hashes[-144:], pcm, played) != (baseline[:144], baseline[-144:], audio, samples):
            raise RuntimeError(f"Decoded common scenes or soundtrack drifted: {row['id']}")
        if sum(a != b for a, b in zip(baseline[144:288], hashes[144:288], strict=True)) != row["checks"]["changed_hero_frames"]:
            raise RuntimeError(f"Edited hero decode differs from the Hypit receipt: {row['id']}")
        return hashlib.sha256("".join(hashes[144:288]).encode()).hexdigest()

    with ThreadPoolExecutor(max_workers=3) as workers:
        pictures = list(workers.map(checks, rows))
    if len(set(pictures)) != 50 or len({r["hypit_build_id"] for r in rows}) != 50:
        raise RuntimeError("Independent H3 pictures or Hypit build IDs are duplicated")

    initial = [read(root / "edits" / row["id"] / "receipt.json") for row in rows]
    retakes = [read(root / "retry-edits" / key / "receipt.json") for key in review["retry"]]
    h3_receipts = master["sources"] + initial + retakes
    if (len({r["prompt_id"] for r in h3_receipts}) != current["h3_graphs"]
            or any(r["graph_count"] != 1 or not r["service_pids_unchanged"] for r in h3_receipts)):
        raise RuntimeError("H3 job ledger is not unique or production PID check differs")
    hypit_rows = [read(path) for path in (work / "hypit").glob("*.receipt.json")]
    if len({r["build_id"] for r in hypit_rows}) != current["hypit_builds"]:
        raise RuntimeError("Hypit build total differs from its native receipts")

    result = {
        "round": 32, "native_h3_graphs_total": current["h3_graphs"], "native_h3_mother_source_graphs": 3,
        "native_h3_first_edits": len(initial), "native_h3_retake_graphs": len(retakes),
        "real_hypit_builds_total": current["hypit_builds"], "published_hypit_builds": 51,
        "distinct_published_variants": len(set(pictures)), "technical_pass_files": 51,
        "decoded_frames_total": 51 * len(baseline), "protected_frames_per_variant": [144, 144],
        "protected_frame_comparisons_passed": 50 * 288, "original_pcm_equal_variants": 50,
        "unchanged_pcm_samples_per_variant": samples, "baseline_pcm_sha256": audio,
        "first_sample_pass": sum(r["visual_status"] == "passed_sample_review" for r in review["first_pass"].values()),
        "final_sample_review": current["visual_review_counts"],
        "selected_retake_ids": review["selected_retry_ids"],
        "approved_claims": ["same video reference", "protected common shots and full mother audio", "50 independent H3 edits"],
        "review_limits": [
            "The fixed timeline uses hard cuts.",
            "Middle shot is regenerated from the source reference, so unselected objects within it can still change.",
            "Vehicle family, paint and environment were sampled at three times. Full-motion, logos and commercial acceptance are pending.",
        ],
        "package": package,
        "hypit_master_planned_local_operations": master["local_operations"],
        "hypit_variant_planned_local_operations": sorted({row["hypit_local_operations"] for row in rows}),
        "hypit_actual_receipts": [{
            "variant": r["variant"], "build_id": r["build_id"],
            "planned_local_operations": r["planned_local_operations"],
            "source_sha256": r["source_sha256"], "hero_picture_sha256": r["hero_picture_sha256"],
            "protected_frames": r["protected_identical_frames"], "timings_s": r["timings_s"],
        } for r in sorted(hypit_rows, key=lambda r: r["variant"])],
    }
    save(work / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    print(f"Audited {result['technical_pass_files']} actual native MP4s and {result['protected_frame_comparisons_passed']} protected frames.")
