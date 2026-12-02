"""Attach sample-review decisions and build approved second takes in Hypit."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .modelarts import save
from .native_ad_delivery import ROOT, pack, public_edit, publish, read
from .native_ad_hypit import build_variant, close_runtime
from .native_ad_plan import plan
from .prompt_batch import sha


def revise(root, reviews, retry_review):
    work = root / "final"
    with (root / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read(work / "manifest.json")
        if data["state"] != "complete" or len(data["variants"]) != 50:
            raise RuntimeError("Sample review requires a complete native build")
        initial = {}
        for review in reviews:
            initial.update(read(review)["variants"])
        catalog = {row["id"]: row for row in plan()}
        if set(initial) != set(catalog):
            raise RuntimeError("Review must cover each of the fifty bound orders")
        retrials = read(retry_review)["variants"] if retry_review else {}
        reference = sha(root / "sources" / "hero-reference.mp4")
        baseline = read(work / "master-receipt.json")
        retry_receipts = {}
        for key in retrials:
            retry_dir = root / "retry-edits" / key
            request = read(retry_dir / "receipt.json")
            if (key not in initial or initial[key]["visual_status"] != "needs_revision"
                    or request["reference_sha256"] != reference or sha(retry_dir / "hero.mp4") != request["video_sha256"]):
                raise RuntimeError("Retry evidence differs from the existing native order")
            retry_receipts[key] = request

        approved = [key for key, entry in retrials.items() if entry["visual_status"] == "passed_sample_review"]
        by_id = {row["id"]: row for row in data["variants"]}
        candidates = [key for key in approved if by_id[key]["h3_graph_id"] != retry_receipts[key]["prompt_id"]]
        if candidates:
            profile = work / "hypit" / "runtime.json"
            config = read(profile)
            config["endpoints"]["html.local"]["config"].update(
                workers=3, defaultConcurrency=2, browserCapacity=6,
            )
            save(profile, config)
        def build(key):
            order = catalog[key]
            retry_dir = root / "retry-edits" / key
            record = build_variant(work, f"variant-{order['index'] + 100:03d}", retry_dir / "hero.mp4")
            if (record["protected_identical_frames"] != 288
                    or record["decoded_pcm_sha256"] != baseline["audio_pcm_sha256"]
                    or record["baseline_build_id"] != baseline["hypit_build_id"]):
                raise RuntimeError("Refined build must preserve the original common shots and soundtrack")
            alias = work / "variants" / f"{key}-r2.mp4"
            part = alias.with_suffix(".part.mp4")
            shutil.copyfile(work / record["file"], part)
            if sha(part) != record["file_sha256"]:
                raise RuntimeError("Refined alias differs from Hypit output")
            part.replace(alias)
            return public_edit(order, retry_receipts[key],
                               {**record, "file": alias.relative_to(work).as_posix()}, retrials[key])
        if candidates:
            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    for row in executor.map(build, candidates):
                        by_id[row["id"]] = row
                        print(row["id"], row["hypit_build_id"], "replaced after sample review", flush=True)
            finally:
                close_runtime(work)
        final_review = dict(initial)
        for key in approved:
            final_review[key] = retrials[key]
        for key, row in by_id.items():
            row["checks"].update(final_review[key])
        data["variants"] = sorted(by_id.values(), key=lambda row: row["index"])
        data["h3_graphs"] = len(baseline["sources"]) + 50 + len(retry_receipts)
        data["h3_first_pass_attempts"] = 50
        data["h3_rework_attempts"] = len(retry_receipts)
        data["hypit_builds"] = 51 + len(approved)
        data["published_hypit_builds"] = 51
        data["visual_review_counts"] = {
            status: sum(row["checks"]["visual_status"] == status for row in data["variants"])
            for status in ("passed_sample_review", "needs_revision", "pending_review")
        }
        if len({row["decoded_picture_sha256"] for row in data["variants"]}) != 50:
            raise RuntimeError("Distinct pictures must survive refinement")
        save(work / "visual-review.json", {
            "method": "每条车镜头 0.5、2.75、5.5 秒抽帧。只检查类目、可见漆色、场景与近似机位，商业审片另计。",
            "first_pass": initial, "retry": retrials,
            "retry_h3_graphs": {key: receipt["prompt_id"] for key, receipt in retry_receipts.items()},
            "selected_retry_ids": approved, "variants": final_review,
        })
        publish(work, data, "1 条原 H3 母版、50 条 Hypit 成片及逐条样帧核验已完成。")
        pack(work, data)
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--reviews", type=Path, nargs="+", required=True)
    parser.add_argument("--retry-review", type=Path)
    args = parser.parse_args()
    revise(args.root.resolve(), args.reviews, args.retry_review)
