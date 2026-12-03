"""Publish a verified 100-order paint batch into the existing offline workbench."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OFFLINE = ROOT / "automotive-ad-offline-demo"
FINAL = ROOT / ".runtime/quality-round/body-paint/paint-all-final"
PRIOR = ROOT / ".runtime/paint-grid-format/mixed/delivery"
CATALOG_PREFIX = "window.AUTOMOTIVE_DEMO_CATALOG = "
sys.path.insert(0, str(ROOT / "research/delivery-review"))
from prepare_offline_demo import local_clip, read_json, sha256, write_clip


def verify_delivery():
    summary = read_json(HERE / "cohort-final.json")
    receipt = FINAL / "delivery/delivery.json"
    screening = FINAL / "quality-color-stress.json"
    if sha256(receipt) != summary["delivery_sha256"] or sha256(screening) != summary["quality_sha256"]:
        raise ValueError("Final audit does not bind this Hypit delivery")
    quality = read_json(screening)
    if (summary["actual_strict_pass_count"] != 100 or not quality["automatic_full_grid_pass"]
            or not all(quality["hypit_receipt_checks"].values()) or any(summary["failed_pairs"].values())):
        raise ValueError("The offline gallery requires the audited 100-order batch")
    return summary, read_json(receipt)


def decode_video(path):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                    "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
                   check=True, timeout=60)


def sync(decode):
    summary, delivery = verify_delivery()
    root = FINAL / "delivery"
    original = read_json(PRIOR / "delivery.json")
    before = {row["id"]: row for row in [original["master"], *original["variants"]]}
    after = {row["id"]: row for row in [delivery["master"], *delivery["variants"]]}
    changed = {key for key, row in after.items() if row["file_sha256"] != before[key]["file_sha256"]}
    if changed != set(summary["newly_passed"]) or len(after) != 101:
        raise ValueError("Delivery orders do not match the full-cohort audit")

    target = OFFLINE / "catalog.js"
    raw = target.read_text(encoding="utf-8")
    if not raw.startswith(CATALOG_PREFIX) or not raw.endswith(";\n"):
        raise ValueError("Unrecognized offline catalog format")
    catalog = json.loads(raw[len(CATALOG_PREFIX):-2])
    category = next(value for value in catalog["categories"] if value["id"] == "paint")
    videos = {row["id"]: row for row in [category["master"], *category["variants"]]}
    if set(videos) != set(after):
        raise ValueError("Existing offline catalog does not list the same paint orders")
    expected_receipt_keys = ("hypit_build_id", "decoded_frames", "decoded_pcm_sha256")
    with TemporaryDirectory(prefix=".sync-paint-", dir=OFFLINE) as tmp:
        stage = Path(tmp)
        (stage / "media/paint").mkdir(parents=True)
        for key, new in after.items():
            old, entry = before[key], videos[key]
            video, poster = Path(entry["video"]), Path(entry["poster"])
            if (video != Path(f"media/paint/{key}.mp4") or poster != video.with_suffix(".jpg")
                    or sha256(OFFLINE/video) not in {old["file_sha256"], new["file_sha256"]}):
                raise ValueError(f"{key}: local offline video is from another run")
            if new["decoded_pcm_sha256"] != delivery["master"]["decoded_pcm_sha256"] or new["decoded_frames"] != 144:
                raise ValueError(f"{key}: current video or original audio length does not match")
            if key in changed:
                clip = local_clip(root, new, entry["label"], "本轮返工通过全部冻结技术门槛。")
                update, _ = write_clip(clip, "paint", stage)
                entry.update(update)
            else:
                entry["receipt"] = {field: new[field] for field in expected_receipt_keys}
                if key != "master":
                    entry["note"] = "通过全部冻结技术门槛，影片字节保持一致。"
            entry["sha256"] = new["file_sha256"]
        category["detail"] = "冻结技术严筛 100/100，近邻区分 900/900，保留母版原声。"
        stage_catalog = stage / "catalog.js"
        stage_catalog.write_text(CATALOG_PREFIX + json.dumps(catalog,ensure_ascii=False,separators=(",", ":")) + ";\n",
                                 encoding="utf-8")
        for key in sorted(changed):
            for field in ("video", "poster"):
                filename = videos[key][field]
                (stage / filename).replace(OFFLINE / filename)
        stage_catalog.replace(target)

    for key, entry in videos.items():
        video = OFFLINE / entry["video"]
        with (OFFLINE / entry["poster"]).open("rb") as poster:
            if poster.read(3) != b"\xff\xd8\xff":
                raise ValueError(f"{key}: invalid poster")
        if sha256(video) != entry["sha256"] or entry["sha256"] != after[key]["file_sha256"]:
            raise ValueError(f"{key}: catalog and actual video do not match")
    if decode:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(decode_video, (OFFLINE / entry["video"] for entry in videos.values())))
    report = {"variant_hashes_verified":100, "master_hash_verified":True, "new_mp4_and_jpeg_pairs":sorted(changed),
              "full_video_and_audio_decodes_verified":len(videos) if decode else 0,
              "hypit_receipt_sha256":summary["delivery_sha256"], "catalog_sha256":sha256(target),
              "verified_paths":{entry["video"]:entry["sha256"] for entry in videos.values()}}
    (HERE / "offline-paint-audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"{len(changed)} refreshed pairs, {len(videos)} verified MP4 hashes, decode checked: {decode}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true", help="Fully decode each actual browser video and audio stream")
    sync(parser.parse_args().decode)
