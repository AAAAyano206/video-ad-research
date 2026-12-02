"""Bind, assemble and publish the native 18-second automotive research batch."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from .modelarts import save
from .native_ad_h3 import edit
from .native_ad_hypit import build_variant, close_runtime, prepare_master
from .native_ad_master import DEFAULT_SPEC, SLOTS, prepare_sources
from .native_ad_plan import plan
from .prompt_batch import sha

STUDIO = Path(__file__).resolve().parents[1]
ROOT = STUDIO / ".runtime" / "archive" / "native-delivery" / "32"
EVIDENCE = STUDIO / "evidence" / "native-delivery"
COUNT = 50


def read(file):
    return json.loads(file.read_text())


def public_edit(row, rec, hypit, visual):
    source_keys = ("id", "index", "vehicle", "vehicle_id", "paint", "paint_id", "environment", "environment_id", "title")
    return {
        **{key: row[key] for key in source_keys},
        "file": hypit["file"], "file_sha256": hypit["file_sha256"],
        "h3_graph_id": rec["prompt_id"], "h3_model": rec["model"],
        "h3_edit_elapsed_seconds": rec["elapsed_seconds"], "h3_seed": rec["seed"], "h3_worker": rec["worker"],
        "h3_reference_sha256": rec["reference_sha256"], "h3_reference_conditioned_sha256": rec["conditioned_reference_sha256"],
        "h3_edit_sha256": rec["video_sha256"], "source_prompt": rec["prompt"],
        "hypit_build_id": hypit["build_id"], "hypit_local_operations": hypit["planned_local_operations"],
        "decoded_picture_sha256": hashlib.sha256("".join(hypit["decoded_frame_hashes"]).encode()).hexdigest(),
        "decoded_pcm_sha256": hypit["decoded_pcm_sha256"],
        "checks": {
            "frames": hypit["frames"], "common_frames": hypit["protected_identical_frames"],
            "common_frames_by_shot": hypit["protected_frames_by_shot"], "full_pcm": True,
            "changed_hero_frames": hypit["changed_hero_frames"],
            "visual_status": "pending_review", **visual,
        },
    }


def master_record(root, hypit):
    sources = []
    for index, name in enumerate(SLOTS):
        file = root / "sources" / f"{name}.mp4"
        row = read(file.with_name(f"{name}-receipt.json"))
        if row["graph_count"] != 1 or sha(file) != row["video_sha256"] or sha(file) != hypit["source_sha256"][index]:
            raise RuntimeError(f"Mother's native H3 receipt differs from Hypit source: {name}")
        sources.append({**row, "slot": name})
    return {
        "sources": sources, "hypit_build_id": hypit["build_id"], "hypit_tool_version": hypit["tool_version"],
        "file_sha256": hypit["file_sha256"], "frames": hypit["frames"], "audio_pcm_sha256": hypit["decoded_pcm_sha256"],
        "local_operations": hypit["planned_local_operations"], "encoding": hypit["encoding"],
    }


def manifest(master, rows, native_count, state, failures):
    return {
        "round": 32, "mode": "h3_ref2va_plus_hypit", "state": state,
        "count": COUNT, "total_files": len(rows) + int(bool(master)), "master_ready": bool(master),
        "zip_ready": state == "complete", "live": {"submit": "resume"} if state == "incomplete" else {},
        "master": "master.mp4", "width": 768, "height": 432, "fps": 24, "seconds": 18,
        "master_hypit_build_id": master.get("hypit_build_id") if master else None,
        "master_h3_graph_ids": [source["prompt_id"] for source in master["sources"]] if master else [],
        "h3_graphs": (len(master["sources"]) if master else 0) + native_count,
        "hypit_builds": len(rows) + int(bool(master)), "business_acceptance": "pending_review",
        "common_frames_required": 288, "visual_review_range": "0.5/2.75/5.5 秒为车镜头样帧，整条广告为 6.5/8.75/11.5 秒",
        "direction": "提示词生成三段母版；原 H3 参考编辑中间车镜；Hypit 保留另外两段和完整声带",
        "variants": sorted(rows, key=lambda row: row["index"]), "failures": failures,
    }


def write_player(work, data):
    template = EVIDENCE / "index.html"
    if template.is_file():
        content = template.read_text()
        marker = "__DELIVERY_DATA__"
        if content.count(marker) != 1:
            raise RuntimeError("Native ad player must contain exactly one manifest marker")
        inline = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        save(work / "index.html", content.replace(marker, inline).encode())


def publish(work, data, message):
    save(work / "manifest.json", data)
    progress = {
        "state": data["state"], "done": len(data["variants"]), "total": COUNT, "message": message,
        "master_ready": data["master_ready"], "h3_graphs": data["h3_graphs"], "hypit_builds": data["hypit_builds"],
        "failed": len(data["failures"]),
    }
    save(work / "progress.json", progress)
    write_player(work, data)


def pack(work, data):
    if len(data["variants"]) != COUNT:
        raise RuntimeError("The final package must have fifty verified variant files")
    write_player(work, data)
    files = ["master.mp4", "master-receipt.json", "index.html", "manifest.json", "progress.json"]
    files.extend(row["file"] for row in data["variants"])
    if (work / "visual-review.json").is_file():
        files += ["visual-review.json"]
    out, partial = work / "batch.zip", work / "batch.part.zip"
    with ZipFile(partial, "w", ZIP_STORED) as archive:
        for item in files:
            archive.write(work / item, item)
    with ZipFile(partial) as archive:
        if archive.testzip():
            raise RuntimeError("ZIP CRC check failed")
    partial.replace(out)
    save(work / "package-receipt.json", {
        "video_files": COUNT + 1, "zip_sha256": sha(out), "zip_size_bytes": out.stat().st_size,
        "visual_reviewed": sum(r["checks"]["visual_status"] != "pending_review" for r in data["variants"]),
    })


def repackage(root):
    work = root / "final"
    review_path = work / "visual-review.json"
    current = read(work / "manifest.json")
    if review_path.is_file():
        review = read(review_path)
        for row in current["variants"]:
            row["checks"].update(review["variants"].get(row["id"], {}))
    publish(work, current, "1 条原 H3 母版与 50 条 Hypit 成片可播放。")
    pack(work, current)
    return current


def generate_lane(root, rows, worker):
    reference = root / "sources" / "hero-reference.mp4"
    for row in rows:
        if row["worker"] != worker:
            continue
        dest = root / "edits" / row["id"]
        try:
            edit(reference, dest, row["prompt"], worker)
            (dest / "error.json").unlink(missing_ok=True)
        except (RuntimeError, OSError) as error:
            save(dest / "error.json", {"variant": row["id"], "stage": "h3", "error": str(error)[-350:]})


def run(root, *, existing_edits=False, local_workers=2, source_plan=DEFAULT_SPEC):
    root = root.resolve()
    work = root / "final"
    work.mkdir(parents=True, exist_ok=True)
    rows = plan()
    deadline = time.monotonic() + 35 * 60
    with (root / "batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        sources = prepare_sources(root, source_plan)
        master = master_record(root, prepare_master(work, *sources))
        save(work / "master-receipt.json", master)
        complete, failure, in_flight = {}, {}, {}
        edit_pool = ThreadPoolExecutor(max_workers=3)
        assembly = ThreadPoolExecutor(max_workers=local_workers)
        try:
            if not existing_edits:
                for worker in (2, 3, 4):
                    edit_pool.submit(generate_lane, root, rows, worker)
            while len(complete) + len(failure) < COUNT and time.monotonic() < deadline:
                total_edits = 0
                for row in rows:
                    key = row["id"]
                    edit_dir = root / "edits" / key
                    source = edit_dir / "receipt.json"
                    total_edits += int(source.is_file())
                    if key in complete or key in in_flight or key in failure:
                        continue
                    if source.is_file() and len(in_flight) < local_workers:
                        edit_rec = read(source)
                        if edit_rec["video_sha256"] != sha(edit_dir / "hero.mp4"):
                            raise RuntimeError(f"H3 edit does not match executed receipt: {key}")
                        in_flight[key] = assembly.submit(build_variant, work, key, edit_dir / "hero.mp4")
                    elif (edit_dir / "error.json").is_file():
                        failure[key] = read(edit_dir / "error.json")
                for key, job in list(in_flight.items()):
                    if not job.done():
                        continue
                    del in_flight[key]
                    try:
                        receipt = job.result()
                        row = rows[int(key[-3:]) - 1]
                        source = read(root / "edits" / key / "receipt.json")
                        if (receipt["protected_identical_frames"] != 288
                                or receipt["decoded_pcm_sha256"] != master["audio_pcm_sha256"]
                                or receipt["baseline_build_id"] != master["hypit_build_id"]):
                            raise RuntimeError("Hypit variant differs from the mother at a protected slot")
                        complete[key] = public_edit(row, source, receipt, {})
                        print(f"{key} · H3 {source['prompt_id']} · Hypit {receipt['build_id']} · 288/288", flush=True)
                    except (RuntimeError, OSError) as error:
                        failure[key] = {"variant": key, "stage": "hypit", "error": str(error)[-350:]}
                        print(failure[key], flush=True)
                current = manifest(master, list(complete.values()), total_edits, "running", list(failure.values()))
                publish(work, current, f"原 H3 改镜头 {total_edits}/50，Hypit 组片并核验 {len(complete)}/50。")
                if in_flight:
                    wait(list(in_flight.values()), timeout=2.4, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(2.0)
        finally:
            assembly.shutdown()
            edit_pool.shutdown()
            close_runtime(work)
        if len(complete) == COUNT:
            assert len({row["h3_graph_id"] for row in complete.values()}) == COUNT
            assert len({row["hypit_build_id"] for row in complete.values()}) == COUNT
            assert len({row["decoded_picture_sha256"] for row in complete.values()}) == COUNT
            current = manifest(master, list(complete.values()), COUNT, "complete", [])
            publish(work, current, "完整 1＋50 已出片。51 个文件已通过对应的技术检查。")
            pack(work, current)
        else:
            current = manifest(master, list(complete.values()), total_edits, "incomplete", list(failure.values()))
            publish(work, current, f"当前有 {len(complete)} 条变体通过技术检查，可继续尚缺的订单。")
        return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--existing-edits", action="store_true")
    parser.add_argument("--repackage", action="store_true")
    parser.add_argument("--local-workers", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--source-plan", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args()
    if args.repackage:
        repackage(args.root.resolve())
    else:
        data = run(args.root, existing_edits=args.existing_edits, local_workers=args.local_workers, source_plan=args.source_plan)
        if data is not None and data["state"] != "complete":
            raise SystemExit(1)
