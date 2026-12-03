"""Package the verified 100 Hypit badge clips as a portable media archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".runtime/replacement-badge-batch"
TIMELINE = {"width": 576, "height": 384, "fps": 24, "frames": 144, "duration_s": 6.0}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(work):
    delivery = work / "delivery"
    receipt_path = delivery / "manifest.json"
    receipt = json.loads(receipt_path.read_bytes())
    expected = [f"variant-{idx:03d}" for idx in range(1,101)]
    rows = receipt["variants"]
    if ([row["id"] for row in rows] != expected or receipt["variant_count"] != 100
            or receipt["video"] != TIMELINE or receipt["unique_final_decoded_picture_sha256"] != 100
            or receipt["unique_edited_latent_sha256"] != 100 or not receipt.get("resident_h3_process_ids_unchanged")):
        raise ValueError("A complete 100-order current-generation badge proof is required to build the archive.")
    master = receipt["master"]
    source_pcm = master["decoded_pcm_sha256"]
    master_name = "master.mp4"
    meta = {
        "title": "汽车广告车标特写 · 同一母版的 100 条研究样片",
        "description": "十种珐琅底色与十款原创银纹。相同盾形外框、镜头、机盖与原声。",
        "video": TIMELINE, "audio_pcm_sha256": source_pcm, "master": {
            "file": master_name, "original_h3_source_sha256": receipt["source"]["source_sha256"],
            "mp4_sha256": master["file_sha256"], "picture_sha256": master["decoded_rgb_frames_sha256"]
        },
        "registered_variants": 100, "automatic_technical_qualified": receipt["automatic_technical_qualified"],
        "full_human_content_review_complete": receipt["full_human_content_review_complete"],
        "full_experiment_manifest_sha256": sha(receipt_path), "variants": [],
    }
    sources = {master_name: (delivery / master_name, master["file_sha256"])}
    for row in rows:
        verified = row["hypit"]
        key = row["id"]
        name = f"variants/{key}.mp4"
        if (verified["file"] != name or verified["decoded_frames"] != 144
                or verified["decoded_pcm_sha256"] != source_pcm
                or verified["original_input_sha256"] != row["candidate_sha256"]):
            raise ValueError(f"{key} differs from its verified Hypit output.")
        sources[name] = delivery / name, verified["file_sha256"]
        meta["variants"].append({
            "id": key, "file": name, "enamel": row["color_label"], "motif": row["motif_label"],
            "mp4_sha256": verified["file_sha256"], "picture_sha256": verified["decoded_rgb_frames_sha256"],
            "automatic_technical_qualified": all(row["quality"]["gates"].values()),
            "failed_technical_gates": [name for name, passed in row["quality"]["gates"].items() if not passed],
            "modelarts_vae_run": row["native_h3_vae_decode"]["prompt_id"],
            "edited_latent_sha256": row["edited_latent_sha256"], "hypit_build": verified["hypit_build_id"],
        })
    if len({reference[1] for reference in sources.values()}) != 101 or sum(
        row["automatic_technical_qualified"] for row in meta["variants"]
    ) != meta["automatic_technical_qualified"]:
        raise ValueError("Archive sources are duplicates or state a different qualification count.")
    for filename, (path, fingerprint) in sources.items():
        if sha(path) != fingerprint:
            raise ValueError(f"Archive source checksum changed: {filename}")
    grid_name = "100-delivered-badge-frames.jpg"
    preview = work / grid_name
    meta["contact_sheet"] = {"file": grid_name, "sha256": sha(preview), "frame": 134}
    guide = (
        "汽车广告车标特写研究样片\n\n"
        "解压后用常用播放器打开 master.mp4 看原母版。variants 里的文件为同一母版的 100 条真实变体。\n"
        "先看 100-delivered-badge-frames.jpg 可以迅速对照第 5.58 秒的各个样式。\n"
        "manifest.json 写有编号、颜色、银纹、技术筛查和每条文件的 SHA-256。\n"
        f"技术筛查 {meta['automatic_technical_qualified']}/100。业务内容审批需独立进行。\n"
        "每条素材为 6 秒、576×384、每秒 24 帧，保留原声。\n"
    )
    output = work / "automotive-badge-100.zip"
    temp = output.with_suffix(".part.zip")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            archive.writestr("README.txt", guide)
            archive.writestr("manifest.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            archive.write(preview, grid_name)
            for name, (path, _fingerprint) in sources.items():
                archive.write(path, name)
        with zipfile.ZipFile(temp) as archive:
            required = {"README.txt", "manifest.json", grid_name, *sources}
            if len(archive.namelist()) != len(required) or set(archive.namelist()) != required or archive.testzip():
                raise ValueError("The badge ZIP does not contain the complete CRC-verified asset list.")
            for name, (_path, fingerprint) in sources.items():
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != fingerprint:
                        raise ValueError(f"ZIP copy does not match the source file: {name}")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    proof = {"file": output.name, "sha256": sha(output), "bytes": output.stat().st_size,
             "zip_crc_verified_members": len(required), "verified_h264_mp4_hashes": len(sources),
             "verified_manifest_sha256": meta["full_experiment_manifest_sha256"]}
    (work / "archive-verification.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(proof, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    package(ap.parse_args().work.resolve())
