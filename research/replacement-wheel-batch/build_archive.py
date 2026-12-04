"""Package and verify the complete same-master wheel review for offline playback."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT = ROOT / ".runtime/replacement-wheel-batch"
PILOT_IDS = (12, 27, 46, 73)
MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
SPEC = importlib.util.spec_from_file_location("verified_offline_pack", HERE.parent / "paint-grid/package_offline.py")
offline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(offline)


def json_data(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def checked_input(path, expected):
    if not path.is_file() or offline.digest(path) != expected:
        raise ValueError(f"Archived item differs from its actual verification: {path.name}")
    return path


def output_assets(run, movies, review, pilot):
    book = offline.read(run / "orders.json")
    summary = offline.read(review / "summary.json")
    mother = offline.read(run / "hypit/mother.json")["outputs"][0]
    verified = summary["orders"]
    requested = [f"wheel-{index:03}" for index in (PILOT_IDS if pilot else range(1, 101))]
    if (list(verified) != requested or summary["exported_checked"] != len(requested)
            or summary["unique_decoded_pictures"] != len(requested) or summary["source"] != book["source"]
            or mother["original_input_sha256"] != book["source"]["frozen_master_sha256"]
            or mother["decoded_frames"] != 144):
        raise ValueError("Batch, master and matching decoded-video verification are required")
    files = {
        "media/master.mp4": checked_input(movies / "master.mp4", mother["file_sha256"]),
        "posters/master.jpg": checked_input(review / "master-poster.jpg", summary["master_poster_jpg_sha256"]),
    }
    metadata = {row["id"]: row for row in book["orders"]}
    catalog = []
    builds = {}
    for key in requested:
        data = offline.read(movies / f"{key}.json")
        audit = verified[key]
        row, h3, hypit = data["delivery"], data["original_h3"], data["hypit"]
        if (data["id"] != key or audit["hypit_file"] != row["file"] or row["file"] != f"{key}.mp4"
                or audit["hypit_file_sha256"] != row["file_sha256"] or row["decoded_frames"] != 144
                or audit["decoded_rgb_frames_sha256"] != row["decoded_rgb_frames_sha256"]
                or row["decoded_pcm_sha256"] != mother["decoded_pcm_sha256"]
                or row["original_input_sha256"] != h3["source_sha256"] or key not in hypit["targets"]
                or hypit["external_provider_requests"] != 0 or data["variant_text_to_video_calls"] != 0
                or h3["weight_guard"]["rank"] != 3 or h3["weight_guard"]["production_weight_written"]
                or not all(h3[stage]["model"] == MODEL for stage in ("encode", "decode"))
                or len(audit["screen"]) != 8):
            raise ValueError(f"{key} is missing exact H3, Hypit or decoded-media lineage")
        spec = metadata[key]
        weight = h3["weight_guard"]
        builds[hypit["build_id"]] = hypit
        movie, image, receipt = f"media/{key}.mp4", f"comparisons/{key}.jpg", f"evidence/orders/{key}.json"
        poster = f"posters/{key}.jpg"
        files[movie] = checked_input(movies / row["file"], row["file_sha256"])
        files[image] = checked_input(review / f"{key}.jpg", audit["comparison_jpg_sha256"])
        files[poster] = checked_input(review / f"{key}-poster.jpg", audit["poster_jpg_sha256"])
        files[receipt] = json_data({
            "order": spec, "source": book["source"], "audit": audit, "delivered_media": row,
            "original_h3_vae": {stage: {name: h3[stage][name] for name in
                                ("model", "operation", "input_sha256", "output_sha256", "prompt_id", "seconds")}
                                for stage in ("encode", "decode")},
            "weight_guard": weight, "reference_highpass_gain": h3["high_frequency_guide_share"], "hypit": hypit,
            "new_text_to_video_calls": 0, "routing_selection": data.get("routing_selection"),
        })
        catalog.append({
            "id": key, "structure": spec["structure"]["label"], "finish": spec["finish"]["label"],
            "video": movie, "poster": poster, "comparison": image, "receipt": receipt, "checks": audit["screen"],
            "encodeSeconds": h3["encode"]["seconds"], "decodeSeconds": h3["decode"]["seconds"],
            "weightBefore": weight["heldout_activation_rmse_before"],
            "weightAfter": weight["heldout_activation_rmse_after"], "hypitBuild": hypit["build_id"],
            "hypitWall": hypit["build_wall_s"], "hypitTargets": len(hypit["targets"]),
        })
    if len({verified[key]["decoded_rgb_frames_sha256"] for key in requested}) != len(requested):
        raise ValueError("Distinct Hypit outputs are required")
    manifest = {
        "archive_format": "wheel-replacement-offline-review/1",
        "source_master_sha256": book["source"]["frozen_master_sha256"],
        "mother": "media/master.mp4", "picture": {"width": 576, "height": 384, "frames": 144, "fps": 24, "seconds": 6},
        "original_pcm_sha256": mother["decoded_pcm_sha256"],
        "exported_variants": len(catalog),
        "motion_screen_passed": summary["motion_and_protection_all_checks_pass"],
        "paired_visual_separation_screen_passed": summary["orders_above_separation_screen"],
        "same_frame_nearest_pair": summary["nearest_pair"],
        "min_rectified_same_frame_rgb_mae": summary["candidate_minimum_same_frame_canonical_rgb_mae"],
        "human_release_review": "pending", "orders": catalog,
        "stage_times_seconds": {
            "encode_sum_all_variants": round(sum(row["encodeSeconds"] for row in catalog), 3),
            "decode_sum_all_variants": round(sum(row["decodeSeconds"] for row in catalog), 3),
            "hypit_build_wall_seconds_sum_including_reused_variant_builds":
                round(sum(build["build_wall_s"] for build in builds.values()), 3),
        },
    }
    files["catalog.js"] = b"window.wheelArchive = " + json_data({
        "motionPass": manifest["motion_screen_passed"], "orders": catalog,
        "timing": manifest["stage_times_seconds"],
    }).rstrip() + b";\n"
    for name in ("index.html", "app.js", "style.css"):
        files[name] = (HERE / "archive" / name).read_bytes()
    for name in ("target-catalog.jpg", "pilot-027-ablation.jpg", "pilot-attribution.json"):
        files[f"evidence/{name}"] = HERE / "evidence" / name
    return manifest, files


def package(run, movies, review, out, pilot):
    if out.suffix != ".zip" or out.exists():
        raise ValueError("Choose a new .zip output path")
    manifest, files = output_assets(run, movies, review, pilot)
    info = {}
    for relative, source in files.items():
        if isinstance(source, bytes):
            if any(marker in source for marker in ("/Users/".encode(), b"ssh://", "\u9886\u5bfc".encode())):
                raise ValueError(f"Unintended local metadata in {relative}")
            info[relative] = {"bytes": len(source), "sha256": hashlib.sha256(source).hexdigest()}
        else:
            info[relative] = {"bytes": source.stat().st_size, "sha256": offline.digest(source)}
    manifest["files"] = info
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wheel-archive-", dir=out.parent) as temp:
        pending = Path(temp) / "verified.zip"
        with ZipFile(pending, "w") as archive:
            for relative, source in sorted(files.items()):
                offline.add_file(archive, out.stem, relative, source)
            offline.add_file(archive, out.stem, "manifest.json", json_data(manifest))
        offline.verify(pending, out.stem, manifest)
        os.link(pending, out)
    print(f"{out}: {manifest['exported_variants']} real variants, {out.stat().st_size} bytes, SHA-256 {offline.digest(out)}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=DEFAULT)
    cli.add_argument("--delivery", type=Path, help="Verified alternate delivery folder")
    cli.add_argument("--review", type=Path, help="Audit folder for the exact chosen delivery")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pilot", action="store_true", help="Package only the four validated preliminary files for testing")
    args = cli.parse_args()
    run = args.run.resolve()
    delivery = args.delivery.resolve() if args.delivery else run / "delivery"
    review = args.review.resolve() if args.review else run / "review"
    package(run, delivery, review, args.out.resolve(), args.pilot)


if __name__ == "__main__":
    main()
