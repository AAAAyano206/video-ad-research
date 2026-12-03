"""Verify the format-qualified orders as a separate, full 100-file Hypit grid."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from run import FINAL, HERE, MASTER, MIXED, WORK, baseline, delivery, score
from report import same_picture_checks


def compose_inputs(work, selected):
    proof = delivery.read(FINAL / "decoded/receipts.json")
    old_digest = delivery.native.sha(FINAL / "decoded/receipts.json")
    experiment = WORK / "trial/decoded"
    trial = {row["id"]: row for row in delivery.read(experiment / "receipts.json")["orders"]}
    decoded = work / "decoded"
    decoded.mkdir(parents=True, exist_ok=True)
    method = hashlib.sha256((old_digest + delivery.native.sha(experiment / "receipts.json")
                             + repr(sorted(selected))).encode()).hexdigest()
    for index, row in enumerate(proof["orders"]):
        key = row["id"]
        source_folder, chosen = (experiment, trial[key]) if key in selected else (FINAL / "decoded", row)
        if chosen["edited_latent_sha256"] != row["edited_latent_sha256"]:
            raise ValueError(f"H3 latent changed: {key}.")
        source = source_folder / f"{key}.mp4"
        delivery.require_hash(source, chosen["source_sha256"])
        target = decoded / source.name
        if not target.exists():
            target.symlink_to(source)
        delivery.require_hash(target, chosen["source_sha256"])
        proof["orders"][index] = dict(chosen, method_sha256=method)
    proof.pop("hypit_profile_policy", None)
    proof["lossless_rgb_selected_orders"] = sorted(selected)
    delivery.native.save(decoded / "receipts.json", proof)
    for item in ("basis", "basis.json"):
        path = work / item
        if not path.exists():
            path.symlink_to(FINAL / item)


def retain(cache, previous, build):
    name = f"{build['name']}.json"
    checkpoint = delivery.read(previous / name)
    if checkpoint["build"] != build or Path(checkpoint["run"]).name != checkpoint["run"]:
        raise ValueError(f"Unverified original Hypit group: {name}.")
    folder = cache / checkpoint["run"]
    if not folder.exists():
        with tempfile.TemporaryDirectory(prefix="retain-", dir=cache) as temporary:
            dest = Path(temporary) / folder.name
            shutil.copytree(previous / folder.name, dest)
            dest.rename(folder)
    for row in checkpoint["outputs"]:
        delivery.verified_output(folder, row)
    if build["name"] == "mother":
        delivery.require_hash(folder / "continuous-audio.m4a", checkpoint["audio_file_sha256"])
    delivery.native.save(cache / name, checkpoint)
    return checkpoint


def assemble(work, original, selected):
    manifest, sources = delivery.read_inputs(MASTER, FINAL / "orders.json", work / "decoded",
                                              work / "decoded/receipts.json", delivery.ORDER_IDS)
    profiles = {row["id"]: row["delivery_crf"] for row in original["variants"]}
    manifest["variant_profile_crf"] = profiles
    manifest["profile_crf"] = original["provider_video_profile"]["master_crf"]
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    out = work / "delivery"
    if out.exists():
        delivery.reuse_output(out, fingerprint, list(sources))
        return
    cache = work / ".delivery.hypit-work"
    cache.mkdir(exist_ok=True)
    delivery.native.save(cache / "manifest.json", manifest)
    old_cache = MIXED / ".delivery.hypit-work"
    retained, new = [], []
    for build in original["hypit_builds"]:
        if selected.isdisjoint(build["targets"]):
            retained.append(retain(cache, old_cache, build))
        else:
            remaining = [key for key in build["targets"] if key not in selected]
            if remaining:
                new.append((build["name"], profiles[remaining[0]], remaining))
    mother, *groups = retained
    start = max(int(build["name"].split("-")[1]) for build in original["hypit_builds"] if build["name"] != "mother") + 1
    for profile in sorted({profiles[key] for key in selected}):
        group = [key for key in sources if key in selected and profiles[key] == profile]
        new.extend((f"group-{start + offset//6:03}", profile, group[offset:offset+6]) for offset in range(0, len(group), 6))
        start += (len(group) + 5) // 6
    expected = {row["order"]["id"]: row["upstream_source"]["source_sha256"] for row in manifest["records"]}
    audio = cache / mother["run"] / "continuous-audio.m4a", mother["audio"]
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        raise ValueError("FFmpeg and FFprobe are required by Hypit delivery.")

    def build_group(task):
        name, profile, ids = task
        return delivery.group_build(cache, name, {key: sources[key] for key in ids},
                                    {key: expected[key] for key in ids}, ffmpeg, ffprobe, 4, profile,
                                    audio, mother["master_frame_hashes"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        groups.extend(pool.map(build_group, new))
    groups.sort(key=lambda item: item["build"]["name"])
    delivery.publish(cache, out, manifest, fingerprint, mother, groups)


def main():
    source, original, _ = baseline()
    output = HERE / "evidence"
    proof = delivery.read(output / "summary.json")
    selected = set(proof["strict_and_primary_recovered"])
    if not selected:
        return
    delivery.require_hash(WORK / "trial/delivery/delivery.json", proof["trial_delivery_sha256"])
    work = WORK / "mixed"
    compose_inputs(work, selected)
    assemble(work, source, selected)
    receipt_file = work / "delivery/delivery.json"
    current = delivery.read(receipt_file)
    old = {row["id"]: row for row in source["variants"]}
    if current["master"]["file_sha256"] != source["master"]["file_sha256"]:
        raise ValueError("Retained master file changed.")
    for item in current["variants"]:
        key = item["id"]
        wanted = proof["cases"][key]["candidate_file_sha256"] if key in selected else old[key]["file_sha256"]
        if item["file_sha256"] != wanted or item["decoded_pcm_sha256"] != old[key]["decoded_pcm_sha256"]:
            raise ValueError(f"Mixed output is not byte-identical to the previously verified delivery: {key}.")
        delivery.verified_output(work / "delivery", item)
    strict = score(work)
    pairs = sum(len(rows) for rows in strict["pairs"].values())
    if not same_picture_checks(original, strict, receipt_file) or pairs != 900 or not strict["all_expected_files_present_without_extra_variants"]:
        raise ValueError("Missing full-grid review or a strict threshold changed.")
    old_pass = {key for key, row in original["variants"].items() if row["automatic_screen_pass"]}
    passes = {key for key, row in strict["variants"].items() if row["automatic_screen_pass"]}
    before_bytes = sum((MIXED / "delivery" / item["file"]).stat().st_size for item in old.values())
    after_bytes = sum((work / "delivery" / item["file"]).stat().st_size for item in current["variants"])
    intermediates = {key: (work / "decoded" / f"{key}.mp4").stat().st_size
                     for key in sorted(selected)}
    unmodified_intermediates = {key: (FINAL / "decoded" / f"{key}.mp4").stat().st_size
                                for key in sorted(selected)}
    result = {"scope": "100 actual outputs with selectively applied pixel-identical RGB repacks.",
              "baseline_strict_pass": len(old_pass), "mixed_strict_pass": len(passes),
              "primary_pass": strict["experimental_motion_color_gate_audit"]["automatic_pass_count_with_legacy_color"],
              "newly_passed": sorted(passes - old_pass), "regressed": sorted(old_pass - passes),
              "remaining_failures": sorted(set(old) - passes), "changed_intermediate_format": sorted(selected),
              "unchanged_video_bytes_verified": 100 - len(selected), "same_verified_candidate_bytes": len(selected),
              "pair_count": pairs, "failed_sibling_pairs": strict["failed_sibling_pairs"], "new_vae_or_t2v": 0,
              "before_variant_bytes": before_bytes, "after_variant_bytes": after_bytes,
              "final_variant_bytes_increase_pct": round(100 * (after_bytes - before_bytes) / before_bytes, 4),
              "selected_rgb_intermediate_bytes": intermediates,
              "selected_original_intermediate_bytes": unmodified_intermediates,
              "hypit_receipt_sha256": delivery.native.sha(receipt_file),
              "full_strict_report_sha256": delivery.native.sha(work / "quality-color-stress.json")}
    delivery.native.save(output / "mixed-summary.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
