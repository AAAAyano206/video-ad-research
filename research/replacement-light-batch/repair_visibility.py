"""Test a shared restricted light-gain rule on low-visibility Hypit outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import full_timeline as audit
from deliver_batch import Guides, detail_check, neutral_reuse, verified_native
from prepare import REF, SOURCE_SHA, WORK, digest, dump, high
from run import delivery, part_picture, prepare_master
from scene import draw_comparison


GAINS = (1.06, 1.10)
VISIBILITY_GATE = "full_shot_brightness_visible"


def read(path):
    return json.loads(path.read_text())


def audit_file(path, expected_mother_pcm, result):
    digest_expected = result["file_sha256"]
    if digest(path) != digest_expected:
        raise ValueError(f"Delivered image changed at {path}")
    # Actual media and PCM are verified again by the same native library.
    from subprocess import check_output
    output = check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vn",
                           "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", "-f", "s16le", "-"])
    if len(output) != 288000 * 2 * 2 or hashlib.sha256(output).hexdigest() != expected_mother_pcm:
        raise ValueError(f"Sound no longer matches original master exactly: {path}")


def make_candidate(source, matte, difference, gain):
    # This adjusts the positive luma of the actual paired native decode only
    # inside the order's existing track. Dark pixels, original highlights and
    # exterior support keep the stock reconstruction contribution.
    luma = difference @ REF.LUMA
    increase = np.clip(luma, 0., 38.) * (gain - 1.)
    return part_picture(source, matte, difference + increase[..., None])


def check_pairs(records):
    keys = list(records)
    signatures = np.asarray([records[key]["sampled_delivered_luma"] for key in keys], np.int16)
    accepted, counts, _ = audit.separation(signatures, 0)
    tri = np.triu_indices(len(keys), 1)
    low = min(counts[tri])
    return {"passes": int(accepted[tri].sum()), "pairs": len(tri[0]), "minimum_qualifying_frames": int(low),
            "failed_pairs": [[keys[i], keys[j], int(counts[i, j])] for i, j in zip(*tri, strict=True) if not accepted[i, j]]}


def arm(work, old, affected, fills, original, actual_master, neutral, sound, mother, baseline, gain):
    trialpath = work / f"gain-{gain:.2f}"
    trialpath.mkdir(exist_ok=True, parents=True)
    native_notes = {}
    sources = {}
    for order_id in affected:
        folder = old / "native" / order_id
        prior = baseline[order_id]
        receipt = verified_native(folder / "isolated.latent", folder / "decode/hero.mp4",
                                  folder / "decode/decode.json", "decode", 2)
        if receipt["output_sha256"] != prior["isolated_native"]["output_sha256"]:
            raise ValueError(f"Expected the original isolated native decode for {order_id}")
        native_notes[order_id] = receipt
        picture = high.read(folder / "decode/hero.mp4").astype(np.float32)
        _, matte = fills.order(order_id)
        video = make_candidate(original, matte, picture - neutral, gain)
        path = trialpath / f"{order_id}-candidate.mp4"
        high.output(path, video, 0)
        sources[order_id] = path
    local = trialpath / "hypit"
    local.mkdir(exist_ok=True)
    source_hashes = {i: digest(path) for i, path in sources.items()}
    hypo = delivery.group_build(local, "positive-luma", sources, source_hashes,
                                shutil.which("ffmpeg"), shutil.which("ffprobe"), 2, 1,
                                sound, mother["master_frame_hashes"])
    tested = dict(baseline)
    mixed = {}
    for row in hypo["outputs"]:
        key = row["id"]
        media = delivery.verified_output(local / hypo["run"], row)
        if row["decoded_frames"] != 144 or row["original_input_sha256"] != source_hashes[key]:
            raise ValueError("Hypit did not deliver the actual adjusted native frames")
        audit_file(media, mother["outputs"][0]["decoded_pcm_sha256"], row)
        ref, matte = fills.order(key)
        pixels = high.read(media)
        measured = detail_check(actual_master, pixels, ref, matte, fills, key)
        signatures = measured.pop("sampled_delivered_luma")
        tested[key] = baseline[key] | {"quality": measured, "hypit": row, "file_sha256": row["file_sha256"],
                                       "hypit_build": hypo["build"], "sampled_delivered_luma": signatures,
                                       "common_rule": {"gain": gain, "positive_8bit_luma_cap": 38., "source_isolated_decode": native_notes[key]}}
        draw_comparison(trialpath / f"{key}-same-time.jpg",
                        {"原 H3 母版": actual_master, "首次 Hypit 成片": high.read(old / "delivery" / row["file"]),
                         "共同强度规则后的成片": pixels}, [36, 56, 84, 134], (29, 120, 555, 322))
        mixed[key] = media
    count = sum(row["quality"]["technical_pass"] for row in tested.values())
    pairs = check_pairs(tested)
    report = {"positive_luma_gain": gain, "native_isolated_decode_reused": True,
              "new_ModelArts_requests": 0, "existing_H3_weights_touched": False,
              "technical_pass_count": count, "pair_visibility": pairs, "reconstructed_Hypit": hypo["build"],
              "rows": {key: {k: v for k, v in tested[key].items() if k != "sampled_delivered_luma"} for key in mixed}}
    dump(trialpath / "result.json", report)
    print(gain, count, pairs, {key: report["rows"][key]["quality"]["qualified_visible_frames"] for key in mixed}, flush=True)
    return report, mixed, tested


def run(old, guide_path, work):
    original_path, mother, sound = prepare_master(old)
    if digest(original_path) != SOURCE_SHA:
        raise ValueError("Cannot rebind an unrelated original H3 mother")
    original = high.read(original_path)
    fills = Guides(guide_path, original)
    actual_master_path = old / "delivery" / "master.mp4"
    actual_master = high.read(actual_master_path)
    _, neutral, _ = neutral_reuse(old, original)
    baseline_result = read(old / "full-result.json")
    baseline = {row["id"]: read(old / "delivery" / (row["id"] + ".json")) for row in baseline_result["rows"]}
    if len(baseline) != 100:
        raise ValueError("Expected 100 original Hypit files")
    relevant = [key for key, before in baseline.items() if not before["quality"]["technical_pass"]]
    if not relevant or any(frozenset(k for k, passed in baseline[key]["quality"]["gates"].items() if not passed)
                           != {VISIBILITY_GATE} for key in relevant):
        raise ValueError("Repair only the complete ordered cohort's pure low-visibility cases")
    for key, row in baseline.items():
        delivery.require_hash(old / "delivery" / row["hypit"]["file"], row["file_sha256"])
    for gain in GAINS:
        result, changed, tested = arm(work, old, relevant, fills, original, actual_master, neutral,
                                     sound, mother, baseline, gain)
        if result["technical_pass_count"] != 100 or result["pair_visibility"]["passes"] != 4950:
            continue
        selected = work / "selected"
        selected.mkdir(exist_ok=True)
        shutil.copyfile(actual_master_path, selected / "master.mp4")
        delivery.require_hash(selected / "master.mp4", baseline_result["source_master"]["file_sha256"])
        same = 0
        for key, row in tested.items():
            file = row["hypit"]["file"]
            src = changed.get(key, old / "delivery" / file)
            shutil.copyfile(src, selected / file)
            delivery.require_hash(selected / file, row["file_sha256"])
            if key not in changed:
                same += int(digest(selected / file) == digest(old / "delivery" / file))
        if same != len(baseline) - len(changed) or len({row["hypit"]["decoded_rgb_frames_sha256"] for row in tested.values()}) != 100:
            raise ValueError("Passing original bytes or unique delivered pictures were lost")
        summary = result | {"actual_Hypit_outputs": len(tested), "original_baseline_sha256": digest(old / "full-result.json"),
                            "exactly_reused_previously_passing_bytes": same, "mother": baseline_result["source_master"],
                            "selected_deliveries": {key: row["hypit"] for key, row in tested.items()}}
        dump(work / "repaired-summary.json", summary)
        return
    print("No candidate passed every frozen technical and pair gate, retained baseline.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-run", type=Path, default=WORK / "stock-h3-worker2")
    parser.add_argument("--guides", type=Path, default=WORK / "full-guides")
    parser.add_argument("--work", type=Path, default=WORK / "visibility-repair")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.original_run, args.guides, args.work)
