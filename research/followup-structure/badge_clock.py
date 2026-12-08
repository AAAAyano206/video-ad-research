"""Re-export three controlled clock shifts of the same native-backed badge."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = ROOT / ".runtime/followup-papers/structure-val/badge-clock"
sys.path.insert(0, str(ROOT / "research/production-proof/badge"))
import genuine_crest as badge


def quantified_trace(controls):
    return np.array([
        np.median((dynamic[core].astype(np.float32) - static[core]) @ badge.exp.LUMA)
        for dynamic, static, core in zip(controls["guide"], controls["flat"], controls["matte"] >= .98, strict=True)
    ])


def variant(carrier, mask, trace, shift):
    candidate = carrier.copy()
    altered = 0
    clipped = 0
    for frame, current in enumerate(carrier):
        core = (mask[frame] >= .98).astype(np.uint8)
        interior = (cv2.distanceTransform(core, cv2.DIST_L2, 5) / 3).clip(0, 1)
        other_frame = int(np.clip(frame + shift, 0, len(carrier) - 1))
        delta = float(trace[other_frame] - trace[frame])
        luma_adjusted = current[core > 0].astype(np.float32) + delta * interior[core > 0, None]
        clipped += int(np.count_nonzero((luma_adjusted < 0) | (luma_adjusted > 255)))
        candidate[frame][core > 0] = np.rint(luma_adjusted).clip(0, 255).astype(np.uint8)
        if np.any(candidate[frame][core == 0] != current[core == 0]):
            raise ValueError("Clock variant altered the carrier outside the same-time matte.")
        altered += int(np.count_nonzero(np.any(candidate[frame] != current, axis=-1)))
    return candidate, altered, clipped


def main():
    cv2.setNumThreads(1)
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())["badge_clock_intervention"]
    WORK.mkdir(parents=True, exist_ok=True)
    raw, texture, alpha, _lineage = badge.decode_assets()
    boxes, _support = badge.old.track(raw)
    controls = badge.make_guide(raw, boxes, texture, alpha)
    trace = quantified_trace(controls)
    archive = json.loads((ROOT / "research/production-proof/badge/evidence/review.json").read_text())
    carrier_path = badge.WORK / "real-crest-improved-before-hypit.mp4"
    archived_pre_sha = archive["actual_hypit"]["outputs"]["improved"]["original_input_sha256"]
    if badge.sha(carrier_path) != archived_pre_sha:
        raise ValueError("The actual archived original-VAE carrier fingerprint changed.")
    carrier = badge.from_rgb(carrier_path, badge.H, badge.W, badge.N)
    settings = (badge.SOURCE, badge.old.MASTER_SHA)
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    inputs = {}
    intervention = {}
    for shift, key in zip(protocol["offset_frames"], ("minus-12", "zero", "plus-12"), strict=True):
        pixels, altered, clipped = variant(carrier, controls["matte"], trace, shift)
        config = WORK / f"{key}.mp4"
        badge.exp.high.output(config, pixels, 0)
        inputs[key] = config
        intervention[key] = {"offset_frames": shift, "changed_pixels": altered, "clipped_channels": clipped}
        del pixels
    fingerprint = {key: badge.sha(path) for key, path in inputs.items()}
    start, stop = protocol["holdout_frames_end_exclusive"]
    common = slice(start, stop)
    responses = {}
    with badge.close_new_hypit_projects(WORK):
        sized, mother, sound = badge.prepare_master(WORK, settings)
        if badge.sha(sized) != badge.sha(badge.SIZED):
            raise ValueError("New Hypit export changed the badge source plate.")
        report = badge.exp.delivery.group_build(WORK / "hypit", "badge-registered-clock", inputs, fingerprint,
                    ffmpeg, ffprobe, 1, 2, sound, mother["master_frame_hashes"])
        rows = {row["id"]: row for row in report["outputs"]}
        source_glint = controls["source_glint"]
        mainrow = rows["zero"]
        for key, row in rows.items():
            path = badge.exp.delivery.verified_output(WORK / "hypit" / report["run"], row)
            if row["decoded_pcm_sha256"] != mainrow["decoded_pcm_sha256"]:
                raise ValueError("Clock intervention changed decoded sound.")
            if row["decoded_pcm_sha256"] != mother["outputs"][0]["decoded_pcm_sha256"]:
                raise ValueError("Clock intervention did not retain original decoded sound.")
            decoded = badge.from_rgb(path, badge.H, badge.W, badge.N)
            target_trace, rgb_guard = [], []
            for source, frame, alpha_matte, edit_scope in zip(raw, decoded, controls["matte"], controls["scope"],
                                                            strict=True):
                target_trace.append(float(np.percentile(frame[alpha_matte > .66] @ badge.exp.LUMA, 83)))
                difference = np.abs(frame.astype(np.int16) - source)
                rgb_guard.append(float(difference[~edit_scope].mean()))
            responses[key] = {
                **intervention[key],
                "common_frame_count": stop - start,
                "source_vs_treatment_p83_pearson_r": float(np.corrcoef(source_glint[common], target_trace[common])[0, 1]),
                "all_frames_source_vs_treatment_p83_pearson_r": float(np.corrcoef(source_glint, target_trace)[0, 1]),
                "outside_guard_per_frame_rgb_mae_p95": float(np.percentile(rgb_guard, 95)),
                "decoded_badge_p83_luma_per_frame": target_trace,
                **{key: row[key] for key in ("file_sha256", "decoded_rgb_frames_sha256", "decoded_pcm_sha256",
                                             "decoded_frames", "original_input_sha256", "delivery_crf",
                                             "hypit_build_id")}
            }
            del decoded
        output = {
            "protocol_sha256": badge.sha(protocol_path),
            "archived_h3_model_delta_retained": True,
            "genuine_archive_pre_hypit_carrier_sha256": archived_pre_sha,
            "new_h3_main_calls": 0,
            "new_h3_vae_calls": 0,
            "hypit_external_provider_requests": 0,
            "hypit_wall_seconds": round(report["build"]["build_wall_s"], 3),
            "hypit_local_operations": report["build"]["local_operations"],
            "raw_source_hood_p82_luma_per_frame": source_glint.tolist(),
            "registered_guide_median_light_delta_per_frame": trace.tolist(),
            "negative_controls": responses,
        }
    result = HERE / "badge-clock-results.json"
    result.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: {name: val for name, val in row.items() if not isinstance(val, list)}
                     for key, row in responses.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
