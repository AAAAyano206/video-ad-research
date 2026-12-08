"""Read back paired structural videos on the exact 144-frame display clock."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def probe(path, *arguments):
    return json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", *arguments, "-of", "json", str(path)], timeout=25))


def media(path, frame_count=144, frame_rate="24/1"):
    streams = probe(path, "-show_entries",
                    "stream=codec_type,width,height,avg_frame_rate,sample_rate,channels")["streams"]
    video, = [stream for stream in streams if stream["codec_type"] == "video"]
    frames = probe(path, "-select_streams", "v:0", "-show_frames", "-show_entries",
                   "frame=best_effort_timestamp_time")["frames"]
    times = [float(row["best_effort_timestamp_time"]) for row in frames]
    if video["avg_frame_rate"] != frame_rate or len(times) != frame_count:
        raise ValueError(f"{path.name} is not on the frozen display clock.")
    if not np.allclose(times, np.arange(frame_count) / 24, atol=1e-6, rtol=0):
        raise ValueError(f"{path.name} has a dropped, duplicated, or retimed presentation timestamp.")
    audio = next((row for row in streams if row["codec_type"] == "audio"), None)
    if audio:
        payload = subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
             "-map", "0:a:0", "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", "-f", "s16le", "-"],
            timeout=25)
        audio = {"source_sample_rate": int(audio["sample_rate"]), "source_channels": audio["channels"],
                 "verification_pcm_sample_rate": 48000, "verification_pcm_channels": 2,
                 "decoded_pcm_s16le_sha256": hashlib.sha256(payload).hexdigest(),
                 "decoded_samples_per_channel": len(payload) // 4}
    return {"file_sha256": digest(path), "frames": len(times), "fps": video["avg_frame_rate"],
            "width": video["width"], "height": video["height"], "audio": audio}


def frames(path, meta):
    shape = (meta["frames"], meta["height"], meta["width"], 3)
    decoded = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
         "-an", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=35)
    return np.frombuffer(decoded, dtype=np.uint8).reshape(shape)


def difference_trace(a, b):
    return np.asarray([np.abs(x.astype(np.int16) - y).mean() for x, y in zip(a, b, strict=True)])


def summary(trace):
    return {"framewise_rgb_mae_p50": float(np.median(trace)),
            "framewise_rgb_mae_p95": float(np.percentile(trace, 95)),
            "framewise_rgb_mae_max": float(np.max(trace)),
            "num_frames_nonidentical": int(np.count_nonzero(trace)),
            "framewise_rgb_mae_trace": trace.tolist()}


def same_pcm(*metas):
    audio = [record["audio"] for record in metas]
    if any(record is None for record in audio):
        return None
    pcm_hashes = {record["decoded_pcm_s16le_sha256"] for record in audio}
    return len(pcm_hashes) == 1


def vehicle_audit(case, meta):
    full, photo = (frames(ROOT / case[key], meta[key]) for key in ("final", "control"))
    receipt = load(ROOT / case["receipt"])["observations"]
    data = receipt["heldout_native_to_target_contacts"]
    manual = {row["frame"]: np.array(row["source_contact_manual_holdout_px"]) for row in data}
    raster = {row["frame"]: np.array(row["new_target_contact_raster_edge_px"]) for row in data}
    both = sorted({f for f in manual if any((f + offset) in raster
                                           for offset in case["contact_baselines_frames"] if offset)})
    same_clock = np.concatenate([np.linalg.norm(points - raster[f], axis=-1)
                                 for f, points in manual.items()])
    subset = {}
    for f in both:
        offsets = [offset for offset in case["contact_baselines_frames"] if f + offset in raster]
        subset[str(f)] = {
            str(offset): np.linalg.norm(manual[f] - raster[f + offset], axis=-1).tolist()
            for offset in offsets
        }
    return {"paired_full_vs_photo_only": summary(difference_trace(full, photo)),
            "decoded_audio_identical": same_pcm(meta["final"], meta["control"]),
            "contact_archived_labels_derived": {"labeled_frames": len(manual),
                "contact_points": len(same_clock), "euclidean_p95_px": float(np.percentile(same_clock, 95)),
                "same_frame_versus_shifted_on_sparse_overlap_px": subset,
                "scope": "Only two distinct labeled frames support the predeclared ±12 shift; archived target raster and manual source points, no new human label of the video."}}


def wheel_audit(case, meta):
    picture = frames(ROOT / case["comparison"], meta["comparison"])
    source, final = [picture[:, y:b, x:r] for x, y, r, b in case["comparison_panels"]]
    audio = meta["comparison"]["audio"]
    receipt = load(ROOT / case["receipt"])
    truth = receipt["qualified_assisted_h3_source"]
    edited = receipt["variation_delivery"]["delivery_quality"]
    owned = set(edited["source_observed_front_original_phase_pair_indices"])
    source_ids = {step["frame"] for step in truth["all_steps"] if step["spoke_has_independent_road_also"]}
    matching = sorted(owned & source_ids)
    intervals = []
    for interval in edited["speed_periods"]:
        lo, hi = interval["range"]
        ids = [index for index in matching if lo <= index <= hi]
        relative = interval["output_median_abs_anglestep_rad"] / interval["road_median_abs_anglestep_rad"]
        intervals.append({
            "inclusive_frames": [lo, hi], "clock_intersection_pair_count": len(ids),
            "archived_rate_summary_pair_count": interval["independent_pairs"],
            "archived_rate_summary_output_median_over_road_median": relative
        })
    return {"same_clock_panel_pixels": summary(difference_trace(source, final)),
            "comparison_track_audio_available": audio is not None,
            "independent_pair_clocks_derived_from_receipts": {
                "source_pair_count": len(source_ids), "source_and_final_common_pair_count": len(matching),
                "source_only_excluded_frames": sorted(source_ids - owned),
                "separate_clock_windows": intervals,
                "scope": "The archived rate summaries use a separate road-pair cohort. Their sample sizes must not be interpreted as counts from the three-way road/source-spoke/final intersection. RGB panel readback is not a new estimate of wheel speed."}}


def badge_audit(case, meta):
    full = frames(ROOT / case["full"], meta["full"])
    direct = {}
    for other in ("no_vae", "fixed", "refined"):
        control = frames(ROOT / case[other], meta[other])
        direct[other] = summary(difference_trace(full, control))
        del control
    source = load(ROOT / case["receipt"])
    full_trace = np.asarray([row["local_p83_luma"] for row in source["primary"]["frames"]])
    half = case["half_split_frame"]
    split = {}
    for name in ("flat_light_negative", "dynamic_guide_no_vae"):
        trace = np.asarray([row["local_p83_luma"] for row in source[name]["frames"]])
        split[name] = [float(np.corrcoef(a, b)[0, 1]) for a, b in
                       ((trace[:half], full_trace[:half]), (trace[half:], full_trace[half:]))]
    return {"decoded_audio_identical": same_pcm(*meta.values()),
            "paired_full_minus_controls": direct,
            "split_full_versus_controls_luma_pearson_r_from_receipt": split,
            "scope": "Half-shot correlations compare the archived badge output traces to full output, not to separately archived source pixels."}


def cabin_audit(case, meta, off_meta):
    side_by_side = frames(ROOT / case["comparison"], meta["comparison"])
    width = meta["final"]["width"]
    final = frames(ROOT / case["final"], meta["final"])
    source = side_by_side[:, :, :width]
    data = {"same_clock_mother_vs_final_panel_pixels": summary(difference_trace(source, side_by_side[:, :, width:])),
            "comparison_right_panel_integrity_error": summary(difference_trace(final, side_by_side[:, :, width:])),
            "comparison_and_final_pcm_identical": same_pcm(meta["comparison"], meta["final"])}
    if off_meta:
        off = frames(ROOT / case["local_off"], off_meta)
        trace = difference_trace(final, off)
        data["paired_final_minus_window_response_off"] = summary(trace)
        data["decoded_audio_identical_with_off"] = same_pcm(meta["final"], off_meta)
        data["phase_full_frame_rgb_mae_p50"] = [float(np.median(trace[start:stop]))
                                                for start, stop in case["phases_frames_end_exclusive"]]
    data["scope"] = "Full-frame difference can confirm visible model handoff and isolate the rendered light treatment; does not establish anatomical contact."
    return data


def main():
    source_path = HERE / "protocol.json"
    protocol = load(source_path)
    cases = protocol["archive"]
    expected = protocol["expected_video"]
    per_case_keys = {"vehicle": ("final", "control"), "wheel": ("comparison",),
                     "badge": ("source", "fixed", "full", "no_vae", "refined"), "cabin": ("final", "comparison")}
    stats = {}
    for cohort, keys in per_case_keys.items():
        print(f"Decoding {cohort}", flush=True)
        case = cases[cohort]
        meta = {key: media(ROOT / case[key], expected["frames"], expected["frame_rate"]) for key in keys}
        result = {"media": meta}
        if cohort == "vehicle":
            result.update(vehicle_audit(case, meta))
        elif cohort == "wheel":
            result.update(wheel_audit(case, meta))
        elif cohort == "badge":
            result.update(badge_audit(case, meta))
        else:
            off = ROOT / case["local_off"]
            if off.exists():
                result["local_off_media"] = media(off, expected["frames"], expected["frame_rate"])
                if result["local_off_media"]["file_sha256"] != case["off_expected_sha256"]:
                    raise ValueError("Private-window light control fingerprint does not match frozen protocol.")
            result.update(cabin_audit(case, meta, result.get("local_off_media")))
        stats[cohort] = result
    clock_records = load(HERE / "badge-clock-results.json")["negative_controls"]
    clock_media = {}
    for key, record in clock_records.items():
        meta = media(HERE / "evidence" / f"{key}.mp4", expected["frames"], expected["frame_rate"])
        if meta["file_sha256"] != record["file_sha256"]:
            raise ValueError(f"Published {key} does not match the actual Hypit output hash.")
        if meta["audio"]["decoded_pcm_s16le_sha256"] != record["decoded_pcm_sha256"]:
            raise ValueError(f"Published {key} does not match Hypit decoded PCM.")
        clock_media[key] = meta
    (HERE / "paired-media-results.json").write_text(json.dumps(
        {"protocol_sha256": digest(source_path), "cases": stats,
         "published_badge_clock_media": clock_media,
         "published_badge_clock_same_pcm": same_pcm(*clock_media.values())}, indent=2) + "\n")


if __name__ == "__main__":
    main()
