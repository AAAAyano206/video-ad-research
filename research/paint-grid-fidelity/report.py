"""Summarize the actual paired Hypit exports, and draw crops from both arms."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import CONTROLS, FINAL, HERE, PILOT, WORK, delivery, original_receipts
import quality

FIELD = "p95_directional_rgb_second_difference"
CHECKS = ("orders_sha256", "frozen_reference_file_sha256", "source_track_sha256", "original_h3_master_sha256",
          "automatic_limits", "minimum_sibling_distinction", "paint_measurement_baseline")
LABELS = {"door": "门板", "hood": "机盖"}


def failures(row):
    return sorted(key for key, value in row["checks"].items() if not value)


def measurements(row, region):
    result = row["motion_aligned_directional_color_diagnostic"][region]
    gate = row["experimental_motion_color_gate"][region]
    maximum = result[f"{FIELD}_maximum_frame"]
    return {"p95": result[f"{FIELD}_p95_across_frames"], "maximum": maximum[FIELD], "maximum_frame": maximum["frame"],
            "limit_p95": gate["approved_p95_across_frames"], "limit_maximum": gate["approved_maximum_frame_value"],
            "legacy_flagged_frame_comparisons": gate["legacy_flagged_frame_comparisons"], "passed": gate["pass"]}


def audited_cases():
    published, baseline = original_receipts()
    initial = {row["id"]: row for row in published["variants"]}
    cases = {}
    for label in ("pilot", "remaining", "controls"):
        path = WORK / label
        trial = delivery.read(path / "quality-color-stress.json")
        manifest = delivery.read(path / "delivery/delivery.json")
        if (not all(trial[key] == baseline[key] for key in CHECKS)
                or not all(trial["hypit_receipt_checks"].values())
                or manifest["master"]["decoded_rgb_frames_sha256"] != published["master"]["decoded_rgb_frames_sha256"]):
            raise ValueError(f"The common quality or master binding differs in {label}.")
        for candidate in manifest["variants"]:
            key = candidate["id"]
            old, before, after = initial[key], baseline["variants"][key], trial["variants"][key]
            source_sha = old["original_input_sha256"]
            if (candidate["original_input_sha256"] != source_sha or (old["delivery_crf"], candidate["delivery_crf"]) != (8, 1)
                    or old["decoded_pcm_sha256"] != candidate["decoded_pcm_sha256"] or key in cases
                    or not after["checks"]["original_pcm_48000_stereo_sample_exact"]):
                raise ValueError(f"A/B provenance mismatch: {key}.")
            old_file = delivery.verified_output(FINAL / "delivery", old)
            new_file = delivery.verified_output(path / "delivery", candidate)
            readings = {region: {"crf8": measurements(before, region), "crf1": measurements(after, region)}
                        for region in LABELS}
            for pair in readings.values():
                for limit in ("limit_p95", "limit_maximum"):
                    if pair["crf8"][limit] != pair["crf1"][limit]:
                        raise ValueError(f"A/B changed a cutoff: {key}.")
            cases[key] = {"arm": label, "paint": old["order"]["paint_zh"], "light": old["order"]["light_zh"],
                          "crf8_pass": before["automatic_screen_pass"], "crf1_pass": after["automatic_screen_pass"],
                          "crf8_failed_checks": failures(before), "crf1_failed_checks": failures(after),
                          "newly_failed_checks": sorted(set(failures(after)) - set(failures(before))),
                          "paint_regions": readings, "identical_vae_picture_sha256": source_sha,
                          "crf8_file_sha256": old["file_sha256"], "crf1_file_sha256": candidate["file_sha256"],
                          "crf8_bytes": old_file.stat().st_size, "crf1_bytes": new_file.stat().st_size,
                          "candidate_build_id": candidate["hypit_build_id"]}
    expected = {key for key, item in baseline["variants"].items() if not item["automatic_screen_pass"]} - {"variant-015"}
    if {key for key, case in cases.items() if case["arm"] != "controls"} != expected or len(expected) != 24:
        raise ValueError("The A/B did not cover all 24 previously failing CRF8 outputs.")
    return baseline, cases


def frame(path, index):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{index})",
                                    "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"], timeout=15)
    return Image.open(BytesIO(data)).convert("RGB")


def chart(cases, output):
    selected = [("variant-014", "door", "crf8"), ("variant-075", "door", "crf8"),
                ("variant-002", "hood", "crf1"), ("variant-083", "hood", "crf1")]
    protocol = quality.retake.read(quality.retake.PROTOCOL)
    tracks = {key: np.rint(value * quality.WIDTH / protocol["width"]).astype(int)
              for key, value in quality.retake.frame_boxes(protocol).items()}
    target = Image.new("RGB", (1680, 1250), "#101923")
    draw = ImageDraw.Draw(target)
    font_path = Path("/System/Library/Fonts/PingFang.ttc")
    if font_path.exists():
        title, font, small = (ImageFont.truetype(str(font_path), size) for size in (44, 30, 23))
    else:
        from review import presentation_font
        title, font, small = presentation_font(44, True), presentation_font(28), presentation_font(22)
    draw.text((28, 20), "同一 H3 潜空间输出，比较两档 Hypit 编码", fill="#edf5fc", font=title)
    draw.text((28, 78), "同秒同区域抽帧。左列峰值按各档整段计算，可能落在不同帧。右列为 RGB 像素差 ×8。", fill="#afc1d3", font=small)
    for x, heading in zip((370, 795, 1220), ("已发布 CRF 8", "对照 CRF 1", "RGB 像素差 ×8"), strict=True):
        draw.text((x, 127), heading, fill="#a8e1a7", font=font)
    for y, (key, region, focus) in enumerate(selected, 1):
        case = cases[key]
        measure = case["paint_regions"][region]
        index = measure[focus]["maximum_frame"]
        box = tuple(tracks[region][index])
        pictures = [frame(directory / "variants" / f"{key}.mp4", index).crop(box) for directory in
                    (FINAL / "delivery", WORK / case["arm"] / "delivery")]
        delta = abs(np.asarray(pictures[1], np.int16) - np.asarray(pictures[0], np.int16))
        heat = Image.fromarray(np.clip(delta * 8, 0, 255).astype(np.uint8))
        top = 170 + 254 * (y - 1)
        before, after = (measure[arm]["maximum"] for arm in ("crf8", "crf1"))
        limit = measure["crf8"]["limit_maximum"]
        draw.text((28, top), f"{key} · {LABELS[region]}", fill="#edf5fc", font=font)
        draw.text((28, top+39), f"{case['paint']} / {case['light']}", fill="#afc1d3", font=small)
        draw.text((28, top+73), f"{index/24:.2f} 秒 · 源帧 {index}", fill="#afc1d3", font=small)
        draw.text((28, top+118), f"全片区域峰值 {before:.2f} → {after:.2f}", fill="#edf5fc", font=small)
        draw.text((28, top+153), f"固定门槛 {limit:.2f}", fill="#afc1d3", font=small)
        for x, picture in zip((370, 795, 1220), (*pictures, heat), strict=True):
            # Render with nearest-neighbor repeat to make the original pixel differences visible.
            factor = min(394 / picture.width, 206 / picture.height)
            size = round(picture.width * factor), round(picture.height * factor)
            target.paste(picture.resize(size, Image.Resampling.NEAREST), (x, top))
    target.save(output, quality=92, subsampling=0)


def continuity_panel(cases, output):
    protocol = quality.retake.read(quality.retake.PROTOCOL)
    tracks = np.stack([np.rint(value * quality.WIDTH / protocol["width"]).astype(int)
                       for value in quality.retake.frame_boxes(protocol).values()])
    rows = (("variant-081", 22, "熔岩橙自然日光 · 修复"), ("variant-075", 12, "海松青明亮薄云 · 仍超限"),
            ("variant-016", 15, "钴蓝柔和漫射 · 对照回归"))
    image = Image.new("RGB", (1400, 1495), "#101923")
    draw = ImageDraw.Draw(image)
    from review import presentation_font
    title, font, small = presentation_font(38, True), presentation_font(26), presentation_font(20)
    draw.text((24, 16), "门板峰值前后各一帧", fill="#edf5fc", font=title)
    draw.text((24, 70), "两档均为实际 Hypit 导出，仅放大原片车辆区域。", fill="#afc1d3", font=small)
    for section, (key, focus, label) in enumerate(rows):
        y = 112 + section * 455
        case = cases[key]
        readings = case["paint_regions"]["door"]
        before, after = (readings[arm]["maximum"] for arm in ("crf8", "crf1"))
        draw.text((24, y), f"{key}  {label}  ·  全片门板峰值 {before:.2f} → {after:.2f}",
                  fill="#a8e1a7", font=font)
        indexes = list(range(focus - 1, focus + 2))
        locations = tracks[:, indexes, :].reshape(-1, 4)
        box = (max(0, int(locations[:, 0].min()) - 12), max(0, int(locations[:, 1].min()) - 10),
               min(quality.WIDTH, int(locations[:, 2].max()) + 12), min(quality.HEIGHT, int(locations[:, 3].max()) + 10))
        for arm, directory in enumerate((FINAL / "delivery", WORK / case["arm"] / "delivery")):
            top = y + 55 + arm * 188
            draw.text((24, top+22), "CRF 8" if arm == 0 else "CRF 1", fill="#afc1d3", font=font)
            for column, index in enumerate(indexes):
                shot = frame(directory / "variants" / f"{key}.mp4", index).crop(box)
                factor = min(365 / shot.width, 169 / shot.height)
                width, height = round(shot.width * factor), round(shot.height * factor)
                left = 190 + column * 399
                image.paste(shot.resize((width, height), Image.Resampling.BICUBIC), (left, top))
                if arm == 0:
                    draw.text((left, top-24), f"{index/24:.3f} 秒", fill="#afc1d3", font=small)
    image.save(output, quality=91, subsampling=0)


def main():
    baseline, cases = audited_cases()
    controls = {key: case for key, case in cases.items() if key in CONTROLS}
    repaired = [key for key, case in cases.items() if key not in controls and case["crf1_pass"]]
    grouped = defaultdict(list)
    for key, case in cases.items():
        if key not in controls:
            grouped[case["paint"]].append(key)
    out = HERE / "evidence"
    out.mkdir(exist_ok=True)
    data = {"scope": "Same H3 latent/VAE picture and decoded master. Actual Hypit CRF8 published versus CRF1 re-export.",
            "baseline_strict_pass": baseline["automatic_pass_count"], "baseline_size": baseline["requested_variant_count"],
            "pilot_size": len(PILOT), "pilot_repaired": sum(key in repaired for key in PILOT),
            "failed_crf8_retested": 24, "already_crf1_still_failing_untouched": "variant-015",
            "repaired": sorted(repaired), "failed_crf8_remaining": sorted(set(cases) - set(controls) - set(repaired)),
            "regression_controls": {key: case["crf1_pass"] for key, case in controls.items()},
            "false_to_true_count_by_color": {color: [sum(key in repaired for key in keys), len(keys)]
                                             for color, keys in sorted(grouped.items())},
            "newly_failed_checks": {key: case["newly_failed_checks"] for key, case in cases.items()
                                   if case["newly_failed_checks"]},
            "median_crf1_to_crf8_file_size_ratio": round(median(case["crf1_bytes"] / case["crf8_bytes"]
                                                               for case in cases.values()), 4),
            "new_vae_or_text_to_video_jobs": 0, "published_batch_changed": False,
            "cases": dict(sorted(cases.items()))}
    delivery.native.save(out / "summary.json", data)
    chart(cases, out / "recorded-crop-comparison.jpg")
    continuity_panel(cases, out / "recorded-continuity.jpg")
    print(f"{len(repaired)}/24 eligible failing orders repaired; regression controls {data['regression_controls']}")


if __name__ == "__main__":
    main()
