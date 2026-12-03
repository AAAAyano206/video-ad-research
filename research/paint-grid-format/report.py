"""Audit the unchanged-pixel RGB intermediate trial and render actual frame comparisons."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import HERE, MIXED, WORK, baseline, delivery
import quality

FIELD = "p95_directional_rgb_second_difference"


def measurements(row, region):
    measured = row["motion_aligned_directional_color_diagnostic"][region]
    gate = row["experimental_motion_color_gate"][region]
    maximum = measured[f"{FIELD}_maximum_frame"]
    return {"p95": measured[f"{FIELD}_p95_across_frames"], "maximum": maximum[FIELD],
            "maximum_frame": maximum["frame"], "limit_p95": gate["approved_p95_across_frames"],
            "limit_maximum": gate["approved_maximum_frame_value"], "pass": gate["pass"]}


def same_picture_checks(before, trial, receipts):
    stable = ("frozen_reference_file_sha256", "automatic_limits", "minimum_sibling_distinction",
              "source_track_sha256", "paint_measurement_baseline", "orders_sha256")
    return (all(before[key] == trial[key] for key in stable) and all(trial["hypit_receipt_checks"].values())
            and trial["hypit_receipt_sha256"] == delivery.native.sha(receipts))


def trial_cases():
    original, before, ids = baseline()
    work = WORK / "trial"
    receipts = work / "delivery/delivery.json"
    trial = delivery.read(work / "quality-color-stress.json")
    if not same_picture_checks(before, trial, receipts) or set(trial["variants"]) != set(ids):
        raise ValueError("Input clips, strict thresholds or Hypit receipt changed before summary.")
    initial = {row["id"]: row for row in original["variants"]}
    hypit = delivery.read(receipts)
    cases = {}
    for new in hypit["variants"]:
        key = new["id"]
        old = initial[key]
        upstream = new["upstream_source"]["unchanged_pictures_format_control"]
        after = trial["variants"][key]
        if (upstream["source_before_repack_sha256"] != old["original_input_sha256"]
                or not upstream["decoded_pixels_byte_identical"] or upstream["frames"] != 144
                or new["delivery_crf"] != old["delivery_crf"] or new["decoded_pcm_sha256"] != old["decoded_pcm_sha256"]
                or not after["checks"]["hypit_receipt_matches_decoded_variant_and_vae_input"]):
            raise ValueError(f"The format trial changed another condition: {key}.")
        old_file = delivery.verified_output(MIXED / "delivery", old)
        new_file = delivery.verified_output(work / "delivery", new)
        old_q = before["variants"][key]
        regions = {region: {"reference": measurements(old_q, region), "rgb_control": measurements(after, region)}
                   for region in ("door", "hood")}
        for group in regions.values():
            if any(group["reference"][field] != group["rgb_control"][field] for field in ("limit_p95", "limit_maximum")):
                raise ValueError(f"Changed directional color limit: {key}.")
        cases[key] = {"paint": old["order"]["paint_zh"], "light": old["order"]["light_zh"], "hypit_crf": old["delivery_crf"],
                      "strict_pass_before": old_q["automatic_screen_pass"], "strict_pass_after": after["automatic_screen_pass"],
                      "primary_pass_after": after["automatic_screen_pass_with_legacy_color"],
                      "strict_failure_after": [name for name in after["checks"] if not after["checks"][name]],
                      "paint_regions": regions, "unchanged_frame_input": upstream,
                      "reference_file_sha256": old["file_sha256"], "candidate_file_sha256": new["file_sha256"],
                      "reference_bytes": old_file.stat().st_size, "candidate_bytes": new_file.stat().st_size,
                      "candidate_build_id": new["hypit_build_id"]}
    return cases, delivery.native.sha(receipts), delivery.native.sha(work / "quality-color-stress.json")


def frame(directory, key, index):
    path = directory / "variants" / f"{key}.mp4"
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{index})",
                                    "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"], timeout=15)
    return Image.open(BytesIO(data)).convert("RGB")


def image_comparison(cases, recovered, path):
    focus_ids = list(dict.fromkeys(("variant-002", *recovered[:2], "variant-075", "variant-015")))[:4]
    font_path = Path("/System/Library/Fonts/PingFang.ttc")
    if font_path.exists():
        title, title_small, text = (ImageFont.truetype(str(font_path), size) for size in (45, 28, 23))
    else:
        from review import presentation_font
        title, title_small, text = presentation_font(44, True), presentation_font(28), presentation_font(22)
    picture = Image.new("RGB", (1535, 136 + 272 * len(focus_ids)), "#101923")
    draw = ImageDraw.Draw(picture)
    draw.text((26, 17), "只换无损 RGB 中间格式，Hypit 档位相同", fill="#edf5fc", font=title)
    draw.text((26, 69), "输入解码后的 144 帧逐像素一致。左右为两条真实 Hypit 成片的同刻车辆区域。", fill="#afc1d3", font=text)
    for x, name in ((366, "原中间格式"), (755, "无损 RGB 中间格式"), (1144, "输出 RGB 像素差 ×8")):
        draw.text((x, 104), name, fill="#a8e1a7", font=title_small)
    protocol = quality.retake.read(quality.retake.PROTOCOL)
    tracks = np.stack([np.rint(value * quality.WIDTH / protocol["width"]).astype(int)
                       for value in quality.retake.frame_boxes(protocol).values()])
    for row, key in enumerate(focus_ids):
        top = 154 + row * 272
        c = cases[key]
        metrics = c["paint_regions"]["door"]
        i = metrics["reference"]["maximum_frame"]
        boxes = tracks[:, i]
        box = (max(0, int(boxes[:, 0].min())-16), max(0, int(boxes[:, 1].min())-12),
               min(quality.WIDTH, int(boxes[:, 2].max())+16), min(quality.HEIGHT, int(boxes[:, 3].max())+12))
        images = [frame(deliveries, key, i).crop(box) for deliveries in (MIXED / "delivery", WORK / "trial/delivery")]
        delta = np.abs(np.asarray(images[1], dtype=np.int16) - np.asarray(images[0], dtype=np.int16))
        difference = Image.fromarray(np.clip(8 * delta, 0, 255).astype(np.uint8))
        before, after = (metrics[arm]["maximum"] for arm in ("reference", "rgb_control"))
        status = "通过严格压测" if c["strict_pass_after"] else "仍需复核"
        lines = (key, f"{c['paint']} · {c['light']}", f"{i/24:.3f} 秒 · CRF {c['hypit_crf']}",
                 f"全片门板峰值 {before:.2f} → {after:.2f}", status)
        for line, label in enumerate(lines):
            draw.text((26, top + line * 35), label, fill="#edf5fc" if line in (0, 4) else "#afc1d3",
                      font=title_small if line == 0 else text)
        for x, image in zip((366, 755, 1144), (*images, difference), strict=True):
            scale = min(360 / image.width, 240 / image.height)
            size = round(image.width * scale), round(image.height * scale)
            picture.paste(image.resize(size, Image.Resampling.LANCZOS), (x, top))
    picture.save(path, quality=91, subsampling=0)


def main():
    cases, hypit, strict = trial_cases()
    recovered = [key for key, case in cases.items() if case["strict_pass_after"] and case["primary_pass_after"]]
    output = HERE / "evidence"
    output.mkdir(exist_ok=True)
    result = {"scope": "Lossless RGB intermediate sensitivity only. The Hypit profile and input decoded RGB remained identical.",
              "tested_prior_failures": len(cases), "whole_input_rgb_frames_exact": 144 * len(cases),
              "strict_and_primary_recovered": recovered,
              "strict_passed_but_primary_failed": [key for key, case in cases.items()
                                                   if case["strict_pass_after"] and not case["primary_pass_after"]],
              "primary_regression_in_unchosen_trials": [key for key, case in cases.items() if not case["primary_pass_after"]],
              "remaining_unresolved_in_subset": len(cases) - len(recovered), "changed_quality_thresholds": False,
              "tested_against_existing_80_of_100_batch": True, "new_vae_or_text_to_video_calls": 0,
              "trial_delivery_sha256": hypit, "trial_strict_report_sha256": strict, "cases": cases}
    delivery.native.save(output / "summary.json", result)
    image_comparison(cases, recovered, output / "same-frame-format-comparison.jpg")
    print(f"Recovered {len(recovered)}/{len(cases)} under both original screens: {', '.join(recovered)}")


if __name__ == "__main__":
    main()
