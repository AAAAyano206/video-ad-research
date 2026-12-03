"""Audit delivered macro badge variations and draw source-bound evidence."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from guide_grid import ART, PALETTE, control
from run import delivery, digest, dump, high

KEYFRAMES = (16, 48, 72, 83, 108, 134)
GATE = {"ext_inside_change_min_rgb": 4., "minimum_guide_gap_improvement": .13,
        "minimum_improved_frame_fraction": .90, "chrome_p95_rgb_mae": 2.8,
        "hood_or_seam_p95_rgb_mae": 1.6, "minimum_source_specular_correlation": .87,
        "minimum_motif_score": .32}


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32)/255., cv2.COLOR_RGB2LAB)


def centered(field, sigma):
    return field - cv2.GaussianBlur(field, (0, 0), sigma)


def cosine(first, second):
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(first @ second) / max(denom, 1e-8)


def audit_drawing(edited, row, guides):
    color, motif = row["color"], row["motif"]
    color_distances = {key: [] for key in PALETTE}
    art_similarity = {key: [] for key in ART}
    for i in KEYFRAMES:
        roi, core, stroke = guides.relevant_regions(i, motif)
        if core.sum() < 60:
            raise ValueError(f"Badge frame {i} no longer has enough registered interior.")
        flat = lab(edited[i][roi])
        background = core & (stroke < .08)
        if background.sum() < 60:
            raise ValueError(f"Badge frame {i} has no exposed enamel to check.")
        base = lab(guides.local(i, color, None))
        current = centered(flat[..., 0] - base[..., 0], 3.3)
        for key in PALETTE:
            target = lab(guides.local(i, key, None))
            error = (flat[background] - target[background]) * np.float32((.61, 1., 1.))
            color_distances[key].append(float(np.median(np.linalg.norm(error, axis=-1))))
        for key in ART:
            region = guides.transforms[key][i]
            wanted = centered(region, 3.3)
            art_similarity[key].append(cosine(current[core], wanted[core]))
    colors = {key: round(float(np.median(value)), 4) for key, value in color_distances.items()}
    motifs = {key: round(float(np.median(value)), 4) for key, value in art_similarity.items()}
    nearest = min(colors, key=colors.get)
    strongest = max(motifs, key=motifs.get)
    return {"expected_color": color, "nearest_color": nearest, "color_distance_lab": colors,
            "expected_motif": motif, "nearest_motif": strongest, "motif_registration_correlation": motifs}


def quality(original, edited, row, guides):
    measured = {key: [] for key in ("chrome", "hood", "seam")}
    gap_before, gap_after, contrast, original_glint, final_glint = [], [], [], [], []
    color, motif = row["color"], row["motif"]
    for i, (source, variant) in enumerate(zip(original, edited, strict=True)):
        diff = np.abs(variant.astype(np.int16) - source).mean(axis=-1).astype(np.float32)
        roi, _nonshiny, _stroke = guides.relevant_regions(i, motif)
        core = guides.matte[i][roi] > .67
        target = guides.local(i, color, motif).astype(np.int16)
        near = source[roi][core].astype(np.int16)
        achieved = variant[roi][core].astype(np.int16)
        desired = target[core]
        gap_before.append(float(np.abs(near - desired).mean()))
        gap_after.append(float(np.abs(achieved - desired).mean()))
        contrast.append(float(diff[roi][core].mean()))
        original_glint.append(float(np.percentile(near @ (.2126, .7152, .0722), 93)))
        final_glint.append(float(np.percentile(achieved @ (.2126, .7152, .0722), 93)))
        for key, values in measured.items():
            mask = guides.guards[key][i]
            values.append(float(cv2.mean(diff, mask=mask.view(np.uint8))[0]))
    improvement = 1. - float(np.median(gap_after))/max(1e-8, float(np.median(gap_before)))
    estimated = audit_drawing(edited, row, guides)
    actual = {"source_to_guide_mae_median": float(np.median(gap_before)),
              "result_to_guide_mae_median": float(np.median(gap_after)),
              "guide_gap_improvement_fraction": improvement,
              "guide_improved_frames": int(np.count_nonzero(np.asarray(gap_after) < np.asarray(gap_before))),
              "interior_change_median_rgb_mae": float(np.median(contrast)),
              "source_glint_luma_temporal_correlation": float(np.corrcoef(original_glint, final_glint)[0, 1]),
              "protected_p95_rgb_mae": {key: float(np.percentile(value, 95)) for key, value in measured.items()}}
    protect = actual["protected_p95_rgb_mae"]
    gates = {"all_144_visible_frames": len(contrast) == control.FRAMES,
             "visible_change_inside": actual["interior_change_median_rgb_mae"] >= GATE["ext_inside_change_min_rgb"],
             "guide_gap_improvement": improvement >= GATE["minimum_guide_gap_improvement"],
             "improvement_across_time": actual["guide_improved_frames"] >= control.FRAMES * GATE["minimum_improved_frame_fraction"],
             "requested_enamel_tone": estimated["nearest_color"] == color,
             "requested_tracked_silver_geometry": (estimated["nearest_motif"] == motif
                                                   and estimated["motif_registration_correlation"][motif] >= GATE["minimum_motif_score"]),
             "preserve_chrome_hood_and_seam": (protect["chrome"] <= GATE["chrome_p95_rgb_mae"]
                                              and max(protect["hood"], protect["seam"]) <= GATE["hood_or_seam_p95_rgb_mae"]),
             "source_highlight_timing": actual["source_glint_luma_temporal_correlation"] >= GATE["minimum_source_specular_correlation"]}
    return {"gates": gates, "observed": actual, "drawing": estimated}


def export_group(work, label, variants, mother, audio, guides):
    build = work / "hypit"
    ffmpeg, ffprobe = (shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg and ffprobe are required for the original Hypit pipeline.")
    inputs = {key: path for key, path, _ in variants}
    expected = {key: record["candidate_sha256"] for key, _, record in variants}
    result = delivery.group_build(build, label, inputs, expected, ffmpeg, ffprobe, 3, 1, audio, mother["master_frame_hashes"])
    records = {key: record for key, _, record in variants}
    published = work / "delivery"
    (published / "variants").mkdir(parents=True, exist_ok=True)
    source_master = delivery.verified_output(build / mother["run"], mother["outputs"][0])
    master_path = published / "master.mp4"
    if not master_path.is_file():
        shutil.copyfile(source_master, master_path)
    delivery.require_hash(master_path, mother["outputs"][0]["file_sha256"])
    original = high.read(master_path)
    started = time.monotonic()

    def audit(row):
        key = row["id"]
        source = delivery.verified_output(build / result["run"], row)
        filename = f"variants/{key}.mp4"
        output = published / filename
        if not output.exists():
            shutil.copyfile(source, output)
        delivery.require_hash(output, row["file_sha256"])
        if row["decoded_pcm_sha256"] != mother["outputs"][0]["decoded_pcm_sha256"]:
            raise RuntimeError(f"{key}: Hypit output does not contain the original audio samples.")
        edited = high.read(output)
        audit_result = quality(original, edited, records[key], guides)
        audit_result["gates"]["exact_pcm_and_clock"] = (
            row["decoded_frames"] == 144 and row["changed_frames_vs_master"] == 144)
        result_row = records[key] | {"quality": audit_result, "hypit": row | {"file": filename}}
        dump(published / "variants" / f"{key}.json", result_row)
        return result_row

    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(audit, result["outputs"]))
    return out, result["build"] | {"frame_qa_wall_s": round(time.monotonic() - started, 3)}


def crop_photo(path, index, guide, variants):
    width, height = 200, 173
    rows = (len(variants)+4)//5
    if not rows:
        raise ValueError("There are no delivered badge picture examples.")
    canvas = Image.new("RGB", (1030, 237 + rows*height), "#edf3f6")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(control.FONT, 24)
    small = ImageFont.truetype(control.FONT, 14)
    draw.text((15, 12), f"车标整段替换 · {index/24:.2f} 秒 · 限定母版盾牌", font=font, fill="#143246")
    draw.text((15, 196), "原 H3 母版和青色材质供体在上方。下方均来自各条 Hypit 交付视频。", font=small, fill="#143246")
    x0, y0, x1, y1 = guide.boxes[index]
    crop = tuple(map(int, (x0-7, y0-7, x1+7, y1+7)))
    folder = path.parent / "delivery"
    mother = Image.fromarray(high.read(folder / "master.mp4")[index])
    full = mother.copy()
    full.thumbnail((228, 143))
    canvas.paste(full, (15, 48))
    patch = mother.crop(crop)
    patch.thumbnail((177, 143))
    canvas.paste(patch, (250, 48))
    h3 = Image.fromarray(guide.donor).crop((147, 83, 236, 165))
    h3.thumbnail((146, 143))
    canvas.paste(h3, (435, 48))
    draw.text((550, 70), "图案为原创银纹，母版反光沿时间轴保留。", font=small, fill="#143246")
    draw.text((550, 98), "局部裁切用于观察镀铬边与珐琅纹理。", font=small, fill="#143246")
    for i, row in enumerate(variants):
        x = 15 + i % 5 * width
        y = 233 + i // 5 * height
        decoded = high.read(folder / row["hypit"]["file"])[index]
        img = Image.fromarray(decoded).crop(crop)
        img.thumbnail((184, 143))
        canvas.paste(img, (x, y))
        status = "技术通过" if all(row["quality"]["gates"].values()) else "待查"
        draw.text((x, y+144), f"{row['id'][-3:]} {row['color_label']} · {row['motif_label']} · {status}",
                  font=small, fill="#143246")
    canvas.save(path, quality=94, subsampling=0)


def full_contact_sheet(work, rows, guides):
    frame = 134
    corner = guides.boxes[frame]
    x0, y0, x1, y1 = [int(value) for value in corner]
    full_width, full_height = control.WIDTH, control.HEIGHT
    tile_width, tile_height = 146, 133
    canvas = Image.new("RGB", (tile_width * 10 + 24, tile_height * 10 + 95), "#eaf0f4")
    draw = ImageDraw.Draw(canvas)
    large = ImageFont.truetype(control.FONT, 24)
    small = ImageFont.truetype(control.FONT, 13)
    draw.text((13, 12), "100 条 Hypit 车标变体 · 第 134 帧（5.58 秒）", font=large, fill="#143246")
    draw.text((13, 49), "同一盾牌外框，每行一种珐琅色，每列一种银纹。图下按技术门标记。", font=small, fill="#143246")

    def extract(row):
        source = work / "delivery" / row["hypit"]["file"]
        result = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(source), "-vf", f"select=eq(n\\,{frame})",
             "-frames:v", "1", "-an", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            timeout=18)
        image = Image.frombytes("RGB", (full_width, full_height), result)
        view = image.crop((x0-4, y0-4, x1+4, y1+4))
        view.thumbnail((138, 106), Image.Resampling.LANCZOS)
        return view

    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, (row, image) in enumerate(zip(rows, pool.map(extract, rows), strict=True)):
            r, c = divmod(index, 10)
            x, y = 12 + c*tile_width, 80 + r*tile_height
            canvas.paste(image, (x, y))
            passed = all(row["quality"]["gates"].values())
            label = f"{row['id'][-3:]} {row['color_label']} · {row['motif_label']}"
            draw.text((x, y+108), label, font=small, fill="#164539" if passed else "#ad4226")
            draw.ellipse((x+128, y+110, x+135, y+117), fill="#257557" if passed else "#ca592c")
    canvas.save(work / "100-delivered-badge-frames.jpg", quality=93, subsampling=0)


def final_timing(work, rows, profiles, wall):
    receipt = json.loads((work / "basis.json").read_text())
    encodes = [row["seconds"] for row in receipt["encodes"].values()]
    decodes = [row["native_h3_vae_decode"]["seconds"] for row in rows]
    return {"this_run_wall_s": wall, "basis_encode_count_including_reuse": len(encodes),
            "basis_h3_vae_encode_stage_total_s": round(sum(encodes), 3),
            "basis_h3_vae_encode_stage_median_s": float(np.median(encodes)),
            "paired_neutral_h3_vae_decode_stage_s": receipt["neutral_decode"]["seconds"],
            "variant_h3_vae_decode_stage_count_including_reuse": len(decodes),
            "variant_h3_vae_decode_stage_median_s": float(np.median(decodes)),
            "variant_h3_vae_decode_stage_total_s": round(sum(decodes), 3),
            "variant_hypit_build_wall_total_s": round(sum(row["build_wall_s"] for row in profiles), 3),
            "variant_frame_quality_wall_total_s": round(sum(row["frame_qa_wall_s"] for row in profiles), 3),
            "variant_text_to_video_calls": 0, "variant_full_h3_denoising_steps": 0,
            "no_invoice_or_token_telemetry": True}


def finalize(work, rows, profiles, mother, guides, wall, pilot):
    pictures = {row["hypit"]["decoded_rgb_frames_sha256"] for row in rows}
    latents = {row["edited_latent_sha256"] for row in rows}
    if len(pictures) != len(rows) or len(latents) != len(rows):
        raise ValueError("The delivered badge orders did not each have unique decoded pictures and latent inputs.")
    qualified = [row for row in rows if all(row["quality"]["gates"].values())]
    output = work / "delivery"
    manifest = {"scope": "same tracked H3 shield, bespoke enamel palette and ten original interior silver motifs",
                "master": mother["outputs"][0], "video": delivery.TIMELINE, "audio": mother["audio"],
                "source": guides.lineage, "reference_basis_sha256": digest(work / "basis.json"),
                "orders_sha256": digest(work / "recipe.json"), "variant_count": len(rows),
                "unique_final_decoded_picture_sha256": len(pictures), "unique_edited_latent_sha256": len(latents),
                "automatic_technical_qualified": len(qualified), "full_human_content_review_complete": False,
                "gates": GATE,
                "failures_by_gate": {key: sum(not row["quality"]["gates"][key] for row in rows)
                                     for key in rows[0]["quality"]["gates"]},
                "timing": final_timing(work, rows, profiles, wall),
                "hypit_builds": [mother["build"], *profiles],
                "hypit_local_operations": sum(row["local_operations"] for row in [mother["build"], *profiles]),
                "hypit_external_provider_requests": 0, "resident_h3_process_ids_unchanged": True,
                "variants": rows}
    name = "pilot-manifest.json" if pilot else "manifest.json"
    dump(output / name, manifest)
    visible = rows if pilot else [row for row in rows if int(row["id"][-3:]) in (1,14,25,39,43,58,67,76,82,100)]
    crop_photo(work / ("pilot-558.jpg" if pilot else "batch-558.jpg"), 134, guides, visible)
    crop_photo(work / ("pilot-346.jpg" if pilot else "batch-346.jpg"), 83, guides, visible)
    if not pilot:
        full_contact_sheet(work, rows, guides)
    print(f"Badge batch: {len(rows)} actual videos, {len(qualified)} passed all automatic screens", flush=True)
