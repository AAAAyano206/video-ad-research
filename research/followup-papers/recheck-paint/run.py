"""Run the registered first-pass paint transfer with the authorized original H3 VAE."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = ROOT / ".runtime/recheck/paint"
SOURCE = ROOT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
PROTOCOL = HERE / "protocol.json"
sys.path.insert(0, str(ROOT / "research/transfer-validation/paint"))
import forest

LUMA = forest.LUMA


def load(path):
    return json.loads(path.read_text())


def save(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def reference(source, alpha, chip, recipe):
    rgb = source.astype(np.float32)
    level = rgb @ LUMA
    color = np.array(chip, dtype=np.float32)
    chroma = color - float(color @ LUMA)
    strength = .55 + .45 * forest.smooth(level, 18, 90)
    residual = level[..., None] + strength[..., None] * chroma - rgb
    residual *= (alpha * recipe["guide_core_chroma_fraction"])[..., None]
    room = np.where(residual >= 0, 249. - rgb, rgb)
    safe = np.minimum(1., np.min(np.maximum(room, 0) / np.maximum(np.abs(residual), 1.e-6), axis=-1))
    return np.rint(np.clip(rgb + residual * safe[..., None], 0, 255)).astype(np.uint8)


def finish(source, guide, alpha, raw, recipe):
    base = source.astype(np.float32)
    shape = (source.shape[2], source.shape[1])
    delta = np.asarray([cv2.resize(frame, shape, interpolation=cv2.INTER_LINEAR) for frame in raw])
    decoded = np.rint(np.clip(base + delta * np.minimum(1., alpha * recipe["vae_delta_gain"])[..., None],
                             0, 255))
    gap = guide - decoded
    chroma = gap - (gap @ LUMA)[..., None]
    cap = np.minimum(1., recipe["finish_max_channel"] /
                     np.maximum(recipe["finish_chroma_fraction"] * np.max(np.abs(chroma), axis=-1), 1.e-6))
    correction = chroma * (recipe["finish_chroma_fraction"] * cap * alpha)[..., None]
    room = np.where(correction >= 0, 249. - decoded, decoded)
    safe = np.minimum(1., np.min(np.maximum(room, 0) / np.maximum(np.abs(correction), 1.e-6), axis=-1))
    final = np.rint(np.clip(decoded + safe[..., None] * correction, 0, 255)).astype(np.uint8)
    if not np.array_equal(base[alpha == 0], final[alpha == 0]):
        raise ValueError("Paint write left the registered support")
    return final


def read_metrics(master, result, guide, alpha, guard, config):
    gates = config["gates"]
    progress, residual, correlation, outside, protected = [], [], [], [], []
    for i, (a, b, g) in enumerate(zip(master, result, guide, strict=True)):
        a, b, g = (x.astype(np.float32) for x in (a, b, g))
        diff = b - a
        error = np.abs(diff).mean(axis=-1)
        known = g - a
        known -= (known @ LUMA)[..., None]
        colors = np.linalg.norm(known, axis=-1)
        mask = (alpha[i] >= .90) & (colors >= config["recipe"]["minimum_guide_shift"])
        if mask.sum() >= gates["minimum_paint_pixel_count_per_frame"]:
            vector = known[mask] / colors[mask, None]
            seen = (diff[mask] * vector).sum(axis=1)
            progress.append(float(np.median(seen / colors[mask])))
            residual.append((i, float(np.median(seen - colors[mask]))))
            aa, bb = a @ LUMA, b @ LUMA
            ah = (aa - cv2.GaussianBlur(aa, (0, 0), 1.25))[mask]
            bh = (bb - cv2.GaussianBlur(bb, (0, 0), 1.25))[mask]
            if min(ah.std(), bh.std()) > 1.e-5:
                correlation.append(float(np.corrcoef(ah, bh)[0, 1]))
        outside.append(float(error[alpha[i] == 0].mean()))
        if guard[i].any():
            protected.append(float(error[guard[i]].mean()))
    steps = [abs(y - x) for (i, x), (j, y) in zip(residual, residual[1:]) if j == i + 1]
    p = lambda data, q: round(float(np.percentile(data, q)), 6) if data else None
    metrics = {"measurable_frames": len(progress), "color_progress_p10": p(progress, 10),
               "color_progress_p50": p(progress, 50), "residual_step_p95": p(steps, 95),
               "residual_step_max": p(steps, 100), "luma_highpass_correlation_p50": p(correlation, 50),
               "outside_rgb_mae_by_frame_p95": p(outside, 95), "protected_rgb_mae_by_frame_p95": p(protected, 95)}
    threshold = lambda key, gate, lower: (metrics[key] is not None and
                    (metrics[key] >= gates[gate] if lower else metrics[key] <= gates[gate]))
    checks = {"coverage": len(progress) >= gates["minimum_measurable_candidate_frames"],
              "color_p10": threshold("color_progress_p10", "p10_color_progress_min", True),
              "color_p50": threshold("color_progress_p50", "p50_color_progress_min", True),
              "median_residual_step_p95": threshold("residual_step_p95", "flicker_diff_p95_max", False),
              "median_residual_step_max": threshold("residual_step_max", "flicker_diff_peak_max", False),
              "luma_texture": threshold("luma_highpass_correlation_p50", "texture_corr_p50_min", True),
              "protected_background": threshold("outside_rgb_mae_by_frame_p95", "background_rgb_p95_max", False),
              "protected_optical": threshold("protected_rgb_mae_by_frame_p95", "optical_rgb_p95_max", False)}
    return metrics, checks


def run_case(case, config, stage):
    recipe, media = config["recipe"], config["output"]
    forest.CPU_W, forest.CPU_H, forest.COUNT = (recipe[k] for k in
        ("crop_width", "crop_height", "vae_input_frames"))
    forest.UPPER, forest.CROP_H = 0, media["height"]
    work = STATE / case
    work.mkdir(parents=True, exist_ok=True)
    source_path = SOURCE / "source-only" / case / "source.mp4"
    mask_path = SOURCE / "masks" / case / "revised.npz"
    identity = config["masters"][case]
    forest.demand_hash(source_path, identity["video"])
    forest.demand_hash(mask_path, identity["mask"])
    source = forest.read(source_path)
    with np.load(mask_path, allow_pickle=False) as masks:
        if str(masks["source_sha256"]) != identity["video"]:
            raise ValueError("Frozen mask and mother did not match")
        guard = masks["protected"].astype(bool)
        paint = masks["paint"].astype(bool) & ~guard
    alpha = np.asarray([forest.smooth(cv2.distanceTransform(frame.astype(np.uint8), cv2.DIST_L2, 5),
                                     1, recipe["matte_feather_px"]) for frame in paint])
    guides = {order: reference(source, alpha, chip, recipe) for order, chip in config["orders"].items()}
    forest.OUT = work
    start = time.monotonic()
    for name, frames in {"source": source, **guides}.items():
        path = work / (name + "-input.mp4")
        if not path.exists():
            forest.cropped_input(path, frames)
    job_notes = {}
    def job(name, operation, input_path):
        forest.OUT = work
        wall = time.monotonic()
        video, info = forest.cpu_job(name, operation, input_path)
        if info["checkpoint_header_sha256"] != recipe["stock_matrix_header_sha256"]:
            raise ValueError("VAE checkpoint identity changed")
        note_path = work / name / "timing.json"
        if not note_path.exists():
            save(note_path, {"client_wall_s": round(time.monotonic() - wall, 3)})
        job_notes[name] = info | load(note_path)
        print(case, name, info["seconds"], "seconds", flush=True)
        return video
    neutral_code = job("source-encode", "encode", work / "source-input.mp4")
    if stage == "encode-base":
        return
    neutral = forest.from_cpu(job("source-decode", "decode", neutral_code)).astype(np.float32)
    images = []
    projection_notes = {}
    for order, guide in guides.items():
        code = job(order + "-encode", "encode", work / (order + "-input.mp4"))
        forest.OUT = work / order
        forest.OUT.mkdir(exist_ok=True)
        edit, projection_notes[order] = forest.fit_code(neutral_code, code, forest.cut(alpha, pad=True))
        decoded = forest.from_cpu(job(order + "-decode", "decode", edit)).astype(np.float32)
        images.append(finish(source, guide, alpha, decoded - neutral, recipe))
    location = work / "first-output"
    if (location / "delivery" / "delivery.json").is_file():
        ledger = load(location / "delivery" / "delivery.json")
        delivered = [location / "delivery" / x["file"] for x in [ledger["master"], *ledger["variants"]]]
        for path, item in zip(delivered, [ledger["master"], *ledger["variants"]], strict=True):
            forest.demand_hash(path, item["file_sha256"])
    else:
        delivered, ledger = forest.delivery(source_path, images, location, crf=media["crf"])
    carrier = forest.read(delivered[0])
    rows = {}
    for order, clip, delivery in zip(guides, delivered[1:], ledger["variants"], strict=True):
        metrics, checks = read_metrics(carrier, forest.read(clip), guides[order], alpha, guard, config)
        checks["same_pcm"] = delivery["decoded_pcm_sha256"] == ledger["master"]["decoded_pcm_sha256"]
        checks["unmodified_pixels_outside_matte"] = True
        rows[order] = {"measures": metrics, "checks": checks, "passes": sum(checks.values()),
                       "passed": all(checks.values()), "file": delivery["file"], "sha256": delivery["file_sha256"]}
    report = {"master": case, "source": identity, "orders": rows, "rank3": projection_notes,
              "model_jobs": job_notes, "hypit": ledger, "phase_wall_s": round(time.monotonic() - start, 3)}
    save(work / "result.json", report)
    print(case, json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode-base", "full"))
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    rules = load(PROTOCOL)
    cv2.setNumThreads(1)
    for name in args.cases or rules["masters"]:
        run_case(name, rules, args.stage)
