"""Inject known local paint failures and remeasure the frozen forest gates."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/three-paper-closure/faults"
FOREST = ROOT / "research/transfer-validation/paint"
sys.path.insert(0, str(FOREST))
from forest import digest, make_support, metrics, numeric_gate, read

PROTOCOL = HERE / "protocol.json"
RECEIPT = FOREST / "evidence/forest-receipt.json"
BAND_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
TRIM_FRAMES = 144


def command(*args, data=None):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *map(str, args)],
        input=data, capture_output=True, check=True, timeout=75,
    ).stdout


def audio(path):
    import hashlib
    return hashlib.sha256(command("-i", path, "-vn", "-ar", 48000, "-ac", 2, "-f", "s16le", "-")).hexdigest()


def diagnostic_file(path, frames, baseline):
    command("-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "384x256",
            "-r", 24, "-i", "-", "-i", baseline, "-map", "0:v", "-map", "1:a:0", "-c:a", "copy",
            "-c:v", "libx264rgb", "-threads", 1, "-preset", "fast", "-crf", 0, path, data=frames.tobytes())
    actual = read(path)
    if not np.array_equal(actual, frames) or audio(path) != audio(baseline):
        raise RuntimeError("Diagnostic changed RGB or PCM during packaging")
    return actual


def boundary(paint, guard):
    return np.array([
        (cv2.dilate((p > 0).astype(np.uint8), BAND_KERNEL) != 0) & (p == 0) & (g < .65)
        for p, g in zip(paint, guard, strict=True)
    ])


def altered(name, result, source, paint, guard, band):
    output = result.copy()
    for i in range(TRIM_FRAMES):
        before = result[i].astype(np.float32)
        if name == "weak_target":
            change = -.58 * np.minimum(1, paint[i] / .42)[..., None] * (before - source[i])
        elif name == "flicker":
            if i not in range(40, 60, 2):
                continue
            change = (paint[i] >= .42)[..., None] * np.array([-8.1, .448, 9.9], np.float32)
        elif name == "guard_tint":
            if not 48 <= i <= 112:
                continue
            change = (guard[i] >= .65)[..., None] * np.array([12, 0, -8], np.float32)
        elif name == "narrow_spill":
            change = band[i][..., None] * np.array([-6, 1, 12], np.float32)
        else:
            raise ValueError(name)
        output[i] = (before + change).round().clip(0, 255).astype(np.uint8)
    return output


def band_statistics(source, frames, band):
    values = {}
    for i, region in enumerate(band):
        if np.count_nonzero(region) >= 90:
            a = source[i][region].astype(np.int16)
            values[str(i)] = round(float(np.abs(frames[i][region] - a).mean()), 5)
    return values, float(np.percentile(list(values.values()), 95))


def main():
    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    spec = json.loads(PROTOCOL.read_text())
    record = json.loads(RECEIPT.read_text())
    source_path = ROOT / spec["master"]
    baseline = ROOT / spec["baseline"]
    assert digest(source_path) == record["actual_hypit_receipt"]["master"]["file_sha256"]
    assert digest(baseline) == record["actual_hypit_receipt"]["variants"][-1]["file_sha256"]
    assert audio(source_path) == audio(baseline)
    source, result = read(source_path), read(baseline)
    palette = record["frozen_attempt"]["preflight"]["archive_full_replay_palette_blue_minus_red_rgb"]
    # The official routine uses only the median blue-minus-red scalar from its
    # second argument. Rebuild exactly this input from the public receipt.
    carrier = np.broadcast_to(np.asarray([0, 0, int(palette)], dtype=np.uint8), source.shape)
    guide, paint, guard, computed, _ = make_support(source, carrier)
    assert computed == palette
    band = boundary(paint, guard)
    rows = {}
    for name in spec["conditions"]:
        if name == "baseline":
            observed, media = result, baseline
        else:
            media = WORK / f"{name}.mp4"
            observed = diagnostic_file(media, altered(name, result, source, paint, guard, band), baseline)
        vals = metrics(source, observed, guide, paint, guard)
        gates = numeric_gate(vals)
        per_frame, p95 = band_statistics(source, observed, band)
        rows[name] = {
            "media_sha256": digest(media), "decoded_pcm_sha256": audio(media),
            "frozen_technical_gates": gates, "frozen_metrics": vals,
            "boundary_frame_count": len(per_frame), "boundary_mae_by_frame": per_frame,
            "boundary_mae_p95_8bit": round(p95, 5), "boundary_gate_at_3_levels": p95 <= 3,
        }
        print(name, sum(gates.values()), "/", len(gates), f"boundary P95={p95:.3f}", flush=True)
    summary = {
        "protocol_sha256": digest(PROTOCOL), "source_sha256": digest(source_path),
        "guide_blue_minus_red_from_public_receipt": palette, "new_h3_or_vae_calls": 0,
        "new_hypit_calls": 0, "conditions": rows,
    }
    (HERE / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
