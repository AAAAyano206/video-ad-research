"""Read back the archived zero-paint bright grade; this script runs no model jobs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
ABLATION = ROOT / "research/paper/ablation/summary.json"
PRIVATE = ROOT / ".runtime/paper-review/ablation"
BASIS = ROOT / ".runtime/paint-grid/shared-v3"
GRID = ROOT / "research/paint-grid"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_render():
    sys.path.insert(0, str(GRID))
    spec = importlib.util.spec_from_file_location("review_paint_render", GRID / "render.py")
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    return render


def checked(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError(f"Archived fingerprint differs for {path}")
    return path


def measure(render, proof):
    basis_proof = json.loads(checked(BASIS / "basis.json", proof["basis_sha256"]).read_text())
    neutral_receipt = basis_proof["neutral_decode"]
    if neutral_receipt["input_sha256"] != basis_proof["encodes"]["neutral"]["output_sha256"]:
        raise ValueError("The neutral decode does not correspond to the archived neutral latent")
    light_receipt = proof["zero_paint_light_only"]["decode"]
    bright_path = checked(PRIVATE / "light-only/hero.mp4", light_receipt["output_sha256"])
    checked(PRIVATE / "light-only/input.latent", light_receipt["input_sha256"])
    neutral_path = checked(BASIS / "basis/neutral-decode/hero.mp4", neutral_receipt["output_sha256"])
    checked(render.MASTER, proof["original_source_sha256"])
    master, alpha, _, _, _, guard = render.setup_source()
    alpha_digest = hashlib.sha256(alpha.tobytes()).hexdigest()
    if alpha_digest != proof["paint_mask_sha256"]:
        raise ValueError("The computed paint mask differs from the original ablation mask")

    bright, neutral = render.high.read(bright_path), render.high.read(neutral_path)
    regions = {
        "paint_core": alpha >= .90,
        "paint_feather": (alpha > .10) & (alpha < .90),
        "protected_optics": (alpha == 0.) & (guard >= .75),
    }
    pixels = {key: [] for key in regions}
    frame_mae = {key: [] for key in regions}
    for frame, (source, light, normal, protection) in enumerate(zip(master, bright, neutral, guard, strict=True)):
        grade = render.grade(source, "bright", protection)
        residual = (light.astype(np.float32) - normal) - (grade - source)
        error = np.abs(residual).mean(axis=-1)
        for name, mask in regions.items():
            selected = error[mask[frame]]
            if selected.size:
                pixels[name].append(selected)
                frame_mae[name].append(float(selected.mean(dtype=np.float64)))

    measures = {}
    for name, arrays in pixels.items():
        values = np.concatenate(arrays)
        measures[name] = {
            "observed_frames": len(arrays),
            "pixel_frames": int(values.size),
            "rgb_mae": round(float(values.mean(dtype=np.float64)), 6),
            "pixel_mae_p95": round(float(np.percentile(values, 95)), 6),
            "frame_region_mae_p95": round(float(np.percentile(frame_mae[name], 95)), 6),
        }
    return {
        "reference": "bright-only (U=C=0) against neutral on one archived coastal master",
        "stage": "Equation (10), before flow stabilization, alpha multiplication, and clipping",
        "unit": "8-bit displayed RGB code values",
        "regions": {"paint_core": "alpha >= 0.90", "paint_feather": "0.10 < alpha < 0.90",
                    "protected_optics": "alpha == 0 and guard >= 0.75"},
        "measures": measures,
        "master_sha256": proof["original_source_sha256"],
        "paint_mask_sha256": alpha_digest,
        "bright_decode_sha256": light_receipt["output_sha256"],
        "neutral_decode_sha256": neutral_receipt["output_sha256"],
    }


def entrance_condition(proof):
    payload = json.loads((ROOT / ".runtime/fresh100/private-projection.json").read_text())
    if payload["slice_sha256"] != proof["shared_projection_fit"]["matrix_slice_sha256"]:
        raise ValueError("The archived entrance slice has a different fingerprint")
    weight = np.asarray(payload["tensors"][0], dtype=np.float64).reshape(24, 24)
    singular_values = np.linalg.svd(weight, compute_uv=False)
    return {
        "rank": int(np.linalg.matrix_rank(weight)),
        "smallest_singular_value": round(float(singular_values[-1]), 6),
        "largest_singular_value": round(float(singular_values[0]), 6),
        "condition_number_2": round(float(singular_values[0] / singular_values[-1]), 6),
        "slice_sha256": payload["slice_sha256"],
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    proof = json.loads(ABLATION.read_text())
    result = {
        "archived_ablation_sha256": digest(ABLATION),
        "light_only_residual": measure(load_render(), proof),
        "entrance_slice_condition": entrance_condition(proof),
        "new_model_jobs": 0,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
