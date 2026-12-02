"""Read four original VAE tensors, fit a rank-one patch, and return equivalent inputs."""

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np


MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
SHAPE = (1, 24, 47, 16, 24)


def header(handle):
    size = struct.unpack("<Q", handle.read(8))[0]
    if not 0 < size < 20_000_000:
        raise ValueError("Unexpected safetensors header length")
    return size + 8, json.loads(handle.read(size))


def tensor(handle, base, spec):
    start, end = spec["data_offsets"]
    dtype = {"F16": "<f2", "F32": "<f4"}[spec["dtype"]]
    handle.seek(base + start)
    raw = handle.read(end - start)
    array = np.frombuffer(raw, dtype=dtype).reshape(spec["shape"])
    return array.astype(np.float64), raw


def load_archive(receipt, cache):
    input_sha = receipt["input_sha256"]
    if not re.fullmatch("[a-f0-9]{64}", input_sha):
        raise ValueError("Invalid archive identifier")
    path = cache / f"latent-ad-encode-{input_sha}" / "result.latent"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != receipt["output_sha256"]:
        raise ValueError("Archived latent hash mismatch")
    with path.open("rb") as handle:
        base, spec = header(handle)
        data, _ = tensor(handle, base, spec["latent_tensor"])
    if data.shape != SHAPE:
        raise ValueError(f"Wrong latent shape: {data.shape}")
    return np.moveaxis(data[0], 0, -1).reshape(-1, 24)


def rms(data):
    return float(np.sqrt(np.mean(np.square(data))))


def output_vector(x, w, bias):
    return x @ w.T + bias


def main(receipts):
    root = Path.home() / "work"
    path = root / "obs-kd-huabei3/ComfyUI/models/vae" / MODEL
    layer = ("post_quant_conv.weight", "post_quant_conv.bias", "latents_mean", "latents_std")

    def selected_tensors():
        with path.open("rb") as handle:
            base, index = header(handle)
            return [tensor(handle, base, index[name]) for name in layer]

    loaded = selected_tensors()
    weights_sha = hashlib.sha256(b"".join(raw for _, raw in loaded)).hexdigest()
    (original, _), (bias, _), (mean, _), (std, _) = loaded
    w = original.reshape(24, 24)
    cache = root / "lienyu" / "h3-vae-latent-ad"
    values = {name: load_archive(receipt, cache) * std + mean for name, receipt in receipts.items()}
    y, x = np.mgrid[:16, :24]
    distance = np.maximum(np.abs(x - 11.5) / 9.6, np.abs(y - 9.4) / 4.1)
    mask = np.tile(np.clip((1.35-distance) / .45, 0, 1)**3, 47).reshape(-1, 1)
    # Fit on the old silver/red coupe pair. The entire SUV clip stays out of fitting.
    base = values["train_base"]
    target = output_vector(values["train_red"], w, bias) - output_vector(base, w, bias)
    ample = mask[:, 0] >= .8
    protected = mask[:, 0] == 0
    gram = base[ample].T @ base[ample]
    ridge = np.trace(gram) / len(gram) * .05
    full = np.linalg.solve(gram + ridge * np.eye(24), base[ample].T @ target[ample]).T
    u, s, vh = np.linalg.svd(full, full_matrices=False)
    fit = s[0] * np.outer(u[:, 0], vh[0])
    limit = .28 * np.linalg.norm(w)
    fit *= min(1.0, limit / np.linalg.norm(fit))
    rng = np.random.default_rng(4628)
    random = np.outer(rng.standard_normal(24), rng.standard_normal(24))
    random *= np.linalg.norm(fit) / np.linalg.norm(random)

    holdout = values["holdout_base"]
    desired = output_vector(values["holdout_red"], w, bias)
    baseline = output_vector(holdout, w, bias)
    candidates = {}
    branch_metrics = {}
    for name, patch, gate in (
        ("original", np.zeros_like(w), mask),
        ("fitted_global", fit, np.ones_like(mask)),
        ("fitted_gated", fit, mask),
        ("random_gated", random, mask),
    ):
        modified_w = w.copy()
        modified_w += patch
        modified = output_vector(holdout, modified_w, bias)
        effective = baseline + gate * (modified - baseline)
        compensated = (np.linalg.solve(w, (effective - bias).T).T - mean) / std
        cast = compensated.astype("<f4")
        composed = output_vector(cast.astype(np.float64) * std + mean, w, bias)
        direction = (desired - baseline)[ample].ravel()
        shift = (effective - baseline)[ample].ravel()
        align = float(direction @ shift / (np.linalg.norm(direction) * np.linalg.norm(shift))) if np.linalg.norm(shift) else 0.0
        branch_metrics[name] = {
            "activation_target_rmse_vehicle": rms((effective - desired)[ample]),
            "activation_delta_rmse_outside_gate": rms((effective - baseline)[protected]),
            "activation_delta_rmse_vehicle": rms((effective - baseline)[ample]),
            "activation_delta_cosine_to_heldout_target": align,
            "f32_equivalent_input_max_abs_activation_error": float(np.max(np.abs(composed - effective))),
            "patch_frobenius": float(np.linalg.norm(patch)),
        }
        if name != "original":
            shaped = cast.reshape(47, 16, 24, 24).transpose(3, 0, 1, 2)[None]
            candidates[name] = base64.b64encode(np.ascontiguousarray(shaped).tobytes()).decode()

    recovered = output_vector(holdout, (w + fit) - fit, bias)
    restored_error = float(np.max(np.abs(recovered - baseline)))
    if restored_error > 1e-12:
        raise ValueError("Original projection did not recover")
    if any(branch["f32_equivalent_input_max_abs_activation_error"] > 1e-5 for branch in branch_metrics.values()):
        raise ValueError("Equivalent input differs at original projection")
    after_sha = hashlib.sha256(b"".join(raw for _, raw in selected_tensors())).hexdigest()
    if weights_sha != after_sha:
        raise ValueError("Shared weight slices changed")
    return {
        "tensors": candidates,
        "metrics": {
            "model": MODEL,
            "projection": "post_quant_conv",
            "production_slices_sha256_equal": True,
            "weight_slices_sha256": weights_sha,
            "dim": [24, 24],
            "projection_rank": int(np.linalg.matrix_rank(w)),
            "projection_condition_number": float(np.linalg.cond(w)),
            "fitted_delta_rank": int(np.linalg.matrix_rank(fit)),
            "random_delta_rank": int(np.linalg.matrix_rank(random)),
            "patch_relative_frobenius": float(np.linalg.norm(fit) / np.linalg.norm(w)),
            "restored_activation_max_abs_error": restored_error,
            "holdout_positions": len(holdout),
            "holdout_vehicle_region_positions": int(np.count_nonzero(ample)),
            "holdout_outside_region_positions": int(np.count_nonzero(protected)),
            "branches": branch_metrics,
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(json.load(sys.stdin))))
