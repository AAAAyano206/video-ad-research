"""Measure selective ControlNet routing with the pinned upstream bridge."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "controlnet"))
from probe import COMMIT, make_model, make_vae, save_adapter_fixture, upstream_code

IMAGE_SIZE = 128
LATENT_SIZE = IMAGE_SIZE // 16
ROWS = (LATENT_SIZE // 2) ** 2
BATCH_SIZE = 10
NOISE_SEED = 924702
EXPERIMENT_SEED = 924703
ROUTE_REQUIREMENTS = {
    "surface": None,
    "time": None,
    "environment_surface": None,
    "car_geometry": "white_a",
    "person_structure": "pose",
}


def digest_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def request_set(num, roles):
    """Build distinct requests, holding any structure edit whose condition is unavailable."""
    pairs = list(ROUTE_REQUIREMENTS.items())
    requests = []
    for i in range(num):
        category, condition = pairs[i % len(pairs)]
        if condition == "white_a" and (i // len(pairs)) % 2:
            condition = "white_b"
        requests.append({"id": f"route-{i + 1:04}", "category": category, "condition": condition,
                         "deferred": bool(condition and condition not in roles)})
    return requests


def fixed_geometry_orders(path, source_sha):
    manifest = json.loads(path.read_text())
    records = manifest["orders"]
    if manifest["master_sha256"] != source_sha or manifest["order_text_tokens"] != 0:
        raise ValueError("Paint/light orders must bind to the fresh master and contain no new text tokens.")
    if len(records) != 100 or len({row["id"] for row in records}) != 100:
        raise ValueError("Expected exactly 100 unique paint/light order IDs.")
    if any(len({row[field] for row in records}) != 1 for field in ("vehicle", "location", "identity")):
        raise ValueError("A requested structure change cannot use the fixed-geometry path.")
    colors = {row["paint_id"] for row in records}
    lights = {row["light_id"] for row in records}
    pairs = {(row["paint_id"], row["light_id"]) for row in records}
    if len(colors) != 10 or len(lights) != 10 or len(pairs) != 100:
        raise ValueError("Expected every combination of 10 paints and 10 lighting settings.")
    routed = [{"id": row["id"], "category": "paint_light_same_geometry",
               "condition": None, "deferred": False} for row in records]
    binding = {"file": path.name, "sha256": digest_file(path), "distinct_paints": len(colors),
               "distinct_lighting": len(lights), "vehicle": records[0]["vehicle"],
               "environment": records[0]["location"], "identity": records[0]["identity"],
               "structural_mask_sha256": manifest["structural_mask_sha256"]}
    return routed, binding


def write_figure(result, output):
    calibration = result["batches"]["100_paint_light"]
    stress = result["batches"]["800_mixed_pressure"]
    canvas = Image.new("RGB", (1160, 625), "#f5f8f8")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=31)
    normal = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=17)
    draw.text((44, 32), "ControlNet routing / actual block-row executions", font=title, fill="#173e4b")
    draw.text((44, 81), "Upstream H3-Image bridge on small CPU modules. Numbers count tensor work.", font=normal, fill="#35525c")
    neutral = "#718f9a"
    routed = "#11776d"
    scale_max = stress["eager_scale_zero"]["control_block_image_row_executions"]
    for data, y in ((calibration, 162), (stress, 361)):
        reference = data["eager_scale_zero"]["control_block_image_row_executions"]
        selective = data["selective_bypass"]["control_block_image_row_executions"]
        draw.text((44, y), f"{data['order_count']} planned / {data['executed_order_count']} run / "
                  f"{data['active_control_count']} use control / {data['deferred_order_count']} held",
                  font=normal, fill="#173e4b")
        for name, value, color, ypos in (
            ("Control for every request", reference, neutral, y + 44),
            ("Only execute for structure", selective, routed, y + 98),
        ):
            draw.text((44, ypos), name, font=small, fill="#35525c")
            end = round(340 + 620 * value / scale_max)
            if value:
                draw.rounded_rectangle((340, ypos - 3, end, ypos + 21), 6, fill=color)
            draw.text((end + 14, ypos), f"{value:,}", font=small, fill="#173e4b")
        error = data["output_equivalence"]["max_abs_error"]
        draw.text((44, y + 144), f"Same inputs and per-order strengths. Max output difference: {error:.2e}.",
                  font=small, fill="#35525c")
    draw.text((44, 582), "Shared scale. The 800-request CPU workload measures routing, not delivery throughput.",
              font=small, fill="#35525c")
    canvas.save(output, optimize=True)


def model_args(latents):
    grid = torch.tensor([(0, r, c) for r in range(LATENT_SIZE // 2) for c in range(LATENT_SIZE // 2)])
    return {
        "hidden_states": latents,
        "encoder_hidden_states": torch.empty(len(latents), 0, 16),
        "timestep": torch.tensor([0.5]),
        "timestep_indices": torch.zeros(ROWS, dtype=torch.long),
        "token_tags": torch.zeros(ROWS, dtype=torch.long),
        "position_ids": grid,
        "image_indices": torch.arange(ROWS),
        "text_indices": torch.empty(0, dtype=torch.long),
        "pdd_step_index": 0,
    }


def phase(model, args, rows, active, counters, *, selective):
    size = len(rows)
    outputs = torch.empty(size, ROWS, 96)
    indices = torch.arange(size)
    groups = [(indices, False)]
    if selective:
        groups = [(indices[~active], True), (indices[active], False)]
    start = time.perf_counter()
    for group, bypass in groups:
        for subset in group.split(BATCH_SIZE):
            if not len(subset):
                continue
            values = dict(args, hidden_states=args["hidden_states"].index_select(0, subset),
                          encoder_hidden_states=args["encoder_hidden_states"].index_select(0, subset))
            if not bypass:
                values["control_rows"] = rows.index_select(0, subset)
                strength = active.index_select(0, subset).float()
                values["control_context_scale"] = strength.view(-1, 1, 1)
            samples = model(**values).sample
            outputs.index_copy_(0, subset, samples)
    duration = time.perf_counter() - start
    return duration, outputs, dict(counters)


def measure(model, encoded, requested, repeat):
    request_count = len(requested)
    orders = [row for row in requested if not row["deferred"]]
    size = len(orders)
    active = torch.tensor([item["condition"] is not None for item in orders], dtype=torch.bool)
    conditions = [encoded[item["condition"] or "white_a"] for item in orders]
    rows = torch.cat(conditions)
    generator = torch.Generator().manual_seed(NOISE_SEED)
    args = model_args(torch.randn(size, ROWS, 96, generator=generator))
    counters = Counter()
    handles = []

    def hook_for(label):
        def hook(_module, positional, _value):
            batch, tokens, _hidden = positional[0].shape
            counters[label + "_block_calls"] += 1
            counters[label + "_block_image_row_executions"] += batch * tokens
        return hook

    for label, blocks in (("main", model.transformer_blocks), ("control", model.control_blocks)):
        callback = hook_for(label)
        handles.extend(block.register_forward_hook(callback) for block in blocks)
    runs = {"eager_scale_zero": [], "selective_bypass": []}
    outputs = {}
    latest_counts = {}
    try:
        for iteration in range(repeat + 1):
            switches = [False, True] if iteration % 2 == 0 else [True, False]
            for selective in switches:
                key = "selective_bypass" if selective else "eager_scale_zero"
                counters.clear()
                with torch.inference_mode():
                    duration, candidate, block_rows = phase(model, args, rows, active, counters, selective=selective)
                block_rows.setdefault("control_block_calls", 0)
                block_rows.setdefault("control_block_image_row_executions", 0)
                if iteration:
                    runs[key].append(round(duration, 6))
                outputs[key] = candidate
                latest_counts[key] = block_rows
    finally:
        for handle in handles:
            handle.remove()
    model_blocks = len(model.transformer_blocks)
    branch_blocks = len(model.control_blocks)
    for key, counts in latest_counts.items():
        assert counts["main_block_image_row_executions"] == size * ROWS * model_blocks, counts
        expected = int(active.sum()) if key == "selective_bypass" else size
        assert counts["control_block_image_row_executions"] == expected * ROWS * branch_blocks, counts

    baseline = outputs["eager_scale_zero"]
    routed = outputs["selective_bypass"]
    error = (baseline - routed).abs()
    assert torch.allclose(baseline, routed, atol=2e-6, rtol=2e-6)
    exact = torch.eq(baseline, routed).flatten(start_dim=1).all(dim=1)
    eager_work = latest_counts["eager_scale_zero"]["control_block_image_row_executions"]
    routed_work = latest_counts["selective_bypass"]["control_block_image_row_executions"]
    result = {
        "order_count": request_count,
        "executed_order_count": size,
        "category_counts": dict(Counter(item["category"] for item in requested)),
        "deferred_order_count": request_count - size,
        "deferred_categories": dict(Counter(item["category"] for item in requested if item["deferred"])),
        "active_control_count": int(active.sum()),
        "passthrough_count": int((~active).sum()),
        "cached_control_condition_count": len(encoded),
        "actual_control_image_rows_avoided": eager_work - routed_work,
        "control_block_row_reduction_fraction": 1 - routed_work / eager_work,
        "all_measured_block_row_reduction_fraction": ((eager_work - routed_work)
                                                       / (eager_work + size * ROWS * model_blocks)),
        "output_equivalence": {
            "max_abs_error": float(error.max()),
            "max_abs_error_bypass": float(error[~active].max()),
            "max_abs_error_active": float(error[active].max()) if active.any() else None,
            "bitwise_equal_orders": int(exact.sum()),
            "tolerance_equal_orders": size,
        },
    }
    for key in latest_counts:
        result[key] = {
            **latest_counts[key],
            "cpu_phase_median_seconds": round(statistics.median(runs[key]), 6),
            "cpu_phase_repeats_seconds": runs[key],
        }
    return result


def execute(upstream, inputs, output, repeat, source_path, source_receipt, order_path, structure_path):
    roles = list(inputs)
    assert len(roles) >= 2
    source_sha = digest_file(source_path)
    producer = json.loads(source_receipt.read_text())["outputs"]["master"]
    if source_sha != producer["video_sha256"]:
        raise ValueError("Source video differs from the ModelArts master in the input receipt.")
    pure_orders, order_binding = fixed_geometry_orders(order_path, source_sha)
    structure = json.loads(structure_path.read_text())
    if (structure["h3_master_sha256"] != source_sha
            or structure["mask_sha256"] != order_binding["structural_mask_sha256"]):
        raise ValueError("Structure evidence is not from the source and masks used by the 100 orders.")
    if "pose" in roles and structure["reliable_body_frames"] == 0:
        raise ValueError("The supplied pose cannot be used because the source geometry receipt has no reliable body frame.")
    mixed_orders = request_set(800, roles)
    torch.set_num_threads(1)
    torch.manual_seed(EXPERIMENT_SEED)
    torch.use_deterministic_algorithms(True)
    artifacts = {}
    with tempfile.TemporaryDirectory(prefix="fresh-control-bridge-") as scratch:
        scratch = Path(scratch)
        bridge = upstream_code(upstream, "controlnet_bridge", scratch)
        model = make_model().eval()
        fixture = scratch / "adapter-fixture.safetensors"
        save_adapter_fixture(fixture, model, len(bridge.CONTROL_BLOCKS_PLACES))
        bridge.attach_control_branch(model, str(fixture))
        bridge.separate_control_projections(model)
        bridge.wrap_forward_with_control(model)
        pipe = SimpleNamespace(vae=make_vae(), transformer=model, _execution_device="cpu",
                               vae_spatial_compression_ratio=16)
        cache = {}
        for role, path in inputs.items():
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            value = bridge.build_control_rows(pipe, rgb, LATENT_SIZE, LATENT_SIZE)
            assert list(value.shape) == [1, ROWS, 196] and torch.count_nonzero(value[..., 96:]) == 0
            cache[role] = value
            artifacts[role] = {"file": path.name, "sha256": digest_file(path),
                               "original_hwc_shape": list(rgb.shape)}
        ids = {item.numpy().tobytes() for item in cache.values()}
        assert len(ids) > 1, "Control assets must differ after upstream spatial encoding."
        result = {
            "scope": "Scheduling replay under the exact pinned Gitee control bridge and official small, randomly initialized H3-Image modules. No original video-model sampling and no trained control checkpoint was loaded.",
            "gitee_commit": COMMIT,
            "original_h3_source": {"file": source_path.name, "sha256": source_sha, "model": producer["model"],
                                   "receipt_sha256_verified": True},
            "fixed_geometry_order_binding": order_binding,
            "structure_binding": {
                "file": structure_path.name,
                "sha256": digest_file(structure_path),
                "matched_order_mask_digest": True,
                "learned_car_track_anchor_samples": structure["car_track_anchor_frames"],
                "car_frames_tracked": structure["car_frames_tracked"],
                "reliable_body_frames": structure["reliable_body_frames"],
                "reliable_face_frames": structure["reliable_face_frames"],
            },
            "decoded_control_asset_fixtures": artifacts,
            "order_policy": "Fresh 100 is the same geometry paint/lighting design, with 0 ControlNet requests. The designed 800 mixed stress holds unsupported person work, routes validated car proxies, and bypasses pure surface/time/environment changes. No demand or quality distribution was inferred.",
            "timing_scope": "CPU only, after control preparation, first iteration discarded. Batches alternated A/B and B/A.",
            "max_cpu_batch_size": BATCH_SIZE,
            "ad_model_text_token_count": 0,
            "ad_model_invocation_count": 0,
            "new_delivered_video_count": 0,
            "batches": {
                "100_paint_light": measure(model, cache, pure_orders, repeat),
                "800_mixed_pressure": measure(model, cache, mixed_orders, repeat),
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "route-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    write_figure(result, output / "route-comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--condition", action="append", required=True, help="ROLE=RGB image path")
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--structure-receipt", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("--repeat must be at least 1")
    roles = {}
    for value in options.condition:
        role, sep, path = value.partition("=")
        if not sep or not role or not path or role in roles:
            parser.error("--condition requires a distinct ROLE=RGB image path")
        roles[role] = Path(path)
    required = {"white_a", "white_b"}
    if not required <= roles.keys() or roles.keys() - (required | {"pose"}):
        parser.error("Supply white_a=PATH and white_b=PATH, with optional pose=PATH.")
    execute(options.upstream, roles, options.output, options.repeat, options.source_video,
            options.source_receipt, options.orders, options.structure_receipt)


if __name__ == "__main__":
    main()
