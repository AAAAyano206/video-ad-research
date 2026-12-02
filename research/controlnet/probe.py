"""Exercise the pinned Gitee ControlNet bridge on narrow Diffusers modules on CPU."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import diffusers
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import save_file
import torch
from torch import nn

COMMIT = "f5ca67ffa757473022b3e24ed40a5a4d24fce3cb"
RELATIVE_EXPERIMENT = Path("experiments/h3-image-controlnet")
SEED = 82419


def upstream_code(upstream: Path, name: str, destination: Path):
    reference = f"{COMMIT}:{RELATIVE_EXPERIMENT / (name + '.py')}"
    source = subprocess.check_output(["git", "-C", str(upstream), "show", reference])
    path = destination / (name + ".py")
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_model():
    return diffusers.MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=2, attention_head_dim=12, hidden_size=24,
        num_layers=50, num_refiner_layers=1, ffn_dim=48, text_dim=16,
        freq_dim=24, time_embed_hidden_dim=32, time_embed_dim=24,
        rope_freq_dim=1, num_pdd_heads=1,
    )


def make_vae():
    model = diffusers.AutoencoderKLMiniMaxH3Image(
        block_out_channels=(8, 8, 8, 8), layers_per_block=1,
        spatial_downsample_factors=(2, 2, 2, 2), temporal_downsample_factors=(1, 1, 1, 1),
        norm_num_groups=4, decoder_num_layers=1, decoder_num_attention_heads=2,
        decoder_attention_head_dim=24, decoder_num_register_tokens=0,
    )
    return model.eval().requires_grad_(False)


def save_adapter_fixture(path, model, block_count):
    """Make a tiny safetensors test fixture with exactly the bridge's input keys."""
    generator = torch.Generator().manual_seed(SEED + 1)
    width = model.config.hidden_size
    fixture = {
        "control_proj_in.weight": torch.randn(width, 196, generator=generator) * 0.07,
        "control_proj_in.bias": torch.zeros(width),
    }
    for index in range(block_count):
        keys = f"control_blocks.{index}."
        for name, tensor in model.transformer_blocks[0].state_dict().items():
            fixture[keys + name] = tensor.detach().clone()
        fixture[keys + "after_proj.weight"] = torch.randn(width, width, generator=generator) * 0.035
        fixture[keys + "after_proj.bias"] = torch.zeros(width)
        if index == 0:
            fixture[keys + "before_proj.weight"] = torch.eye(width)
            fixture[keys + "before_proj.bias"] = torch.zeros(width)
    save_file(fixture, path)
    return len(fixture)


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def weights_digest(params):
    return hashlib.sha256("".join(digest(tensor) for tensor in params).encode()).hexdigest()


def mean_change(a, b):
    return float((a - b).abs().mean().detach())


def optimizer_step(model, arguments, rows, target, full_control):
    """Take one controlled optimization step, with the main model frozen."""
    model.requires_grad_(False)
    names = ("control_proj_in", "control_blocks", "control_before_proj", "control_after_projs")
    train_names = names if full_control else ("control_after_projs",)
    before = {name: weights_digest(getattr(model, name).parameters()) for name in names}
    main = [parameter for name, parameter in model.named_parameters() if not name.startswith("control_")]
    main_before = weights_digest(main)
    total_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    assert total_trainable == 0
    for name in train_names:
        getattr(model, name).requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0.0)

    def loss():
        prediction = model(**arguments, control_rows=rows, control_context_scale=0.7).sample
        return nn.functional.mse_loss(prediction, target)

    before_loss = loss()
    before_loss.backward()
    main_grad_count = sum(parameter.grad is not None for parameter in main)
    optimizer.step()
    with torch.no_grad():
        after_loss = float(loss())
    changes = [name for name in names if before[name] != weights_digest(getattr(model, name).parameters())]
    same_main = main_before == weights_digest(main)
    assert same_main and main_grad_count == 0
    assert set(changes) == set(train_names), changes
    return {
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "updated_control_modules": changes,
        "frozen_main_weights_identical": same_main,
        "main_gradient_tensor_count": main_grad_count,
        "synthetic_target_one_step_loss_before": float(before_loss.detach()),
        "synthetic_target_one_step_loss_after": after_loss,
    }


def draw_probe(output, rgb, second, same, conditioned, swapped):
    tiles = [(rgb, "A | pose pixels"), (second, "B | alternate pose"),
             (same, "Scale 0 | identical"), (conditioned, "Scale 1 | A minus base"),
             (swapped, "Scale 1 | A minus B")]
    canvas = Image.new("RGB", (1136, 313), "#f2f6f6")
    draw = ImageDraw.Draw(canvas)
    text = ImageFont.load_default(size=17)
    title = ImageFont.load_default(size=21)
    draw.text((16, 10), "CPU ControlNet bridge / random-weight tensor test", fill="#174048", font=title)
    heat_values = [np.array(a) for a in (same, conditioned, swapped)]
    scale = max(float(np.max(x)) for x in heat_values)
    a, b = rgb.getbbox(), second.getbbox()
    bounds = (min(a[0], b[0]) - 10, min(a[1], b[1]) - 10,
              max(a[2], b[2]) + 10, max(a[3], b[3]) + 10)
    for i, (value, label) in enumerate(tiles):
        if i < 2:
            tile = ImageOps.pad(value.crop(bounds), (208, 208), Image.Resampling.NEAREST, color="black")
        else:
            signal = np.clip(np.array(value) / scale, 0, 1)
            colors = np.array([40, 70, 82]) + signal[..., None] * np.array([201, 128, 58])
            tile = Image.fromarray(colors.astype(np.uint8)).resize((208, 208), Image.Resampling.NEAREST)
        x = 16 + 223 * i
        canvas.paste(tile, (x, 42))
        draw.text((x, 258), label, fill="#174048", font=text)
    draw.text((16, 286), "Pose previews cropped. Heatmaps compare 96 output channels per token on a shared scale. No decoded pixels.",
              fill="#355660", font=text)
    canvas.save(output / "bridge-comparison.png", optimize=True)


def run(upstream, output, pose_a, pose_b):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = 128
    latent_size = fit // 16
    with Image.open(pose_a) as first_source, Image.open(pose_b) as second_source:
        img = first_source.convert("RGB").resize((fit, fit))
        second = second_source.convert("RGB").resize((fit, fit))

    with tempfile.TemporaryDirectory(prefix="h3-bridge-fixture-") as scratch:
        scratch = Path(scratch)
        bridge = upstream_code(upstream, "controlnet_bridge", scratch)
        model = make_model().eval()
        vae = make_vae()
        patch_count = (latent_size // 2) ** 2
        grid = torch.tensor([(0, row, col) for row in range(latent_size // 2)
                             for col in range(latent_size // 2)], dtype=torch.long)
        args = {
            "hidden_states": torch.randn(1, patch_count, 96),
            "encoder_hidden_states": torch.empty(1, 0, model.config.text_dim),
            "timestep": torch.tensor([0.5]),
            "timestep_indices": torch.zeros(patch_count, dtype=torch.long),
            "token_tags": torch.zeros(patch_count, dtype=torch.long),
            "position_ids": grid,
            "image_indices": torch.arange(patch_count),
            "text_indices": torch.empty(0, dtype=torch.long),
            "pdd_step_index": 0,
        }
        with torch.no_grad():
            base = model(**args).sample
        fixture = scratch / "adapter-fixture.safetensors"
        fixture_tensor_count = save_adapter_fixture(fixture, model, len(bridge.CONTROL_BLOCKS_PLACES))
        bridge.attach_control_branch(model, str(fixture))
        bridge.separate_control_projections(model)
        bridge.wrap_forward_with_control(model)

        pipe = SimpleNamespace(vae=vae, transformer=model, _execution_device="cpu",
                               vae_spatial_compression_ratio=16)
        rows = [bridge.build_control_rows(pipe, np.array(im), latent_size, latent_size) for im in (img, second)]
        assert all(list(row.shape) == [1, patch_count, 196] for row in rows)
        assert all(torch.count_nonzero(row[..., 96:]) == 0 for row in rows)
        count = 0

        def count_block(_module, _args, _output):
            nonlocal count
            count += 1

        forwards = {}

        def evaluate(name, rows=None, scale=1.0):
            start = count
            result = model(**args, control_rows=rows, control_context_scale=scale).sample
            forwards[name] = count - start
            return result

        handles = [block.register_forward_hook(count_block) for block in model.control_blocks]
        with torch.no_grad():
            bypass = evaluate("no_control_rows")
            cases = [evaluate(f"pose_a_scale_{scale}", rows[0], scale) for scale in (0.0, 0.5, 1.0)]
            swapped = evaluate("pose_b_scale_1.0", rows[1])
        for handle in handles:
            handle.remove()
        assert forwards["no_control_rows"] == 0
        assert all(n == len(bridge.CONTROL_BLOCKS_PLACES) for name, n in forwards.items() if name != "no_control_rows")
        assert torch.equal(base, bypass) and torch.equal(base, cases[0])
        assert mean_change(rows[0], rows[1]) > 0
        assert 0 < mean_change(cases[1], base) < mean_change(cases[2], base)
        assert mean_change(cases[2], swapped) > 0
        try:
            model(**args, control_rows=rows[0][:, :-1], control_context_scale=1.0)
        except ValueError as exc:
            assert f"has {patch_count} image rows" in str(exc), str(exc)
            shape_rejected = True
        else:
            raise AssertionError("Bridge accepted malformed rows")

        # Re-attach the same starting fixture before each one-step comparison.
        target = base + 0.08 * torch.tanh(rows[0][..., :96])
        training = {}
        for name, full in (("output_projections_only", False), ("full_control_branch", True)):
            candidate = make_model().eval()
            main_state = {key: tensor for key, tensor in model.state_dict().items()
                          if not key.startswith("control_")}
            candidate.load_state_dict(main_state, strict=True)
            bridge.attach_control_branch(candidate, str(fixture))
            bridge.separate_control_projections(candidate)
            bridge.wrap_forward_with_control(candidate)
            training[name] = optimizer_step(candidate, args, rows[0], target, full)

        def heatmap(a, b):
            return (a - b).abs().mean(dim=-1).squeeze(0).detach().numpy().reshape(latent_size // 2, -1)

        draw_probe(output, img, second, heatmap(cases[0], base), heatmap(cases[2], base), heatmap(cases[2], swapped))
        result = {
            "gitee_commit": COMMIT,
            "scope": "Local CPU. Upstream bridge and the official Diffusers classes run with narrow randomly initialized Image architecture and an artificial adapter fixture. This is not a quality or video test.",
            "software": {"torch": torch.__version__, "diffusers": diffusers.__version__},
            "text_encoder_calls": 0,
            "generated_video_count": 0,
            "noise_seed": SEED,
            "nonempty_text_embedding_rows": args["encoder_hidden_states"].shape[1],
            "control_layers": bridge.CONTROL_BLOCKS_PLACES,
            "synthetic_checkpoint_tensor_count": fixture_tensor_count,
            "condition_source": [pose_a.name, pose_b.name],
            "input_condition_sha256": [hashlib.sha256(np.asarray(im).tobytes()).hexdigest() for im in (img, second)],
            "control_shape": list(rows[0].shape),
            "padded_100_channels_zero": True,
            "alternate_input_control_row_mean_absolute_change": mean_change(rows[0], rows[1]),
            "output_shape": list(base.shape),
            "no_control_branch_matches_base_exactly": torch.equal(base, bypass),
            "scale_zero_matches_base_exactly": torch.equal(base, cases[0]),
            "actual_control_block_forwards": forwards,
            "mean_abs_change_vs_base": {str(scale): mean_change(value, base)
                                        for scale, value in zip((0.0, 0.5, 1.0), cases, strict=True)},
            "scale_1_pose_a_vs_b_mean_abs_change": mean_change(cases[2], swapped),
            "incorrect_control_row_count_rejected": shape_rejected,
            "optimizer_scope_ablation": training,
        }
    (output / "bridge-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--pose-a", type=Path, required=True)
    parser.add_argument("--pose-b", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.upstream, args.output, args.pose_a, args.pose_b)


if __name__ == "__main__":
    main()
