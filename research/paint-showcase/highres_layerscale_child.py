"""Decode one private original-H3 VAE state in a fresh, single-card process."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run():
    job = Path(sys.argv[1]).resolve()
    spec = json.loads((job / 'spec.json').read_bytes())
    root = Path(spec['comfy'])
    source = job / 'input.latent'
    if digest(source.read_bytes()) != spec['source_sha256']:
        raise ValueError('Research input differs from its bound latent')
    sys.path.insert(0, str(root))
    import torch
    import torch_npu  # Registers the installed NPU backend for this process.

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise RuntimeError('The research process must see exactly one NPU')
    torch.npu.set_device('npu:0')
    probe = torch.ones(4 * 1024 * 1024, dtype=torch.float32, device='npu:0')
    torch.npu.synchronize()
    # No checkpoint is loaded until the parent independently validates where
    # this newly created hardware context actually appeared in npu-smi.
    ready = job / 'device-ready.json'
    ready.write_text(json.dumps({'device_count': torch.npu.device_count(), 'device': str(probe.device),
                                 'torch': torch.__version__, 'torch_npu': torch_npu.__version__}))
    deadline = time.monotonic() + 35
    while not (job / 'card-approved').exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('The isolated device did not receive a physical mapping receipt')
        time.sleep(.25)
    del probe

    from comfy import sd, utils, model_management, memory_management
    from comfy.checkpoint_source import CheckpointSource
    from comfy_api.latest import InputImpl, Types
    from safetensors.torch import load_file

    model = Path(spec['checkpoint'])
    start = time.monotonic()
    tensors, metadata = utils.load_torch_file(str(model), return_metadata=True, device=torch.device('cpu'))
    source_state = CheckpointSource(tensors, metadata, origin=str(model))
    original = source_state.state_dict()
    edited = original.copy()
    gain = float(spec['gain'])
    keys = [f'decoder.transformer_blocks.{i}.scale1' for i in (32, 33, 34, 35)]
    scales = {f'decoder.transformer_blocks.{i}.scale1': v for i, v in spec['scale_gains'].items()}
    changes = {key: scales.get(key, 1.) for key in keys} if scales else {key: gain for key in keys}
    alteration = []
    planned = [key for key, factor in changes.items() if factor != 1.]
    for key in planned:
        before = original[key]
        if before.dtype != torch.float32 or tuple(before.shape) != (2048,) or not bool(torch.isfinite(before).all()):
            raise ValueError('Unexpected late-attention LayerScale tensor')
        after = before * changes[key]
        edited[key] = after
        alteration.append({'key': key, 'effective_factor': changes[key], 'before_sha256': digest(before.numpy().tobytes()),
                           'after_sha256': digest(after.numpy().tobytes()),
                           'relative_l2': ((after - before).norm() / before.norm()).item()})
    if sorted(k for k in original if original[k] is not edited[k]) != planned:
        raise ArithmeticError('Another layer changed in the private state')
    with torch.inference_mode():
        model_stage = sd.VAE(sd=edited, metadata=source_state.metadata())
        model_stage.throw_exception_if_invalid()
        if type(model_stage.first_stage_model).__name__ != 'MiniMaxH3VideoVAE' or model_stage.device.type != 'npu':
            raise ValueError('The private loader did not create the original H3 VAE on NPU')
        loaded = []
        for index in (32, 33, 34, 35):
            attached = model_stage.first_stage_model.decoder.transformer_blocks[index].scale1.detach().cpu()
            wanted = edited[f'decoder.transformer_blocks.{index}.scale1'].to(attached.dtype)
            if not torch.equal(attached, wanted):
                raise ArithmeticError('Loaded attention scales do not match the private state')
            loaded.append({'index': index, 'dtype': str(attached.dtype),
                           'sha256': digest(attached.float().numpy().tobytes())})
        latent = load_file(str(source), device='cpu')
        if 'latent_format_version_0' not in latent or tuple(latent['latent_tensor'].shape) != (1, 24, 47, 24, 36):
            raise ValueError('Latents do not match the current original-H3 holder and frame clock')
        raw = model_stage.decode(latent['latent_tensor'].float())
        if len(raw.shape) == 5:
            raw = raw.reshape(-1, raw.shape[-3], raw.shape[-2], raw.shape[-1])
        if tuple(raw.shape) != (158, 384, 576, 3):
            raise ValueError(f'Unexpected original H3 VAE output {tuple(raw.shape)}')
        frames = raw[:144]
        components = Types.VideoComponents(images=frames, frame_rate=Fraction(24))
        video = InputImpl.VideoFromComponents(components, bit_depth=8)
        path = job / 'decoded.mp4'
        video.save_to(str(path), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    report = {'model': type(model_stage.first_stage_model).__name__, 'dtype': str(model_stage.vae_dtype),
              'local_memory_mode': str(model_management.vram_state), 'aimdo_enabled': memory_management.aimdo_enabled,
              'effective_scale_receipts': loaded, 'private_weight_deltas': alteration,
              'video_sha256': digest(path.read_bytes()), 'source_sha256': spec['source_sha256'], 'gain': gain,
              'scale_gains': spec['scale_gains'],
              'codec': {'implementation': 'installed VideoFromComponents.save_to', 'fps': 24, 'frames': 144,
                        'pixel_format': 'yuv420p', 'codec': 'h264', 'bit_depth': 8, 'crf': None},
              'elapsed_seconds': round(time.monotonic() - start, 3)}
    (job / 'child-receipt.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
