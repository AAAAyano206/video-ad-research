"""Check the installed stock H3 VAE's tiled memory budget before an isolated run."""
from __future__ import annotations

import json
import shlex
import subprocess

import guided_highres as high
from highres_shadow import state

GIB = 1024 ** 3
REMOTE = '''from pathlib import Path
import hashlib,json
root=Path.home()/'work/minimax-h3-deployment'
comfy=root/'ComfyUI'
sd=(comfy/'comfy/sd.py').read_bytes()
vae=(comfy/'comfy/ldm/minimax/vae.py').read_bytes()
required=(b'frames = min(frames, self.first_stage_model.clip_length)',
          b'elements_per_pixel = 7 if frames == 1 else 9.5',
          b'110_000_000 if frames == 1 else 1_300_000_000',
          b'frames = min(frames, chunk_frames + 2)',
          b'110_000_000 if frames <= 22 else 270_000_000',
          b'self.handles_tiling = True')
if not all(x in sd for x in required) or b'clip_length=17' not in vae:
    raise ValueError('The installed H3 activation estimate or tile size changed')
name='minimax_h3_video_vae_int8_convrot.safetensors'
locations=(comfy/'models/vae',Path.home()/'work/obs-kd-huabei3/ComfyUI/models/vae',root/'models/vae',root/'shared_models/vae')
weight=next(p/name for p in locations if (p/name).is_file())
print(json.dumps({'model':name,'weight_bytes':weight.stat().st_size,
                  'memory_estimator_sha256':hashlib.sha256(sd).hexdigest(),
                  'tile_implementation_sha256':hashlib.sha256(vae).hexdigest(),
                  'encoder_tile_frames':17}))'''


def stock_budget():
    remote = subprocess.run([*high.prior.masked.ssh_argv(), shlex.join(['python3', '-c', REMOTE])],
                            capture_output=True, text=True, timeout=25)
    if remote.returncode:
        raise RuntimeError('Could not verify the deployed original H3 VAE tile estimator')
    report = json.loads(remote.stdout)
    # Use float32 for activation estimates and expand even the entire stored
    # quantized file 4× for resident weights. Leave room for transfer buffers.
    weights = 4 * report['weight_bytes']
    encode = round((9.5 * report['encoder_tile_frames'] * high.H * high.W + 1_300_000_000) * 4 * 1.03)
    decode = round((9.5 * 158 * high.H * high.W + 270_000_000) * 4 * 1.03)
    reserve = 3 * GIB
    return report | {'target_resolution': [high.W, high.H], 'max_input_frames': 158, 'reserve_bytes': reserve,
                     'weight_resident_upper_bytes': weights, 'encode_activation_upper_bytes': encode,
                     'decode_activation_upper_bytes': decode, 'encode_required_free_bytes': weights + encode + reserve,
                     'decode_required_free_bytes': weights + decode + reserve}


def bounded_vae(operation, source, out, worker, pids, budget):
    observed = state(worker)
    minimum = budget[f'{operation}_required_free_bytes']
    if observed['busy'] or len(observed['free']) != 2 or min(observed['free']) < minimum or observed['pids'] != pids:
        raise RuntimeError('Original H3 VAE preflight could not reserve its isolated tiled memory budget')
    result, receipt = high.ref.vae_job(operation, source, out, worker)
    if state(worker)['pids'] != pids:
        raise RuntimeError('Resident ModelArts processes changed while running the original H3 VAE')
    return result, receipt | {'verified_vae_only_budget': budget, 'free_bytes_before_operation': observed['free']}
