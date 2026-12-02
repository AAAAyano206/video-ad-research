"""Launch and supervise the isolated H3 VAE research child without submitting a graph."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from urllib.request import urlopen

GIB = 1024 ** 3
DEPLOY = Path.home() / 'work/minimax-h3-deployment'
SCRATCH = Path.home() / 'work/h3-isolated-decoder-layerscale'
CHECKPOINT = 'minimax_h3_video_vae_int8_convrot.safetensors'
HEADER_SHA = '924832324df60052c8bca092f0e78d76fe82e9c6583d7fd1131c53e11876ff06'
CARD, CHIP, PHY = 1, 1, 3
ENVIRONMENT = {'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'ASCEND_AICPU_PATH',
               'ASCEND_AUTOML_PATH', 'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH', 'ASCEND_RUNTIME_OPTIONS',
               'ASCEND_TOOLKIT_HOME', 'ASCEND_VISIBLE_DEVICES', 'HCCL_OP_EXPANSION_MODE',
               'NPU-VISIBLE-DEVICES', 'NPU_VISIBLE_DEVICES', 'TBE_IMPL_PATH'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint():
    jobs = []
    for index in range(1, 5):
        pid = (DEPLOY / 'runtime' / f'worker-{index}.pid').read_text().strip()
        stat = (Path('/proc') / pid / 'stat').read_text().rsplit(')', 1)[1].split()
        jobs.append((pid, stat[19]))  # Field 22 start ticks disambiguates PID reuse.
    return jobs


def stat_key(path):
    state = path.stat()
    return (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns)


def stock_metadata():
    comfy = DEPLOY / 'ComfyUI'
    roots = (comfy / 'models/vae', Path.home() / 'work/obs-kd-huabei3/ComfyUI/models/vae',
             DEPLOY / 'models/vae', DEPLOY / 'shared_models/vae')
    path = next(root / CHECKPOINT for root in roots if (root / CHECKPOINT).is_file()).resolve()
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        if size > 32 * 1024 ** 2:
            raise ValueError('Unexpected H3 safetensors header length')
        data = stream.read(size)
    if sha(data) != HEADER_SHA:
        raise ValueError('Original H3 VAE header fingerprint changed')
    index = json.loads(data)
    for i in (32, 33, 34, 35):
        term = index[f'decoder.transformer_blocks.{i}.scale1']
        if term['dtype'] != 'F32' or term['shape'] != [2048]:
            raise ValueError('Expected original F32 attention LayerScale vector')
    native = (comfy / 'comfy/sd.py').read_bytes()
    estimator = (b'frames = min(frames, chunk_frames + 2)', b'110_000_000 if frames <= 22 else 270_000_000',
                 b'(9.5 * frames * height * width + fixed) * model_management.dtype_size(dtype) * 1.03')
    if not all(token in native for token in estimator):
        raise ValueError('The reviewed original VAE memory estimator changed')
    required = 4 * path.stat().st_size + round((9.5 * 158 * 384 * 576 + 270_000_000) * 4 * 1.03) + 3 * GIB
    return path, {'header_sha256': HEADER_SHA, 'file_bytes': path.stat().st_size,
                  'sd_code_sha256': sha(native), 'decode_memory_bound_bytes': required,
                  'minimum_free_before_new_context': max(55 * GIB, required + 4 * GIB)}


def queue_idle():
    with urlopen('http://127.0.0.1:8189/queue', timeout=5) as response:
        q = json.load(response)
    return not q['queue_running'] and not q['queue_pending']


def physical_state():
    result = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=10)
    marks = {}
    pids = {}
    package = -1
    for line in result.splitlines():
        hardware = re.match(r'^\|\s*(\d+)\s+Ascend\w*\s*\|\s*(\S+)', line)
        if hardware:
            package, health = int(hardware[1]), hardware[2]
        chip = re.match(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*([\dA-Fa-f:.]+)\s*\|.*\s(\d+)\s*/\s*(\d+)\s*\|$', line)
        if chip is not None:
            name = (package, int(chip[1]), int(chip[2]))
            marks[name] = {'health': health, 'free_bytes': (int(chip[5]) - int(chip[4])) * 1024 ** 2}
        proc = re.match(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*\d+', line)
        if proc is not None:
            pids.setdefault(proc[3], []).append((int(proc[1]), int(proc[2])))
    if (CARD, CHIP, PHY) not in marks:
        raise RuntimeError('Expected physical device row is missing from npu-smi')
    return marks[CARD, CHIP, PHY], pids


def worker_environment(pid, job):
    binary = Path('/proc') / pid / 'environ'
    variables = dict(item.split('=', 1) for item in binary.read_bytes().decode().split('\0') if '=' in item)
    if variables.get('ASCEND_RT_VISIBLE_DEVICES') != '2,3':
        raise ValueError('The authorized research worker has a different physical affinity')
    cache = job / 'cache'
    cache.mkdir(exist_ok=True)
    result = {k: v for k, v in variables.items() if k in ENVIRONMENT}
    for key in ('XDG_CACHE_HOME', 'TORCH_HOME', 'TORCH_EXTENSIONS_DIR', 'TORCHINDUCTOR_CACHE_DIR',
                'ASCEND_CACHE_PATH', 'ACL_OP_COMPILER_CACHE_DIR', 'TMPDIR'):
        destination = cache / key.lower()
        destination.mkdir(exist_ok=True)
        result[key] = str(destination)
    result.update(ASCEND_RT_VISIBLE_DEVICES=str(PHY), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    return result


def guarded_run(payload):
    gain = float(payload['gain'])
    scales = {str(key): float(value) for key, value in payload.get('scale_gains', {}).items()}
    if (gain not in (1., .95, 1.05) or (scales and gain != 1.)
            or any(key not in ('32', '33', '34', '35') or not .95 <= value <= 1.05 for key, value in scales.items())):
        raise ValueError('Expected baseline or one bounded ±5% late-attention condition')
    latent = base64.b64decode(payload['latent'], validate=True)
    latent_sha = sha(latent)
    if latent_sha != payload['source_sha256']:
        raise ValueError('Latent transport differs from its bound source')
    checkpoint, meta = stock_metadata()
    expected_disk = stat_key(checkpoint)
    source = payload['child_source']
    token = sha(json.dumps([gain, scales, latent_sha, sha(source.encode()), HEADER_SHA], sort_keys=True).encode())[:22]
    job = SCRATCH / token
    job.mkdir(parents=True, exist_ok=True, mode=0o700)
    output, receipt = job / 'decoded.mp4', job / 'receipt.json'
    with (job / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.is_file() and receipt.is_file():
            saved = json.loads(receipt.read_bytes())
            stream = output.read_bytes()
            if sha(stream) != saved['video_sha256']:
                raise ValueError('Private decoded output has changed')
            return {'receipt': saved, 'video': base64.b64encode(stream).decode()}
        if not queue_idle():
            raise RuntimeError('Worker 2 has an active or queued service graph')
        expected_pids = fingerprint()
        before, usage = physical_state()
        if (before['health'] != 'OK' or before['free_bytes'] < meta['minimum_free_before_new_context']
                or (CARD, CHIP) not in usage.get(expected_pids[1][0], ())):
            raise RuntimeError('Physical worker 2 card failed affinity, health or free-memory preflight')
        env = worker_environment(expected_pids[1][0], job)
        for name in ('card-approved', 'device-ready.json', 'child-receipt.json'):
            (job / name).unlink(missing_ok=True)
        (job / 'input.latent').write_bytes(latent)
        (job / 'decode_child.py').write_text(source)
        spec = {'checkpoint': str(checkpoint), 'comfy': str(DEPLOY / 'ComfyUI'),
                'source_sha256': latent_sha, 'gain': gain, 'scale_gains': scales}
        (job / 'spec.json').write_text(json.dumps(spec))
        with (job / 'child.log').open('w') as log:
            process = subprocess.Popen([str(DEPLOY / 'venv/bin/python'), '-B', str(job / 'decode_child.py'), str(job)],
                                       cwd=job, env=env, stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            approved = False
            try:
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed > 135 or (not approved and elapsed > 35):
                        raise TimeoutError('Private NPU handshake or decode did not finish before the research time bound')
                    if fingerprint() != expected_pids or not queue_idle():
                        raise RuntimeError('Resident process or queue state changed. Stopping this child only.')
                    if not approved and (job / 'device-ready.json').is_file():
                        observed, active = physical_state()
                        pin = active.get(str(process.pid), [])
                        if pin and pin != [(CARD, CHIP)]:
                            raise RuntimeError('The private child context appeared on an unexpected physical card')
                        if pin == [(CARD, CHIP)]:
                            if observed['free_bytes'] < meta['decode_memory_bound_bytes'] + 4 * GIB:
                                raise RuntimeError('New context left insufficient reserved physical memory')
                            (job / 'card-approved').touch()
                            approved = True
                    time.sleep(.75)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=7)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
        if process.returncode != 0 or not approved:
            tail = '\n'.join((job / 'child.log').read_text(errors='replace').splitlines()[-22:])
            raise RuntimeError(f'Isolated original H3 decode did not finish ({process.returncode})\n{tail}')
        if fingerprint() != expected_pids or stat_key(checkpoint) != expected_disk:
            raise RuntimeError('Resident process fingerprint or original checkpoint file identity changed')
        final_card, _ = physical_state()
        current = json.loads((job / 'child-receipt.json').read_bytes())
        data = output.read_bytes()
        if current['source_sha256'] != latent_sha or current['video_sha256'] != sha(data):
            raise ValueError('Child output differs from its checksum receipt')
        current.update(checkpoint=CHECKPOINT, checkpoint_metadata=meta, preserved_production_fingerprints=True,
                       checkpoint_disk_identity_unchanged=True, worker_queue_submissions=0,
                       isolated_physical_card={'package': CARD, 'chip': CHIP, 'phy': PHY},
                       device_context=json.loads((job / 'device-ready.json').read_bytes()),
                       physical_free_bytes_before=before['free_bytes'], physical_free_bytes_after=final_card['free_bytes'])
        receipt.write_text(json.dumps(current, indent=2))
        return {'receipt': current, 'video': base64.b64encode(data).decode()}
