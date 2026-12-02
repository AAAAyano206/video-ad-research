"""Compare two original-H3 locally sampled Ref2VA steps against an existing edited latent."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

import guided_highres as high
from highres_shadow import state, vae

ROOT = high.WORK.parent
OUT = ROOT / 'highres-ref2va'
BASE = ROOT / 'highres-clearcoat/gain-0.86-rank3'
GUIDE = ROOT / 'highres-clearcoat-source'
DONOR = ROOT.parent / 'paint-realism-review/red-reference'
REF = high.ref
PROMPT = (
    'Use <Video 1> as the continuous reference for the existing dark metallic burgundy car, '
    'the color and luminance of the reflected coastal sky, warm roadside highlights and cool road reflection. '
    'Preserve the already edited shot, exact car pose, movement, silhouette, shutlines, glass, wheels, lights '
    'and location, while recovering natural paint finish in the existing painted area. '
    'Allow broad soft reflected light to bend across the paint with the car motion. Live-action car commercial.'
)
PICTURE_PROMPT = (
    ' Use <Picture 1>, <Picture 2> and <Picture 3> only as small swatches of the same deep wine metallic paint '
    'and the warm-to-dark reflection transition across its coat. Do not transfer their crop framing, geometry or motion. '
    'Use the continuous <Video 1> for the shot timing and preserve the existing paint body structure.'
)
PAINT_CROPS = {64: (58, 124, 130, 165), 104: (82, 127, 204, 174), 134: (62, 122, 173, 172)}


def check_inputs(out):
    lineage = json.loads((BASE / 'lineage.json').read_bytes())
    cue = json.loads((GUIDE / 'receipt.json').read_bytes())
    native = json.loads((high.WORK / 'native.json').read_bytes())
    control = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    guide_original = GUIDE / 'clearcoat.mp4'
    matte, packed = high.WORK / 'noise-matte.mkv', high.prior.WORK / 'guided-fields.npz'
    expected = {BASE / 'red.mp4': lineage['selected_picture_sha256'],
                BASE / 'edited.latent': lineage['video_latent_sha256'],
                BASE / 'decoded/hero.mp4': lineage['edited_decode']['output_sha256'],
                matte: native['mask_sha256'], packed: control['tracked_fields_sha256']}
    reference_sha = cue['reference_sha256s']['clearcoat']
    if (lineage['h3_direct_used_as_input'] or cue['h3_direct_used_as_input']
            or lineage['video_latent_sha256'] != lineage['edited_decode']['input_sha256']
            or lineage['master_sha256'] != cue['master_sha256']
            or lineage['master_sha256'] != REF.digest(high.prior.base.MASTER)
            or lineage['master_sha256'] != control['master_sha256']
            or REF.digest(guide_original) != reference_sha
            or any(REF.digest(path) != expected_sha for path, expected_sha in expected.items())):
        raise ValueError('Native rank-three paint, original geometry and continuous source do not share recorded lineage')
    guide = prepare_guide(guide_original, out / 'guide-reference.mp4')
    return lineage, guide_original, guide, matte, packed


def prepare_guide(guide_original, guide):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(guide_original), '-an', '-frames:v', '158',
                    '-vf', 'scale=384:256:flags=lanczos', '-c:v', 'libx264', '-preset', 'fast',
                    '-threads', '2', '-qp', '0', '-pix_fmt', 'yuv420p', str(guide)], check=True, timeout=35)
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(guide)], timeout=15)
    clock = json.loads(raw)['streams'][0]
    if (clock['width'], clock['height'], int(clock['nb_frames']), clock['avg_frame_rate']) != (384, 256, 158, '24/1'):
        raise ValueError('Reference must include 144 registered pictures plus a 14-frame VAE tail')
    return guide


def make_stills(out, master_sha):
    archive = json.loads((DONOR / 'receipt.json').read_bytes())
    donor = DONOR / 'hero.mp4'
    if archive['reference_sha256'] != master_sha or REF.digest(donor) != archive['video_sha256']:
        raise ValueError('The material crop source is not the archived same-mother H3 reference')
    frames = REF.read_rgb(donor)
    files = []
    for index, crop in PAINT_CROPS.items():
        name = out / f'paint-crop-{index:03d}.png'
        rgb = Image.fromarray(frames[index]).crop(crop)
        rgb.resize((160, 64), Image.Resampling.LANCZOS).save(name, compress_level=5)
        files.append(name)
    return files, archive['video_sha256']


def sample(out, guide, matte, stills, *, source_latent=None, prompt=None, verify_physical_memory=False):
    here = Path(__file__).resolve().parent
    sources = [high.prior.masked.REMOTE, here / 'highres_ref2va_remote.py']
    boot = ('import sys,json;p=json.load(sys.stdin);x={};'
            '[exec(compile(s,f"masked_ref2va_{i}.py","exec"),x) for i,s in enumerate(p["code"])];'
            'print(json.dumps(x["ref2va_process"](p["request"])))')
    inputs = {'latent': source_latent or BASE / 'edited.latent', 'mask': matte, 'guide': guide}
    prompt = (prompt or PROMPT) + (PICTURE_PROMPT if stills else '')
    still_hashes = [REF.digest(path) for path in stills]
    assets = {'latent': 'edited.latent', 'video': 'native-preview.mp4', 'audio_latent': 'frozen-audio.latent'}
    cache = out / 'sample.json'
    if cache.exists() and all((out / name).is_file() for name in assets.values()):
        saved = json.loads(cache.read_bytes())
        if (saved['status'] != 'ok' or saved['prompt'] != prompt or saved.get('still_sha256s', []) != still_hashes
                or any(saved[f'{name}_sha256'] != REF.digest(path) for name, path in inputs.items())
                or any(saved['output_sha256'][key] != REF.digest(out / name) for key, name in assets.items())
                or (verify_physical_memory and 'physical_free_bytes_before_dispatch' not in saved)):
            raise ValueError('Saved Ref2VA graph no longer matches inputs and sampled outputs')
        return saved
    scripts = [path.read_text() for path in sources]
    if stills:
        worker_guard = 'if worker not in (2, 3):'
        if scripts[0].count(worker_guard) != 1:
            raise ValueError('The shared research transport worker guard changed')
        scripts[0] = scripts[0].replace(worker_guard, 'if worker not in (2, 3, 4):')
    payload = {'code': scripts,
               'request': {'worker': 4 if stills else 2, 'skip': 2, 'seed': 778307403, 'prompt': prompt,
                           'verify_physical_memory': verify_physical_memory,
                           'stills': [base64.b64encode(path.read_bytes()).decode() for path in stills],
                           **{name: base64.b64encode(path.read_bytes()).decode() for name, path in inputs.items()}}}
    result = subprocess.run([*high.prior.masked.ssh_argv(), shlex.join(['python3', '-c', boot])],
                            input=json.dumps(payload), text=True, capture_output=True, timeout=260)
    if result.returncode:
        (out / 'sample-error.txt').write_text(result.stderr)
        raise RuntimeError('The isolated Ref2VA graph failed. See the local research error file.')
    data = json.loads(result.stdout)
    receipt = data['receipt']
    REF.dump(out / 'sample.json', receipt)
    if receipt['status'] != 'ok':
        raise RuntimeError(receipt['errors'])
    if (any(receipt[f'{name}_sha256'] != REF.digest(path) for name, path in inputs.items())
            or receipt.get('still_sha256s', []) != still_hashes
            or (verify_physical_memory and 'physical_free_bytes_before_dispatch' not in receipt)
            or not receipt['processes_unchanged_across_preflight'] or not receipt['processes_unchanged']
            or receipt['actual_main_model_steps'] != 2):
        raise ValueError('Ref2VA sample receipt does not match registered inputs or system process status')
    for name, filename in assets.items():
        raw = base64.b64decode(data['assets'][name], validate=True)
        if high.prior.masked.sha(raw) != receipt['output_sha256'][name]:
            raise ValueError('Ref2VA result transport fingerprint mismatch')
        high.prior.masked.save(out / filename, raw)
    return receipt


def compose(out, lineage, guide_source, guide, matte, fields, proof, mixture, decode_worker, stills, donor_sha):
    masked = high.prior.masked
    reader = masked.read_tensor
    original, edited = reader(BASE / 'edited.latent'), reader(out / 'edited.latent')
    mask_rgb = np.frombuffer(masked.decoded_mask(matte), np.uint8).reshape(47, high.H // 16, high.W // 16, 3)
    outside = np.broadcast_to(mask_rgb[None, None, ..., 0] == 0., original.shape)
    outside_max = float(np.max(np.abs(original - edited)[outside]))
    audio_max = float(np.max(np.abs(reader(out / 'frozen-audio.latent'))))
    if (original.shape != high.LATENT_SHAPE or edited.shape != high.LATENT_SHAPE
            or not np.isfinite(edited).all() or outside_max > 1e-5 or audio_max > 1e-5):
        raise ArithmeticError('Native model changed locked latent or silent audio')
    with np.load(fields, allow_pickle=False) as z:
        alpha = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in z['alpha']])
        rear = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in z['rear_guard']]) > 0
    alpha[rear] = 0.
    preflight, maximum_difference = None, None
    if stills:
        precedent = json.loads((OUT / 'lineage.json').read_bytes())
        graph = proof['graph']['13']
        if graph['class_type'] != 'MiniMaxH3VAEDecodeParallel' or precedent['parallel_same_latent_decoded_RGB_max_abs_error'] != 0:
            raise ValueError('The inline native decode requires the paired zero-difference precedent')
        raw = out / 'native-preview.mp4'
        high.clock(raw)
        decode = {'operation': 'inside_original_native_sample_graph', 'output_sha256': REF.digest(raw),
                  'prompt_id': proof['prompt_id'], 'graph_node': graph,
                  'paired_decoder_precedent_sha256': REF.digest(OUT / 'lineage.json')}
    else:
        available = state(decode_worker)
        pids, preflight = available['pids'], available['free']
        raw, decode = vae('decode', out / 'edited.latent', out / 'paired-decode', decode_worker, pids)
        preview_difference = np.abs(high.read(raw).astype(np.int16) - high.read(out / 'native-preview.mp4'))
        maximum_difference = int(preview_difference.max())
        if state(decode_worker)['pids'] != pids:
            raise RuntimeError('A resident production process changed during original VAE decode')
    before = high.read(BASE / 'red.mp4')
    decoded_delta = high.read(raw).astype(np.float32) - high.read(BASE / 'decoded/hero.mp4')
    flow = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    difference = REF.stabilize_difference(decoded_delta, alpha, flow)
    after = high.prior.base.compose(before, difference, alpha * mixture)
    control = out / 'control.mp4'
    if stills:
        continuous_picture = OUT / 'red.mp4'
        if (REF.digest(continuous_picture) != precedent['selected_picture_sha256']
                or precedent['backbone_clearcoat_receipt_sha256'] != REF.digest(BASE / 'lineage.json')
                or precedent['original_model_sampling']['mask_sha256'] != proof['mask_sha256']
                or precedent['original_model_sampling']['guide_sha256'] != proof['guide_sha256']):
            raise ValueError('The continuous reference-only control used a different shot, mask or guide')
        shutil.copyfile(continuous_picture, control)
    else:
        high.output(control, before, 10)
    high.output(out / 'red.mp4', after, 10)
    metrics = high.examine(out, before, after, alpha, rear,
                           control_title='Local Ref2VA continuous only' if stills else 'Clearcoat latent + rank 3',
                           candidate_title='Local Ref2VA plus paint stills' if stills else 'Local 2-step native Ref2VA')
    report = {
        'route': 'native_continuous_same_shot_ref2va_masked_saved_latent', 'master_sha256': lineage['master_sha256'],
        'backbone_clearcoat_receipt_sha256': REF.digest(BASE / 'lineage.json'),
        'prior_rank_three': lineage['new_contrast_rank_three'],
        'original_model_sampling': proof, 'local_mix_strength': mixture,
        'guide_normalization': {'source_576_path_sha256': REF.digest(guide_source), 'wire_384_path_sha256': REF.digest(guide)},
        'actual_original_vae_decode': decode, 'actual_original_vae_preflight_memory': preflight,
        'matched_source_decode': lineage['edited_decode'],
        'parallel_same_latent_decoded_RGB_max_abs_error': maximum_difference,
        'latent_outside_max_abs_error': outside_max, 'audio_latent_max_abs': audio_max,
        'new_main_model_steps': 2, 'new_text_to_video_calls': 0, 'h3_direct_used_as_input': False,
        'selected_picture_sha256': REF.digest(out / 'red.mp4'), 'resized_control_sha256': REF.digest(out / 'control.mp4'),
        'verified_geometry': {filename: high.clock(out / filename) for filename in ('control.mp4', 'red.mp4')},
        'checks': metrics,
    }
    if stills:
        report['material_crop_source'] = {'source_conditioned_archive_sha256': donor_sha,
                                          'frame_crop_boxes': PAINT_CROPS, 'stills_sha256s': [REF.digest(path) for path in stills]}
        report['continuous_only_base_receipt_sha256'] = REF.digest(OUT / 'lineage.json')
    REF.dump(out / 'lineage.json', report)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--mixture', type=float, default=.68)
    parser.add_argument('--decode-worker', type=int, choices=(2, 4), default=2)
    parser.add_argument('--three-stills', action='store_true')
    args = parser.parse_args()
    if not 0. < args.mixture <= 1.:
        parser.error('Mixture must be in (0,1]')
    cv2.setNumThreads(2)
    out = args.out.resolve()
    if args.three_stills and out == OUT:
        out = OUT / 'three-stills'
    out.mkdir(parents=True, exist_ok=True)
    lineage, source, guide, matte, masks = check_inputs(out)
    stills, donor_sha = make_stills(out, lineage['master_sha256']) if args.three_stills else ([], None)
    proof = sample(out, guide, matte, stills)
    print(f'Native Ref2VA two-step sample {proof["seconds"]:.3f}s', flush=True)
    compose(out, lineage, source, guide, matte, masks, proof, args.mixture, args.decode_worker, stills, donor_sha)


if __name__ == '__main__':
    main()
