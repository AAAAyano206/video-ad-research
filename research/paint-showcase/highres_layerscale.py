"""Compare a private original-H3 VAE attention edit from one frozen latent."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

import cv2
import numpy as np

import guided_highres as high

WORK = high.WORK.parent
OUT = WORK / 'highres-layerscale'
BASE = WORK / 'highres-normal/gain-0.86'
REF = high.ref
HERE = Path(__file__).resolve().parent
TARGETS = (36, 64, 104, 113, 134, 143)


def bind():
    lineage = json.loads((BASE / 'lineage.json').read_bytes())
    latent = BASE / 'edited.latent'
    raw = BASE / 'decoded/hero.mp4'
    if (REF.digest(latent) != lineage['video_latent_sha256']
            or REF.digest(latent) != lineage['edited_decode']['input_sha256']
            or REF.digest(raw) != lineage['edited_decode']['output_sha256']
            or REF.digest(BASE / 'red.mp4') != lineage['selected_picture_sha256']
            or REF.digest(high.prior.base.MASTER) != lineage['master_sha256']
            or lineage['h3_direct_used_as_input']):
        raise ValueError('Frozen native starting latent and decoded receipt do not agree')
    return lineage, latent, raw


def local_decode(path, latent, gain, scale_gains=None):
    path.mkdir(parents=True, exist_ok=True)
    runner = (HERE / 'highres_layerscale_remote.py').read_text()
    child = (HERE / 'highres_layerscale_child.py').read_text()
    data = latent.read_bytes()
    scales = {str(k): float(v) for k, v in (scale_gains or {}).items()}
    payload = {'bridge': runner, 'request': {'gain': gain, 'latent': base64.b64encode(data).decode(),
                                            'source_sha256': REF.digest(latent), 'child_source': child, 'scale_gains': scales}}
    code = ('import sys,json; p=json.load(sys.stdin); n={};'
            'exec(compile(p["bridge"],"isolated_h3_layerscale.py","exec"),n);'
            'print(json.dumps(n["guarded_run"](p["request"])))')
    ssh = [*high.prior.masked.ssh_argv(), shlex.join(['python3', '-c', code])]
    response = subprocess.run(ssh, input=json.dumps(payload), capture_output=True, text=True, timeout=170)
    if response.returncode:
        (path / 'error.txt').write_text(response.stderr)
        raise RuntimeError(f'Private VAE decode aborted, see {path / "error.txt"}')
    output = json.loads(response.stdout)
    proof, stream = output['receipt'], base64.b64decode(output['video'], validate=True)
    if (high.prior.masked.sha(stream) != proof['video_sha256'] or proof['source_sha256'] != REF.digest(latent)
            or proof['gain'] != gain or proof['scale_gains'] != scales or not proof['preserved_production_fingerprints']
            or not proof['checkpoint_disk_identity_unchanged'] or proof['worker_queue_submissions']):
        raise ArithmeticError('Private inference output or safety receipt mismatch')
    picture = path / 'decoded.mp4'
    high.prior.masked.save(picture, stream)
    REF.dump(path / 'private-decode.json', proof)
    high.clock(picture)
    (path / 'error.txt').unlink(missing_ok=True)
    return picture, proof


def baseline(out, latent, reference):
    unpatched, proof = local_decode(out / 'baseline', latent, 1.)
    original = high.read(reference)
    fresh = high.read(unpatched)
    diff = np.abs(original.astype(np.int16) - fresh)
    pair = {'source_sha256': REF.digest(latent), 'old_decoded_mp4_sha256': REF.digest(reference),
            'new_decoded_mp4_sha256': REF.digest(unpatched), 'tested_8bit_channels': int(diff.size),
            'changed_rgb_samples': int(np.count_nonzero(diff)), 'maximum_absolute_error': int(diff.max()),
            'mean_absolute_error': float(diff.mean()), 'identical_decoded_RGB': not bool(np.any(diff)),
            'new_decode': proof}
    REF.dump(out / 'baseline-equivalence.json', pair)
    print(json.dumps({k: v for k, v in pair.items() if k != 'new_decode'}, indent=2), flush=True)
    if not pair['identical_decoded_RGB']:
        raise ArithmeticError('Private unpatched VAE differs from the original worker, so signed tests are blocked')


def scoped_delivery(path, baseline_picture, changed, signed, weights, base, lineage):
    fields = high.prior.WORK / 'guided-fields.npz'
    proof = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    if proof['master_sha256'] != lineage['master_sha256'] or proof['tracked_fields_sha256'] != REF.digest(fields):
        raise ValueError('Masks must come from the frozen source shot')
    with np.load(fields, allow_pickle=False) as z:
        alpha = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in z['alpha']])
        rear = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in z['rear_guard']]) > 0
    alpha[rear] = 0.
    before = high.read(BASE / 'red.mp4')
    base_decode = high.read(baseline_picture).astype(np.float32)
    raw_decode = high.read(changed).astype(np.float32)
    delta = raw_decode - base_decode
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    exposure_change = REF.stabilize_difference(delta, alpha, flows)
    after = high.prior.base.compose(before, exposure_change, alpha)
    high.output(path / 'control.mp4', before, 10)
    high.output(path / 'red.mp4', after, 10)
    metrics = high.examine(path, before, after, alpha, rear, control_title='Frozen normal-paint source',
                           candidate_title=f'Original VAE late-attention {signed:+.0%}')
    raw_luma = delta @ REF.LUMA
    area = alpha > .30
    frame_delta = {str(i): {'luma_mean': float(raw_luma[i, area[i]].mean()),
                            'luma_mean_abs': float(np.abs(raw_luma[i, area[i]]).mean())} for i in TARGETS}
    report = {'route': 'isolated_original_h3_late_attention_layerscale', 'master_sha256': lineage['master_sha256'],
              'starting_lineage_sha256': REF.digest(BASE / 'lineage.json'), 'signed_layer_change': signed,
              'baseline_decode_pair_receipt_sha256': REF.digest(base), 'actual_private_decoder': weights,
              'checks': metrics, 'decoded_original_frame_check': frame_delta, 'latent_was_modified': False,
              'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'h3_direct_used_as_input': False,
              'selected_picture_sha256': REF.digest(path / 'red.mp4'), 'resized_control_sha256': REF.digest(path / 'control.mp4')}
    REF.dump(path / 'lineage.json', report)
    print(json.dumps({'gain': signed + 1., **metrics, 'frame_134': frame_delta['134']}, indent=2), flush=True)


def signed_arms(out, lineage, latent, reference):
    base = out / 'baseline-equivalence.json'
    unmodified = out / 'baseline/decoded.mp4'
    pair = json.loads(base.read_bytes())
    if (not pair['identical_decoded_RGB'] or pair['new_decoded_mp4_sha256'] != REF.digest(unmodified)
            or pair['old_decoded_mp4_sha256'] != REF.digest(reference) or pair['source_sha256'] != REF.digest(latent)):
        raise RuntimeError('Need a verified decoded-RGB match before direct weight perturbations')
    for name, gain in (('lower', .95), ('higher', 1.05)):
        folder = out / name
        decoded, actual = local_decode(folder, latent, gain)
        if actual['codec'] != pair['new_decode']['codec'] or actual['dtype'] != pair['new_decode']['dtype']:
            raise ArithmeticError('Weight variant changed the runtime or codec settings')
        if len(actual['private_weight_deltas']) != 4 or abs(gain - 1.) < 1e-5:
            raise ArithmeticError('Expected exactly four isolated attention layer scales')
        scoped_delivery(folder, unmodified, decoded, gain - 1., actual, base, lineage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--phase', choices=('baseline', 'signed'), default='baseline')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, latent, original_decode = bind()
    if args.phase == 'baseline':
        baseline(out, latent, original_decode)
    else:
        signed_arms(out, data, latent, original_decode)


if __name__ == '__main__':
    main()
