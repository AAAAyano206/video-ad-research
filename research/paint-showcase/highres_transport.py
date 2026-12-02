"""Write the matched side-reflection direction into the actual original-H3 video latent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import safe_vae, save_latent, worker_state
from highres_transport_target import OUT as REFERENCES, REF, TIMES

OUT = REFERENCES.parent


def calculate(before, after, warm, shadow):
    measured = {}
    for index in TIMES:
        warm_pixels = warm[index] > .105
        shadow_pixels = shadow[index] > .036
        prior, current = before[index].astype(np.float32), after[index].astype(np.float32)
        chroma = tuple(p[..., 1] - p[..., 2] for p in (prior, current))
        difference = (current - prior) @ REF.LUMA
        measured[str(index)] = {
            'warm_pixels': int(warm_pixels.sum()), 'shadow_pixels': int(shadow_pixels.sum()),
            'warm_G_minus_B_before_after_median': [float(np.median(v[warm_pixels])) for v in chroma] if np.any(warm_pixels) else [],
            'warm_luma_delta_mean': float(difference[warm_pixels].mean()) if np.any(warm_pixels) else None,
            'shadow_luma_delta_mean': float(difference[shadow_pixels].mean()) if np.any(shadow_pixels) else None,
        }
    return measured


def run(out, references, strength, late_gain):
    out.mkdir(parents=True, exist_ok=True)
    older = high.WORK
    guide = json.loads((references / 'receipt.json').read_bytes())
    initial = json.loads((older / 'lineage.json').read_bytes())
    native = json.loads((older / 'native.json').read_bytes())
    fields = references / 'transport-fields.npz'
    stored = {
        older / 'lineage.json': guide['source_lineage_sha256'],
        older / 'native.json': initial['native_sample_receipt_sha256'],
        older / 'red.mp4': guide['frozen_native_source_sha256'],
        older / 'edited.latent': native['output_sha256']['latent'],
        older / 'paired-decode/hero.mp4': initial['native_original_decode']['output_sha256'],
        fields: guide['reflection_fields_sha256'],
        **{references / (name + '.mp4'): value for name, value in guide['reference_sha256'].items()},
    }
    if (guide['independent_h3_used_as_input'] or guide['master_sha256'] != initial['master_sha256']
            or any(REF.digest(path) != check for path, check in stored.items())):
        raise ValueError('Guide pair and native stock-latent receipts must match')
    with np.load(fields, allow_pickle=False) as raster:
        support, warmth, shadow = (raster[name].astype(np.float32) for name in ('support', 'warm', 'shadow'))
    if not all(a.shape == (high.N, high.H, high.W) and np.isfinite(a).all() for a in (support, warmth, shadow)):
        raise ValueError('Reflection guidance has wrong timing or shape')
    frozen = high.prior.WORK / 'guided-fields.npz'
    if REF.digest(frozen) != guide['tracking_mask_sha256']:
        raise ValueError('Track protection and appearance pair belong to different sources')
    with np.load(frozen, allow_pickle=False) as raster:
        rear = raster['rear_guard'] > 0
    locked = np.stack([cv2.resize(a.astype(np.uint8), (high.W, high.H), interpolation=cv2.INTER_NEAREST) > 0 for a in rear])
    if np.any(support[locked] > 0.):
        raise ValueError('Guide intersects rear-wheel-front protection')
    times = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(47)]
    coarse = np.stack([cv2.resize(support[i], (high.W // 16, high.H // 16), interpolation=cv2.INTER_AREA) for i in times])
    gate = np.clip(1.6 * coarse, 0., 1.)[None, None]
    if not np.any(gate):
        raise ValueError('The native latent direction has empty scope')
    reference_picture = older / 'red.mp4'
    reference_decode = older / 'paired-decode/hero.mp4'
    encode_cache = out
    gain = strength
    prior_lineage_sha = None
    if late_gain > 1.:
        replay = json.loads((OUT / 'lineage.json').read_bytes())
        if (out == OUT or replay['guide_receipt_sha256'] != REF.digest(references / 'receipt.json')
                or replay['applied_strength'] != strength
                or REF.digest(OUT / 'red.mp4') != replay['selected_picture_sha256']
                or REF.digest(OUT / 'paired-decode/hero.mp4') != replay['vae_decode']['output_sha256']):
            raise ValueError('Late-only gain requires the verified constant-strength run and an isolated destination')
        prior_lineage_sha = REF.digest(OUT / 'lineage.json')
        reference_picture = OUT / 'red.mp4'
        reference_decode = OUT / 'paired-decode/hero.mp4'
        encode_cache = OUT
        latent_ramp = REF.smoothstep(np.asarray(times, np.float32), 81.6, 112.)
        gain *= 1. + (late_gain - 1.) * latent_ramp[None, None, :, None, None]
        picture_ramp = REF.smoothstep(np.arange(high.N, dtype=np.float32), 81.6, 100.)
        support *= picture_ramp[:, None, None]
    pids = worker_state()['resident_pids']
    encodes, codes, budgets = {}, {}, {}
    for name in guide['reference_sha256']:
        latent, encodes[name], budgets[name] = safe_vae('encode', references / (name + '.mp4'), encode_cache / name, pids)
        codes[name] = high.prior.masked.read_tensor(latent)
        if codes[name].shape != high.LATENT_SHAPE or not np.isfinite(codes[name]).all():
            raise ValueError('The VAE produced incorrect guidance latent')
        operation = 'cached original H3 VAE encode' if late_gain > 1. else 'original H3 VAE encode'
        print(f'{name} {operation} {encodes[name]["seconds"]:.3f}s', flush=True)
    original = high.prior.masked.read_tensor(older / 'edited.latent')
    direction = gate * (codes['transport'] - codes['neutral'])
    edited = original + gain * direction
    unchanged = np.broadcast_to(gate == 0., original.shape)
    if not np.array_equal(original[unchanged], edited[unchanged]):
        raise ArithmeticError('Video latent changed outside editable shoulder and dark panel cells')
    latent = out / 'edited.latent'
    save_latent(latent, edited)
    raw, decode, budgets['decode'] = safe_vae('decode', latent, out / 'paired-decode', pids)
    print(f'Original H3 VAE decode {decode["seconds"]:.3f}s', flush=True)
    before = high.read(reference_picture)
    donor_motion = REF.flow_maps(REF.read_rgb(high.prior.base.MASTER))
    flow = high.ResizedFlow(donor_motion)
    raw_difference = high.read(raw).astype(np.float32) - high.read(reference_decode)
    difference = REF.stabilize_difference(raw_difference, support, flow)
    after = high.prior.base.compose(before, difference, support)
    if not np.array_equal(after[support == 0.], before[support == 0.]) or np.any(after[locked] != before[locked]):
        raise ArithmeticError('H3 decode residual changed protected original pixels before output codec')
    for name, picture in (('control', before), ('red', after)):
        high.output(out / f'{name}.mp4', picture, 10)
    before_out, after_out = high.read(out / 'control.mp4'), high.read(out / 'red.mp4')
    measured = calculate(before_out, after_out, warmth, shadow)
    title = ('Prior native 576x384', 'Native VAE reflected light transfer')
    if late_gain > 1.:
        title = ('Base reflection transport', 'Extra strength after 3.4s')
    high.draw_review(out, before_out.astype(np.float32), after_out.astype(np.float32), *title)
    if worker_state()['resident_pids'] != pids:
        raise RuntimeError('A resident process changed during the research graph')
    data = {
        'route': 'source_registered_native_vae_signed_reflection_transport', 'master_sha256': initial['master_sha256'],
        'native_lineage_sha256': REF.digest(older / 'lineage.json'), 'native_sampled_input_sha256': stored[older / 'edited.latent'],
        'older_runtime_lora': initial['native_lora'], 'older_backbone_weight': initial['backbone_coated_weight_intervention'],
        'guide_receipt_sha256': REF.digest(references / 'receipt.json'), 'donor_source_conditioned_archive_sha256': guide['same_mother_donor_sha256'],
        'independent_h3_used_as_input': False, 'h3_direct_used_as_input': False,
        'new_text_to_video_calls': 0, 'new_h3_denoising_steps': 0,
        'vae_encodes': encodes, 'vae_decode': decode, 'applied_strength': strength,
        'late_gain_factor': late_gain, 'relative_to_transport_lineage': prior_lineage_sha,
        'new_vae_encode_calls': 0 if late_gain > 1. else 2,
        'exact_latent_lock_outside_edit_scope': True, 'exact_RGB_lock_outside_scope_before_codec': True,
        'exact_RGB_lock_rear_guard_before_codec': True, 'resident_processes_unchanged': True, 'worker_preflight': budgets,
        'selected_picture_sha256': REF.digest(out / 'red.mp4'), 'resized_control_sha256': REF.digest(out / 'control.mp4'),
        'verified_media_geometry': {name: high.clock(out / f'{name}.mp4') for name in ('control', 'red')},
        'frame_metrics': measured,
    }
    REF.dump(out / 'lineage.json', data)
    print(json.dumps(measured, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--references', type=Path, default=REFERENCES)
    parser.add_argument('--strength', type=float, default=.93)
    parser.add_argument('--late-gain', type=float, default=1.)
    args = parser.parse_args()
    if not 0. < args.strength <= 1.20:
        parser.error('Strength must be between 0 and 1.20')
    if not 1. <= args.late_gain <= 2.4:
        parser.error('Late gain must be between 1 and 2.4')
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.references.resolve(), args.strength, args.late_gain)
