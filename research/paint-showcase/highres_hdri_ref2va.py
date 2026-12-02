"""Refine an already HDRI-edited latent with two original-H3 continuous-reference steps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import guided_highres as high
import highres_ref2va as local

WORK = high.WORK.parent
BASE = WORK / 'highres-hdri/gain-0.86'
TARGET = WORK / 'highres-hdri-source'
OUT = WORK / 'highres-hdri-ref2va'
REF = high.ref
MIX = .68


def verify():
    lineage = json.loads((BASE / 'lineage.json').read_bytes())
    target = json.loads((TARGET / 'receipt.json').read_bytes())
    fields = high.prior.WORK / 'guided-fields.npz'
    bounds = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    original = json.loads((high.WORK / 'native.json').read_bytes())
    matte, guide = high.WORK / 'noise-matte.mkv', TARGET / 'normal.mp4'
    files = {BASE / 'red.mp4': lineage['selected_picture_sha256'],
             BASE / 'edited.latent': lineage['video_latent_sha256'],
             BASE / 'decoded/hero.mp4': lineage['edited_decode']['output_sha256'],
             TARGET / 'receipt.json': lineage['target_sha256'],
             guide: target['reference_sha256s']['normal'], matte: original['mask_sha256'],
             fields: bounds['tracked_fields_sha256']}
    if (lineage['h3_direct_used_as_input'] or target['h3_direct_used_as_input']
            or len({lineage['master_sha256'], target['master_sha256'], bounds['master_sha256'],
                    REF.digest(high.prior.base.MASTER)}) != 1
            or any(REF.digest(name) != expected for name, expected in files.items())
            or lineage['video_latent_sha256'] != lineage['edited_decode']['input_sha256']):
        raise ValueError('The frozen HDRI reference, edited latent and geometry do not share their checked shot')
    return lineage, fields, matte, guide


def output(out, base, fields, mask, guide, original_guide, sample):
    starting = BASE / 'edited.latent'
    reader = high.prior.masked.read_tensor
    a, b = reader(starting), reader(out / 'edited.latent')
    if a.shape != high.LATENT_SHAPE or b.shape != high.LATENT_SHAPE or not np.isfinite(b).all():
        raise ValueError('Ref2VA source and edited latent must match the native 576/158 frame geometry')
    raw_mask = high.prior.masked.decoded_mask(mask)
    activity = np.frombuffer(raw_mask, np.uint8).reshape(47, high.H // 16, high.W // 16, 3)[..., 0]
    outside = np.broadcast_to(activity[None, None] == 0, a.shape)
    outside_error = float(np.max(np.abs(b - a)[outside]))
    audio_error = float(np.max(np.abs(reader(out / 'frozen-audio.latent'))))
    if outside_error > 1e-5 or audio_error > 1e-5:
        raise ArithmeticError('Native Ref2VA did not preserve the locked latent geometry and audio')

    # The already measured 576 experiment found this stock inline decoder and
    # independent original VAE to be exactly equal for the same sampled latent.
    precedent_file = local.OUT / 'lineage.json'
    precedent = json.loads(precedent_file.read_bytes())
    old_graph, graph = precedent['original_model_sampling']['graph'], sample['graph']
    if (precedent['parallel_same_latent_decoded_RGB_max_abs_error'] != 0
            or any(old_graph[key] != graph[key] for key in ('3', '5', '13', '31'))):
        raise ValueError('The current inline VAE is outside its exact matched decoder precedent')
    raw = out / 'native-preview.mp4'
    if REF.digest(raw) != sample['output_sha256']['video']:
        raise ValueError('Raw native Ref2VA output does not match its decoder proof')
    high.clock(raw)
    with np.load(fields, allow_pickle=False) as z:
        alpha = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in z['alpha']])
        protected = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in z['rear_guard']]) > 0
    alpha[protected] = 0.
    before = high.read(BASE / 'red.mp4')
    motion = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    difference = high.read(raw).astype(np.float32) - high.read(BASE / 'decoded/hero.mp4')
    observed = REF.stabilize_difference(difference, alpha, motion)
    edited = high.prior.base.compose(before, observed, MIX * alpha)
    control, picture = out / 'control.mp4', out / 'red.mp4'
    shutil.copyfile(BASE / 'red.mp4', control)
    high.output(picture, edited, 10)
    metrics = high.examine(out, before, edited, alpha, protected,
                           control_title='Current 576 HDRI clip', candidate_title='HDRI continuous native Ref2VA')
    verified = {file.name: high.clock(file) for file in (control, picture)}
    proof = {'route': 'native_ref2va_continuous_hdri_from_saved_hdri_latent', 'master_sha256': base['master_sha256'],
             'frozen_hdr_source_lineage_sha256': REF.digest(BASE / 'lineage.json'), 'prior_rank_three': base['prior_reflection_rank_three'],
             'hdri_reference_receipt_sha256': REF.digest(TARGET / 'receipt.json'),
             'original_576_reference_sha256': REF.digest(original_guide), 'native_conditioning_384_wire_sha256': REF.digest(guide),
             'original_model_sampling': sample, 'cached_matched_input_vae_decode': base['edited_decode'],
             'native_inline_vae': graph['13'], 'original_paired_decoder_rgb_zero_precedent_sha256': REF.digest(precedent_file),
             'latent_outside_max_abs_error': outside_error, 'latent_silent_audio_max_abs': audio_error,
             'local_mix_strength': MIX, 'h3_direct_used_as_input': False, 'new_text_to_video_calls': 0,
             'new_main_model_steps': 2, 'verified_media_geometry': verified, 'checks': metrics,
             'selected_picture_sha256': REF.digest(picture), 'resized_control_sha256': REF.digest(control)}
    REF.dump(out / 'lineage.json', proof)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base, fields, matte, guide_source = verify()
    guide = local.prepare_guide(guide_source, out / 'guide-reference.mp4')
    proof = local.sample(out, guide, matte, [], source_latent=BASE / 'edited.latent', verify_physical_memory=True)
    print(f'Physically guarded HDRI Ref2VA two-step sample: {proof["seconds"]:.3f}s', flush=True)
    output(out, base, fields, matte, guide, guide_source, proof)


if __name__ == '__main__':
    main()
