"""Combine two proven, same-anchor H3 latent deltas and ablate them after decode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent
from highres_shadow import state, vae

ref = high.ref
WORK = high.WORK.parent


def load(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if ref.digest(path) != expected:
        raise ValueError(f"Input does not match its recorded experiment: {path.name}")
    return path


def main(out, worker, shoulder_gain, door_gain):
    out.mkdir(parents=True, exist_ok=True)
    native = high.WORK
    warm = WORK / 'highres-warm'
    shadow = WORK / 'highres-shadow'
    before = load(native / 'lineage.json')
    warm_proof = load(warm / 'lineage.json')
    shadow_proof = load(shadow / 'lineage.json')
    native_proof_sha = ref.digest(native / 'lineage.json')
    if (warm_proof['original_native_lineage_sha256'] != native_proof_sha
            or shadow_proof['prior_native_lineage_sha256'] != native_proof_sha):
        raise ValueError('The two candidate latents do not share the frozen native input')
    files = (
        checked(native / 'edited.latent', warm_proof['native_video_latent_sha256']),
        checked(warm / 'edited.latent', warm_proof['reference_direction_latent_sha256']),
        checked(shadow / 'edited.latent', shadow_proof['candidate_latent_sha256']),
    )
    anchor, warm_video, door_video = (high.prior.masked.read_tensor(path) for path in files)
    warm_delta, door_delta = warm_video - anchor, door_video - anchor
    edited = anchor + np.float32(shoulder_gain) * warm_delta + np.float32(door_gain) * door_delta
    if not np.array_equal(edited[(warm_delta == 0) & (door_delta == 0)], anchor[(warm_delta == 0) & (door_delta == 0)]):
        raise ValueError('A combined delta escaped its unchanged latent cells')
    latent = out / 'edited.latent'
    save_latent(latent, edited)

    pids = state(worker)['pids']
    final_raw, receipt = vae('decode', latent, out / 'decoded', worker, pids)
    native_raw = checked(native / 'paired-decode/hero.mp4', before['native_original_decode']['output_sha256'])
    back_raw = checked(native / 'initial/hero.mp4', before['native_control_decode']['output_sha256'])
    original_decode = high.read(native_raw).astype(np.float32)
    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, canvas, full, protected, _, _, _ = high.setup(replay, high.COATED)
    flows = high.ResizedFlow(ref.flow_maps(ref.read_rgb(high.prior.base.MASTER)))
    restored_delta = ref.stabilize_difference(original_decode - high.read(back_raw), full, flows)
    original = high.prior.base.compose(canvas, restored_delta, full)
    control = out / 'control.mp4'
    high.output(control, original, 10)
    checked(control, before['selected_picture_sha256'])

    warm_source = WORK / 'warm-source'
    shadow_source = WORK / 'highres-shadow-source'
    receipts = (warm_source / 'receipt.json', shadow_source / 'receipt.json')
    checked(receipts[0], warm_proof['warm_source_receipt_sha256'])
    checked(receipts[1], shadow_proof['reference_recipe_sha256'])
    with np.load(checked(warm_source / 'masks.npz', load(receipts[0])['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        shoulder = fields['shoulder_warm'].astype(np.float32)
    with np.load(checked(shadow_source / 'masks.npz', load(receipts[1])['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        door = fields['shadow'].astype(np.float32)
    warm_support = np.stack([cv2.resize(cv2.GaussianBlur(frame, (0, 0), 1.2), (high.W, high.H),
                                        interpolation=cv2.INTER_LINEAR) for frame in shoulder])
    warm_matte = np.clip(4.1 * warm_support, 0., 1.) * np.clip(1.8 * full, 0., 1.)
    matte = np.maximum(warm_matte, door)
    matte[protected] = 0
    changed_decode = high.read(final_raw).astype(np.float32) - original_decode
    result = high.prior.base.compose(original, ref.stabilize_difference(changed_decode, matte, flows), matte)
    picture = out / 'red.mp4'
    high.output(picture, result, 10)
    checks = high.examine(out, original, result, matte, protected,
                          control_title='Native H3 before joint edit', candidate_title='Native H3 joint latent edit')
    ref.dump(out / 'lineage.json', {
        'route': 'native_h3_separate_warm_reflection_and_lower_panel_deltas',
        'master_sha256': before['master_sha256'], 'prior_native_lineage_sha256': native_proof_sha,
        'prior_rank_three': before['backbone_coated_weight_intervention'], 'prior_native_lora': before['native_lora'],
        'warm_lineage_sha256': ref.digest(warm / 'lineage.json'), 'door_lineage_sha256': ref.digest(shadow / 'lineage.json'),
        'warm_multiplier': shoulder_gain, 'door_multiplier': door_gain, 'new_original_vae_decode': receipt,
        'selected_picture_sha256': ref.digest(picture), 'resized_control_sha256': ref.digest(control),
        'candidate_latent_sha256': ref.digest(latent), 'h3_direct_used_as_input': False,
        'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'unchanged_production_processes': state(worker)['pids'] == pids,
        'checks': checks,
    })
    if not load(out / 'lineage.json')['unchanged_production_processes']:
        raise RuntimeError('A resident H3 process changed during the research run')
    print(json.dumps({'decode_seconds': receipt['seconds'], 'checks': checks}), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-merge')
    cli.add_argument('--worker', type=int, choices=(2, 3, 4), default=3)
    cli.add_argument('--shoulder', type=float, default=1.0)
    cli.add_argument('--door', type=float, default=1.0)
    args = cli.parse_args()
    if not 0.0 < args.shoulder <= 2.0 or not 0.0 < args.door <= 1.5:
        cli.error('Use shoulder gain in (0, 2] and door gain in (0, 1.5]')
    cv2.setNumThreads(2)
    main(args.out.resolve(), args.worker, args.shoulder, args.door)
