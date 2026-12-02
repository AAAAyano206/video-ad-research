"""Follow real car motion while stabilizing the wide-reflection latent delta."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent
from highres_merge import checked, load
from highres_shadow import state, vae

sys.path.insert(0, str(high.prior.ROOT / 'research/paint-b-band'))
from run_band import mapping

WORK, REF = high.WORK.parent, high.ref


def track_delta(delta, times, flows):
    editable = np.any(delta != 0, axis=1)[0].astype(np.float32)
    cells = np.moveaxis(delta[0], 0, -1)
    aligned = np.zeros_like(cells)
    y, x = np.indices(cells.shape[1:3], dtype=np.float32)
    for i, current in enumerate(cells):
        total, weight = current.copy(), np.ones(current.shape[:2], np.float32)
        for j in range(max(0, i - 2), min(len(times), i + 3)):
            if times[i] == times[j]:
                continue
            mx, my, confident = mapping(times[i], times[j], y, x, flows, (16., 16.))
            neighbors = cv2.remap(editable[j], mx, my, cv2.INTER_LINEAR)
            matched = confident * neighbors * editable[i] * (.72 if abs(i - j) == 1 else .30)
            moved = cv2.remap(cells[j], mx, my, cv2.INTER_LINEAR)
            total += moved * matched[..., None]
            weight += matched
        aligned[i] = total / weight[..., None]
    return np.moveaxis(aligned, -1, 0)[None]


def run(out, source, target, worker):
    out.mkdir(parents=True, exist_ok=True)
    native = load(high.WORK / 'lineage.json')
    wide = load(source / 'lineage.json')
    recipe = load(target / 'receipt.json')
    if (wide['prior_native_lineage_sha256'] != REF.digest(high.WORK / 'lineage.json')
            or wide['reference_recipe_sha256'] != REF.digest(target / 'receipt.json')):
        raise ValueError('A rank-three reflection edit and a matching master are required')
    varied_latent = checked(source / 'edited.latent', wide['candidate_latent_sha256'])
    source_latent = checked(high.WORK / 'edited.latent', native['native_original_decode']['input_sha256'])
    source_raw = checked(high.WORK / 'paired-decode/hero.mp4', native['native_original_decode']['output_sha256'])
    source_low = checked(high.WORK / 'initial/hero.mp4', native['native_control_decode']['output_sha256'])
    wide_video = checked(source / 'red.mp4', wide['selected_picture_sha256'])
    original = high.prior.masked.read_tensor(source_latent)
    difference = high.prior.masked.read_tensor(varied_latent) - original
    times = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(high.LATENT_SHAPE[2])]
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    smooth = track_delta(difference, times, flows)
    if np.allclose(smooth, difference):
        raise ValueError('Tracked latent contrast did not alter the source edit')

    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, start, paint, protected, _, _, _ = high.setup(replay, high.COATED)
    start_rgb = high.read(source_raw).astype(np.float32)
    rgb = high.prior.base.compose(start, REF.stabilize_difference(start_rgb - high.read(source_low), paint, flows), paint)
    control_native = out / 'native-control.mp4'
    high.output(control_native, rgb, 10)
    checked(control_native, native['selected_picture_sha256'])
    with np.load(checked(target / 'masks.npz', recipe['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        tracked = fields['reflection'].astype(np.float32)
    alpha = REF.smoothstep(tracked, .025, .22) * REF.smoothstep(paint, .12, .61)
    alpha[protected] = 0
    taper = .75 + .22 * REF.smoothstep(np.array(times, np.float32), 29., 108.)
    pids = state(worker)['pids']
    for label, mix, curve in (('aligned', .67, np.ones_like(taper)), ('tapered', .67, taper)):
        lane = out / label
        lane.mkdir(exist_ok=True)
        direction = ((1. - mix) * difference + mix * smooth) * curve[None, None, :, None, None]
        edited = original + direction
        locked = np.broadcast_to(np.all(difference == 0, axis=1, keepdims=True), edited.shape)
        if not np.array_equal(edited[locked], original[locked]):
            raise ValueError('Temporal transfer changed the latent outside the original editable cells')
        latent = lane / 'edited.latent'
        save_latent(latent, edited)
        raw, receipt = vae('decode', latent, lane / 'decoded', worker, pids)
        delta = high.read(raw).astype(np.float32) - start_rgb
        revised = high.prior.base.compose(rgb, REF.stabilize_difference(delta, alpha, flows), alpha)
        control, picture = lane / 'control.mp4', lane / 'red.mp4'
        control.write_bytes(control_native.read_bytes())
        high.output(picture, revised, 10)
        checks = high.examine(lane, rgb, revised, alpha, protected,
                              control_title='Native H3 before wide reflection', candidate_title='Wide reflection stabilized in tracked latent')
        if state(worker)['pids'] != pids:
            raise RuntimeError('A resident H3 process changed during the temporal transfer')
        REF.dump(lane / 'lineage.json', {
            'route': 'wide_reflection_motion_aligned_existing_h3_latent', 'master_sha256': native['master_sha256'],
            'original_wide_reflection_lineage_sha256': REF.digest(source / 'lineage.json'),
            'original_wide_picture_sha256': REF.digest(wide_video), 'prior_rank_three': wide['added_reflection_weight_intervention'],
            'latent_motion_blend': mix, 'per_latent_time_scale': curve.tolist(), 'decode': receipt, 'checks': checks,
            'h3_direct_used_as_input': False, 'new_text_to_video_calls': 0, 'new_main_model_steps': 0,
            'selected_picture_sha256': REF.digest(picture), 'resized_control_sha256': REF.digest(control),
        })
        print(f'{label} original H3 VAE decode: {receipt["seconds"]} s', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-temporal')
    cli.add_argument('--source', type=Path, default=WORK / 'highres-reflection/gain-0.90-rank3')
    cli.add_argument('--target', type=Path, default=WORK / 'highres-reflection-source')
    cli.add_argument('--worker', type=int, choices=(2, 3, 4), default=4)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.source.resolve(), args.target.resolve(), args.worker)
