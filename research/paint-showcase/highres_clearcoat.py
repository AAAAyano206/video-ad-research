"""Apply a new tracked material contrast target to the verified same-shot Hypit candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent
from highres_merge import checked, load
from highres_shadow import state, vae
from material_latent import intervention
from native_vae_budget import bounded_vae, stock_budget

WORK, REF = high.WORK.parent, high.ref


def run(out, source, target, worker, target_kind, use_stock_budget):
    out.mkdir(parents=True, exist_ok=True)
    prior = load(source / 'lineage.json')
    recipe = load(target / 'receipt.json')
    inherited_rank = (prior.get('rank_three_reflection_intervention') or prior.get('prior_rank_three')
                      or prior.get('prior_reflection_rank_three'))
    if (prior['master_sha256'] != recipe['master_sha256']
            or prior['selected_picture_sha256'] != recipe['native_source_sha256']
            or recipe['h3_direct_used_as_input'] is not False or not inherited_rank or inherited_rank['rank'] != 3):
        raise ValueError('The material target was not created from the frozen, same-shot candidate')
    picture = checked(source / 'red.mp4', prior['selected_picture_sha256'])
    original = high.read(picture)
    with np.load(checked(target / 'masks.npz', recipe['pre_encode_mask_sha256']), allow_pickle=False) as masks:
        support = masks[target_kind].astype(np.float32)
    if support.shape != (high.N, high.H, high.W) or not np.isfinite(support).all() or support.min() < 0 or support.max() > 1:
        raise ValueError('Unexpected shape or range for the tracked material field')
    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, _, paint, protected, _, _, _ = high.setup(replay, high.COATED)
    alpha = REF.smoothstep(support, .02, .24) * REF.smoothstep(paint, .11, .58)
    alpha[protected] = 0
    times = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(high.LATENT_SHAPE[2])]
    stencil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    pool = [cv2.resize(cv2.dilate(alpha[i], stencil), (high.W // 16, high.H // 16), interpolation=cv2.INTER_AREA) for i in times]
    gate = REF.smoothstep(np.stack(pool), .025, .44)[None, None]

    pids = state(worker)['pids']
    budget = stock_budget() if use_stock_budget else None

    def run_vae(operation, path, folder):
        if budget is not None:
            return bounded_vae(operation, path, folder, worker, pids, budget)
        return vae(operation, path, folder, worker, pids)

    latent_paths, codes, encodes = {}, {}, {}
    for name in ('neutral', target_kind):
        refpath = checked(target / f'{name}.mp4', recipe['reference_sha256s'][name])
        if budget is not None:
            header = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                             'stream=width,height,nb_frames', '-of', 'csv=p=0', str(refpath)], text=True, timeout=15)
            if header.strip() != f'{high.W},{high.H},158':
                raise ValueError('Reference shape differs from the verified tiled H3 VAE memory bound')
        latent_paths[name], encodes[name] = run_vae('encode', refpath, out / 'encodes' / name)
        codes[name] = high.prior.masked.read_tensor(latent_paths[name])
        print(f'{name} encode: {encodes[name]["seconds"]:.3f}s', flush=True)
    raw_control, control_receipt = run_vae('decode', latent_paths['neutral'], out / 'neutral-decode')
    neutral_rgb = high.read(raw_control).astype(np.float32)
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    diff = gate * (codes[target_kind] - codes['neutral'])
    anchor = codes['neutral']
    gain = .86
    weighted_target = anchor + np.float32(1.19) * diff
    fitted_layer = REF.projection(REF.PREVIOUS / 'tight')
    fixed = np.broadcast_to(gate == 0., anchor.shape)
    for weighted in (False, True):
        name = 'gain-0.86-rank3' if weighted else 'gain-0.86'
        lane = out / name
        lane.mkdir(exist_ok=True)
        latent = lane / 'edited.latent'
        edited = anchor + np.float32(gain) * diff
        weight_proof = None
        if weighted:
            edited, weight_proof = intervention(edited, weighted_target, gate, fitted_layer)
        if not np.array_equal(edited[fixed], anchor[fixed]):
            raise ValueError('A contrast change escaped the latent edit scope')
        save_latent(latent, edited)
        decoded, receipt = run_vae('decode', latent, lane / 'decoded')
        movement = REF.stabilize_difference(high.read(decoded).astype(np.float32) - neutral_rgb, alpha, flows)
        composed = high.prior.base.compose(original, movement, alpha)
        control, output = lane / 'control.mp4', lane / 'red.mp4'
        control.write_bytes(picture.read_bytes())
        high.output(output, composed, 10)
        measurements = high.examine(lane, original, composed, alpha, protected,
                                    control_title='Previous H3 clearcoat', candidate_title='H3 lower clearcoat depth')
        if state(worker)['pids'] != pids:
            raise RuntimeError('A resident H3 process changed during the paired clearcoat test')
        REF.dump(lane / 'lineage.json', {
            'route': 'original_h3_matched_native_clearcoat_contrast', 'reference_kind': target_kind,
            'master_sha256': prior['master_sha256'],
            'prior_clearcoat_lineage_sha256': REF.digest(source / 'lineage.json'), 'target_sha256': REF.digest(target / 'receipt.json'),
            'prior_reflection_rank_three': inherited_rank,
            'new_contrast_rank_three': weight_proof,
            'latent_gain': gain, 'encodes': encodes, 'neutral_matched_decode': control_receipt,
            'edited_decode': receipt, 'checks': measurements, 'h3_direct_used_as_input': False,
            'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'resident_processes_unchanged': True,
            'selected_picture_sha256': REF.digest(output), 'resized_control_sha256': REF.digest(control),
            'video_latent_sha256': REF.digest(latent),
        })
        print(f'{name} decode: {receipt["seconds"]:.3f}s; {measurements}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, default=WORK / 'highres-edge/gentle')
    cli.add_argument('--target', type=Path, default=WORK / 'highres-clearcoat-source')
    cli.add_argument('--out', type=Path, default=WORK / 'highres-clearcoat')
    cli.add_argument('--worker', type=int, choices=(2, 3, 4), default=4)
    cli.add_argument('--target-kind', choices=('clearcoat', 'normal', 'medium'), default='clearcoat')
    cli.add_argument('--stock-budget', action='store_true', help='Check the installed H3 VAE tiled memory estimator before dispatch')
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.source.resolve(), args.target.resolve(), args.worker, args.target_kind, args.stock_budget)
