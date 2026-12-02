"""Ablate a tracked wide reflection written into the original H3 video latent."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent
from highres_merge import checked, load
from highres_shadow import state, vae
from material_latent import intervention

WORK = high.WORK.parent
ref = high.ref


def prepare(out, source, worker, pids):
    native = high.WORK
    proof = load(native / 'lineage.json')
    input_record = load(source / 'receipt.json')
    if (proof['selected_picture_sha256'] != input_record['native_source_sha256']
            or proof['master_sha256'] != input_record['master_sha256']
            or input_record['h3_direct_used_as_input'] is not False):
        raise ValueError('A matched same-shot reference with no independent generation input is required')
    raw = checked(native / 'paired-decode/hero.mp4', proof['native_original_decode']['output_sha256'])
    initial = checked(native / 'initial/hero.mp4', proof['native_control_decode']['output_sha256'])
    latent = checked(native / 'edited.latent', proof['native_original_decode']['input_sha256'])
    with np.load(checked(source / 'masks.npz', input_record['pre_encode_mask_sha256']), allow_pickle=False) as packs:
        reflection = packs['reflection'].astype(np.float32)
    if reflection.shape != (high.N, high.H, high.W) or not np.isfinite(reflection).all() or reflection.max() > 1 or reflection.min() < 0:
        raise ValueError('Invalid tracked reflection support')

    codes, encodes = {}, {}
    for name in ('neutral', 'reflection'):
        target = checked(source / (name + '.mp4'), input_record['reference_sha256s'][name])
        code, encodes[name] = vae('encode', target, out / 'encodes' / name, worker, pids)
        codes[name] = high.prior.masked.read_tensor(code)
        print(f'{name} encode: {encodes[name]["seconds"]:.3f} s', flush=True)

    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, canvas, paint, protected, _, _, _ = high.setup(replay, high.COATED)
    original_raw = high.read(raw).astype(np.float32)
    flows = high.ResizedFlow(ref.flow_maps(ref.read_rgb(high.prior.base.MASTER)))
    residual = ref.stabilize_difference(original_raw - high.read(initial), paint, flows)
    original = high.prior.base.compose(canvas, residual, paint)
    control = out / 'control.mp4'
    high.output(control, original, 10)
    checked(control, proof['selected_picture_sha256'])

    # Use the support of the tracked input, with a soft edge, without reusing
    # the reference's inner color alpha as a second strong attenuation.
    render = ref.smoothstep(reflection, .025, .22) * ref.smoothstep(paint, .12, .61)
    render[protected] = 0
    time_slots = [min(high.N - 1, 17 * (i // 5) + 4 * (i % 5)) for i in range(high.LATENT_SHAPE[2])]
    receptive = [cv2.dilate(render[i], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) for i in time_slots]
    pooled = np.stack([cv2.resize(frame, (high.W // 16, high.H // 16), interpolation=cv2.INTER_AREA) for frame in receptive])
    gate = ref.smoothstep(pooled, .025, .45)[None, None]
    anchor = high.prior.masked.read_tensor(latent)
    direction = gate * (codes['reflection'] - codes['neutral'])
    if not np.any(direction):
        raise ValueError('No edit direction reached the target latent cells')
    return original, original_raw, flows, protected, render, anchor, direction, gate, proof, encodes, control


def run(out, source, worker, gains, test_weight):
    out.mkdir(parents=True, exist_ok=True)
    pids = state(worker)['pids']
    original, original_raw, flows, protected, matte, anchor, direction, gate, proof, encodes, control = prepare(out, source, worker, pids)
    inactive = direction == 0
    reference = high.read(source / 'reflection.mp4').astype(np.float32)
    select = matte[134] > .65
    old_frame = original[134].astype(np.float32)
    cases = [(gain, False) for gain in gains]
    if test_weight:
        layer = ref.projection(ref.PREVIOUS / 'tight')
        cases.append((gains[0], True))
    for gain, weighted in cases:
        variant = out / (f'gain-{gain:.2f}' + ('-rank3' if weighted else ''))
        variant.mkdir(exist_ok=True)
        latent = variant / 'edited.latent'
        edited = anchor + np.float32(gain) * direction
        if not np.array_equal(edited[inactive], anchor[inactive]):
            raise ValueError('A transfer escaped the original latent support')
        weight_proof = None
        if weighted:
            target = anchor + np.float32(gain + .30) * direction
            edited, weight_proof = intervention(edited, target, gate, layer)
            protected_cells = np.broadcast_to(gate == 0, edited.shape)
            if not np.array_equal(edited[protected_cells], anchor[protected_cells]):
                raise ValueError('An isolated rank-three update escaped the edit cells')
        save_latent(latent, edited)
        new, decode = vae('decode', latent, variant / 'decoded', worker, pids)
        chroma_luma_delta = high.read(new).astype(np.float32) - original_raw
        filtered = ref.stabilize_difference(chroma_luma_delta, matte, flows)
        result = high.prior.base.compose(original, filtered, matte)
        picture = variant / 'red.mp4'
        high.output(picture, result, 10)
        dst_control = variant / 'control.mp4'
        dst_control.write_bytes(control.read_bytes())
        checks = high.examine(variant, original, result, matte, protected,
                              control_title='Native H3 before wide reflection', candidate_title='Latent wide reflection')
        new_frame = high.read(picture)[134].astype(np.float32)
        target = reference[134]
        checks['frame134_strong_support_pixels'] = int(select.sum())
        for name, frame in (('before', old_frame), ('after', new_frame), ('target', target)):
            rgb = frame[select]
            checks[f'frame134_{name}_median_green_minus_blue'] = float(np.median(rgb[:, 1] - rgb[:, 2]))
            checks[f'frame134_{name}_luma_p10_p50_p90'] = np.percentile(rgb @ ref.LUMA, (10, 50, 90)).round(3).tolist()
        if state(worker)['pids'] != pids:
            raise RuntimeError('Resident worker process IDs changed during the research')
        record = {
            'route': 'true_native_h3_latent_wide_reflection_transport', 'gain': gain,
            'master_sha256': proof['master_sha256'], 'prior_native_lineage_sha256': ref.digest(high.WORK / 'lineage.json'),
            'reference_recipe_sha256': ref.digest(source / 'receipt.json'), 'prior_rank_three': proof['backbone_coated_weight_intervention'],
            'prior_native_lora': proof['native_lora'], 'added_reflection_weight_intervention': weight_proof,
            'encodes': encodes, 'decode': decode, 'checks': checks,
            'candidate_latent_sha256': ref.digest(latent), 'selected_picture_sha256': ref.digest(picture),
            'resized_control_sha256': ref.digest(dst_control), 'h3_direct_used_as_input': False,
            'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'resident_processes_unchanged': True,
        }
        ref.dump(variant / 'lineage.json', record)
        print(f'{variant.name}: {checks}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-reflection')
    cli.add_argument('--source', type=Path, default=WORK / 'highres-reflection-source')
    cli.add_argument('--worker', type=int, choices=(2, 3, 4), default=4)
    cli.add_argument('--gains', type=float, nargs='+', default=(.90, 1.40))
    cli.add_argument('--test-weight', action='store_true', help='Also isolate and measure a reflection-specific rank-three update')
    args = cli.parse_args()
    if any(not 0. < gain <= 1.7 for gain in args.gains):
        cli.error('Reflection gain must be in (0, 1.7]')
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.source.resolve(), args.worker, args.gains, args.test_weight)
