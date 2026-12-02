"""Fit bounded private decoder LayerScale responses to a frozen same-shot HDRI cue."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
import highres_layerscale as trial
from material_target import codec

OUT = trial.OUT / 'hdri-fit'
TARGET = trial.WORK / 'highres-hdri-source'
REF = high.ref
BLOCKS = (32, 33, 34, 35)
CENTERS = (64, 104, 134)
WINDOW = 5
MINIMUM_IMPROVEMENT = .05


def baseline_pair(latent, archived):
    path = trial.OUT / 'baseline-equivalence.json'
    value = json.loads(path.read_bytes())
    saved = trial.OUT / 'baseline/decoded.mp4'
    if (not value['identical_decoded_RGB'] or value['source_sha256'] != REF.digest(latent)
            or value['old_decoded_mp4_sha256'] != REF.digest(archived)
            or value['new_decoded_mp4_sha256'] != REF.digest(saved)):
        raise ValueError('Fit needs the verified original-H3 decoded RGB before weight changes')
    return saved, value


def target_inputs(folder, lineage):
    receipt = json.loads((folder / 'receipt.json').read_bytes())
    masks = folder / 'masks.npz'
    target = (folder / 'neutral.mp4', folder / 'normal.mp4')
    if (receipt['master_sha256'] != lineage['master_sha256'] or receipt['h3_direct_used_as_input']
            or receipt['native_source_sha256'] != lineage['selected_picture_sha256']
            or receipt['native_lineage_sha256'] != REF.digest(trial.BASE / 'lineage.json')
            or REF.digest(masks) != receipt['pre_encode_mask_sha256']
            or any(REF.digest(p) != receipt['reference_sha256s'][p.stem] for p in target)):
        raise ValueError('The matched HDRI target, geometry or source fingerprint does not match')
    with np.load(masks, allow_pickle=False) as z:
        mask = z['normal'].astype(np.float32)
    if mask.shape != (high.N, high.H, high.W) or not np.isfinite(mask).all():
        raise ValueError('Unexpected same-source HDRI guidance mask')
    wanted = (high.read(target[1]).astype(np.float32) - high.read(target[0])) @ REF.LUMA
    return wanted, mask, receipt


def permitted_scope(mask, master):
    fields = high.prior.WORK / 'guided-fields.npz'
    info = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    if info['master_sha256'] != master or info['tracked_fields_sha256'] != REF.digest(fields):
        raise ValueError('Final composite scope is from a different silver source')
    with np.load(fields, allow_pickle=False) as source:
        alpha = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in source['alpha']])
        rear = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in source['rear_guard']]) > 0
    alpha[rear] = 0.
    return alpha * REF.smoothstep(mask, .035, .42), rear


def clip_luma_response(candidate, reference, alpha, flow):
    before = reference.astype(np.float32)
    offset = high.read(candidate).astype(np.float32) - before
    stable = REF.stabilize_difference(offset, alpha, flow)
    return (stable @ REF.LUMA) * alpha


def samples(inputs, target, score, frames, budget):
    frame_weights, response_rows, target_rows = [], [], []
    for i in frames:
        choice = np.flatnonzero(score[i])
        if not len(choice):
            continue
        if len(choice) > budget:
            choice = choice[np.linspace(0, len(choice) - 1, budget, dtype=int)]
        response_rows.append(np.stack([v[i].ravel()[choice] for v in inputs], axis=1))
        target_rows.append(target[i].ravel()[choice])
        frame_weights.append(np.full(len(choice), 1. / len(choice), dtype=np.float64))
    if not response_rows:
        raise ValueError('No supported HDRI pixels in one of the fitting splits')
    row_values = (np.concatenate(batch).astype(np.float64) for batch in (response_rows, target_rows, frame_weights))
    return tuple(row_values)


def box_ridge(x, y, weights):
    weights = weights / weights.sum()
    gram, target = x.T @ (weights[:, None] * x), x.T @ (weights * y)
    penalty = .02 * max(1e-8, np.trace(gram) / x.shape[1])
    quadratic = gram + penalty * np.eye(x.shape[1])
    loss, result = np.inf, None
    for status in product((-1, 0, 1), repeat=x.shape[1]):
        assignment = np.asarray(status, dtype=np.float64)
        fixed, free = assignment != 0, assignment == 0
        if np.any(free):
            drive = target[free] - quadratic[np.ix_(free, fixed)] @ assignment[fixed]
            assignment[free] = np.linalg.solve(quadratic[np.ix_(free, free)], drive)
        if np.any(np.abs(assignment) > 1. + 1e-10):
            continue
        value = assignment @ quadratic @ assignment - 2 * target @ assignment
        if value < loss:
            loss, result = value, assignment
    if result is None:
        raise ArithmeticError('Fit cannot satisfy the ±5% bounds')
    return np.clip(result, -1., 1.), float(penalty)


def error(inputs, data, weights, coefficient):
    expected = float(np.average(data ** 2, weights=weights))
    residual = float(np.average((data - inputs @ coefficient) ** 2, weights=weights))
    return {'samples': int(len(data)), 'no_change_mse': expected, 'predicted_mse': residual,
            'relative_improvement': (expected - residual) / max(expected, 1e-9)}


def figure(out, wanted, predicted, control, area):
    im = Image.new('RGB', (1536, 685), '#eef3f6')
    draw = ImageDraw.Draw(im)
    font = codec.font
    draw.text((22, 10), '解码器权重响应拟合 · 留出时段', fill='#183b49', font=font(31, True))
    draw.text((22, 54), '真实 HDRI 目标与四个实测响应的拟合预测。中、右暖色代表增亮，蓝色代表压暗。',
              fill='#375467', font=font(18))
    for col, text in enumerate(('同母版原画', 'HDRI 期望亮度变化', '隔离权重拟合预测')):
        draw.text((22 + 500 * col, 89), text, fill='#183b49', font=font(20, True))
    bounds = json.loads(high.prior.STRUCTURE.read_bytes())['frame_observations']
    amplitudes = np.hstack([np.abs(wanted[i][area[i]]) for i in CENTERS])
    ceiling = max(1., float(np.percentile(amplitudes, 98)))
    for row, index in enumerate(CENTERS):
        box = tuple(round(x * 1.5) for x in bounds[index]['track_box'])
        pictures = [control[index]]
        for light in (wanted[index], predicted[index]):
            factor = np.where(area[index], np.clip(light / ceiling, -1., 1.), 0.)
            base = np.broadcast_to(np.array([234., 239., 243.], np.float32), (*factor.shape, 3)).copy()
            base += np.maximum(factor, 0.)[..., None] * np.array([18., -115., -190.], np.float32)
            base += np.maximum(-factor, 0.)[..., None] * np.array([-194., -116., -30.], np.float32)
            pictures.append(np.rint(np.clip(base, 0., 255.)).astype(np.uint8))
        for col, rgb in enumerate(pictures):
            preview = Image.fromarray(rgb).crop(box)
            scale = min(480 / preview.width, 150 / preview.height)
            preview = preview.resize((round(preview.width * scale), round(preview.height * scale)), Image.Resampling.LANCZOS)
            im.paste(preview, (22 + col * 500, 117 + row * 183))
        draw.text((22, 273 + row * 183), f'{index / 24:.2f} 秒', fill='#375467', font=font(16))
    im.save(out, quality=94, subsampling=0)


def run(out, references):
    lineage, latent, archived = trial.bind()
    baseline, original = baseline_pair(latent, archived)
    wanted, normal, cue = target_inputs(references, lineage)
    scope, rear = permitted_scope(normal, cue['master_sha256'])
    flow = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    before = high.read(baseline)
    response, traces = [], {}
    for block in BLOCKS:
        folder = out / f'block-{block}'
        decode, proof = trial.local_decode(folder, latent, 1., {block: 1.05})
        entries = proof['private_weight_deltas']
        if (len(entries) != 1 or entries[0]['key'] != f'decoder.transformer_blocks.{block}.scale1'
                or abs(entries[0]['relative_l2'] - .05) > 1e-5
                or proof['dtype'] != original['new_decode']['dtype'] or proof['codec'] != original['new_decode']['codec']):
            raise ArithmeticError('A measured response was not a matched one-block weight test')
        traces[str(block)] = REF.digest(folder / 'private-decode.json')
        response.append(clip_luma_response(decode, before, scope, flow))
        print(f'block {block} exact weight-only decode {proof["elapsed_seconds"]:.3f}s', flush=True)
    band_frames = {center: list(range(center - WINDOW, center + WINDOW + 1)) for center in CENTERS}
    all_held = {i for band in band_frames.values() for i in band}
    train_frames = [i for i in range(0, high.N, 2) if i not in all_held]
    score = (normal >= .18) & (scope > .22)
    train = samples(response, wanted, score, train_frames, 1024)
    coefficients, penalty = box_ridge(*train)
    identity = {center: error(*samples(response, wanted, score, rows, 8192), coefficients)
                for center, rows in band_frames.items()}
    held = error(*samples(response, wanted, score, sorted(all_held), 8192), coefficients)
    passes = (held['relative_improvement'] >= MINIMUM_IMPROVEMENT
              and all(band['relative_improvement'] >= -.01 for band in identity.values()))
    predicted = sum(scale * values for scale, values in zip(coefficients, response, strict=True))
    visual = out / 'heldout-target-response.jpg'
    base_frame = high.read(trial.BASE / 'red.mp4')
    figure(visual, wanted, predicted, base_frame, score)
    gains = {str(block): 1. + .05 * float(beta) for block, beta in zip(BLOCKS, coefficients, strict=True)}
    check = {'training': error(*train, coefficients), 'heldout_all': held, 'heldout_by_center': identity,
             'training_frame_indices': train_frames, 'heldout_frame_indices': sorted(all_held),
             'coefficient_per_single_positive_5pct_step': coefficients.tolist(), 'actual_proposed_layer_factors': gains,
             'stated_practical_minimum_relative_improvement': MINIMUM_IMPROVEMENT, 'ridge_penalty': penalty,
             'model': 'four measured luma response fields after source-tracked scope', 'passes_heldout_gate': passes,
             'master_sha256': cue['master_sha256'], 'latent_sha256': REF.digest(latent),
             'target_receipt_sha256': REF.digest(references / 'receipt.json'), 'single_block_private_decodes_sha256': traces,
             'figure_sha256': REF.digest(visual), 'new_text_to_video_calls': 0, 'h3_direct_used_as_input': False,
             'predicted_uniform_minus_same_heldout': error(*samples(response, wanted, score, sorted(all_held), 8192), -np.ones(4)),
             'predicted_uniform_plus_same_heldout': error(*samples(response, wanted, score, sorted(all_held), 8192), np.ones(4))}
    if passes:
        fitted = out / 'fitted'
        raw, proof = trial.local_decode(fitted, latent, 1., gains)
        observed = clip_luma_response(raw, before, scope, flow)
        check['actual_heldout_after_decode'] = error(*samples((observed,), wanted, score, sorted(all_held), 8192), np.ones(1))
        delta = high.read(raw).astype(np.float32) - before
        after = high.prior.base.compose(base_frame, REF.stabilize_difference(delta, scope, flow), scope)
        if np.any(after[rear] != base_frame[rear]):
            raise ValueError('Fitted paint edit changed the protected rear panel')
        high.output(fitted / 'control.mp4', base_frame, 10)
        high.output(fitted / 'red.mp4', after, 10)
        check['actual_candidate_check'] = high.examine(fitted, base_frame, after, scope, rear,
                                                        control_title='Frozen same-source baseline', candidate_title='Measured fitted VAE weights')
        check['actual_candidate_sha256'] = REF.digest(fitted / 'red.mp4')
        check['actual_fitted_weight_receipt_sha256'] = REF.digest(fitted / 'private-decode.json')
        check['actual_fitted_decode_seconds'] = proof['elapsed_seconds']
    REF.dump(out / 'fit.json', check)
    print(json.dumps({key: check[key] for key in ('training', 'heldout_all', 'heldout_by_center',
                     'actual_proposed_layer_factors', 'passes_heldout_gate')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--references', type=Path, default=TARGET)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.out.resolve(), args.references.resolve())
