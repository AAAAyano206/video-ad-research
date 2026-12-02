"""Redistribute a measured clearcoat direction spatially in the existing H3 latent."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent
from highres_merge import checked, load
from native_vae_budget import bounded_vae, state, stock_budget

WORK, REF = high.WORK.parent, high.ref


def redistribution(direction, gate):
    """Blur only inside the paint and conserve each latent channel's signed mass."""
    if direction.shape != high.LATENT_SHAPE or gate.shape != direction.shape[2:] or not np.isfinite(direction).all():
        raise ValueError('The paint projection does not match the actual H3 latent grid')
    residual = np.zeros_like(direction)
    for i, region in enumerate(gate):
        weight = float(region.sum())
        if weight < .01:
            continue
        field = np.moveaxis(direction[0, :, i], 0, -1)
        denominator = cv2.GaussianBlur(region, (0, 0), 1.25)
        average = cv2.GaussianBlur(field * region[..., None], (0, 0), 1.25)
        average /= np.maximum(denominator[..., None], 1e-5)
        delta = region[..., None] * (average - field)
        delta -= region[..., None] * (np.sum(delta, axis=(0, 1), dtype=np.float64) / weight)
        residual[0, :, i] = np.moveaxis(delta, -1, 0)
    material_norm = float(np.linalg.norm(direction * gate[None, None]))
    residual_norm = float(np.linalg.norm(residual))
    residual *= np.float32(min(1., .35 * material_norm / max(residual_norm, 1e-12)))
    if not np.any(residual) or not np.isfinite(residual).all() or np.any(residual[np.broadcast_to(gate == 0, residual.shape)]):
        raise ValueError('No well-defined, paint-confined reflection redistribution resulted')
    return residual, material_norm


def warmth_width(frame, support):
    rgb = frame.astype(np.float32)
    warmth = np.maximum(rgb[..., 1] - rgb[..., 2] - 2., 0.) * (support > .25) * (rgb[..., 0] > 38.)
    rows = np.cumsum(warmth, axis=0)
    whole = rows[-1]
    columns = whole >= 14.
    if np.count_nonzero(columns) < 8:
        return None
    start = (rows[:, columns] >= .20 * whole[columns]).argmax(axis=0)
    finish = (rows[:, columns] >= .80 * whole[columns]).argmax(axis=0)
    return float(np.median(finish - start))


def run(out, base, donor, worker):
    out.mkdir(parents=True, exist_ok=True)
    proof = load(base / 'lineage.json')
    bank = load(donor / 'lineage.json')
    guide = load(donor / 'references/receipt.json')
    if proof['master_sha256'] != bank['master_sha256'] or guide['independent_h3_used_as_input']:
        raise ValueError('The reflection donor must be registered to this same silver mother')
    control = checked(base / 'red.mp4', proof['selected_picture_sha256'])
    anchor_file = checked(base / 'edited.latent', proof['video_latent_sha256'])
    raw_control = checked(base / 'decoded/hero.mp4', proof['edited_decode']['output_sha256'])
    bank_codes = [checked(donor / name / 'code.latent', bank['vae_encodes'][name]['output_sha256'])
                  for name in ('neutral', 'transport')]
    anchor = high.prior.masked.read_tensor(anchor_file)
    neutral, reflected = (high.prior.masked.read_tensor(path) for path in bank_codes)
    if any(x.shape != high.LATENT_SHAPE for x in (anchor, neutral, reflected)):
        raise ValueError('Stored native H3 encodes differ in geometry')
    directions = reflected - neutral

    with np.load(checked(donor / 'references/transport-fields.npz', guide['reflection_fields_sha256']), allow_pickle=False) as masks:
        body = masks['support'].astype(np.float32)
    shape_info = load(high.prior.WORK / 'guides.json')
    use = checked(high.prior.WORK / 'guided-fields.npz', shape_info['tracked_fields_sha256'])
    with np.load(use, allow_pickle=False) as fields:
        protected = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in fields['rear_guard']]) > 0
        paint = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in fields['alpha']])
    stencil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
    matte = np.stack([cv2.dilate(frame, stencil) for frame in body]) * REF.smoothstep(paint, .10, .60)
    matte[protected] = 0
    sample = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(anchor.shape[2])]
    gate = np.stack([cv2.resize(matte[i], (anchor.shape[4], anchor.shape[3]), interpolation=cv2.INTER_AREA) for i in sample])
    refined, input_norm = redistribution(directions, gate)
    edited = anchor + np.float32(.70) * refined
    fixed = np.broadcast_to(gate == 0, edited.shape)
    group_mass = np.max(np.abs(refined.sum(axis=(3, 4), dtype=np.float64)))
    if not np.array_equal(edited[fixed], anchor[fixed]) or group_mass > 1e-5:
        raise ValueError('The local reflection redistribution lost its edit lock or signed mass')

    latent = out / 'edited.latent'
    save_latent(latent, edited)
    pids = state(worker)['pids']
    raw_after, decode = bounded_vae('decode', latent, out / 'decoded', worker, pids, stock_budget())
    raw_delta = high.read(raw_after).astype(np.float32) - high.read(raw_control)
    flow = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    before = high.read(control)
    result = high.prior.base.compose(before, REF.stabilize_difference(raw_delta, matte, flow), matte)
    output = out / 'red.mp4'
    (out / 'control.mp4').write_bytes(control.read_bytes())
    high.output(output, result, 10)
    checks = high.examine(out, before, result, matte, protected,
                          control_title='Geometry-guided H3', candidate_title='Redistributed clearcoat latent')
    checks['raw_decode_outside_paint_abs_rgb_p95'] = float(np.percentile(np.abs(raw_delta[paint == 0]), 95))
    encoded = high.read(output)
    probe = {'indices': [64, 104, 134], 'width_before_px': [], 'width_after_px': []}
    for i in probe['indices']:
        probe['width_before_px'].append(warmth_width(before[i], matte[i]))
        probe['width_after_px'].append(warmth_width(encoded[i], matte[i]))
    REF.dump(out / 'lineage.json', {
        'route': 'mass_conserving_spatial_reflection_diffusion_in_original_h3_latent',
        'master_sha256': proof['master_sha256'], 'prior_rank_three': proof['prior_reflection_rank_three'],
        'base_lineage_sha256': REF.digest(base / 'lineage.json'), 'material_lineage_sha256': REF.digest(donor / 'lineage.json'),
        'guide_fields_sha256': guide['reflection_fields_sha256'], 'original_material_direction_l2': input_norm,
        'signed_diffusion_l2': float(np.linalg.norm(refined)), 'max_abs_signed_sum_per_time_channel': float(group_mass),
        'actual_vae_decode': decode, 'selected_picture_sha256': REF.digest(output),
        'resized_control_sha256': REF.digest(control), 'candidate_latent_sha256': REF.digest(latent),
        'paint_checks': checks, 'warm_reflection_probe': probe, 'h3_direct_used_as_input': False,
        'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'new_vae_encodes': 0,
    })
    print(probe, checks, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-diffusion')
    cli.add_argument('--base', type=Path, default=WORK / 'highres-normal/gain-0.86')
    cli.add_argument('--donor', type=Path, default=WORK / 'highres-transport')
    cli.add_argument('--worker', type=int, choices=(2, 3, 4), default=2)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.base.resolve(), args.donor.resolve(), args.worker)
