"""Stabilize panel chroma without removing the actual Ref2VA luma detail."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from highres_merge import checked, load
from material_target import tracking

WORK, REF = high.WORK.parent, high.ref
RED = np.array([1., -.5, -.5], np.float32)
CHROMA = RED - RED @ REF.LUMA
CHROMA /= CHROMA @ RED


def fields(alpha, hood, door):
    def projected(data):
        return np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in data])

    front = REF.smoothstep(projected(hood), .48, .85)
    side = REF.smoothstep(projected(door), .40, .83) * (1. - front)
    return [alpha * front, alpha * side]


def stabilize(before, delta, panel, amount):
    signed = delta @ RED
    measured = np.array([np.median(value[m > .45]) if np.count_nonzero(m > .45) > 16 else np.nan
                         for value, m in zip(signed, panel, strict=True)], np.float32)
    clean = np.isfinite(measured)
    if not np.any(clean):
        raise ValueError('There is no stable source pose in the selected paint panel')
    measured = np.interp(np.arange(len(panel)), np.flatnonzero(clean), measured[clean])
    window = np.array([1., 2., 3., 4., 5., 4., 3., 2., 1.], np.float32)
    gentle = np.convolve(np.pad(measured, 4, mode='edge'), window / window.sum(), mode='valid')
    step = np.clip(gentle - measured, -3., 3.).astype(np.float32)
    y = before @ REF.LUMA
    gate = panel * (1. - REF.smoothstep(y, 94., 142.))
    change = (amount * step[:, None, None] * gate)[..., None] * CHROMA
    return change, {'raw_p95': float(np.percentile(np.abs(np.diff(measured, n=2)), 95)),
                    'smooth_p95': float(np.percentile(np.abs(np.diff(gentle, n=2)), 95)),
                    'largest_chroma_shift': float(np.max(np.abs(change @ RED))),
                    'largest_luma_shift_before_rounding': float(np.max(np.abs(change @ REF.LUMA)))}


def run(out, ref2, base):
    out.mkdir(parents=True, exist_ok=True)
    sample = load(ref2 / 'lineage.json')
    foundation = load(base / 'lineage.json')
    if (sample['backbone_clearcoat_receipt_sha256'] != REF.digest(base / 'lineage.json')
            or sample['h3_direct_used_as_input'] is not False):
        raise ValueError('Ref2VA edit and its paint baseline are from different same-shot cases')
    start = high.read(checked(base / 'red.mp4', foundation['selected_picture_sha256']))
    base_decode = checked(base / 'decoded/hero.mp4', sample['matched_source_decode']['output_sha256'])
    after_decode = checked(ref2 / 'paired-decode/hero.mp4', sample['actual_original_vae_decode']['output_sha256'])
    before = checked(ref2 / 'red.mp4', sample['selected_picture_sha256'])
    with np.load(high.prior.WORK / 'guided-fields.npz', allow_pickle=False) as z:
        matte = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in z['alpha']])
        protected = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in z['rear_guard']]) > 0
    matte[protected] = 0
    silver, _, hood, _, door, _, _, _, _ = tracking.source_state()
    flows = high.ResizedFlow(REF.flow_maps(silver))
    raw = high.read(after_decode).astype(np.float32) - high.read(base_decode)
    blended = REF.stabilize_difference(raw, matte, flows) * np.float32(sample['local_mix_strength'])
    reference = high.prior.base.compose(start, blended, matte)
    replay = out / 'replay.mp4'
    high.output(replay, reference, 10)
    checked(replay, sample['selected_picture_sha256'])
    contributions = [stabilize(reference, blended * matte[..., None], panel, .82) for panel in fields(matte, hood, door)]
    color_correction = contributions[0][0] + contributions[1][0]
    for label, coverage in (('balanced', .84), ('full', 1.0)):
        lane = out / label
        lane.mkdir(exist_ok=True)
        result = high.prior.base.compose(start, coverage * (blended + color_correction), matte)
        control, edited = lane / 'control.mp4', lane / 'red.mp4'
        control.write_bytes(before.read_bytes())
        high.output(edited, result, 10)
        checks = high.examine(lane, reference, result, matte, protected,
                              control_title='Native continuous Ref2VA', candidate_title='Panel chroma stabilized')
        REF.dump(lane / 'lineage.json', {
            'route': 'temporally_stabilize_original_ref2va_chroma_only', 'master_sha256': sample['master_sha256'],
            'ref2va_lineage_sha256': REF.digest(ref2 / 'lineage.json'), 'prior_rank_three': sample['prior_rank_three'],
            'retained_ref2va_mix': coverage, 'checks': checks, 'panel_chroma_correction': [v[1] for v in contributions],
            'selected_picture_sha256': REF.digest(edited), 'resized_control_sha256': REF.digest(control),
            'h3_direct_used_as_input': False, 'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'new_vae_decodes': 0,
        })


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ref2', type=Path, default=WORK / 'highres-ref2va')
    cli.add_argument('--base', type=Path, default=WORK / 'highres-clearcoat/gain-0.86-rank3')
    cli.add_argument('--out', type=Path, default=WORK / 'highres-chroma')
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.ref2.resolve(), args.base.resolve())
