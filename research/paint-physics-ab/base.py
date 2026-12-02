"""Recover the existing red trial before its first video encoding."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/paint-realism-review'))
import material_transfer as transfer

ref = transfer.ref
BASELINE = ROOT/'.runtime/paint-realism-review/reflection-transfer'
SETTLED = transfer.SETTLED/'red'
MASTER = transfer.MASTER
OUT = ROOT/'.runtime/paint-physics-ab'


def validated_baseline():
    record = json.loads((BASELINE/'lineage.json').read_text())
    files = [(MASTER, record['master_sha256']),
             (BASELINE/'appearance-reference.mp4', record['reference_encode']['input_sha256']),
             (BASELINE/'code.latent', record['reference_encode']['output_sha256']),
             (BASELINE/'edited.latent', record['edited_decode']['input_sha256']),
             (BASELINE/'hero.mp4', record['edited_decode']['output_sha256']),
             (BASELINE/'red.mp4', record['selected_picture_sha256'])]
    if any(ref.digest(path) != expected for path,expected in files):
        raise ValueError('The bound input lineage changed on disk')
    if record.get('field_mode') != 'reflection_residual_with_shared_pigment':
        raise ValueError('The A/B requires the latest red trial as the shared baseline')
    return record


def state():
    cv2.setNumThreads(2)
    validated_baseline()
    frames, coverage, hood, shoulder, door, car, core, mattes, _ = transfer.source_state()
    old_scope = ref.smoothstep(coverage,.50,.93)*ref.smoothstep(np.maximum.reduce((hood,shoulder,door)),.26,.58)
    old_scope = np.stack([ref.gaussian(mask,1.2) for mask in old_scope])*coverage
    traced = np.maximum.reduce([mattes[k] for k in ref.PAINT_KEYS])
    protect = (1.-ref.smoothstep(core,.05,.55))*(1.-ref.smoothstep(traced,.10,.55))*car
    old_scope *= protect
    paint = ref.smoothstep(coverage,.32,.83)*protect
    surface = np.maximum(old_scope,.68*paint)
    flow = ref.flow_maps(frames)
    old_raw = ref.read_rgb(SETTLED/'hero.mp4').astype(np.float32)
    initial = transfer.reconstruct(frames,coverage,(hood,shoulder,door),core,car,mattes,old_raw,flow)
    baseline_decode = ref.read_rgb(BASELINE/'hero.mp4').astype(np.float32)
    delta = ref.stabilize_difference(baseline_decode-old_raw,surface,flow)
    baseline_rgb = np.rint(np.clip(initial+np.minimum(1.,1.6*surface)[...,None]*delta,0,255)).astype(np.uint8)
    return frames, baseline_rgb, baseline_decode, core, paint, flow


def compose(old, change, matte):
    """Apply a difference where admitted while keeping all other pixels exact."""
    composed = np.rint(np.clip(old+matte[...,None]*change,0,255)).astype(np.uint8)
    if np.any(composed[matte==0] != old[matte==0]):
        raise ArithmeticError('Source changed outside the source-derived matte')
    return composed


if __name__ == '__main__':
    _, picture, _, _, _, _ = state()
    target = OUT/'baseline-reconstructed.mp4'
    ref.encode(target,picture)
    rebuilt = ref.digest(target)
    saved = validated_baseline()['selected_picture_sha256']
    if saved != rebuilt:
        raise ValueError(f'Rebuild was not bit-exact: {rebuilt} != {saved}')
    print('Bit-exact red reference before Hypit:', rebuilt)
