"""Transport a donor's side-panel reflection profile onto the tracked silver geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
import material_target as material
from warm_target import ANCHORS, INSPIRATION, row_smooth, stabilize_warmth, warm_ridge

REF = high.ref
OUT = high.WORK.parent / 'highres-transport' / 'references'
TIMES = (36, 64, 104, 113, 134, 143)


def resize(field):
    return cv2.resize(field, (high.W, high.H), interpolation=cv2.INTER_LINEAR)


def masked_mean(field, gate, width):
    mass = REF.gaussian(gate, width)
    return np.divide(REF.gaussian(field * gate, width), mass,
                     out=field.copy(), where=mass > .045)


def centroid(score, y):
    mass = score.sum(axis=0)
    reliability = np.clip(mass / .22, 0., 1.)
    measured = (score * y).sum(axis=0) / np.maximum(mass, 1e-6)
    support = row_smooth(reliability, 3.25)
    center = row_smooth(measured * reliability, 3.25) / np.maximum(support, 1e-6)
    return center, support


def side_fields(silver, donor, hood, shoulder, door, paint, frame_index, x, y):
    # Relative offsets are transferred across the ridge. The actual ridge
    # positions and surfaces of the delivered image are owned by the mother.
    ridge = warm_ridge(silver, shoulder, paint, frame_index, y)
    source_y, source_conf = centroid(ridge ** 2, y)
    zone = REF.smoothstep(np.maximum(shoulder, door), .14, .55) * paint
    zone *= 1. - .72 * REF.smoothstep(hood, .25, .72)
    distance = y - source_y[None]
    around = np.exp(-.5 * (distance / 10.5) ** 2) * source_conf[None]
    r, g, b = np.moveaxis(donor, -1, 0)
    reflect = REF.gaussian(g - b, 1.35)
    donor_lum = donor @ REF.LUMA
    chroma = REF.smoothstep(r - b, 7., 27.) * REF.smoothstep(reflect, 0., 26.)
    plausible = zone * REF.smoothstep(r, 31., 68.) * (1. - REF.smoothstep(b - r, .5, 12.))
    donor_y, donor_conf = centroid((around * plausible * chroma) ** 2, y)
    shift = donor_conf * np.clip(donor_y - source_y, -9.5, 9.5)
    map_y = np.clip(y + shift[None], 0., y.shape[0] - 1).astype(np.float32)
    remap = lambda value: cv2.remap(value, x, map_y, cv2.INTER_LINEAR)
    local_gold = remap(masked_mean(np.maximum(reflect, 0.), plausible, 2.1))
    local_luma = remap(masked_mean(donor_lum, plausible, 2.3))
    baseline = masked_mean(local_luma, zone, 10.5)
    positive = REF.smoothstep(local_luma - baseline, .5, 17.)
    chromatic_weight = REF.smoothstep(local_gold, 2., 20.)
    upper = np.exp(-.5 * ((distance + .7) / 4.2) ** 2)
    bounce = np.exp(-.5 * ((distance - 7.1) / 5.8) ** 2)
    continuity = source_conf[None] * (.42 + .58 * donor_conf[None])
    warmth = zone * continuity * (upper + .34 * bounce) * (.21 + .79 * chromatic_weight)
    warmth *= .52 + .48 * positive
    source_luma = silver.astype(np.float32) @ REF.LUMA
    source_blur = masked_mean(source_luma, zone, 7.5)
    muted = REF.smoothstep(baseline - local_luma, .8, 14.) * REF.smoothstep(source_blur - source_luma, -6., 14.)
    lower = np.exp(-.5 * ((distance - 9.5) / 7.2) ** 2) * REF.smoothstep(distance, 2., 5.5)
    shadow = zone * continuity * lower * muted
    return warmth.astype(np.float32), shadow.astype(np.float32)


def plan(out):
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads((high.WORK / 'lineage.json').read_bytes())
    native = json.loads((high.WORK / 'native.json').read_bytes())
    factual = json.loads((INSPIRATION.parent / 'receipt.json').read_bytes())
    before_file = high.WORK / 'red.mp4'
    if (REF.digest(INSPIRATION) != factual['video_sha256']
            or factual['reference_sha256'] != source['master_sha256']
            or REF.digest(material.MASTER) != source['master_sha256']
            or REF.digest(before_file) != source['selected_picture_sha256']
            or REF.digest(high.WORK / 'edited.latent') != native['output_sha256']['latent']
            or not source['no_direct_h3_as_input']):
        raise ValueError('Inputs do not belong to the recorded same-mother VAE lineage')
    base = high.read(before_file)
    silver, paint, hood, shoulder, door, _, core, _, track_ids = material.tracking.source_state()
    donor = REF.read_rgb(INSPIRATION)
    if silver.shape != donor.shape or not np.array_equal(silver, REF.read_rgb(material.MASTER)):
        raise ValueError('Archive has different geometry timing or input source')
    points, guide = material.tracking.aligned_landmarks(json.loads(ANCHORS.read_bytes()), high.N)
    y, x = np.mgrid[:256, :384].astype(np.float32)
    grid = np.stack((x, y), axis=-1).reshape(-1, 2)
    masks = high.prior.WORK / 'guided-fields.npz'
    tracking = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    if REF.digest(masks) != tracking['tracked_fields_sha256'] or tracking['master_sha256'] != source['master_sha256']:
        raise ValueError('Protection map belongs to another baseline')
    with np.load(masks, allow_pickle=False) as data:
        rear = data['rear_guard'] > 0
        alpha = data['alpha'].astype(np.float32)
    safe = np.where(rear, 0., alpha * (1. - REF.smoothstep(core, .04, .5)))
    mapped_warmth = np.empty_like(paint)
    mapped_shadow = np.empty_like(paint)
    for i, frame in enumerate(silver):
        match = material.tracking.warp(donor[i], points[i], guide[i], grid).astype(np.float32)
        mapped_warmth[i], mapped_shadow[i] = side_fields(
            frame, match, hood[i], shoulder[i], door[i], safe[i], i, x, y)
    motion = REF.flow_maps(silver)
    warmth = stabilize_warmth(stabilize_warmth(mapped_warmth, safe, motion), safe, motion)
    shadow = stabilize_warmth(stabilize_warmth(mapped_shadow, safe, motion), safe, motion)
    reference = base.copy()
    support = np.empty(base.shape[:-1], np.float16)
    shadow_support = np.empty_like(support)
    warm_support = np.empty_like(support)
    for i, frame in enumerate(base):
        ta = np.where(cv2.resize(rear[i].astype(np.uint8), (high.W, high.H),
                                interpolation=cv2.INTER_NEAREST) != 0, 0., resize(safe[i]))
        weight = REF.smoothstep(ta, .12, .57)
        light, shade = resize(warmth[i]) * weight, resize(shadow[i]) * weight
        exposure = frame.astype(np.float32) @ REF.LUMA
        # Protect existing highlight cores, very dark trim and paint floor.
        warm_quality = REF.smoothstep(exposure, 15., 31.) * (1. - REF.smoothstep(exposure, 106., 163.))
        dark_quality = REF.smoothstep(exposure, 16., 29.) * (1. - REF.smoothstep(exposure, 45., 80.))
        shade = shade * dark_quality
        # The amber ridge and its darker adjacent field get separate weights.
        # They would otherwise cancel at the lower edge of the warm strip.
        light = light * warm_quality * (1. - .96 * REF.smoothstep(shade, .017, .062))
        light *= .89 + .43 * REF.smoothstep(i, 48., 127.)
        support[i] = np.clip(4.5 * np.maximum(light, shade), 0., 1.)
        shadow_support[i], warm_support[i] = shade, light
        linear = REF.to_linear(frame.astype(np.float32) / 255.)
        amber = np.array([.244, .086, .012], np.float32)
        result = linear * (1. - 1.12 * shade[..., None]) + light[..., None] * amber
        reference[i] = material.rounded(REF.to_rgb(np.clip(result, 0., 1.)))
        reference[i, support[i] == 0] = frame[support[i] == 0]
    if not np.any(support > .35) or np.any(reference[support == 0] != base[support == 0]):
        raise ValueError('Transport is empty or changed protected input')
    for name, pixels in (('neutral', base), ('transport', reference)):
        high.output(out / f'{name}.mp4', pixels, 0, tail=14)
    maps = out / 'transport-fields.npz'
    np.savez_compressed(maps, support=support, warm=warm_support, shadow=shadow_support)
    high.draw_review(out, base.astype(np.float32), reference.astype(np.float32),
                     'Native H3 before transfer', 'Reflection transport guide only')
    checks = {}
    for i in TIMES:
        w, s = warm_support[i] >= .12, shadow_support[i] >= .06
        difference = reference[i].astype(np.float32) - base[i]
        luma = difference @ REF.LUMA
        checks[str(i)] = {'warm_pixels': int(w.sum()), 'shadow_pixels': int(s.sum()),
                          'warm_luma_mean': float(luma[w].mean()) if np.any(w) else None,
                          'shadow_luma_mean': float(luma[s].mean()) if np.any(s) else None}
    receipt = {'master_sha256': source['master_sha256'], 'source_lineage_sha256': REF.digest(high.WORK / 'lineage.json'),
               'same_mother_donor_sha256': factual['video_sha256'], 'donor_original_receipt_sha256': REF.digest(INSPIRATION.parent / 'receipt.json'),
               'donor_type': 'archived H3 Ref2VA from the same silver mother', 'independent_h3_used_as_input': False,
               'landmark_sha256': REF.digest(ANCHORS), 'tracking_mask_sha256': REF.digest(masks), 'tracking_inputs': track_ids,
               'reflection_fields_sha256': REF.digest(maps), 'frozen_native_source_sha256': REF.digest(before_file),
               'reference_sha256': {name: REF.digest(out / f'{name}.mp4') for name in ('neutral', 'transport')},
               'scope': 'source-recentered signed side-paint light field; no donor RGB pixels are pasted',
               'before_encode_outside_changed_rgb_count': 0, 'checks': checks}
    REF.dump(out / 'receipt.json', receipt)
    print(json.dumps(checks, indent=2), flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    plan(args.out.resolve())
