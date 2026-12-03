"""Reduce former coastline texture in a flat replacement sky and rerun Hypit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / '.runtime/replacement-environment-library'
sys.path.insert(0, str(HERE.parent / 'replacement-wheel'))
from run import FROZEN_MASTER, deliver, digest, dump, high, part_picture, prepare_master
from scene import draw_comparison, picture_measurement


def light(picture):
    return picture.astype(np.float32) @ np.array((.2126, .7152, .0722), dtype=np.float32)


def high_pass(picture, sigma):
    return picture - cv2.GaussianBlur(picture, (0, 0), sigma)


def smooth_sky(original, candidate, guide, matte):
    corrected = candidate.copy()
    scopes = []
    for n, (source, edit, reference, support) in enumerate(zip(original, candidate, guide, matte, strict=True)):
        source_luma, before, goal = light(source), light(edit), light(reference)
        source_difference = cv2.GaussianBlur(np.abs(high_pass(source_luma - goal, 1.7)), (0, 0), 2.0)
        guide_texture = cv2.GaussianBlur(np.abs(high_pass(goal, 1.2)), (0, 0), 2.0)
        verified_replacement = np.clip((source_difference - .75) / 3.6, 0, 1)
        quiet_target = np.clip((2.6 - guide_texture) / 2.1, 0, 1)
        upper_sky = np.clip((164. - np.arange(support.shape[0], dtype=np.float32)) / 36., 0., 1.)[:, None]
        scope = upper_sky * support**2 * verified_replacement * quiet_target
        residual = high_pass(before - goal, 1.7)
        adjustment = scope * np.clip(-.65 * residual, -9., 9.)
        corrected[n] = np.rint(np.clip(edit + adjustment[..., None], 0, 255)).astype(np.uint8)
        scopes.append(scope >= .2)
    return corrected, np.stack(scopes)


def residual_summary(image, goal, scope):
    means = []
    for frame, guide, region in zip(image, goal, scope, strict=True):
        if region.any():
            means.append(float(np.abs(high_pass(light(frame) - light(guide), 1.7))[region].mean()))
    return {'frames_measured': len(means), 'median_spatial_luma_residual': float(np.median(means)),
            'p95_spatial_luma_residual': float(np.percentile(means, 95))}


def run(source, controls, output):
    start = time.perf_counter()
    cv2.setNumThreads(2)
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads(controls.with_name('control.json').read_text())
    before_delivery = json.loads((source/'delivery/delivery.json').read_text())
    native = json.loads((source/'native.json').read_text())
    if (reference['source_sha256'] != FROZEN_MASTER[1] or reference['controls_sha256'] != digest(controls)
            or before_delivery['variant']['file_sha256'] != digest(source/'delivery/replacement.mp4')
            or before_delivery['native_receipt_sha256'] != digest(source/'native.json')
            or native['variant_text_to_video_calls'] != 0):
        raise ValueError('The previous bridge clip or its original H3 provenance changed.')
    mother = prepare_master(output)[0]
    if digest(mother) != reference['sized_source_sha256']:
        raise ValueError('The sky reference was not registered to this comparison source.')
    with np.load(controls, allow_pickle=False) as asset:
        guide, matte = asset['guide'], asset['matte']
        guard = {name.removeprefix('guard_'): asset[name] > 0 for name in asset.files if name.startswith('guard_')}
    reference_native = source/'native/original/decode/hero.mp4'
    edit = before_delivery['candidate']['native_decode']
    if not re.fullmatch(r'[a-z0-9-]+-isolated', edit):
        raise ValueError('Reuse a verified isolated decode for the environment order.')
    isolated_native = source/'native'/edit.removesuffix('-isolated')/'isolated/hero.mp4'
    for name, path in (('original', reference_native), (edit, isolated_native)):
        if native['decodes'][name]['output_sha256'] != digest(path):
            raise ValueError('The source is missing its original model output hash.')
    original = high.read(mother)
    delta = high.read(isolated_native).astype(np.float32) - high.read(reference_native)
    detail = before_delivery['candidate']['highpass_guide_share']
    candidate = part_picture(original, matte, delta, guide, detail)
    restored, scopes = smooth_sky(original, candidate, guide, matte)
    if not scopes.any() or any(np.any(restored[mask] != candidate[mask]) for mask in guard.values()):
        raise ValueError('The restoration affected protected geometry or had no tracked support.')
    sample = output/'sky-stable.mp4'
    high.output(sample, restored, 0)
    shutil.copyfile(source/'native.json', output/'native.json')
    dump(output/'candidates.json', {sample.stem: before_delivery['candidate'] | {'sha256': digest(sample)}})
    receipt = deliver(output, sample, output/'delivered')
    before = high.read(source/'delivery/replacement.mp4')
    after = high.read(output/'delivered/replacement.mp4')
    actual_master = high.read(output/'delivered/master.mp4')
    summary = {'registered_controls_sha256': digest(controls), 'shared_original_h3_decode_reused': True,
               'new_modelarts_calls': 0, 'actual_video_sha256_before': digest(source/'delivery/replacement.mp4'),
               'source_audio_equal': receipt['audio']['pcm_identical_to_source'],
               'local_wall_seconds': time.perf_counter()-start, 'new_delivery': receipt,
               'early_flat_sky_before': residual_summary(before[:48], guide[:48], scopes[:48]),
               'early_flat_sky_after': residual_summary(after[:48], guide[:48], scopes[:48]),
               'full_video_before': picture_measurement(actual_master, before, guide, matte > .6, guard),
               'full_video_after': picture_measurement(actual_master, after, guide, matte > .6, guard)}
    draw_comparison(output/'sky-comparison.jpg', {'首次 Hypit 成片': before, '压低原崖岸纹理': after, '对齐的背景目标': guide},
                    [12, 24, 48, 134], (0, 0, 430, 184))
    dump(output/'summary.json', summary)
    print(json.dumps({key: summary[key] for key in ('early_flat_sky_before', 'early_flat_sky_after',
                                                    'source_audio_equal', 'local_wall_seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=RUNTIME/'actual-river-bridge')
    parser.add_argument('--controls', type=Path, default=RUNTIME/'river-reflection/controls.npz')
    parser.add_argument('--out', type=Path, default=RUNTIME/'actual-river-bridge-refined')
    args = parser.parse_args()
    run(args.source.resolve(), args.controls.resolve(), args.out.resolve())
