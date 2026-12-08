#!/usr/bin/env python3
"""Render and read back the isolated rain-contact intervention on archived H3 media."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / '.runtime/three-paper-closure/scene'
ARCHIVE = ROOT / '.runtime/production-proof/weather/v01'
SOURCE = ARCHIVE / 'render/inputs/variant-003.mp4'
EXPECTED_ARCHIVED_INPUT = '11f169ae6f7ebf13242957cd7fdc2146b92fad5ac0543fff82164ceeae388fd3'
EXPECTED_ARCHIVED_OUTPUT = '441486c73cc1916fd5c225685d8f93b390755e5c9c9ea7339cad971bd1720479'
ROLES = ('unchanged', 'registered', 'delayed')
EXAMPLES = (40, 100)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


def changed_layer(rain, anchor, t, road, cover, guard):
    x, y, _, _ = anchor
    power = rain.shadow_schedule(t / rain.FPS)
    # Emission begins just outside the near wheel, with a smaller trailing component.
    root = rain.circle(x - 9.0, y + .85, 5.3, 2.9)
    tail = rain.circle(x - 18.5, y - .35, 8.2, 4.0)
    amount = np.clip(power * (9.0 * root + 4.0 * tail) * road * cover, 0.0, 11.)
    amount[(amount < .35) | guard] = 0.
    return amount


def render(rain, readback, run):
    begin = perf_counter()
    delivery_reg = rain.load(ARCHIVE/'render/delivery/delivery.json')['variants'][2]
    if (delivery_reg['source_sha256'], delivery_reg['file_sha256']) != (
            EXPECTED_ARCHIVED_INPUT, EXPECTED_ARCHIVED_OUTPUT):
        raise ValueError('Unexpected input or output lineage in the archived Hypit delivery')
    if rain.digest(SOURCE) != EXPECTED_ARCHIVED_INPUT:
        raise ValueError('Pre-delivery rain source file does not match its registered hash')
    if rain.digest(readback.RAIN/'audit-active-light-rain.mp4') != EXPECTED_ARCHIVED_OUTPUT:
        raise ValueError('Archived encoded rain evidence does not match its original Hypit run')

    source = rain.read(SOURCE, rain.W, rain.H)
    _, cars, wheels, _ = rain.load_source()
    original_wheels = rain.load(readback.RAIN/'review.json')['original_source']['wheels_native_pixels']
    if not np.allclose(wheels, original_wheels, atol=1e-6, rtol=0.):
        raise ValueError('The existing wheel measurements changed')
    arms = {role: source.copy() if role != 'unchanged' else source for role in ROLES}
    color = np.array([.82, 1.04, 1.13], dtype=np.float32)
    guard_writes = {'registered': 0, 'delayed': 0}
    for i, (frame, car, pose) in enumerate(zip(source, cars, wheels, strict=True)):
        road, contact, _ = rain.road_class(frame, car, pose)
        cover = 1. - rain.ramp(.0, .21, rain.blur(car, 1.12))
        guard = contact | car
        for role, shift in (('registered', 0), ('delayed', rain.DELAY)):
            j = i - shift
            values = changed_layer(rain, wheels[max(j, 0)], j, road, cover, guard)
            new = np.rint(np.clip(frame.astype(np.float32) + values[..., None] * color, 0, 255)).astype(np.uint8)
            guard_writes[role] += int(np.count_nonzero(np.any(new[guard] != frame[guard], axis=-1)))
            arms[role][i] = new
    if any(guard_writes.values()):
        raise ValueError('An edited pixel entered a protected original mask')
    prepare_s = perf_counter() - begin
    outputs, receipt = rain.deliver(run, arms)
    del arms, source, cars
    if receipt['master']['source_sha256'] != rain.SOURCE_SHA:
        raise ValueError('Hypit did not use the archived original master')
    original_pcm = readback.pcm(rain.MASTER)
    evidence = HERE/'evidence'
    evidence.mkdir(exist_ok=True)
    for role in ROLES:
        output = evidence/(role+'.mp4')
        shutil.copyfile(outputs[role], output)
        if readback.pcm(output) != original_pcm:
            raise ValueError('The decoded soundtrack did not match the original H3 shot')
    result = measure(rain, readback, evidence)
    result.update({'before_hypit_carrier_sha256': EXPECTED_ARCHIVED_INPUT,
                   'archived_hypit_carrier_sha256': EXPECTED_ARCHIVED_OUTPUT,
                   'source_mask_sha256': rain.MASK_SHA, 'source_video_sha256': rain.SOURCE_SHA,
                   'native_reference_vae_reused_in_plate': True,
                   'new_h3_calls': 0, 'new_vae_calls': 0, 'preprocess_wall_s': round(prepare_s, 3),
                   'hypit_builds': receipt['hypit_builds'], 'sound_matches_original': True,
                   'authoring_protected_pixel_writes': guard_writes})
    return result


def measure(rain, readback, evidence):
    paths = {role: evidence/(role+'.mp4') for role in ROLES}
    yy, xx = np.ogrid[:rain.H, :rain.W]
    wheels = rain.load(readback.RAIN/'review.json')['original_source']['wheels_native_pixels']

    def read(i, frames):
        rx, ry, fx, fy = wheels[i]
        near = readback.ellipse(xx, yy, rx-16., ry-2., 18., 6.)
        wheel_core = readback.ellipse(xx, yy, fx, fy-14., 6., 7.)
        contact = readback.ellipse(xx, yy, rx, ry, 5., 5.)
        row = {}
        for role in ('registered', 'delayed'):
            array = frames[role].astype(np.float32)-frames['unchanged']
            luminance = readback.luma(array)
            positive = luminance.clip(min=0.)
            rgb = readback.rgbmae(array)
            row[role] = {'narrow_positive_luma_mean': float(positive[near].mean()),
                         'narrow_pixels_over_two_levels': int((luminance[near] > 2.).sum()),
                         'narrow_pixels': int(near.sum()),
                         'rear_contact_rgbmae': float(rgb[contact].mean()),
                         'front_wheel_core_rgbmae': float(rgb[wheel_core].mean()),
                         'top_rgbmae': float(rgb[:46].mean()),
                         'whole_frame_rgbmae': float(rgb.mean())}
        return row

    manifest, rows = readback.paired_rows(paths, read)
    windows = []
    for start, end in ((33, 45), (96, 107)):
        held = [row for row in rows[start:end+1] if row['frame'] not in EXAMPLES]
        key = 'narrow_positive_luma_mean'
        primary, control = [float(np.median([row[role][key] for row in held]))
                            for role in ('registered', 'delayed')]
        windows.append({'range': [start, end], 'example_frames_excluded': [i for i in EXAMPLES if start <= i <= end],
                        'frames': [row['frame'] for row in held], 'frame_count': len(held),
                        'registered_median': primary, 'delayed_median': control,
                        'difference': primary-control, 'passed': primary > .20 and primary-control > .10})
    protected = {key: {role: float(np.percentile([row[role][key] for row in rows], 95))
                       for role in ('registered', 'delayed')} for key in ('front_wheel_core_rgbmae', 'top_rgbmae',
                                                                          'rear_contact_rgbmae')}
    return {'protocol_sha256': readback.digest(HERE/'PROTOCOL.md'), 'script_sha256': readback.digest(Path(__file__)),
            'manifest': manifest, 'frame_readback': rows, 'windows': windows, 'protected_rgbmae_p95': protected,
            'passed_frozen_local_checks': all(w['passed'] for w in windows) and
                all(val <= .25 for key in ('front_wheel_core_rgbmae', 'top_rgbmae') for val in protected[key].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', metavar='RUN', help='new run name in the dedicated research working directory')
    args = parser.parse_args()
    rain = module('active_rain', ROOT/'research/production-proof/weather/active_rain.py')
    readback = module('scene_measure', HERE.parent/'measure.py')
    cv2.setNumThreads(1)
    if args.export:
        if not args.export.isascii() or not all(ch.isalnum() or ch == '-' for ch in args.export):
            sys.exit('Choose a new alphanumeric research run name')
        run = WORK / args.export
        run.mkdir(exist_ok=False, parents=True)
        results = render(rain, readback, run)
        (HERE/'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    else:
        results = measure(rain, readback, HERE/'evidence')
        cached = rain.load(HERE/'results.json')
        if any(cached[k] != v for k, v in results.items()):
            sys.exit('Fresh readback differs from the registered result')
    print(json.dumps({key:results[key] for key in ('windows', 'protected_rgbmae_p95',
                                                   'passed_frozen_local_checks')}, indent=2))


if __name__ == '__main__':
    main()
