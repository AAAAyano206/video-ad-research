#!/usr/bin/env python3
"""Measure a small occlusion-aware rain intervention after the original window failed."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from rain_contact import ARCHIVE, EXAMPLES, EXPECTED_ARCHIVED_INPUT, HERE, ROOT, ROLES, SOURCE, WORK, measure, module


def locate(pose, road, cover):
    rx, ry, _, _ = pose
    for step in range(15):
        x, y = rx - 9. - step, ry + 1. + .55 * step
        ix, iy = round(x), round(y)
        if 1 <= ix < road.shape[1]-1 and 1 <= iy < road.shape[0]-1 and road[iy, ix] * cover[iy, ix] >= .58:
            return x, y, step
    return rx-9., ry+1., None


def publish(rain, readback, run, evidence, source, frames, cars, wheels):
    anchors, original_window, support_maps = [], [], []
    for frame, matte, pose in zip(frames, cars, wheels, strict=True):
        road, contact, _ = rain.road_class(frame, matte, pose)
        smooth_cover = 1. - rain.ramp(.0, .21, rain.blur(matte, 1.12))
        guard = matte | contact
        anchors.append(locate(pose, road, smooth_cover))
        support_maps.append((road * smooth_cover, guard))
        x, y, _, _ = pose
        near = readback.ellipse(rain.X, rain.Y, x-16, y-2, 18., 6.)
        original_window.append({'foreground_fraction': float(matte[near].mean()),
                                'road_weight_mean': float(road[near].mean())})
    del frames
    arms = {role: source if role=='unchanged' else source.copy() for role in ROLES}
    color = np.array([.82, 1.04, 1.13], dtype=np.float32)
    for i, ((ground, guard), base) in enumerate(zip(support_maps, source, strict=True)):
        for role, shift in (('registered', 0), ('delayed', rain.DELAY)):
            j = i - shift
            x, y, step = anchors[max(j, 0)]
            if step is None:
                amount = (9.0*rain.circle(x, y-.15, 5.3, 2.9) + 4.0*rain.circle(x-9.5, y-1.35, 8.2, 4.0))
            else:
                amount = (9.0*rain.circle(x, y, 5.3, 2.9) + 4.0*rain.circle(x-8., y-1., 8.2, 4.0))
            amount *= rain.shadow_schedule(j/rain.FPS) * ground
            amount = np.minimum(amount, 11.)
            amount[(amount < .35) | guard] = 0.
            changed = np.rint(np.clip(base.astype(np.float32) + amount[..., None] * color, 0, 255)).astype(np.uint8)
            if np.any(changed[guard] != base[guard]):
                raise ValueError('The rendered enhancement altered protected pixels')
            arms[role][i] = changed
    paths, receipt = rain.deliver(run, arms)
    del arms, support_maps
    original_pcm = readback.pcm(rain.MASTER)
    evidence.mkdir(exist_ok=True)
    for role in ROLES:
        new = evidence/(role+'.mp4')
        shutil.copyfile(paths[role], new)
        if readback.pcm(new) != original_pcm:
            raise ValueError('New Hypit output differs from the original master audio')
    return anchors, original_window, receipt['hypit_builds']


def evaluate(rain, readback, evidence, cars, wheels):
    baseline = measure(rain, readback, evidence)
    yy, xx = np.ogrid[:rain.H,:rain.W]

    def read(i, frames):
        rx, ry, _, _ = wheels[i]
        nearby = readback.ellipse(xx, yy, rx-20., ry+8., 25., 9.)
        visible = nearby & ~cars[i] & (yy <= rain.H-2) & (xx >= 1) & (xx <= rain.W-2)
        output = {'visible_pixels': int(visible.sum())}
        for role in ('delayed','registered'):
            delta = readback.luma(frames[role].astype(np.float32)-frames['unchanged'])
            positive = np.maximum(delta, 0.)
            output[role] = {'visible_positive_luma_mean': float(positive[visible].mean()) if visible.sum() >= 30 else None,
                            'visible_pixels_over_two_levels': int((delta[visible] > 2.).sum())}
        return output

    _, rows = readback.paired_rows({role: evidence/(role+'.mp4') for role in ROLES}, read)
    windows = []
    for source_window in baseline['windows']:
        selected = [rows[i] for i in source_window['frames'] if rows[i]['visible_pixels'] >= 30]
        key = 'visible_positive_luma_mean'
        full, delayed = [float(np.median([row[role][key] for row in selected])) if selected else None
                         for role in ('registered','delayed')]
        windows.append({'frame_range': source_window['range'], 'frames': [row['frame'] for row in selected],
                        'frame_count': len(selected), 'visible_pixels_median': float(np.median([row['visible_pixels']
                                                                                               for row in selected])) if selected else None,
                        'registered_median': full, 'delayed_median': delayed,
                        'passed': bool(selected and full >= .20 and full-delayed >= .10)})
    return {'original_window_results': baseline['windows'], 'protected_rgbmae_p95': baseline['protected_rgbmae_p95'],
            'visible_road_windows': windows, 'visible_road_frame_readback': rows, 'manifest': baseline['manifest']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='run the actual Hypit intervention; with no flag, reread the existing clips')
    args = parser.parse_args()
    rain = module('active_rain', ROOT/'research/production-proof/weather/active_rain.py')
    readback = module('scene_measure', HERE.parent/'measure.py')
    cv2.setNumThreads(1)
    frames, cars, wheels, _ = rain.load_source()
    evidence = HERE/'visible-evidence'
    output = HERE/'visible-road-results.json'
    if args.export:
        v1 = rain.load(HERE/'results.json')
        if v1['passed_frozen_local_checks'] or readback.digest(SOURCE) != EXPECTED_ARCHIVED_INPUT:
            raise ValueError('The required failed first experiment and carrier provenance are missing')
        old = rain.load(ARCHIVE/'render/delivery/delivery.json')['variants'][2]
        if old['source_sha256'] != EXPECTED_ARCHIVED_INPUT:
            raise ValueError('Unexpected source in archived Hypit receipt')
        run = WORK/'visible-v2'
        run.mkdir(exist_ok=False, parents=True)
        source = rain.read(SOURCE, rain.W, rain.H)
        anchors, original_window, hypit = publish(rain, readback, run, evidence, source, frames, cars, wheels)
        result = evaluate(rain, readback, evidence, cars, wheels)
        result.update({'protocol_sha256': rain.digest(HERE/'VISIBLE-ROAD-PROTOCOL.md'), 'script_sha256': rain.digest(Path(__file__)),
                       'same_prior_native_carrier_sha256': EXPECTED_ARCHIVED_INPUT, 'new_h3_calls': 0, 'new_vae_calls': 0,
                       'hypit_builds': hypit, 'source_window_visibility': original_window,
                       'local_anchors': anchors, 'excluded_example_frames': list(EXAMPLES)})
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    else:
        result = evaluate(rain, readback, evidence, cars, wheels)
        expected = rain.load(output)
        if any(expected[k] != v for k,v in result.items()):
            raise ValueError('Fresh visible-road readback differs from the registered result')
    print(json.dumps({k:result[k] for k in ('visible_road_windows','original_window_results',
                                            'protected_rgbmae_p95')}, indent=2))


if __name__ == '__main__':
    main()
