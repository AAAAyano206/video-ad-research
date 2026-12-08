#!/usr/bin/env python3
"""Read the two Hypit rain experiments on one fixed set of visible-road pixels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import measure

CLOSURE = HERE.parent / 'closure'
ROLE_NAMES = ('registered', 'delayed')
WINDOWS = ((33, 45), (96, 107))
DISPLAY_ONLY = {40, 100}
DELAY = 26


def visible_mask(spans, shape):
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for y, lo, hi in spans:
        if not (0 <= y < height and 0 <= lo < hi <= width):
            raise ValueError(f'Out-of-frame visible-road span: {y}, {lo}, {hi}')
        mask[y, lo:hi] = True
    return mask


def read_arm(folder, receipt, masks):
    paths = {name: folder / f'{name}.mp4' for name in ('unchanged', *ROLE_NAMES)}
    for name, path in paths.items():
        if measure.digest(path) != receipt[name]['file_sha256']:
            raise ValueError(f'Archive media hash mismatch: {path}')

    def read(index, pixels):
        selected = masks[index]
        row = {'visible_pixels': int(selected.sum())}
        for name in ROLE_NAMES:
            delta = pixels[name].astype(np.float32) - pixels['unchanged']
            luma_delta = measure.luma(delta)
            positive = np.maximum(luma_delta, 0.)
            local = luma_delta[selected]
            row[name] = {'full_frame_positive_luma_mean': float(positive.mean()),
                         'visible_positive_luma_mean': float(positive[selected].mean()) if local.size >= 30 else None,
                         'visible_pixel_abs_luma_p95': float(np.quantile(abs(local), .95)) if local.size >= 30 else None,
                         'visible_pixels_gt_2': int((local > 2.).sum())}
        return row

    return measure.paired_rows(paths, read)


def window_summary(rows, window, shift):
    lo, hi = window
    source_indices = [i for i in range(lo, hi+1) if i not in DISPLAY_ONLY]
    selected = [rows[i+shift] for i in source_indices if rows[i+shift]['visible_pixels'] >= 30]
    metrics = ('visible_positive_luma_mean', 'full_frame_positive_luma_mean',
               'visible_pixel_abs_luma_p95', 'visible_pixels_gt_2')
    return {'frame_range': [lo+shift, hi+shift],
            'excluded_examples': [n+shift for n in sorted(DISPLAY_ONLY.intersection(range(lo, hi+1)))],
            'frames': [row['frame'] for row in selected],
            'n_frames': len(selected),
            'median_visible_pixels': float(np.median([row['visible_pixels'] for row in selected])),
            **{name: {field: float(np.median([row[name][field] for row in selected])) for field in metrics}
               for name in ROLE_NAMES}}


def run():
    roi_file = HERE / 'visible-road-spans.json'
    region = measure.load(roi_file)
    masks = [visible_mask(frame, (region['height'], region['width'])) for frame in region['frames']]
    results = {}
    for run_id, folder, receipt_name in (('v1', 'evidence', 'results.json'),
                                           ('v2', 'visible-evidence', 'visible-road-results.json')):
        receipt = measure.load(CLOSURE / receipt_name)['manifest']
        manifest, rows = read_arm(CLOSURE / folder, receipt, masks)
        results[run_id] = {'manifest': manifest, 'frames': rows,
                           'windows_at_target': [window_summary(rows, window, 0) for window in WINDOWS],
                           'windows_delayed_26': [window_summary(rows, window, DELAY) for window in WINDOWS]}
    one = results['v1']['manifest']['unchanged']
    two = results['v2']['manifest']['unchanged']
    if one['file_sha256'] != two['file_sha256']:
        raise ValueError('The two rain experiments do not share one byte-identical no-splash control')
    return {'kind': 'post-hoc matched readback of archived Hypit videos',
            'new_model_jobs': 0, 'new_hypit_jobs': 0,
            'geometry_sha256': measure.digest(roi_file),
            'delayed_windows': 'Add +26 to the active windows and to both display-only frame identifiers.',
            'result_units': '8-bit decoded RGB-derived luminance code values',
            'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', type=Path, help='Compare with published output and leave both files untouched.')
    mode.add_argument('--out', type=Path, help='Write a separate JSON file. Existing files are protected.')
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != measure.load(args.check):
            raise SystemExit('Decoded readback differs from the published results')
        print('Readback matches the published rain-timing results.')
    elif args.out:
        with args.out.open('x', encoding='utf-8') as output:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
