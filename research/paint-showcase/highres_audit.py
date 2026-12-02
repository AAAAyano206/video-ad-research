"""Compare final same-source clips using frozen regions on all 144 frames."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

import guided_highres as high
from highres_merge import load

sys.path.insert(0, str(high.prior.ROOT / 'research/paint-retake'))
import quality

WORK = high.WORK.parent
REF = high.ref
DIRECTION = np.array([1., -.5, -.5], dtype=np.float32)


def scaled(boxes):
    return np.rint(np.array(boxes) * 1.5).astype(int)


def measures(source, output, areas, bg, thresholds):
    by_region = {}
    for name, bounds in areas.items():
        original = quality.track(source, bounds)
        candidate = quality.track(output, bounds)
        if name in ('hood', 'door'):
            record = quality.paint_metrics(original, candidate, DIRECTION, thresholds)
            by_region[name] = {'rgb_color_second_difference_p95': record['flash']['p95_rgb'],
                               'rgb_color_second_difference_max': record['flash']['max_rgb'],
                               'flash_frame_indexes': record['flash']['flags_at_center_frames_zero_based']}
        else:
            record = quality.guard_metrics(original, candidate, DIRECTION)
            by_region[name] = {'p95_rgb_absolute_error': record['p95_rgb_mae'],
                               'median_directional_gain_rgb': record['median_directional_gain_rgb']}
    background = quality.camera_metrics(quality.gradient_patches(source, bg), output, bg)
    return {'regions': by_region, 'background_alignment': background}


def reflection(output, matte):
    strength = matte > .22
    frames = {}
    for i in (64, 104, 134):
        pixels = output[i][strength[i]].astype(np.float32)
        warm = pixels[:, 1] - pixels[:, 2]
        frames[str(i)] = {'pixels': int(len(warm)), 'green_minus_blue_p20_p50_p80': np.percentile(warm, (20, 50, 80)).tolist(),
                          'warm_pixels_green_minus_blue_at_least_8': int(np.count_nonzero(warm >= 8)),
                          'luma_p10_p25_p50_p75_p90': np.percentile(pixels@REF.LUMA, (10, 25, 50, 75, 90)).round(4).tolist()}
    return frames


def run(master, candidates, target, out):
    protocol = load(quality.PROTOCOL)
    boxes = {key: scaled(box) for key, box in quality.frame_boxes(protocol).items()}
    background = scaled(protocol['fixed_background_xyxy'])
    target_matte = None
    if target:
        with np.load(target, allow_pickle=False) as arrays:
            target_matte = arrays['reflection'].astype(np.float32)
    source = high.read(master)
    report = {}
    for path in candidates:
        result = high.read(path)
        row = measures(source, result, boxes, background, protocol['thresholds'])
        if target_matte is not None:
            row['wide_reflection_probe'] = reflection(result, target_matte)
        key = str(path.relative_to(WORK)) if path.is_relative_to(WORK) else str(path)
        report[key] = {'video_sha256': REF.digest(path), **row}
    REF.dump(out, {'source_sha256': REF.digest(master), 'frame_count': high.N,
                   'fixed_probe_sha256': REF.digest(target) if target else None,
                   'independent_direct_comparison_source_identical': False, 'cases': report})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--master', type=Path, default=WORK / 'highres/hypit-ab/delivery/master.mp4')
    cli.add_argument('--candidate', type=Path, nargs='+', required=True)
    cli.add_argument('--target', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.master.resolve(), [path.resolve() for path in args.candidate], args.target, args.out)
