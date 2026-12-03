"""Compare full-height plate projection and source-scale placement on the original coastal mother."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, WORK, load, write_json
from plates import EVIDENCE
from prepare_guides import Projection, baseline, json_summary, prepare


PILOTS = {
    'grass-slope': Projection(horizontal_scale=1.9, anchored_vertical_scale=1.9, upper_fade_px=22.0),
    'woodland-lodge': Projection(horizontal_scale=2.12, anchored_vertical_scale=1.48, upper_fade_px=18.0),
}


def compare_projection(file, source, full, anchored, label):
    frames = (8, 36, 72, 104, 134)
    width, row_stride = 1240, 255
    canvas = Image.new('RGB', (width, 79 + len(frames) * row_stride), '#142433')
    draw = ImageDraw.Draw(canvas)
    header = ImageFont.truetype(FONT, 25)
    small = ImageFont.truetype(FONT, 17)
    draw.text((16, 12), f'{label} · 供体参考在护栏上方的配准对照', fill='white', font=header)
    draw.text((16, 49), '同一母版、同一供体。将供体固定在护栏上方，按接近原比例的缩放保留天空。', fill='#bdd8e6', font=small)
    for row, frame in enumerate(frames):
        y = 79 + row * row_stride
        for col, (sequence, caption) in enumerate(((source, '原 H3 母版'), (full, '供体全高铺满'),
                                                   (anchored, '按护栏定位并保留上方天空'))):
            x = 16 + 409 * col
            draw.text((x, y), f'{frame/24:.2f} 秒　{caption}', fill='white', font=small)
            image = Image.fromarray(sequence[frame])
            image.thumbnail((285, 175), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 28))
            area = Image.fromarray(sequence[frame]).crop((0, 60, 576, 215))
            area.thumbnail((258, 63), Image.Resampling.LANCZOS)
            canvas.paste(area, (x, y + 190))
    canvas.save(file, quality=91, subsampling=0)


def verify_controls(path, count, width, height):
    with np.load(path, allow_pickle=False) as fields:
        guide, matte = fields['guide'], fields['matte']
        expected = (count, height, width)
        if guide.shape != (*expected, 3) or matte.shape != expected:
            raise ValueError('Control changed the frozen time base or picture size')
        edge = fields['guard_road_barrier']
        vehicle = fields['guard_vehicle']
        if np.any((matte > 0) & (edge | vehicle)):
            raise AssertionError('Control entered the vehicle or barrier geometry')
        return guide, matte


def run(plate_path, out, evidence):
    cv2.setNumThreads(2)
    evidence.mkdir(parents=True, exist_ok=True)
    body = baseline.base.adapter()
    master = baseline.master_controls(body)
    picks = {pick['key']: pick for pick in load(plate_path)['sources']}
    results = []
    start = time.perf_counter()
    for key, projection in PILOTS.items():
        pick = picks[key]
        options = {
            'full_height': (Projection(horizontal_scale=projection.horizontal_scale), False),
            'barrier_anchored': (projection, True),
        }
        timed = time.perf_counter()
        scores = {mode: prepare(pick, master, body, out / mode, out / mode / 'comparisons', preview, option)
                  for mode, (option, preview) in options.items()}
        paths = {mode: out / mode / key / 'controls.npz' for mode in options}
        check_args = (baseline.N, baseline.W, baseline.H)
        placed, placed_matte = verify_controls(paths['barrier_anchored'], *check_args)
        full, full_matte = verify_controls(paths['full_height'], *check_args)
        upper_common = (full_matte > .9) & (placed_matte == 0)
        uncovered = np.count_nonzero(upper_common, axis=(1, 2))
        if not np.array_equal(placed[upper_common], master[0][upper_common]):
            raise AssertionError('Upper sky selected to preserve does not match the H3 mother')
        filename = f'{key}-geometry-compare.jpg'
        compare_projection(evidence / filename, master[0], full, placed, pick['label'])
        results.append({
            'key': key, 'label': pick['label'], 'comparison_filename': filename,
            'median_master_upper_pixels_preserved_by_anchor': int(np.median(uncovered)),
            'fundamental_retargeting_boundary': pick['use'],
            'local_seconds_two_controls_and_anchored_preview': round(time.perf_counter() - timed, 3),
            'controls': {mode: json_summary(key, info) for mode, info in scores.items()},
        })
    write_json(evidence / 'landscape-pilot-audit.json', {
        'stage': 'four 144-frame CPU ablation controls over two real archive environments',
        'new_h3_calls': 0, 'new_hypit_calls': 0, 'new_delivered_ads': 0, 'results': results,
        'measured_local_camera_and_output_stage_s_excluding_warm_master_read': round(time.perf_counter() - start, 3),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plates', type=Path, default=EVIDENCE / 'plates.json')
    parser.add_argument('--out', type=Path, default=WORK / 'landscape-pilots')
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    run(args.plates, args.out, args.evidence)
