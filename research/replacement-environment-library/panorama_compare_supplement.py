"""Compare supplemental CPU controls against the weakly separated landscape pairs."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, digest, load, write_json
from panorama_audit import minimum_geographic_pair
from panorama_controls import H, OUT, W


FRAMES = (8, 36, 72)
OBSERVATION_FLOOR = .10


def guide_samples(folder, key):
    preview = folder / key / 'control-preview.mp4'
    selector = '+'.join(f'eq(n\\,{index})' for index in FRAMES)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(preview), '-map', '0:v:0',
                                   '-an', '-vf', f'select={selector}', '-fps_mode', 'vfr', '-pix_fmt', 'rgb24',
                                   '-threads', '1', '-f', 'rawvideo', '-'], timeout=30)
    return np.frombuffer(raw, np.uint8).reshape(len(FRAMES), H, W, 3)


def difference(left, right):
    errors = np.abs(left - right).mean(axis=-1)
    fractions = (errors > 16).mean(axis=(1, 2)).round(5)
    return {'different_area_fraction_by_frame': fractions.tolist(),
            'min_different_area_fraction': float(fractions.min()),
            'mean_absolute_rgb': round(float(errors.mean()), 4)}


def screen(folder, original_path, supplements_path, board_path, evidence_path):
    locked = load(original_path)
    supplements = load(supplements_path)
    selected = [item['asset_id'] for item in supplements]
    committed = [item['recipe']['asset_id'] for item in locked['controls']]
    if len(selected) != len(set(selected)) or set(selected) & set(committed):
        raise ValueError('Supplement identifiers must be unique and stay outside the locked roster')
    close_pairs = [row for row in locked['preview_pairs'] if row['median_different_fraction_gt16'] < OBSERVATION_FLOOR]
    close_ids = sorted({pair[side] for pair in close_pairs for side in ('a', 'b')})
    original = {key: guide_samples(folder, key)[:, 44:134:2, 44:540:2].astype(np.int16) for key in committed}
    catalog = load(folder / 'raw' / 'catalog.json')
    full, reduced, rows = {}, {}, []
    for recipe in supplements:
        key = recipe['asset_id']
        source = load(folder / key / 'control.json')
        if (source['donor']['raw_sha256'] != digest(folder / 'raw' / f'{key}.hdr')
                or source['controls_sha256'] != digest(folder / key / 'controls.npz')
                or source['preview_sha256'] != digest(folder / key / 'control-preview.mp4')
                or source['preview_original_pcm_identical'] is not True
                or source['original_car_road_unmasked_pixels_changed'] != 0):
            raise ValueError(f'Supplement lineage or protection failed: {key}')
        full[key] = guide_samples(folder, key)
        reduced[key] = full[key][:, 44:134:2, 44:540:2].astype(np.int16)
        comparisons = {peer: difference(reduced[key], shot) for peer, shot in original.items()}
        nearest_locked = min(committed, key=lambda peer: comparisons[peer]['min_different_area_fraction'])
        nearest_weak = min(close_ids, key=lambda peer: comparisons[peer]['min_different_area_fraction'])
        rows.append({'recipe': recipe, 'authors': catalog[key]['authors'], 'source': source,
                     'catalog_site_coordinates': catalog[key]['coords'],
                     'nearest_locked': {'asset_id': nearest_locked, **comparisons[nearest_locked]},
                     'nearest_weak': {'asset_id': nearest_weak, **comparisons[nearest_weak]},
                     'comparisons_to_all_weak_pair_members': {peer: comparisons[peer] for peer in close_ids}})
    closest = minimum_geographic_pair(locked['controls'] + rows)
    if closest is None or closest[0] < .9:
        raise ValueError('A supplementary recipe conflicts with the locked geographic spacing')
    substitute_pairs = [{'a': left, 'b': right, **difference(reduced[left], reduced[right])}
                        for left, right in combinations(reduced, 2)]
    metrics = {'stage': 'CPU guides only, before H3 VAE and Hypit', 'sample_frame_indices': FRAMES,
               'fps': 24, 'roi_xyxy': [44, 44, 540, 134], 'rgb_threshold': 16,
               'minimum_site_distance_km': closest, 'baseline_weak_pairs': close_pairs,
               'closest_among_supplements': min(substitute_pairs, key=lambda pair: pair['min_different_area_fraction']),
               'supplements': rows}
    write_json(evidence_path, metrics)

    title, font = (ImageFont.truetype(FONT, size) for size in (22, 15))
    board = Image.new('RGB', (920, 52 + 217 * len(rows)), '#152532')
    draw = ImageDraw.Draw(board)
    draw.text((8, 7), '远景补充取景 · 原车原路 · 首三秒复核', font=title, fill='#f1f5f7')
    draw.text((8, 33), '0.33 秒                          1.50 秒                          3.00 秒', font=font, fill='#b3dbe9')
    for row_index, item in enumerate(rows):
        recipe = item['recipe']
        y = 52 + row_index * 217
        key = recipe['asset_id']
        draw.text((8, y), f'{key}   {recipe["scene"]}', font=font, fill='#f1f5f7')
        for column, frame in enumerate(full[key]):
            tile = Image.fromarray(frame).resize((288, 192), Image.Resampling.LANCZOS)
            board.paste(tile, (8 + 305 * column, y + 19))
    board.save(board_path, quality=91, subsampling=0)
    for item in rows:
        print(item['recipe']['asset_id'], 'closest locked', item['nearest_locked'], 'closest from weak pairs',
              item['nearest_weak'], flush=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    parser.add_argument('--locked', type=Path, default=root / 'panorama_bulk_evidence.json')
    parser.add_argument('--recipe', type=Path, default=root / 'panorama_supplement_recipes.json')
    parser.add_argument('--picture', type=Path, default=root / 'panorama_supplement_preview.jpg')
    parser.add_argument('--result', type=Path, default=root / 'panorama_supplement_evidence.json')
    args = parser.parse_args()
    screen(args.input, args.locked, args.recipe, args.picture, args.result)
