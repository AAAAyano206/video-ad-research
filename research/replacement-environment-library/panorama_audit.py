"""Audit sourced panoramas and their prepared controls independently of VAE delivery."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, digest, load, write_json
from panorama_controls import H, LICENSE, N, OUT, W
from plates import decoded_hash
from prepare_guides import baseline


def matched_outdoor(catalog):
    approved_times = {'morning', 'midday', 'afternoon'}
    classes = {'coast', 'water', 'fields', 'countryside', 'mountains', 'hills', 'streets', 'town',
               'outdoor', 'outdoors', 'parks', 'gardens'}
    candidates = []
    for key, entry in catalog.items():
        env = entry.get('attributes', {})
        coords = entry.get('coords')
        tags = {word.casefold() for category in entry.get('categories', []) for word in category.split()}
        if (not isinstance(coords, list) or len(coords) != 2 or env.get('environment') != 'outdoor'
                or env.get('time_of_day') not in approved_times or env.get('light_type') != 'natural'
                or env.get('sky_view') != 'open' or '_puresky' in key or not (classes & tags)):
            continue
        description = entry.get('description', '').casefold()
        if 'pure sky' in description or 'pure-sky' in description:
            continue
        candidates.append((key, coords, int(entry.get('download_count', 0))))
    unique = []
    for key, coords, _ in sorted(candidates, key=lambda row: (-row[2], row[0])):
        lat, lon = coords
        # Approximate surface distance is sufficient for deduplicating shots
        # at the same site, not for registering panorama camera poses.
        if any((111.2 * (lat - p[0]))**2 + (111.2 * np.cos(np.deg2rad(lat)) * (lon - p[1]))**2 < .9**2
               for _, p in unique):
            continue
        unique.append((key, coords))
    return unique


def minimum_geographic_pair(rows):
    distances = []
    for left, right in combinations(rows, 2):
        a, b = (item['catalog_site_coordinates'] for item in (left, right))
        if a is None or b is None:
            continue
        lat1, lon1, lat2, lon2 = map(np.deg2rad, (*a, *b))
        haversine = np.sin((lat2 - lat1) / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2
        km = 12742. * np.arcsin(np.clip(np.sqrt(haversine), 0., 1.))
        distances.append((float(km), left['recipe']['asset_id'], right['recipe']['asset_id']))
    return min(distances) if distances else None


def audit(folder, recipe_file, picture, result, require_geographic=False):
    recipes = load(recipe_file)
    catalog = load(folder / 'raw' / 'catalog.json')
    rows, scenes, views = [], {}, {}
    raw_master = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(baseline.base.SIZED),
                                          '-map', '0:v:0', '-an', '-pix_fmt', 'rgb24', '-threads', '1',
                                          '-f', 'rawvideo', '-'], timeout=30)
    original = np.frombuffer(raw_master, np.uint8).reshape(N, H, W, 3)
    original_audio = decoded_hash(baseline.base.SIZED, 'a')
    for recipe in recipes:
        key = recipe['asset_id']
        directory = folder / key
        controls, video = directory / 'controls.npz', directory / 'control-preview.mp4'
        source = load(directory / 'control.json')
        if (source['donor']['raw_sha256'] != digest(folder / 'raw' / f'{key}.hdr')
                or source['controls_sha256'] != digest(controls) or source['preview_sha256'] != digest(video)
                or source['frames'] != N or source['preview_original_pcm_identical'] is not True
                or source['original_car_road_unmasked_pixels_changed'] != 0):
            raise ValueError(f'Control lineage or protection changed: {key}')
        if decoded_hash(video, 'a') != original_audio:
            raise ValueError(f'Independent decoded audio mismatch: {key}')
        with np.load(controls, allow_pickle=False) as data:
            guide, alpha = data['guide'], data['matte']
            protected = data['guard_vehicle'] | data['guard_road_barrier'] | data['guard_outside']
            if (guide.shape != original.shape or (alpha[protected] > 0.).any()
                    or (guide[protected] != original[protected]).any()):
                raise ValueError(f'Independent protected-pixel check failed: {key}')
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(video), '-map', '0:v:0',
                                       '-an', '-vf', 'select=eq(n\\,8)+eq(n\\,72)+eq(n\\,134)', '-fps_mode', 'vfr',
                                       '-pix_fmt', 'rgb24', '-threads', '1', '-f', 'rawvideo', '-'], timeout=30)
        excerpt = np.frombuffer(raw, np.uint8).reshape(3, H, W, 3)
        views[key] = excerpt[:, 44:134:2, 44:540:2].astype(np.int16)
        scenes[key] = excerpt[1]
        rows.append({'recipe': recipe, 'source': source, 'catalog_site_coordinates': catalog[key].get('coords')})
    pairs = []
    for left, right in combinations(views, 2):
        errors = np.abs(views[left] - views[right]).mean(axis=-1)
        ratios = (errors > 16).mean(axis=(1, 2))
        pairs.append({'a': left, 'b': right, 'median_different_fraction_gt16': round(float(np.median(ratios)), 5),
                      'sample_rgb_mae': round(float(errors.mean()), 4)})
    pairs.sort(key=lambda row: row['median_different_fraction_gt16'])
    official = matched_outdoor(catalog)
    minimum = minimum_geographic_pair(rows)
    if require_geographic and (any(row['catalog_site_coordinates'] is None for row in rows)
                               or not minimum or minimum[0] < .898):
        raise ValueError('A dispatch candidate lacks distinct geographic verification.')
    evidence = {
        'stage': 'CPU source and appearance screening only; no NPU or Hypit dispatch in this audit',
        'source_license': LICENSE, 'catalog_api': 'https://api.polyhaven.com/assets?t=hdris',
        'catalog_sha256': digest(folder / 'raw' / 'catalog.json'), 'catalog_assets_at_query': len(catalog),
        'catalog_outdoor_daylight_siting_prefilter_distinct_900m': len(official),
        'yaw_screen_count': len(list((folder / 'raw').glob('*-yaw.jpg'))),
        'prepared_controls': len(rows), 'approved_actual_variant_count_from_this_audit': 0,
        'minimum_known_geographic_pair_km': minimum,
        'all_centers_geographically_located': all(row['catalog_site_coordinates'] is not None for row in rows),
        'preview_pair_protocol': ('Frame indices 8, 72, 134, far pixel ROI x44:540 and y44:134 every other pixel. '
                                   'Report median changed area with RGB mean absolute difference greater than 16.'),
        'preview_pairs': pairs, 'controls': rows,
        'remaining_analysis': ('A verified public file and different sampled pixels do not prove temporal depth, '
                               'consistent car reflections, marketable final quality or actual delivery.'),
    }
    write_json(result, evidence)

    width, step = 1200, 202
    board = Image.new('RGB', (width, 72 + step * ((len(rows) + 3) // 4)), '#152532')
    draw = ImageDraw.Draw(board)
    title, label = (ImageFont.truetype(FONT, n) for n in (26, 15))
    draw.text((14, 10), '同一 H3 母版的实景远景参考筛查', font=title, fill='#f1f5f7')
    draw.text((14, 43), '第 3 秒同画面对照。图中是编解码前引导。交付需另验 ModelArts、原声和画面。',
              font=label, fill='#b3dbe9')
    for index, item in enumerate(recipes):
        x, y = 12 + (index % 4) * 297, 73 + (index // 4) * step
        draw.text((x, y), item['scene'], font=label, fill='#f1f5f7')
        frame = Image.fromarray(scenes[item['asset_id']])
        frame.thumbnail((286, 171), Image.Resampling.LANCZOS)
        board.paste(frame, (x, y + 22))
    board.save(picture, quality=91, subsampling=0)
    print(json.dumps({'raw_assets': len(catalog), 'siting_prefilter': len(official), 'controls': len(rows),
                      'minimum_geographic_pair_km': minimum, 'preview_pairs': len(pairs), 'nearest': pairs[:3]},
                     ensure_ascii=False))


if __name__ == '__main__':
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    parser.add_argument('--recipe', type=Path, default=directory / 'panorama_recipes.json')
    parser.add_argument('--picture', type=Path, default=directory / 'panorama_preview_grid.jpg')
    parser.add_argument('--result', type=Path, default=directory / 'panorama_evidence.json')
    parser.add_argument('--require-geographic', action='store_true')
    args = parser.parse_args()
    audit(args.input, args.recipe, args.picture, args.result, args.require_geographic)
