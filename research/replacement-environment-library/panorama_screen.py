"""Make human-review boards of geographically distinct panorama candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, digest, write_json
from panorama_controls import (FOCAL_L, OUT, display_curve, download, guard_alpha, projection,
                               srgb_to_linear)
from prepare_guides import baseline


WIDTH, HEIGHT = 240, 160
MASTER_INDEX = 72
HORIZON = 138


def circular_gap(left, right):
    angle = abs(left - right)
    return min(angle, 360 - angle)


def visually_ranked(hdr, original, matte, shift):
    sky_slice = np.s_[8:31, 48:195]
    prior = np.percentile(srgb_to_linear(original[sky_slice].astype(np.float32) / 255.), 52., axis=(0, 1))
    ranked = []
    for yaw in range(0, 360, 15):
        base_scale = WIDTH / baseline.W
        raw = projection(hdr, yaw, HORIZON * base_scale, shift * base_scale,
                         shape=(HEIGHT, WIDTH), focal=FOCAL_L * base_scale)
        exposure = prior / np.maximum(np.percentile(raw[sky_slice], 52., axis=(0, 1)), .00001)
        middle = np.median(exposure)
        adjusted = display_curve(raw * middle * np.clip((exposure / middle)**.42, .78, 1.22))
        luminance = cv2.cvtColor(adjusted, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sky = luminance[5:34, 21:219]
        horizon = luminance[44:69, 18:222]
        sky_edge = np.abs(np.diff(sky, axis=1)).mean()
        feature = min(float(np.abs(np.diff(horizon, axis=1)).mean()), 7.)
        contrast = min(abs(float(sky.mean() - horizon.mean())), 52.)
        flare = float((sky > 245.).mean())
        # These scores select perspectives for looking at them. Every result
        # still needs a manual near-object, lighting and reflection review.
        score = 1.3 * feature + .025 * contrast - 2.8 * sky_edge - 12. * flare
        composite = np.rint(original + matte[..., None] * (adjusted.astype(np.float32) - original)).astype(np.uint8)
        ranked.append((float(score), yaw, composite))
    selected = []
    for score, yaw, composite in sorted(ranked, key=lambda row: (-row[0], row[1])):
        if all(circular_gap(yaw, row[1]) >= 55 for row in selected):
            selected.append((score, yaw, composite))
        if len(selected) == 3:
            return selected
    raise ValueError('Too few distinct review directions')


def preview_setup(folder):
    cache = folder / 'preview-base.npz'
    source_key = f'{digest(baseline.base.SIZED)}:{digest(baseline.base.TRACK)}'
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as agreed:
            if str(agreed['fingerprint']) == source_key:
                return agreed['original'], agreed['matte'], float(agreed['shift'])
    body = baseline.base.adapter()
    original, vehicle, shift, cap, _, _ = baseline.master_controls(body)
    alpha, _, _ = guard_alpha(original, vehicle, cap)
    original = cv2.resize(original[MASTER_INDEX], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    matte = cv2.resize(alpha[MASTER_INDEX], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    np.savez_compressed(cache, original=original, matte=matte, shift=shift[MASTER_INDEX], fingerprint=source_key)
    return original, matte, float(shift[MASTER_INDEX])


def create_review(folder, identifiers, start, quantity, destination=None):
    original, matte, shift = preview_setup(folder)
    raw = folder / 'raw'
    dashboard = destination or folder / 'bulk-review'
    dashboard.mkdir(parents=True, exist_ok=True)
    peers = identifiers[start:start + quantity]
    row_height = 187
    display = Image.new('RGB', (770, 42 + row_height * len(peers)), '#152532')
    draw = ImageDraw.Draw(display)
    header, text = (ImageFont.truetype(FONT, size) for size in (20, 14))
    draw.text((12, 8), '实景全景取景筛查 · 第三秒 · 仅候选', font=header, fill='#e9f4f8')
    rows = []
    for index, key in enumerate(peers):
        y = 42 + row_height * index
        if not (raw / f'{key}.hdr').is_file():
            draw.text((12, y + 3), f'{start+index+1} {key} · 等待源文件', font=text, fill='#d1bba4')
            continue
        hdr, proof = download(folder, key)
        selected = visually_ranked(hdr, original, matte, shift)
        for column, (score, yaw, comparison) in enumerate(selected):
            x = 12 + 252 * column
            draw.text((x, y + 2), f'{start+index+1} {yaw}° {key[:23]}', font=text, fill='#e9f4f8')
            display.paste(Image.fromarray(comparison), (x, y + 22))
        rows.append({'review_number': start+index+1, 'asset_id': key, 'options': [
            {'yaw_degrees': yaw, 'horizon_row_px': HORIZON, 'preview_score': round(score, 4)}
            for score, yaw, _ in selected], 'source_proof': proof})
    display.save(dashboard / f'{start+1:03}-{min(start+quantity,len(identifiers)):03}.jpg', quality=91, subsampling=0)
    write_json(dashboard / f'{start+1:03}-{min(start+quantity,len(identifiers)):03}.json', rows)
    print(f'{start+1}–{start+len(peers)}: {len(rows)} ready', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--ids', type=Path, default=OUT / 'bulk-prefilter.json')
    parser.add_argument('--start', type=int, required=True, help='Zero-based start in the input order')
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--review-dir', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    create_review(args.out, json.loads(args.ids.read_bytes()), args.start, args.count, args.review_dir)
