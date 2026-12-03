"""Project verified CC0 distant scenery onto the original coastal H3 camera."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, WORK, digest, write_json
from museum_refinement import original_concrete_edge
from plates import decoded_hash
from prepare_guides import baseline, encode_preview, verified_crest


OUT = WORK / 'panoramas'
API = 'https://api.polyhaven.com'
LICENSE = 'https://polyhaven.com/license'
AGENT = 'AutomotiveResearchReference/1.0 (CC0 panorama research)'
FIRST = ('fouriesburg_mountain_midday', 'shudu_lake', 'simons_town_harbour',
         'dry_cracked_lake', 'sunny_country_road', 'cedar_bridge_2', 'blau_river', 'lakeside')
H, W, N = baseline.H, baseline.W, baseline.N
FOCAL_L = 495.0
FRAMES = (8, 36, 72, 104, 134)


def fetch(url):
    request = Request(url, headers={'User-Agent': AGENT})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return response.read()
        except HTTPError as error:
            if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                raise
            requested = error.headers.get('Retry-After', '')
            if requested.isdigit() and int(requested) > 35:
                raise
            time.sleep(max(2 ** (attempt + 1), int(requested) if requested.isdigit() else 0))
        except (URLError, ConnectionError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def write_download(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def download(folder, key):
    if not re.fullmatch(r'[a-z0-9_]+', key):
        raise ValueError(f'Invalid Poly Haven catalog identifier: {key}')
    raw = folder / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    entry = raw / f'{key}.json'
    if not entry.exists():
        metadata = fetch(f'{API}/files/{key}')
        json.loads(metadata)
        write_download(entry, metadata)
    item = json.loads(entry.read_bytes())['hdri']['2k']['hdr']
    parsed_url = urlparse(item['url'])
    if parsed_url.scheme != 'https' or parsed_url.hostname != 'dl.polyhaven.org':
        raise ValueError('Unexpected Poly Haven file host')
    file = raw / f'{key}.hdr'
    if not file.is_file():
        data = fetch(item['url'])
        if len(data) != item['size'] or hashlib.md5(data, usedforsecurity=False).hexdigest() != item['md5']:
            raise ValueError(f'Official checksum or file size mismatch: {key}')
        write_download(file, data)
    if hashlib.md5(file.read_bytes(), usedforsecurity=False).hexdigest() != item['md5']:
        raise ValueError(f'Cached source differs from the official file: {key}')
    source = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if source is None or source.ndim != 3 or source.shape[1] != source.shape[0] * 2:
        raise ValueError(f'Expected a full 2:1 HDR panorama: {key}')
    return np.ascontiguousarray(source[..., ::-1]), {'asset_id': key, 'asset_url': f'https://polyhaven.com/a/{key}',
                'license_id': 'CC0-1.0', 'license_url': LICENSE, 'file_url': item['url'],
                'official_md5': item['md5'], 'raw_sha256': digest(file), 'raw_bytes': file.stat().st_size}


def srgb_to_linear(values):
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055)**2.4)


def display_curve(linear):
    # One fixed highlight shoulder. The inverse is not used for structure.
    linear = np.where(linear > .67, .67 + .33 * (1 - np.exp(-np.maximum(linear - .67, 0.) / .33)), linear)
    value = np.where(linear < .0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0.)**(1 / 2.4) - .055)
    return np.rint(np.clip(value, 0., 1.) * 255).astype(np.uint8)


def projection(hdr, yaw, horizon, shift=0., shape=(H, W), focal=FOCAL_L):
    height, width = shape
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x, y = ((xx - (width - 1) / 2 - shift) / focal, (horizon - yy) / focal)
    longitude = np.arctan2(x, 1.) + np.deg2rad(yaw)
    latitude = np.arctan2(y, np.sqrt(1. + x * x))
    u = np.mod((longitude / (2 * np.pi) + .5) * hdr.shape[1] - .5, hdr.shape[1]).astype(np.float32)
    v = ((.5 - latitude / np.pi) * hdr.shape[0] - .5).astype(np.float32)
    return cv2.remap(hdr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def match_gains(plate, master):
    # Measure above the barrier in the upper sky sample. Only a gentle color
    # balance is permitted. Abrupt per-frame exposure tuning is avoided.
    section = np.s_[18:73, 110:465]
    source = np.percentile(plate[section], 52., axis=(0, 1))
    goal = np.percentile(srgb_to_linear(master[section].astype(np.float32) / 255.), 52., axis=(0, 1))
    ratio = goal / np.maximum(source, .00001)
    exposure = float(np.median(ratio))
    return exposure * np.clip((ratio / exposure)**.42, .78, 1.22)


def plan_grid(folder, keys):
    # Only the visible distant window is presented in these screens. A sample
    # being listed here does not establish that it fits the moving master.
    for key in keys:
        hdr, proof = download(folder, key)
        width, height = 240, 110
        board = Image.new('RGB', (width * 4, (height + 24) * 3), '#152532')
        draw = ImageDraw.Draw(board)
        label = ImageFont.truetype(FONT, 13)
        for index, yaw in enumerate(range(0, 360, 30)):
            image = projection(hdr, yaw, 54., shape=(height, width), focal=FOCAL_L * width / W)
            exposure = .45 / max(.0001, np.percentile(image[5:40], 52.))
            x, y = (index % 4) * width, (index // 4) * (height + 24)
            board.paste(Image.fromarray(display_curve(image * exposure)), (x, y + 24))
            draw.text((x + 4, y + 3), f'{key} {yaw}°', font=label, fill='#f1f5f7')
        board.save(folder / 'raw' / f'{key}-yaw.jpg', quality=92, subsampling=0)
        print(json.dumps(proof, ensure_ascii=False), flush=True)


def guard_alpha(original, car, cap):
    crest, tracked_cols = verified_crest(original, car, cap)
    rows = np.arange(H, dtype=np.float32)[:, None]
    masks, alpha = [], []
    for picture, vehicle, approximate in zip(original, car, crest, strict=True):
        edge, support = original_concrete_edge(picture.astype(np.float32), vehicle, approximate)
        # The water-to-cement color drop lies just below the visible rail cap.
        # Admit more source water only where the detector has reliable support.
        replace_until = np.maximum(approximate, np.where(support > .68, edge - 2.8, approximate))
        rail = rows >= replace_until[None]
        distance = cv2.distanceTransform((~vehicle).astype(np.uint8), cv2.DIST_L2, 3)
        edit = baseline.base.ease((replace_until[None] - rows) / 4.5) * baseline.base.ease(distance / 5.)
        edit[rail | vehicle] = 0.
        masks.append(rail)
        alpha.append(edit)
    return np.stack(alpha), np.stack(masks), tracked_cols


def render(folder, key, yaw, horizon, source, guard, body):
    start = time.perf_counter()
    hdr, proof = download(folder, key)
    original, car, shift, _, _, trace_sha = source
    alpha, rail, tracked_cols = guard
    gains = match_gains(projection(hdr, yaw, horizon, shift[72]) , original[72])
    guide = np.empty_like(original)
    sky = []
    for index in range(N):
        plate = display_curve(projection(hdr, yaw, horizon, shift[index]) * gains)
        edit = original[index].astype(np.float32) + alpha[index, ..., None] * (plate.astype(np.float32) - original[index])
        guide[index] = np.rint(edit).astype(np.uint8)
        sky.append(plate[12:110, 86:490])
    masked = alpha == 0
    for mask in (masked, car, rail):
        if np.any(guide[mask] != original[mask]):
            raise AssertionError('Protected source pixels changed in the panorama guide')
    if np.any((alpha > 0.) & (car | rail)):
        raise AssertionError('The guide matte overlaps protected geometry')
    edit = np.abs(guide.astype(np.int16) - original.astype(np.int16)).mean(axis=-1)
    core = alpha > .75
    step = np.abs(np.diff(np.stack(sky).astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    out = folder / key
    out.mkdir(parents=True, exist_ok=True)
    fields = out / 'controls.npz'
    np.savez_compressed(fields, guide=guide, matte=alpha, guard_vehicle=car, guard_road_barrier=rail,
                        guard_outside=masked)
    preview = out / 'control-preview.mp4'
    encode_preview(preview, guide, with_audio=True)
    identical_pcm = decoded_hash(preview, 'a') == decoded_hash(baseline.base.SIZED, 'a')
    if not identical_pcm:
        raise AssertionError('Panorama preview did not preserve the original PCM')
    report = {'stage': 'CPU guide before original H3 VAE, isolated rank-3 correction and Hypit',
              'donor': proof, 'source_sha256': body.MASTER_SHA256, 'sized_source_sha256': baseline.base.SIZED_SHA,
              'structure_sha256': trace_sha, 'controls_sha256': digest(fields), 'frames': N, 'fps': 24,
              'yaw_degrees': yaw, 'horizon_row_px': horizon, 'focal_length_px': FOCAL_L,
              'constant_rgb_gain': gains.round(5).tolist(), 'median_tracked_rail_columns': float(np.median(tracked_cols)),
              'median_core_rgb_change_0_to_255': float(np.median([x[m].mean() for x, m in zip(edit, core, strict=True)])),
              'median_editable_core_pixels': int(np.median(core.sum(axis=(1, 2)))),
              'uncomposited_background_rgb_step_p95': float(np.percentile(step, 95.)),
              'original_car_road_unmasked_pixels_changed': 0, 'preview_sha256': digest(preview),
              'preview_original_pcm_identical': identical_pcm, 'elapsed_s': round(time.perf_counter() - start, 3),
              'modelarts_requests': 0, 'hypit_outputs': 0}
    write_json(out / 'control.json', report)
    board = Image.new('RGB', (940, 64 + len(FRAMES) * 158), '#152532')
    draw = ImageDraw.Draw(board)
    title, label = (ImageFont.truetype(FONT, n) for n in (21, 16))
    draw.text((12, 10), f'{key}  实景远景投影控制', font=title, fill='#f1f5f7')
    draw.text((12, 37), '原 H3 母版、同秒实景引导与护栏放大。当前为 VAE 解码前控制。', font=label, fill='#b3dbe9')
    for row, frame in enumerate(FRAMES):
        y = 64 + row * 158
        draw.text((10, y + 54), f'{frame / 24:.2f} 秒', font=label, fill='#f1f5f7')
        for col, array in enumerate((original[frame], guide[frame], guide[frame, 104:165])):
            image = Image.fromarray(array)
            image.thumbnail((270, 152), Image.Resampling.LANCZOS)
            board.paste(image, (85 + 281 * col, y))
    board.save(out / 'comparison.jpg', quality=92, subsampling=0)
    print(json.dumps({'asset': key, 'runtime_controls': str(fields), 'median_rgb_change': report['median_core_rgb_change_0_to_255'],
                      'verified_source_pcm': identical_pcm, 'elapsed_s': report['elapsed_s']}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument('--screens', nargs='*')
    stage.add_argument('--prepare', type=Path, help='JSON list of object with asset_id, yaw_degrees and horizon_row_px')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.screens is not None:
        def screen_key(key):
            try:
                plan_grid(args.out, (key,))
            except (URLError, ConnectionError, TimeoutError, OSError, ValueError) as error:
                print(f'{key}: {error}', flush=True)
                return key

        with ThreadPoolExecutor(max_workers=4) as pool:
            unresolved = [key for key in pool.map(screen_key, args.screens or FIRST) if key]
        if unresolved:
            raise RuntimeError(f'Download or panorama validation failed for {unresolved!r}')
        return
    recipes = json.loads(args.prepare.read_bytes())
    keys = [item['asset_id'] for item in recipes]
    if len(keys) != len(set(keys)):
        raise ValueError('Count each distinct real site only once')
    body = baseline.base.adapter()
    source = baseline.master_controls(body)
    guard = guard_alpha(source[0], source[1], source[3])
    def render_recipe(item):
        render(args.out, item['asset_id'], float(item['yaw_degrees']), float(item['horizon_row_px']), source, guard, body)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(render_recipe, recipes))


if __name__ == '__main__':
    main()
