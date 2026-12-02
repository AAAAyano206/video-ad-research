#!/usr/bin/env python3
"""Deliver and verify the same-master red material pilot and its comparison."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / '.runtime' / 'paint-realism-review'
MASTER = ROOT / '.runtime' / 'fresh100' / 'sources' / 'master.mp4'
PRIOR = ROOT / '.runtime' / 'paint-detail-finish' / 'publish' / 'final' / 'delivery' / 'variants' / 'variant-001.mp4'
PRIOR_RECEIPT = ROOT / 'research' / 'paint-detail-finish' / 'evidence' / 'delivery.json'
DONOR = WORK / 'red-reference' / 'hero.mp4'
SHARED = ROOT / 'research' / 'paint-retake' / 'present.py'
SAMPLES = (64, 104, 134)
CRF = 8
ROLES = (('master', '银灰母版'), ('before', '上一轮潜空间版'),
         ('after', '红色材质试片'), ('donor', 'H3 材质参考（仅对照）'))

spec = importlib.util.spec_from_file_location('red_pilot_paint_workbench', SHARED)
if spec is None or spec.loader is None:
    raise ImportError('Cannot load the shared paint workbench.')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
shared.ROLES = ROLES
shared.SAMPLES = SAMPLES


def read(path):
    return json.loads(path.read_text())


def build(candidate, out):
    env, log = shared.encoder(out, CRF)
    result = shared.run(sys.executable, ROOT / 'research' / 'fresh100' / 'delivery.py',
                        '--master', MASTER, '--decoded', candidate, '--input-pattern', 'red.mp4',
                        '--count', '1', '--group-size', '1', '--jobs', '1',
                        '--output', out / 'delivery', '--work', out / 'hypit', env=env)
    print(result.decode(), end='', flush=True)
    manifest = read(out / 'delivery' / 'delivery.json')
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    if (manifest['status'] != 'complete' or manifest['variant_count'] != 1
            or manifest['hypit_local_operations'] != 6 or manifest['hypit_external_provider_requests']
            or len(manifest['hypit_builds']) != 2 or not manifest['audio']['pcm_identical_to_source']
            or sum(item['operation'] == 'transform' for item in calls) != 2
            or any(item['crf'] != CRF for item in calls)):
        raise ValueError('The pilot did not complete the one-variant Hypit delivery with source audio.')
    return manifest


def paint_crop(points):
    rear, front, lamp, _, window, nose = points
    return (max(0, round(rear[0] - 16)), max(0, round(min(lamp[1], window[1]) - 9)),
            min(shared.W, round(nose[0] + 10)), min(shared.H, round(max(front[1], rear[1]) + 11)))


def contact(path, clips, anchors):
    images = [shared.snapshots(clip) for clip in clips]
    margin, tile_width, tile_height, gap, row_height = 24, 356, 131, 14, 176
    sheet = Image.new('RGB', (2 * margin + 4 * tile_width + 3 * gap, 116 + 3 * row_height), '#eef4f6')
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 16), '红车材质试片 · 机盖、肩线与门板', font=shared.font(35, True), fill='#183948')
    draw.text((margin, 62), '前三列是同一机位、同一位置的裁切。H3 材质参考单独取其车身位置。',
              font=shared.font(23), fill='#315b66')
    for i, (_, label) in enumerate(ROLES):
        draw.text((margin + i * (tile_width + gap), 92), label, font=shared.font(20, True), fill='#183948')
    for row, frame in enumerate(SAMPLES):
        top = 122 + row * row_height
        draw.text((margin, top), f'{frame/shared.FPS:.2f} 秒  ·  第 {frame} 帧',
                  font=shared.font(17, True), fill='#416674')
        matched = anchors[str(frame)]
        for column, snapshots in enumerate(images):
            box = paint_crop(matched['donor' if column == 3 else 'master'])
            crop = snapshots[row].crop(box)
            scale = min(tile_width / crop.width, tile_height / crop.height)
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
            left = margin + column * (tile_width + gap) + (tile_width - crop.width) // 2
            sheet.paste(crop, (left, top + 26 + (tile_height - crop.height) // 2))
    sheet.save(path, quality=94, subsampling=0, optimize=True)


def present(candidate, out, anchors_file):
    lineage = read(candidate / 'lineage.json')
    prior = read(PRIOR_RECEIPT)
    fingerprints = {
        MASTER: lineage['master_sha256'], PRIOR: prior['variants'][0]['file_sha256'],
        DONOR: lineage['native_reference_file_sha256'], candidate / 'red.mp4': lineage['selected_picture_sha256'],
        anchors_file: lineage['matching_landmarks_sha256'],
    }
    for path, expected in fingerprints.items():
        if shared.sha(path) != expected:
            raise ValueError(f'Input differs from its research receipt: {path}')
    out.mkdir(parents=True)
    manifest = build(candidate, out)
    delivered = out / 'delivery' / 'variants' / 'variant-001.mp4'
    entry = manifest['variants'][0]
    clocks = {path: shared.layout(path) for path in (MASTER, PRIOR, delivered)}
    pcm_sha = clocks[MASTER]['pcm48k_sha256']
    if (entry['file_sha256'] != shared.sha(delivered) or entry['source_sha256'] != fingerprints[candidate / 'red.mp4']
            or manifest['master']['source_sha256'] != fingerprints[MASTER]
            or any(row['pcm48k_sha256'] != pcm_sha for row in clocks.values())):
        raise ValueError('The delivered file or comparison original audio differs from the bound source.')
    clips = (MASTER, PRIOR, delivered, DONOR)
    video = out / 'red-comparison.mp4'
    comparison = shared.four_way(clips, video, out / 'comparison-overlay.png', '红车材质对比试片', '#9a4a4d')
    if comparison['pcm48k_sha256'] != pcm_sha:
        raise ValueError('The four-way comparison lost the original sound.')
    sheet = out / 'red-contact.jpg'
    contact(sheet, clips, read(anchors_file))
    shared.save(out / 'receipt.json', {
        'categories': dict(ROLES), 'same_geometry_columns': ['master', 'before', 'after'],
        'reference_only_column': 'donor', 'master_sha256': fingerprints[MASTER],
        'previous_delivered_sha256': fingerprints[PRIOR], 'h3_reference_sha256': fingerprints[DONOR],
        'input_pilot_sha256': entry['source_sha256'], 'delivered_pilot_sha256': entry['file_sha256'],
        'comparison': comparison, 'contact_sha256': shared.sha(sheet), 'contact_frames': SAMPLES,
        'pcm48k_sha256': pcm_sha, 'crf': CRF, 'hypit_builds': manifest['hypit_builds'],
        'hypit_local_operations': manifest['hypit_local_operations'],
        'hypit_external_provider_requests': manifest['hypit_external_provider_requests'],
    })
    print(f'Pilot MP4, material comparison and verified receipt saved in {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=WORK / 'transfer')
    parser.add_argument('--anchors', type=Path, default=HERE / 'red-anchors.json')
    parser.add_argument('--out', type=Path, default=WORK / 'publish')
    args = parser.parse_args()
    present(args.candidate.resolve(), args.out.resolve(), args.anchors.resolve())
