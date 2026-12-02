#!/usr/bin/env python3
"""Export available A/B red candidates and assemble a bound same-timestamp comparison."""

from __future__ import annotations

import argparse
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / '.runtime' / 'paint-physics-ab'
RED = ROOT / '.runtime' / 'paint-realism-review' / 'final'
BASE_AUDIT = ROOT / 'research' / 'paint-realism-review' / 'evidence' / 'audit.json'
MASTER = ROOT / '.runtime' / 'fresh100' / 'sources' / 'master.mp4'
BASE = RED / 'delivery' / 'variants' / 'variant-001.mp4'
ANCHORS = ROOT / 'research' / 'paint-realism-review' / 'red-anchors.json'
SAMPLES = (64, 104, 134)

spec = importlib.util.spec_from_file_location(
    'red_workbench', ROOT / 'research' / 'paint-realism-review' / 'present.py'
)
if spec is None or spec.loader is None:
    raise ImportError('Cannot load the existing red comparison workbench.')
red = importlib.util.module_from_spec(spec)
spec.loader.exec_module(red)
shared = red.shared


def picture_clock(path):
    data = json.loads(shared.run('ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                 '-show_streams', '-of', 'json', path))['streams'][0]
    if ((int(data['width']), int(data['height'])) != (shared.W, shared.H)
            or Fraction(data['avg_frame_rate']) != shared.FPS
            or int(data['nb_read_frames']) != shared.FRAMES
            or abs(float(data['start_time'])) > 1e-6
            or abs(float(data['duration']) - shared.FRAMES / shared.FPS) > 1e-6):
        raise ValueError(f'The comparison lane has the wrong video clock: {path}')
    return {'file_sha256': shared.sha(path), 'seconds': shared.FRAMES / shared.FPS,
            'fps': shared.FPS, 'frames': shared.FRAMES, 'width': shared.W, 'height': shared.H}


def prepare_lane(key, label, candidate, diagnostic, receipt):
    if candidate and diagnostic:
        raise ValueError(f'{key}: choose one actual candidate or one diagnostic lane.')
    if candidate:
        source, status, lane_label = candidate, 'candidate', f'{key} {label}'
    elif diagnostic:
        source, status, lane_label = diagnostic, 'diagnostic', f'{key} {label}（仅诊断）'
    else:
        source, status, lane_label = BASE, 'baseline_placeholder', f'{key} 未出片（原试片占位）'
    lane = {'id': key, 'label': lane_label, 'status': status, 'source': source,
            'input': picture_clock(source)}
    if receipt:
        method_record = red.read(receipt)
        recorded_input = method_record.get('selected_picture_sha256')
        if candidate and recorded_input is not None and recorded_input != lane['input']['file_sha256']:
            raise ValueError(f'{key}: selected file does not match method receipt.')
        lane['method_receipt_sha256'] = shared.sha(receipt)
        lane['method_selected_input_verified'] = bool(candidate and recorded_input)
    return lane


def build(out, candidates, master_sha, pcm_sha, crf):
    inputs = out / 'inputs'
    inputs.mkdir()
    for index, lane in enumerate(candidates, 1):
        shutil.copyfile(lane['source'], inputs / f'variant-{index:03}.mp4')
    env, log = shared.encoder(out, crf)
    result = shared.run(sys.executable, ROOT / 'research' / 'fresh100' / 'delivery.py',
                        '--master', MASTER, '--decoded', inputs, '--count', len(candidates),
                        '--group-size', len(candidates), '--jobs', 1, '--output', out / 'delivery',
                        '--work', out / 'hypit', env=env)
    print(result.decode(), end='', flush=True)
    manifest = red.read(out / 'delivery' / 'delivery.json')
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    all_count = len(candidates) + 1
    if (manifest['status'] != 'complete' or manifest['variant_count'] != len(candidates)
            or manifest['hypit_local_operations'] != all_count * 3
            or manifest['hypit_external_provider_requests'] or len(manifest['hypit_builds']) != 2
            or manifest['master']['source_sha256'] != master_sha
            or not manifest['audio']['pcm_identical_to_source']
            or sum(item['operation'] == 'transform' for item in calls) != all_count
            or any(item['crf'] != crf for item in calls)):
        raise ValueError('The common Hypit build manifest does not match the requests.')
    for lane, entry in zip(candidates, manifest['variants'], strict=True):
        path = out / 'delivery' / entry['file']
        verified = shared.layout(path)
        if (entry['source_sha256'] != lane['input']['file_sha256']
                or entry['file_sha256'] != verified['file_sha256'] or verified['pcm48k_sha256'] != pcm_sha):
            raise ValueError(f"Hypit media proof differs from its bound input: {lane['id']}")
        lane['shown'] = path
        lane['delivered'] = {'file': entry['file'], **verified}
    return manifest


def contact(path, lanes):
    shared.SAMPLES = SAMPLES
    anchors = red.read(ANCHORS)
    images = [shared.snapshots(lane['shown']) for lane in lanes]
    margin, width, height, gap, row_height = 24, 356, 116, 14, 166
    canvas = Image.new('RGB', (2 * margin + width * len(lanes) + gap * (len(lanes) - 1),
                               120 + len(SAMPLES) * row_height), '#eef4f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 14), '红车材质 A/B · 机盖、肩线与门板', font=shared.font(36, True), fill='#183948')
    draw.text((margin, 63), '每列按同一帧编号和坐标裁切，方便同时看亮带和边缘走位。',
              font=shared.font(22), fill='#315b66')
    for index, lane in enumerate(lanes):
        draw.text((margin + index * (width + gap), 95), lane['label'],
                  font=shared.font(19, True), fill='#183948')
    for row, frame in enumerate(SAMPLES):
        top = 130 + row * row_height
        draw.text((margin, top), f'{frame/shared.FPS:.2f} 秒  ·  第 {frame} 帧',
                  font=shared.font(17, True), fill='#416674')
        box = red.paint_crop(anchors[str(frame)]['master'])
        for col, samples in enumerate(images):
            crop = samples[row].crop(box)
            ratio = min(width / crop.width, height / crop.height)
            crop = crop.resize((round(crop.width * ratio), round(crop.height * ratio)), Image.Resampling.LANCZOS)
            left = margin + col * (width + gap) + (width - crop.width) // 2
            canvas.paste(crop, (left, top + 24 + (height - crop.height) // 2))
    canvas.save(path, quality=94, subsampling=0, optimize=True)


def present(args):
    previous = red.read(BASE_AUDIT)
    previous_delivery = red.read(RED / 'delivery' / 'delivery.json')
    mother, baseline = (shared.layout(path) for path in (MASTER, BASE))
    master_sha, pcm_sha = mother['file_sha256'], mother['pcm48k_sha256']
    if (master_sha != previous['master_sha256'] or baseline['file_sha256'] != previous['pilot_sha256']
            or master_sha != previous_delivery['master']['source_sha256']
            or baseline['file_sha256'] != previous_delivery['variants'][0]['file_sha256']
            or baseline['pcm48k_sha256'] != pcm_sha or not previous['pcm_original_identical']
            or pcm_sha != previous_delivery['audio']['source_decoded_pcm_sha256']):
        raise ValueError('The master or red baseline does not match its existing receipt.')
    lanes = [
        {'id': 'master', 'label': '银灰母版', 'status': 'source', 'source': MASTER, 'input': mother},
        {'id': 'baseline', 'label': '当前红车试片', 'status': 'baseline', 'source': BASE, 'input': baseline},
        prepare_lane('A', args.a_label, args.a, args.a_diagnostic, args.a_receipt),
        prepare_lane('B', args.b_label, args.b, args.b_diagnostic, args.b_receipt),
    ]
    candidates = [lane for lane in lanes if lane['status'] == 'candidate']
    if not candidates:
        raise ValueError('Select at least one actual A/B candidate for the Hypit build.')
    for lane in lanes:
        lane['shown'] = lane['source']
    out = args.out.resolve()
    out.mkdir(parents=True)
    manifest = build(out, candidates, master_sha, pcm_sha, args.crf)
    shared.ROLES = tuple((lane['id'], lane['label']) for lane in lanes)
    video, sheet = out / 'red-ab-comparison.mp4', out / 'red-ab-contact.jpg'
    comparison = shared.four_way([lane['shown'] for lane in lanes], video, out / 'comparison-overlay.png',
                                 '红车材质 A/B', '#9a4a4d')
    if comparison['pcm48k_sha256'] != pcm_sha:
        raise ValueError('Comparison has a different decoded PCM track than the original master.')
    contact(sheet, lanes)
    shared.save(out / 'receipt.json', {
        'lanes': [{key: value for key, value in lane.items() if key not in ('source', 'shown')}
                  for lane in lanes], 'master_sha256': master_sha, 'pcm48k_sha256': pcm_sha,
        'baseline_audit_sha256': shared.sha(BASE_AUDIT),
        'comparison': {'file': video.name, **comparison}, 'contact': {'file': sheet.name,
            'file_sha256': shared.sha(sheet), 'frames': SAMPLES, 'crop_landmarks_sha256': shared.sha(ANCHORS)},
        'hypit': {'builds': manifest['hypit_builds'], 'local_operations': manifest['hypit_local_operations'],
                  'external_provider_requests': manifest['hypit_external_provider_requests'], 'scoped_h264_crf': args.crf},
    })
    print(f'Verified comparison MP4, same-frame sheet, and readback receipt in {out}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for case, name in (('a', '遮罩去噪'), ('b', '差分反射')):
        cli.add_argument('--' + case, type=Path, help='Six-second pre-Hypit candidate video')
        cli.add_argument('--' + case + '-label', default=name)
        cli.add_argument('--' + case + '-diagnostic', type=Path, help='Reference-only lane if no candidate exists')
        cli.add_argument('--' + case + '-receipt', type=Path)
    cli.add_argument('--out', type=Path, default=WORK / 'publish')
    cli.add_argument('--crf', type=int, choices=range(0, 52), metavar='0-51', default=8)
    present(cli.parse_args())
