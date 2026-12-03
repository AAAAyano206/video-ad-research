"""Measure paint appearance at the reference, mixed decode and delivery stages."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/paint-retake'))
import quality as qa

RUNTIME = ROOT / '.runtime'
OLD = RUNTIME / 'paint-physics-ab'
DEFAULT = RUNTIME / 'paint-b-refinement/diagnostics'
SILVER = RUNTIME / 'fresh100/sources/master.mp4'
PREVIOUS_RED = RUNTIME / 'paint-realism-review/final/delivery/variants/variant-001.mp4'
DIRECT = ROOT / '.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'
PARTS = RUNTIME / 'fresh100/paint-retake/parts-masks.npz'
FRAMES = (64, 104, 134)
PANELS = ('hood', 'shoulder', 'door')
SHAPE = (144, 256, 384)


def paint_regions(mask_path, boxes):
    with np.load(mask_path, allow_pickle=False) as masks:
        paint = masks['paint']
    with np.load(PARTS, allow_pickle=False) as parts:
        shoulder = parts['shoulder']
    if paint.shape != SHAPE or shoulder.shape != SHAPE:
        raise ValueError('Expected frozen 144×256×384 paint and shoulder masks')
    high_confidence = paint > .53
    regions = {name: np.zeros(SHAPE, dtype=bool) for name in ('hood', 'door')}
    for name, support in regions.items():
        for i, (x0, y0, x1, y1) in enumerate(boxes[name]):
            support[i, y0:y1, x0:x1] = high_confidence[i, y0:y1, x0:x1]
    regions['shoulder'] = (shoulder > 110) & high_confidence
    return regions


def decode(path, *, padded=False):
    clip = qa.all_frames(path, audio=False)
    expected = (144, 158) if padded else (144,)
    if (len(clip.frames) not in expected or clip.stream['avg_frame_rate'] != '24/1'
            or clip.pictures.shape[1:] != (256, 384, 3)):
        raise ValueError(f'Expected matching 384×256 / 24 fps media: {path}')
    return clip.pictures[:144], {
        'file_sha256': clip.file_sha256,
        'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        'decoded_frames': len(clip.frames), 'compared_frames': 144,
        'decoded_rgb_color_metadata': {key: clip.stream.get(key) for key in (
            'color_range', 'color_space', 'color_transfer', 'color_primaries')},
    }


def panel_metrics(frame, luma, support):
    count = int(np.count_nonzero(support))
    if count < 12:
        return None
    rgb = frame[support].astype(np.float32)
    red, green, blue = rgb.T
    separation = red - (green + blue) * .5
    blue_excess = blue - green
    red_paint = separation > 16
    panel_luma = luma[support]
    grad = []
    for axis in (0, 1):
        first, second = (slice(None,-1), slice(1,None))
        a, b = ((first, slice(None)), (second, slice(None))) if axis == 0 else (
            (slice(None), first), (slice(None), second))
        dy = np.abs(luma[a] - luma[b])
        grad.append(dy[support[a] & support[b]])
    gradient = np.concatenate(grad)
    return {
        'sample_count': count,
        'median_blue_minus_green_rgb': qa.q(blue_excess),
        'p80_blue_minus_green_rgb': qa.q(blue_excess, 80),
        'blue_and_red_share_pct': qa.q(100 * np.mean((blue_excess > 12) & red_paint)),
        'red_advantage_rgb': qa.q(separation),
        'median_luma_rgb': qa.q(panel_luma),
        'luma_p90_minus_p10_rgb': round(qa.q(panel_luma, 90) - qa.q(panel_luma, 10), 6),
        'neighbor_luma_gradient_p90_rgb': qa.q(gradient, 90) if gradient.size else None,
    }


def measure(video, regions):
    luma = video @ qa.LUMA
    by_panel = {
        name: [panel_metrics(frame, y, core) for frame, y, core in zip(video, luma, regions[name], strict=True)]
        for name in PANELS
    }
    summaries = {}
    for name, series in by_panel.items():
        frames = [item for item in series if item is not None]
        if len(frames) < 120:
            raise ValueError(f'Too few traced {name} frames: {len(frames)}')
        summaries[name] = {'measured_frames': len(frames)}
        for key in frames[0]:
            values = [frame[key] for frame in frames if frame[key] is not None]
            summaries[name][key] = qa.q(values) if values else None
    return summaries, by_panel


def subject_box(mask):
    y, x = np.where(mask)
    if not x.size:
        raise ValueError('No subject within the tracked crop')
    return max(0, int(x.min())-5), max(0, int(y.min())-8), min(384, int(x.max())+6), min(256, int(y.max())+20)


def contact(path, videos, columns, regions, heading, description):
    width, gutter, row_height = 323, 13, 160
    canvas = Image.new('RGB', (width * len(columns) + gutter * (len(columns)+1), 114 + row_height * len(FRAMES)), '#edf3f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((gutter, 11), heading, font=qa.presentation_font(24, True), fill='#173646')
    draw.text((gutter, 44), description, font=qa.presentation_font(14), fill='#254c60')
    for col, (_, label) in enumerate(columns):
        draw.text((gutter + col*(width+gutter), 75), label, font=qa.presentation_font(15, True), fill='#173646')
    for row, i in enumerate(FRAMES):
        top = 98 + row*row_height
        draw.text((gutter, top), f'{i/24:.2f} 秒 · 第 {i} 帧（零起算）', font=qa.presentation_font(13), fill='#315769')
        box = subject_box(np.logical_or.reduce([regions[name][i] for name in PANELS]))
        for col, (key, _) in enumerate(columns):
            left = gutter+col*(width+gutter)
            direct_box = (20, 78, 375, 208)
            image = Image.fromarray(videos[key][i]).crop(direct_box if key == 'h3_direct' else box)
            scale = min(width/image.width, 130/image.height)
            image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.LANCZOS)
            draw.rectangle((left, top+23, left+width-1, top+153), fill='#dce7eb')
            canvas.paste(image, (left+(width-image.width)//2, top+23+(130-image.height)//2))
    canvas.save(path, quality=95, subsampling=0)


def roundtrip_receipts(path, reference_sha, observed_sha):
    encoded = qa.read(OLD/'vae-physics/encode.json')
    decoded = qa.read(path.with_name('decode.json'))
    if (encoded['operation'] != 'encode' or decoded['operation'] != 'decode'
            or encoded['model'] != decoded['model'] or encoded['input_sha256'] != reference_sha
            or encoded['output_sha256'] != decoded['input_sha256'] or decoded['output_sha256'] != observed_sha):
        raise ValueError('Unmodified round-trip did not decode the original physical reference encoding')
    return {'reference_encode_sha256': qa.file_hash(OLD/'vae-physics/encode.json'),
            'plain_decode_sha256': qa.file_hash(path.with_name('decode.json')),
            'reference_encode': encoded, 'plain_decode': decoded}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = qa.frame_boxes(qa.read(qa.PROTOCOL))
    regions = paint_regions(args.mask, boxes)
    sources = {
        'silver': (SILVER, False),
        'previous_red': (PREVIOUS_RED, False),
        'old_reference_view': (OLD / 'physical/reference-144.mp4', False),
        'old_reference_vae_input': (OLD / 'physical/red-reference.mp4', True),
        'old_mixed_decode': (OLD / 'vae-physics/hero.mp4', False),
        'old_finished': (OLD / 'publish/delivery/variants/variant-002.mp4', False),
        'h3_direct': (DIRECT, False),
    }
    for key, path, padded in (('old_plain_roundtrip', args.old_roundtrip, False),
                              ('layers_only', args.layers_only, True), ('new_reference', args.new_reference, True),
                              ('new_mixed_decode', args.new_decode, False), ('new_finished', args.new_finished, False)):
        if path is not None:
            sources[key] = path, padded
    videos, receipts = {}, {}
    for key, (path, padded) in sources.items():
        videos[key], receipts[key] = decode(path.resolve(), padded=padded)
        if key != 'h3_direct':
            receipts[key]['per_panel'], receipts[key]['per_frame'] = measure(videos[key], regions)
    if args.old_roundtrip is not None:
        receipts['old_plain_roundtrip']['lineage'] = roundtrip_receipts(
            args.old_roundtrip, receipts['old_reference_vae_input']['file_sha256'],
            receipts['old_plain_roundtrip']['file_sha256'])
    definition = {
        'input_padding': 'The original B VAE input is the padded reference. Analysis compares the first 144 frames. Its shorter independently encoded 144-frame presentation view is also measured.',
        'regions': 'Frozen hood and door quality boxes and frozen tracked shoulder, intersected with the high-confidence original B paint mask (> .53), reused for every same-shot stage. Panels can overlap. A frame needs at least 12 paint pixels.',
        'summary': 'Median across valid frame-level values, weighted equally across frames. RGB values are decoded 8-bit channel levels.',
        'blue_minus_green': 'A positive blue-minus-green can indicate excess cool color in red paint, but by itself can include natural reflections. The joint share is the percentage with B-G>12 and R-(G+B)/2>16 within the same fixed region.',
        'luma_contrast': 'Rec.709 weighted gamma-encoded RGB approximation. P90-P10 within each panel plus P90 absolute difference between adjacent admitted pixels; both are local contrast proxies, not realism scores.',
        'plain_roundtrip': 'When supplied, ModelArts plain decode of the stock VAE encoding of the old B reference before any latent mixing or guard projection. Round-trip differences also include decode video encoding.',
        'mixed_decode': 'Raw VAE decode of a mixed edited latent before delta compositing and temporal stabilization. The path uses prior red latent, scaled reference difference and guard projection, which this comparison cannot isolate individually.',
        'h3_direct': 'Independent H3 direct generation for qualitative appearance. Same frame index is only a presentation convenience. Different motion, geometry and illumination prevent paired pixel metrics.',
    }
    report = {'method': definition, 'paint_mask_sha256': qa.file_hash(args.mask),
            'tracked_part_mask_sha256': qa.file_hash(PARTS), 'protocol_sha256': qa.file_hash(qa.PROTOCOL),
            'frame_times_zero_based': {str(i): round(i/24, 6) for i in FRAMES}, 'stages': receipts}
    qa.save(args.out, 'diagnostics.json', report)
    qa.save(args.out, 'diagnostics-summary.json', report | {'stages': {
        key: {name: value for name, value in item.items() if name != 'per_frame'} for key, item in receipts.items()
    }})
    stages = [('old_reference_vae_input', '旧 B 物理参考'), ('old_mixed_decode', '旧 B 混合潜变量解码'),
              ('old_finished', '旧 B Hypit 成片'), ('h3_direct', 'H3 独立直出 · 观感参照')]
    if args.old_roundtrip is None:
        stages.insert(0, ('silver', '银灰母版'))
    else:
        stages.insert(1, ('old_plain_roundtrip', '单独做 VAE 编解码'))
    contact(args.out/'stages.jpg', videos, stages, regions, '旧 B 的偏色和漆面层次从哪一步开始',
            '前四列使用同母版与同一裁切坐标。最右是已有的独立直出，车形和光照不同。')
    if args.new_finished is not None:
        final_columns = [('previous_red', '原红车'), ('old_finished','旧 B Hypit 成片')]
        if args.new_reference is not None:
            final_columns.append(('new_reference', '新 B 物理参考'))
        final_columns.extend((('new_finished','新 B Hypit 成片'), ('h3_direct','H3 独立直出 · 观感参照')))
        contact(args.out/'final-compare.jpg', videos, final_columns, regions,
                '红漆反射调整前后', '派生画面依据同母版并排核验。最右只用于比较材质观感。')
    for key, item in receipts.items():
        if 'per_panel' in item:
            values = {region: (row['median_blue_minus_green_rgb'], row['blue_and_red_share_pct'], row['luma_p90_minus_p10_rgb'])
                      for region, row in item['per_panel'].items()}
            print(key, values)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', default=DEFAULT, type=Path)
    cli.add_argument('--mask', default=OLD/'physical/masks.npz', type=Path)
    cli.add_argument('--old-roundtrip', type=Path)
    cli.add_argument('--layers-only', type=Path)
    cli.add_argument('--new-reference', type=Path)
    cli.add_argument('--new-decode', type=Path)
    cli.add_argument('--new-finished', type=Path)
    run(cli.parse_args())
