#!/usr/bin/env python3
"""Assemble three Hypit clips and exact same-master detail comparisons."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAINT = ROOT / 'research/paint-retake'
PREVIOUS = ROOT / 'research/paint-material-refine'
RUNTIME = ROOT / '.runtime'
SOURCE = RUNTIME / 'fresh100/sources'
TRACK = ROOT / 'research/fresh100/structure-evidence/master-structure.json'
PRIOR = RUNTIME / 'paint-material-refine/publish/final/delivery'
PARTS = RUNTIME / 'fresh100/paint-retake/edge-masks.npz'
WORK = RUNTIME / 'paint-detail-finish/publish'
BUNDLE_NAME = "automotive-ad-paint-detail-demo"

sys.path.insert(0, str(PAINT))
import present as shared
from parts import ANCHORS, component
from quality import PROTOCOL, frame_boxes, read

spec = importlib.util.spec_from_file_location('paint_material_delivery', PREVIOUS / 'deliver.py')
material_delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(material_delivery)

DETAILS = {
    'reflection': ('反光质感', (64, 104, 112, 113, 114, 134), 116, '看机盖亮带的移动、肩线高光和门板明暗。'),
    'lamp': ('近侧灯缘', (24, 64, 104, 134), 156, '看灯罩外侧喷漆金属的衔接，以及灯内结构是否保留。'),
    'mirror': ('后视镜外壳', (64, 96, 113, 134), 156, '看镜壳、亮边过渡、镜面与黑色底座。'),
    'window': ('窗线', (24, 64, 104, 134), 130, '看玻璃、原有饰条和窗下车身漆面的边界。'),
}
PART_KEYS = {'lamp_paint', 'lamp_core', 'mirror_paint', 'mirror_core', 'window_paint', 'window_core'}


def sources():
    protocol = read(PROTOCOL)
    previous = read(PREVIOUS / 'evidence/delivery.json')
    expected = {SOURCE / 'master.mp4': protocol['source_master_sha256']}
    expected.update({SOURCE / row['file']: row['sha256']
                     for row in protocol['evaluation_only_direct'].values()})
    before = {}
    for index, native in enumerate(previous['variants'], 1):
        identity = f'variant-{index:03}.mp4'
        if native['file'] != f'variants/{identity}':
            raise ValueError('Previous variants are not in the expected red, blue, green order.')
        before[identity] = PRIOR / native['file']
        expected[before[identity]] = native['file_sha256']
    if len(before) != len(shared.COLORS):
        raise ValueError('Exactly three previous variants are required.')
    for path, checksum in expected.items():
        if not path.is_file() or shared.sha(path) != checksum:
            raise ValueError(f'Frozen comparison clip does not match its receipt: {path}')
    tracking = read(TRACK)
    if tracking['h3_master_sha256'] != protocol['source_master_sha256']:
        raise ValueError('The tracked geometry belongs to another master.')
    return before, frame_boxes(protocol), [row['track_box'] for row in tracking['frame_observations']]


def load_mattes(paths):
    masks, receipts = {}, {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            keys = sorted(PART_KEYS.intersection(data.files))
            if not keys:
                raise ValueError(f'No tracked detail matte found in {path}')
            for key in keys:
                if key in masks:
                    raise ValueError(f'Duplicate tracked matte: {key}')
                array = data[key]
                if array.shape != (shared.FRAMES, shared.H, shared.W) or not np.isfinite(array).all():
                    raise ValueError(f'Unexpected dimensions or values in matte {key}')
                masks[key] = array
            receipts[path.name] = {'sha256': shared.sha(path), 'keys': keys}
    return masks, receipts


def get_samples(path, frames):
    select = '+'.join(rf'eq(n\,{frame})' for frame in frames)
    rgb = shared.run('ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', path,
                     '-map', '0:v:0', '-an', '-vf', 'select=' + select, '-fps_mode', 'passthrough',
                     '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-')
    stride = shared.W * shared.H * 3
    if len(rgb) != len(frames) * stride:
        raise ValueError(f'Missing exact-match detail frame in {path}')
    return {frame: Image.frombytes('RGB', (shared.W, shared.H), rgb[i*stride:(i+1)*stride])
            for i, frame in enumerate(frames)}


def bounds(mask):
    yy, xx = np.where(mask > 0)
    return (int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1) if len(xx) else None


def padded(box, x_pad, y_pad):
    x0, y0, x1, y1 = map(int, box)
    return max(0, x0-x_pad), max(0, y0-y_pad), min(shared.W, x1+x_pad), min(shared.H, y1+y_pad)


def crop_map(masks, car_boxes, boxes):
    with np.load(PARTS, allow_pickle=False) as reference:
        lamp = reference['lens_core']
    crops = {}
    for key, (_, samples, _, _) in DETAILS.items():
        crops[key] = {}
        for frame in samples:
            x0, y0, x1, y1 = car_boxes[frame]
            width, height = x1 - x0, y1 - y0
            if key == 'reflection':
                hood = boxes['hood'][frame]
                door = boxes['door'][frame]
                x0, y0 = min(hood[0], door[0])-15, min(hood[1], door[1])-20
                x1, y1 = max(hood[2], door[2])+19, max(hood[3], door[3])+11
                box = padded((x0, y0, x1, y1), 0, 0)
            elif key == 'lamp':
                near = bounds(lamp[frame])
                if near is None:
                    raise ValueError(f'No near-side lamp in source frame {frame}')
                inner = padded(near, 13, 9)
                paint = masks.get('lamp_paint')
                support = bounds(paint[frame, inner[1]:inner[3], inner[0]:inner[2]]) if paint is not None else None
                if support:
                    sx0, sy0, sx1, sy1 = support
                    dx, dy = inner[:2]
                    near = (min(near[0], sx0+dx), min(near[1], sy0+dy),
                            max(near[2], sx1+dx), max(near[3], sy1+dy))
                box = padded(near, 12, 8)
            elif key == 'mirror':
                paint = masks.get('mirror_paint')
                shell = bounds(paint[frame]) if paint is not None else None
                if shell is None:
                    cx, cy, *_ = component(ANCHORS, 5, frame)
                    px, py = round(x0 + cx*width), round(y0 + cy*height)
                    shell = px-14, py-16, px+12, py+5
                box = padded(shell, 15, 13)
            else:
                paint = masks.get('window_paint')
                line = bounds(paint[frame]) if paint is not None else None
                if line is None:
                    line = round(x0+.08*width), round(y0+.06*height), round(x0+.72*width), round(y0+.34*height)
                box = padded(line, 12, 11)
            crops[key][frame] = box
    return crops


def add_tile(sheet, image, crop, left, top, width, height):
    tile = image.crop(crop)
    ratio = min(width / tile.width, height / tile.height)
    resized = tile.resize((round(tile.width*ratio), round(tile.height*ratio)), Image.Resampling.LANCZOS)
    sheet.paste(resized, (left+(width-resized.width)//2, top+(height-resized.height)//2))


def detail_sheet(bundle, row, key, crops, images):
    label, samples, tile_height, note = DETAILS[key]
    margin, stride, row_height, tile_width = 24, 436, tile_height+35, 424
    sheet = Image.new('RGB', (1348, 126+len(samples)*row_height), '#101a20')
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 15), f"{row['label']}车漆 · {label}", font=shared.font(35, True), fill='#edf6f3')
    draw.text((margin, 61), note, font=shared.font(20), fill='#bed1d7')
    for i, name in enumerate(('共同母版', '上一轮交付', '本轮交付')):
        draw.text((margin+i*stride, 94), name, font=shared.font(22, True),
                  fill='#a8ecdb' if i == 2 else '#d9e5e9')
    for i, frame in enumerate(samples):
        top = 126 + i*row_height
        draw.text((margin, top), f'{frame/shared.FPS:.2f} 秒  ·  第 {frame} 帧',
                  font=shared.font(17), fill='#c4dce2')
        for col, frames in enumerate(images):
            add_tile(sheet, frames[frame], crops[frame], margin+col*stride, top+25, tile_width, tile_height)
    filename = f"frames/{row['id']}-{key}.jpg"
    sheet.save(bundle / filename, quality=95, optimize=True)
    return {'label': label, 'file': filename, 'sha256': shared.sha(bundle / filename),
            'frame_crops': {frame: crops[frame] for frame in samples}}


def summary_sheet(bundle, row, crops, images):
    frame = 134
    margin, stride, row_height, tile_width, tile_height = 20, 388, 165, 374, 128
    sheet = Image.new('RGB', (1192, 115+len(DETAILS)*row_height), '#edf3f3')
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 12), f"{row['label']} · 四个部位的同秒对照", font=shared.font(36, True), fill='#153139')
    draw.text((margin, 60), '5.58 秒，三列使用同一张母版的同一裁切位置。',
              font=shared.font(20), fill='#36555d')
    for i, name in enumerate(('共同母版', '修前', '修后')):
        draw.text((margin+i*stride, 87), name, font=shared.font(19, True),
                  fill='#077465' if i == 2 else '#36555d')
    for i, (key, (label, _, _, _)) in enumerate(DETAILS.items()):
        top = 115 + i*row_height
        draw.text((margin, top), label, font=shared.font(20, True), fill='#153139')
        for col, frames in enumerate(images):
            add_tile(sheet, frames[frame], crops[key][frame], margin+col*stride, top+24, tile_width, tile_height)
    filename = f"frames/{row['id']}-four-details.jpg"
    sheet.save(bundle / filename, quality=94, optimize=True)
    return {'file': filename, 'sha256': shared.sha(bundle / filename), 'frame': frame}


def write_page(bundle, payload):
    template = (PAINT / 'present.html').read_text()
    sections = []
    for key, (label, _, _, _) in DETAILS.items():
        state = ' open' if key == 'reflection' else ''
        sections.append(f'<details class="fig"{state}><summary>{label}同帧放大</summary>'
                        f'<a id="{key}-link" target="_blank" rel="noopener">'
                        f'<img id="{key}-image" alt="{label}，共同母版、修前和修后"></a></details>')
    links = '\n'.join(f"  link('{key}-link',row.parts['{key}'].file);"
                      f" document.getElementById('{key}-image').src=row.parts['{key}'].file;"
                      for key in DETAILS)
    replacements = {
        '三色车漆精修': '三色车漆细节精修',
        '同一母版的车漆修复。独立 H3 直出保留作对照。': '同一母版，完整四路回放与反光、灯缘、镜壳和窗线的同帧放大。',
        '<div class="clock">6 秒 · 24 fps · 同一时间轴</div>':
            f'<a class="download" href="{payload["showcase"]["file"]}" target="_blank" '
            'rel="noopener">播放展示片　同一母版 · 三种车漆</a>',
        '上一轮车漆版本': '上一轮实际 Hypit 成片',
        '本轮精修候选': '本轮细节精修成片',
        '</main>': '\n'.join(sections)+'\n</main>',
        '下载同帧对照图</a></div>': '下载同帧对照图</a><a id="details-link" class="download" download>下载四处放大图</a></div>',
        "document.getElementById('contact').src=row.contact;":
            "document.getElementById('contact').src=row.contact;\n"
            "  link('details-link',row.four_details.file);\n" + links,
    }
    for original, changed in replacements.items():
        if original not in template:
            raise ValueError(f'Missing shared player anchor: {original}')
        template = template.replace(original, changed)
    if template.count('__MANIFEST__') != 1:
        raise ValueError('Invalid shared player manifest anchor.')
    (bundle / 'index.html').write_text(template.replace('__MANIFEST__', json.dumps(payload, ensure_ascii=False)),
                                      encoding='utf-8')


def deliver(candidates, work, bundle, crf, matte_paths):
    before, boxes, car_boxes = sources()
    masks, matte_receipts = load_mattes(matte_paths)
    crops = crop_map(masks, car_boxes, boxes)
    frames = sorted({frame for _, samples, _, _ in DETAILS.values() for frame in samples})
    raw = [candidates / f'{color}.mp4' for color, _, _ in shared.COLORS]
    for path in raw:
        if not path.is_file():
            raise FileNotFoundError(f'Missing selected paint variant: {path}')
    work.mkdir(parents=True)
    for name, assets in (('before/variants', before.values()), ('selected', raw)):
        loc = work / name
        loc.mkdir(parents=True)
        for identity, path in zip(before, assets, strict=True):
            shutil.copyfile(path, loc / identity)

    master = SOURCE / 'master.mp4'
    master_samples = get_samples(master, frames)
    manifest = shared.hypit(work / 'selected', master, work, crf=crf)
    native = {item['id']: item for item in manifest['variants']}
    if len(manifest['hypit_builds']) != 2 or len(native) != len(shared.COLORS):
        raise ValueError('A Hypit master build and three-variant build were expected.')
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.paint-details-', dir=bundle.parent) as temp:
        stage = Path(temp) / 'bundle'
        stage.mkdir()
        payload = shared.present(master, work / 'before', SOURCE, work, stage, manifest)
        payload['detail_mattes'] = matte_receipts
        payload['sample_frames'] = sorted(set([*shared.SAMPLES, *frames]))
        for index, (row, selected) in enumerate(zip(payload['colors'], raw, strict=True), 1):
            receipt = native[f'variant-{index:03}']
            if receipt['source_sha256'] != shared.sha(selected) or receipt['file_sha256'] != row['clips']['after']['file_sha256']:
                raise ValueError(f"Selected picture or export fingerprint differs for {row['id']}.")
            row['selected_input_sha256'] = receipt['source_sha256']
            images = [master_samples, *(get_samples(stage / row['clips'][role]['file'], frames)
                                        for role in ('before', 'after'))]
            row['parts'] = {key: detail_sheet(stage, row, key, crops[key], images) for key in DETAILS}
            row['four_details'] = summary_sheet(stage, row, crops, images)
        payload['showcase'] = material_delivery.showcase(stage, work, payload)
        write_page(stage, payload)
        shared.save(stage / 'presentation.json', payload)
        package = material_delivery.offline_zip(stage, work / f'{BUNDLE_NAME}.zip')
        stage.rename(bundle)
    payload['offline_zip'] = package
    shared.save(work / 'presentation-receipt.json', payload)
    print(f'Verified three Hypit comparisons, exact crops and offline ZIP at {bundle}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True, help='Selected red.mp4, blue.mp4 and green.mp4.')
    parser.add_argument('--work', type=Path, default=WORK / 'final')
    parser.add_argument('--bundle', type=Path, help='Defaults to the bundle directory inside --work.')
    parser.add_argument('--mattes', type=Path, nargs='+', default=[], help='Optional source-derived NPZ detail masks.')
    parser.add_argument('--crf', type=int, choices=range(1, 52), default=8, metavar='1–51')
    args = parser.parse_args()
    candidates, work = [path.expanduser().resolve() for path in (args.candidates, args.work)]
    bundle = args.bundle.expanduser().resolve() if args.bundle else work / 'bundle'
    if bundle == work or bundle in work.parents:
        parser.error('The bundle cannot be a parent of the work directory.')
    if work.exists() or bundle.exists():
        parser.error('Choose new work and bundle destinations to preserve existing runs.')
    deliver(candidates, work, bundle, args.crf, args.mattes)


if __name__ == '__main__':
    main()
