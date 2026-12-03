"""Bind selected environment references to the original H3 jobs and original pixel coordinates."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, FRAMES, ROOT, SIZE, WORK, digest, load, video_frames, write_json


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
SEGMENTATION = ROOT / 'lienyu-h3-localized-edit/results/constraints-and-trajectories.tar.gz'
ORIGINAL_A0 = ROOT / 'h3-hypit-vehicle-edit-lab/results/runs'
R2_TRACE = ROOT / 'lienyu-h3-ad-workbench/r2/annotations'


@dataclass(frozen=True)
class Selection:
    key: str
    label: str
    seed: int
    first: int
    last: int
    crop: tuple[int, int, int, int]
    coastal_trial: bool
    use: str


SELECTIONS = (
    Selection('river-bridge', '雾河桥梁', 11213, 12, 135, (0, 0, 384, 131), True,
              '桥和河能放在海岸母版护栏外。水雾偏冷，先看它与车漆原反射是否相容。'),
    Selection('angular-museum', '折板博物馆', 9224, 6, 72, (0, 0, 384, 122), True,
              '日照与母版的晴天方向相近，建筑保留为远处立面；重点看补景后楼体尺度和玻璃反射。'),
    Selection('brick-paddock', '砖房围场', 11107, 6, 68, (0, 0, 384, 64), False,
              '只取屋檐、楼上立面和天空。围场人群与路面另选源，以免拼进母版行车路线。'),
    Selection('grass-slope', '草坡乡道', 12212, 105, 143, (0, 0, 384, 64), False,
              '能用于有坡度、阴天的路线；需要先匹配道路切线和车辆的环境反光。'),
    Selection('woodland-lodge', '林间木屋', 9208, 14, 30, (40, 0, 366, 132), False,
              '木屋是近景，后段有彩色外溢伪影。更适合换到低速靠近的镜头，并重验屋檐遮挡。'),
    Selection('orchard', '果树行列', 9221, 123, 135, (0, 0, 384, 88), False,
              '选尾部树冠清楚的窗口。果园在母版中应有近景视差和斑驳车影，需依据深度分层。'),
    Selection('dry-rock', '干燥岩坡', 9203, 20, 87, (287, 0, 384, 36), False,
              '原镜头过近，安全裁切只剩一小片岩坡。可当岩石材质参照，整景需要更宽的底图。'),
    Selection('city-viaduct', '城市高架', 9228, 58, 80, (0, 0, 384, 80), False,
              '高架的遮阴会跨过车身和路面，必须把光影变化一同编入引导。'),
    Selection('industrial-yard', '黄昏工业区', 9206, 100, 139, (0, 0, 384, 85), False,
              '电线和厂区远景清楚，亮度与晴天母版差异较大，需重照明及受控对照。'),
    Selection('concrete-studio', '混凝土摄影棚', 12101, 3, 22, (0, 0, 384, 79), False,
              '是室内材质与布局参考。先换到室内母版，再检查墙面、地面和车漆反射。'),
)


def decoded_hash(path, stream):
    options = ['-pix_fmt', 'rgb24', '-vcodec', 'rawvideo'] if stream == 'v' else ['-acodec', 'pcm_s16le']
    result = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', f'0:{stream}:0',
        *options, '-threads', '1', '-f', 'hash', '-hash', 'sha256', '-',
    ], text=True, timeout=25)
    return result.strip().removeprefix('SHA256=')


def read_segments(archive, source, select):
    job = source['job_id'].removesuffix('--T0')
    a0_folder = ORIGINAL_A0 / (job + '--A0')
    a0_video = a0_folder / 'video.mp4'
    a0_receipt, a0_history = map(load, (a0_folder / 'receipt.json', a0_folder / 'history.json'))
    replay_video = ROOT / source['source_path']
    replay_receipt = load(replay_video.with_name('receipt.json'))
    member = f'masks-segmented/{job}'
    trace = json.load(archive.extractfile(member + '.json'))
    raw = archive.extractfile(member + '.safetensors').read()
    a0_sha = digest(a0_video)
    if (a0_receipt['job_id'] != a0_folder.name or a0_receipt['status'] != 'completed'
            or a0_receipt['variant'] != 'A0' or a0_receipt['video_sha256'] != a0_sha
            or a0_receipt['prompt_id'] != a0_history['prompt'][1] or not a0_history['status']['completed']
            or replay_receipt['source_job'] != a0_folder.name
            or trace['source_video_sha256'] != a0_sha or trace['mask_sha256'] != sha256(raw).hexdigest()
            or trace['frames'] != FRAMES):
        raise ValueError(f'Original A0 and segmentation evidence do not match {job}')
    raw_hashes = {stream: decoded_hash(a0_video, stream) for stream in ('v', 'a')}
    if any(value != decoded_hash(replay_video, stream) for stream, value in raw_hashes.items()):
        raise ValueError(f'T0 replay is not decoded-pixel and PCM identical to its A0: {job}')
    header_length = int.from_bytes(raw[:8], 'little')
    meta = json.loads(raw[8:8 + header_length])['pixel_mask']
    begin, end = meta['data_offsets']
    shape = (FRAMES, SIZE[1], SIZE[0])
    if meta['dtype'] != 'U8' or tuple(meta['shape']) != shape or end - begin != np.prod(shape):
        raise ValueError(f'Unexpected trace shape for {job}')
    masks = np.frombuffer(raw, dtype=np.uint8, count=end - begin, offset=8 + header_length + begin).reshape(shape)
    x0, y0, x1, y1 = select.crop
    clearances = []
    empty = []
    for index in range(select.first, select.last + 1):
        car = masks[index] > 0
        if car.any():
            distance = cv2.distanceTransform((~car).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            clearances.append(float(distance[y0:y1, x0:x1].min()))
        else:
            empty.append(index)
    return {
        'basis': 'A0 archive vehicle segmentation, exact T0 RGB24 and PCM replay verified independently',
        'archive_path': str(SEGMENTATION.relative_to(ROOT)), 'archive_member': member,
        'a0_source_path': str(a0_video.relative_to(ROOT)), 'a0_encoded_sha256': a0_sha,
        'a0_receipt_sha256': digest(a0_folder / 'receipt.json'),
        'a0_history_sha256': digest(a0_folder / 'history.json'),
        'a0_t0_decoded_rgb24_sha256': raw_hashes['v'], 'a0_t0_decoded_pcm_sha256': raw_hashes['a'],
        'archived_source_segmentation_sha256': trace['mask_sha256'],
        'archive_direct_detection_frames_full_shot': trace['direct_detections'],
        'tested_frames_with_nonempty_vehicle_mask': len(clearances),
        'tested_frames_without_vehicle_mask': len(empty),
        'empty_vehicle_mask_frame_indices': empty,
        'minimum_clearance_px_to_archived_vehicle_mask': round(min(clearances), 3) if clearances else None,
    }


def read_r2_trace(source, select):
    case = source['job_id'].removesuffix('--base')
    path = R2_TRACE / f'{case}.json'
    annotations = load(path)
    if annotations['source_sha256'] != source['source_sha256']:
        raise ValueError(f'R2 reference trace does not match the original H3 picture: {case}')
    boxes = []
    for annotation in annotations['include'] + annotations['exclude']:
        if annotation['start_frame'] <= select.last and annotation['end_frame'] >= select.first:
            boxes.extend((x * SIZE[0], y * SIZE[1]) for field in ('polygon', 'polygon_end')
                         for x, y in annotation.get(field, ()))
    clearance = min((y - select.crop[3] + 1 for _, y in boxes), default=None)
    return {
        'basis': 'visually reviewed upper area; archived R2 partial paint and exclusion polygons support review',
        'trace_path': str(path.relative_to(ROOT)), 'trace_sha256': digest(path),
        'minimum_vertical_clearance_px_to_available_partial_trace': round(clearance, 3) if clearance is not None else None,
    }


def sources(inventory, selections):
    selected = {}
    archive_sha = SEGMENTATION.with_suffix('').with_suffix('.sha256').read_text().split()[0]
    if digest(SEGMENTATION) != archive_sha:
        raise ValueError('Vehicle segmentation archive fingerprint does not match')
    with tarfile.open(SEGMENTATION, 'r:gz') as archive:
        for select in selections:
            source = next(row for row in inventory['manifest'] if row['seed'] == select.seed)
            if digest(ROOT / source['source_path']) != source['source_sha256']:
                raise ValueError(f'Selected video differs from its verified inventory: {select.key}')
            if source['archive'] == 't0':
                trace = read_segments(archive, source, select)
                trace['archive_sha256'] = archive_sha
            elif source['archive'] == 'r2':
                trace = read_r2_trace(source, select)
            else:
                trace = {'basis': 'visually reviewed primary H3 source; no archived whole-car segmentation',
                         'visual_subject': 'vehicle-free intercut' if select.key == 'river-bridge' else 'roof-line crop'}
            selected[select.key] = asdict(select) | {'source': source, 'trace': trace}
    return selected


def review_grid(path, selected, frames, crops_only):
    sheet = Image.new('RGB', (1112, 62 + 177 * len(selected)), '#142433')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.truetype(FONT, 23)
    small = ImageFont.truetype(FONT, 17)
    draw.text((17, 10), '原 H3 环境素材库 · 光照与结构匹配前筛选', font=title, fill='white')
    draw.text((17, 41), ('左为取样位置，右为原始背景裁切。' if crops_only else '原始视频帧；黄框为取样范围。'),
              font=small, fill='#b3dbe9')
    for row, (key, pick) in enumerate(selected.items()):
        ys = row * 177 + 61
        video = frames[key]
        first, last = pick['first'], pick['last']
        first_mid_last = (first, (first + last) // 2, last)
        draw.text((17, ys + 4), f"{pick['label']} · H3 seed {pick['seed']} · f{first:03d}–{last:03d} · "
                  + ('海岸配准试验' if pick['coastal_trial'] else '供体参照'), font=small, fill='white')
        for i, frame in enumerate(first_mid_last):
            px = 17 + 364 * i
            img = Image.fromarray(video[frame])
            draw_frame = ImageDraw.Draw(img)
            crop = img.crop(pick['crop'])
            draw_frame.rectangle(pick['crop'], outline='#ffcf4a', width=2)
            img.thumbnail((342, 132), Image.Resampling.LANCZOS)
            sheet.paste(img, (px, ys + 32))
            if crops_only:
                crop.thumbnail((155, 95), Image.Resampling.LANCZOS)
                sheet.paste(crop, (px + 204, ys + 48))
            draw.text((px + 5, ys + 39), f'{frame:03d}', font=small, fill='white',
                      stroke_width=2, stroke_fill='#142433')
    sheet.save(path, quality=91, subsampling=0)


def publish(selected, out, evidence, allow_low_clearance):
    frames = {key: video_frames(ROOT / pick['source']['source_path'], pick['source']['frames'])
              for key, pick in selected.items()}
    low = []
    for key, pick in selected.items():
        pick['plate_kind'] = 'material_strip' if key in ('dry-rock', 'concrete-studio') else 'identifiable_background'
        trace = pick['trace']
        clearance = trace.get('minimum_clearance_px_to_archived_vehicle_mask')
        print(key, pick['crop'], trace.get('tested_frames_without_vehicle_mask'),
              clearance, trace.get('minimum_vertical_clearance_px_to_available_partial_trace'), flush=True)
        partial = trace.get('minimum_vertical_clearance_px_to_available_partial_trace')
        if (clearance is not None and clearance < 7) or (partial is not None and partial < 7):
            low.append(key)
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    if low and not allow_low_clearance:
        raise ValueError(f'Unsafe crop intersects or grazes the archived vehicle segmentation: {low}')
    output = out if low else evidence
    write_json(output / 'plates.json', {
        'stage': 'distinct original H3 source environments; no new generation job or delivered variant',
        'frame_coordinates': '0-based frame range inclusive; crop [x0, y0, x1, y1] bottom/right exclusive, 384×256 RGB',
        'identifiable_backgrounds': sum(pick['plate_kind'] == 'identifiable_background' for pick in selected.values()),
        'material_strips': sum(pick['plate_kind'] == 'material_strip' for pick in selected.values()),
        'sources': list(selected.values()),
    })
    items = list(selected.items())
    for start in range(0, len(items), 5):
        picked = dict(items[start:start + 5])
        review_grid(output / f'donor-plates-{start // 5 + 1}.jpg', picked, frames, True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK)
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--allow-low-clearance', action='store_true', help='Write debug pictures only for unaccepted crops')
    args = parser.parse_args()
    publish(sources(load(args.out / 'inventory.json'), SELECTIONS), args.out, args.evidence, args.allow_low_clearance)
