"""Verify locally archived original H3 baselines before collecting background plates."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / '.runtime/replacement-environment-library'
ARCHIVES = {
    'original': 'lienyu-h3-ad-workbench/results/runs',
    'r2': 'lienyu-h3-ad-workbench/r2/results/runs',
    'r3': 'lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort/results/runs',
    't0': 'lienyu-h3-localized-edit/results/runs',
}
UNET = 'minimax_h3_fl2va_int8_convrot.safetensors'
VIDEO_VAE = 'minimax_h3_video_vae_int8_convrot.safetensors'
TURBO = 'minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_bf16.safetensors'
SIZE = (384, 256)
FRAMES = 144
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def video_frames(path, expected_frames=FRAMES):
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:v:0',
        '-an', '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
    ], timeout=25)
    array = np.frombuffer(raw, np.uint8).reshape(-1, SIZE[1], SIZE[0], 3)
    if array.shape[0] != expected_frames:
        raise ValueError(f'Expected {expected_frames} frames, got {array.shape[0]}')
    return array


def read_baseline(group, folder):
    receipt_path = folder / 'receipt.json'
    history_path = folder / 'history.json'
    request_path = folder / 'request.json'
    submission_path = folder / 'submission.json'
    video_path = folder / 'video.mp4'
    receipt, history, request, submission = map(load, (receipt_path, history_path, request_path, submission_path))
    graph = history['prompt'][2]
    prompt_id = history['prompt'][1]
    evidence = receipt['settings']
    expected_frames = evidence['duration'] * 24
    if (
        receipt['status'] != 'completed' or receipt['job_id'] != folder.name
        or history['status']['status_str'] != 'success' or not history['status']['completed']
        or not prompt_id or prompt_id != receipt['prompt_id'] or prompt_id != submission['prompt_id']
        or graph != request['prompt'] or receipt['video'] != video_path.name
        or digest(video_path) != receipt['video_sha256']
        or (evidence['width'], evidence['height']) != SIZE or expected_frames not in (144, 360)
    ):
        raise ValueError('Receipt, submission, request graph, execution and source video must match')
    inputs = {(item['class_type'], field, value) for item in graph.values() for field, value in item['inputs'].items()
              if isinstance(value, str) and value.endswith('.safetensors')}
    if not all((kind, field, model) in inputs for kind, field, model in (
        ('UNETLoader', 'unet_name', UNET), ('VAELoader', 'vae_name', VIDEO_VAE),
        ('LoraLoaderModelOnly', 'lora_name', TURBO),
    )):
        raise ValueError('Execution does not load the frozen original H3 UNet, video VAE and Turbo adapter')
    clips = [item['filename'] for output in history['outputs'].values() for item in output.get('images', ())
             if item.get('filename', '').endswith('.mp4') and item.get('type') == 'output']
    if len(clips) != 1 or folder.name not in clips[0]:
        raise ValueError('Original task history does not identify a single matching video output')
    media = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,avg_frame_rate,nb_frames', '-of', 'json', str(video_path)
    ], timeout=10))['streams'][0]
    if (media['width'], media['height'], media['avg_frame_rate'], int(media['nb_frames'])) != (*SIZE, '24/1', expected_frames):
        raise ValueError('Archived video does not have the expected dimensions, frame count or time base')
    scene = folder.name.split('--')[2] if group == 't0' else re.sub(r'-\d+$', '', folder.name.removesuffix('--base'))
    if group == 't0':
        replay = load(folder / 'replay-verification.json')
        traces = [item['inputs'] for item in graph.values() if item['class_type'] == 'LienyuLocalizedH3Sampler']
        if (receipt['variant'] != 'T0' or receipt.get('vector_edit') is not None
                or receipt['package'] != receipt['base_package'] or not replay.get('v') or not replay.get('a')
                or len(traces) != 1 or traces[0]['mode'] != 'record' or traces[0].get('trajectory_sha256')
                or digest(request_path) != receipt['request_sha256']
                or receipt['request_sha256'] != submission.get('request_sha256')):
            raise ValueError('Expected a verified unedited original-condition replay')
        lineage = 'T0: unedited original condition/noise replay, confirmed video and audio fingerprint'
    else:
        if receipt['variant'] is not None or receipt['package'] != receipt['base_package']:
            raise ValueError('Expected an original H3 baseline job')
        lineage = 'original H3 unedited baseline'
    return {
        'archive': group, 'scene': scene, 'job_id': folder.name, 'seed': receipt['seed'],
        'model_checkpoint': UNET, 'video_vae': VIDEO_VAE, 'stock_turbo': TURBO,
        'h3_prompt_id': prompt_id, 'remote_output_filename': clips[0], 'lineage': lineage,
        'frames': expected_frames, 'frame_rate': '24/1', 'source_size': list(SIZE),
        'source_path': str(video_path.relative_to(ROOT)), 'source_sha256': receipt['video_sha256'],
        'receipt_sha256': digest(receipt_path), 'history_sha256': digest(history_path),
        'request_sha256': digest(request_path), 'submission_sha256': digest(submission_path),
    }


def contact_sheet(out, rows, label):
    indices = (8, 36, 72, 108, 136)
    width, step = 1220, 177
    sheet = Image.new('RGB', (width, 65 + len(rows) * step), '#172a38')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.truetype(FONT, 23)
    small = ImageFont.truetype(FONT, 14)
    draw.text((11, 10), f'原 H3 归档母版供体普查 · {label}', font=title, fill='white')
    draw.text((11, 42), '全帧缩略图仅用于选取无车远景，成片指标另行核验。', font=small, fill='#bdd8e6')
    for index, row in enumerate(rows):
        frames = video_frames(ROOT / row['source_path'], row['frames'])
        y = 64 + index * step
        draw.text((11, y), f"{row['scene']} · {row['seed']}", font=small, fill='white')
        for j, index in enumerate(indices):
            frame = round(index * row['frames'] / FRAMES)
            x = 9 + j * 243
            tile = Image.fromarray(frames[frame])
            tile.thumbnail((235, 151), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x, y + 23))
            draw.text((x + 6, y + 25), f'f{frame:03d}', font=small, fill='white', stroke_width=2, stroke_fill='#1d2a33')
    sheet.save(out, quality=91, subsampling=0)


def inventory(out, overview):
    verified, rejected = [], []
    for group, relative in ARCHIVES.items():
        ending = '*--T0' if group == 't0' else '*--base'
        candidates = sorted((ROOT / relative).glob(ending))
        for folder in candidates:
            if not (folder / 'video.mp4').is_file():
                continue
            try:
                verified.append(read_baseline(group, folder))
            except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
                rejected.append({'archive': group, 'job_id': folder.name, 'reason': str(error)})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'inventory.json', {
        'stage': 'local audit of original H3 archives; no new H3, ModelArts or Hypit job',
        'verified_sources': len(verified), 'unique_original_video_hashes': len({it['source_sha256'] for it in verified}),
        'scene_labels': sorted({it['scene'] for it in verified}), 'manifest': verified, 'rejected': rejected,
    })
    if overview:
        for group in ARCHIVES:
            rows = [entry for entry in verified if entry['archive'] == group]
            for start in range(0, len(rows), 9):
                contact_sheet(out / f'inventory-{group}-{start // 9 + 1}.jpg', rows[start:start + 9], group.upper())
    print(f'{len(verified)} verified baseline videos, {len(rejected)} records excluded')
    if rejected:
        print(json.dumps(rejected, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK)
    parser.add_argument('--overview', action='store_true')
    args = parser.parse_args()
    inventory(args.out, args.overview)
