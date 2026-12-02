"""Build an offline player for already delivered six-second comparison clips."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from fractions import Fraction
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
from string import Template
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


TEMPLATE = Path(__file__).with_name('player.html')
VIDEO_ROLES = ('master', 'candidate', 'direct', 'comparison')
FOCUS_DEFAULT = 5.58


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def video_info(path: Path) -> dict:
    data = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'format=format_name:stream=codec_name,codec_type,width,height,avg_frame_rate,nb_read_frames,duration,start_time',
        '-of', 'json', '-i', str(path),
    ], timeout=60))
    streams = data['streams']
    picture = [stream for stream in streams if stream['codec_type'] == 'video']
    if len(picture) != 1 or picture[0]['codec_name'] != 'h264' or 'mp4' not in data['format']['format_name'].split(','):
        raise ValueError(f'{path.name}: expected a single H.264 picture stream in an MP4')
    picture = picture[0]
    fps = Fraction(picture['avg_frame_rate'])
    frames = int(picture['nb_read_frames'])
    duration = float(picture['duration'])
    start = float(picture.get('start_time', 0))
    if not (fps > 0 and frames > 1 and math.isfinite(duration) and duration > 0 and abs(start) < .005):
        raise ValueError(f'{path.name}: expected a zero-based, nonempty playback time line')
    if abs(duration - frames / fps) > .01:
        raise ValueError(f'{path.name}: expected a constant-rate time line')
    return {'frames': frames, 'fps': str(fps), 'seconds': duration, 'width': picture['width'],
            'height': picture['height'], 'has_audio': any(s['codec_type'] == 'audio' for s in streams)}


def figure_suffix(path: Path) -> str:
    with path.open('rb') as handle:
        header = handle.read(12)
    if header.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    if header.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if header.startswith(b'RIFF') and header[8:12] == b'WEBP':
        return '.webp'
    raise ValueError(f'{path.name}: expected a JPEG, PNG or WebP 5.58-second figure')


def copy_asset(source: Path, staging: Path, relative: str) -> dict:
    target = staging / relative
    shutil.copyfile(source, target)
    copied = digest(target)
    if copied != digest(source):
        raise ValueError(f'{source.name}: source or package changed while copying')
    return {'file': relative, 'file_sha256': copied, 'bytes': target.stat().st_size}


def poster(clip: Path, target: Path, time: float) -> None:
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-ss', f'{time:.6f}', '-i', str(clip),
        '-map', '0:v:0', '-frames:v', '1', '-an', '-q:v', '3', '-threads', '1', str(target),
    ], check=True, timeout=25)
    if not target.is_file():
        raise ValueError(f'{clip.name}: no poster at {time:.2f} s')


def package_zip(directory: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.player-zip-', dir=target.parent) as tmp:
        pending = Path(tmp) / target.name
        with ZipFile(pending, 'w') as bundle:
            for file in sorted(directory.rglob('*')):
                if file.is_file():
                    packed = ZIP_STORED if file.suffix == '.mp4' else ZIP_DEFLATED
                    bundle.write(file, file.relative_to(directory), compress_type=packed)
        pending.rename(target)


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    archive = args.zip.resolve() if args.zip else None
    if out.exists() or (archive and archive.exists()):
        raise FileExistsError('Choose a new output directory and ZIP filename')
    if archive and (archive == out or archive.is_relative_to(out)):
        raise ValueError('Write the ZIP alongside the player directory')

    media = {role: getattr(args, role).resolve(strict=True) for role in VIDEO_ROLES}
    source_manifest = args.manifest.resolve(strict=True)
    study = json.loads(source_manifest.read_bytes())
    if not isinstance(study, Mapping):
        raise ValueError('The research manifest must be a JSON object')
    frame = args.figure.resolve(strict=True)
    suffix = figure_suffix(frame)
    clips = {role: video_info(path) for role, path in media.items()}
    master, candidate = clips['master'], clips['candidate']
    if any(master[key] != candidate[key] for key in ('frames', 'fps', 'width', 'height')):
        raise ValueError('Master and candidate must share frame count, frame rate and dimensions')
    if abs(master['seconds'] - candidate['seconds']) > .005:
        raise ValueError('Master and candidate do not share the same playback duration')
    seconds = min(master['seconds'], candidate['seconds'])
    default_focus = min(FOCUS_DEFAULT, float((master['frames'] - 1) / Fraction(master['fps'])))
    focus = args.focus if args.focus is not None else study.get('focus_seconds', default_focus)
    if isinstance(focus, bool) or not isinstance(focus, (int, float)) or not math.isfinite(focus) or not 0 <= focus < seconds:
        raise ValueError('Focus time must be a finite number within the synchronized clip')

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.offline-player-', dir=out.parent) as tmp:
        staging = Path(tmp) / out.name
        for area in ('media', 'evidence'):
            (staging / area).mkdir(parents=True)
        for role, path in media.items():
            clips[role].update(copy_asset(path, staging, f'media/{role}.mp4'))
            # Posters show the actual, delivered frame. The independent clip
            # still has its own timeline, so it is not paired for measurement.
            cover_time = min(focus, (clips[role]['frames'] - 1) / Fraction(clips[role]['fps']))
            poster(staging / clips[role]['file'], staging / f'media/{role}.jpg', cover_time)
        still = copy_asset(frame, staging, f'evidence/focus{suffix}')
        receipt = copy_asset(source_manifest, staging, 'evidence/source-review.json')
        index = {'assets': clips, 'figure': still, 'review_manifest': receipt, 'focus_seconds': focus,
                 'pair_clock': {'fps': master['fps'], 'frames': master['frames'], 'seconds': seconds}}
        (staging / 'evidence/pack.json').write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        escapes = {key: html.escape(getattr(args, key)) for key in
                   ('title', 'status', 'master_label', 'candidate_label', 'direct_label')}
        page = Template(TEMPLATE.read_text(encoding='utf-8')).substitute(
            **escapes, figure_file=still['file'], focus_text=f'{focus:.2f}',
            pair_seconds=f'{seconds:g}', fps_text=f'{float(Fraction(master["fps"])):g}', pair_frames=master['frames'],
            pixel_w=master['width'], pixel_h=master['height'], direct_w=clips['direct']['width'], direct_h=clips['direct']['height'],
            comparison_w=clips['comparison']['width'], comparison_h=clips['comparison']['height'],
            settings=json.dumps({'seconds': seconds, 'focus': focus, 'candidateAudio': candidate['has_audio']}),
        )
        (staging / 'index.html').write_text(page, encoding='utf-8')
        (staging / '打开演示.txt').write_text(
            '打开 index.html 即可离线审片。\n同母版对比共享播放和拖动。H3 直出独立播放。\n'
            'media 中为原样复制的 H.264 视频。evidence 中为哈希回执、放大图和原研究清单。\n', encoding='utf-8',
        )
        staging.rename(out)
    if archive:
        package_zip(out, archive)
    return {'entry': str(out / 'index.html'), 'zip': str(archive) if archive else None, **index}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (*VIDEO_ROLES, 'figure', 'manifest', 'out'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    cli.add_argument('--zip', type=Path, help='Optional new ZIP path alongside the output')
    cli.add_argument('--title', default='汽车广告车漆编辑对照')
    cli.add_argument('--status', default='本地研究试片')
    cli.add_argument('--master-label', default='共同母版')
    cli.add_argument('--candidate-label', default='潜空间派生试片')
    cli.add_argument('--direct-label', default='H3 直出 · 独立材质对照')
    cli.add_argument('--focus', type=float, help='Focus time in seconds. Defaults to the manifest focus or 5.58 s')
    print(json.dumps(build(cli.parse_args()), ensure_ascii=False, indent=2))
