#!/usr/bin/env python3
"""Independent matched-frame readback from archived Hypit videos."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ENV = ROOT / 'research/production-proof/environment/evidence'
RAIN = ROOT / 'research/production-proof/weather/evidence'
SUN = ROOT / 'research/breakthrough-dec04/scene/evidence'
LAMP = ROOT / 'research/breakthrough-dec04/lamp/evidence'
DUSK = ROOT / 'research/quality-round/light-lamp/evidence/taillamp'
ANNOTATIONS = ROOT / 'lienyu-h3-ad-workbench/r2/annotations/dusk-service-bay-12104.json'
Y_COEFF = np.array([.2126, .7152, .0722], dtype=np.float32)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def probe(path, video):
    selection = 'v:0' if video else 'a:0'
    keys = ('stream=width,height,avg_frame_rate,pix_fmt,color_space,color_range,codec_name'
            ':frame=best_effort_timestamp_time' if video else
            'stream=sample_rate,channels,codec_name:frame=best_effort_timestamp_time,nb_samples')
    command = ['ffprobe', '-v', 'error', '-select_streams', selection, '-show_streams',
               '-show_frames', '-show_entries', keys, '-of', 'json', str(path)]
    info = json.loads(subprocess.check_output(command))
    return info['streams'][0], info['frames']


def pcm(path):
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-i', str(path),
               '-map', '0:a:0', '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', '-f', 's16le', '-']
    data = subprocess.check_output(command)
    return len(data) // 4, hashlib.sha256(data).hexdigest()


@contextmanager
def reader(path):
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-filter_threads', '1',
               '-i', str(path), '-map', '0:v:0', '-an', '-fps_mode', 'passthrough',
               '-pix_fmt', 'rgb24', '-threads', '1', '-f', 'rawvideo', '-']
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        yield process.stdout
        if process.stdout.read(1) or process.wait(timeout=10):
            raise ValueError(f'Unexpected video frames or decoder error for {path}')
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def paired_rows(paths, fn):
    manifest = {}
    expected = None
    for label, path in paths.items():
        video, frames = probe(path, True)
        audio, audio_pts = probe(path, False)
        video_pts = [float(frame['best_effort_timestamp_time']) for frame in frames]
        sound_samples, sound_hash = pcm(path)
        width, height = video['width'], video['height']
        if (video['avg_frame_rate'] != '24/1' or len(video_pts) != 144
                or any(abs(t-i/24) > 1e-5 for i, t in enumerate(video_pts))):
            raise ValueError(f'Irregular video clock: {path}')
        clock = (width, height, frames, audio_pts, sound_samples, sound_hash)
        if expected is not None and clock != expected:
            raise ValueError(f'Picture or audio is not a matched pair: {path}')
        expected = clock
        manifest[label] = {'file': str(path.relative_to(ROOT)), 'file_sha256': digest(path),
                           'video': video, 'audio': audio, 'frames': len(frames),
                           'video_pts_first_s': video_pts[0], 'video_pts_last_s': video_pts[-1],
                           'normalized_pcm48k_stereo_samples_per_channel': sound_samples,
                           'normalized_pcm48k_stereo_sha256': sound_hash}
    rows = []
    with ExitStack() as stack:
        readers = {label: stack.enter_context(reader(path)) for label, path in paths.items()}
        for index in range(144):
            actual = {}
            for label, stream in readers.items():
                data = stream.read(width*height*3)
                if len(data) != width*height*3:
                    raise ValueError(f'Incomplete frame {index} for {paths[label]}')
                actual[label] = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            rows.append({'frame': index, 'time_s': index/24, **fn(index, actual)})
    return manifest, rows


def rgbmae(diff):
    return np.abs(diff).mean(axis=-1)


def luma(diff):
    return diff @ Y_COEFF


def ellipse(xx, yy, x, y, rx, ry):
    return ((xx-x)/rx)**2 + ((yy-y)/ry)**2 <= 1


def numbers(records, keys):
    if not records:
        raise ValueError('Empty measurement window')
    scores = {}
    for key in keys:
        samples = [row[key] for row in records]
        scores[key] = {'median': float(np.median(samples)), 'p95': float(np.percentile(samples, 95))}
    return {'frames': len(records), 'metrics': scores}


def environment():
    control = load(ENV/'record.json')

    def measure(_, frames):
        difference = frames['layered'].astype(np.float32)-frames['reflection_off']
        err = rgbmae(difference)
        target = err[139:239, 60:410]
        return {'optics_rgbmae': float(target.mean()),
                'upper_rgbmae': float(err[139:194, 60:410].mean()),
                'lower_rgbmae': float(err[194:239, 60:410].mean()),
                'optics_fraction_rgbmae_gt2': float(np.mean(target > 2)),
                'top_rgbmae': float(err[:62].mean()),
                'bottom_rgbmae': float(err[320:].mean())}

    paths = {'layered': ENV/'scene-layered-audit.mp4',
             'reflection_off': ENV/'reflection-off-audit.mp4',
             'flat_depth': ENV/'flat-depth-audit.mp4'}
    manifest, rows = paired_rows(paths, measure)
    tracks = control['tracks']
    for row in rows:
        i = row['frame']
        far, near = tracks['facade'][i], tracks['near_post'][i]
        far_flat, near_flat = tracks['flat_facade'][i], tracks['same_depth_post'][i]
        valid = (near is not None and near_flat is not None
                 and min(tracks['flat_facade_confidence'][i], tracks['facade_confidence'][i]) >= .60)
        row['layered_near_minus_far_x'] = near-far if valid else None
        row['flat_near_minus_far_x'] = near_flat-far_flat if valid else None
        row['layered_minus_flat_separation_x'] = (near-far)-(near_flat-far_flat) if valid else None
    pairs = {}
    keys = ['layered_near_minus_far_x', 'flat_near_minus_far_x', 'layered_minus_flat_separation_x']
    for label, bounds in zip(('first', 'last'), control['temporal_landmark_intervals'], strict=True):
        lo, hi = bounds
        group = [r for r in rows if lo <= r['frame'] <= hi and r[keys[0]] is not None]
        pairs[label] = {'bounds_zero_based_inclusive': bounds, **numbers(group, keys)}
    pairs['late_minus_early_median_px'] = {
        key: pairs['last']['metrics'][key]['median']-pairs['first']['metrics'][key]['median']
        for key in keys
    }
    keys = ['optics_rgbmae', 'upper_rgbmae', 'lower_rgbmae', 'optics_fraction_rgbmae_gt2',
            'top_rgbmae', 'bottom_rgbmae']
    return manifest, rows, {'all': numbers(rows, keys), 'archive_tracks_on_joint_valid_frames': pairs}


def weather():
    control = load(RAIN/'review.json')
    yy, xx = np.ogrid[:256, :384]
    poses = control['original_source']['wheels_native_pixels']

    def measure(i, frames):
        rx, ry, fx, fy = poses[i]
        pose = ellipse(xx, yy, rx-16, ry-2, 18, 6)
        rim = ellipse(xx, yy, fx, fy-14, 6, 7)
        active = frames['active'].astype(np.float32)-frames['no_spray']
        late = frames['late'].astype(np.float32)-frames['no_spray']
        native = rgbmae(frames['active'].astype(np.float32)-frames['no_native'])
        stats = {'scheduled_power': control['frames'][i]['scheduled_power'],
                 'delayed_power': control['frames'][i]['delayed_power'],
                 'native_bottom_rgbmae': float(native[225:].mean()),
                 'native_top_rgbmae': float(native[:46].mean())}
        for name, diff in [('active', active), ('late', late)]:
            stats.update({f'{name}_spray_positive_luma': float(np.maximum(luma(diff[pose]),0).mean()),
                          f'{name}_front_rim_rgbmae': float(rgbmae(diff[rim]).mean()),
                          f'{name}_top_rgbmae': float(rgbmae(diff[:46]).mean())})
        return stats

    paths = {'active': RAIN/'audit-active-light-rain.mp4', 'late': RAIN/'audit-spray-delay.mp4',
             'no_spray': RAIN/'audit-no-tire-spray.mp4', 'no_native': RAIN/'audit-native-off.mp4'}
    manifest, rows = paired_rows(paths, measure)

    def in_event(row):
        return row['scheduled_power'] >= .50 and row['delayed_power'] <= .08

    event = [r for r in rows if in_event(r)]
    silent = [r for r in rows if max(r['scheduled_power'], r['delayed_power']) <= .08]
    keys = [f'{name}_{key}' for name in ('active', 'late')
            for key in ('spray_positive_luma', 'front_rim_rgbmae', 'top_rgbmae')]
    signal = numbers(event, keys)
    event_runs = []
    for is_event, group in groupby(rows, in_event):
        if is_event:
            run = list(group)
            event_runs.append({'bounds_zero_based_inclusive': [run[0]['frame'], run[-1]['frame']],
                               **numbers(run, keys)})
    rain = signal['metrics']['active_spray_positive_luma']['median']
    delayed = signal['metrics']['late_spray_positive_luma']['median']
    return manifest, rows, {'event': signal, 'silent': numbers(silent, keys),
                             'event_ratio_of_medians': rain/delayed if delayed else None,
                             'exploratory_event_breakdown': event_runs,
                             'native_combined': numbers(rows, ['native_bottom_rgbmae', 'native_top_rgbmae'])}


def sunrise():
    control = load(SUN/'review.json')
    yy, xx = np.ogrid[:256, :384]
    indices = set(control['gates']['holdout_frames'])

    def measure(i, frames):
        mid = control['frame_checks'][i]['contact_midpoint_x']
        stats = {'holdout': i in indices, 'contact_x': mid}
        left, right = (xx < mid-12) & (yy >= 169), (xx > mid+12) & (yy >= 169)
        contact = (np.abs(xx-mid) <= 12) & (yy >= 169)
        clear = frames['no_shadow'].astype(np.float32)
        for name in ('coupled', 'opposite'):
            diff = clear-frames[name]
            falloff = np.maximum(luma(diff)-2, 0)
            a, b = float(falloff[left].sum()), float(falloff[right].sum())
            stats.update({f'{name}_right_minus_left_share': (b-a)/(a+b) if a+b else None,
                          f'{name}_dark_mass': a+b,
                          f'{name}_top_rgbmae': float(rgbmae(diff[:64]).mean()),
                          f'{name}_contact_midband_rgbmae': float(rgbmae(diff[contact]).mean())})
        return stats

    paths = {'coupled': SUN/'sunrise-coupled.mp4', 'opposite': SUN/'opposite-shadow.mp4',
             'no_shadow': SUN/'no-added-shadow.mp4'}
    manifest, rows = paired_rows(paths, measure)
    keys = [key for key in rows[0] if key not in ('frame','time_s','contact_x','holdout')]
    tested = [r for r in rows if r['holdout']]
    undefined = [r['frame'] for r in tested
                 if r['coupled_right_minus_left_share'] is None or r['opposite_right_minus_left_share'] is None]
    defined = [r for r in tested if r['frame'] not in undefined]
    return manifest, rows, {'selected_frames': len(tested), 'no_joint_shadow_signal_frames': undefined,
            'jointly_defined': numbers(defined, keys),
            'coupled_left_dominant_frames': sum(r['coupled_right_minus_left_share'] < 0 for r in defined),
            'opposite_right_dominant_frames': sum(r['opposite_right_minus_left_share'] > 0 for r in defined),
            'both_expected_same_frame': sum(r['coupled_right_minus_left_share'] < 0 <
                                            r['opposite_right_minus_left_share'] for r in defined)}


def lens_mask(i, shape, annotations):
    height, width = shape
    bitmap = Image.new('L', (width, height))
    draw = ImageDraw.Draw(bitmap)
    for annotation in annotations:
        first, last = annotation['start_frame'], annotation['end_frame']
        if first <= i <= last:
            front = np.array(annotation['polygon'])
            back = np.array(annotation.get('polygon_end', annotation['polygon']))
            interp = front+(back-front)*(i-first)/max(last-first, 1)
            polygon = np.rint(interp*[width-1, height-1]).astype(int)
            draw.polygon([tuple(point) for point in polygon], fill=1)
    return np.asarray(bitmap, dtype=bool)


def lamps():
    annotations = [r for r in load(ANNOTATIONS)['exclude'] if 'taillamp lens' in r['annotation']]
    pulses = load(LAMP/'metrics.json')['new_command_pulses_seconds']

    def measure(i, frames):
        baseline = frames['mother'].astype(np.float32)
        height, width, _ = baseline.shape
        mask = lens_mask(i, (height, width), annotations)
        _, x = np.where(mask)
        a = max(0, int(x.min())-math.ceil(.04*width))
        b = min(width, int(x.max())+math.ceil(.04*width)+1)
        stats = {'lens_pixels': int(mask.sum())}
        for name in ('two', 'single'):
            diff = frames[name]-baseline
            lower = diff[math.ceil(.75*height):, a:b]
            stats.update({f'{name}_lens_mean_luma': float(luma(diff[mask]).mean()),
                          f'{name}_lower_field_mean_luma': float(luma(lower).mean()),
                          f'{name}_top_rgbmae': float(rgbmae(diff[:96]).mean())})
        return stats

    paths = {'two': LAMP/'two-pulse.mp4', 'single': LAMP/'equal-command-single-pulse.mp4',
             'mother': DUSK/'master.mp4'}
    manifest, rows = paired_rows(paths, measure)
    windows = {'first_on': pulses[0][1:3], 'second_on': pulses[1][1:3], 'gap': (2.65, 2.94)}
    keys = [key for key in rows[0] if key not in ('frame','time_s')]
    results = {group: numbers([r for r in rows if lo <= r['time_s'] <= hi], keys)
               for group, (lo, hi) in windows.items()}
    results['both_on'] = numbers([r for r in rows
                                  if any(lo <= r['time_s'] <= hi for lo, hi in
                                         (windows['first_on'], windows['second_on']))], keys)
    return manifest, rows, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument('--check', type=Path, nargs='?', const=HERE/'results.json',
                             help='compare media, measurements and inputs against an existing result')
    destination.add_argument('--write-results', '--out', type=Path,
                             help='write a new JSON result to this explicit path')
    args = parser.parse_args()
    ffmpeg = subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]
    result = {'kind': 'new_matched_measurement_of_existing_hypit_exports',
              'new_model_jobs': 0, 'new_hypit_jobs': 0, 'population': 'four case-specific H3 mothers',
              'protocol_sha256': digest(HERE/'PROTOCOL.md'), 'script_sha256': digest(Path(__file__)),
              'versions': {'ffmpeg': ffmpeg, 'numpy': np.__version__}, 'cases': {},
              'source_jsons_sha256': {str(path.relative_to(ROOT)): digest(path) for path in
                  [ENV/'record.json', RAIN/'review.json', SUN/'review.json', LAMP/'metrics.json', ANNOTATIONS]}}
    for name, fn in [('environment', environment), ('weather', weather),
                     ('sunrise', sunrise), ('lamps', lamps)]:
        manifest, rows, stats = fn()
        result['cases'][name] = {'manifest': manifest, 'results': stats, 'frame_readback': rows}
    if args.check:
        frozen = load(args.check)
        # Runtime and script versions describe the current run. Media identities,
        # source digests and all frame values are part of the comparison.
        for key in ('versions', 'script_sha256'):
            frozen.pop(key)
        comparable = {key: value for key, value in result.items()
                      if key not in ('versions', 'script_sha256')}
        if frozen != comparable:
            changed = sorted(key for key in frozen.keys() | comparable.keys()
                             if frozen.get(key) != comparable.get(key))
            parser.exit(1, f'Readback does not match {args.check}: {", ".join(changed)}\n')
        print(f'Matched {args.check}: {len(result["cases"])} cases, '
              f'{sum(len(case["manifest"]) for case in result["cases"].values())} videos.')
        return
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    if args.write_results:
        args.write_results.write_text(output, encoding='utf-8')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
