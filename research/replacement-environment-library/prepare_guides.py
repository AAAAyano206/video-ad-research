"""Register original H3 far-background plates to the frozen coastal shot on CPU."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, ROOT, WORK, digest, load, video_frames, write_json
from plates import EVIDENCE, decoded_hash


REUSE = Path(__file__).resolve().parent.parent / 'replacement-environment-batch/prepare.py'
SPEC = importlib.util.spec_from_file_location('archived_environment_baseline', REUSE)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)
HEIGHT, WIDTH, COUNT = baseline.H, baseline.W, baseline.N
HORIZONTAL_SCALE = 1.9
EDGE_BAND_PX = 4.0


@dataclass(frozen=True)
class Projection:
    horizontal_scale: float = HORIZONTAL_SCALE
    anchored_vertical_scale: float | None = None
    upper_fade_px: float = 18.0


def verified_crest(rgb, vehicle, cap):
    crest = cap - 4.0
    rows = [baseline.visible_barrier(frame, guard, approx) for frame, guard, approx in zip(rgb, vehicle, cap, strict=True)]
    tracked, support = zip(*rows, strict=True)
    smooth = cv2.GaussianBlur(np.stack(tracked), (1, 0), 0, sigmaY=1.6)
    entry_ramp = baseline.base.ease((np.arange(COUNT, dtype=np.float32) - 24) / 30)[:, None]
    return crest + entry_ramp * (smooth - crest), support


def encode_preview(path, rgb, with_audio=False):
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', '24', '-i', '-']
    if with_audio:
        cmd += ['-i', str(baseline.base.SIZED), '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'copy']
    cmd += ['-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
            '-threads', '2', '-movflags', '+faststart', str(path)]
    subprocess.run(cmd, input=rgb.tobytes(), check=True, timeout=60)


def comparison(path, rgb, guide, label):
    width, row_height = 1164, 240
    frames = (8, 36, 72, 104, 134)
    sheet = Image.new('RGB', (width, 81 + len(frames) * row_height), '#142433')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.truetype(FONT, 26)
    small = ImageFont.truetype(FONT, 16)
    draw.text((16, 8), f'{label} · 同一海岸母版远景配准', font=title, fill='white')
    draw.text((16, 44), '原 H3 供体与母版画面 · 编解码前引导 · 右栏放大护栏、车顶与新远景',
              font=small, fill='#b3dbe9')
    for row, index in enumerate(frames):
        y = 80 + row * row_height
        for col, (pixels, caption) in enumerate(((rgb, '原 H3 母版'), (guide, 'RGB 配准引导'))):
            x = 16 + col * 380
            draw.text((x, y), f'{index / 24:.2f} 秒  {caption}', font=small, fill='white')
            img = Image.fromarray(pixels[index])
            img.thumbnail((343, 212), Image.Resampling.LANCZOS)
            sheet.paste(img, (x, y + 23))
        for j, (pixels, caption) in enumerate(((rgb, '修前'), (guide, '引导'))):
            zoom = Image.fromarray(pixels[index]).crop((22, 90, 474, 200))
            zoom = zoom.resize((350, 85), Image.Resampling.LANCZOS)
            x, zy = 776, y + 22 + 102 * j
            sheet.paste(zoom, (x, zy))
            draw.text((x + 8, zy + 3), caption, font=small, fill='white', stroke_width=2, stroke_fill='#142433')
    sheet.save(path, quality=92, subsampling=0)


def prepare(pick, master, body, runtime, evidence, preview, projection=Projection()):
    start_clock = time.perf_counter()
    key = pick['key']
    source = ROOT / pick['source']['source_path']
    if digest(source) != pick['source']['source_sha256']:
        raise ValueError(f'Selected donor changed since source validation: {key}')
    x0, y0, x1, y1 = pick['crop']
    source_rgb = video_frames(source, pick['source']['frames'])
    frames = np.ascontiguousarray(source_rgb[pick['first']:pick['last'] + 1, y0:y1, x0:x1])
    offsets, consensus = baseline.track_plate(frames)
    timeline, interpolated, nearest = baseline.donor_frames_on_timeline(frames, True)
    along = np.interp(timeline, np.arange(len(frames)), offsets[:, 0])
    # Keep the source sample inside its proven car-free rectangle, including
    # for handheld motion at both ends. Limiting compensation is reported.
    rgb, vehicle, shift, cap, track_support, trace_sha = master
    max_correction = (frames.shape[2] - 1) / 2 - (WIDTH / 2 + np.abs(shift)) / projection.horizontal_scale - 3
    if np.any(max_correction < 0):
        raise ValueError(f'{key} cannot cover the master field of view with the selected horizontal scale')
    max_correction = np.minimum(max_correction, 17.0)
    correction = np.clip(along, -max_correction, max_correction)
    crests, barrier_support = verified_crest(rgb, vehicle, cap)
    xx, yy = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    guide = np.empty_like(rgb)
    mattes = np.empty(rgb.shape[:3], dtype=np.float32)
    behind = np.empty(rgb.shape[:3], dtype=bool)
    per_frame = []
    for index, plate in enumerate(interpolated):
        crest = crests[index][None]
        alpha = baseline.base.ease((crest - yy) / EDGE_BAND_PX)
        alpha[vehicle[index]] = 0
        x = ((xx - WIDTH / 2.0 - shift[index]) / projection.horizontal_scale
             + (plate.shape[1] - 1) / 2.0 + correction[index])
        if projection.anchored_vertical_scale is None:
            vertical_ratio = np.clip(yy / crest, 0.0, 1.0)
            y = (plate.shape[0] - 2.0) * vertical_ratio
        else:
            # Anchor the lower donor strip to the measured barrier. Keep the
            # donor's vertical scale bounded and use the mother's upper sky.
            donor_y = (plate.shape[0] - 2.0) + (yy - crest) / projection.anchored_vertical_scale
            alpha *= baseline.base.ease(donor_y * projection.anchored_vertical_scale / projection.upper_fade_px)
            y = np.clip(donor_y, 0.0, plate.shape[0] - 2.0)
        if not (x.min() > 1 and x.max() < plate.shape[1] - 2 and y.max() < plate.shape[0] - 1):
            raise AssertionError('Projection exceeded the validated bounds of the source crop')
        mapped = cv2.remap(plate, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        current = rgb[index]
        mixed = current.astype(np.float32) + alpha[:, :, None] * (mapped.astype(np.float32) - current)
        guide[index] = np.rint(mixed).astype(np.uint8)
        mattes[index] = np.minimum(alpha * 2.25, 1.0)
        behind[index] = yy >= crest
        per_frame.append({
            'coastal_frame': index, 'archive_frame_float': round(float(timeline[index]) + pick['first'], 4),
            'master_horizontal_shift_px': round(float(shift[index]), 4),
            'donor_measured_horizontal_drift_px': round(float(along[index]), 4),
            'donor_applied_compensation_px': round(float(correction[index]), 4),
            'x_min_sample_px_in_crop': round(float(x.min()), 4),
            'x_max_sample_px_in_crop': round(float(x.max()), 4),
        })
    changed = np.any(guide != rgb, axis=-1)
    outside = mattes == 0
    protected = {'vehicle': vehicle, 'road_barrier': behind, 'outside': outside}
    changes = {name: int(np.count_nonzero(changed & guard)) for name, guard in protected.items()}
    if any(changes.values()) or not changed.any(axis=(1, 2)).all():
        raise AssertionError('The RGB guide produced an empty frame or modified protected pixels')
    core = mattes > .6
    delta = np.abs(guide.astype(np.int16) - rgb).mean(axis=-1)
    frame_deltas = [float(delta[i][core[i]].mean()) for i in range(COUNT)]
    out = runtime / key
    out.mkdir(parents=True, exist_ok=True)
    fields = out / 'controls.npz'
    np.savez_compressed(fields, guide=guide, matte=mattes, guard_vehicle=vehicle,
                        guard_road_barrier=behind, guard_outside=outside)
    report = {
        'stage': 'RGB control before H3 VAE, isolated weights and Hypit',
        'label': pick['label'], 'source_sha256': body.MASTER_SHA256,
        'sized_source_sha256': baseline.base.SIZED_SHA, 'controls_sha256': digest(fields),
        'structure_sha256': trace_sha, 'frames': COUNT, 'frames_per_second': 24, 'donor': pick,
        'rendered_reference_frames_used': len(frames), 'horizontal_scale': projection.horizontal_scale,
        'barrier_anchored_vertical_scale': projection.anchored_vertical_scale,
        'upper_fade_px': projection.upper_fade_px if projection.anchored_vertical_scale is not None else None,
        'per_frame': per_frame, 'horizontal_compensation_limited_steps': int(np.count_nonzero(along != correction)),
        'donor_motion_consensus_steps': sum(count >= 5 for count in consensus),
        'donor_motion_total_steps': len(consensus) - 1,
        'donor_vertical_motion_px_diagnostic': [float(offsets[:, 1].min()), float(offsets[:, 1].max())],
        'master_camera_consensus_frames': sum(count >= 5 for count in track_support),
        'source_columns_with_barrier_evidence': list(barrier_support),
        'plate_retime_continuity': {'nearest': baseline.donor_continuity(nearest),
                                    'optical_flow': baseline.donor_continuity(interpolated)},
        'changed_protected_pixels': changes, 'edited_frames': int(changed.any(axis=(1, 2)).sum()),
        'editable_core_frame_median_rgb_mae': round(float(np.median(frame_deltas)), 4),
        'editable_core_frame_median_changed_pixels': int(np.median(changed.sum(axis=(1, 2)))),
        'local_cpu_prepare_including_source_decode_and_control_save_s': round(time.perf_counter() - start_clock, 3),
        'new_modelarts_h3_calls': 0, 'new_hypit_calls': 0,
    }
    if preview:
        preview_path = out / 'control-preview.mp4'
        encode_preview(preview_path, guide, with_audio=True)
        report['control_preview_sha256'] = digest(preview_path)
        report['control_preview_source_audio_pcm_identical'] = (
            decoded_hash(preview_path, 'a') == decoded_hash(baseline.base.SIZED, 'a')
        )
        if not report['control_preview_source_audio_pcm_identical']:
            raise AssertionError('The CPU preview must retain the original audio')
    write_json(out / 'control.json', report)
    evidence.mkdir(parents=True, exist_ok=True)
    comparison(evidence / f'{key}-cpu-guide.jpg', rgb, guide, pick['label'])
    print(key, json_summary(key, report), flush=True)
    return report


def json_summary(key, report):
    fields = (
        'frames', 'rendered_reference_frames_used', 'donor_motion_consensus_steps', 'donor_motion_total_steps',
        'horizontal_compensation_limited_steps', 'donor_vertical_motion_px_diagnostic', 'plate_retime_continuity',
        'edited_frames', 'editable_core_frame_median_rgb_mae', 'editable_core_frame_median_changed_pixels',
        'changed_protected_pixels', 'new_modelarts_h3_calls', 'new_hypit_calls',
        'local_cpu_prepare_including_source_decode_and_control_save_s', 'horizontal_scale',
        'barrier_anchored_vertical_scale',
    )
    return {'key': key, 'stage': report['stage'], 'control_sha256': report['controls_sha256'],
            'donor_video_sha256': report['donor']['source']['source_sha256'],
            'source_sha256': report['source_sha256']} | {field: report[field] for field in fields} | {
                field: report[field] for field in ('control_preview_sha256', 'control_preview_source_audio_pcm_identical')
                if field in report
            }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plates', type=Path, default=EVIDENCE / 'plates.json')
    parser.add_argument('--out', type=Path, default=WORK)
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    body = baseline.base.adapter()
    master = baseline.master_controls(body)
    picks = [pick for pick in load(args.plates)['sources'] if pick['coastal_trial']]
    reports = {pick['key']: prepare(pick, master, body, args.out, args.evidence, args.preview) for pick in picks}
    write_json(args.evidence / 'coastal-cpu-guide-audit.json',
               {'reports': [json_summary(key, report) for key, report in reports.items()]})
