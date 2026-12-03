"""Test whether the established guarded reflection cue transfers to the new H3 river donor."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, ROOT, WORK, digest, load, write_json
from plates import EVIDENCE
from prepare_guides import baseline


BATCH_SCRIPTS = ROOT / 'research/replacement-environment-batch'
sys.path.insert(0, str(BATCH_SCRIPTS))
from surface_reflection import lab, pointset, semantics


def optics_sheet(path, plain, toned, glass):
    frames = (8, 36, 72, 104, 134)
    canvas = Image.new('RGB', (1210, 68 + len(frames) * 205), '#142433')
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 16)
    draw.text((16, 8), '雾河桥梁 · 依据新背景的车窗和肩线反光试验', font=title, fill='white')
    draw.text((16, 38), '左为只换远景，中为加入表面颜色响应，右为车窗反射区域。', font=small, fill='#b3dbe9')
    for row, index in enumerate(frames):
        y = 68 + row * 205
        visible = np.nonzero(glass[index] > .15)[1]
        x0 = max(0, int(visible.min()) - 40) if len(visible) else 0
        box = (x0, 94, min(x0 + 364, 576), 269)
        for col, image in enumerate((plain[index], toned[index], np.uint8(glass[index] * 255.))):
            x = 14 + col * 398
            name = ('只换远景', '加入车窗和肩线色响应', '参与调整的车窗区域')[col]
            draw.text((x, y), f'{index / 24:.2f} 秒  {name}', font=small, fill='white')
            crop = Image.fromarray(image).crop(box)
            crop.thumbnail((382, 174), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x, y + 24))
    canvas.save(path, quality=91, subsampling=0)


def run(background, out, evidence):
    cv2.setNumThreads(2)
    body = baseline.base.adapter()
    master, _, _, crests, _, track_sha = baseline.master_controls(body)
    details = load(background / 'control.json')
    fields = background / 'controls.npz'
    if (details['source_sha256'] != body.MASTER_SHA256 or details['controls_sha256'] != digest(fields)
            or details['donor']['key'] != 'river-bridge' or details['structure_sha256'] != track_sha):
        raise ValueError('Expected the registered river reference and its unchanged original H3 mother')
    with np.load(fields, allow_pickle=False) as frozen:
        plain, backdrop, road = frozen['guide'], frozen['matte'], frozen['guard_road_barrier']
    marks = load(body.MARKS)
    wheels_path = ROOT / '.runtime/replacement-wheel/geometry/poses.json'
    wheels = load(wheels_path)
    if marks['h3_master_sha256'] != body.MASTER_SHA256 or wheels['source_sha256'] != body.MASTER_SHA256:
        raise ValueError('Expected window and wheel traces from the same frozen mother')
    refs = [ref | {'wheels': wheel} for ref, wheel in zip(marks['frame_observations'], wheels['frames'], strict=True)]
    with np.load(baseline.base.TRACK, allow_pickle=False) as masks:
        cars = np.stack([body.resize_mask(mask).astype(bool) for mask in masks['car']])
        people = np.stack([body.resize_mask(mask).astype(bool) for mask in masks['person']])
    parts = body.load_module('river_optics_parts', body.PARTS)
    glass, coat, driver, lamps = semantics(master, cars, body, parts, refs, people)
    driver, lamps = driver & cars, lamps & cars
    road = road & ~cars
    yy, xx = np.ogrid[:baseline.H, :baseline.W]
    shifts = []
    for index, (before, after) in enumerate(zip(master, plain, strict=True)):
        matched_band = ((xx >= 418) & (xx < 564) & (yy >= crests[index][None] - 34)
                        & (yy < crests[index][None] - 13) & (backdrop[index] > .9))
        shifts.append(pointset(before, after, matched_band))
    smooth = cv2.GaussianBlur(np.array(shifts, dtype=np.float32), (1, 0), 0, sigmaY=2.8)
    candidate = plain.copy()
    rows = []
    eligible = np.maximum(glass, coat)
    for index, (original, chroma) in enumerate(zip(master, smooth, strict=True)):
        gain = .48 * glass[index] + .25 * coat[index]
        active = (gain > .02) & ~(driver[index] | lamps[index] | road[index])
        eligible[index, ~active] = 0
        color = lab(original)
        color[:, :, 1:] += chroma * gain[:, :, None]
        rgb = np.uint8(np.rint(np.clip(cv2.cvtColor(color, cv2.COLOR_LAB2RGB), 0., 1.) * 255.))
        candidate[index, active] = rgb[active]
        changed = np.any(candidate[index] != plain[index], axis=-1)
        if (changed & (driver[index] | lamps[index] | road[index] | ~cars[index])).any():
            raise AssertionError('Surface response exceeded the original tracks')
        diff = (candidate[index].astype(np.int16) - plain[index]).astype(np.float32)
        rows.append({
            'frame': index, 'measured_smoothed_environment_ab_shift': chroma.round(4).tolist(),
            'vehicle_reflection_pixels_changed': int(changed.sum()),
            'mean_rgb_change_active_reflection': round(float(np.abs(diff[changed]).mean()), 4) if changed.any() else 0.,
        })
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    matte = np.maximum(eligible, backdrop)
    locked_vehicle = cars & (eligible == 0)
    published = out / 'controls.npz'
    np.savez_compressed(published, guide=candidate, matte=matte, guard_vehicle=locked_vehicle, guard_road_barrier=road,
                        guard_driver=driver, guard_lamps=lamps, guard_outside=matte == 0)
    report = {
        'stage': 'RGB control only; chroma response on tracked glass and paint; no physical reflected image synthesis',
        'source_sha256': body.MASTER_SHA256, 'sized_source_sha256': baseline.base.SIZED_SHA,
        'controls_sha256': digest(published), 'base_river_controls_sha256': details['controls_sha256'],
        'vehicle_trace_sha256': track_sha, 'wheel_trace_sha256': digest(wheels_path),
        'comparison_frame_count': len(rows), 'new_h3_calls': 0, 'new_hypit_calls': 0,
        'changed_driver_lamp_road_outside_vehicle_pixels': 0,
        'median_frame_changed_reflection_pixels': float(np.median([row['vehicle_reflection_pixels_changed'] for row in rows])),
        'median_frame_mean_rgb_change_in_changed_reflection_pixels': float(np.median(
            [row['mean_rgb_change_active_reflection'] for row in rows])),
        'donor': details['donor'], 'frames': rows,
    }
    write_json(out / 'control.json', report)
    write_json(evidence / 'river-reflection-audit.json', report)
    optics_sheet(evidence / 'river-reflection-compare.jpg', plain, candidate, glass)
    print(report['median_frame_changed_reflection_pixels'],
          report['median_frame_mean_rgb_change_in_changed_reflection_pixels'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', type=Path, default=WORK / 'river-bridge')
    parser.add_argument('--out', type=Path, default=WORK / 'river-reflection')
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    opts = parser.parse_args()
    run(opts.background, opts.out, opts.evidence)
