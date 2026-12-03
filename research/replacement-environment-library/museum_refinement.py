"""Repair the museum-water seam on the same H3 shot and compare tracked reflection scopes."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inventory import FONT, ROOT, WORK, digest, load, video_frames, write_json
from plates import EVIDENCE, decoded_hash
from prepare_guides import baseline, encode_preview, verified_crest
from river_reflection import lab, pointset, semantics


H, W, N = baseline.H, baseline.W, baseline.N
FRAMES = (8, 24, 36, 72, 104, 134)
Y, X = np.mgrid[:H, :W].astype(np.float32)


def water_chroma(image):
    return np.minimum(image[..., 1] - image[..., 0], image[..., 2] - image[..., 0])


def original_concrete_edge(rgb, moving_car, old_crest):
    """Locate the water-to-concrete drop only where two original channels agree."""
    valid = (~cv2.dilate(moving_car.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.float32)
    coverage = cv2.GaussianBlur(valid, (15, 1), 3)
    scores = []
    for values in (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), water_chroma(rgb)):
        scores.append(cv2.GaussianBlur(values * valid, (15, 1), 3) / np.maximum(coverage, .01))
    luma, cyan = scores
    cols = np.arange(W)
    rows = np.clip(np.rint(old_crest).astype(int)[None] + np.arange(-2, 22)[:, None], 10, H - 10)
    fall = luma[rows - 2, cols] - luma[rows + 2, cols]
    before = cyan[rows - 3, cols]
    after = cyan[rows + 3, cols]
    criteria = ((before > 13.) & (after < 14.) & (before - after > 11.) & (fall > 22.)
                & (coverage[rows - 2, cols] > .8) & (coverage[rows + 2, cols] > .8)
                & (valid[rows - 2, cols] > 0) & (valid[rows + 2, cols] > 0))
    score = np.where(criteria, fall + 1.2 * (before - after), -1.)
    best = score.argmax(axis=0)
    reliable = score[best, cols] > 34.
    edge = rows[best, cols].astype(np.float32)
    support = cv2.GaussianBlur(reliable[None].astype(np.float32), (13, 1), 2.5)[0]
    filtered = cv2.GaussianBlur((edge * reliable)[None], (13, 1), 2.5)[0] / np.maximum(support, .01)
    return np.where(support >= .68, filtered, old_crest + 2.6), support * (support >= .68)


def source_arrays(background):
    details_file = background / 'control.json'
    details = load(details_file)
    file = background / 'controls.npz'
    donor = details['donor']
    original_donor = ROOT / donor['source']['source_path']
    if (donor['key'] != 'angular-museum' or details['controls_sha256'] != digest(file)
            or donor['source']['source_sha256'] != digest(original_donor)):
        raise ValueError('Expected the exact archived museum guide and same original H3 donor')
    x0, y0, x1, y1 = donor['crop']
    source = video_frames(original_donor, donor['source']['frames'])
    plate = np.ascontiguousarray(source[donor['first']:donor['last'] + 1, y0:y1, x0:x1])
    _, remapped, _ = baseline.donor_frames_on_timeline(plate, True)
    with np.load(file, allow_pickle=False) as fields:
        return details, remapped, fields['guide'], fields['matte']


def geom_pass(master, vehicle, shift, crest, details, planes, old, old_matte):
    geometry, mattes, rails, changed_bands = [], [], [], []
    before_stats, after_stats, rows = [], [], []
    for index, (rgb, plate) in enumerate(zip(master, planes, strict=True)):
        native = rgb.astype(np.float32)
        edge, support = original_concrete_edge(native, vehicle[index], crest[index])
        # The detected drop is below the top of the highlighted cap. Leave a
        # separate buffer, and require original-water color above that cap.
        concrete_guard = edge - 2.6
        rail = (Y >= concrete_guard[None]) & ~vehicle[index]
        band = (Y >= crest[index][None] - 4.) & (Y < concrete_guard[None]) & ~vehicle[index]
        cyan = water_chroma(native)
        water = baseline.base.ease((cyan - 9.) / 13.)
        extent = baseline.base.ease((concrete_guard[None] - Y) / 2.35)
        alpha = band.astype(np.float32) * extent * water * support[None]
        strength = np.maximum(alpha, baseline.base.ease((crest[index][None] - Y) / 4.))
        active = band & (alpha > 0.)
        step = details['per_frame'][index]
        x = ((X - W / 2 - shift[index]) / details['horizontal_scale']
             + (plate.shape[1] - 1) / 2 + step['donor_applied_compensation_px'])
        y = (plate.shape[0] - 2) * np.clip(Y / crest[index][None], 0., 1.)
        donor_pixel = cv2.remap(plate, x, y, cv2.INTER_LINEAR).astype(np.float32)
        if x.min() <= 1 or x.max() >= plate.shape[1] - 2:
            raise AssertionError('Updated seam samples exceeded the archived car-free donor crop')
        revised = old[index].copy()
        revised[active] = np.uint8(np.rint(native[active] + strength[active, None] * (donor_pixel - native)[active]))
        revised[rail] = rgb[rail]
        matte = np.maximum(old_matte[index], np.minimum(alpha * 2.25, 1.))
        matte[rail | vehicle[index]] = 0
        revised[matte == 0] = rgb[matte == 0]
        measure = band & (cyan >= 19.) & (support[None] > .68)
        donor_color = water_chroma(donor_pixel)
        before = np.maximum(water_chroma(old[index].astype(np.float32)) - donor_color, 0.)
        after = np.maximum(water_chroma(revised.astype(np.float32)) - donor_color, 0.)
        before_stats.extend(before[measure])
        after_stats.extend(after[measure])
        old_blue = int(np.count_nonzero((before > 12.) & measure))
        new_blue = int(np.count_nonzero((after > 12.) & measure))
        rows.append({
            'frame': index, 'confident_rail_columns': int(np.count_nonzero(support > .68)),
            'source_coast_pixels_measured': int(measure.sum()),
            'blue_excess_pixels_before': old_blue, 'blue_excess_pixels_after': new_blue,
            'neutral_concrete_safeguard_restored_pixels': int(np.count_nonzero(np.any(old[index] != rgb, axis=-1) & rail)),
            'background_seam_pixels_changed': int(np.count_nonzero(np.any(revised != old[index], axis=-1))),
        })
        geometry.append(revised)
        mattes.append(matte)
        rails.append(rail)
        changed_bands.append(active)
    values = {
        'source_coast_pixels_measured': len(before_stats),
        'blue_excess_over_reference_gt12_pixels_original_guide': sum(r['blue_excess_pixels_before'] for r in rows),
        'blue_excess_over_reference_gt12_pixels_revised_guide': sum(r['blue_excess_pixels_after'] for r in rows),
        'blue_excess_mean_per_pixel_before': round(float(np.mean(before_stats)), 4),
        'blue_excess_mean_per_pixel_after': round(float(np.mean(after_stats)), 4),
        'early_48_frames_blue_excess_px_before': sum(r['blue_excess_pixels_before'] for r in rows[:48]),
        'early_48_frames_blue_excess_px_after': sum(r['blue_excess_pixels_after'] for r in rows[:48]),
        'frame_rows': rows,
    }
    return np.stack(geometry), np.stack(mattes), np.stack(rails), np.stack(changed_bands), values


def surface_pass(body, original, background, exact_car, barriers, crest, trace_sha):
    marks = load(body.MARKS)
    wheels = load(ROOT / '.runtime/replacement-wheel/geometry/poses.json')
    if (marks['mask_sha256'] != trace_sha or marks['h3_master_sha256'] != body.MASTER_SHA256
            or wheels['source_sha256'] != body.MASTER_SHA256):
        raise ValueError('Expected the same original H3 optics and wheel tracks')
    refs = [ref | {'wheels': wheels} for ref, wheels in zip(marks['frame_observations'], wheels['frames'], strict=True)]
    with np.load(baseline.base.TRACK, allow_pickle=False) as masks:
        people = np.stack([body.resize_mask(mask).astype(bool) for mask in masks['person']])
    parts = body.load_module('museum_optics_parts', body.PARTS)
    glass, paint, driver, lamps = semantics(original, exact_car, body, parts, refs, people)
    driver, lamps = driver & exact_car, lamps & exact_car
    changes, samples = [], []
    for index, (src, dst) in enumerate(zip(original, background, strict=True)):
        band = ((X >= 442) & (X <= 564) & (Y >= crest[index][None] - 47.) & (Y <= crest[index][None] - 12.))
        try:
            changes.append(pointset(src, dst, band))
            samples.append('matching lower background area')
        except ValueError:
            changes.append(pointset(src, dst))
            samples.append('established broad daylight sample')
    changes = cv2.GaussianBlur(np.clip(changes, -10., 10.).astype(np.float32), (1, 0), 0, sigmaY=2.8)
    modified = background.copy()
    optical_matte = np.zeros(original.shape[:3], np.float32)
    colors = []
    for index, source in enumerate(original):
        gain = .43 * glass[index] + .19 * paint[index]
        allow = (gain > .03) & ~(driver[index] | lamps[index] | barriers[index]) & exact_car[index]
        values = lab(source)
        values[..., 1:] += gain[..., None] * changes[index]
        corrected = np.uint8(np.rint(cv2.cvtColor(values, cv2.COLOR_LAB2RGB).clip(0., 1.) * 255.))
        modified[index, allow] = corrected[allow]
        optical_matte[index, allow] = np.maximum(paint[index], glass[index])[allow]
        delta = np.abs(modified[index].astype(np.int16) - background[index])
        hit = np.any(delta != 0, axis=-1)
        colors.append({
            'frame': index, 'sample': samples[index], 'source_to_museum_reference_chroma_ab': changes[index].round(4).tolist(),
            'glass_paint_reflection_pixels_changed': int(hit.sum()),
            'mean_rgb_change_in_pixels_changed': round(float(delta[hit].mean()), 4) if hit.any() else 0.0,
        })
    return modified, optical_matte, driver, lamps, colors


def comparison(path, rgb, before, geom, after):
    width, stride = 1410, 175
    sheet = Image.new('RGB', (width, 74 + stride * len(FRAMES)), '#142433')
    draw = ImageDraw.Draw(sheet)
    header = ImageFont.truetype(FONT, 23)
    small = ImageFont.truetype(FONT, 16)
    draw.text((16, 10), '折板博物馆 · 混凝土上沿与车窗反光', font=header, fill='white')
    draw.text((16, 42), '同一母版、同一原 H3 博物馆供体。右两列分别只修背景接缝、再加入局部反光色响应。',
              font=small, fill='#b3dbe9')
    for row, frame in enumerate(FRAMES):
        y = 73 + row * stride
        for col, (clip, label) in enumerate(((rgb, '原 H3 母版'), (before, '修前'), (geom, '接缝修后'),
                                             (after, '接缝与反光引导'))):
            x = 14 + col * 347
            draw.text((x, y), f'{frame / 24:.2f} 秒  {label}', fill='white', font=small)
            canvas = Image.fromarray(clip[frame])
            crop = canvas.crop((62, 115, 570, 237))
            crop.thumbnail((325, 85), Image.Resampling.LANCZOS)
            sheet.paste(crop, (x, y + 24))
            canvas.thumbnail((120, 66), Image.Resampling.LANCZOS)
            sheet.paste(canvas, (x, y + 104))
    sheet.save(path, quality=92, subsampling=0)


def run(background, out, evidence):
    started = time.perf_counter()
    cv2.setNumThreads(2)
    body = baseline.base.adapter()
    original, vehicle, shift, cap, _, trace_sha = baseline.master_controls(body)
    details, plates, before, initial_alpha = source_arrays(background)
    if details['source_sha256'] != body.MASTER_SHA256 or details['structure_sha256'] != trace_sha:
        raise ValueError('Expected the same original coastal master and trajectories')
    old_crest, _ = verified_crest(original, vehicle, cap)
    geom, environment_alpha, rails, repaired, edge = geom_pass(original, vehicle, shift, old_crest, details,
                                                               plates, before, initial_alpha)
    with np.load(baseline.base.TRACK, allow_pickle=False) as masks:
        cars = np.stack([body.resize_mask(mask).astype(bool) for mask in masks['car']])
    after, reflections, driver, lamps, rows = surface_pass(body, original, geom, cars, rails, old_crest, trace_sha)
    matte = np.maximum(environment_alpha, reflections)
    protections = {'guard_road_barrier': rails, 'guard_vehicle': vehicle & (reflections == 0),
                   'guard_driver': driver, 'guard_lamps': lamps, 'guard_outside': matte == 0}
    changes = np.any(after != original, axis=-1)
    if any(np.any(changes & guard) or np.any((matte > 0) & guard) for guard in protections.values()):
        raise AssertionError('Physical rail, vehicle or driver protection was exceeded')
    if np.any(np.any(geom != original, axis=-1) & vehicle) or np.any(np.any(geom != before, axis=-1) & ~(rails | repaired)):
        raise AssertionError('The geometry-only correction must remain within the verified rim or rail guard.')
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    controls = out / 'controls.npz'
    np.savez_compressed(controls, guide=after, matte=matte, **protections)
    previews = {'geometry': out / 'seam-only-preview.mp4', 'full': out / 'seam-and-reflection-preview.mp4'}
    for key, image in (('geometry', geom), ('full', after)):
        encode_preview(previews[key], image, with_audio=True)
    original_pcm = decoded_hash(baseline.base.SIZED, 'a')
    if any(decoded_hash(path, 'a') != original_pcm for path in previews.values()):
        raise AssertionError('The CPU guide preview changed the original audio.')
    audit = {
        'stage': '144-frame RGB repair and reflection guide before H3 VAE and Hypit', 'frames': N, 'fps': 24,
        'source_sha256': body.MASTER_SHA256, 'sized_source_sha256': baseline.base.SIZED_SHA,
        'structure_sha256': trace_sha, 'controls_sha256': digest(controls),
        'before_controls_sha256': details['controls_sha256'], 'donor': details['donor'],
        'unchanged_protected_pixels': {key: int(guard.sum()) for key, guard in protections.items()},
        'changed_protected_pixels': {key: 0 for key in protections}, 'exact_pcm_in_both_previews': True,
        'background_repair': edge, 'median_reflection_pixels': float(np.median(
            [row['glass_paint_reflection_pixels_changed'] for row in rows])),
        'median_frame_reflection_mean_abs_rgb_change': float(np.median(
            [row['mean_rgb_change_in_pixels_changed'] for row in rows])),
        'reflectance_frame_rows': rows, 'preview_video_sha256': {key: digest(path) for key, path in previews.items()},
        'local_cpu_including_preview_save_s': round(time.perf_counter() - started, 3),
        'new_h3_calls': 0, 'new_hypit_calls': 0,
    }
    write_json(out / 'control.json', audit)
    write_json(evidence / 'museum-refinement-audit.json', audit)
    comparison(evidence / 'museum-refinement-comparison.jpg', original, before, geom, after)
    print({k: v for k, v in edge.items() if k != 'frame_rows'}, flush=True)
    print('changed reflection', audit['median_reflection_pixels'], audit['median_frame_reflection_mean_abs_rgb_change'],
          'local seconds', audit['local_cpu_including_preview_save_s'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--background', type=Path, default=WORK / 'angular-museum')
    cli.add_argument('--out', type=Path, default=WORK / 'museum-refinement')
    cli.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = cli.parse_args()
    run(args.background, args.out, args.evidence)
