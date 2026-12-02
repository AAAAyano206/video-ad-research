"""Verify the current paint-detail edit against the same master and native delivery."""
from __future__ import annotations

import argparse
from importlib import import_module
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
material = import_module('research.paint-material-refine.audit')
q = material.q
from retake import flow_maps

PREVIOUS = ROOT/'.runtime/paint-material-refine/publish/final/delivery'
PREVIOUS_RECEIPT = HERE.parent/'paint-material-refine/evidence/delivery.json'
OUT = ROOT/'.runtime/paint-detail-finish/audit'
DETAILS = ('lamp', 'mirror', 'window')
PAINT_ALPHA = .48
CORE_ALPHA = .90
MIN_PIXELS = 5


def rect_support(shape, boxes):
    masks = np.zeros(shape, dtype=bool)
    for mask, (x0, y0, x1, y1) in zip(masks, boxes, strict=True):
        mask[y0:y1, x0:x1] = True
    return masks


def source_regions(paths, shape, boxes):
    masks, fingerprint = {}, {}
    expected = {f'{piece}_{part}' for piece in DETAILS for part in ('paint', 'core')}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for name in expected.intersection(data.files):
                values = data[name].astype(np.float32)
                if name in masks or values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f'Invalid or repeated source region {name} in {path}')
                if values.max() > 1:
                    values /= 255.
                if values.min() < 0 or values.max() > 1:
                    raise ValueError(f'Source region {name} is outside alpha range')
                masks[name] = values
        fingerprint[path.name] = q.file_hash(path)
    if paths and expected != masks.keys():
        raise ValueError(f'Source region files are missing {sorted(expected - masks.keys())}')
    with np.load(material.SHOULDER_MASK, allow_pickle=False) as masks_file:
        shoulder = masks_file['shoulder'] >= 153
    if shoulder.shape != shape:
        raise ValueError('Shoulder region differs from master picture geometry')
    panels = {'hood': rect_support(shape, boxes['hood']), 'shoulder': shoulder,
              'door': rect_support(shape, boxes['door'])}
    paint = {name: values >= PAINT_ALPHA for name, values in masks.items() if name.endswith('_paint')}
    # Measure opaque protected substrate. The visible mirror shell can
    # intersect the broad window core while covering it in the source shot.
    cores = {name: values >= CORE_ALPHA for name, values in masks.items() if name.endswith('_core')}
    if paint:
        painted = np.logical_or.reduce(list(paint.values()))
        cores = {name: mask & ~painted for name, mask in cores.items()}
    return panels, paint, cores, fingerprint


def paint_comparison(source, before, after, mask, direction, threshold):
    frame_population, diffuse_population, weak, gains = [], [], [], []
    for ref, old, new, where in zip(source, before, after, mask, strict=True):
        samples = ref[where].astype(np.float32)
        if len(samples) < MIN_PIXELS:
            continue
        light = samples @ q.LUMA
        # Exclude the brightest fifth according to only the silver master, so
        # the intended clearcoat glints are not treated as unpainted silver.
        eligible = light <= np.quantile(light, .8)
        if np.count_nonzero(eligible) < MIN_PIXELS:
            continue
        vectors = np.stack([frame[where][eligible].astype(np.float32) - samples[eligible]
                            for frame in (old, new)]) @ direction
        frame_population.append(len(samples))
        diffuse_population.append(np.count_nonzero(eligible))
        weak.append(100*np.mean(vectors < threshold, axis=1))
        gains.append(np.median(vectors, axis=1))
    if not frame_population:
        return {'measured_frames': 0}
    weak, gains = np.asarray(weak), np.asarray(gains)
    return {
        'measured_frames': len(frame_population),
        'visible_pixels_per_frame_median': q.q(frame_population),
        'eligible_diffuse_pixels_per_frame_median': q.q(diffuse_population),
        'weak_target_chroma_pct_median_before_after': q.series(np.median(weak, axis=0)),
        'target_chroma_gain_rgb_median_before_after': q.series(np.median(gains, axis=0)),
    }


def core_comparison(source, before, after, mask):
    mae = []
    frames = 0
    for ref, old, new, where in zip(source, before, after, mask, strict=True):
        if np.count_nonzero(where) < MIN_PIXELS:
            continue
        errors = np.stack([frame[where].astype(np.float32) - ref[where] for frame in (old, new)])
        mae.append(np.mean(np.abs(errors), axis=(1,2)))
        frames += 1
    if not frames:
        return {'measured_frames': 0}
    return {'measured_frames': frames,
            'rgb_mae_median_before_after': q.series(np.median(mae, axis=0)),
            'rgb_mae_p95_before_after': q.series(np.percentile(mae, 95, axis=0))}


def prepare_motion(master, panels):
    import cv2

    cv2.setNumThreads(2)
    maps = flow_maps(master)
    probes = {name: [] for name in panels}
    for i in range(1, len(master)-1):
        left_x, left_y, left_ok = maps[i,i-1]
        right_x, right_y, right_ok = maps[i,i+1]
        for name, mask in panels.items():
            left_support = cv2.remap(mask[i-1].astype(np.float32), left_x, left_y, cv2.INTER_LINEAR) >= .8
            right_support = cv2.remap(mask[i+1].astype(np.float32), right_x, right_y, cv2.INTER_LINEAR) >= .8
            matched = np.nonzero(mask[i] & left_ok & right_ok & left_support & right_support)
            if len(matched[0]) < MIN_PIXELS:
                continue
            left = left_x[matched][None, :], left_y[matched][None, :]
            right = right_x[matched][None, :], right_y[matched][None, :]
            probes[name].append((i, matched, left, right))
    return probes


def motion_diagnostics(master, before, after, probes, direction):
    import cv2

    gains = [
        (frame.astype(np.float32)-master) @ np.stack((q.LUMA, direction), axis=1)
        for frame in (before, after)
    ]
    report = {}
    for name, entries in probes.items():
        population, jitters = [], []
        for i, (ys, xs), left, right in entries:
            for field in (left, right):
                if not all(a.shape[1] == len(ys) for a in field):
                    raise ArithmeticError('Registered samples and matching indices differ')
            phases = []
            for gain in gains:
                first = cv2.remap(gain[i-1], *left, cv2.INTER_LINEAR)[0]
                last = cv2.remap(gain[i+1], *right, cv2.INTER_LINEAR)[0]
                phases.append(np.median(np.abs(first-2*gain[i,ys,xs]+last), axis=0))
            population.append(len(ys))
            jitters.append(phases)
        info = {'measured_triplets': len(population)}
        if len(population):
            jitter = np.percentile(jitters, 95, axis=0)
            info.update({'matched_pixels_per_triplet_median': q.q(population),
                         'edit_luma_jitter_rgb_p95_before_after': q.series(jitter[:,0]),
                         'edit_chroma_jitter_rgb_p95_before_after': q.series(jitter[:,1])})
        report[name] = info
    return report


def bound_media(native, previous_receipt, lineage, reference, color, previous, current, master, raw):
    name = f"variants/{reference['file']}"
    previous_proof = next(row for row in previous_receipt['variants'] if row['file'] == name)
    if previous.file_sha256 != previous_proof['file_sha256'] or not material.same_clock(previous, master):
        raise ValueError(f'Previous Hypit comparison does not match the published receipt: {color}')
    expected = lineage['variants'][color]
    selected = expected['selected_picture_sha256']
    if expected['previous_native_picture_sha256'] != previous.file_sha256:
        raise ValueError(f'VAE edit does not bind the expected previous deliverable: {color}')
    if not material.same_clock(current, master, audio=not raw):
        raise ValueError(f'Current candidate clock or original PCM changed: {color}')
    if raw:
        if current.file_sha256 != selected:
            raise ValueError(f'Raw media differs from its recorded processed VAE result: {color}')
        return None
    variant = next(row for row in native['variants'] if row['file'] == name)
    if (variant['file_sha256'] != current.file_sha256 or variant['source_sha256'] != selected
            or variant['decoded_pcm_sha256'] != current.audio_sha256
            or variant['decoded_rgb_frames_sha256'] != hashlib.sha256(''.join(current.frames).encode()).hexdigest()):
        raise ValueError(f'Current native Hypit file is missing its VAE or PCM binding: {color}')
    return {'hypit_build_id': variant['hypit_build_id'], 'selected_picture_sha256': selected}


def audit(args):
    protocol = q.read(q.PROTOCOL)
    limits = protocol['thresholds']
    master = q.all_frames(material.MASTER)
    lineage = q.read(args.lineage)
    if (master.file_sha256 != protocol['source_master_sha256'] or not material.same_clock(master, master)
            or lineage['master_sha256'] != master.file_sha256):
        raise ValueError('The master or VAE lineage differs from this frozen shot')
    boxes = q.frame_boxes(protocol)
    tracks = {name:q.track(master.pictures, coords) for name, coords in boxes.items()}
    gradient = q.gradient_patches(master.pictures, protocol['fixed_background_xyxy'])
    panels, paint, cores, fingerprint = source_regions(args.mattes, master.pictures.shape[:-1], boxes)
    if args.mattes and lineage.get('tracked_mask_sha256_by_name') != fingerprint:
        raise ValueError('The supplied audit masks differ from the tracked VAE input masks')
    probes = {} if args.skip_motion else prepare_motion(master.pictures, panels | paint)
    native = None if args.raw else q.read(args.candidates/'delivery.json')
    if native and (native['status'] != 'complete' or native['variant_count'] != 3
                   or native['master']['source_sha256'] != master.file_sha256
                   or native['audio']['source_decoded_pcm_sha256'] != master.audio_sha256):
        raise ValueError('Unexpected Hypit delivery ledger')
    previous_receipt = q.read(PREVIOUS_RECEIPT)
    args.out.mkdir(parents=True, exist_ok=True)
    results, compact = {}, {}
    for color in args.colors:
        ref = protocol['baseline_cases'][color]
        previous = q.all_frames(PREVIOUS/'variants'/ref['file'])
        historical = q.all_frames(material.HISTORICAL/ref['file'])
        if historical.file_sha256 != ref['sha256'] or not material.same_clock(historical, master):
            raise ValueError(f'Historical frozen gate comparison changed: {color}')
        loc = f'{color}.mp4' if args.raw else f"variants/{ref['file']}"
        current = q.all_frames(args.candidates/loc, audio=not args.raw)
        if current.file_sha256 in {master.file_sha256, previous.file_sha256, historical.file_sha256,
                                   protocol['evaluation_only_direct'][color]['sha256']}:
            raise ValueError(f'The candidate duplicates comparison media: {color}')
        proof = bound_media(native, previous_receipt, lineage, ref, color, previous, current, master, args.raw)
        tint = np.asarray(ref['target_rgb'], dtype=np.float32)
        direction = tint - tint.mean()
        direction /= np.linalg.norm(direction)
        history, old, new = (q.metrics(tracks, gradient, clip, boxes, protocol, direction)
                             for clip in (historical, previous, current))
        before_gate, after_gate = (q.gate(history, clip, limits) for clip in (old, new))
        pictures = (master.pictures, previous.pictures, current.pictures)
        surface = {
            name: {stage:material.shoulder_metrics(master.pictures, clip.pictures, mask, direction,
                                                  limits['directional_paint_rgb_level'])
                   for stage, clip in (('before',previous), ('after',current))}
            for name, mask in panels.items()
        }
        shade = {name:[rows[stage]['source_bright_minus_shadow_at_same_pixels_rgb_median']
                       for stage in ('before','after')] for name,rows in surface.items()}
        part_paint = {name:paint_comparison(*pictures, mask, direction, limits['directional_paint_rgb_level'])
                      for name, mask in paint.items()}
        part_core = {name:core_comparison(*pictures, mask) for name, mask in cores.items()}
        motion = motion_diagnostics(*pictures, probes, direction) if probes else {}
        summary = {
            'frozen_checks_passed_before_after':[sum(gate['checks'].values()) for gate in (before_gate,after_gate)],
            'protected_region_median_rgb_mae_before_after':{
                name:[item['guards'][name]['median_rgb_mae'] for item in (old,new)] for name in q.GUARD_REGIONS},
            'background_zero_translation_frames':new['camera']['zero_translation_count'],
            'background_p05_gradient_cosine_before_after':[clip['camera']['p05_gradient_cosine'] for clip in (old,new)],
            'original_pcm_matches_sample_for_sample':None if args.raw else current.audio_sha256 == master.audio_sha256,
            'raw_to_delivery_verified':bool(proof),
            'panel_bright_minus_shadow_rgb_before_after':shade,
            'panel_flash_p95_rgb_before_after':{
                name:[o['paint'][name]['flash']['p95_rgb'] for o in (old,new)] for name in q.PAINT_REGIONS},
            'paint_side':part_paint,'protected_core':part_core,'registered_motion':motion,
        }
        row = {
            'previous':old,'after':new,'previous_frozen_gate':before_gate,'after_frozen_gate':after_gate,
            'native_delivery_binding':proof, 'panel_diagnostics':surface,
        }
        if color == 'blue':
            hood_limit = history['paint']['hood']['flash']['p95_rgb'] + limits['flash_p95_allowance_vs_baseline_rgb']
            focus_before, focus_after = (material.focal_metrics(master, clip, boxes['hood'], direction, hood_limit)
                                         for clip in (previous,current))
            row['blue_4_71_and_4_75_seconds'] = {
                'previous':focus_before,'after':focus_after,'frozen_full_shot_hood_p95_cap_rgb':hood_limit,
            }
            summary['focal_4_71_and_4_75_seconds'] = {
                'hood_p95_cap_rgb':hood_limit,
                **{f'{type_}_box_abs_max_rgb_before_after':[
                    material.focal_peak(focus, type_) for focus in (focus_before,focus_after)]
                   for type_ in ('moving','fixed')},
            }
            if probes:
                local_motion = material.focal_motion(master.pictures, previous.pictures, current.pictures,
                                                      boxes['hood'], direction)
                row['blue_4_71_and_4_75_seconds']['post_hoc_master_motion_registered'] = local_motion
                summary['focal_4_71_and_4_75_seconds']['motion_registered'] = local_motion['frames']
        if args.full_contact:
            q.full_contact(current, color, args.out)
        compact[color],results[color] = summary, row
        print(f'{color}: {sum(after_gate["checks"].values())}/5; '
              f'background {new["camera"]["zero_translation_count"]}/{len(master.frames)} zero; '
              f'panel bright/shadow {shade}; detail weak chroma '
              f'{ {name:stat.get("weak_target_chroma_pct_median_before_after") for name, stat in part_paint.items()} }', flush=True)
    meta = {
        'master_sha256':master.file_sha256,'frames_each':len(master.frames),
        'clock':{'fps':24,'seconds':6},'source_pcm_sha256':master.audio_sha256,
        'original_pcm_verified':None if args.raw else all(v['original_pcm_matches_sample_for_sample'] for v in compact.values()),
        'frozen_quality_protocol_sha256':q.file_hash(q.PROTOCOL),'previous_delivery_receipt_sha256':q.file_hash(PREVIOUS_RECEIPT),
        'source_parts_sha256':q.file_hash(material.SHOULDER_MASK),'source_detail_masks_sha256':fingerprint,
        'independent_h3_direct_evaluated_in_metrics':False,'picture_scope':'same master and newest prior delivered variants',
        'measurement_notes':{
            'paint':f'source-only paint alpha >= {PAINT_ALPHA}; excludes the brightest 20% of master intensities; '
                    'counts pixels below the frozen directional 10-RGB gate',
            'core':f'source-only alpha >= {CORE_ALPHA}, remove intersecting paint masks; compare original RGB MAE',
            'reflection':'median candidate luminance at the brightest 10% of fixed source geometry minus '
                         'median candidate luminance at its darkest-source 35%; a separation proxy',
            'motion':'source optical flow matched in both neighbors and inside the same frozen mask. P95 of '
                     'per-triplet spatial median absolute second difference of edit residual in luma and chroma. '
                     'A lower value is steadier relative to the source, not a guarantee of natural reflection',
        },
    }
    q.save(args.out,'audit.json',meta | {'colors':results, 'computed_detail':compact})
    q.save(args.out,'audit-summary.json',meta | {'cases':compact})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--candidates', type=Path, required=True)
    cli.add_argument('--lineage', type=Path, required=True)
    cli.add_argument('--mattes', type=Path, nargs='*', default=[])
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--raw', action='store_true', help='Read silent pre-Hypit color MP4 files')
    cli.add_argument('--colors', nargs='+', choices=('red','blue','green'), default=['red','blue','green'])
    cli.add_argument('--skip-motion',action='store_true',help='Skip optional optical-flow diagnostics')
    cli.add_argument('--full-contact',action='store_true')
    args = cli.parse_args()
    if not args.raw and set(args.colors) != {'red','blue','green'}:
        cli.error('Three colors are required for final delivery QA')
    audit(args)


if __name__ == '__main__':
    main()
