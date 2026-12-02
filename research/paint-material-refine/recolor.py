"""Refit clearcoat and pigment on three paints of the frozen H3 master."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'research' / path) for path in ('fresh100', 'paint-retake')]
from edit_batch import (MASTER_SHA256, digest, dump, latent_mask, projection,
                        read_latent, read_rgb, save_latent, vae_job, weight_guard, write_reference)
from parts import ANCHORS, component, local_grid, raster_ellipse, raster_poly
from retake import flow_maps, to_linear, to_rgb
from retain import encode
from quality import PROTOCOL, frame_boxes, read, track

FRESH = ROOT / '.runtime/fresh100'
PREVIOUS = ROOT / '.runtime/paint-retake'
TRACK = ROOT / 'research/fresh100/structure-evidence/master-structure.json'
MATERIALS = {
    'red': (.69, .033, .023),
    'blue': (.023, .116, .66),
    'green': (.023, .385, .175),
}
PROFILES = {'clearcoat': (1.0, 1.0), 'darkcoat': (1.20, .81)}
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def smoothstep(x, left, right):
    t = np.clip((x - left) / (right - left), 0., 1.)
    return t*t*(3.-2.*t)


def gaussian(x, radius):
    return cv2.GaussianBlur(x, (0, 0), radius, borderType=cv2.BORDER_REFLECT101)


def soft(x, radius):
    return gaussian(x.astype(np.float32), radius)


def frame_mattes(frame, i, box, part, edge):
    car = part['car'] > 0
    x, y = grid = local_grid(car.shape, box)
    cabin = raster_poly(component(ANCHORS, 0, i), car.shape, box)
    old_mirror = raster_ellipse(component(ANCHORS, 5, i), grid)
    # Keep the upper mirror insert and cabin glass. Allow color on the small
    # bright shell around the insert using the same shell as the master.
    mir = component(ANCHORS, 5, i)
    mirror_face = old_mirror & (y < mir[1]+.011) & (x > mir[0]-.004)
    far_wheel = raster_ellipse(component(ANCHORS, 2, i), grid)
    far_lamp_dims = component(ANCHORS, 4, i) * [1., 1., .68, .95, 1.]
    far_lamp = raster_ellipse(far_lamp_dims, grid)
    hard_core = (cabin | mirror_face | far_wheel | (edge['wheel_core'] > 0)
                 | far_lamp | (edge['lens_core'] > 0)) & car
    foot = cv2.distanceTransform(car.astype(np.uint8), cv2.DIST_L2, 5)
    interior = smoothstep(foot, .35, 2.7)
    luma = frame @ LUMA / 255.
    # Dark bumper openings and rocker underbody keep the stock picture.
    front_wheel_x = component(ANCHORS, 1, i)[0]
    fascia = (x > front_wheel_x + .095) & (y > .55)
    brightness_low = np.where(fascia, .165, np.where(y > .78, .14, .08))
    brightness_hi = np.where(fascia, .31, np.where(y > .78, .235, .15))
    shadow = smoothstep(luma, brightness_low, brightness_hi)
    guard = np.maximum(hard_core, soft(hard_core, .88))
    coverage = (interior * (1.-guard) * shadow).astype(np.float32)
    hood = smoothstep(x, front_wheel_x-.04, front_wheel_x+.21) * (1.-smoothstep(y, .54, .78))
    shoulder = part['shoulder'].astype(np.float32)/255.
    return coverage, guard.astype(np.float32), hood.astype(np.float32), shoulder


def material(frame, coverage, hood, shoulder, pigment, profile):
    srgb = frame.astype(np.float32) / 255.
    light = to_linear(srgb)
    luminance = light @ LUMA
    support = gaussian(coverage, 4.)
    panel_light = np.divide(gaussian(luminance*coverage, 4.), support,
                           out=luminance.copy(), where=support>.045)
    # Positive local contrast locates narrow reflections. Broad response is
    # reduced on the hood and shoulder to avoid inheriting a silver sheet.
    peak = np.maximum(luminance - panel_light - .012, 0.)
    panel_highlight = .12+.095*(1.-hood)-.035*shoulder
    broad = panel_highlight * luminance*smoothstep(luminance, .25, .72)
    spec_gain, diffuse_gain = PROFILES[profile]
    specular = np.minimum((broad + .69*peak)*spec_gain, .71*luminance)
    diffuse = np.maximum(luminance-specular, 0.) ** 1.012
    # Keep a small part of the source reflection's cool/warm variation.
    reflected_color = np.divide(light, np.maximum(luminance, .025)[...,None])
    reflected_color = .84 + .16*np.clip(reflected_color, .30, 2.0)
    output = diffuse[...,None]*pigment*diffuse_gain + specular[...,None]*reflected_color
    return srgb + coverage[...,None]*(to_rgb(output)-srgb)


def stabilize_difference(difference, coverage, flows):
    # Follow corresponding surface pixels. Average the edit field only, so
    # the original rim, reflection motion and camera samples keep their clock.
    for _ in range(3):
        stabilized = np.empty_like(difference)
        for i, central in enumerate(difference):
            total = central.copy()
            weight = np.ones(central.shape[:2], dtype=np.float32)
            for j in (i-1, i+1):
                if not 0 <= j < len(difference):
                    continue
                x, y, valid = flows[i, j]
                overlap = valid * np.minimum(coverage[i], cv2.remap(coverage[j], x, y, cv2.INTER_LINEAR))
                influence = 1.25 * overlap
                total += influence[..., None] * cv2.remap(difference[j], x, y, cv2.INTER_LINEAR)
                weight += influence
            stabilized[i] = total / weight[..., None]
        difference = stabilized
    return difference


def balance_blue_panel_chroma(master, difference, mix, repair_focal, strong_door):
    # Stabilize broad paint panels as the camera moves. The correction is a
    # small chroma offset with a soft boundary, and leaves source luminance
    # and the narrow highlights to the registered VAE difference.
    protocol = read(PROTOCOL)
    boxes = frame_boxes(protocol)
    color = np.asarray(protocol['baseline_cases']['blue']['target_rgb'], dtype=np.float32)
    color -= color.mean()
    # Keep the existing hue direction while removing its luminance component.
    luminance_preserving = color - color @ LUMA
    direction = color / np.linalg.norm(color)
    luminance_preserving /= np.linalg.norm(color)
    picture = np.rint(np.clip(master + mix[...,None]*difference, 0, 255)).astype(np.uint8)
    blended = difference.copy()
    window = np.array([1., 2., 3., 4., 3., 2., 1.], dtype=np.float32)
    yy, xx = np.mgrid[:master.shape[1], :master.shape[2]]
    for panel in ('door', 'hood'):
        local = track(picture, boxes[panel]) - track(master, boxes[panel])
        gain = np.median(local @ direction, axis=(1, 2))
        smooth = np.convolve(np.pad(gain, 3, mode='edge'), window/window.sum(), mode='valid')
        gain_weight = .99 if strong_door and panel == 'door' else .82
        adjust = np.clip(gain_weight * (smooth-gain), -3.5, 3.5)
        for i, (x0, y0, x1, y1) in enumerate(boxes[panel]):
            extra = 6
            radius = np.maximum(np.maximum(np.maximum(x0-xx, xx-x1),np.maximum(y0-yy, yy-y1)), 0.)
            weight = 1. - smoothstep(radius, 0., extra)
            blended[i] += (adjust[i] * weight)[..., None] * luminance_preserving
    if repair_focal:
        # On this development shot the 4.71–4.75 s patch still moved in the
        # round-trip encoder. A narrow taper is bound to the frozen master.
        # It is a color-only correction, capped below the general 3.5-level trim.
        taper = {111:.30, 112:.35, 113:.20, 114:1.0, 115:.32, 116:.22, 117:.07}
        for i, phase in taper.items():
            x0, y0, x1, y1 = boxes['hood'][i]
            radius = np.maximum(np.maximum(np.maximum(x0-xx, xx-x1),np.maximum(y0-yy, yy-y1)), 0.)
            weight = 1. - smoothstep(radius, 0., 6.)
            blended[i] -= (1.4*phase*weight)[..., None] * luminance_preserving
    return blended


def prepare(master, part_path, edge_path):
    frames = read_rgb(master)
    with np.load(part_path, allow_pickle=False) as part, np.load(edge_path, allow_pickle=False) as edge:
        parts = {k: part[k] for k in ('car', 'shoulder')}
        edges = {k: edge[k] for k in ('wheel_core', 'lens_core')}
    annotations = json.loads(TRACK.read_text())
    if annotations['h3_master_sha256'] != digest(master):
        raise ValueError('Paint tracking belongs to another master')
    mattes = zip(*[frame_mattes(frame, i, row['track_box'],
                  {k: v[i] for k, v in parts.items()}, {k: v[i] for k, v in edges.items()})
                   for i, (frame, row) in enumerate(zip(frames, annotations['frame_observations'], strict=True))],
                 strict=True)
    return frames, *(np.stack(scope) for scope in mattes)


def trial(work, profile, colors, stabilize, balance_blue, repair_focal, strong_door):
    cv2.setNumThreads(2)
    master = FRESH/'sources/master.mp4'
    parts, edges = (FRESH/'paint-retake'/f'{name}-masks.npz' for name in ('parts', 'edge'))
    if digest(master) != MASTER_SHA256:
        raise ValueError('Unexpected master SHA-256')
    frames, coverage, guard, hood, shoulder = prepare(master, parts, edges)
    case = work/profile
    case.mkdir(parents=True, exist_ok=True)
    output_name = f'{profile}-registered' if stabilize else profile
    if balance_blue:
        output_name += '-balanced'
    if repair_focal:
        output_name += '-focal'
    if strong_door:
        output_name += '-door'
    output_case = work/output_name
    output_case.mkdir(exist_ok=True)
    flows = flow_maps(frames) if stabilize else None
    neutral = PREVIOUS/'tight/neutral'
    neutral_input = neutral/'reference.mp4'
    neutral_code = neutral/'code.latent'
    neutral_receipt = json.loads((neutral/'encode.json').read_text())
    if digest(neutral_input) != neutral_receipt['input_sha256'] or digest(neutral_code) != neutral_receipt['output_sha256']:
        raise ValueError('The reusable H3 master latent differs from its recorded source')
    base = read_latent(neutral_code)
    neutral_raw, neutral_decode = vae_job('decode', neutral_code, work/'neutral', 2)
    neutral_rgb = read_rgb(neutral_raw).astype(np.float32)
    adj_support = np.clip(.70+1.85*latent_mask(coverage), .70, 1.15)
    guard_support = latent_mask(guard)
    original_layer = projection(PREVIOUS/'tight')

    def lane(color, worker):
        folder = case/color
        folder.mkdir(exist_ok=True)
        pigment = np.asarray(MATERIALS[color], dtype=np.float32)
        target = np.stack([material(frame, a, h, s, pigment, profile)
                           for frame, a, h, s in zip(frames, coverage, hood, shoulder, strict=True)])
        target = np.rint(target*255).astype(np.uint8)
        reference = folder/'reference.mp4'
        write_reference(reference, target)
        code, encoded = vae_job('encode', reference, folder, worker)
        changed = base + adj_support * (read_latent(code)-base)
        changed, intervention = weight_guard(changed, base, guard_support, original_layer)
        if intervention['rank'] != 1:
            raise ValueError(f'{color} did not exercise the isolated projection')
        latent = folder/'edited.latent'
        save_latent(latent, changed)
        raw, decoded = vae_job('decode', latent, folder, worker)
        # Copy only the H3 VAE's material difference. Identically decoded
        # neutral VAE cancels unrelated reconstruction losses and texture shifts.
        difference = read_rgb(raw).astype(np.float32) - neutral_rgb
        if flows is not None:
            difference = stabilize_difference(difference, coverage, flows)
        mix = np.minimum(coverage*1.85, 1.)
        if balance_blue and color == 'blue':
            difference = balance_blue_panel_chroma(frames, difference, mix, repair_focal, strong_door)
        output = np.rint(np.clip(frames + mix[...,None]*difference, 0, 255)).astype(np.uint8)
        kept = (mix == 0)
        if np.any(output[kept] != frames[kept]):
            raise ArithmeticError('Edit propagated outside source paint support')
        picture = output_case/f'{color}.mp4'
        encode(picture, output)
        print(f'{color} {profile}: {encoded["seconds"]:.2f} s H3 encode, {decoded["seconds"]:.2f} s H3 decode', flush=True)
        return color, {'pigment_linear_rgb': MATERIALS[color], 'reference_encode': encoded, 'edited_decode': decoded,
                       'blue_panel_chroma_balance': balance_blue and color == 'blue',
                       'blue_door_chroma_balance_gain': (.99 if strong_door else .82) if balance_blue and color == 'blue' else None,
                       'blue_focal_trim_max_rgb': 1.4 if repair_focal and color == 'blue' else None,
                       'projection_intervention': intervention, 'unmodified_pixels_before_encoding': int(np.sum(kept)),
                       'selected_picture_sha256': digest(picture)}

    with ThreadPoolExecutor(max_workers=len(colors)) as queue:
        result = dict(queue.map(lane, colors, (2, 3, 4)[:len(colors)]))
    dump(output_case/'lineage.json', {'master_sha256': MASTER_SHA256, 'cached_master_encode': neutral_receipt,
         'neutral_decode': neutral_decode, 'part_mask_sha256': digest(parts), 'edge_mask_sha256': digest(edges),
         'profile': profile, 'motion_registered_vae_difference': stabilize, 'specular_and_diffuse_multipliers': PROFILES[profile],
         'new_H3_text_to_video_calls': 0, 'independent_direct_pixels_used': False, 'variants': result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT/'.runtime/paint-material-refine')
    parser.add_argument('--profile', choices=PROFILES, default='clearcoat')
    parser.add_argument('--colors', choices=MATERIALS, nargs='+', default=list(MATERIALS))
    parser.add_argument('--stabilize', action='store_true')
    parser.add_argument('--balance-blue-panels', action='store_true')
    parser.add_argument('--repair-blue-glint', action='store_true')
    parser.add_argument('--stabilize-blue-door', action='store_true')
    args = parser.parse_args()
    if args.stabilize_blue_door and not args.balance_blue_panels:
        parser.error('Blue door stabilization requires panel balancing')
    if args.repair_blue_glint and not (args.stabilize and args.balance_blue_panels):
        parser.error('Local blue trim requires registered difference and panel balancing')
    if len(set(args.colors)) != len(args.colors):
        parser.error('Select each color once')
    trial(args.work, args.profile, args.colors, args.stabilize, args.balance_blue_panels, args.repair_blue_glint, args.stabilize_blue_door)


if __name__ == '__main__':
    main()
