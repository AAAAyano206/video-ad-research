"""Refine clearcoat and tracked painted edges on the frozen H3 vehicle shot."""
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
sys.path.insert(0, str(ROOT/'research/paint-material-refine'))
from recolor import (FRESH, LUMA, MATERIALS, PREVIOUS, MASTER_SHA256,
                     PROTOCOL, balance_blue_panel_chroma, digest, dump, encode, flow_maps, frame_boxes, gaussian, read,
                     latent_mask, material, prepare, projection, read_latent, read_rgb, save_latent,
                     smoothstep, stabilize_difference, to_linear, to_rgb, vae_job, weight_guard,
                     write_reference)

OLD = ROOT/'.runtime/paint-material-refine'
OUT = ROOT/'.runtime/paint-detail-finish'
PAINT_KEYS = ('lamp_paint', 'window_paint', 'mirror_paint')
CORE_KEYS = ('lamp_core', 'window_core', 'mirror_core')


def mean_in_area(field, support, scale):
    denom = gaussian(support, scale)
    return np.divide(gaussian(field*support, scale), denom, out=field.copy(), where=denom>.025)


def surface_reference(frame, coverage, hood, shoulder, door, pigment, gain):
    srgb = frame.astype(np.float32)/255.
    light = to_linear(srgb)
    y = light @ LUMA
    prior = material(frame, coverage, hood, shoulder, pigment, 'clearcoat')
    hood = hood*(1.-np.maximum(shoulder, door))
    panel = np.maximum.reduce((hood, shoulder, door))
    # Read the actual broad highlight from the hood and the thin sharp ones
    # from the shoulder. The door uses both diffuse shading and the reflected
    # separation visible on the silver master. No external reflected image.
    coarse = mean_in_area(y, coverage, 6.5)
    fine = mean_in_area(y, coverage, 2.0)
    narrow = np.maximum(y-fine-.004, 0.)
    ridge = np.maximum(fine-coarse-.009, 0.)
    sky = smoothstep(y, .30, .70)*y
    spec = .075*sky + hood*(.195*sky + .48*ridge + .66*narrow)
    spec += shoulder*(.068*sky + .83*ridge + 1.11*narrow)
    spec += door*(.092*sky + .72*ridge + .82*narrow)
    spec = np.minimum(spec, .69*y)
    reflection_rgb = .88 + .12*np.clip(light/np.maximum(y, .028)[...,None], .25, 2.1)
    base = np.maximum(y-spec, 0.)
    # Widen real light/shadow separation without changing underlying positions.
    separation = np.clip((y-coarse)*(.20*shoulder + .17*door), -.022, .025)
    painted = to_rgb(np.maximum(base+separation, 0.)[...,None]*pigment + spec[...,None]*reflection_rgb)
    influence = np.minimum(1., gain*panel)*coverage
    return prior + influence[...,None]*(painted-(srgb+(prior-srgb)/np.maximum(coverage[...,None],.015)))


def read_detail(paths, shape):
    result, fingerprints = {}, {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for key in (*PAINT_KEYS, *CORE_KEYS):
                if key not in data.files:
                    continue
                if key in result:
                    raise ValueError(f'Duplicate mask {key}')
                mask = data[key].astype(np.float32)
                if mask.shape != shape or not np.isfinite(mask).all():
                    raise ValueError(f'Invalid shape or values for {key}')
                if mask.max() > 1:
                    mask /= 255.
                if mask.min()<0 or mask.max()>1:
                    raise ValueError(f'Invalid alpha for {key}')
                result[key] = mask
        fingerprints[path.name] = digest(path)
    absent = set((*PAINT_KEYS, *CORE_KEYS))-set(result)
    if paths and absent:
        raise ValueError(f'Required detail masks missing: {sorted(absent)}')
    return result, fingerprints


def transfer_donor(frame, donor_delta, broad_support, edge_support):
    """Project the neighboring decoded VAE paint into a sub-latent-pixel matte."""
    fields = []
    w = smoothstep(broad_support, .37, .84)
    y = frame @ LUMA
    typical_luma = mean_in_area(y, w, 5.0)
    for c in range(3):
        values = donor_delta[...,c]
        small = mean_in_area(values, w, 3.25)
        large = mean_in_area(values, w, 7.25)
        fields.append(np.where(gaussian(w,3.25)>.07, small, large))
    diffuse_edit = np.stack(fields, axis=-1)
    relative = np.clip(np.sqrt((y+22.)/(typical_luma+22.)), .69, 1.23)
    # Keep the shell's highlights and dark creases; only carry the paint color.
    glint = .24*smoothstep(y, 160., 235.)
    return frame + diffuse_edit*(relative*(1.-glint)*edge_support)[...,None]


def protection_core(records, wheels):
    # The painted mirror cap occludes parts of the coarse cabin matte.
    # Its own protected stalk/core is always kept from the original master.
    window = records['window_core']*(1.-smoothstep(records['mirror_paint'],.18,.76))
    return np.maximum.reduce((records['lamp_core'],window,records['mirror_core'],wheels))


def restore_edges(frames, refined, donor, coverage, records, car, core, flows):
    # Independent, same-master paint sides. Hard protection is inside the
    # glass, light and mirror substrate, with fractional mixing along the edge.
    original_fraction = smoothstep(core, .56, .95)
    edge = np.maximum.reduce([records[k] for k in PAINT_KEYS]) * (1.-original_fraction)*car
    edge_mix = np.minimum(1., edge*1.18)
    field = np.stack([transfer_donor(frame.astype(np.float32),delta,area,np.ones_like(area))-frame
                      for frame,delta,area in zip(frames,donor,coverage,strict=True)])
    # A painted edge is narrow. Transport just its color field between
    # corresponding source pixels, then use the current frame's own matte.
    stable = stabilize_difference(field,edge,flows)
    mapped = frames + stable
    fixed = refined + edge_mix[...,None]*(mapped-refined)
    return fixed + original_fraction[...,None]*(frames-fixed), edge


def steady_blue_door(picture, prior, coverage, core):
    # Keep the new moving brightness but attenuate added blue chroma in the
    # door interior. The previous blue edit already had a stable base hue.
    protocol = read(PROTOCOL)
    boxes = frame_boxes(protocol)['door']
    tint = np.asarray(protocol['baseline_cases']['blue']['target_rgb'],np.float32)
    tint -= tint.mean()
    direction = tint/np.linalg.norm(tint)
    chroma = direction-direction@LUMA
    yy,xx = np.mgrid[:picture.shape[1],:picture.shape[2]]
    stable = picture.copy()
    for i, (x0,y0,x1,y1) in enumerate(boxes):
        distance = np.maximum(np.maximum(np.maximum(x0-xx,xx-x1),np.maximum(y0-yy,yy-y1)),0.)
        support = (1.-smoothstep(distance,0.,7.)) * coverage[i] * (1.-smoothstep(core[i],.56,.95))
        added = (picture[i]-prior[i])@direction
        stable[i] -= (.91*support*added)[...,None]*chroma
    return stable


def one_variant(color, worker, out, shared, gain, profile):
    frames, coverage, guard, hood, shoulder, door, car, wheels, flow, neutral_rgb, masks, before = shared
    folder = out/color
    folder.mkdir(exist_ok=True)
    old = OLD/'clearcoat'/color
    source_encode = json.loads((old/'encode.json').read_text())
    source_decode = json.loads((old/'decode.json').read_text())
    verify = ((old/'code.latent', source_encode['output_sha256']), (old/'reference.mp4', source_encode['input_sha256']),
              (old/'edited.latent', source_decode['input_sha256']), (old/'hero.mp4', source_decode['output_sha256']))
    if any(digest(path) != sha for path,sha in verify):
        raise ValueError(f'Unexpected prior paired encoding for {color}')
    old_raw = read_rgb(old/'hero.mp4').astype(np.float32)
    old_difference = stabilize_difference(old_raw-neutral_rgb, coverage, flow)
    old_mix = np.minimum(1.,coverage*1.85)
    if color=='blue':
        old_difference = balance_blue_panel_chroma(frames,old_difference,old_mix,True,True)
    prior = np.rint(np.clip(frames + old_mix[...,None]*old_difference,0,255)).astype(np.uint8)
    pigment = np.asarray(MATERIALS[color], dtype=np.float32)
    painted = np.stack([surface_reference(frame, a, h, s, d, pigment, gain)
                        for frame,a,h,s,d in zip(frames,coverage,hood,shoulder,door,strict=True)])
    if masks:
        detail_support = np.maximum.reduce([masks[k] for k in PAINT_KEYS])*car
        known_protect = protection_core(masks,wheels)
        detail_support *= 1.-smoothstep(known_protect,.52,.90)
        reference_cover = np.maximum(coverage, detail_support)
        reference_extra = np.maximum(detail_support-coverage, 0.)
        for i,frame in enumerate(frames):
            normalized = frame.astype(np.float32)/255.
            donor = material(frame, np.ones_like(coverage[i]), hood[i], shoulder[i], pigment, 'clearcoat')
            painted[i] += reference_extra[i][...,None]*(donor-normalized)
    else:
        detail_support = np.zeros_like(coverage)
        known_protect = guard
        reference_cover = coverage
    reference = folder/'detail-reference.mp4'
    write_reference(reference,np.rint(np.clip(painted,0,1)*255).astype(np.uint8))
    code, encoded = vae_job('encode',reference,folder,worker)
    start = read_latent(old/'edited.latent')
    difference = read_latent(code)-read_latent(old/'code.latent')
    region = np.clip(.58+2.14*latent_mask(reference_cover),.58,1.12)
    changed = start+region*difference
    changed, weights = weight_guard(changed,start,latent_mask(known_protect),projection(PREVIOUS/'tight'))
    if weights['rank']!=1 or weights['equivalence_abs_max']>1e-5:
        raise ValueError('No verified isolated rank-one adjustment')
    z = folder/'edited.latent'
    save_latent(z,changed)
    raw, decoded = vae_job('decode',z,folder,worker)
    decoder_change = read_rgb(raw).astype(np.float32)-old_raw
    measured = stabilize_difference(decoder_change,reference_cover,flow)
    # Retain the previous blue adjustment, and keep the changed reflection on
    # actual painted support. Previous final frame can be rebuilt with no
    # previous MP4 recompression in the scene, tires or windows.
    broad = old_mix*np.maximum.reduce((hood*.85, shoulder*.90, door*.86))
    broad *= .91 if color=='blue' else 1.
    refined = prior.astype(np.float32) + broad[...,None]*measured
    if masks:
        reconstructed_donor = old_difference + measured
        core = known_protect
        refined, edge = restore_edges(frames,refined,reconstructed_donor,coverage,masks,car,core,flow)
    else:
        core, edge = wheels, detail_support
    if masks and color=='blue':
        refined = steady_blue_door(refined,prior,coverage,core)
    picture = np.rint(np.clip(refined,0,255)).astype(np.uint8)
    if np.any(picture[car==0] != prior[car==0]):
        raise ArithmeticError('Edits crossed the source vehicle contour')
    if masks and np.any(picture[core>=.95] != frames[core>=.95]):
        raise ArithmeticError('An opaque protected-core pixel did not retain the master')
    target = out/f'{color}.mp4'
    encode(target,picture)
    print(f'{color} {profile}: {encoded["seconds"]:.2f}s encode, {decoded["seconds"]:.2f}s decode',flush=True)
    return color, {'reference_encode':encoded,'edited_decode':decoded,'projection_intervention':weights,
                  'previous_native_picture_sha256':before[color], 'raw_pre_hypit_sha256':digest(target),
                  'selected_picture_sha256':digest(target),'source_raw_h3_decode_sha256':digest(old/'hero.mp4'),
                  'protected_core_pixel_frames':int(np.sum(core>=.95)),'tracked_edge_pixel_frames':int(np.sum(edge>.12)),
                  'blue_door_added_chroma_attenuation':.91 if masks and color=='blue' else None,
                  'exterior_changed_pixels':0,'guard_pixels_kept_before_encoding':int(np.sum(core>=.95)) if masks else None}


def run(out, paths, gain, colors):
    cv2.setNumThreads(2)
    master = FRESH/'sources/master.mp4'
    parts, edges = (FRESH/'paint-retake'/f'{n}-masks.npz' for n in ('parts','edge'))
    sha = digest(master)
    if sha!=MASTER_SHA256:
        raise ValueError('This trial requires the frozen master')
    frames, coverage, guard, hood, shoulder = prepare(master,parts,edges)
    with np.load(parts, allow_pickle=False) as p, np.load(edges, allow_pickle=False) as e:
        car = p['car']>0
        door = p['door'].astype(np.float32)/255.
        wheels = e['wheel_core'].astype(np.float32)/255.
    masks, mask_hashes = read_detail(paths,car.shape)
    flow = flow_maps(frames)
    neutral_source = OLD/'neutral/hero.mp4'
    previous = json.loads((OLD/'publish/final/delivery/delivery.json').read_text())
    before = {color:row['file_sha256'] for color,row in zip(MATERIALS,previous['variants'],strict=True)}
    shared = frames,coverage,guard,hood,shoulder,door,car,wheels,flow,read_rgb(neutral_source).astype(np.float32),masks,before
    out.mkdir(parents=True,exist_ok=True)
    profile = 'detail-and-reflection' if masks else 'reflection-only'
    with ThreadPoolExecutor(max_workers=len(colors)) as pool:
        jobs = [pool.submit(one_variant,c,2+i,out,shared,gain,profile) for i,c in enumerate(colors)]
        result = dict(job.result() for job in jobs)
    dump(out/'lineage.json',{'master_sha256':sha,'new_H3_text_to_video_calls':0,'independent_direct_pixels_used':False,
         'same_master_vae_decode_sha256':digest(neutral_source),'tracked_mask_sha256_by_name':mask_hashes,
         'specular_strength':gain, 'profile': profile, 'variants':result})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mattes', type=Path, nargs='*', default=[])
    cli.add_argument('--specular-strength', type=float, default=.94)
    cli.add_argument('--colors', nargs='+', choices=MATERIALS, default=list(MATERIALS))
    args = cli.parse_args()
    if len(set(args.colors))!=len(args.colors) or not 0<=args.specular_strength<=1.2:
        cli.error('Select distinct colors and a reflection strength in [0, 1.2]')
    run(args.out, args.mattes, args.specular_strength, args.colors)


if __name__=='__main__':
    main()
