"""Sample a source-conditioned red paint field and test an H3 VAE delta on the frozen shot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/paint-detail-finish'))
import refine as ref

WORK = ROOT/'.runtime/paint-realism-review'
MASTER = ref.FRESH/'sources/master.mp4'
SETTLED = ROOT/'.runtime/paint-detail-finish/settled'
REF_MASKS = (ref.OUT/'lamp-window-joined/lamp-window.npz', ref.OUT/'mirror/mirror-masks.npz')


def reference_rgb(path, shape):
    out = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-frames:v',str(shape[0]),
                                   '-an','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1'], timeout=45)
    return np.frombuffer(out,np.uint8).reshape(shape)


def source_state():
    parts, edge = (ref.FRESH/'paint-retake'/f'{name}-masks.npz' for name in ('parts','edge'))
    frames, coverage, _, hood, shoulder = ref.prepare(MASTER,parts,edge)
    with np.load(parts,allow_pickle=False) as p, np.load(edge,allow_pickle=False) as e:
        car = p['car'] > 0
        door = p['door'].astype(np.float32)/255.
        wheels = e['wheel_core'].astype(np.float32)/255.
    mattes, mask_hashes = ref.read_detail(REF_MASKS,car.shape)
    return frames, coverage, hood, shoulder, door, car, ref.protection_core(mattes,wheels), mattes, mask_hashes


def reconstruct(frames, coverage, panels, core, car, mattes, new_raw, flows):
    neutral = ref.read_rgb(ref.OLD/'neutral/hero.mp4').astype(np.float32)
    old_raw = ref.read_rgb(ref.OLD/'clearcoat/red/hero.mp4').astype(np.float32)
    base_difference = ref.stabilize_difference(old_raw-neutral,coverage,flows)
    blend = np.minimum(1.,coverage*1.85)
    base = np.rint(np.clip(frames+blend[...,None]*base_difference,0,255)).astype(np.float32)
    fine_support = np.maximum.reduce([mattes[k] for k in ref.PAINT_KEYS])*car
    fine_support *= 1.-ref.smoothstep(core,.52,.90)
    measured = ref.stabilize_difference(new_raw-old_raw,np.maximum(coverage,fine_support),flows)
    broad = blend*np.maximum.reduce([axis*factor for axis,factor in zip(panels,(.85,.90,.86),strict=True)])
    base += broad[...,None]*measured
    preview, _ = ref.restore_edges(frames,base,base_difference+measured,coverage,mattes,car,core,flows)
    return np.rint(np.clip(preview,0,255)).astype(np.uint8)


def aligned_landmarks(anchors, frame_count):
    times = sorted(int(k) for k in anchors)
    if times[0] != 0 or times[-1] != frame_count-1:
        raise ValueError('Need first/last vehicle landmarks')
    targets = []
    for side in ('master','donor'):
        points = np.asarray([anchors[str(t)][side] for t in times],dtype=np.float32)
        if points.shape != (len(times),6,2):
            raise ValueError('Six paired landmarks required')
        target = np.stack([np.interp(np.arange(frame_count),times,v) for v in points.reshape(len(times),-1).T],axis=-1)
        targets.append(target.reshape(frame_count,6,2))
    return targets


def warp(guide, master, donor, grid):
    # Smooth landmark warp. Used only for photometric features inside the
    # projected master paint region and never for other parts or source pixels.
    scale = max(60., np.ptp(master[:,0]))
    center = master.mean(axis=0)
    knots = (master-center)/scale
    x = (grid-center)/scale

    def radial(a,b):
        d = np.sum((a[:,None,:]-b[None,:,:])**2,axis=-1)
        return d*np.log(np.maximum(d,1e-8))

    rows = np.column_stack((np.ones(len(knots)),knots))
    basis = np.block([[radial(knots,knots)+.00024*np.eye(len(knots)),rows],
                       [rows.T,np.zeros((3,3))]])
    weights = np.linalg.solve(basis,np.vstack((donor-master,np.zeros((3,2)))))
    displacement = np.column_stack((radial(x,knots),np.ones(len(x)),x))@weights
    coordinates = (grid+displacement).reshape(*guide.shape[:2],2).astype(np.float32)
    return cv2.remap(guide,coordinates,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)


def reference_material(frames, old_ref, donor, scope, anchors, paint, reflect_only):
    master_anchors, donor_anchors = aligned_landmarks(anchors,len(frames))
    height,width = frames.shape[1:3]
    yy,xx = np.mgrid[:height,:width]
    grid = np.stack((xx,yy),axis=-1).reshape(-1,2).astype(np.float32)
    edited = old_ref.copy()
    supported = np.zeros_like(scope)
    for i, (source, before, sample, a, src, dst) in enumerate(zip(frames,old_ref,donor,scope,master_anchors,donor_anchors,strict=True)):
        field = warp(sample,src,dst,grid).astype(np.float32)/255.
        warm = field[...,0]-field[...,1]
        # Shield truly cyan glass contamination, and only admit warm/chrome
        # appearance within master surfaces already identified as paint.
        glare = 1.-ref.smoothstep(field[...,2]-field[...,0],.045,.16)
        strength = .85*(.26+.74*ref.smoothstep(i,20.,72.))*glare*a
        width = ref.gaussian(a,1.75)
        soft = np.stack([np.divide(ref.gaussian(ch*a,1.75),width,out=ch.copy(),where=width>.07)
                         for ch in np.moveaxis(field,-1,0)],axis=-1)
        source_luma = (source.astype(np.float32)@ref.LUMA)/255.
        fine = np.clip(source_luma-ref.gaussian(source_luma,1.35),-.055,.055)
        # Use only the jointly varying color/light field; carry the geometry's
        # fine line texture from the original source, not the H3 donor frame.
        appearance = np.clip(soft + .51*fine[...,None],0,1)
        adjustment = ref.smoothstep(warm,-.07,.014)
        supported[i] = strength*(.45+.55*adjustment)
        base = before.astype(np.float32)/255.
        if reflect_only:
            # The donor's dark body is a different exposure and color. Keep a
            # common paint base over the whole car, then carry only shaped
            # highlight and shadow residuals within matching panels.
            source_base = base * np.asarray([.87,.86,.92],dtype=np.float32)
            finish = .73*paint[i]*ref.smoothstep(base[...,0]-base[...,1],.035,.12)
            base += finish[...,None]*(source_base-base)
            denom = ref.gaussian(a,7.6)
            coarse = np.stack([np.divide(ref.gaussian(ch*a,7.6),denom,out=ch.copy(),where=denom>.055)
                               for ch in np.moveaxis(soft,-1,0)],axis=-1)
            residual = np.clip(soft-coarse,-.17,.25)
            positive = ref.smoothstep(residual@ref.LUMA,.005,.075)
            gain = (.52+1.58*positive)*supported[i]
            value = base + gain[...,None]*residual
        else:
            value = base + supported[i][...,None]*(appearance-base)
        edited[i] = np.rint(np.clip(value,0,1)*255).astype(np.uint8)
    return edited, supported


def run(donor_file, anchors_file, out, reflect_only):
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    master_sha = ref.digest(MASTER)
    donor_receipt = json.loads((donor_file.parent/'receipt.json').read_text())
    settled_receipt = json.loads((SETTLED/'lineage.json').read_text())
    old = settled_receipt['variants']['red']
    if master_sha != ref.MASTER_SHA256 or master_sha != donor_receipt['reference_sha256'] or master_sha != settled_receipt['master_sha256'] or ref.digest(donor_file) != donor_receipt['video_sha256']:
        raise ValueError('Donor or master does not match the research receipt')
    folder = SETTLED/'red'
    for file, fingerprint in ((folder/'detail-reference.mp4',old['reference_encode']['input_sha256']),
                             (folder/'code.latent',old['reference_encode']['output_sha256']),
                             (folder/'edited.latent',old['edited_decode']['input_sha256']),
                             (folder/'hero.mp4',old['edited_decode']['output_sha256'])):
        if ref.digest(file) != fingerprint:
            raise ValueError('Previous VAE graph and traces differ')
    frames, coverage, hood, shoulder, door, car, core, mattes, mask_hashes = source_state()
    old_reference = reference_rgb(folder/'detail-reference.mp4',frames.shape)
    v = ref.smoothstep(coverage,.50,.93) * ref.smoothstep(np.maximum.reduce((hood,shoulder,door)),.26,.58)
    scope = np.stack([ref.gaussian(a,1.2) for a in v])*coverage
    separately_traced = np.maximum.reduce([mattes[k] for k in ref.PAINT_KEYS])
    scope *= (1.-ref.smoothstep(core,.05,.55))*(1.-ref.smoothstep(separately_traced,.10,.55))*car
    clean = (1.-ref.smoothstep(core,.05,.55))*(1.-ref.smoothstep(separately_traced,.10,.55))*car
    paint = ref.smoothstep(coverage,.32,.83)*clean
    edited, support = reference_material(frames,old_reference,ref.read_rgb(donor_file),scope,
                                         json.loads(anchors_file.read_text()),paint,reflect_only)
    if reflect_only:
        support = np.maximum(support,.77*paint)
    rendered = out/'appearance-reference.mp4'
    ref.write_reference(rendered,edited)
    z, encoded = ref.vae_job('encode',rendered,out,2)
    baseline = ref.read_latent(folder/'edited.latent')
    delta = ref.read_latent(z)-ref.read_latent(folder/'code.latent')
    area = np.clip(.60+2.0*ref.latent_mask(support),.60,1.30)
    patched, effect = ref.weight_guard(baseline+area*delta, baseline, ref.latent_mask(core), ref.projection(ref.PREVIOUS/'tight'))
    latent = out/'edited.latent'
    ref.save_latent(latent,patched)
    raw, decoded = ref.vae_job('decode',latent,out,2)
    flows = ref.flow_maps(frames)
    prior_decode = ref.read_rgb(folder/'hero.mp4').astype(np.float32)
    prior = reconstruct(frames,coverage,(hood,shoulder,door),core,car,mattes,prior_decode,flows)
    surface = np.maximum(scope,.68*paint) if reflect_only else scope
    actual_delta = ref.stabilize_difference(ref.read_rgb(raw).astype(np.float32)-prior_decode,surface,flows)
    mix = np.minimum(1.,1.6*surface)
    picture = np.rint(np.clip(prior+mix[...,None]*actual_delta,0,255)).astype(np.uint8)
    if np.any(picture[mix==0] != prior[mix==0]) or effect['rank']!=1:
        raise ArithmeticError('Geometry protection or the weight intervention failed')
    clip = out/'red.mp4'
    ref.encode(clip,picture)
    ref.dump(out/'lineage.json',{'master_sha256':master_sha,'color':'red','new_H3_reference_jobs':1,
       'new_T2V_jobs':0,'native_reference_file_sha256':donor_receipt['video_sha256'], 'matching_landmarks_sha256':ref.digest(anchors_file),
       'baseline_selected_picture_sha256':old['selected_picture_sha256'], 'mask_sha256':mask_hashes,'reference_encode':encoded,
       'edited_decode':decoded,'isolated_projection':effect,'selected_picture_sha256':ref.digest(clip),
       'source_pixels_changed_outside_support_before_encoding':0,'flow_registered_difference':True,
       'field_mode':'reflection_residual_with_shared_pigment' if reflect_only else 'absolute_appearance_baseline',
       'scope':'same master red only; native H3 donor contributes to appearance reference only, final composition uses actual stock VAE delta'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donor',type=Path,default=WORK/'red-reference/hero.mp4')
    p.add_argument('--anchors',type=Path,default=HERE/'red-anchors.json')
    p.add_argument('--out',type=Path,default=WORK/'transfer')
    p.add_argument('--reflect-only',action='store_true')
    args = p.parse_args()
    run(args.donor,args.anchors,args.out,args.reflect_only)
