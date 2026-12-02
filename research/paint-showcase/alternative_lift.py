"""Lift only the side-panel midtones of the existing cobalt latent trial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from alternative_master import (ANCHORS, DIRECT_BLUE, LUMA, ROOT, SOURCE, WORK, aligned_landmarks,
                                queue_and_pids, ref, shared, source_state, three_way, warp)

BEFORE = WORK/'spectral'
OUT = WORK/'lifted/locked'


def tracked_door(shape):
    _, _, _, _, door, car, _, _, _ = source_state()
    source, destination = aligned_landmarks(json.loads(ANCHORS.read_bytes()),len(door))
    yy,xx = np.mgrid[:shape[0],:shape[1]]
    grid = np.stack((xx,yy),axis=-1).reshape(-1,2).astype(np.float32)
    return np.stack([warp((d*car[i]).astype(np.float32),dst,src,grid)
                     for i,(d,src,dst) in enumerate(zip(door,source,destination,strict=True))])


def target(source, spectral, alpha):
    door = tracked_door(spectral.shape[1:3])
    color = spectral.astype(np.float32)/255.
    light = color@LUMA
    paint = np.minimum(1.,alpha*1.5)*ref.smoothstep(door,.08,.57)
    quantiles = (10,35,60,92)
    global_cut = np.percentile(light[paint>.32],quantiles)
    cut = np.stack([np.percentile(l[m>.32],quantiles) if np.count_nonzero(m>.32)>=48 else global_cut
                    for l,m in zip(light,paint,strict=True)])
    # Control thresholds are mostly global. The small moving local term keeps
    # the same part of the door's tonal range as the car moves toward camera.
    moving = np.stack([cut[max(0,i-4):i+5].mean(axis=0) for i in range(len(cut))])
    bounds = .88*np.median(cut,axis=0) + .12*moving
    matte = np.zeros_like(alpha)
    exact = spectral.copy()
    for i,(pixels,y,support,b,live) in enumerate(zip(color,light,paint,bounds,cut,strict=True)):
        lower,middle,upper,peak = b
        tone = (ref.smoothstep(y,min(lower,middle-.004),middle)*
                (1.-ref.smoothstep(y,upper,max(peak,upper+.004))))
        # The shotwise smooth limits prevent pumping, while each frame's
        # own quantiles strictly lock deep shadows and bright ribbons.
        tone *= ref.smoothstep(y,live[0],max(live[0]+.012,middle))
        tone *= 1.-ref.smoothstep(y,min(live[3]-.012,upper),live[3])
        broad = cv2.GaussianBlur(y,(0,0),2.6)
        glint = ref.smoothstep(y-broad,.016,.046)
        factor = support*tone*(1.-glint)
        matte[i] = np.clip(factor,0,1)
        gain = 1. + .130*factor/np.maximum(y,.025)
        exact[i] = np.rint(np.clip(pixels*gain[...,None],0.,1.)*255.).astype(np.uint8)
    if not np.array_equal(exact[matte==0],spectral[matte==0]):
        raise ArithmeticError('The target changed dark, specular or out-of-scope pixels')
    locked_shades = (paint>.32)&((light<=cut[:,0,None,None])|(light>=cut[:,3,None,None]))
    if np.any(matte[locked_shades]):
        raise ArithmeticError('A per-frame darkest or brightest reference pixel entered the lift')
    # Use the archived cobalt guide as the matched visual source, while the
    # stored source RGB remains available for reconstructing its delivery.
    if source.shape!=exact.shape:
        raise ValueError('The cobalt target has the wrong full-frame clock')
    return exact,matte,bounds,int(locked_shades.sum())


def frame_metrics(mask, before, after):
    regions = mask>=.33
    first,second = (v.astype(np.float32)@LUMA for v in (before,after))
    valid = np.flatnonzero(regions.sum(axis=(1,2))>=48)
    per_frame = np.array([(np.median(first[i,regions[i]]),np.median(second[i,regions[i]])) for i in valid])
    f = regions[134]
    if len(valid)<120 or f.sum()<100:
        raise ValueError('Too few reliable midtone pixels throughout the tracked door')
    hue = [float(np.median(r[:,2]-r[:,0])) for r in (before[134,f].astype(float),after[134,f].astype(float))]
    return {'frames':int(len(valid)),'median_6_second_luma':np.median(per_frame,axis=0).tolist(),
            'focus_frame':134,'focus_pixels':int(f.sum()),
            'focus_luma':[float(np.median(i[134,f])) for i in (first,second)],'focus_blue_minus_red':hue}


def run(out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    old = json.loads((BEFORE/'summary.json').read_bytes())
    ready = BEFORE/'delivery/variants/variant-001.mp4'
    old_jobs = old['original_vae_jobs']
    paths = {SOURCE:old['source_sha256'],ready:old['candidate']['file_sha256'],
             BEFORE/'guide/reference.mp4':old_jobs['guide']['input_sha256'],
             BEFORE/'guide/code.latent':old_jobs['guide']['output_sha256'],
             BEFORE/'trial/edited.latent':old_jobs['edited_decode']['input_sha256'],
             BEFORE/'trial/hero.mp4':old_jobs['edited_decode']['output_sha256'],
             BEFORE/'source/hero.mp4':old_jobs['source_decode']['output_sha256'],
             BEFORE/'scope.npz':old['scope_sha256']}
    if any(ref.digest(p)!=h for p,h in paths.items()):
        raise ValueError('The preceding cobalt experiment does not match its full lineage')
    original = ref.read_rgb(SOURCE)
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(BEFORE/'guide/reference.mp4'),
        '-an','-frames:v','144','-pix_fmt','rgb24','-f','rawvideo','-threads','1','-'])
    guide = np.frombuffer(raw,np.uint8).reshape(original.shape)
    with np.load(BEFORE/'scope.npz',allow_pickle=False) as maps:
        paint,guard = (maps[n].astype(np.float32) for n in ('paint','guard'))
    authored,matte,cut,protected_count = target(original,guide,paint)
    np.savez_compressed(out/'midtone-matte.npz',matte=matte,bounds=cut)
    old_rgb = ref.read_rgb(BEFORE/'trial/hero.mp4').astype(np.float32)
    source_rgb = ref.read_rgb(BEFORE/'source/hero.mp4').astype(np.float32)
    flows = ref.flow_maps(original)
    base = np.rint(np.clip(original + np.minimum(1.,1.75*paint)[...,None]
        *ref.stabilize_difference(old_rgb-source_rgb,paint,flows),0,255)).astype(np.uint8)
    ref.encode(out/'spectral-check.mp4',base)
    if ref.digest(out/'spectral-check.mp4')!=old['candidate_source_sha256']:
        raise ValueError('Could not reconstruct the preceding spectral composite')
    clip = out/'reference.mp4'
    ref.write_reference(clip,authored)
    pids = queue_and_pids()
    reference, enc = ref.vae_job('encode',clip,out,3)
    print('ModelArts original VAE midtone encode',enc['seconds'],flush=True)
    base_code = ref.read_latent(BEFORE/'trial/edited.latent')
    reference_delta = ref.read_latent(reference)-ref.read_latent(BEFORE/'guide/code.latent')
    gate = np.minimum(1.,5.5*ref.latent_mask(matte))
    mixed = base_code+1.45*gate*reference_delta
    fixed = np.broadcast_to(gate==0,mixed.shape)
    if not np.array_equal(mixed[fixed],base_code[fixed]):
        raise ValueError('Tone edit escaped its latent support')
    patched, projection = ref.weight_guard(mixed,base_code,ref.latent_mask(guard),ref.projection(ref.PREVIOUS/'tight'))
    if projection['rank']!=1 or projection['relative_change']<=0 or queue_and_pids()!=pids:
        raise ValueError('The isolated protection intervention did not complete')
    path = out/'edited.latent'
    ref.save_latent(path,patched)
    result, dec = ref.vae_job('decode',path,out,3)
    if queue_and_pids()!=pids:
        raise ValueError('The resident H3 service changed during research')
    change = ref.stabilize_difference(ref.read_rgb(result).astype(np.float32)-old_rgb,matte,flows)
    final = np.rint(np.clip(base+np.minimum(1.,3.05*matte)[...,None]*change,0,255)).astype(np.uint8)
    if not np.array_equal(final[matte==0],base[matte==0]):
        raise ArithmeticError('Cobalt shadows, specular highlights or geometry changed outside the lift')
    raw_dir = out/'raw'
    raw_dir.mkdir(exist_ok=True)
    pre = raw_dir/'variant-001.mp4'
    ref.encode(pre,final)
    manifest = out/'delivery/delivery.json'
    if not manifest.is_file():
        env,_ = shared.encoder(out,8)
        shared.run(sys.executable,ROOT/'research/fresh100/delivery.py','--master',SOURCE,'--decoded',raw_dir,
                   '--count',1,'--group-size',1,'--jobs',1,'--output',out/'delivery','--work',out/'hypit',env=env)
    ledger = json.loads(manifest.read_bytes())
    entry = ledger['variants'][0]
    delivered = out/'delivery'/entry['file']
    if entry['source_sha256']!=ref.digest(pre) or entry['file_sha256']!=ref.digest(delivered) or not ledger['audio']['pcm_identical_to_source']:
        raise ValueError('Hypit delivery does not match the tone variant')
    compare_file = out/'red-door-comparison.mp4'
    compare_file.unlink(missing_ok=True)
    comparison = three_way((ready,delivered,DIRECT_BLUE),out,title='备用母版 · 同一蓝漆的侧门明暗对照',
                           labels=('钴蓝 · 原潜空间版本','钴蓝 · 仅提高侧门中间调','H3 直出 · 独立同色对照'))
    before,after = (ref.read_rgb(p) for p in (ready,delivered))
    photo = Image.new('RGB',(1176,310),'#121c22')
    draw = ImageDraw.Draw(photo)
    for i,(name,frame) in enumerate((('钴蓝 · 原潜空间版本',before[134]),('仅提高侧门中间调',after[134]),
                                    ('H3 直出 · 独立同色对照',ref.read_rgb(DIRECT_BLUE)[134]))):
        x = 8+392*i
        draw.text((x,14),name,font=shared.font(17,True),fill='#f3faf9')
        photo.paste(Image.fromarray(frame),(x,45))
    photo.save(out/'focus.jpg',quality=95,subsampling=0)
    metrics = frame_metrics(matte,before,after)
    ref.dump(out/'summary.json',{'source_kind':'midtones refinement of archived Ref2VA cobalt latent trial',
        'spectral_delivery_sha256':ref.digest(ready),'spectral_pre_encode_replayed':True,
        'spectral_guide_sha256':ref.digest(BEFORE/'guide/reference.mp4'),'spectral_latent_sha256':ref.digest(BEFORE/'trial/edited.latent'),
        'authored_reference_encode':enc,'edited_latent_decode':dec,'isolated_rank_one_projection':projection,
        'new_t2v_jobs':0,'new_video_denoising_jobs':0,'processes_unchanged':True,
        'midtone_matte_sha256':ref.digest(out/'midtone-matte.npz'),'changed_outside_matte_before_encoding':0,
        'protected_lowest_decile_highest_eight_percent_pixel_frames':protected_count,
        'audio':ledger['audio'],'candidate':entry,'comparison':comparison,'midtone_results':metrics})
    print(delivered,metrics,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args().out.resolve())
