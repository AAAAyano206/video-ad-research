"""Produce a native-resolution warm environment reflection VAE input pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
import material_target as material
import warm_target as warm

ref = material.ref
OUT = high.WORK.parent/'highres-reflection-source'
TIMES = (64,104,134)


def scaled(frame, method=cv2.INTER_LINEAR):
    return cv2.resize(frame,(high.W,high.H),interpolation=method)


def vertical(frame, sigma):
    k = 2*int(np.ceil(3.*sigma))+1
    return cv2.GaussianBlur(frame,(1,k),sigmaX=1.0,sigmaY=sigma)


def projected_fields(silver, shoulder, paint, guide, locks):
    source, donor = material.tracking.aligned_landmarks(json.loads(warm.ANCHORS.read_bytes()),len(silver))
    y,x = np.mgrid[:256,:384].astype(np.float32)
    grid = np.stack((x,y),axis=-1).reshape(-1,2)
    ridge = np.empty_like(paint)
    warmth = np.empty(len(silver),np.float32)
    for i,(frame,clip) in enumerate(zip(silver,guide,strict=True)):
        ridge[i] = warm.warm_ridge(frame,shoulder[i],paint[i],i,y)
        aligned = material.tracking.warp(clip,source[i],donor[i],grid).astype(np.float32)
        sample = (shoulder[i]>.30)&(paint[i]>.30)&(aligned[...,0]>34.)
        gold = aligned[...,1]-aligned[...,2]
        warmth[i] = np.percentile(gold[sample],90) if np.count_nonzero(sample)>8 else 0.
    motion = ref.flow_maps(silver)
    # Advect the original ridge, retaining the current frame's position as
    # the dominant contribution. The guide never determines any coordinates.
    tracked = .68*ridge+.32*warm.stabilize_warmth(ridge,paint,motion)
    gain = .87+.25*ref.smoothstep(warm.row_smooth(warmth,4.),0.,23.)
    for i,(shape,allow,guard) in enumerate(zip(tracked,paint,locks,strict=True)):
        alpha = scaled(ref.smoothstep(allow,.10,.58))
        alpha[scaled(guard.astype(np.uint8),cv2.INTER_NEAREST)>0] = 0.
        core = scaled(shape)
        sigma = 3.15+2.45*ref.smoothstep(i,20.,85.)
        halo = vertical(core,sigma)
        # A soft warm band plus an independent, lower dark-red transition.
        offset = round(4+sigma*.82)
        lower = np.zeros_like(halo)
        lower[offset:] = halo[:-offset]
        lower = np.maximum(0.,lower-.22*halo)
        broad = np.minimum(1.,(1.63*halo+.50*core)*gain[i])
        yield broad*alpha, np.minimum(1.,2.1*lower)*alpha, warmth[i]


def finish(rgb, reflection, shade):
    rgbf = rgb.astype(np.float32)/255.
    y = (rgbf@ref.LUMA)*255.
    y_med = ref.gaussian(y,4.2)
    glint = (y>146.)|((y-y_med)>22.)
    floor = y<8.0
    scope = (1.-ref.smoothstep(y,113.,146.))*(1.-ref.smoothstep(y-y_med,13.,22.))
    scope[glint|floor] = 0.
    tint = reflection*scope
    shadow = shade*scope*ref.smoothstep(y,8.0,19.)*(1.-ref.smoothstep(y,46.,83.))
    shadow *= 1.-ref.smoothstep(tint,.055,.16)
    tint *= 1.-.98*ref.smoothstep(shadow,.024,.14)
    linear = ref.to_linear(rgbf)
    # Add the environment in linear light, retaining the base pigment
    # whenever only the lower shaded response needs a change.
    warmth = np.array([.236,.067,.008],np.float32)
    result = material.rounded(ref.to_rgb(np.clip(linear*(1.-.47*shadow[...,None])+tint[...,None]*warmth,0.,1.)))
    mask = np.clip(np.maximum(1.65*tint,1.31*shadow),0.,1.)
    result[mask==0] = rgb[mask==0]
    return result,mask,glint|floor,tint


def figure(path, master, before, after, mattes):
    canvas = Image.new('RGB',(1500,693),'#eef3f6')
    d = ImageDraw.Draw(canvas)
    font = material.codec.font
    d.text((18,12),'同母版高清环境倒影 · VAE 编码输入',font=font(33,True),fill='#132f3d')
    d.text((18,55),'暖色沿银灰母版原有肩线。归档参考只测幅度，下方暗红保留同一面板形状。',
           font=font(19),fill='#385769')
    for col,name in enumerate(('母版真实位置','原生试片参考','宽暖反射与暗红过渡')):
        d.text((18+493*col,89),name,font=font(20,True),fill='#132f3d')
    for j,i in enumerate(TIMES):
        m = mattes[i].astype(np.float32)
        y,x = np.nonzero(m>.055)
        crop = (max(0,int(x.min())-55),max(0,int(y.min())-53),min(high.W,int(x.max())+100),min(high.H,int(y.max())+62))
        silver = scaled(master[i],cv2.INTER_LANCZOS4)
        alpha = .47*m[...,None]
        reveal = np.rint(silver.astype(np.float32)*(1.-alpha)+alpha*np.array([58,223,144])).astype(np.uint8)
        for col,pic in enumerate((reveal,before[i],after[i])):
            frame = Image.fromarray(pic).crop(crop)
            s = min(472/frame.width,162/frame.height)
            frame = frame.resize((round(s*frame.width),round(s*frame.height)),Image.Resampling.LANCZOS)
            canvas.paste(frame,(18+493*col,120+187*j))
        d.text((18,284+187*j),f'{i/24:.2f} 秒',font=font(15),fill='#385769')
    canvas.save(path,quality=94,subsampling=0)


def run(out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    source = high.WORK/'red.mp4'
    receipt = json.loads((high.WORK/'lineage.json').read_bytes())
    donor = json.loads((warm.INSPIRATION.parent/'receipt.json').read_bytes())
    master_sha = ref.digest(material.MASTER)
    if (master_sha!=receipt['master_sha256'] or master_sha!=donor['reference_sha256']
            or ref.digest(source)!=receipt['selected_picture_sha256']
            or ref.digest(warm.INSPIRATION)!=donor['video_sha256'] or not receipt['no_direct_h3_as_input']):
        raise ValueError('Reference does not match the native and source-conditioned archived receipts')
    silver,_,_,shoulder,_,_,_,_,_ = material.tracking.source_state()
    guide = material.codec.raw_rgb(warm.INSPIRATION)
    guide_fields = high.prior.WORK/'guided-fields.npz'
    geometry = json.loads((high.prior.WORK/'guides.json').read_bytes())
    if geometry['tracked_fields_sha256']!=ref.digest(guide_fields) or geometry['master_sha256']!=master_sha:
        raise ValueError('Native crop must retain the approved paint and rear-panel guard')
    with np.load(guide_fields,allow_pickle=False) as fields:
        paint, locked = (fields['alpha'].astype(np.float32),fields['rear_guard']>0)
    old = high.read(source)
    new = old.copy()
    matte = np.empty(old.shape[:-1],np.float16)
    metrics = {}
    for i,(ridge,shade,amplitude) in enumerate(projected_fields(silver,shoulder,paint,guide,locked)):
        picture,mask,protected,strength = finish(old[i],ridge,shade)
        matte[i] = mask
        if np.any(picture[matte[i]==0]!=old[i,matte[i]==0]) or np.any(picture[protected]!=old[i,protected]):
            raise ArithmeticError('Native reference escaped protected scope')
        new[i] = picture
        if i in TIMES:
            delta = picture.astype(np.float32)-old[i]
            lit = strength>.22
            dark = (shade>.21)&(strength<.07)&(mask>0)
            sy = delta@ref.LUMA
            metrics[str(i)] = {'warm_core_pixels':int(lit.sum()),'mean_warm_core_srgb_delta':delta[lit].mean(axis=0).round(4).tolist(),
                'mean_warm_core_luma_delta':float(sy[lit].mean()),'shadow_transition_pixels':int(dark.sum()),
                'mean_shadow_luma_delta':float(sy[dark].mean()) if np.any(dark) else None,
                'guide_green_minus_blue_p90':float(amplitude),'changed_pixels':int(np.any(delta!=0,axis=-1).sum())}
    files = {}
    for name,picture in (('neutral',old),('reflection',new)):
        output = out/(name+'.mp4')
        high.output(output,picture,0,tail=14)
        files[name] = {'sha256':ref.digest(output),'rgb_before_encoding_sha256':hashlib.sha256(picture).hexdigest()}
    support = out/'masks.npz'
    np.savez_compressed(support,reflection=matte)
    sheet = out/'focus.jpg'
    figure(sheet,silver,old,new,matte)
    ref.dump(out/'receipt.json',{'method':'native warm environment layer and red falloff, on the tracked silver shoulder',
        'master_sha256':master_sha,'native_source_sha256':receipt['selected_picture_sha256'],
        'native_lineage_sha256':ref.digest(high.WORK/'lineage.json'),'guide_sha256':donor['video_sha256'],
        'guide_usage':'source-conditioned archived Ref2VA green-minus-blue P90 per-frame scalar only; no donor geometry or pixels',
        'h3_direct_used_as_input':False,'tracked_fields_sha256':ref.digest(guide_fields),
        'reference_sha256s':{k:v['sha256'] for k,v in files.items()},'variants':files,
        'pre_encode_mask_sha256':ref.digest(support),'figure_sha256':ref.digest(sheet),
        'source_resolution':[high.W,high.H],'source_frames':144,'padded_frames':158,'fps':24,'codec':'H.264 qp 0 yuv420p',
        'outside_mask_pixels_changed_before_encoding':0,'protected_floor_or_glint_changes_before_encoding':0,
        'frame_metrics':metrics})
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
