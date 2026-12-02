"""Shape the existing native clearcoat reflection and lower red mids."""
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

REF = high.ref
BASE = high.WORK.parent/'highres-edge/gentle'
OUT = high.WORK.parent/'highres-clearcoat-source'
TIMES = (64,104,134)


def resize(frame, how=cv2.INTER_LINEAR):
    return cv2.resize(frame,(high.W,high.H),interpolation=how)


def moments(weight, y):
    mass = weight.sum(axis=0)
    use = np.clip(mass/.16,0.,1.)
    center = (weight*y).sum(axis=0)/np.maximum(mass,1e-6)
    spread = np.sqrt((weight*(y-center[None])**2).sum(axis=0)/np.maximum(mass,1e-6))
    reliable = warm.row_smooth(use,4.)
    smooth = lambda a: warm.row_smooth(a*use,4.)/np.maximum(reliable,1e-6)
    return smooth(center),smooth(spread),reliable


def target_fields(silver, coverage, hood, shoulder, door, safe, sample):
    """Use the real silver ridge location, with bounded registered material cues."""
    source, donor = material.tracking.aligned_landmarks(json.loads(warm.ANCHORS.read_bytes()),len(silver))
    y,x = np.mgrid[:256,:384].astype(np.float32)
    grid = np.stack((x,y),axis=-1).reshape(-1,2)
    lift,curve,shade = (np.empty_like(coverage) for _ in range(3))
    widths = {}
    for i,(frame,probe) in enumerate(zip(silver,sample,strict=True)):
        ridge = warm.warm_ridge(frame,shoulder[i],safe[i],i,y)
        center,source_width,reliability = moments(ridge**2,y)
        shift = y-center[None]
        window = np.exp(-.5*(shift/6.6)**2) * reliability[None]
        reference = material.tracking.warp(probe,source[i],donor[i],grid).astype(np.float32)
        r,g,b = np.moveaxis(reference,-1,0)
        # Use only smoothed columnwise spread and intensity on the
        # source-centered support. Donor positions and pixels are not copied.
        donor_gold = REF.smoothstep(g-b,1.,27.) * REF.smoothstep(r-b,9.,40.)
        reliable_color = REF.smoothstep(r,29.,64.) * (1.-REF.smoothstep(b-r,0.,10.))
        donor_score = window * donor_gold * reliable_color * safe[i]
        _,donor_width,guide_reliability = moments(donor_score**2,y)
        source_warmth = REF.gaussian(frame[...,0].astype(np.float32)-frame[...,2],1.45)
        held = (ridge*REF.smoothstep(source_warmth,0.,25.)).max(axis=0)
        column_strength = warm.row_smooth(.61*held+.39*donor_score.max(axis=0),4.65)
        variation = 2.*REF.smoothstep(column_strength,.025,.48)-1.
        guide_width = guide_reliability*np.clip(donor_width-2.9,-1.9,2.1)
        width = np.clip(2.75+.53*source_width+.46*guide_width+1.13*variation,2.,4.8)
        zone = safe[i]*(1.-.92*REF.smoothstep(hood[i],.19,.67))
        contact = np.maximum(shoulder[i],door[i])
        zone *= REF.smoothstep(contact,.075,.54)
        active = zone * reliability[None]
        shinier = np.exp(-.5*(shift/width[None])**2)
        original = np.exp(-.5*(shift/4.85)**2)
        upscale = .10*shinier * variation[None] + .12*np.maximum(shinier-original,0.)
        compress = .72*np.maximum(original-shinier,0.) + .13*shinier*np.maximum(-variation[None],0.)
        lift[i] = active*upscale
        curve[i] = active*compress
        # Move the darkening underneath the real ridge, with a low-frequency
        # contraction gradient anchored to the silver door shade.
        local_luma = frame.astype(np.float32)@REF.LUMA
        mass = REF.gaussian(zone,5.4)
        tone = np.divide(REF.gaussian(local_luma*zone,5.4),mass,out=local_luma.copy(),where=mass>.037)
        source_dark = 1.-REF.smoothstep(tone,54.,90.)
        underneath = np.exp(-.5*((shift-10.4)/7.4)**2)*REF.smoothstep(shift,3.7,8.9)
        shade[i] = active*underneath*(.42+.58*source_dark)
        if i in TIMES:
            good = reliability>.54
            widths[str(i)] = {'silver_ridge_columns':int(good.sum()),
                 'width_px_at_576_percentiles':np.percentile(1.5*width[good],(10,50,90)).round(4).tolist() if np.any(good) else []}
    motion = REF.flow_maps(silver)
    fields = tuple(.57*v+.43*warm.stabilize_warmth(v,safe,motion) for v in (lift,curve,shade))
    return (*fields,widths)


def make_picture(rgb, plus, minus, shadow, approved):
    source = rgb.astype(np.float32)/255.
    luma = (source@REF.LUMA)*255.
    floor = luma<10.0
    near = REF.gaussian(luma,3.2)
    glints = (luma>139.)|((luma-near)>21.)
    scope = approved*(1.-REF.smoothstep(luma-near,12.,21.))
    scope[floor|glints] = 0.
    gold = (source[...,1]-source[...,2])*255.
    old_glow = REF.smoothstep(gold,.8,17.)*REF.smoothstep(luma,28.,58.)
    glow = (plus-minus)*scope*old_glow*(1.-REF.smoothstep(luma,96.,137.))
    lows = (shadow*scope*REF.smoothstep(luma,10.,22.)*(1.-REF.smoothstep(luma,39.,75.))
            *(1.-.82*old_glow))
    # The old warm lobe is locally reshaped, using a common channel gain
    # rather than adding any synthetic yellow/red. The lower mids retain
    # the source's dark floor and stronger specular points.
    target = REF.to_linear(source)*np.clip(1.+1.33*glow-1.12*lows,.41,1.20)[...,None]
    result = material.rounded(REF.to_rgb(np.clip(target,0.,1.)))
    glow_mask = np.clip(8.5*np.abs(glow),0.,1.)
    shadow_mask = np.clip(3.4*lows,0.,1.)
    matte = np.maximum(glow_mask,shadow_mask)
    result[matte==0] = rgb[matte==0]
    return result,matte,glow_mask,shadow_mask,floor|glints


def plot(path, silver, old, new, masks):
    base = Image.new('RGB',(1497,684),'#eef3f6')
    d = ImageDraw.Draw(base)
    font = material.codec.font
    d.text((18,12),'同母版清漆反光与暗红层次 · 编码输入',font=font(31,True),fill='#152f3b')
    d.text((18,56),'原肩线定位反光。依据局部条件改变宽度及亮度，并在反光下方深化连续暗面。',font=font(18),fill='#36556a')
    names = ('银灰原片和漆面范围','冻结柔边试片', '清漆与暗红过渡参考')
    for j,name in enumerate(names):
        d.text((18+493*j,91),name,font=font(20,True),fill='#152f3b')
    for row,i in enumerate(TIMES):
        m = masks[i].astype(np.float32)
        sy,sx = np.nonzero(m>.075)
        region = (max(0,int(sx.min())-55),max(0,int(sy.min())-52),
                  min(high.W,int(sx.max())+110),min(high.H,int(sy.max())+64))
        native_silver = resize(silver[i],cv2.INTER_LANCZOS4).astype(np.float32)
        show = .42*m[...,None]
        native_silver = np.rint(native_silver*(1.-show)+show*np.array([71,221,152])).astype(np.uint8)
        for j,picture in enumerate((native_silver,old[i],new[i])):
            sample = Image.fromarray(picture).crop(region)
            scale = min(477/sample.width,156/sample.height)
            sample = sample.resize((round(scale*sample.width),round(scale*sample.height)),Image.Resampling.LANCZOS)
            base.paste(sample,(18+493*j,121+183*row))
        d.text((18,280+183*row),f'{i/24:.2f} 秒',font=font(15),fill='#36556a')
    base.save(path,quality=94,subsampling=0)


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    media = BASE/'red.mp4'
    base_proof = json.loads((BASE/'lineage.json').read_bytes())
    guide_proof = json.loads((warm.INSPIRATION.parent/'receipt.json').read_bytes())
    master_sha = REF.digest(material.MASTER)
    if (REF.digest(media)!=base_proof['selected_picture_sha256'] or base_proof['master_sha256']!=master_sha
            or base_proof['h3_direct_used_as_input'] or REF.digest(warm.INSPIRATION)!=guide_proof['video_sha256']
            or guide_proof['reference_sha256']!=master_sha):
        raise ValueError('Inputs are not bound to the selected same-mother result')
    old = high.read(media)
    silver,coverage,hood,shoulder,door,_,guard,_,tracked = material.tracking.source_state()
    sample = material.codec.raw_rgb(warm.INSPIRATION)
    source = high.prior.WORK/'guided-fields.npz'
    flow_proof = json.loads((high.prior.WORK/'guides.json').read_bytes())
    if REF.digest(source)!=flow_proof['tracked_fields_sha256'] or flow_proof['master_sha256']!=master_sha:
        raise ValueError('Material shape does not match the source guide')
    with np.load(source,allow_pickle=False) as data:
        rear = data['rear_guard']>0
        safe = data['alpha'].astype(np.float32)*(1.-REF.smoothstep(guard,.035,.48))
    safe[rear] = 0.
    plus,minus,shadow,metrics = target_fields(silver,coverage,hood,shoulder,door,safe,sample)
    new = old.copy()
    matte,glow_map,shade_map = (np.empty(old.shape[:-1],np.float16) for _ in range(3))
    for i,before in enumerate(old):
        permitted = resize(REF.smoothstep(safe[i],.045,.44))
        permitted[resize(rear[i].astype(np.uint8),cv2.INTER_NEAREST)>0] = 0.
        after,mask,g,w,protected = make_picture(before,resize(plus[i]),resize(minus[i]),resize(shadow[i]),permitted)
        matte[i],glow_map[i],shade_map[i] = mask,g,w
        if np.any(after[matte[i]==0]!=before[matte[i]==0]) or np.any(after[protected]!=before[protected]):
            raise ValueError('New material shape touched protected input pixels')
        new[i] = after
        if i in TIMES:
            delta = (after.astype(np.float32)-before)@REF.LUMA
            changed = np.any(after!=before,axis=-1)
            selected = (w>.30)&(g<.13)
            gold = (g>.26)&(w<.13)
            metrics[str(i)].update({'touched_pixels':int(changed.sum()),'strong_lower_mid_pixels':int(selected.sum()),
                'mean_lower_mid_luma_delta':float(delta[selected].mean()) if np.any(selected) else None,
                'strong_clearcoat_pixels':int(gold.sum()),
                'mean_clearcoat_abs_luma_delta':float(np.abs(delta[gold]).mean()) if np.any(gold) else None})
    assets = {}
    for name,pixels in (('neutral',old),('clearcoat',new)):
        path = out/(name+'.mp4')
        high.output(path,pixels,0,tail=14)
        assets[name] = {'sha256':REF.digest(path),'before_encoding_rgb_sha256':hashlib.sha256(pixels).hexdigest()}
    support = out/'masks.npz'
    np.savez_compressed(support,clearcoat=matte,glow=glow_map,shadow=shade_map)
    exhibit = out/'focus.jpg'
    plot(exhibit,silver,old,new,matte)
    REF.dump(out/'receipt.json',{'method':'source ridge geometry and bounded measured material width; reshape old glow and deepen subjacent lower mids',
        'master_sha256':master_sha,'native_source_sha256':base_proof['selected_picture_sha256'],
        'native_lineage_sha256':REF.digest(BASE/'lineage.json'),'guide_sha256':guide_proof['video_sha256'],
        'tracked_fields_sha256':REF.digest(source),'tracking_inputs':tracked,'guide_usage':'source-conditioned Ref2VA smoothed per-column warmth and width only',
        'h3_direct_used_as_input':False,'codec':'576x384 H.264 qp 0 yuv420p 24 fps, 144 plus 14 tail frames',
        'source_resolution':[high.W,high.H],'source_frames':144,'padded_frames':158,'fps':24,
        'reference_sha256s':{k:v['sha256'] for k,v in assets.items()},'variants':assets,
        'pre_encode_mask_sha256':REF.digest(support),'figure_sha256':REF.digest(exhibit),
        'outside_mask_pixels_changed_before_encoding':0,'protected_floor_or_glint_changes_before_encoding':0,
        'frame_metrics':metrics})
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
