"""Test sky-to-warm clearcoat chroma from the verified coastal HDRI, at fixed luma."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_hdri_target as hdri

HIGH, MATERIAL, REF, NORMAL = hdri.HIGH, hdri.MATERIAL, hdri.REF, hdri.normal
OUT = HIGH.WORK.parent/'highres-hdri-chroma-source'
BASE = HIGH.WORK.parent/'highres-hdri/gain-0.86/red.mp4'
TEST, TRAIN = hdri.TEST, hdri.TRAIN


def load_color(guide):
    source = hdri.OUT/f'{hdri.ASSET}_1k.hdr'
    if REF.digest(source)!=guide['asset']['file_sha256']:
        raise ValueError('Coastal HDRI differs from the fitted luminance asset')
    bgr = cv2.imread(str(source),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape != (512,1024,3) or bgr.dtype != np.float32:
        raise ValueError('Need the verified floating-point equirectangular atlas')
    rgb = bgr[...,::-1].copy()
    luminance = rgb@REF.LUMA
    rolloff = np.minimum(1.,guide['asset']['original_rgb_luminance_clip_p9975']/np.maximum(luminance,1e-6))
    softened = np.stack([hdri.roughness(channel*rolloff,4.5) for channel in np.moveaxis(rgb,-1,0)],axis=-1)
    return softened.astype(np.float32)


def opponent(rgb):
    light = rgb@REF.LUMA
    return (rgb[...,1:3]-light[...,None])/np.maximum(light[...,None],.015)


def highlight(frame,region,angles):
    """Protect deepest layers and white glints; select observed panel crossover."""
    light = frame.astype(np.float32)@REF.LUMA
    diffuse = NORMAL.smooth_area(light,region,5.2)
    elevation = angles[1]
    near_horizon = REF.smoothstep(elevation,-.53,-.21)*(1.-REF.smoothstep(elevation,.25,.63))
    highlight = REF.smoothstep(light,63.,98.)*(1.-REF.smoothstep(light,158.,201.))
    sheen = REF.smoothstep(light-diffuse,-14.,5.)
    return (region*near_horizon*highlight*(.40+.60*sheen)).astype(np.float32)


def regression(source,hdr,w):
    """Restrict channel calibration to constant intercepts and positive gain."""
    count = float(w.sum())
    means_s = np.sum(source*w[:,None],axis=0)/count
    means_h = np.sum(hdr*w[:,None],axis=0)/count
    hs,ss = hdr-means_h,source-means_s
    gains = np.clip(np.sum(hs*ss*w[:,None],axis=0)/(np.sum(hs*hs*w[:,None],axis=0)+.009*count),0.,.70)
    return means_s,means_h,gains


def predict(atlas,angles,yaw):
    az,el = angles
    spectral = np.stack([hdri.angular_sample(channel,az,el,yaw) for channel in np.moveaxis(atlas,-1,0)],axis=-1)
    return opponent(spectral)


def native_target(before,normalized_delta,weights,panel):
    rgb = before.astype(np.float32)/255.
    light = rgb@REF.LUMA
    glow = light-REF.gaussian(light,3.2)
    allowed = NORMAL.native(weights)*REF.smoothstep(light,.053,.142)*(1.-REF.smoothstep(light,.37,.53))
    guarded = (panel<.0001)|(light>.53)|(light<.047)|(glow>.078)
    allowed[guarded] = 0
    linear = REF.to_linear(rgb)
    luminance = linear@REF.LUMA
    green_blue = NORMAL.native(normalized_delta)*luminance[...,None]*allowed[...,None]*.85
    green_blue = np.clip(green_blue,-.012,.012)
    balance = -(green_blue@REF.LUMA[1:])/REF.LUMA[0]
    adjustment = np.concatenate((balance[...,None],green_blue),axis=-1)
    room = np.where(adjustment>=0.,1.-linear,linear)
    bounded = np.minimum(1.,np.min(room/np.maximum(np.abs(adjustment),1e-8),axis=-1))
    adjustment *= bounded[...,None]
    result = MATERIAL.rounded(REF.to_rgb(linear+adjustment))
    result[allowed==0] = before[allowed==0]
    if np.any(result[guarded]!=before[guarded]) or np.max(np.abs(adjustment@REF.LUMA))>1e-6:
        raise ValueError('Clearcoat adjustment escaped a guard or changed linear luminance')
    return result,allowed,adjustment


def focus(path,atlas,inputs,base,result,changes,masks):
    canvas = Image.new('RGB',(1532,804),'#edf3f4')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((18,11),'透明漆层的冷暖 · 母版高光对照',font=font(32,True),fill='#173847')
    draw.text((18,56),'固定全景方向和粗糙度，比较天空蓝与暖光过渡。图中差值被放大。',font=font(18),fill='#34576b')
    ambient = np.clip(atlas/max(.05,float(np.quantile(atlas,.80))),0.,2.)
    display = MATERIAL.rounded(REF.to_rgb(ambient/(ambient+.40)))
    canvas.paste(Image.fromarray(display).resize((702,123),Image.Resampling.LANCZOS),(18,87))
    draw.text((738,109),'RGB 全景仅提供反射方向的冷暖比例',font=font(21,True),fill='#284c60')
    draw.text((738,147),'亮度固定，由蓝绿变化反算红通道补偿',font=font(18),fill='#34576b')
    for j,name in enumerate(('银灰母版透明漆层','同轨道红漆基底','尝试方向冷暖','蓝绿差值放大')):
        draw.text((18+376*j,231),name,font=font(20,True),fill='#34576b')
    for row,i in enumerate(TEST):
        y,x = np.nonzero(masks[i]>.06)
        box = (max(0,int(x.min())-74),max(0,int(y.min())-73),min(HIGH.W,int(x.max())+73),min(HIGH.H,int(y.max())+56))
        delta = np.clip(changes[i][...,1:]*80,-1.,1.)
        change = np.stack((.16+np.maximum(-delta[...,1],0.),.16+np.maximum(delta[...,0],0.),
                           .16+np.maximum(delta[...,1],0.)),axis=-1)
        frames = (NORMAL.native(inputs[i]),base[i],result[i],MATERIAL.rounded(change))
        for j,frame in enumerate(frames):
            crop = Image.fromarray(frame).crop(box)
            k = min(338/crop.width,142/crop.height)
            canvas.paste(crop.resize((round(k*crop.width),round(k*crop.height)),Image.Resampling.LANCZOS),(18+376*j,260+172*row))
        draw.text((18,407+172*row),f'{i/24:.2f} 秒',font=font(16),fill='#34576b')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source,emit):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    guide_path = hdri.OUT/'receipt.json'
    guide = json.loads(guide_path.read_bytes())
    geom_path = NORMAL.OUT/'receipt.json'
    geom = json.loads(geom_path.read_bytes())
    source_note = source.parent/'lineage.json'
    provenance = json.loads(source_note.read_bytes())
    source_sha,master_sha = REF.digest(source),REF.digest(MATERIAL.MASTER)
    geo_fields = NORMAL.OUT/'masks.npz'
    if not (source_sha==provenance['selected_picture_sha256'] and
            master_sha==provenance['master_sha256']==guide['master_sha256']==geom['master_sha256'] and
            provenance.get('h3_direct_used_as_input') is False and guide.get('h3_direct_used_as_input') is False and
            guide['geometry_receipt_sha256']==REF.digest(geom_path) and
            geom['pre_encode_mask_sha256']==REF.digest(geo_fields) and
            geom['fixed_silver_tracking_sha256']==REF.digest(NORMAL.TRACK) and
            guide['heldout_gate_passed'] and guide['native_effect_gate_passed'] and
            provenance['encodes']['normal']['input_sha256']==guide['reference_sha256s']['normal']):
        raise ValueError('Source or 2.5D or luminance lineage did not match the selected experiments')
    atlas = load_color(guide)
    yaw = guide['fitted_yaw_degrees']
    base = HIGH.read(source)
    silver,_,_,_,door,_,_,_,_ = MATERIAL.tracking.source_state()
    tracks = json.loads(NORMAL.TRACK.read_bytes())['frame_observations']
    with np.load(geo_fields,allow_pickle=False) as f:
        normals = f['surface_normals']
        regions = f['normal'].astype(np.float32)
    source_texture,texture,support = {},{},{}
    train_s,train_h,train_w = [],[],[]
    for i,frame in enumerate(silver):
        _,_,view = NORMAL.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        angles = hdri.ricochet(normals[i],view)
        panel = cv2.resize(regions[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        weighted = highlight(frame,panel,angles)
        observed = opponent(REF.to_linear(frame.astype(np.float32)/255.))
        expected = predict(atlas,angles,yaw)
        texture[i],support[i] = expected,weighted
        if i in (*TRAIN,*TEST):
            source_texture[i] = observed
        if i in TRAIN:
            active = np.flatnonzero(weighted.ravel()>.16)[::4]
            train_s.append(observed.reshape((-1,2))[active])
            train_h.append(expected.reshape((-1,2))[active])
            train_w.append(weighted.ravel()[active])
    source_gb,hdr_gb,weights = np.concatenate(train_s),np.concatenate(train_h),np.concatenate(train_w)
    constant,hdr_center,gain = regression(source_gb,hdr_gb,weights)
    result = base.copy()
    masks = np.empty(regions.shape,np.float16)
    metrics,focus_changes = {},{}
    rgb_chroma_changes = np.empty((*regions.shape,2),np.float16)
    for i in range(len(base)):
        predicted_change = np.clip((texture[i]-hdr_center)*gain,-.26,.26)
        for channel in range(2):
            predicted_change[...,channel] = NORMAL.smooth_area(predicted_change[...,channel],support[i],2.0)
        frame,mask,linear_delta = native_target(base[i],predicted_change,support[i],regions[i])
        result[i],masks[i],rgb_chroma_changes[i] = frame,mask,linear_delta[...,1:]
        if i in TEST:
            focus_changes[i] = linear_delta
            use = support[i]>.20
            truth = source_texture[i][use]
            fixed_residual = truth-constant
            predicted_residual = predicted_change[use]
            squared_base = (fixed_residual**2).mean(axis=0)
            squared_augmented = ((fixed_residual-predicted_residual)**2).mean(axis=0)
            corr = [NORMAL.masked_corr(fixed_residual[:,j],predicted_residual[:,j]) for j in range(2)]
            local = mask>.15
            code_change = np.abs(frame.astype(np.float32)-base[i])
            metrics[str(i)] = {'heldout_silver_highlight_pixels':int(use.sum()),'baseline_mse_green_blue':squared_base.tolist(),
                'directional_mse_green_blue':squared_augmented.tolist(),
                'relative_total_mse_reduction':float(1.-squared_augmented.sum()/squared_base.sum()),
                'signed_residual_correlation_green_blue':corr,
                'native_local_mean_abs_rgb_delta':float(code_change[local].mean()) if np.any(local) else 0.,
                'native_changed_pixels':int(np.count_nonzero(np.any(frame!=base[i],axis=-1))),
                'max_abs_linear_luma_delta_before_rounding':float(np.max(np.abs(linear_delta@REF.LUMA)))}
    reduction = [v['relative_total_mse_reduction'] for v in metrics.values()]
    fit_ok = min(reduction)>-.01 and sum(v>.035 for v in reduction)>=2 and np.mean(reduction)>.045
    appearance_ok = sum(v['native_local_mean_abs_rgb_delta']>.48 for v in metrics.values())>=2
    motion = {'checked':False,'valid_pairs':0}
    motion_ok = False
    if fit_ok and appearance_ok:
        flows = HIGH.ResizedFlow(REF.flow_maps(silver))
        pair_errors = []
        for i in range(1,len(base)):
            x,y,valid = flows[i,i-1]
            prior = cv2.remap(masks[i-1].astype(np.float32),x,y,cv2.INTER_LINEAR)
            active = valid & (prior>.13) & (masks[i]>.13)
            if active.sum()>=20:
                transported = cv2.remap(rgb_chroma_changes[i-1].astype(np.float32),x,y,cv2.INTER_LINEAR)
                pair_errors.append(float(np.mean(np.abs(rgb_chroma_changes[i][active]-transported[active]))))
        p95 = float(np.percentile(pair_errors,95)) if pair_errors else None
        motion_ok = len(pair_errors)>=128 and p95<.0045
        motion = {'checked':True,'valid_pairs':len(pair_errors),'p95_per_frame_mean_abs_residual_green_blue_linear':p95}
    picture = out/'focus.jpg'
    focus(picture,atlas,silver,base,result,focus_changes,masks)
    pairs,mask_sha = {},None
    if emit and fit_ok and appearance_ok and motion_ok:
        for name,frames in (('neutral',base),('normal',result)):
            path = out/f'{name}.mp4'
            HIGH.output(path,frames,0,tail=14)
            pairs[name] = REF.digest(path)
        matte = out/'masks.npz'
        np.savez_compressed(matte,normal=masks)
        mask_sha = REF.digest(matte)
    receipt = {
        'method':'same HDRI and yaw, directionally varying RGB clearcoat chroma at fixed linear luminance and same source normals',
        'asset':guide['asset'],'master_sha256':master_sha,'native_source_sha256':source_sha,
        'native_lineage_sha256':REF.digest(source_note),'luminance_guide_receipt_sha256':REF.digest(guide_path),
        'h3_direct_used_as_input':False,'frozen_horizon_yaw_degrees':yaw,'frozen_primary_roughness_degrees':4.5,
        'train_frames':list(TRAIN),'train_highlight_count':len(weights),'heldout_frames':list(TEST),
        'train_constant_green_blue':constant.tolist(),'train_hdr_green_blue_center':hdr_center.tolist(),
        'train_nonnegative_green_blue_gain':gain.tolist(),'heldout':metrics,
        'fit_gate_passed':bool(fit_ok),'native_effect_gate_passed':bool(appearance_ok),'motion_gate_passed':motion_ok,
        'motion':motion,'pre_encode_mask_sha256':mask_sha,'reference_sha256s':pairs,
        'focus_sha256':REF.digest(picture),'outside_matte_rgb_changed_before_encode':0,
        'native_resolution':[HIGH.W,HIGH.H],'codec':'H.264 qp 0 yuv420p 576x384 24fps 158 frames',
    }
    REF.dump(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('train_highlight_count','train_nonnegative_green_blue_gain','heldout',
        'fit_gate_passed','native_effect_gate_passed','motion_gate_passed','motion','reference_sha256s')},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=BASE)
    parser.add_argument('--emit',action='store_true',help='Emit only after metrics and visual review pass.')
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve(),args.emit)
