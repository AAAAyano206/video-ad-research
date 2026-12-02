"""Probe source-observed environment luminance in the existing 2.5D reflection field."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_normal_target as normal

HIGH, MATERIAL, REF = normal.high, normal.material, normal.REF
OUT = HIGH.WORK.parent/'highres-environment-source'
BASE = HIGH.WORK.parent/'highres-normal/gain-0.86/red.mp4'
TEST = (64,104,134)
SIZE = (224,173)
ANGLES = (-.67,.67,-.57,.40)
FOCAL = 309.0
TRAINING = tuple(i for i in range(2,144,6) if min(abs(i-j) for j in TEST)>5)


def horizon(frame,car):
    """Pick the observed sky/sea transition where the car cannot vote."""
    y = frame.astype(np.float32)@REF.LUMA
    y = REF.gaussian(y,1.08)
    confidence = []
    for row in range(79,121):
        valid = np.max(car[row-3:row+4,255:382],axis=0)<.05
        signal = y[row-2,255:382][valid]-y[row+2,255:382][valid]
        confidence.append(np.median(signal) if len(signal)>=48 else 0.)
    valid_top = max(confidence)
    if valid_top<4.:
        raise ValueError('Cannot locate a visible sea horizon')
    return 79+np.argmax(confidence),float(valid_top)


def project_atlas(frame,car,skyline,view_offset):
    """Project the camera-view radiance into a limited reflected-direction proxy."""
    x0,x1,y0,y1 = ANGLES
    u,v = np.meshgrid(np.linspace(x0,x1,SIZE[0]),np.linspace(y1,y0,SIZE[1]))
    az = u-view_offset
    xx = frame.shape[1]/2-.5+FOCAL*np.tan(az)
    yy = skyline-FOCAL*np.tan(v)/np.cos(az)
    xx,yy = xx.astype(np.float32),yy.astype(np.float32)
    car = cv2.dilate(car.astype(np.float32),np.ones((9,9),np.uint8))
    allowed = (xx>=3.)&(xx<frame.shape[1]-4.)&(yy>=3.)&(yy<frame.shape[0]-4.)
    allowed &= cv2.remap(car,xx,yy,cv2.INTER_LINEAR)<.04
    # Sky is far, rail and road are only a same-shot approximation as the
    # camera translates. Exclude the uncertain sea/crest transition.
    offset = yy-skyline
    layer = np.zeros(xx.shape,np.uint8)
    layer[offset<-5] = 1
    layer[(offset>11)&(offset<34+.022*xx)] = 2
    layer[offset>52+.027*xx] = 3
    allowed &= layer>0
    rgb = frame.astype(np.float32)/255.
    luminance = (REF.to_linear(rgb)@REF.LUMA).astype(np.float32)
    observed = cv2.remap(luminance,xx,yy,cv2.INTER_LINEAR)
    return np.where(allowed,observed,np.nan),np.where(allowed,layer,0)


def fixed_map(samples):
    observations, layers = map(np.stack,zip(*samples,strict=True))
    count = np.sum(np.isfinite(observations),axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        aggregate = np.nanmedian(observations,axis=0)
        mad = np.nanmedian(np.abs(observations-aggregate[None]),axis=0)
    evidence_per_layer = np.stack([(layers==label).sum(axis=0) for label in (1,2,3)])
    dominant_count = np.max(evidence_per_layer,axis=0)
    coded_layer = np.where(count>0,np.argmax(evidence_per_layer,axis=0)+1,0)
    confidence = REF.smoothstep(dominant_count.astype(np.float32),3.,9.)
    confidence *= dominant_count/np.maximum(count,1)
    confidence *= 1.-REF.smoothstep(np.nan_to_num(mad,nan=.20),.006,.038)
    luminance = np.nan_to_num(aggregate,nan=0.).astype(np.float32)
    # Apply bandpass only within same scene layer, so no artificial outline
    # appears at atlas voids or at the independently inferred layer limits.
    band = np.zeros_like(luminance)
    for label in (1,2,3):
        inside = confidence*(coded_layer==label)
        highlight = normal.smooth_area(luminance,inside,2.8)
        broad = normal.smooth_area(luminance,inside,11.5)
        band += (highlight-broad)*inside
    return luminance,band,confidence,coded_layer,count


def angles_for_ray(ray,az0):
    return (np.arctan2(ray[...,0],ray[...,2])-az0,
            np.arctan2(ray[...,1],np.hypot(ray[...,0],ray[...,2])))


def sample_map(atlas,az,alt):
    x0,x1,y0,y1 = ANGLES
    x = (az-x0)*(SIZE[0]-1)/(x1-x0)
    y = (y1-alt)*(SIZE[1]-1)/(y1-y0)
    return cv2.remap(atlas,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR)


def physical_band(image,fit_mask):
    return normal.smooth_area(image,fit_mask,2.25)-normal.smooth_area(image,fit_mask,8.0)


def scene_holdout_detail(scene,visibility,layer,band):
    response = np.zeros_like(scene)
    for value in (1,2,3):
        same = (visibility&(layer==value)).astype(np.float32)
        active = same>0.
        image = np.where(active,scene,0.)
        response += (normal.smooth_area(image,same,2.8)-normal.smooth_area(image,same,11.5))*same
    return normal.masked_corr(band[visibility],response[visibility])


def evidence(path,luminance,band,confidence,layer,controls,proposed,residuals,matte,frozen):
    canvas = Image.new('RGB',(1500,790),'#eef4f5')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((20,10),'门板反光 · 母版可见环境的方向采样',font=font(31,True),fill='#172f3d')
    draw.text((20,53),'可见环境是近似照明参考。上下两组用了同一时刻与同一母版。',font=font(18),fill='#385a6e')
    bands = (('可见环境亮度',np.repeat(REF.to_rgb(luminance)[...,None],3,axis=-1)),
             ('带通亮度起伏',np.repeat(np.clip(.5+band*8,0,1)[...,None],3,axis=-1)),
             ('方向支持度',np.repeat(confidence[...,None],3,axis=-1)),
             ('采样分层：天空 / 护栏 / 路面',np.array([[.07,.07,.07],[.39,.63,.85],[.51,.46,.35],[.23,.29,.39]])[layer]))
    for i,(title,rgb) in enumerate(bands):
        x = 20+362*i
        draw.text((x,87),title,font=font(17,True),fill='#284956')
        view = Image.fromarray(MATERIAL.rounded(rgb)).resize((336,158),Image.Resampling.LANCZOS)
        canvas.paste(view,(x,113))
    headings = ('原银灰母版', '同轨道的原生红漆', '加入环境方向采样', '预计亮度变动 · 蓝暗红亮')
    for i,title in enumerate(headings):
        draw.text((20+362*i,290),title,font=font(19,True),fill='#284956')
    for row,j in enumerate(TEST):
        m = matte[j]
        y,x = np.nonzero(m>.07)
        if len(x):
            crop = (max(0,int(x.min())-75),max(0,int(y.min())-75),min(HIGH.W,int(x.max())+73),min(HIGH.H,int(y.max())+72))
        else:
            crop = (0,68,HIGH.W,HIGH.H-12)
        change = np.clip(residuals[j]/8,-1,1)
        display = np.stack((.14+.8*np.maximum(change,0),.14+.10*np.abs(change),.14+.8*np.maximum(-change,0)),axis=-1)
        views = (normal.native(frozen[j]),controls[j],proposed[j],MATERIAL.rounded(display))
        for column,img in enumerate(views):
            view = Image.fromarray(img).crop(crop)
            scale = min(336/view.width,127/view.height)
            canvas.paste(view.resize((round(view.width*scale),round(view.height*scale)),Image.Resampling.LANCZOS),
                         (20+362*column,320+151*row))
        draw.text((20,451+151*row),f'{j/24:.2f} 秒',font=font(17),fill='#385a6e')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source,emit):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    src = json.loads((source.parent/'lineage.json').read_bytes())
    original_sha,source_sha = REF.digest(MATERIAL.MASTER),REF.digest(source)
    geometry_note = normal.OUT/'receipt.json'
    geom = json.loads(geometry_note.read_bytes())
    geometry_fields = normal.OUT/'masks.npz'
    tracking_sha = REF.digest(normal.TRACK)
    if not (src['selected_picture_sha256']==source_sha and src['master_sha256']==original_sha
            and src.get('h3_direct_used_as_input') is False and geom['master_sha256']==original_sha
            and geom['pre_encode_mask_sha256']==REF.digest(geometry_fields)
            and geom['fixed_silver_tracking_sha256']==tracking_sha and geom['geometry_checks_passed']
            and src['encodes']['normal']['input_sha256']==geom['reference_sha256s']['normal']):
        raise ValueError('Inputs must be linked to the verified fixed native shot and its accepted normal field')
    geometry = tuple(geom['parametric_shape'])
    tracks = json.loads(normal.TRACK.read_bytes())['frame_observations']
    silver,_,_,_,door,car,_,_,_ = MATERIAL.tracking.source_state()
    with np.load(geometry_fields,allow_pickle=False) as fields:
        base_matte = fields['normal'].astype(np.float32)
        normal_proof = fields['surface_normals']
        predicted_shape = fields['white'].astype(np.float32)
    original = HIGH.read(source)
    view_angles = []
    views = []
    observed_horizon = {}
    for i,frame in enumerate(silver):
        u,v,view = normal.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        views.append(view)
        view_angles.append(np.arctan2(view[0],view[2]))
        if i in (*TRAINING,*TEST):
            try:
                observed_horizon[i] = horizon(frame,car[i])
            except ValueError:
                continue
    az0 = -float(np.median(view_angles))
    if len(observed_horizon)<16 or not set(TEST)<=set(observed_horizon):
        raise ValueError('Too few unobstructed horizon measurements in fixed silver')
    used = sorted(set(TRAINING)&set(observed_horizon))
    samples = [project_atlas(silver[i],car[i],observed_horizon[i][0],az0+view_angles[i]) for i in used]
    luminance,band,confidence,layer,count = fixed_map(samples)
    proposed = original.copy()
    guide_mask = np.zeros_like(base_matte,dtype=np.float16)
    native_residuals = {}
    metrics = {}
    estimate,holdout_mattes = {},{}
    for i,(frame,view) in enumerate(zip(silver,views,strict=True)):
        n = normal_proof[i].astype(np.float32)
        n /= np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-7)
        dot = np.maximum(n@view,0.)
        rays = 2.*dot[...,None]*n-view
        az,alt = angles_for_ray(rays,az0)
        texture = sample_map(band,az,alt)
        covered = sample_map(confidence,az,alt)
        native_luma = original[i].astype(np.float32)@REF.LUMA
        support = normal.native(covered)
        glint = (native_luma>135.) | (native_luma-REF.gaussian(native_luma,3.4)>20.)
        forbidden = glint | (native_luma<10.) | (base_matte[i]<1e-4)
        mask = base_matte[i]*REF.smoothstep(support,.25,.68)
        mask[forbidden] = 0.
        rgb = REF.to_linear(original[i].astype(np.float32)/255.)
        luma = rgb@REF.LUMA
        delta = normal.native(texture)*mask
        tone = 1.+np.clip(1.65*delta/(luma+.044),-.22,.23)
        edit = MATERIAL.rounded(REF.to_rgb(np.clip(rgb*tone[...,None],0.,1.)))
        edit[mask==0] = original[i,mask==0]
        if np.any(edit[forbidden]!=original[i,forbidden]):
            raise ValueError('Changed a protected pixel in the candidate')
        proposed[i] = edit
        guide_mask[i] = mask
        if i in TEST:
            scene,labels = project_atlas(frame,car[i],observed_horizon[i][0],az0+view_angles[i])
            visible = np.isfinite(scene)&(confidence>.4)&(labels==layer)
            diff = scene[visible]-luminance[visible]
            panel = cv2.resize(base_matte[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
            supported = (panel>.22)&(covered>.45)
            observed = (frame.astype(np.float32)@REF.LUMA)/255.
            shape = predicted_shape[i]
            remainder = physical_band(observed,panel)-physical_band(shape,panel)
            expected = physical_band(texture,panel)
            # True camera half-space coverage cannot be claimed from the
            # front-camera proxy. Test the outward 3D ray against the actual
            # camera-to-car view centered on the opposite vector.
            camera = -view
            direction_fit = (rays@camera) > np.cos(np.deg2rad(39.))
            image_change = (edit.astype(np.float32)-original[i])@REF.LUMA
            native_residuals[i] = image_change
            estimate[i],holdout_mattes[i] = texture,covered
            metrics[str(i)] = {
                'atlas_holdout_overlap_pixels':int(visible.sum()),
                'atlas_holdout_median_abs_linear_luma':float(np.median(np.abs(diff))) if len(diff) else None,
                'atlas_holdout_scene_luma_pearson':normal.masked_corr(scene[visible],luminance[visible]),
                'atlas_holdout_within_layer_band_pearson':scene_holdout_detail(scene,visible,layer,band),
                'paint_proxy_supported_fraction':float(supported.sum()/max(1,np.count_nonzero(panel>.22))),
                'paint_proxy_supported_pixels':int(supported.sum()),
                'paint_actual_outward_camera_direction_overlap_fraction':float(np.mean(direction_fit[panel>.22])),
                'heldout_silver_residual_texture_pearson':normal.masked_corr(expected[supported],remainder[supported]),
                'native_luma_mean_abs_delta_in_active_edit':float(np.abs(image_change[mask>.18]).mean()) if np.any(mask>.18) else 0.,
                'native_pixels_changed':int(np.any(edit!=original[i],axis=-1).sum()),
            }
    scene_ok = all(info['atlas_holdout_overlap_pixels']>900 and info['atlas_holdout_median_abs_linear_luma']<.055
                   and info['atlas_holdout_within_layer_band_pearson'] is not None
                   and info['atlas_holdout_within_layer_band_pearson']>.15
                   and info['paint_proxy_supported_fraction']>.55 for info in metrics.values())
    correlations = [x['heldout_silver_residual_texture_pearson'] for x in metrics.values()]
    paint_ok = all(x is not None and x>-.15 for x in correlations) and sum(x>.14 for x in correlations)>=2
    effect_ok = all(x['native_luma_mean_abs_delta_in_active_edit']>=1.2 for x in metrics.values())
    assets = {}
    diagnostic = out/'focus.jpg'
    evidence(diagnostic,luminance,band,confidence,layer,original,proposed,native_residuals,guide_mask,silver)
    atlas_path = out/'atlas.npz'
    np.savez_compressed(atlas_path,luminance=luminance,band=band,confidence=confidence,layer=layer,count=count,
                        focal_proxy=np.stack([estimate[i] for i in TEST]),
                        focal_support=np.stack([holdout_mattes[i] for i in TEST]))
    matte_sha = None
    if emit and scene_ok and paint_ok and effect_ok:
        for name,frames in (('neutral',original),('normal',proposed)):
            media = out/f'{name}.mp4'
            HIGH.output(media,frames,0,tail=14)
            assets[name] = REF.digest(media)
        path = out/'masks.npz'
        np.savez_compressed(path,normal=guide_mask)
        matte_sha = REF.digest(path)
    receipt = {
        'method':'fixed reflected-angle luminance proxy from source-visible sky, rail and road; estimated ordinary video camera geometry',
        'master_sha256':original_sha,'native_source_sha256':source_sha,'native_lineage_sha256':REF.digest(source.parent/'lineage.json'),
        'h3_direct_used_as_input':False,'original_geometry_receipt_sha256':REF.digest(geometry_note),
        'geometry_parameters':list(geometry),'assumed_focal_length_lowres_px':FOCAL,'azimuth_center_rad':az0,
        'scene_layer_support_counts':{str(i):int(np.sum((layer==i)&(confidence>.4))) for i in (1,2,3)},
        'atlas_training_frames':used,'atlas_heldout_frames':list(TEST),'heldout':metrics,
        'scene_support_passed':scene_ok,'paint_evidence_passed':paint_ok,'native_effect_passed':effect_ok,
        'projection_limit':'Source-facing observations form an angular proxy. They do not observe the outward hemisphere directly.',
        'pre_encode_mask_sha256':matte_sha,'reference_sha256s':assets,'atlas_sha256':REF.digest(atlas_path),
        'outside_matte_rgb_changed_before_encode':0,'focus_sha256':REF.digest(diagnostic),'output_requested':emit,
    }
    REF.dump(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('heldout','scene_support_passed','paint_evidence_passed','native_effect_passed','reference_sha256s')},indent=2))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=BASE)
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--emit',action='store_true',help='Write matched VAE guides after metrics and visual inspection pass.')
    args = cli.parse_args()
    run(args.out.resolve(),args.source.resolve(),args.emit)
