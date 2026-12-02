"""Test two physically different reflection roughness lobes using fixed coastal lighting."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_hdri_target as hdri

HIGH, MATERIAL, REF, NORMAL = hdri.HIGH, hdri.MATERIAL, hdri.REF, hdri.normal
OUT = HIGH.WORK.parent/'highres-hdri-dual-source'
BASE = HIGH.WORK.parent/'highres-hdri/gain-0.86/red.mp4'
TRAIN, TEST = hdri.TRAIN, hdri.TEST
NEW_ROUGHNESS = (13.5,33.0)
MAX_GAIN = np.array([.52,.38])
REGULARIZATION = np.array([.0013,.0024])


def verified_atlases(receipt):
    asset = hdri.OUT/f'{hdri.ASSET}_1k.hdr'
    if REF.digest(asset)!=receipt['asset']['file_sha256']:
        raise ValueError('HDRI does not match the original verified luminance inputs')
    bgr = cv2.imread(str(asset),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape!=(512,1024,3) or bgr.dtype!=np.float32:
        raise ValueError('Expected the verified Radiance floating-point atlas')
    capped = np.minimum((bgr[...,::-1]@REF.LUMA).astype(np.float32),receipt['asset']['original_rgb_luminance_clip_p9975'])
    exposure = receipt['asset']['exposure_scale_radiance']
    views = {a:np.log1p(hdri.roughness(capped,a)/exposure).astype(np.float32) for a in (4.5,15.,*NEW_ROUGHNESS)}
    return views[4.5]-views[15.],views[NEW_ROUGHNESS[0]]-views[NEW_ROUGHNESS[1]]


def lobes(atlases,ray,region,yaw):
    narrow = hdri.make_delta(atlases[0],ray,region,yaw)
    radiance = hdri.angular_sample(atlases[1],*ray,yaw)
    # The rougher layer occupies wider angular and image-space scales. A
    # local broad subtraction removes exposure/color wash outside the crest.
    broad = NORMAL.smooth_area(radiance,region,3.5)-NORMAL.smooth_area(radiance,region,15.)
    return narrow,np.clip(broad,-.30,.30)


def solve_bounded(features,target):
    """Solve a two-column box-constrained ridge fit without external dependencies."""
    gram = features.T@features+np.diag(REGULARIZATION*len(target))
    fit = features.T@target
    best = None
    for status in itertools.product(('zero','max','fit'),repeat=2):
        x = np.array([MAX_GAIN[i] if s=='max' else 0. for i,s in enumerate(status)])
        free = np.array([s=='fit' for s in status])
        if np.any(free):
            x[free] = np.linalg.solve(gram[np.ix_(free,free)],fit[free]-(gram@x)[free])
        if np.any(x < -1e-10) or np.any(x > MAX_GAIN+1e-10):
            continue
        cost = float(x@gram@x-2.*fit@x)
        if best is None or cost<best[0]:
            best = (cost,x)
    return best[1].astype(np.float32)


def envelope_width(signal,region,u,v):
    """P15–P85 width of the positive reflection residual across the tracked door."""
    use = (u>.19)&(u<.86)&(v>-.15)&(v<.68)&(region>.20)
    pos = np.maximum(signal[use],0.)*region[use]
    mass = float(pos.sum())
    if mass<.05:
        return None
    value = v[use]
    order = np.argsort(value)
    bounds = np.interp((.15,.50,.85),np.cumsum(pos[order])/mass,value[order])
    return {'p15_to_p85_panel_height_fraction':float(bounds[2]-bounds[0]),
            'median_center_panel_height_fraction':float(bounds[1]),'positive_weight_count':int(np.count_nonzero(pos))}


def focus(path,silver,base,edit,delta,masks,metrics):
    canvas = Image.new('RGB',(1520,681),'#eaf2f4')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((17,10),'单层与双层全景反光 · 同一门板',font=font(32,True),fill='#173745')
    draw.text((17,54),'以同一全景方向为输入，增加一个更宽的反光层。图中亮度差值被放大。',font=font(18),fill='#426174')
    headings = ('银灰母版','当前单层全景反光','试验双层反光','亮度变化（蓝暗 / 红亮）')
    for j,title in enumerate(headings):
        draw.text((17+376*j,87),title,font=font(20,True),fill='#294c60')
    for row,i in enumerate(TEST):
        y,x = np.nonzero(masks[i]>.075)
        box = (max(0,int(x.min())-61),max(0,int(y.min())-70),min(HIGH.W,int(x.max())+72),min(HIGH.H,int(y.max())+52))
        d = np.clip(delta[i]/6,-1,1)
        change = np.stack((.12+.85*np.maximum(d,0),.12+.02*np.abs(d),.12+.85*np.maximum(-d,0)),axis=-1)
        for j,frame in enumerate((NORMAL.native(silver[i]),base[i],edit[i],MATERIAL.rounded(change))):
            roi = Image.fromarray(frame).crop(box)
            k = min(345/roi.width,142/roi.height)
            canvas.paste(roi.resize((round(k*roi.width),round(k*roi.height)),Image.Resampling.LANCZOS),(17+376*j,115+182*row))
        stat = metrics[str(i)]
        m = stat['relative_midband_mse_reduction']
        w = stat['width_error_change_fraction_of_estimated_panel_height']
        footer = f'{i/24:.2f} 秒 · 亮度均方误差 {(-m):+.1%}，反光宽度误差变化 {100*w:+.2f} 个百分点'
        draw.text((17,264+182*row),footer,font=font(17),fill='#38586c')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source,emit):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    receipt_path = hdri.OUT/'receipt.json'
    geometry_path = NORMAL.OUT/'receipt.json'
    source_path = source.parent/'lineage.json'
    old,geometry,source_lineage = (json.loads(p.read_bytes()) for p in (receipt_path,geometry_path,source_path))
    master_sha,source_sha = REF.digest(MATERIAL.MASTER),REF.digest(source)
    field_path = NORMAL.OUT/'masks.npz'
    if not (source_sha==source_lineage['selected_picture_sha256'] and
            master_sha==source_lineage['master_sha256']==old['master_sha256']==geometry['master_sha256'] and
            source_lineage.get('h3_direct_used_as_input') is False and
            old['geometry_receipt_sha256']==REF.digest(geometry_path) and old['heldout_gate_passed'] and
            geometry['pre_encode_mask_sha256']==REF.digest(field_path) and
            geometry['fixed_silver_tracking_sha256']==REF.digest(NORMAL.TRACK) and
            source_lineage['encodes']['normal']['input_sha256']==old['reference_sha256s']['normal']):
        raise ValueError('Expected frozen actual selected native shot and earlier geometry/lighting provenance')
    atlases = verified_atlases(old)
    yaw,single_gain = old['fitted_yaw_degrees'],old['fitted_positive_gain']
    silver,_,_,_,door,_,_,_,_ = MATERIAL.tracking.source_state()
    tracks = json.loads(NORMAL.TRACK.read_bytes())['frame_observations']
    base = HIGH.read(source)
    with np.load(field_path,allow_pickle=False) as arrays:
        normal_maps = arrays['surface_normals']
        matte = arrays['normal'].astype(np.float32)
        white = arrays['white'].astype(np.float32)
    panels,shape_fields,derivatives = {},{},{}
    observations,projected,baseline = {},{},{}
    samples,truth = [],[]
    for i,frame in enumerate(silver):
        u,v,view = NORMAL.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        ray = hdri.ricochet(normal_maps[i],view)
        region = cv2.resize(matte[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        cues = lobes(atlases,ray,region,yaw)
        panels[i],derivatives[i] = region,cues
        if i in (*TRAIN,*TEST):
            analytic = hdri.observable_band(white[i],region)
            observed = hdri.observable_band(frame.astype(np.float32)@REF.LUMA/255.,region)
            f = np.stack([hdri.observable_band(c,region) for c in cues],axis=-1)
            observations[i],projected[i],baseline[i] = observed,f,analytic
            if i in TEST:
                shape_fields[i] = (u,v)
            if i in TRAIN:
                core = np.flatnonzero(region.ravel()>.22)[::5]
                samples.append(f.reshape(-1,2)[core])
                truth.append((observed-analytic).ravel()[core])
    train,target = np.concatenate(samples),np.concatenate(truth)
    gains = solve_bounded(train,target)
    image,masks = base.copy(),np.empty(matte.shape,np.float16)
    metrics,deltas = {},{}
    for i,frame in enumerate(base):
        a,b = derivatives[i]
        # The selected red already has the single-lobe cue. This paired
        # reference supplies only the fitted difference, with identical guards.
        difference = (gains[0]-single_gain)*a+gains[1]*b
        image[i],masks[i] = hdri.target_image(frame,difference,matte[i],1.)
        if np.any(image[i,masks[i]==0]!=frame[masks[i]==0]):
            raise ValueError('Change escaped the established paint support')
        if i in TEST:
            region,analytic = panels[i],baseline[i]
            specular_old = projected[i][...,0]*single_gain
            specular_new = projected[i]@gains
            true = observations[i]-analytic
            core = region>.22
            err_old = float(np.mean((true[core]-specular_old[core])**2))
            err_new = float(np.mean((true[core]-specular_new[core])**2))
            u,v = shape_fields[i]
            widths = [envelope_width(value,region,u,v) for value in (true,specular_old,specular_new)]
            if any(w is None for w in widths):
                raise ValueError('Insufficient panel reflection width support')
            observed,previous,dual = [w['p15_to_p85_panel_height_fraction'] for w in widths]
            shift = (image[i].astype(np.float32)-frame)@REF.LUMA
            deltas[i] = shift
            core_native = masks[i]>.20
            metrics[str(i)] = {'heldout_pixels':int(core.sum()),'single_lobe_mse':err_old,'dual_lobe_mse':err_new,
                'relative_midband_mse_reduction':(err_old-err_new)/err_old,
                'observed_silver_width':widths[0],'single_lobe_width':widths[1],'dual_lobe_width':widths[2],
                'width_error_change_fraction_of_estimated_panel_height':abs(dual-observed)-abs(previous-observed),
                'native_luma_mean_abs_delta':float(np.abs(shift[core_native]).mean()) if np.any(core_native) else 0.,
                'native_pixels_changed':int(np.count_nonzero(np.any(image[i]!=frame,axis=-1)))}
    mses = [s['relative_midband_mse_reduction'] for s in metrics.values()]
    widths = [s['width_error_change_fraction_of_estimated_panel_height'] for s in metrics.values()]
    effects = [s['native_luma_mean_abs_delta'] for s in metrics.values()]
    fit_ok = min(mses)>-.025 and sum(x>.015 for x in mses)>=2 and np.mean(mses)>.035
    width_ok = all(x<.02 for x in widths) and sum(x<-.012 for x in widths)>=2
    effect_ok = min(effects)>.55 and sum(x>.95 for x in effects)>=2
    pic = out/'focus.jpg'
    focus(pic,silver,base,image,deltas,masks,metrics)
    refs,mask_sha = {},None
    if emit and fit_ok and width_ok and effect_ok:
        for name,frames in (('neutral',base),('normal',image)):
            path = out/f'{name}.mp4'
            HIGH.output(path,frames,0,tail=14)
            refs[name] = REF.digest(path)
        matte_path = out/'masks.npz'
        np.savez_compressed(matte_path,normal=masks)
        mask_sha = REF.digest(matte_path)
    receipt = {
        'method':'same real sphere and yaw, two angular roughness lobes with bounded positive fitted gains',
        'master_sha256':master_sha,'native_source_sha256':source_sha,'native_lineage_sha256':REF.digest(source_path),
        'prior_hdr_receipt_sha256':REF.digest(receipt_path),'prior_geometry_receipt_sha256':REF.digest(geometry_path),
        'asset':old['asset'],'h3_direct_used_as_input':False,'frozen_yaw_degrees':yaw,'single_gain':single_gain,
        'dual_gains':gains.tolist(),'angular_roughness_pair_degrees':[[4.5,15.],list(NEW_ROUGHNESS)],
        'train_frames':list(TRAIN),'train_pixels':len(target),'training_single_mse':float(np.mean((target-train[:,0]*single_gain)**2)),
        'training_dual_mse':float(np.mean((target-train@gains)**2)),'heldout_frames':list(TEST),'heldout':metrics,
        'fit_gate_passed':bool(fit_ok),'width_gate_passed':bool(width_ok),'effect_gate_passed':bool(effect_ok),
        'pre_encode_mask_sha256':mask_sha,'reference_sha256s':refs,'focus_sha256':REF.digest(pic),
        'outside_matte_rgb_changed_before_encode':0,'native_resolution':[HIGH.W,HIGH.H],
        'codec':'H.264 qp 0 yuv420p 576x384 24fps 158 frames',
    }
    REF.dump(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('dual_gains','training_single_mse','training_dual_mse','heldout','fit_gate_passed',
                                             'width_gate_passed','effect_gate_passed','reference_sha256s')},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=BASE)
    parser.add_argument('--emit',action='store_true',help='Emit guides only if quantitative and visual checks pass.')
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve(),args.emit)
