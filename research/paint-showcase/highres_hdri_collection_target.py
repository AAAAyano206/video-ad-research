"""Compare official coastal lighting maps on the same tracked silver and red shots."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_hdri_dual_target as dual
import highres_hdri_refit_target as refit
import highres_hdri_target as hdri

HIGH, MATERIAL, REF, NORMAL = hdri.HIGH, hdri.MATERIAL, hdri.REF, hdri.normal
OUT = HIGH.WORK.parent/'highres-hdri-collection-source'
BASE = HIGH.WORK.parent/'highres-hdri/gain-0.86/red.mp4'
TRAIN, TEST = hdri.TRAIN, hdri.TEST
FIXED = 'sundowner_overlook'
NAMES = {'lake_pier':'Lake Pier','small_harbour_sunset':'Small Harbour Sunset'}


def alternate(out,name):
    asset = out/f'{name}_1k.hdr'
    metadata = out/f'{name}-polyhaven-api.json'
    api = json.loads(metadata.read_bytes())['hdri']['1k']['hdr']
    raw = asset.read_bytes()
    if len(raw)!=api['size'] or hashlib.md5(raw).hexdigest()!=api['md5']:
        raise ValueError('Alternate Radiance file differs from the official manifest')
    bgr = cv2.imread(str(asset),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape!=(512,1024,3) or bgr.dtype!=np.float32 or not np.all(np.isfinite(bgr)):
        raise ValueError('Expected verified floating-point 1K Radiance atlas')
    radiance = (bgr[...,::-1]@REF.LUMA).astype(np.float32)
    cap = float(np.quantile(radiance,.9975))
    capped = np.minimum(radiance,cap)
    exposure = max(1e-4,float(np.quantile(capped,.68)))
    close = np.log1p(hdri.roughness(capped,4.5)/exposure).astype(np.float32)
    rough = np.log1p(hdri.roughness(capped,15.)/exposure).astype(np.float32)
    return close-rough,{
        'provider':'Poly Haven','title':NAMES[name],'asset_slug':name,'asset_page':f'https://polyhaven.com/a/{name}',
        'official_file_url':api['url'],'official_md5':api['md5'],'file_sha256':REF.digest(asset),
        'download_manifest_url':f'https://api.polyhaven.com/files/{name}','download_manifest_sha256':REF.digest(metadata),
        'bytes':len(raw),'license':'CC0-1.0','license_page':hdri.LICENSE,
        'roughness_sigma_degrees':[4.5,15.0],'original_rgb_luminance_clip_p9975':cap,'exposure_scale_radiance':exposure,
    }


def training_response(atlas,yaw,training):
    values = []
    for ray,region,band,points in training:
        cue = refit.propagate(atlas,ray,region,yaw,band)
        values.append(band(cue).ravel()[points])
    return np.concatenate(values)


def fit(atlas,train,observed):
    sweep = {}
    def trial(yaw):
        angle = yaw%360
        if angle not in sweep:
            values = training_response(atlas,angle,train)
            gain = float(np.clip((values@observed)/(values@values+.0013*len(values)),0.,.52))
            error = float(np.mean((observed-values*gain)**2))
            sweep[angle] = (error,angle,gain)
        return sweep[angle]
    initial = min(trial(yaw) for yaw in range(0,360,15))
    refined = [trial(yaw) for yaw in range(initial[1]-12,initial[1]+13,3)]
    return min([initial,*refined]),sorted(sweep.values())[:6]


def response(atlas,fit,ray,region):
    return refit.propagate(atlas,ray,region,fit['yaw_degrees'])*fit['gain']


def focus(path,silver,proofs,candidates,shown_fields):
    names = list(candidates)
    labels = {FIXED:'现有 Sundowner',**NAMES,'convex_blend':'训练集非负混光'}
    cell = 305
    canvas = Image.new('RGB',(cell*(len(names)+1)+24,798),'#eef4f4')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((18,8),'同一门板 · 不同海岸全景光照',font=font(32,True),fill='#173849')
    draw.text((18,54),'全景只用于推算反光亮度。场地、曲面和车漆沿用同一镜头。',font=font(18),fill='#34566b')
    for j,(name,texture) in enumerate(shown_fields.items()):
        x = 18+(j+1)*cell
        draw.text((x,86),labels[name],font=font(17,True),fill='#34566b')
        rgb = np.repeat(np.clip(.5+texture*1.1,0,1)[...,None],3,axis=-1)
        canvas.paste(Image.fromarray(MATERIAL.rounded(rgb)).resize((281,88),Image.Resampling.LANCZOS),(x,111))
    draw.text((18,225),'银灰母版',font=font(20,True),fill='#284b5d')
    for j,name in enumerate(names,1):
        draw.text((18+cell*j,225),labels[name],font=font(20,True),fill='#284b5d')
    for row,i in enumerate(TEST):
        subset,renders,matte = proofs[i]
        yy,xx = np.nonzero(matte>.085)
        box = (max(0,int(xx.min())-69),max(0,int(yy.min())-71),min(HIGH.W,int(xx.max())+77),min(HIGH.H,int(yy.max())+59))
        for j,rgb in enumerate((NORMAL.native(silver[i]),subset,*[renders[n] for n in names if n!=FIXED])):
            photo = Image.fromarray(rgb).crop(box)
            k = min(281/photo.width,134/photo.height)
            canvas.paste(photo.resize((round(k*photo.width),round(k*photo.height)),Image.Resampling.LANCZOS),(18+cell*j,255+169*row))
        draw.text((18,395+169*row),f'{i/24:.2f} 秒',font=font(17),fill='#34566b')
        for j,n in enumerate(names,1):
            if n==FIXED:
                continue
            m = candidates[n]['heldout'][str(i)]
            width = '缺少亮带支撑' if m['width_error_delta'] is None else f'{100*m["width_error_delta"]:+.1f} 点'
            draw.text((18+cell*j,395+169*row),f'拟合误差 {(-m["mse_reduction"]):+.1%} · 宽度误差 {width}',
                      font=font(15),fill='#34566b')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    prior_path = hdri.OUT/'receipt.json'
    geo_path = NORMAL.OUT/'receipt.json'
    source_note = source.parent/'lineage.json'
    prior,geom,lineage = (json.loads(path.read_bytes()) for path in (prior_path,geo_path,source_note))
    master_sha,source_sha = REF.digest(MATERIAL.MASTER),REF.digest(source)
    field_file = NORMAL.OUT/'masks.npz'
    if not (source_sha==lineage['selected_picture_sha256'] and
            master_sha==lineage['master_sha256']==prior['master_sha256']==geom['master_sha256'] and
            lineage.get('h3_direct_used_as_input') is False and prior['geometry_receipt_sha256']==REF.digest(geo_path) and
            geom['pre_encode_mask_sha256']==REF.digest(field_file) and geom['fixed_silver_tracking_sha256']==REF.digest(NORMAL.TRACK) and
            lineage['encodes']['normal']['input_sha256']==prior['reference_sha256s']['normal']):
        raise ValueError('Versions of the selected native red, fixed normals, or frozen master failed verification')
    maps,assets = {},{FIXED:prior['asset']}
    maps[FIXED],_ = dual.verified_atlases(prior)
    for name in NAMES:
        maps[name],assets[name] = alternate(out,name)
    silver,_,_,_,door,_,_,_,_ = MATERIAL.tracking.source_state()
    tracks = json.loads(NORMAL.TRACK.read_bytes())['frame_observations']
    base = HIGH.read(source)
    with np.load(field_file,allow_pickle=False) as f:
        normals = f['surface_normals']
        native_matte = f['normal'].astype(np.float32)
        white = f['white'].astype(np.float32)
    training,observed,inspection = [],[],{}
    for i in sorted((*TRAIN,*TEST)):
        frame = silver[i]
        u,v,view = NORMAL.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        ray = hdri.ricochet(normals[i],view)
        region = cv2.resize(native_matte[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        observed_mid = hdri.observable_band(frame.astype(np.float32)@REF.LUMA/255.,region)
        analytic_mid = hdri.observable_band(white[i],region)
        residue = observed_mid-analytic_mid
        if i in TEST:
            inspection[i] = (u,v,ray,region,residue)
        if i in TRAIN:
            crop = refit.crop_panel(region)
            panel = region[crop]
            points = np.flatnonzero(region.ravel()>.22)[::5]
            yy,xx = np.unravel_index(points,region.shape)
            local_ids = (yy-crop[0].start)*panel.shape[1]+xx-crop[1].start
            training.append((tuple(a[crop] for a in ray),panel,refit.cached_band(panel),local_ids))
            observed.append(residue.ravel()[points])
    target = np.concatenate(observed)
    candidates = {FIXED:{'kind':'single','yaw_degrees':prior['fitted_yaw_degrees'],'gain':prior['fitted_positive_gain'],'heldout':{}}}
    fixed = candidates[FIXED]
    fixed_response = training_response(maps[FIXED],fixed['yaw_degrees'],training)*fixed['gain']
    fixed['training_mse'] = float(np.mean((target-fixed_response)**2))
    if abs(fixed['training_mse']-prior['train_augmented_mse'])>1e-6:
        raise ValueError('Training comparison failed to reproduce original Sundowner reference')
    for name in NAMES:
        (loss,yaw,gain),sweep = fit(maps[name],training,target)
        candidates[name] = {'kind':'single','yaw_degrees':yaw,'gain':gain,'training_mse':loss,'heldout':{},
                            'best_train_orientations':[{'mse':x,'yaw_degrees':a,'gain':g} for x,a,g in sweep]}
    best = min(NAMES,key=lambda name:candidates[name]['training_mse'])
    best_fit = candidates[best]
    alt = training_response(maps[best],best_fit['yaw_degrees'],training)*best_fit['gain']
    diff = alt-fixed_response
    blend_amount = float(np.clip((diff@(target-fixed_response))/(diff@diff+.0003*len(diff)),0.,.65))
    blend_error = float(np.mean((target-fixed_response-blend_amount*diff)**2))
    if blend_amount>.04 and blend_error<fixed['training_mse']*.997:
        candidates['convex_blend'] = {'kind':'convex_blend','alternate':best,'alternate_weight':blend_amount,
                                      'sundowner_weight':1.-blend_amount,'training_mse':blend_error,'heldout':{}}
    proofs = {}
    for i,(u,v,ray,region,truth) in inspection.items():
        reference_field = response(maps[FIXED],fixed,ray,region)
        shown,fields = {},{FIXED:reference_field}
        for name,model in candidates.items():
            if name==FIXED:
                continue
            if model['kind']=='convex_blend':
                fields[name] = fields[FIXED]*model['sundowner_weight']+fields[model['alternate']]*model['alternate_weight']
            else:
                fields[name] = response(maps[name],model,ray,region)
        active = region>.22
        source_width = dual.envelope_width(truth,region,u,v)
        fixed_mse = float(np.mean((truth[active]-hdri.observable_band(reference_field,region)[active])**2))
        fixed_width = dual.envelope_width(hdri.observable_band(reference_field,region),region,u,v)
        if source_width is None or fixed_width is None:
            raise ValueError('Focal geometry lacks enough width support')
        measured = source_width['p15_to_p85_panel_height_fraction']
        previous = fixed_width['p15_to_p85_panel_height_fraction']
        for name,field in fields.items():
            perceived = hdri.observable_band(field,region)
            width = dual.envelope_width(perceived,region,u,v)
            err = float(np.mean((truth[active]-perceived[active])**2))
            recipe,mask = hdri.target_image(base[i],field-reference_field,native_matte[i],1.)
            if np.any(recipe[mask==0]!=base[i,mask==0]):
                raise ValueError('Changed pixels leaked outside the paint guard')
            shown[name] = recipe
            visible = mask>.20
            x = (recipe.astype(np.float32)-base[i])@REF.LUMA
            model = candidates[name]
            width_delta = None if width is None else abs(width['p15_to_p85_panel_height_fraction']-measured)-abs(previous-measured)
            model['heldout'][str(i)] = {
                'silver_panel_pixels':int(active.sum()),'fixed_midband_mse':fixed_mse,'candidate_midband_mse':err,
                'mse_reduction':(fixed_mse-err)/fixed_mse,'silver_width':source_width,'fixed_width':fixed_width,
                'candidate_width':width,'width_error_delta':width_delta,
                'native_mean_abs_luma_delta':float(np.abs(x[visible]).mean()) if np.any(visible) else 0.,
                'native_pixels_changed':int(np.count_nonzero(np.any(recipe!=base[i],axis=-1))),
            }
        proofs[i] = (base[i],shown,native_matte[i])
    eligible = []
    for name,model in candidates.items():
        stats = list(model['heldout'].values())
        dw = [x['width_error_delta'] for x in stats]
        mse = [x['mse_reduction'] for x in stats]
        edits = [x['native_mean_abs_luma_delta'] for x in stats]
        test = name!=FIXED and min(mse)>-.025 and np.mean(mse)>.035 and mse[-1]>-.01
        width = all(x is not None and x<.025 for x in dw) and dw[-1]<-.015 and np.mean(dw)<-.007
        effect = min(edits)>.8 and sum(x>1.2 for x in edits)>=2
        model['mse_gate_passed'] = bool(test)
        model['width_gate_passed'] = bool(width)
        model['appearance_effect_gate_passed'] = bool(effect)
        if test and width and effect:
            eligible.append(name)
    figure = out/'focus.jpg'
    focus(figure,silver,proofs,candidates,maps)
    receipt = {
        'method':'fixed reflection rays, two external licensed HDRI alternatives plus at most one training-selected convex blend',
        'master_sha256':master_sha,'native_source_sha256':source_sha,'native_lineage_sha256':REF.digest(source_note),
        'h3_direct_used_as_input':False,'same_prior_geometry_receipt_sha256':REF.digest(geo_path),
        'same_sundowner_receipt_sha256':REF.digest(prior_path),'atlas_is_proxy_for_unmeasured_lighting':True,
        'assets':assets,'train_frames':list(TRAIN),'train_residual_pixels':len(target),'heldout_frames':list(TEST),
        'train_only_best_alternate':best,'candidate_findings':candidates,'quantitatively_eligible':eligible,
        'pre_encode_mask_sha256':None,'reference_sha256s':{},'outside_matte_rgb_changed_before_encode':0,
        'focus_sha256':REF.digest(figure),
    }
    REF.dump(out/'receipt.json',receipt)
    print(json.dumps({name:{'yaw_degrees':model.get('yaw_degrees'),'gain':model.get('gain'),'training_mse':model['training_mse'],
          'alternate_weight':model.get('alternate_weight'),'heldout_mse_reduction':[m['mse_reduction'] for m in model['heldout'].values()],
          'heldout_width_error_delta':[m['width_error_delta'] for m in model['heldout'].values()],
          'heldout_native_effect':[m['native_mean_abs_luma_delta'] for m in model['heldout'].values()]}
          for name,model in candidates.items()},indent=2))
    print(f'Quantitatively eligible: {eligible}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=BASE)
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve())
