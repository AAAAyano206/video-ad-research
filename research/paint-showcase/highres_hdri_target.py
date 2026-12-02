"""Compare a fixed licensed coastal HDRI with the prior analytic lighting guide."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_normal_target as normal

HIGH, MATERIAL, REF = normal.high, normal.material, normal.REF
OUT = HIGH.WORK.parent/'highres-hdri-source'
BASE = HIGH.WORK.parent/'highres-normal/gain-0.86/red.mp4'
ASSET = 'sundowner_overlook'
API = 'https://api.polyhaven.com/files/sundowner_overlook'
PAGE = 'https://polyhaven.com/a/sundowner_overlook'
LICENSE = 'https://polyhaven.com/license'
TEST = (64,104,134)
TRAIN = tuple(i for i in range(2,144,5) if min(abs(i-j) for j in TEST)>6)


def roughness(image,angle_deg):
    """Blur at fixed angular width, wrapping longitude at the seam."""
    sigma = angle_deg*image.shape[1]/360.
    pad = int(np.ceil(4.*sigma))
    padded = np.pad(image,((0,0),(pad,pad)),mode='wrap')
    return cv2.GaussianBlur(padded,(0,0),sigmaX=sigma,sigmaY=sigma)[:,pad:-pad]


def read_atlas(out):
    asset_file = out/f'{ASSET}_1k.hdr'
    meta_file = out/'polyhaven-api.json'
    official = json.loads(meta_file.read_bytes())['hdri']['1k']['hdr']
    raw = asset_file.read_bytes()
    if official['size']!=len(raw) or official['md5']!=hashlib.md5(raw).hexdigest():
        raise ValueError('Radiance bytes do not match the official Poly Haven manifest')
    bgr = cv2.imread(str(asset_file),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape!=(512,1024,3) or bgr.dtype!=np.float32 or not np.all(np.isfinite(bgr)):
        raise ValueError('Expected finite 1K equirectangular floating-point HDR input')
    light = (bgr[...,::-1]@REF.LUMA).astype(np.float32)
    soft_cap = float(np.quantile(light,.9975))
    capped = np.minimum(light,soft_cap)
    shoulder = max(1e-4,float(np.quantile(capped,.68)))
    rough = np.log1p(roughness(capped,4.5)/shoulder).astype(np.float32)
    broad = np.log1p(roughness(capped,15.)/shoulder).astype(np.float32)
    mid = (rough-broad).astype(np.float32)
    meta = {'provider':'Poly Haven','asset_slug':ASSET,'title':'Sundowner Overlook','asset_page':PAGE,
            'license':'CC0-1.0','license_page':LICENSE,'asset_api':API,
            'official_file_url':official['url'],'official_md5':official['md5'],
            'file_sha256':REF.digest(asset_file),'download_manifest_sha256':REF.digest(meta_file),
            'bytes':len(raw),'radiance_shape':list(bgr.shape),'original_rgb_luminance_clip_p9975':soft_cap,
            'roughness_sigma_degrees':[4.5,15.0],'exposure_scale_radiance':shoulder}
    REF.dump(out/'asset-receipt.json',meta)
    return rough,mid,meta


def ricochet(n,view):
    n = n.astype(np.float32)
    n /= np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-7)
    reflected = 2.*np.maximum(n@view,0.)[...,None]*n-view
    az = np.arctan2(reflected[...,0],reflected[...,2])
    el = np.arctan2(reflected[...,1],np.hypot(reflected[...,0],reflected[...,2]))
    return az.astype(np.float32),el.astype(np.float32)


def angular_sample(atlas,az,el,yaw):
    height,width = atlas.shape
    x = ((az+np.deg2rad(yaw)+np.pi)/(2.*np.pi)*width).astype(np.float32)
    y = ((np.pi/2.-el)/np.pi*(height-1)).astype(np.float32)
    return cv2.remap(atlas,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)


def observable_band(image,region):
    return normal.smooth_area(image,region,2.15)-normal.smooth_area(image,region,8.1)


def make_delta(atlas,angles,region,yaw):
    az,el = angles
    angular_detail = angular_sample(atlas,az,el,yaw)
    detail = observable_band(angular_detail,region)
    darker_transition = np.maximum(-angular_detail,0.)*REF.smoothstep(-el,.035,.47)
    dark = observable_band(darker_transition,region)
    return np.clip(detail-.28*dark,-.30,.30)


def fits(angles,regions,reference,analytic,atlas):
    def score(yaw):
        values,targets = [],[]
        for i in TRAIN:
            active = np.flatnonzero(regions[i].ravel()>.22)[::5]
            residual = (reference[i]-analytic[i]).ravel()[active]
            change = make_delta(atlas,angles[i],regions[i],yaw)
            projected = observable_band(change,regions[i]).ravel()[active]
            values.append(projected)
            targets.append(residual)
        features,observed = np.concatenate(values),np.concatenate(targets)
        gain = float(np.clip((features@observed)/(features@features+.0013*len(features)),0.,.52))
        baseline_error = float(np.mean(observed**2))
        adjusted_error = float(np.mean((observed-gain*features)**2))
        return adjusted_error,int(yaw%360),gain,baseline_error,len(observed)
    coarse = [score(yaw) for yaw in range(0,360,15)]
    center = min(coarse)[1]
    refined = [score(yaw) for yaw in range(center-12,center+13,3) if yaw%15]
    return min(coarse+refined),coarse


def target_image(base,delta,allowed,gain):
    rgb = base.astype(np.float32)/255.
    present_luma = rgb@REF.LUMA
    elevated = present_luma-REF.gaussian(present_luma,3.4)
    no_touch = (present_luma>.53)|(elevated>.078)|(present_luma<.039)|(allowed<.0001)
    mask = allowed*REF.smoothstep(present_luma,.043,.10)*(1.-REF.smoothstep(present_luma,.36,.53))
    mask[no_touch] = 0.
    desired = np.clip(present_luma+np.clip(gain*normal.native(delta),-.055,.048)*mask,0.,1.)
    linear = REF.to_linear(rgb)
    ratio = REF.to_linear(desired)/np.maximum(REF.to_linear(present_luma),1e-5)
    adjusted = MATERIAL.rounded(REF.to_rgb(np.clip(linear*np.clip(ratio,.72,1.32)[...,None],0.,1.)))
    adjusted[mask==0] = base[mask==0]
    if np.any(adjusted[no_touch]!=base[no_touch]):
        raise ValueError('HDRI reference changed a guarded RGB location')
    return adjusted,mask


def figure(path,rough,atlas,silver,source,render,change,matte):
    canvas = Image.new('RGB',(1540,833),'#edf4f6')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((17,8),'海边全景光照代理 · 门板反光对照',font=font(34,True),fill='#193441')
    draw.text((17,58),'采用另一处海边的 CC0 全景光照。试验只计算门板亮度起伏与暗部过渡。',font=font(19),fill='#34596d')
    top_images = (np.repeat((np.clip(rough/3.2,0,1))[:, :, None],3,axis=-1),np.repeat(np.clip(.5+atlas*1.30,0,1)[:, :, None],3,axis=-1))
    for i,(title,arr) in enumerate(zip(('源全景的经向亮度','粗糙度带通纹理'),top_images,strict=True)):
        x = 17+i*627
        draw.text((x,93),title,font=font(18,True),fill='#34596d')
        canvas.paste(Image.fromarray(MATERIAL.rounded(arr)).resize((600,132),Image.Resampling.LANCZOS),(x,118))
    for k,name in enumerate(('原银灰母版','同轨道红漆基底','加入全景光照代理','亮度改变量放大')):
        draw.text((17+379*k,274),name,font=font(20,True),fill='#34596d')
    for row,i in enumerate(TEST):
        y,x = np.nonzero(matte[i]>.08)
        box = (max(0,int(x.min())-69),max(0,int(y.min())-70),min(HIGH.W,int(x.max())+75),min(HIGH.H,int(y.max())+58))
        signed = np.clip(change[i]/7,-1,1)
        overlay = np.stack((.12+.85*np.maximum(signed,0),.12+.06*np.abs(signed),.12+.85*np.maximum(-signed,0)),axis=-1)
        samples = (normal.native(silver[i]),source[i],render[i],MATERIAL.rounded(overlay))
        for j,value in enumerate(samples):
            patch = Image.fromarray(value).crop(box)
            size = min(342/patch.width,142/patch.height)
            canvas.paste(patch.resize((round(patch.width*size),round(patch.height*size)),Image.Resampling.LANCZOS),(17+379*j,310+169*row))
        draw.text((17,456+169*row),f'{i/24:.2f} 秒',font=font(16),fill='#34596d')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source,emit):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    source_proof = json.loads((source.parent/'lineage.json').read_bytes())
    original_sha,source_sha = REF.digest(MATERIAL.MASTER),REF.digest(source)
    geom_note = normal.OUT/'receipt.json'
    geometry = json.loads(geom_note.read_bytes())
    geometry_fields = normal.OUT/'masks.npz'
    if not (source_proof['selected_picture_sha256']==source_sha and source_proof['master_sha256']==original_sha
            and source_proof.get('h3_direct_used_as_input') is False and geometry['master_sha256']==original_sha
            and geometry['pre_encode_mask_sha256']==REF.digest(geometry_fields) and geometry['geometry_checks_passed']
            and geometry['fixed_silver_tracking_sha256']==REF.digest(normal.TRACK)
            and source_proof['encodes']['normal']['input_sha256']==geometry['reference_sha256s']['normal']):
        raise ValueError('Expected verified native red baseline from the existing tracked normal experiment')
    rough,atlas,asset = read_atlas(out)
    silver,_,_,_,door,_,_,_,_ = MATERIAL.tracking.source_state()
    tracks = json.loads(normal.TRACK.read_bytes())['frame_observations']
    base = HIGH.read(source)
    with np.load(geometry_fields,allow_pickle=False) as check:
        matte = check['normal'].astype(np.float32)
        normals = check['surface_normals']
        white = check['white'].astype(np.float32)
    angles,regions,reference,analytic = {},{},{},{}
    for i,frame in enumerate(silver):
        _,_,view = normal.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        angles[i] = ricochet(normals[i],view)
        regions[i] = cv2.resize(matte[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        if i in (*TRAIN,*TEST):
            reference[i] = observable_band(frame.astype(np.float32)@REF.LUMA/255.,regions[i])
            analytic[i] = observable_band(white[i],regions[i])
    fit,sweep = fits(angles,regions,reference,analytic,atlas)
    training_error,yaw,gain,training_without,training_pixels = fit
    image,mask = base.copy(),np.empty(matte.shape,np.float16)
    metrics,changes = {},{}
    for i in range(len(image)):
        delta = make_delta(atlas,angles[i],regions[i],yaw)
        image[i],mask[i] = target_image(base[i],delta,matte[i],gain)
        if np.any(image[i,mask[i]==0]!=base[i,mask[i]==0]):
            raise ValueError('A changed pixel escaped the final guide mask')
        if i in TEST:
            core = regions[i]>.22
            observed = reference[i][core]
            prior = analytic[i][core]
            augmented = prior+gain*observable_band(delta,regions[i])[core]
            squared_old = float(np.mean((observed-prior)**2))
            squared_new = float(np.mean((observed-augmented)**2))
            d_native = (image[i].astype(np.float32)-base[i])@REF.LUMA
            active = mask[i]>.20
            changes[i] = d_native
            metrics[str(i)] = {'paint_observation_pixels':int(core.sum()),'baseline_analytic_mse':squared_old,
                'augmented_hdri_mse':squared_new,'relative_mse_reduction':(squared_old-squared_new)/squared_old,
                'positive_gain_residual_texture_pearson':normal.masked_corr(observed-prior,augmented-prior),
                'native_luma_mean_abs_delta_inside_edit':float(np.abs(d_native[active]).mean()) if np.any(active) else 0.,
                'native_pixels_changed':int(np.count_nonzero(np.any(image[i]!=base[i],axis=-1)))}
    reduction = [v['relative_mse_reduction'] for v in metrics.values()]
    effect = [v['native_luma_mean_abs_delta_inside_edit'] for v in metrics.values()]
    test_pass = min(reduction)>-.02 and sum(v>.01 for v in reduction)>=2 and np.mean(reduction)>.05
    effect_pass = min(effect)>.65 and sum(v>=1.0 for v in effect)>=2
    picture = out/'focus.jpg'
    figure(picture,rough,atlas,silver,base,image,changes,matte)
    ids,mask_sha = {},None
    if emit and test_pass and effect_pass:
        for name,rgb in (('neutral',base),('normal',image)):
            path = out/f'{name}.mp4'
            HIGH.output(path,rgb,0,tail=14)
            ids[name] = REF.digest(path)
        path = out/'masks.npz'
        np.savez_compressed(path,normal=mask)
        mask_sha = REF.digest(path)
    stats = {'method':'licensed HDRI directional luminance with same-sphere roughness, plus existing analytic guide',
        'master_sha256':original_sha,'native_source_sha256':source_sha,
        'native_lineage_sha256':REF.digest(source.parent/'lineage.json'),'geometry_receipt_sha256':REF.digest(geom_note),
        'h3_direct_used_as_input':False,'asset':asset,'atlas_is_proxy_for_unmeasured_lighting':True,
        'known_analytic_fit_used_as_comparison':True,'fitted_yaw_degrees':yaw,'fitted_positive_gain':gain,
        'train_frame_indices':list(TRAIN),'train_sample_count':training_pixels,
        'train_analytic_mse':training_without,'train_augmented_mse':training_error,
        'coarse_orientation_sweep':[{'yaw':j,'fit_gain':s,'train_augmented_mse':r} for r,j,s,_,_ in sweep],
        'heldout_frames':list(TEST),'heldout':metrics,'heldout_gate_passed':bool(test_pass),'native_effect_gate_passed':bool(effect_pass),
        'pre_encode_mask_sha256':mask_sha,'reference_sha256s':ids,'focus_sha256':REF.digest(picture),
        'outside_matte_rgb_changed_before_encode':0,'rgb_channel_operation':'One shared linear RGB scale per pixel, bounded',
        'native_resolution':[HIGH.W,HIGH.H],'codec':'H.264 qp 0 yuv420p 576x384 24fps 158 frames'}
    REF.dump(out/'receipt.json',stats)
    print(json.dumps({k:stats[k] for k in ('fitted_yaw_degrees','fitted_positive_gain','train_analytic_mse','train_augmented_mse','heldout',
                                         'heldout_gate_passed','native_effect_gate_passed','reference_sha256s')},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=BASE)
    parser.add_argument('--emit',action='store_true',help='Write guides only after visual review and passing metrics.')
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve(),args.emit)
