"""Fit bounded track-constrained side geometry and full-sphere HDRI yaw on silver only."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import highres_hdri_dual_target as dual
import highres_hdri_target as hdri

HIGH, MATERIAL, REF, NORMAL = hdri.HIGH, hdri.MATERIAL, hdri.REF, hdri.normal
OUT = HIGH.WORK.parent/'highres-hdri-refit-source'
BASE = HIGH.WORK.parent/'highres-hdri/gain-0.86/red.mp4'
TRAIN, TEST = hdri.TRAIN, hdri.TEST
STEP = np.array([.068,.048,.035])
YAW_OFFSETS = (-30,-15,0,15,30)


def crop_panel(region):
    ys,xs = np.nonzero(region>0.)
    if len(xs)==0:
        raise ValueError('Frame has no suitable panel support')
    h,w = region.shape
    margin = 36
    return (slice(max(0,int(ys.min())-margin),min(h,int(ys.max())+margin+1)),
            slice(max(0,int(xs.min())-margin),min(w,int(xs.max())+margin+1)))


def rig(solution,coordinates):
    u,v,view = coordinates
    n,_,_ = NORMAL.reflection(u,v,view,solution)
    return n.astype(np.float16),view


def cached_band(region):
    mass = [REF.gaussian(region,r) for r in (2.15,8.1)]
    def band(value):
        filtered = [np.divide(REF.gaussian(value*region,r),m,out=value.copy(),where=m>.04)
                    for r,m in zip((2.15,8.1),mass,strict=True)]
        return filtered[0]-filtered[1]
    return band


def propagate(atlas,angles,region,yaw,band=None):
    use = hdri.observable_band if band is None else lambda x,r: band(x)
    az,el = angles
    light = hdri.angular_sample(atlas,az,el,yaw)
    middle = use(light,region)
    depth = use(np.maximum(-light,0.)*REF.smoothstep(-el,.035,.47),region)
    return np.clip(middle-.28*depth,-.30,.30)


def optimize(atlas,shape,yaw,training):
    truth = np.concatenate([frame[3] for frame in training])
    score = []
    for triplet in itertools.product((-1,0,1),repeat=3):
        params = tuple((shape+STEP*triplet).tolist())
        rays = [hdri.ricochet(*rig(params,frame[0])) for frame in training]
        for offset in YAW_OFFSETS:
            orientation = int((yaw+offset)%360.)
            features = []
            for ray,(coords,region,active,_,band) in zip(rays,training,strict=True):
                field = propagate(atlas,ray,region,orientation,band)
                features.append(band(field).ravel()[active])
            observed = np.concatenate(features)
            amount = float(np.clip((observed@truth)/(observed@observed+.0013*len(truth)),0.,.52))
            mse = float(np.mean((truth-amount*observed)**2))
            score.append((mse,params,orientation,amount))
    return sorted(score),len(truth)


def evaluate_motion(silver,mats,new,old):
    flow = REF.flow_maps(silver)
    changes,original = [],[]
    geometry_difference = []
    for frame in range(len(silver)):
        active = mats[frame]>.22
        n = new[frame].astype(np.float32)
        p = old[frame].astype(np.float32)
        angle = np.sum(n*p,axis=-1)/(np.maximum(np.linalg.norm(n,axis=-1)*np.linalg.norm(p,axis=-1),1e-7))
        angle = np.rad2deg(np.arccos(np.clip(angle,-1,1)))
        geometry_difference.append(float(np.percentile(angle[active],90)))
        if not frame:
            continue
        x,y,ok = flow[frame,frame-1]
        old_mask = cv2.remap(mats[frame-1],x,y,cv2.INTER_LINEAR)
        active &= ok&(old_mask>.22)
        if active.sum()<20:
            continue
        for maps,pairs in ((new,changes),(old,original)):
            now = maps[frame].astype(np.float32)
            before = cv2.remap(maps[frame-1].astype(np.float32),x,y,cv2.INTER_LINEAR)
            cosine = np.sum(now*before,axis=-1)/np.maximum(np.linalg.norm(now,axis=-1)*np.linalg.norm(before,axis=-1),1e-7)
            angle = np.rad2deg(np.arccos(np.clip(cosine[active],-1,1)))
            pairs.append(float(np.percentile(angle,90)))
    return {'tracked_adjacent_pairs':len(changes),
            'candidate_p95_frame_normal_angle_p90':float(np.percentile(changes,95)) if changes else None,
            'original_p95_frame_normal_angle_p90':float(np.percentile(original,95)) if original else None,
            'p95_frame_shape_departure_angle_p90':float(np.percentile(geometry_difference,95))}


def focus(path,silver,old,proposed,normal_angles,mattes,metrics):
    canvas = Image.new('RGB',(1530,693),'#eaf2f4')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((18,10),'门板曲面与光照方向 · 同镜头对照',font=font(32,True),fill='#173745')
    draw.text((18,56),'依据轮毂、肩线与窗下沿估计曲面。左图为同一银灰母版。',font=font(19),fill='#426174')
    for col,title in enumerate(('银灰母版','现有法线与全景','联合拟合曲面和方向','估计法线变化 · 放大')):
        draw.text((18+376*col,93),title,font=font(20,True),fill='#294c60')
    for row,index in enumerate(TEST):
        y,x = np.nonzero(mattes[index]>.08)
        box = (max(0,int(x.min())-72),max(0,int(y.min())-72),min(HIGH.W,int(x.max())+78),min(HIGH.H,int(y.max())+57))
        d = np.clip(normal_angles[index]/9.,0,1.)*np.minimum(1.,mattes[index]*2.)
        angles = MATERIAL.rounded(np.stack((.13+.73*d,.13+.31*d,.13+.10*d),axis=-1))
        frames = (NORMAL.native(silver[index]),old[index],proposed[index],angles)
        for col,frame in enumerate(frames):
            item = Image.fromarray(frame).crop(box)
            k = min(343/item.width,143/item.height)
            canvas.paste(item.resize((round(k*item.width),round(k*item.height)),Image.Resampling.LANCZOS),
                         (18+376*col,121+184*row))
        stat = metrics[str(index)]
        loss = -stat['relative_midband_mse_reduction']
        width = stat['width_error_delta_fraction_of_projected_panel']
        text = f'{index/24:.2f} 秒 · 局部亮度均方误差 {loss:+.1%}，反光宽度误差变化 {width*100:+.2f} 个百分点'
        draw.text((18,273+184*row),text,font=font(17),fill='#38586c')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source,emit):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    old_path = hdri.OUT/'receipt.json'
    geometry_path = NORMAL.OUT/'receipt.json'
    source_path = source.parent/'lineage.json'
    old,geom,lineage = (json.loads(path.read_bytes()) for path in (old_path,geometry_path,source_path))
    source_sha,master_sha = REF.digest(source),REF.digest(MATERIAL.MASTER)
    fields = NORMAL.OUT/'masks.npz'
    if not (source_sha==lineage['selected_picture_sha256'] and
            master_sha==lineage['master_sha256']==old['master_sha256']==geom['master_sha256'] and
            lineage.get('h3_direct_used_as_input') is False and old['geometry_receipt_sha256']==REF.digest(geometry_path) and
            geom['pre_encode_mask_sha256']==REF.digest(fields) and geom['fixed_silver_tracking_sha256']==REF.digest(NORMAL.TRACK) and
            lineage['encodes']['normal']['input_sha256']==old['reference_sha256s']['normal']):
        raise ValueError('Native red, geometry and directional lighting must share the frozen mother')
    original_shape = np.array(geom['parametric_shape'])
    prior_yaw,prior_gain = old['fitted_yaw_degrees'],old['fitted_positive_gain']
    atlas,_ = dual.verified_atlases(old)
    silver,_,_,_,door,_,_,_,_ = MATERIAL.tracking.source_state()
    tracks = json.loads(NORMAL.TRACK.read_bytes())['frame_observations']
    base = HIGH.read(source)
    with np.load(fields,allow_pickle=False) as arrays:
        normals = arrays['surface_normals']
        mattes = arrays['normal'].astype(np.float32)
        white = arrays['white'].astype(np.float32)
    coordinates,training,mattes_small = {},[],{}
    observed = {}
    for i,frame in enumerate(silver):
        u,v,view = NORMAL.side_coordinates(tracks[i]['track_box'],i,door[i],frame.shape[:2])
        coordinates[i] = u,v,view
        small = cv2.resize(mattes[i],frame.shape[:2][::-1],interpolation=cv2.INTER_AREA)
        mattes_small[i] = small
        if i in (*TRAIN,*TEST):
            observed[i] = hdri.observable_band(frame.astype(np.float32)@REF.LUMA/255.,small)-hdri.observable_band(white[i],small)
        if i in TRAIN:
            crop = crop_panel(small)
            panel = small[crop]
            active = np.flatnonzero(panel.ravel()>.22)
            # Match the original deterministic full-frame sampling phase,
            # including row stride across 23 original training frames.
            full_points = np.flatnonzero(small.ravel()>.22)[::5]
            full_y,full_x = np.unravel_index(full_points,small.shape)
            in_crop = (full_y-crop[0].start)*panel.shape[1]+full_x-crop[1].start
            if not np.all(np.isin(in_crop,active)):
                raise ValueError('A training crop dropped tracked silver samples')
            training.append(((u[crop],v[crop],view),panel,in_crop,observed[i][crop].ravel()[in_crop],cached_band(panel)))
    sweep,sample_count = optimize(atlas,original_shape,prior_yaw,training)
    mse,shape,yaw,gain = sweep[0]
    fixed = next(row for row in sweep if row[1]==tuple(original_shape) and row[2]==prior_yaw)
    train_parity_delta = abs(fixed[0]-old['train_augmented_mse'])
    if train_parity_delta>1.0e-6 or abs(fixed[3]-prior_gain)>1.0e-3:
        raise ValueError('Bounded search did not reproduce the fixed analytic/HDRI baseline')
    new_image = base.copy()
    new_normals = np.empty_like(normals)
    final_mask = np.empty(mattes.shape,np.float16)
    heldout,diagnostic = {},{}
    for i,(frame,coordinates_at) in enumerate(zip(base,coordinates.values(),strict=True)):
        u,v,view = coordinates_at
        current_normal,_ = rig(shape,coordinates_at)
        new_normals[i] = current_normal
        small = mattes_small[i]
        original_field = propagate(atlas,hdri.ricochet(normals[i],view),small,prior_yaw)*prior_gain
        adjusted_field = propagate(atlas,hdri.ricochet(current_normal,view),small,yaw)*gain
        new_image[i],final_mask[i] = hdri.target_image(frame,adjusted_field-original_field,mattes[i],1.)
        if np.any(new_image[i,final_mask[i]==0]!=frame[final_mask[i]==0]):
            raise ValueError('An edit changed protected pixels')
        if i in TEST:
            truth = observed[i]
            single = hdri.observable_band(original_field,small)
            refit = hdri.observable_band(adjusted_field,small)
            active = small>.22
            previous_mse = float(np.mean((truth[active]-single[active])**2))
            refit_mse = float(np.mean((truth[active]-refit[active])**2))
            widths = [dual.envelope_width(q,small,u,v) for q in (truth,single,refit)]
            if any(w is None for w in widths):
                raise ValueError('A focal frame had too little reflection support')
            measured,previous,next_width = [w['p15_to_p85_panel_height_fraction'] for w in widths]
            s = new_image[i].astype(np.float32)-frame
            core_native = final_mask[i]>.20
            n0,n1 = normals[i].astype(np.float32),current_normal.astype(np.float32)
            cosine = np.sum(n0*n1,axis=-1)/(np.maximum(np.linalg.norm(n0,axis=-1)*np.linalg.norm(n1,axis=-1),1e-7))
            diagnostic[i] = NORMAL.native(np.rad2deg(np.arccos(np.clip(cosine,-1,1))))
            heldout[str(i)] = {
                'tracked_silver_pixels':int(active.sum()),'fixed_geometry_midband_mse':previous_mse,
                'refit_geometry_midband_mse':refit_mse,'relative_midband_mse_reduction':(previous_mse-refit_mse)/previous_mse,
                'source_width':widths[0],'fixed_geometry_width':widths[1],'refit_geometry_width':widths[2],
                'width_error_delta_fraction_of_projected_panel':abs(next_width-measured)-abs(previous-measured),
                'native_mean_absolute_luma_delta':float(np.abs(s@REF.LUMA)[core_native].mean()),
                'native_changed_pixels':int(np.count_nonzero(np.any(s!=0,axis=-1))),
            }
    motion = evaluate_motion(silver,mattes_small,new_normals,normals)
    reductions = [q['relative_midband_mse_reduction'] for q in heldout.values()]
    widths = [q['width_error_delta_fraction_of_projected_panel'] for q in heldout.values()]
    effects = [q['native_mean_absolute_luma_delta'] for q in heldout.values()]
    fit_ok = min(reductions)>-.03 and sum(x>.03 for x in reductions)>=2 and np.mean(reductions)>.04
    width_ok = max(widths)<.025 and sum(x<-.012 for x in widths)>=2 and widths[-1]<-.012
    appearance_ok = min(effects)>.70 and sum(x>1.25 for x in effects)>=2
    motion_ok = (motion['tracked_adjacent_pairs']>=128 and motion['candidate_p95_frame_normal_angle_p90']<5.5
                 and motion['p95_frame_shape_departure_angle_p90']<8.)
    picture = out/'focus.jpg'
    focus(picture,silver,base,new_image,diagnostic,final_mask,heldout)
    refs,mask_sha = {},None
    if emit and fit_ok and width_ok and appearance_ok and motion_ok:
        for name,frames in (('neutral',base),('normal',new_image)):
            target = out/f'{name}.mp4'
            HIGH.output(target,frames,0,tail=14)
            refs[name] = REF.digest(target)
        m = out/'masks.npz'
        np.savez_compressed(m,normal=final_mask)
        mask_sha = REF.digest(m)
    receipt = {
        'method':'bounded train-only joint fit of tracked side geometry, HDRI yaw and nonnegative response',
        'master_sha256':master_sha,'native_source_sha256':source_sha,'native_lineage_sha256':REF.digest(source_path),
        'geometry_receipt_sha256':REF.digest(geometry_path),'existing_hdri_receipt_sha256':REF.digest(old_path),
        'h3_direct_used_as_input':False,'asset':old['asset'],'analytic_diffuse_baseline_frozen':True,
        'train_frames':list(TRAIN),'train_samples':sample_count,'trials':len(sweep),'geometry_steps':STEP.tolist(),
        'yaw_offsets':list(YAW_OFFSETS),'fit_reference':{'shape':original_shape.tolist(),'yaw':prior_yaw,'gain':prior_gain,
            'training_mse':fixed[0],'original_run_training_mse_delta':train_parity_delta},
        'joint_fit':{'shape':list(shape),'yaw':yaw,'gain':gain,'training_mse':mse},
        'best_10_training_trials':[{'mse':q[0],'shape':list(q[1]),'yaw':q[2],'gain':q[3]} for q in sweep[:10]],
        'heldout_frames':list(TEST),'heldout':heldout,'motion':motion,'fit_gate_passed':bool(fit_ok),
        'width_gate_passed':bool(width_ok),'native_effect_gate_passed':bool(appearance_ok),'motion_gate_passed':motion_ok,
        'pre_encode_mask_sha256':mask_sha,'reference_sha256s':refs,'focus_sha256':REF.digest(picture),
        'outside_matte_rgb_changed_before_encode':0,'native_resolution':[HIGH.W,HIGH.H],
        'codec':'H.264 qp 0 yuv420p 576x384 24fps 158 frames'
    }
    REF.dump(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('fit_reference','joint_fit','heldout','motion','fit_gate_passed',
                         'width_gate_passed','native_effect_gate_passed','motion_gate_passed','reference_sha256s')},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=BASE)
    parser.add_argument('--emit',action='store_true',help='Emit guides only with fit, width, motion and visual evidence.')
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve(),args.emit)
