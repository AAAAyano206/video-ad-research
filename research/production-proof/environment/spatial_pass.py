"""Test layered museum parallax against a flat reconstruction on the same moving plate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from hashlib import file_digest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'research/replacement-environment-library'))
from prepare_guides import baseline, verified_crest
from river_reflection import semantics
from inventory import FONT
from museum_refinement import original_concrete_edge

WORK = ROOT / '.runtime/production-proof/environment'
MOTHER = ROOT / 'research/mixed-order-pilot/media/master-coast.mp4'
DONOR = ROOT / 'lienyu-h3-localized-edit/results/runs/holdout--vehicle.body_class--modern-museum--seed-9224--T0/video.mp4'
W, H, N = baseline.W, baseline.H, baseline.N
X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
DONOR_W, DONOR_H, DONOR_FRAME = 384, 256, 10
POSE_REF = 71
TIMES = (8, 35, 60, 84, 108, 134)
LUMA = np.array((.2126, .7152, .0722), dtype=np.float32)
LAMP_HEAD = np.array([(356,128),(361,128),(367,126),(371,126),(371,129),(368,130),
                      (362,130),(359,131),(356,131)],np.float32)
LAMP_STALK = np.array([(359.0,130),(361.4,130),(361.6,177),(359.0,177)],np.float32)
FACADE_FEATURE = np.array([112.0,58.8])
CPU_W, CPU_H, PAD = 192,80,158
CROP_Y, CROP_H = 28, 180
THRESHOLDS = {
    'near_minus_facade_displacement_min_px': 22.,
    'negative_near_minus_facade_displacement_max_px': 8.,
    'tracked_landmark_position_rmse_max_px': 3.0,
    'min_valid_observed_near_frames': 80,
    'min_true_car_overlap_frames': 12,
    'max_road_mae_frame_p95': 1.50,
    'max_car_protected_mae_frame_p95': 1.50,
    'min_optic_delta_vs_matched_no_optics_rgb': .65,
    'range_native_luma_contribution_median_in_pixels': [.20, 13.0],
    'min_museum_area_texture_correlation': .93,
}

def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def ff(*args, source=None, env=None):
    p = subprocess.run(list(map(str,args)),input=source,env=env,capture_output=True,timeout=110)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-3200:])
    return p.stdout

def read_frames(path,w=W,h=H,n=N):
    raw=ff('ffmpeg','-v','error','-nostdin','-threads',1,'-i',path,'-map','0:v:0','-an',
           '-pix_fmt','rgb24','-threads',1,'-f','rawvideo','-')
    out=np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
    if len(out)!=n:
        raise ValueError((path,out.shape,n))
    return out

def write_video(path, stack, vae=False):
    n,h,w,_=stack.shape
    args=['-c:v','libx264','-qp',0,'-pix_fmt','yuv420p'] if vae else ['-c:v','libx264rgb','-crf',0]
    ff('ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
       '-r',24,'-i','-','-an',*args,'-threads',1,'-preset','veryfast',path,source=stack.tobytes())

def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3-2*t)

def trim_h3():
    donor_receipt=json.loads(DONOR.with_name('receipt.json').read_text())
    proof=json.loads(DONOR.with_name('replay-verification.json').read_text())
    reg=json.loads((ROOT/'research/replacement-environment-library/evidence/plates.json').read_text())
    pick=next(row for row in reg['sources'] if row['key']=='angular-museum')
    if pick is None:
        raise ValueError(f'Expected original museum archive, keys={list(reg.keys())}')
    expected=pick['source']['source_sha256']
    if sha(DONOR)!=expected or donor_receipt['video_sha256']!=expected or set(proof.values())!={True}:
        raise ValueError('Museum original archive binding changed')
    raw=ff('ffmpeg','-v','error','-nostdin','-threads',1,'-i',DONOR,'-vf',f'select=eq(n\\,{DONOR_FRAME})',
           '-frames:v',1,'-map','0:v:0','-an','-pix_fmt','rgb24','-threads',1,'-f','rawvideo','-')
    return np.frombuffer(raw,np.uint8).reshape(DONOR_H,DONOR_W,3),expected,pick

def rail_motion(original, car, crest):
    grayscale=np.stack([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in original])
    observed=[]
    for t in range(N-1):
        mask=(Y>crest[t][None]+8)&(Y<crest[t][None]+46)&~car[t]&~car[t+1]&(X>=70)
        p=cv2.goodFeaturesToTrack(grayscale[t],120,.014,6,mask=(mask*255).astype(np.uint8))
        if p is None:
            observed.append((0,0,0))
            continue
        q,s,_=cv2.calcOpticalFlowPyrLK(grayscale[t],grayscale[t+1],p,None,winSize=(15,15),maxLevel=2)
        back,g,_=cv2.calcOpticalFlowPyrLK(grayscale[t+1],grayscale[t],q,None,winSize=(15,15),maxLevel=2)
        dx=q[:,0]-p[:,0]
        core=(s[:,0]>0)&(g[:,0]>0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<.6)&(np.linalg.norm(dx,axis=1)<11.)
        dx=dx[core]
        if len(dx)>=3:
            med=np.median(dx,axis=0)
            dx=dx[np.linalg.norm(dx-med,axis=1)<3.0]
        observed.append((len(dx),*np.median(dx,axis=0)) if len(dx)>=3 else (0,0,0))
    rows=np.asarray(observed,dtype=np.float32)
    good=np.flatnonzero(rows[:,0]>=3)
    if len(good)<95:
        raise ValueError(f'Not enough independently observed rail steps ({len(good)})')
    flow=np.interp(np.arange(N-1),good,rows[good,1]).astype(np.float32)
    flow=cv2.GaussianBlur(flow[:,None],(1,0),0,sigmaY=2.0)[:,0]
    trail=np.concatenate(([0.],np.cumsum(flow,dtype=np.float64)))
    return (trail-trail[POSE_REF]).astype(np.float32),rows

def prepare_mother():
    body=baseline.base.adapter()
    original,vehicle,_,cap,_,trace=baseline.master_controls(body)
    if body.digest(MOTHER)!=body.MASTER_SHA256:
        raise ValueError('Expected original coastal mother')
    crest,_=verified_crest(original,vehicle,cap)
    rail, observed=rail_motion(original,vehicle,crest)
    # The measured rail flow mixes translation and camera turn. Separately read
    # the distant-sky optical shift as a yaw proxy. Do not equate this with a calibrated depth.
    sky,_,sky_support=baseline.base.sky_track(original)
    sky=sky-sky[POSE_REF]
    # The near geometry is farther than the observed concrete rail and moves less;
    # the facade is behind the near lamp. Keep each depth explicit and measurable.
    disparity=rail-sky
    peak=max(float(np.max(np.abs(disparity))),1.)
    disparity=np.clip(disparity*(min(1.,105./peak)),-105.,105.)
    facade=sky*.68+disparity*.23
    lamp=sky*.68+disparity*.68
    left,glass,paint,driver,lights=make_optic_regions(body,original,trace)
    return original,left,crest,rail,observed,sky,sky_support,facade,lamp,glass,paint,driver,lights,trace

def make_optic_regions(body, original, trace):
    marks=json.loads(body.MARKS.read_text())
    wheels=json.loads((ROOT/'.runtime/replacement-wheel/geometry/poses.json').read_text())
    if marks['mask_sha256']!=trace or wheels['source_sha256']!=body.MASTER_SHA256:
        raise ValueError('Tracked optics source changed')
    refs=[ref|{'wheels':w} for ref,w in zip(marks['frame_observations'],wheels['frames'],strict=True)]
    with np.load(baseline.base.TRACK,allow_pickle=False) as records:
        car=np.stack([body.resize_mask(m).astype(bool) for m in records['car']])
        people=np.stack([body.resize_mask(m).astype(bool) for m in records['person']])
    parts=body.load_module('spatial_windshield_and_coat',body.PARTS)
    glass,paint,driver,lights=semantics(original,car,body,parts,refs,people)
    return car,glass,paint,driver,lights

def museum_textures(raw):
    # Isolate the genuine donor's lamp geometry at 4x raster resolution. Then
    # reconstruct the few background columns once, behind its original silhouette.
    high=np.zeros((DONOR_H*4,DONOR_W*4),np.uint8)
    cv2.fillPoly(high,[np.rint(4*x).astype(np.int32) for x in (LAMP_HEAD,LAMP_STALK)],255)
    alpha=cv2.resize(high,(DONOR_W,DONOR_H),interpolation=cv2.INTER_AREA)/255.
    field=cv2.dilate((alpha>.025).astype(np.uint8),np.ones((3,3),np.uint8))
    plate=raw.copy()
    for y in np.flatnonzero(np.any(field,axis=1)):
        x=np.flatnonzero(field[y])
        a,b=x[[0,-1]]
        left=np.median(raw[y,a-4:a-1],axis=0)
        right=np.median(raw[y,b+2:b+5],axis=0)
        t=np.linspace(.1,.9,b-a+1)[:,None]
        plate[y,a:b+1]=np.rint(left*(1-t)+right*t).astype(np.uint8)
    return plate,alpha.astype(np.float32)

def compose():
    old,car,crest,rail,observed,sky,sky_support,facade,lamp,glass,paint,driver,lights,track_hash=prepare_mother()
    donor,donor_sha,pick=trim_h3()
    plate,lamp_alpha=museum_textures(donor)
    rgb_gain=np.array([1.018,1.00,.976],np.float32)
    plate=np.rint(np.clip(plate.astype(np.float32)*rgb_gain,0,255)).astype(np.uint8)
    warm_lamp=np.rint(np.clip(donor.astype(np.float32)*rgb_gain,0,255)).astype(np.uint8)
    active=[]
    flat=[]
    uniform=[]
    no_lamp=[]
    landmarks=[]
    landmark_masks=[]
    protected=[]
    optics=[]
    detail=[]
    for t,base in enumerate(old):
        edge,coherent=original_concrete_edge(base.astype(np.float32),car[t],crest[t])
        # Donor lawn reaches the measured concrete cap. Use reliable detail only at
        # detectable cyan-to-concrete boundaries, otherwise trust the tracked cap.
        cap=np.where(coherent>.68, np.minimum(edge+1.1,crest[t]+9.),crest[t]+1.5)
        cap=cv2.GaussianBlur(cap[None].astype(np.float32),(13,1),2.6)[0]
        direct_car=cv2.dilate(car[t].astype(np.uint8),np.ones((3,3),np.uint8))>0
        distance=cv2.distanceTransform((~direct_car).astype(np.uint8),cv2.DIST_L2,3)
        cut=smooth((cap[None]+.6-Y)/2.0)*smooth((distance-.05)/1.2)
        cap_y=165.+.42*(float(np.median(cap))-165.)
        shear=np.clip((cap[-1]-cap[0])/575.,-.11,.13)
        sy=186.+(Y-(cap_y+shear*.56*(X-287.5)))/1.05
        sx=193.+(X-297.-facade[t])/1.95
        warped=cv2.remap(plate,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        component=[]
        for trajectory in (lamp,facade):
            column=301.+trajectory[t]
            # Scene furniture projects from separately modeled closer distance.
            lamp_x=(360.+(X-column)/1.56).astype(np.float32)
            ground=np.interp(column,np.arange(W),cap)+9.
            lamp_y=(177.+(Y-ground)/1.29).astype(np.float32)
            node=cv2.remap(warm_lamp,lamp_x,lamp_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            alpha=cv2.remap(lamp_alpha,lamp_x,lamp_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            changed=np.rint(warped.astype(np.float32)+(node.astype(np.float32)-warped)*alpha[...,None]).clip(0,255).astype(np.uint8)
            framed=np.rint(base.astype(np.float32)+(changed.astype(np.float32)-base)*cut[...,None]).clip(0,255).astype(np.uint8)
            component.append((framed,alpha))
        layered,light_matte=component[0]
        far=component[1][0]
        # Broad reflection energy is sampled from the reprojected surroundings,
        # excluding the concrete wall and asphalt. Do not copy facade detail into glass.
        mirror_x=np.clip(1.02*W-X+31+facade[t]*.32,0,W-1)
        env=cv2.GaussianBlur(warped.astype(np.float32),(0,0),7.1)
        sample_y=np.clip((Y-140.)*.38+99.,68,135)
        seen=cv2.remap(env,mirror_x.astype(np.float32),sample_y.astype(np.float32),cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        orig_blur=cv2.GaussianBlur(base.astype(np.float32),(0,0),6.6)
        former=cv2.remap(orig_blur,mirror_x.astype(np.float32),sample_y.astype(np.float32),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        incident=seen-former
        gray=incident@LUMA
        color=incident-gray[...,None]
        amount=(glass[t]*.27+paint[t]*.11)
        allow=(amount>.014)&car[t]&~(driver[t]|lights[t])
        signal=np.clip(color*.88+np.clip(gray,-34.,34.)[...,None]*.38,-26.,26.)*amount[...,None]
        new=layered.copy()
        new[allow]=np.rint(np.clip(base[allow].astype(np.float32)+signal[allow],0,255)).astype(np.uint8)
        flat_new=far.copy()
        flat_new[allow]=new[allow]
        unlit=np.rint(base.astype(np.float32)+(warped.astype(np.float32)-base)*cut[...,None]).clip(0,255).astype(np.uint8)
        unlit[allow]=new[allow]
        mask=(cut>0.)|allow
        if any(np.any(z[~mask]!=base[~mask]) for z in (new,flat_new,layered)):
            raise ValueError('Unchanged regions must match original before delivery')
        active.append(new)
        flat.append(flat_new)
        uniform.append(layered)
        no_lamp.append(unlit)
        landmark_masks.append(light_matte)
        protected.append(~mask)
        optics.append(allow)
        # Registration readout coordinates are for a real glass/concrete corner
        # and the lateral head of the extracted real donor element.
        far_x=float(297.+facade[t]+(FACADE_FEATURE[0]-193.)*1.95)
        far_y=float(cap_y+shear*.56*(far_x-287.5)+(FACADE_FEATURE[1]-186.)*1.05)
        near_y=float(ground+(127.5-177.)*1.29)
        landmarks.append([far_x,far_y,float(301.+lamp[t]+(367.5-360.)*1.56),near_y,
                          float(301.+facade[t]+(367.5-360.)*1.56)])
        detail.append([round(float(cap[0]),5),round(float(cap[-1]),5)])
    meta={'donor_sha256':donor_sha,'source_sha256':sha(MOTHER),'sized_original_sha256':sha(baseline.base.SIZED),
          'layered_archived_source_not_direct_output':True,'fresh_h3_generation_jobs':0,'source_donor_frame':DONOR_FRAME,
          'doctor':'Donor f10 visibly car-free, reference image from replay verified original H3',
          'optical_track_sha256':track_hash,'original_h3_source_detail':pick['source']['lineage'],
          'sky_flow_observed_count':sum(c>=5 for c in sky_support),
          'rail_pairs_reliably_measured':int((observed[:,0]>=3).sum()),
          'rail_min_step_p95_px':float(np.percentile(np.abs(observed[:,1]),95)),
          'camera_calibration_scope':'Measured source rail and sky optical flow, relative affine depths only; no true scene depths',
          'reference_frame':POSE_REF,'frozen_thresholds':THRESHOLDS,
          'per_frame_landmarks':landmarks,'rail_camera_x':rail.tolist(),'sky_camera_x':sky.tolist(),
          'far_inferred_motion_x':facade.tolist(),'near_inferred_motion_x':lamp.tolist(),
          'lower_edge_trace':detail,'native_recipe_cpu_whf':[CPU_W,CPU_H,PAD],
          'roi_yh':[CROP_Y,CROP_H]}
    masks={'lamp_alpha':np.asarray(landmark_masks,dtype=np.float16),'protected':np.asarray(protected),
           'optics':np.asarray(optics),'car':car,'glass':glass.astype(np.float16),'paint':paint.astype(np.float16)}
    return old, active, flat, uniform, no_lamp, masks,meta

def padded_roi(frames):
    raw=np.stack([cv2.resize(x[CROP_Y:CROP_Y+CROP_H],(CPU_W,CPU_H),interpolation=cv2.INTER_AREA) for x in frames])
    return np.pad(raw,((0,PAD-N),(0,0),(0,0),(0,0)),mode='edge')

def comparison(path, clips, captions, final=False):
    width=1500
    stride=203 if len(clips)==4 else 222
    canvas=Image.new('RGB',(width,85+len(TIMES)*stride),'#122738')
    draw=ImageDraw.Draw(canvas)
    title=ImageFont.truetype(FONT,33)
    small=ImageFont.truetype(FONT,19)
    draw.text((18,8),'建筑、灯柱和银车的视差与遮挡',font=title,fill='#f5faf9')
    draw.text((18,53),'实际 Hypit 成片，同秒回读。' if final else 'RGB 引导阶段，同秒检查，后续保留真实 Hypit 对照。',font=small,fill='#b2d9eb')
    for row,i in enumerate(TIMES):
        for column,(clip,label) in enumerate(zip(clips,captions,strict=True)):
            x,y=20+(width-32)//len(clips)*column, 85+stride*row
            draw.text((x,y),f'{i/24:.2f} 秒　{label}',font=small,fill='white')
            im=Image.fromarray(clip[i])
            im.thumbnail(((width-50)//len(clips),stride-38),Image.Resampling.LANCZOS)
            canvas.paste(im,(x,y+25))
    canvas.save(path,quality=91,subsampling=0)

def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    source,active,flat,uniform,no_lamp,masks,meta=compose()
    comparison(out/'guide.jpg',(source,flat,active),('原 H3 母版','同深度车外引导','分层引导'))
    if np.count_nonzero((masks['lamp_alpha']>.28)&masks['car'])<20:
        print('WARNING near lamp never meets the tracked car; refine geometry before running',flush=True)
    write_video(out/'guide-full.mp4',np.asarray(active))
    write_video(out/'flat-full.mp4',np.asarray(flat))
    write_video(out/'geometry-only-full.mp4',np.asarray(uniform))
    write_video(out/'lamp-off-full.mp4',np.asarray(no_lamp))
    write_video(out/'source-roi.mp4',padded_roi(source),True)
    write_video(out/'target-roi.mp4',padded_roi(active),True)
    np.savez_compressed(out/'matte.npz',**masks)
    meta['staged_hashes']={x.name:sha(x) for x in out.glob('*.mp4')}
    meta['staged_hashes']['matte.npz']=sha(out/'matte.npz')
    write_json(out/'guide.json',meta)
    print({k:meta[k] for k in ('rail_pairs_reliably_measured','sky_flow_observed_count')})
    print('near initial, midpoint, last',[(meta['per_frame_landmarks'][i]) for i in (0,71,143)],flush=True)
    print('raw lamp intersects original car frames',sum(np.any((a>.28)&b) for a,b in zip(masks['lamp_alpha'],masks['car'])),flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','lamp-control'])
    parser.add_argument('--work',type=Path,default=WORK/'v01')
    config=parser.parse_args()
    active_work=config.work.resolve()
    if config.mode=='prepare':
        prepare(active_work)
    else:
        _,_,_,_,no_lamp,_,_=compose()
        target=active_work/'lamp-off-full.mp4'
        write_video(target,np.asarray(no_lamp))
        write_json(active_work/'lamp-control.json',{'target_sha256':sha(target),
                   'same_geometry_and_optics':True,'no_extracted_lamp':True})
