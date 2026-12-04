"""Six seconds of registered light rain on the authenticated wet-road H3 shot."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path.cwd()
WORK=ROOT/'.runtime/production-proof/weather'
RUNS=ROOT/'lienyu-h3-ad-workbench/r2/results/runs'
MASTER=RUNS/'rainy-layby-12109--base/video.mp4'
MATTE=RUNS/'rainy-layby-12109--automatic/masks.npz'
REFERENCE=RUNS/'rainy-layby-12108--base/video.mp4'
SOURCE_SHA='a91fa64e1500b93ee70ef9a8db616878dee29648b66853c678c14642a4446718'
REFERENCE_SHA='275a1ea5419c20f0472c0c3446b96af53f3a1404739d5e342ac5e621f5b5d75d'
MASK_SHA='1ce0ceb8ac90137f780b8e8bc61187576ffbdb544dc1c07ab60faaf44a90b660'
W,H,N,FPS=384,256,144,24
Y,X=np.mgrid[:H,:W].astype(np.float32)
LUMA=np.array([.2126,.7152,.0722],np.float32)
IX=np.array([0,8,18,28,38,48,58,68,78,88,98,108,118,128,138,143],np.float32)
REAR_X=[180,187,193,194,196,199,201,205,214,221,229,234,234,235,236,239]
REAR_Y=[244,244,238,236,235,236,232,226,226,224,222,226,223,219,220,220]
FRONT_X=[354,358,355,344,339,334,333,331,325,325,318,317,316,312,313,311]
FRONT_Y=[205,205,204,204,205,204,204,204,205,205,205,204,204,203,204,203]
CROP_TOP,CROP_H,CPU_W,CPU_H,PAD=143,113,192,64,158
DELAY=26
QUAL_GATES={
   'camera_geometry_outside_rain_p95':1.8,
   'far_particles_cross_the_car_zero':0,
   'frame_median_air_effect_visible_pixels':475,
   'frame_median_air_effect_temporal_iou_max':.69,
   'wetness_luma_change_median_min':1.0,
   'spray_anchor_effect_ratio_min':1.85,
   'spray_offwindow_p95_luma_max':1.1,
   'near_wheel_preservation_mae_p95_max':1.3,
   'vae_extra_road_luma_median_min':.26,
}

spec=importlib.util.spec_from_file_location('shared_media',ROOT/'research/funding-pilot/scene/viaduct.py')
media=importlib.util.module_from_spec(spec)
spec.loader.exec_module(media)
digest,read,write,load,dump,ff=media.digest,media.read,media.write,media.load,media.dump,media.ff


def ramp(lo,hi,z):
    z=np.clip((z-lo)/(hi-lo),0.,1.)
    return z*z*(3.-2.*z)


def blur(img,sigma):
    return cv2.GaussianBlur(img.astype(np.float32),(0,0),sigma)


def circle(cx,cy,dx,dy):
    return np.exp(-.5*((X-cx)/dx)**2-.5*((Y-cy)/dy)**2)


def wheels():
    return np.stack([np.interp(np.arange(N),IX,values) for values in (REAR_X,REAR_Y,FRONT_X,FRONT_Y)],axis=-1)


def load_source():
    source=load(MASTER.with_name('receipt.json'))
    masks=load(MATTE.with_name('receipt.json'))
    reference=load(REFERENCE.with_name('receipt.json'))
    if (source.get('status')!='completed' or source['video_sha256']!=digest(MASTER) or digest(MASTER)!=SOURCE_SHA
            or masks['source_sha256']!=SOURCE_SHA or masks['mask_sha256']!=digest(MATTE) or digest(MATTE)!=MASK_SHA
            or reference.get('status')!='completed' or reference['video_sha256']!=digest(REFERENCE) or digest(REFERENCE)!=REFERENCE_SHA):
        raise ValueError('Frozen H3 reference, source, or foreground matte hash changed')
    with np.load(MATTE,allow_pickle=False) as a:
        vehicle=a['foreground']>.45
    donor=read(REFERENCE)
    donor_levels=np.median(donor[:,203:240,345:378].reshape(-1,3),axis=0).astype(np.float32)
    if not 35.<donor_levels.mean()<220.:
        raise ValueError('Wet-road donor sampling fell in black or clipped sky')
    return read(MASTER),vehicle,wheels(),donor_levels


def road_class(image,car,pose):
    rear_x,rear_y,front_x,front_y=pose
    y_axis=rear_y+(front_y-rear_y)*(X-rear_x)/max(20.,front_x-rear_x)
    safe=1.-ramp(.015,.30,blur(car,2.1))
    floor=ramp(138,170,Y)*safe
    # Review of the independent donor identified only neutral sky reflection as a color anchor.
    # Preserve source car reflection, lane markings, tires, existing joints, and road motion.
    near_wheel=np.maximum(circle(rear_x,rear_y,8.0,5.1),circle(front_x,front_y,6.3,4.2))
    floor*=1.-ramp(.16,.72,near_wheel)
    road_guard=((np.hypot(X-rear_x,Y-rear_y)<5.)|(np.hypot(X-front_x,Y-front_y)<4.))
    floor[road_guard|car]=0.
    return floor,road_guard,y_axis


def wet_reflectance(image,car,pose,donor):
    floor,guard,axle=road_class(image,car,pose)
    src=image.astype(np.float32)
    luma=src@LUMA
    reflect=blur(src,4.0)
    sky=np.median(src[8:44,90:298].reshape(-1,3),axis=0)
    visible=np.clip(.64*reflect+.20*sky+.16*donor,0,255)
    wetness=(.43+.57*ramp(116,242,Y))*(.75+.25*ramp(.06,.70,(X/W)))
    # The existing wet image remains the plate. Lower broad contrast in some road highlights,
    # scatter toward a cooler sky tone and keep fine paint/road marking detail.
    low=blur(luma,3.7)
    vein=np.maximum(0.,(low-luma)/18.)
    response=.115*floor*wetness*(1.-.72*ramp(.16,.70,vein))
    wash=(visible-src)*response[...,None]
    cool=np.array([-0.65,.09,1.13],np.float32)
    wash+=floor[...,None]*wetness[...,None]*cool
    wash[car|guard]=0.
    wet=np.rint(np.clip(src+wash,0.,255.)).astype(np.uint8)
    return wet,floor,guard,axle


def cloud_events(seed, count):
    rng=np.random.default_rng(seed)
    return np.column_stack((rng.uniform(0,W+68,count),rng.uniform(0,H+94,count),
        rng.uniform(.68,1.32,count),rng.uniform(.50,1.0,count),rng.uniform(.0,2*np.pi,count)))


RAIN_DEPTH=[(1017,175,4.7,.67,3.4,75,.56), (2027,125,8.2,1.71,5.8,111,.52),
            (2041,43,12.9,2.60,11.0,143,.82)]
DROP_POP=[cloud_events(seed,n) for seed,n,*_ in RAIN_DEPTH]


def wet_streak_layer(i,car):
    fields=[]
    stamped=[]
    for params,particles in zip(RAIN_DEPTH,DROP_POP,strict=True):
        seed,n,fall,wind,length,power,soft=params
        layer=np.zeros((H,W),np.uint8)
        for x0,y0,f,glint,bearing in particles:
            # Three depth bands move in continuous time. Speed and direction vary with local drag and perspective.
            y=(y0+i*fall*f)%(H+94)-47
            x=(x0-i*wind*f+4.0*np.sin(bearing+i*.053))%(W+68)-34
            length_y=length*f*(.76+.35*glint)
            xrun=length_y*(.09+.24*(wind/3.)+.09*(x/W))
            if -12<x<W+12 and -20<y<H+17:
                cv2.line(layer,(round((x+xrun)*16),round((y-length_y)*16)),(round(x*16),round(y*16)),
                         int(power*(.32+.66*glint)),1,cv2.LINE_AA,4)
        alpha=blur(layer,soft)/255.
        if len(fields)==0:
            alpha[car]=0.
        if len(fields)==1:
            alpha*=1.-.74*ramp(.10,.77,blur(car,1.0))
        fields.append(alpha)
        stamped.append(int(np.count_nonzero(layer)))
    return fields,stamped


def shadow_schedule(t):
    # The two modest wet-road patches are authored within the shot. There is no claim of measured rainfall rate.
    pulses=((1.23,1.76,.23),(3.84,4.32,.28))
    return float(np.maximum.reduce([ramp(a,a+d,t)*(1.-ramp(b,b+d,t)) for a,b,d in pulses]))


def spray_density(i,pose,car,road,late=False):
    # Same timing curve and same finite-lifetime particle sequence in both arms. Delay only wheel/spray timing.
    start=i-DELAY if late else i
    rear_x,rear_y,front_x,front_y=pose
    amount=shadow_schedule(start/FPS)
    sourceage=.18+.79*amount
    if late and start<0:
        sourceage=.18
    # The broad tail is constrained to the visible side of the lower tire line. It fades downstream.
    anchor=(rear_x-9.,rear_y-3.)
    c=np.zeros((H,W),np.float32)
    for step in range(7):
        weight=max(0.,1.-step/7.)
        pad=step/6.
        c+=circle(anchor[0]-pad*41.,anchor[1]-pad*5.4,5.+12.*pad,3.+6.*pad)*weight
    r=(c*.051*sourceage+circle(front_x-7.,front_y-2.,12.,3.9)*.038*sourceage)*road
    shimmer=.88+.12*np.sin(X*.235+Y*.11+i*.79)*np.sin(X*.083-Y*.22+i*.49)
    r*=shimmer.astype(np.float32)
    r*=1.-ramp(.12,.43,blur(car,1.9))
    drops=np.zeros((H,W),np.uint8)
    for back in range(7):
        birth=start-back
        if birth<0:
            continue
        power=shadow_schedule(birth/FPS)
        rng=np.random.default_rng(40000+birth)
        age=(back+.25)/7.
        for wheel, x, y, scale in ((0,rear_x,rear_y,1.),(1,front_x,front_y,.67)):
            for one in range(int((4+power*12)*scale)):
                dx,spread,force,brightness=rng.uniform([1.,-.9,.40,.25],[5.,1.,1.25,1.])
                xp=x-.7-dx*7.8*age*scale+spread*7.*age
                yp=y-1.+spread*(2.+age*8.)-((8.1*age-6.4*age**2)*force)*scale
                if 0<=xp<W and 0<=yp<H:
                    cv2.ellipse(drops,(round(xp*16),round(yp*16)),(round((.32+age)*16),11),0.,0.,360.,
                                int((1-age)*brightness*135*(.45+.55*power)),1,cv2.LINE_AA,4)
    detail=blur(drops,.54)/255.
    masks=(1.-ramp(.1,.55,blur(car,1.15)))*road
    intensity = (r+.28*detail*masks).clip(0,.19)
    return intensity,amount


def surface_impacts(i,road,car,pose):
    mask=np.zeros((H,W),np.uint8)
    _,rear_y,_,_=pose
    for age in range(6):
        rng=np.random.default_rng(62000+max(i-age,0))
        for event in range(18):
            x0,y0,glint=rng.uniform([0.,158.,.18],[W,257.,1.])
            depth=ramp(160,252,y0)
            # The ground points advect under the chase camera as the tire-centred road moves rearward.
            x=x0-2.25*depth*age
            y=y0+.61*depth*age
            if not (2<x<W-2 and 162<y<H-2 and road[int(y),int(x)]>.43 and not car[int(y),int(x)]):
                continue
            val=glint*(1.-age/6.)*(.44+.56*depth)
            rx=(.4+.34*age)*(.65+.40*depth)
            ry=(.28+.07*age)*(.60+.60*depth)
            cv2.ellipse(mask,(round(x*16),round(y*16)),(max(1,round(rx*16)),max(1,round(ry*16))),-7.,0.,335.,
                        round(180.*val),1,cv2.LINE_AA,4)
    return blur(mask,.32)/255.


def optical_frame(wet,car,i,road,guard,pose,late=False,include_spray=True,aerial=None):
    if aerial is None:
        aerial=(*wet_streak_layer(i,car),surface_impacts(i,road,car,pose))
    fields,stamped,splash=aerial
    far,mid,near=fields
    bulk=wet.astype(np.float32)
    intensity,amount=spray_density(i,pose,car,road,late) if include_spray else (np.zeros((H,W),np.float32),0.)
    haze=np.clip((.18+blur(bulk@LUMA,2.)/255.)[...,None]*np.array([128.,139.,150.]),0.,151.)
    # Thin mist has a lower contrast than a bright raindrop. A little local car color remains in the underlying diffuser.
    bulk=bulk*(1.-1.88*intensity[...,None])+np.clip(haze+45.,0.,196.)*1.88*intensity[...,None]
    separate=bulk.copy()
    # Visibility and edge softness depend on depth and source backlight.
    air=np.clip(1.08*far+1.00*mid+1.28*near,0.,.63)
    absolute=bulk@LUMA
    scatter=np.array([166.,177.,187.],np.float32)
    bulk+=air[...,None]*(scatter-bulk)*(.35+.65*(1.-ramp(90,219,absolute)))[...,None]
    bulk+=splash[...,None]*np.array([22.,27.,31.],np.float32)
    bulk[guard]=wet[guard]
    return np.rint(np.clip(bulk,0.,255.)).astype(np.uint8),{'far':far,'air':air,'spray':intensity,'splash':splash,
                  'power':amount,'drawn_source_samples':stamped,'before_air':separate}


def crop(stack):
    return np.stack([cv2.resize(f[CROP_TOP:CROP_TOP+CROP_H],(CPU_W,CPU_H),interpolation=cv2.INTER_AREA) for f in stack])


def padded(stack):
    return np.concatenate((stack,np.repeat(stack[-1:],PAD-len(stack),axis=0)),axis=0)


def guide_data():
    source,car,poses,donor=load_source()
    rows=[wet_reflectance(s,m,p,donor) for s,m,p in zip(source,car,poses,strict=True)]
    wet,roads,guards,axles=[np.stack(part) for part in zip(*rows,strict=True)]
    # CPU VAE target uses a uniform near-road spray response; timing and per-drop detail are assigned after decode.
    native_guide=[]
    for rgb,road,mask,pose in zip(wet,roads,car,poses,strict=True):
        rx,ry,fx,fy=pose
        near=road*(circle(rx-18,ry-3,16.,6.)*.44+circle(fx-11,fy-2,11.,5.)*.17)
        add=np.clip(near[...,None]*(np.array([114.,128.,141.])-rgb)*.28,-6,19)
        native_guide.append(np.rint(np.clip(rgb.astype(np.float32)+add,0.,255.)).astype(np.uint8))
    return source,car,poses,donor,wet,roads,guards,np.stack(native_guide)


def preview(out,data):
    source,car,poses,donor,wet,roads,guards,native=data
    match=[]; failure=[]; aerial=[]
    for i,s in enumerate(wet):
        match.append(optical_frame(s,car[i],i,roads[i],guards[i],poses[i])[0])
        failure.append(optical_frame(s,car[i],i,roads[i],guards[i],poses[max(i-DELAY,0)],late=True)[0])
        aerial.append(optical_frame(s,car[i],i,roads[i],guards[i],poses[i],include_spray=False)[0])
    plate(out/'preview.jpg',(source,np.stack(match),np.stack(failure),np.stack(aerial)),
          ('源片·已有湿路','雨丝与接地飞水','时序错后对照','有雨丝、无新增飞水'),title='雨天行驶 · 交付前预览')
    write(out/'preview-active.mp4',np.stack(match))


def plate(path,films,names,title):
    font=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Regular.ttf',19)
    large=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Bold.ttf',25)
    grid=Image.new('RGB',(len(films)*398+14,4*294+53),'#162536')
    d=ImageDraw.Draw(grid)
    d.text((9,9),title,font=large,fill='#ecf4f4')
    for j,i in enumerate((22,41,77,108)):
        y=52+j*294
        for k,(film,name) in enumerate(zip(films,names,strict=True)):
            x=9+k*398
            d.text((x,y),f'{i/FPS:.2f} 秒  {name}',font=font,fill='#e7edf3')
            grid.paste(Image.fromarray(film[i]),(x,y+27))
    grid.save(path,quality=90)


def setup(work):
    work.mkdir(parents=True,exist_ok=False)
    data=guide_data()
    source,*_,native=data
    write(work/'base-crop.mp4',padded(crop(source)),vae=True)
    write(work/'guide-crop.mp4',padded(crop(native)),vae=True)
    dump(work/'staged.json',{'master_sha256':SOURCE_SHA,'reference_sha256':REFERENCE_SHA,
          'source_mask_sha256':MASK_SHA,'crop_shape':[CPU_W,CPU_H,PAD],
          'source_crop':[0,CROP_TOP,W,CROP_H],'inputs':{s.name:digest(s) for s in (work/'base-crop.mp4',work/'guide-crop.mp4')},
          'scope':'wet road reflectance and broad spray reference; moving particles added as post-decode optics',
          'inventory':'source original H3 plate already visibly wet; donor 12108 used only for reflectance color measurement',
          'delayed_frames':DELAY,'wheels_native_pixels':wheels().tolist(),'qualified_checks':QUAL_GATES})
    preview(work,data)



def verified_job(work, key, input_file, stage):
    path=work/key
    output=path/('code.latent' if stage=='encode' else 'hero.mp4')
    note=load(path/'receipt.json')
    if (note['input_sha256']!=digest(input_file) or note['output_sha256']!=digest(output)
            or note.get('device')!='cpu' or not note['resident_processes_unchanged']
            or note['production_weight_written'] or f'{stage}_seconds' not in note):
        raise ValueError(f'Unverified original H3 ModelArts CPU VAE {key}')
    return output,note


def fit_native(work):
    receipt=load(work/'staged.json')
    for name,fingerprint in receipt['inputs'].items():
        if digest(work/name)!=fingerprint:
            raise ValueError('Weather reference moved after the native inputs were frozen')
    base,_=verified_job(work,'vae-base',work/'base-crop.mp4','encode')
    target,_=verified_job(work,'vae-guide',work/'guide-crop.mp4','encode')
    base,target=media.latent(base),media.latent(target)
    if base.shape!=target.shape or base.shape[1]!=24 or not np.isfinite(base).all() or not np.isfinite(target).all():
        raise ValueError('Native weather latents have unexpected shape or invalid numbers')
    fixed=load(ROOT/'.runtime/fresh100/private-projection.json')
    if fixed.get('model_unchanged') is not True:
        raise ValueError('Private original H3 VAE slice lacked unchanged flag')
    weights=np.asarray(fixed['tensors'][0],np.float64).reshape(24,24)
    std=np.asarray(fixed['tensors'][3],np.float64).reshape(24)
    _,_,time,ht,wd=base.shape
    _,_,_,_,_,road,_,_=guide_data()
    road=crop(padded(road))
    chosen=[min(PAD-1,17*(i//5)+4*(i%5)) for i in range(time)]
    def support(size):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        field=np.stack([cv2.resize(cv2.dilate(road[i],kernel),(wd,ht),interpolation=cv2.INTER_AREA) for i in chosen])
        return ramp(.02,.70,field)[None,None]
    scope,body=support(11),support(1)
    border=np.clip(1.18*scope-1.05*body,0.,.92).reshape(-1,1)
    raw=1.31*(target-base)*scope
    def norm(value):
        return np.moveaxis(value[0],0,-1).reshape(-1,24).astype(np.float64)*std
    rows=norm(raw)
    design=rows*border
    response=rows@weights.T
    desired=-response*border
    temporal=np.repeat(np.arange(time),wd*ht)
    active=border[:,0]>.084
    train=active&(temporal%4!=2)
    held=active&(temporal%4==2)
    if min(train.sum(),held.sum())<6:
        raise ValueError('Too few active independent held-out cells in the new weather crop')
    cov=design[train].T@design[train]
    ridge=np.eye(24)*(.035*np.trace(cov)/24+1e-9)
    fit=np.linalg.solve(cov+ridge,design[train].T@desired[train]).T
    u,s,v=np.linalg.svd(fit,full_matrices=False)
    patch=(u[:,:3]*s[:3])@v[:3]
    patch*=min(1.,.034*np.linalg.norm(weights)/np.linalg.norm(patch))
    activated=design@patch.T
    old=float(np.sqrt(np.mean(desired[held]**2)))
    new=float(np.sqrt(np.mean((desired[held]-activated[held])**2)))
    delta=(design@np.linalg.solve(weights,patch).T)/std
    offset=np.moveaxis(delta.reshape(time,ht,wd,24),-1,0)[None]
    candidate=base+(raw+offset).astype(np.float32)
    outside=np.broadcast_to(scope==0,base.shape)
    error=float(np.max(np.abs(norm(candidate-base)@weights.T-response-activated)))
    if not new<old or np.linalg.matrix_rank(patch)!=3 or not np.array_equal(base[outside],candidate[outside]) or error>1e-5:
        raise ValueError('Rank-three original H3 VAE wet-road effect failed protection or fit')
    media.write_latent(work/'guarded.latent',candidate)
    v={'rank':3,'held_out_cells':int(held.sum()),'training_cells':int(train.sum()),
       'held_out_activation_rmse_before':old,'held_out_activation_rmse_after':new,'outside_cells_changed':0,
       'forward_equivalence_error':error,'archive_weight_slice_sha256':fixed['slice_sha256'],
       'production_weights_written':False,'edited_latent_sha256':digest(work/'guarded.latent'),'latent_shape':list(base.shape)}
    dump(work/'weight.json',v)
    print(json.dumps(v,indent=2),flush=True)


def live_arms(work,verified=True):
    source,car,poses,donor,wet,road,guards,guide=guide_data()
    audited=[]
    local=np.zeros_like(source,dtype=np.float32)
    if verified:
        base,e1=verified_job(work,'vae-base',work/'base-crop.mp4','encode')
        _,e2=verified_job(work,'vae-guide',work/'guide-crop.mp4','encode')
        neutral,e3=verified_job(work,'neutral',base,'decode')
        target,e4=verified_job(work,'edited',work/'guarded.latent','decode')
        if digest(work/'guarded.latent')!=load(work/'weight.json')['edited_latent_sha256']:
            raise ValueError('Decoded weather latent has no isolated rank-three ledger binding')
        audited=[e1,e2,e3,e4]
        native=read(target,CPU_W,CPU_H).astype(np.float32)-read(neutral,CPU_W,CPU_H).astype(np.float32)
        local[:,CROP_TOP:CROP_TOP+CROP_H]=np.stack([cv2.resize(s,(W,CROP_H),interpolation=cv2.INTER_CUBIC) for s in native])
    names=('same_pipeline_original','wetness_only','active_rain','late_spray','no_spray','no_native')
    final={k:[] for k in names}
    masks=[]
    for i,(s,c,pose,r,guard,w) in enumerate(zip(source,car,poses,road,guards,wet,strict=True)):
        # Restore decoded broad wet-road response over the source-calibrated wetness grade.
        # Downsampled VAE content never replaces tire detail, grass, or geometry.
        supported=np.clip(blur(local[i],1.35),-12.,14.)*.87*r[...,None]
        supported[c|guard]=0.
        rx,ry,fx,fy=pose
        near_support=np.maximum(circle(rx-16.,ry-3.,15.,6.),circle(fx-8.,fy-2.,9.,4.))
        near_basis=.63*near_support[...,None]*supported
        wet_signal=w.astype(np.float32)+supported-near_basis
        native_road=np.rint(np.clip(wet_signal,0.,255.)).astype(np.uint8)
        correct_base=np.rint(np.clip(wet_signal+shadow_schedule(i/FPS)*near_basis,0.,255.)).astype(np.uint8)
        late_pose=poses[max(i-DELAY,0)]
        delay_transform=np.array([[1.,0.,late_pose[0]-rx],[0.,1.,late_pose[1]-ry]],np.float32)
        late_basis=cv2.warpAffine(near_basis,delay_transform,(W,H),flags=cv2.INTER_LINEAR)
        late_basis[c|guard]=0.
        late_signal=np.rint(np.clip(wet_signal+shadow_schedule((i-DELAY)/FPS)*late_basis*r[...,None],0.,255.)).astype(np.uint8)
        aerial=(*wet_streak_layer(i,c),surface_impacts(i,r,c,pose))
        active,ctrl=optical_frame(correct_base,c,i,r,guard,pose,aerial=aerial)
        late,late_ctrl=optical_frame(late_signal,c,i,r,guard,late_pose,late=True,aerial=aerial)
        airy,_=optical_frame(native_road,c,i,r,guard,pose,include_spray=False,aerial=aerial)
        novae,_=optical_frame(w,c,i,r,guard,pose,aerial=aerial)
        for k,frame in zip(final,(s,native_road,active,late,airy,novae),strict=True):
            final[k].append(frame)
        masks.append({'air_possible':ctrl['air']>.015,'far_over_vehicle':int(np.count_nonzero(ctrl['far'][c])),
                      'spray_possible':ctrl['spray']>.015,'ground_impact_possible':ctrl['splash']>.03,
                      'road':r.astype(np.float16),'vehicle':c,'guard':guard,'pose':pose,
                      'expected_power':ctrl['power'],'expected_late_power':late_ctrl['power']})
    return {name:np.stack(value) for name,value in final.items()},masks,audited


def deliver(work,arms):
    result=work/'render'
    result.mkdir()
    files=result/'inputs'
    files.mkdir()
    for i,stack in enumerate(arms.values(),1):
        write(files/f'variant-{i:03d}.mp4',stack)
    spec=importlib.util.spec_from_file_location('rain_hypit_profile',ROOT/'research/paint-retake/present.py')
    wrapper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    env,_=wrapper.encoder(result,0)
    project=result/'hypit'
    try:
        log=ff(sys.executable,ROOT/'research/fresh100/delivery.py','--master',MASTER,'--decoded',files,
               '--count',len(arms),'--group-size',len(arms),'--jobs',1,'--media-slots',2,'--output',result/'delivery','--work',project,env=env)
    finally:
        profile=project/'runtime.json'
        if profile.is_file():
            ff(ROOT/'hypit-upstream-main/hypit','runtime','down','--project',project,'--runtime',profile,'--max-wait-ms',2500,'--json',env=env)
    print(log.decode(),flush=True)
    return verified_render(work,tuple(arms))


def verified_render(work,names):
    result=work/'render'
    files=result/'inputs'
    receipt=load(result/'delivery/delivery.json')
    if receipt['status']!='complete' or not receipt['audio']['pcm_identical_to_source'] or receipt['hypit_external_provider_requests']:
        raise ValueError('Hypit did not complete native weather picture and exact audio checks')
    paths={'source_direct_hypit':result/'delivery/master.mp4'}
    for i,(key,entry) in enumerate(zip(names,receipt['variants'],strict=True),1):
        path=result/'delivery'/entry['file']
        if entry['source_sha256']!=digest(files/f'variant-{i:03d}.mp4') or entry['file_sha256']!=digest(path):
            raise ValueError('Hypit weather input or output hash mismatched')
        paths[key]=path
    return paths,receipt


def motion_residual(original,active,masks):
    errors=[]
    source_speed=[]
    stable=[]
    for i in range(0,N-5,5):
        safe_a=~(masks[i]['air_possible']|masks[i]['ground_impact_possible'])
        safe_b=~(masks[i+5]['air_possible']|masks[i+5]['ground_impact_possible'])
        top=Y<112
        free=top&safe_a&safe_b&(masks[i]['road']<.01)&(masks[i+5]['road']<.01)
        pair=[cv2.cvtColor(stack[j],cv2.COLOR_RGB2GRAY) for stack in (original,active) for j in (i,i+5)]
        starts=cv2.goodFeaturesToTrack(pair[0],110,.02,7,mask=free.astype(np.uint8))
        if starts is None:
            continue
        expected,ok_a,_=cv2.calcOpticalFlowPyrLK(pair[0],pair[1],starts,None,winSize=(13,13),maxLevel=2)
        observed,ok_b,_=cv2.calcOpticalFlowPyrLK(pair[2],pair[3],starts,None,winSize=(13,13),maxLevel=2)
        h=ok_a.ravel().astype(bool)&ok_b.ravel().astype(bool)
        delta=(expected-observed).reshape(-1,2)[h]
        if delta.size:
            magnitude=np.linalg.norm(delta,axis=1)
            errors.extend(magnitude.tolist())
            source_speed.extend(np.linalg.norm((expected-starts).reshape(-1,2)[h],axis=1).tolist())
            stable.append(float(np.median(magnitude)))
    if len(errors)<100 or not stable:
        raise ValueError('Insufficient invariant sky or scenery features in the independent motion check')
    return {'features':len(errors),'holdout_motion_error_p95_px':float(np.percentile(errors,95)),
            'per_window_median_motion_error_p95_px':float(np.percentile(stable,95)),
            'source_motion_in_five_frames_median_px':float(np.median(source_speed)),
            'measured_in_unedited_visible_background':True}



def rear_rim_alignment(reference,candidate,masks):
    offsets=[]
    confidence=[]
    for a,b,mask in zip(reference,candidate,masks,strict=True):
        x,y=(int(round(k)) for k in mask['pose'][:2]-np.array([0.,19.]))
        template=cv2.cvtColor(a[y-8:y+9,x-7:x+8],cv2.COLOR_RGB2GRAY)
        search=cv2.cvtColor(b[y-12:y+13,x-11:x+12],cv2.COLOR_RGB2GRAY)
        if np.std(template)<4.:
            continue
        image=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,strength,_,(dx,dy)=cv2.minMaxLoc(image)
        if strength<.50:
            continue
        offsets.append(float(np.hypot(dx-4,dy-4)))
        confidence.append(strength)
    if len(offsets)<120:
        raise ValueError('Insufficient original geometry texture for rear rim motion readback')
    return {'frames':len(offsets),'template_peak_offset_p95_px':float(np.percentile(offsets,95)),
            'same_frame_normalized_texture_corr_median':float(np.median(confidence))}

def checked_media(paths):
    pcm=media.pcm(MASTER)
    if len(pcm)!=288000*4 or any(media.pcm(path)!=pcm for path in paths.values()):
        raise ValueError('Exact audio verification failed with the original H3 PCM')
    return {k:{'file':str(path),'sha256':digest(path),'clock':media.out_clock(path)} for k,path in paths.items()}


def compare_actual(films,masks):
    rows=[]
    previous=None
    a=films['same_pipeline_original']
    active=films['active_rain']
    for i,(base,wet,main,late,no_spray,no_native,mask) in enumerate(zip(a,films['wetness_only'],active,
          films['late_spray'],films['no_spray'],films['no_native'],masks,strict=True)):
        base,wet,main,late,no_spray,no_native=[arr.astype(np.float32) for arr in (base,wet,main,late,no_spray,no_native)]
        expected=(mask['air_possible']|mask['ground_impact_possible'])&~mask['guard']
        residual=((no_spray-wet)@LUMA)
        air=expected&mask['air_possible']&(np.abs(residual)>3.)
        visible_splash=mask['ground_impact_possible']&(residual>3.)
        overlap=np.count_nonzero(air&previous)/max(np.count_nonzero(air|previous),1) if previous is not None else 0.
        previous=air
        contact=mask['guard']
        rx,ry,fx,fy=mask['pose']
        spray_roi=(circle(rx-16,ry-2.,18.,6.)>.32)&(mask['road']>.25)&~contact
        wheel=((circle(rx,ry-19,12.,15.)>.48)|(circle(fx,fy-14,7.,11.)>.48))&mask['vehicle']
        resolved_road=(mask['road']>.61)&(Y>166)&~contact
        spray_roi_visible=int(spray_roi.sum())>15
        if min(int(wheel.sum()),int(resolved_road.sum()))<=15:
            raise ValueError(f'Review region empty or too small in weather frame {i}')
        spray_level=np.clip((main-no_spray)@LUMA,0.,255.)
        late_level=np.clip((late-no_spray)@LUMA,0.,255.)
        outside=~(expected|(mask['road']>.01)|mask['spray_possible'])
        native=np.abs((main-no_native)@LUMA)
        rows.append({'frame':i,'scheduled_power':mask['expected_power'],'delayed_power':mask['expected_late_power'],
                     'visible_rain_pixels':int(air.sum()),'consecutive_air_iou':float(overlap),
                     'impact_pixels':int(visible_splash.sum()),'far_over_car_exact_pixels':mask['far_over_vehicle'],
                     'wet_road_luma_median':float(np.median(np.abs((wet-base)@LUMA)[resolved_road])),
                     'visible_spray_review_pixels':int(spray_roi.sum()),
                     'spray_near_tire_median':float(np.median(spray_level[spray_roi])) if spray_roi_visible else None,
                     'delay_near_tire_median':float(np.median(late_level[spray_roi])) if spray_roi_visible else None,
                     'native_added_road_luma':float(np.median(native[resolved_road])),
                     'near_wheel_rgb_mae':float(np.mean(np.abs(main-base)[wheel|contact])),
                     'outside_registered_regions_rgb_mae':float(np.mean(np.abs(main-base)[outside]))})
    return rows,motion_residual(a,active,masks)


def control_plot(path,rows):
    box=Image.new('RGB',(1192,548),'#172737');d=ImageDraw.Draw(box)
    large=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Bold.ttf',26)
    txt=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Regular.ttf',19)
    d.text((19,11),'实际成片逐帧回读 · 接地飞水的正确时序和错后时序',font=large,fill='#edf5fb')
    d.text((19,52),'同一接地点附近，测有飞水的成片比有雨丝、无飞水对照多出的亮度。',font=txt,fill='#d5e6ef')
    xx0,xx1,yy0,yy1=79,1125,421,107
    maximum=max(max(x['spray_near_tire_median'],x['delay_near_tire_median']) for x in rows if x['spray_near_tire_median'] is not None)
    grid=max(2,round(maximum/5+.49));top=grid*6
    Xc=lambda i: xx0+(xx1-xx0)*i/(N-1)
    Yc=lambda y: yy0-(yy0-yy1)*y/top
    for i,row in enumerate(rows):
        if row['scheduled_power']>=.6:
            d.rectangle((Xc(i),yy1,Xc(i+1),yy0),fill='#253f47')
    for level in range(0,top+1,grid):
        d.line((xx0,Yc(level),xx1,Yc(level)),fill='#526270',width=1)
        d.text((xx0-34,Yc(level)-12),str(level),font=txt,fill='#b9cadd')
    curves=(('spray_near_tire_median','#68d9b0','随轮跟踪'),('delay_near_tire_median','#fec375','错后 26 帧'))
    for j,(k,color,label) in enumerate(curves):
        d.line([(Xc(i),Yc(row[k])) for i,row in enumerate(rows) if row[k] is not None],fill=color,width=4)
        d.line((xx0+j*240,491,xx0+34+j*240,491),fill=color,width=4)
        d.text((xx0+42+j*240,479),label,font=txt,fill='#d5e6ef')
    for sec in range(6):
        d.text((Xc(sec*24)-5,yy0+7),f'{sec}',font=txt,fill='#d5e6ef')
    d.text((xx1-41,yy0+9),'秒',font=txt,fill='#d5e6ef')
    box.save(path,quality=92)


def physics_plate(path,films,masks):
    img=Image.new('RGB',(1230,675),'#152333');d=ImageDraw.Draw(img)
    title=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Bold.ttf',26)
    label=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Regular.ttf',17)
    d.text((12,10),'实际成片回读 · 轮胎飞水范围、保真和错时对照',font=title,fill='#edf6f9')
    d.text((13,51),'同秒局部等比放大。末列橙色标记该成片比无飞水组增加的亮度。',font=label,fill='#cddbe6')
    arms=('active_rain','late_spray','no_spray')
    labels=('正确接地点','错后对照','无新增飞水','成片增亮位置')
    for r,i in enumerate((41,66,105)):
        y=92+r*183
        rx,ry,_,_=masks[i]['pose']
        left,right=int(max(0,rx-71)),min(W,int(rx+63))
        top,bottom=max(0,int(ry-42)),min(H,int(ry+34))
        imgs=[films[name][i,top:bottom,left:right] for name in arms]
        signal=np.clip(((imgs[0].astype(np.float32)-imgs[2])@LUMA)/12.,0.,1.)
        false=imgs[0].astype(np.float32)*.43
        false=(false*(1.-signal[...,None])+np.array([255.,162.,61.])*signal[...,None]).clip(0,255).astype(np.uint8)
        for c,(panel,title_) in enumerate(zip((*imgs,false),labels,strict=True)):
            x=12+c*304
            d.text((x,y),f'{i/FPS:.2f} 秒 · {title_}',font=label,fill='#e1eaf1')
            img.paste(Image.fromarray(panel).resize((285,143),Image.Resampling.BICUBIC),(x,y+30))
    img.save(path,quality=93)


def review(work,verified,rescore=False):
    arms,masks,model=live_arms(work,verified)
    if not verified:
        del arms['no_native']
    paths,hypit=verified_render(work,tuple(arms)) if rescore else deliver(work,arms)
    audio=checked_media(paths)
    del arms
    films={k:read(path) for k,path in paths.items()}
    if not verified:
        films['no_native']=films['active_rain']
    rows,motion=compare_actual(films,masks)
    med=lambda key,frames:float(np.median([rows[i][key] for i in frames]))
    all_frames=list(range(N))
    matching=[i for i,x in enumerate(rows) if x['spray_near_tire_median'] is not None and x['scheduled_power']>=.69 and x['delayed_power']<.22]
    resting=[i for i,x in enumerate(rows) if x['spray_near_tire_median'] is not None and x['scheduled_power']<.22]
    def p95(key,frames):
        return float(np.percentile([rows[i][key] for i in frames],95))
    correct=med('spray_near_tire_median',matching)
    wrong=med('delay_near_tire_median',matching)
    values={'camera_geometry_outside_rain_p95':motion['holdout_motion_error_p95_px'],
            'far_particles_cross_the_car_zero':sum(row['far_over_car_exact_pixels'] for row in rows),
            'frame_median_air_effect_visible_pixels':med('visible_rain_pixels',all_frames),
            'frame_median_air_effect_temporal_iou_max':med('consecutive_air_iou',all_frames[1:]),
            'wetness_luma_change_median_min':med('wet_road_luma_median',all_frames),
            'spray_anchor_effect_ratio_min':correct/max(wrong,.20),
            'spray_offwindow_p95_luma_max':p95('spray_near_tire_median',resting),
            'near_wheel_preservation_mae_p95_max':p95('near_wheel_rgb_mae',all_frames),
            'vae_extra_road_luma_median_min':med('native_added_road_luma',all_frames)}
    maxima=('camera_geometry_outside_rain_p95','far_particles_cross_the_car_zero','frame_median_air_effect_temporal_iou_max',
            'spray_offwindow_p95_luma_max','near_wheel_preservation_mae_p95_max')
    checks={k:(values[k]<=v if k in maxima else values[k]>=v) for k,v in QUAL_GATES.items()}
    plate(work/'same-time.jpg',tuple(films[k] for k in ('source_direct_hypit','active_rain','late_spray','no_spray')),
          ('原 H3 母版·自带湿路','动态降雨与飞水','飞水错后 26 帧','有雨丝、无飞水'),title='原 H3 湿路母版 · 同秒实际 Hypit 成片')
    physics_plate(work/'spray-closeup.jpg',films,masks)
    control_plot(work/'spray-timing.jpg',rows)
    report={'scope':'six seconds on the authenticated original H3 wet-road master, new active optical precipitation','checks':checks,
            'gates':QUAL_GATES,'measurements':values,'frames':rows,'comparison_active_frames':matching,'original_source':load(work/'staged.json'),
            'motion':motion,'rear_rim_geometry':rear_rim_alignment(films['same_pipeline_original'],films['active_rain'],masks),
            'matched_and_late_spray_luma_at_current_tire':[correct,wrong],
            'rain_impact_visible_pixels_per_frame_median':med('impact_pixels',all_frames),
            'reference_road_rgb_median':load_source()[-1].tolist(),'hypit':hypit,'actual_outputs':audio,
            'new_text_to_video_calls':0,'new_cpu_vae_calls':len(model),'model_ops':model,
            'weight_intervention':load(work/'weight.json') if verified else None,
            'raw_authoring':'H3 parent is already wet. Optical particles and timing are procedural, broad wet/spray guide enters native H3 VAE in the verified run. No rain audio added.',
            'measurement_boundaries':'Air readback counts actual difference over 3 8-bit luma levels at registered motion masks; far occlusion is evaluated on procedural pre-Hypit masks and checked visually; no measured rainfall intensity.'}
    dump(work/'review.json',report)
    print(json.dumps({'checks':checks,'metrics':values,'spray_absolute':[correct,wrong],'motion':motion},ensure_ascii=False,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','fit','review'])
    parser.add_argument('--work',type=Path,default=WORK/'v01')
    parser.add_argument('--optical-only',action='store_true')
    parser.add_argument('--rescore',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    work=args.work.resolve()
    if args.stage=='prepare':
        setup(work)
    elif args.stage=='fit':
        fit_native(work)
    else:
        review(work,not args.optical_only,args.rescore)


if __name__=='__main__':
    main()
