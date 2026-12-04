"""Controlled context-aware red-car relighting of an independent H3 viaduct shot."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
WORK = ROOT / '.runtime/funding-pilot/scene'
MASTER = ROOT / 'lienyu-h3-localized-edit/results/runs/holdout--vehicle.body_class--city-viaduct--seed-9227--T0/video.mp4'
MASTER_SHA = '55fe22de7f1032f910061229739caf624885a4c38ee4509c824a34de00179c95'
W, H, N = 384, 256, 144
CPU_W, CPU_H, PAD = 192, 80, 158
CROP_TOP, CROP_H = 78, 152
Y, X = np.mgrid[:H, :W].astype(np.float32)
LUMA = np.array([.2126,.7152,.0722],np.float32)
KEY = [0,12,24,36,48,60,72,84,96,108,120,130,143]
LEFT = [68,65,61,58,51,52,50,48,43,33,19,19,15]
RIGHT = [294,297,311,321,327,344,345,355,360,356,355,357,353]
TOP = [99,96,97,98,94,96,95,93,93,90,89,88,88]
BOTTOM = [199,199,198,209,216,219,217,221,218,219,220,222,225]
SHADOW = [*range(13,37),*range(99,124)]
SUN = [*range(58,77),*range(139,144)]
PHASE = 31


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def ff(*command, source=None, env=None, timeout=180):
    result=subprocess.run([str(a) for a in command],input=source,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,timeout=timeout,env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-4000:])
    return result.stdout


def read(path, width=W, height=H, count=N):
    data=ff('ffmpeg','-nostdin','-v','error','-threads',1,'-i',path,'-an','-frames:v',count,
            '-f','rawvideo','-pix_fmt','rgb24','-threads',1,'-')
    result=np.frombuffer(data,np.uint8).reshape(-1,height,width,3)
    if len(result)!=count:
        raise ValueError(f'Unexpected frame count in {path}')
    return result


def write(path, data, vae=False):
    _,height,width,_=data.shape
    codec=('libx264','-qp',0,'-pix_fmt','yuv420p') if vae else ('libx264rgb','-crf',0)
    ff('ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
       '-r',24,'-i','-','-c:v',*codec,'-threads',1,'-preset','veryfast',path,source=data.tobytes())


def smooth(low,high,x):
    t=np.clip((x-low)/(high-low),0.,1.)
    return t*t*(3.-2.*t)


def blur(pic,sigma):
    return cv2.GaussianBlur(pic.astype(np.float32),(0,0),sigma)


def crop(stack):
    return np.stack([cv2.resize(x[CROP_TOP:CROP_TOP+CROP_H],(CPU_W,CPU_H),interpolation=cv2.INTER_AREA) for x in stack])


def padded(stack):
    return np.concatenate((stack,np.repeat(stack[-1:],PAD-len(stack),axis=0)),axis=0)


def source_and_guide():
    receipt=load(MASTER.with_name('receipt.json'))
    replay=load(MASTER.with_name('replay-verification.json'))
    if receipt['status']!='completed' or receipt['video_sha256']!=digest(MASTER) or receipt['video_sha256']!=MASTER_SHA or set(replay.values())!={True}:
        raise ValueError('Independent original H3 shot changed or has no verified receipt')
    original=read(MASTER)
    # In this shot the far bottom has road in every frame. Statistics exclude the car and are derived from the original.
    road=original[:,232:250,12:372].astype(np.float32)@LUMA
    road_luma=np.percentile(road.reshape(N,-1),73,axis=1)
    stable=np.convolve(np.pad(road_luma,4,mode='edge'),np.array([1,2,3,4,5,4,3,2,1])/25,mode='valid')
    shadow_gate=1.-smooth(37.,102.,stable)
    wrong_gate=np.roll(shadow_gate,PHASE)
    matte=[]
    amount=[]
    for i,pixels in enumerate(original):
        red,green,blue=np.moveaxis(pixels.astype(np.float32),-1,0)
        light=pixels.astype(np.float32)@LUMA
        x0,x1,y0,y1=(np.interp(i,KEY,track) for track in (LEFT,RIGHT,TOP,BOTTOM))
        box=smooth(x0-4,x0+11,X)*(1.-smooth(x1-14,x1+5,X))*smooth(y0+5,y0+17,Y)*(1.-smooth(y1-9,y1+6,Y))
        red_support=smooth(7.,27.,red-np.maximum(green,blue))*smooth(3.,10.,red-green)
        red_support*=1.-smooth(.58,.85,green/np.maximum(red,1.))
        core=np.minimum(red_support,blur(red_support,1.8))*box
        # Grayscale wheel hardware and asphalt never receive the low-intensity fill.
        weight=np.where((red_support>.18)&(core>.03),core,0.)
        matte.append(weight)
        energy=(.5+.5*smooth(5.,22.,light))*(1.-smooth(80.,188.,light))
        amount.append(energy*weight)
    mask=np.stack(matte)
    strength=np.stack(amount)[...,None]
    source=original.astype(np.float32)
    # Lift the baseline material along its original chromatic direction with a small neutral bounce component.
    chroma=(source+10.)/(np.max(source,axis=-1,keepdims=True)+10.)
    response=(29.*chroma+4.)*strength
    apply=lambda gate: np.rint(np.clip(source+response*gate[:,None,None,None],0,255)).astype(np.uint8)
    return original,apply(shadow_gate),apply(wrong_gate),mask,stable,shadow_gate,wrong_gate,apply(np.ones(N))


def setup(work):
    work.mkdir(parents=True,exist_ok=False)
    src,guide,opposite,matte,road,gate,wrong,unit=source_and_guide()
    if not np.array_equal(src[matte==0],guide[matte==0]):
        raise ValueError('Color guide affected protected pixels')
    if np.median(road[SHADOW])>=65 or np.median(road[SUN])<=110 or np.median(gate[SHADOW])<.7 or np.median(gate[SUN])>.15:
        raise ValueError('Freeze requires visibly independent naturally shaded and sunlit road windows')
    write(work/'base-crop.mp4',padded(crop(src)),vae=True)
    write(work/'guide-crop.mp4',padded(crop(unit)),vae=True)
    write(work/'guide-full.mp4',guide)
    write(work/'opposite-full.mp4',opposite)
    dump(work/'frozen.json',{'source_sha256':digest(MASTER),'model_request':load(MASTER.with_name('receipt.json'))['prompt_id'],
         'guide_sha256':digest(work/'guide-full.mp4'),'guide_crop_sha256':digest(work/'guide-crop.mp4'),'guide_crop_role':'constant unit fill for same native response in both timing arms',
         'base_crop_sha256':digest(work/'base-crop.mp4'),'shadow_frames':SHADOW,'sun_frames':SUN,'frame_delay':PHASE,
         'road_luma_8bit':road.tolist(),'adaptive_gain':gate.tolist(),'incorrect_delayed_gain':wrong.tolist(),
         'source_road_median_shadow_sun':[float(np.median(road[SHADOW])),float(np.median(road[SUN]))],
         'source_gate_median_shadow_sun':[float(np.median(gate[SHADOW])),float(np.median(gate[SUN]))],
         'fixed_spatial_crop':[0,CROP_TOP,W,CROP_H],'isolated_vae_size':[CPU_W,CPU_H,PAD],
         'source_frame_clock':[W,H,N,24],'training_frames':KEY,
         'changed_pixels_outside_guide':int(np.count_nonzero(np.any(src!=guide,axis=-1)&(matte==0)))})
    return src,guide,opposite,matte,road,gate,wrong,unit



def checked_job(work, slot, input_file, operation):
    folder=work/slot
    receipt=load(folder/'receipt.json')
    artifact=folder/('code.latent' if operation=='encode' else 'hero.mp4')
    if (receipt['input_sha256']!=digest(input_file) or receipt['output_sha256']!=digest(artifact)
            or f'{operation}_seconds' not in receipt or receipt['device']!='cpu'
            or not receipt['resident_processes_unchanged'] or receipt['production_weight_written']):
        raise ValueError(f'ModelArts CPU receipt did not bind {slot}')
    return artifact,receipt


def latent(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        table=json.loads(f.read(size))['latent_tensor']
        start,stop=table['data_offsets']
        f.seek(8+size+start)
        if table['dtype']!='F32':
            raise ValueError('Unexpected original H3 VAE latent dtype')
        return np.frombuffer(f.read(stop-start),'<f4').reshape(table['shape'])


def write_latent(path,array):
    array=np.ascontiguousarray(array,dtype='<f4')
    table={'latent_format_version_0':{'dtype':'F32','shape':[0],'data_offsets':[0,0]},
           'latent_tensor':{'dtype':'F32','shape':list(array.shape),'data_offsets':[0,array.nbytes]}}
    payload=json.dumps(table,separators=(',',':')).encode()
    payload+=b' '*(-len(payload)%8)
    with path.open('wb') as f:
        f.write(struct.pack('<Q',len(payload)))
        f.write(payload)
        f.write(array.tobytes())


def weight_fit(work):
    frozen=load(work/'frozen.json')
    base_input,guide_input=(work/name for name in ('base-crop.mp4','guide-crop.mp4'))
    if [digest(x) for x in (base_input,guide_input)]!=[frozen['base_crop_sha256'],frozen['guide_crop_sha256']]:
        raise ValueError('Frozen VAE inputs changed')
    base,base_note=checked_job(work,'vae-base',base_input,'encode')
    target,target_note=checked_job(work,'vae-guide',guide_input,'encode')
    base,target=latent(base),latent(target)
    if base.shape!=target.shape or base.shape[1]!=24 or not np.isfinite(base).all() or not np.isfinite(target).all():
        raise ValueError('Original H3 VAE code returned an unexpected tensor')
    private=load(ROOT/'.runtime/fresh100/private-projection.json')
    if private.get('model_unchanged') is not True:
        raise ValueError('Cached original H3 weight slice lacks unchanged-model receipt')
    weight=np.asarray(private['tensors'][0],np.float64).reshape(24,24)
    std=np.asarray(private['tensors'][3],np.float64).reshape(24)
    _,_,times,h,w=base.shape
    _,_,_,matte,*_=source_and_guide()
    prepared=crop(padded(matte))
    index=[min(PAD-1,17*(i//5)+4*(i%5)) for i in range(times)]
    def support(size):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        field=np.stack([cv2.resize(cv2.dilate(prepared[i],kernel),(w,h),interpolation=cv2.INTER_AREA) for i in index])
        return smooth(.018,.56,field)[None,None]
    scope,core=support(15),support(3)
    gate=np.clip(1.19*scope-1.03*core,0.,.93).reshape(-1,1)
    delta=1.27*scope*(target-base)
    flatten=lambda v: np.moveaxis(v[0],0,-1).reshape(-1,24).astype(np.float64)*std
    rows=flatten(delta)
    design=rows*gate
    observable=rows@weight.T
    desired=-observable*gate
    time_slot=np.repeat(np.arange(times),h*w)
    active=gate[:,0]>.08
    held=active&(time_slot%4==2)
    train=active&~held
    if min(held.sum(),train.sum())<6:
        raise ValueError('Insufficient separately held out active cells for the original weight guard')
    gram=design[train].T@design[train]
    ridge=np.eye(24)*(.035*np.trace(gram)/24+1.e-9)
    fit=np.linalg.solve(gram+ridge,design[train].T@desired[train]).T
    left,values,right=np.linalg.svd(fit,full_matrices=False)
    response=(left[:,:3]*values[:3])@right[:3]
    response*=min(1.,.034*np.linalg.norm(weight)/np.linalg.norm(response))
    activation=design@response.T
    before=float(np.sqrt(np.mean(desired[held]**2)))
    after=float(np.sqrt(np.mean((desired[held]-activation[held])**2)))
    compensation=(design@np.linalg.solve(weight,response).T)/std
    offset=np.moveaxis(compensation.reshape(times,h,w,24),-1,0)[None]
    final=base+(delta+offset).astype(np.float32)
    error=float(np.max(np.abs(flatten(final-base)@weight.T-observable-activation)))
    outside=np.broadcast_to(scope==0,base.shape)
    if not after<before or np.linalg.matrix_rank(response)!=3 or error>1.e-5 or not np.array_equal(final[outside],base[outside]):
        raise ValueError('Rank-three intervention failed holdout, preservation, or equivalence')
    file=work/'guarded.latent'
    write_latent(file,final)
    dump(work/'weight.json',{'rank':3,'latent_shape':list(base.shape),'weights_sha256':private['slice_sha256'],
         'projection':'original H3 VAE post_quant_conv, activation-equivalent offline rank-3 guard',
         'held_out_cells':int(held.sum()),'train_cells':int(train.sum()),'held_out_before':before,'held_out_after':after,
         'equivalence_absolute_error':error,'writes_production_weights':False,
         'cells_outside_support_changed':0,'edited_sha256':digest(file)})
    print((work/'weight.json').read_text(),flush=True)


def make_candidate(work):
    frozen=load(work/'frozen.json')
    base,base_note=checked_job(work,'vae-base',work/'base-crop.mp4','encode')
    _,guide_note=checked_job(work,'vae-guide',work/'guide-crop.mp4','encode')
    neutral,neutral_note=checked_job(work,'neutral',base,'decode')
    edited,edit_note=checked_job(work,'edited',work/'guarded.latent','decode')
    intervention=load(work/'weight.json')
    if digest(work/'guarded.latent')!=intervention['edited_sha256']:
        raise ValueError('Original H3 isolated intervention was not supplied to the verified decode')
    src,guide,opposite,matte,road,gate,wrong,unit=source_and_guide()
    if digest(work/'guide-full.mp4')!=frozen['guide_sha256']:
        raise ValueError('Frozen timing guide changed')
    residual=read(edited,CPU_W,CPU_H).astype(np.float32)-read(neutral,CPU_W,CPU_H).astype(np.float32)
    scaled=np.stack([cv2.resize(p,(W,CROP_H),interpolation=cv2.INTER_CUBIC) for p in residual])
    native=np.zeros_like(src,dtype=np.float32)
    native[:,CROP_TOP:CROP_TOP+CROP_H]=scaled
    source=src.astype(np.float32)
    guide_delta=unit.astype(np.float32)-source
    native_luma=native@LUMA
    # Both timing arms use exactly this decoded VAE response. Taper where the validated paint matte ends,
    # and align the response to the source red hue instead of taking camera-crop decoder colors at face value.
    material=guide_delta/np.maximum((guide_delta@LUMA)[...,None],1.)
    positive=np.clip(native_luma,0.,26.)[...,None]
    veiled=material*positive*smooth(.18,.62,matte)[...,None]
    joint=.57*guide_delta+.85*veiled
    matched=np.rint(np.clip(source+joint*gate[:,None,None,None],0,255)).astype(np.uint8)
    delayed=np.rint(np.clip(source+joint*wrong[:,None,None,None],0,255)).astype(np.uint8)
    pixel_only=np.rint(np.clip(source+.57*guide_delta*gate[:,None,None,None],0,255)).astype(np.uint8)
    if any(not np.array_equal(p[matte==0],src[matte==0]) for p in (matched,delayed,pixel_only)):
        raise ValueError('Protected vehicle/background pixels changed before Hypit')
    records=[base_note,guide_note,neutral_note,edit_note]
    return src,(matched,delayed,pixel_only),matte,road,gate,wrong,records


def deliver(work, group):
    render=work/'render-lossless-input'
    render.mkdir()
    inputs=render/'inputs'
    inputs.mkdir()
    for i,frames in enumerate(group,1):
        write(inputs/f'variant-{i:03d}.mp4',frames)
    spec=importlib.util.spec_from_file_location('viaduct_profile',ROOT/'research/paint-retake/present.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env,_=module.encoder(render,0)
    project=render/'hypit'
    try:
        log=ff(sys.executable,ROOT/'research/fresh100/delivery.py','--master',MASTER,'--decoded',inputs,
               '--count',len(group),'--group-size',len(group),'--jobs',1,'--output',render/'delivery','--work',project,env=env)
    finally:
        profile=project/'runtime.json'
        if profile.is_file():
            ff(ROOT/'hypit-upstream-main/hypit','runtime','down','--project',project,'--runtime',profile,'--max-wait-ms',2500,'--json',env=env)
    print(log.decode(),flush=True)
    note=load(render/'delivery/delivery.json')
    if note['status']!='complete' or note['hypit_external_provider_requests'] or not note['audio']['pcm_identical_to_source']:
        raise ValueError('Actual Hypit execution or original audio check failed')
    rendered=[]
    for i,row in enumerate(note['variants'],1):
        path=render/'delivery'/row['file']
        if row['file_sha256']!=digest(path) or row['source_sha256']!=digest(inputs/f'variant-{i:03d}.mp4'):
            raise ValueError('Invalid original to actual Hypit binding')
        rendered.append(path)
    return rendered,note


GATES={
    'shadow_fill_median_min':5.5,
    'preserved_direct_sun_abs_luma_median_max':1.25,
    'delayed_lift_in_direct_sun_median_min':4.,
    'source_road_sun_vs_shadow_median_gap_min':75.,
    'native_contribution_shadow_luma_median_min':.75,
    'protected_scene_rgb_mae_p95_max':1.80,
    'tracked_protected_motion_p95_error_px_max':1.4,
    'retained_highpass_paint_median_min':.88,
    'paint_hue_drift_median_deg_max':9.,
}


def tracked_motion(reference, variant):
    masks=[]
    for i in range(N):
        lo,hi,top,bottom=(np.interp(i,KEY,track) for track in (LEFT,RIGHT,TOP,BOTTOM))
        masks.append(((X<lo-9)|(X>hi+9)|(Y<top-10)|(Y>bottom+7)).astype(np.uint8))
    ref_gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in reference]
    variant_gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in variant]
    def flow(a,b,p):
        result,found,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(17,17),maxLevel=2)
        return result.reshape(-1,2),found.ravel().astype(bool)
    moves,errors=[],[]
    for i in range(0,N-5,5):
        p=cv2.goodFeaturesToTrack(ref_gray[i],150,.035,7,mask=masks[i])
        if p is None:
            continue
        raw,good=flow(ref_gray[i],ref_gray[i+5],p)
        actual,hit=flow(variant_gray[i],variant_gray[i+5],p)
        select=good&hit
        moves.extend(np.linalg.norm(raw[select]-p.reshape(-1,2)[select],axis=1).tolist())
        errors.extend(np.linalg.norm(raw[select]-actual[select],axis=1).tolist())
    return {'features':len(errors),'source_motion_px_per_five_frames_median':float(np.median(moves)),
            'output_motion_agreement_error_px_p95':float(np.percentile(errors,95))}


def out_clock(path):
    data=ff('ffprobe','-v','error','-select_streams','v:0','-show_entries',
            'stream=width,height,nb_frames,duration,avg_frame_rate,start_time','-of','json',path)
    item=json.loads(data)['streams'][0]
    if (item['width'],item['height'],item['nb_frames'],item['duration'],item['avg_frame_rate'],item['start_time'])!=(W,H,'144','6.000000','24/1','0.000000'):
        raise ValueError(f'Unexpected final picture clock: {item}')
    return item


def pcm(path):
    return ff('ffmpeg','-nostdin','-v','error','-i',path,'-map','0:a:0','-ar',48000,'-ac',2,'-c:a','pcm_s16le','-f','s16le','-')


def evidence_image(work, original, normal, delayed, rgb_only, rows):
    names=('原 H3 母版','按环境补光','循环错后 31 帧','关闭原 H3 差分')
    font=ImageFont.truetype(str(ROOT/'research/report-fonts/NotoSansSC-Regular.ttf'),19)
    big=ImageFont.truetype(str(ROOT/'research/report-fonts/NotoSansSC-Bold.ttf'),24)
    plate=Image.new('RGB',(1572,1195),'#152433')
    ui=ImageDraw.Draw(plate)
    ui.text((10,8),'独立城市高架机位 · 原 H3 母版实际 Hypit 光照对照',font=big,fill='#f4f4f9')
    for j,i in enumerate((24,65,107,142)):
        y=44+j*284
        for k,(label,frames) in enumerate(zip(names,(original,normal,delayed,rgb_only),strict=True)):
            x=10+k*390
            ui.text((x,y),f'{i/24:.2f} 秒  {label}',font=font,fill='#e6edf7')
            plate.paste(Image.fromarray(frames[i]),(x,y+25))
    plate.save(work/'same-time.jpg',quality=90)
    chart=Image.new('RGB',(1120,550),'#152433')
    ui=ImageDraw.Draw(chart)
    ui.text((24,14),'环境光对准 · 实际成片车漆补光随时间的变化',font=big,fill='#f4f4f9')
    ui.text((24,50),'阴影窗口为淡蓝背景，日晒窗口为米黄背景。纵轴为 8 位数字级。',font=font,fill='#dbe5ef')
    x0,x1,y0,y1=80,1065,350,118
    def point(i,val,top=24.):
        return (x0+(x1-x0)*i/(N-1),y0-(y0-y1)*val/top)
    for frames,fill in ((SHADOW,'#223b51'),(SUN,'#4b432b')):
        for i in frames:
            x,_=point(i,0)
            ui.rectangle((x,y1,x+(x1-x0)/(N-1),y0),fill=fill)
    for k in (0,4,8,12,16,20,24):
        _,y=point(0,k)
        ui.line((x0,y,x1,y),fill='#526172',width=1)
        ui.text((x0-36,y-11),str(k),font=font,fill='#c0cddb')
    for second in range(6):
        x,_=point(second*24,0)
        ui.text((x-4,y0+9),str(second),font=font,fill='#c0cddb')
    ui.text((x1-53,y0+9),'秒',font=font,fill='#c0cddb')
    curves=(('matched_lift','#72e2ae','按环境补光'),('delayed_lift','#ffc36a','循环错后 31 帧'),('pixel_only_lift','#b2b8ff','关闭原 H3 差分'))
    for offset,(k,tint,label) in enumerate(curves):
        line=[point(i,max(0,min(24,row[k]))) for i,row in enumerate(rows)]
        ui.line(line,fill=tint,width=3)
        ui.line((80+offset*310,417,114+offset*310,417),fill=tint,width=4)
        ui.text((125+offset*310,404),label,font=font,fill='#dbe5ef')
    ui.text((80,460),'三条曲线都由同配置 Hypit 成片与 Hypit 原片对照逐帧计算。',font=font,fill='#dbe5ef')
    chart.save(work/'timing.jpg',quality=92)


def review(work):
    src,arms,matte,road,gate,wrong,model_ops=make_candidate(work)
    files,delivery=deliver(work,(src,*arms))
    actual_direct=work/'render-lossless-input/delivery/master.mp4'
    actual_base,*files=files
    input_pcm=pcm(MASTER)
    if len(input_pcm)!=288000*4 or any(pcm(f)!=input_pcm for f in (actual_direct,actual_base,*files)):
        raise ValueError('Decoded PCM comparison to independent original H3 shot failed')
    clocks=[out_clock(f) for f in (actual_direct,actual_base,*files)]
    original=read(actual_base)
    normal,delayed,pixel_only=[read(x) for x in files]
    frames=[]
    for i,(o,a,b,c) in enumerate(zip(original,normal,delayed,pixel_only,strict=True)):
        source,match,lag,no_native=(x.astype(np.float32) for x in (o,a,b,c))
        support=matte[i]>.6
        material=matte[i]>.23
        outside=~cv2.dilate(material.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        luma_a,luma_o=(x@LUMA for x in (match,source))
        hp_a=luma_a-blur(luma_a,2.1)
        hp_o=luma_o-blur(luma_o,2.1)
        hue_a=cv2.cvtColor(a,cv2.COLOR_RGB2HSV)[...,0].astype(np.float32)
        hue_o=cv2.cvtColor(o,cv2.COLOR_RGB2HSV)[...,0].astype(np.float32)
        degrees=2.*np.minimum(np.abs(hue_a-hue_o),180.-np.abs(hue_a-hue_o))
        frames.append({'frame':i,'source_road_luma':float(road[i]),'expected_fill_strength':float(gate[i]),
            'delayed_fill_strength':float(wrong[i]),'paint_core_pixels':int(support.sum()),
            'matched_lift':float(np.median(((match-source)@LUMA)[support])),
            'matched_abs_lift':float(np.median(np.abs((match-source)@LUMA)[support])),
            'delayed_lift':float(np.median(((lag-source)@LUMA)[support])),
            'pixel_only_lift':float(np.median(((no_native-source)@LUMA)[support])),
            'actual_original_h3_component_lift':float(np.median(((match-no_native)@LUMA)[support])),
            'protected_scene_mae':float(np.mean(np.abs(match-source)[outside])),
            'paint_highpass_corr':float(np.corrcoef(hp_a[support],hp_o[support])[0,1]),
            'paint_hue_difference_deg':float(np.median(degrees[support]))})
    median=lambda key,ids: float(np.median([frames[i][key] for i in ids]))
    motion=tracked_motion(original,normal)
    direct_motion=tracked_motion(read(actual_direct),normal)
    normalization_motion=tracked_motion(read(actual_direct),original)
    values={'shadow_fill_median':median('matched_lift',SHADOW),
            'preserved_direct_sun_abs_luma_median':median('matched_abs_lift',SUN),
            'delayed_lift_in_direct_sun_median':median('delayed_lift',SUN),
            'source_road_sun_vs_shadow_median_gap':median('source_road_luma',SUN)-median('source_road_luma',SHADOW),
            'native_contribution_shadow_luma_median':median('actual_original_h3_component_lift',SHADOW),
            'protected_scene_rgb_mae_p95':float(np.percentile([x['protected_scene_mae'] for x in frames],95)),
            'tracked_protected_motion_p95_error_px':motion['output_motion_agreement_error_px_p95'],
            'retained_highpass_paint_median':median('paint_highpass_corr',SHADOW),
            'paint_hue_drift_median_deg':median('paint_hue_difference_deg',SHADOW)}
    checks={key:values[key.rsplit('_',1)[0]]>=bound if key.endswith('_min') else values[key.rsplit('_',1)[0]]<=bound
            for key,bound in GATES.items()}
    evidence_image(work,read(actual_direct),normal,delayed,pixel_only,frames)
    names=('direct_original_hypit','same_stage_no_edit_hypit','adaptive_native','delayed_native','adaptive_without_native_delta')
    outputs={name:{'sha256':digest(file),'stream':clock,'file':str(file.relative_to(work))}
             for name,file,clock in zip(names,(actual_direct,actual_base,*files),clocks,strict=True)}
    report={'scope':'new original H3 city viaduct moving shot, red paint selective fill dependent on scene exposure','gates':GATES,
            'measurements':values,'checks':checks,'frame_measurements':frames,'motion':motion,'motion_direct_original_vs_edit':direct_motion,
            'motion_direct_original_vs_same_processing_no_edit':normalization_motion,'original_h3':load(work/'frozen.json'),
            'original_vae_ops':model_ops,'isolated_weight':load(work/'weight.json'),'actual_hypit':delivery,
            'actual_outputs':outputs,'additional_text_to_video_calls':0,'new_original_modelarts_cpu_vae_calls':4,
            'independent_pcm_samples_per_channel':len(input_pcm)//4,
            'limits':'One independent 6 s old H3 master new to this relight direction; not a calibrated copy of another light source.'}
    dump(work/'review.json',report)
    print(json.dumps({'checks':checks,'metrics':values,'motion':motion,'direct_motion':direct_motion,'normalization_motion':normalization_motion},ensure_ascii=False,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','fit','review'])
    parser.add_argument('--work',type=Path,default=WORK/'v01')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    args.work=args.work.resolve()
    if args.stage=='fit':
        weight_fit(args.work)
    elif args.stage=='review':
        review(args.work)
    elif args.stage=='prepare':
        setup(args.work)
        print(json.dumps({key:val for key,val in load(args.work/'frozen.json').items() if not isinstance(val,list) or len(val)<20},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
