"""Source-registered whole crest, ModelArts H3 VAE and native Hypit controls."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'research'
sys.path.insert(0,str(BASE/'quality-round/light-lamp'))
import experiment as exp
import lamp_crop
from run import prepare_master
sys.path.insert(0,str(BASE/'breakthrough-dec04/lamp'))
from retime import close_new_hypit_projects
spec=importlib.util.spec_from_file_location('old_badge_control',BASE/'replacement-badge-closeup/control.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

ASSETS=ROOT/'.runtime/production-proof/badge'
WORK=ASSETS/'v02'
DONOR=ASSETS/'crest-derived-source.png'
SIZED=old.SIZED
SOURCE=old.SOURCE
N,H,W=old.FRAMES,old.HEIGHT,old.WIDTH
X,Y,CW,CH=176,96,224,208
VW,VH,VC=192,176,158
ANCHORS=(16,46,70,83,111,134)
PASS={
    'letter_correlation_p10_min':.36,
    'horse_correlation_p10_min':.30,
    'bars_correlation_p10_min':.43,
    'local_structure_corr_to_reference_p10_min':.45,
    'max_protected_frame_rgb_mae_p95':1.75,
    'max_pre_codec_changed_outside_declared_zone':0,
    'min_relight_correlation_with_source':.70,
    'expected_source_frames':144,
    'retained_model_dim_change_rgb_min':.60,
}


def from_rgb(path,h,w,n):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(path),
                                 '-an','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-'],timeout=32)
    return np.frombuffer(raw,np.uint8).reshape(n,h,w,3)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def read(path):
    return json.loads(path.read_text())


def lock(path,data):
    if path.exists() and read(path)!=json.loads(json.dumps(data)):
        raise ValueError(f'Input or gate changed after the trial freeze: {path.name}')
    if not path.exists():
        dump(path,data)


def decode_assets():
    source=read(SOURCE.with_name('master-receipt.json'))
    frozen=read(SIZED.parent.parent/'mother.json')
    if (sha(SOURCE)!=old.MASTER_SHA or source['video_sha256']!=old.MASTER_SHA
            or source['model']!=old.MODEL or not source['completed']
            or frozen['outputs'][0]['source_sha256']!=sha(SIZED)):
        raise ValueError('Original H3 mother fingerprints do not match its front shot')
    with Image.open(DONOR) as im:
        rgba=np.asarray(im.convert('RGBA'))
    ys,xs=np.where(rgba[...,3]>245)
    rgba=rgba[ys.min():ys.max()+1,xs.min():xs.max()+1]
    picture=(rgba[...,:3].astype(np.float32)/255)
    alpha=np.clip(rgba[...,3].astype(np.float32)/255,0,1)
    cast=cv2.cvtColor(picture,cv2.COLOR_RGB2LAB)
    # Suppress the reference photograph's flash falloff while preserving its
    # real linework, text, enamel texture and line/pixel relationships.
    y=cast[...,0]
    gold=(cast[...,1]<18)&(cast[...,2]>17)&(y>38)&(alpha>.95)
    avg=cv2.GaussianBlur(y*gold,(0,0),39)
    density=cv2.GaussianBlur(gold.astype(np.float32),(0,0),39)
    scatter=np.where(density>.10,avg/np.maximum(density,.10),64.)
    cast[...,0]=np.clip(y-.42*np.clip(scatter-70,-13.,19.),0,99)
    diffuse=np.clip(cv2.cvtColor(cast,cv2.COLOR_LAB2RGB),0.,1.)
    lineage={'original_h3_mother_sha256':sha(SOURCE),'h3_mother_capture_receipt_sha256':sha(SOURCE.with_name('master-receipt.json')),
             'original_h3_family':source['model'],'sized_source_sha256':sha(SIZED),
             'source_crest_photo_derivative_sha256':sha(DONOR),
             'source_photo_unmodified_sha256':sha(ASSETS/'crest-photo-original.jpg'),
             'source_photo':'https://commons.wikimedia.org/wiki/File:Porsche_emblem.jpg',
             'source_photo_cutout':'https://commons.wikimedia.org/wiki/File:Porsche_hood_emblem.png',
             'photo_license':'https://creativecommons.org/licenses/by/2.0/',
             'photo_credits':'Tony from Wellington; cutout by Diego HC'}
    return from_rgb(SIZED,H,W,N),diffuse,alpha,lineage


def prepare_planes(box,alpha):
    l,t,r,b=box
    w,h=r-l,b-t
    mid=(l+r)/2
    # Match the hood's observed foreshortening. Geometry is returned for
    # independent normalization of the lettering and all remaining regions.
    left,right=mid-.465*w,mid+.465*w
    top,bottom=t-.006*h,b+.015*h
    pts=np.float32([[left+.016*w,top+.027*h],[right-.01*w,top],
                    [right+.014*w,bottom+.004*h],[left-.015*w,bottom]])
    dh,dw=alpha.shape
    logical=np.float32([[0,0],[dw-1,0],[dw-1,dh-1],[0,dh-1]])
    transform=cv2.getPerspectiveTransform(logical,pts)
    return transform,pts


def shapes(raw,box,alpha,transform):
    l,t,r,b=box
    w=r-l
    frame_floor=np.zeros((H,W),np.uint8)
    cv2.fillPoly(frame_floor,[np.rint(old.outline(box)).astype(np.int32)],255)
    wide=cv2.dilate(frame_floor,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    mask=np.zeros((H,W),np.uint8)
    mask[Y+3:Y+CH-3,X+3:X+CW-3]=255
    matte=cv2.warpPerspective(alpha,transform,(W,H),flags=cv2.INTER_LINEAR)
    if np.any((matte>.014)&(mask==0)):
        raise ValueError('Remapped edge left the frozen VAE crop')
    wide=np.maximum(wide,np.rint(matte*255).astype(np.uint8))
    removable=(wide>35)&(mask>0)
    out=raw.copy()
    lx=max(X,int(l)-21)
    rx=min(X+CW,int(r)+21)
    ty=max(Y,int(t)-22)
    by=min(Y+CH,int(b)+23)
    sl=np.s_[ty:by,lx:rx]
    # The badge occupies much of the late shot. Use hood pixels beyond its
    # perimeter as actual color anchors, with cubic horizontal interpolation.
    roi=raw[sl]
    local=removable[sl]
    filled=cv2.inpaint(roi,(local*255).astype(np.uint8),4,cv2.INPAINT_NS)
    smooth=cv2.GaussianBlur(filled,(0,0),max(2.,w/40))
    blend=old.clamp_ease(cv2.distanceTransform(local.astype(np.uint8),cv2.DIST_L2,5)/8)
    out[sl]=np.rint(np.clip(filled*(1-blend[...,None])+smooth*blend[...,None],0,255)).astype(np.uint8)
    out[~removable]=raw[~removable]
    shade=cv2.GaussianBlur(raw@exp.LUMA,(0,0),max(4.0,w/18))
    inside=frame_floor>0
    glint=np.percentile(shade[inside],82)
    return out,matte,removable,shade,float(glint)


def make_guide(raw,boxes,diffuse,alpha):
    normal=[]
    flat=[]
    mattes=[]
    bounds=[]
    sources=[]
    pose=[]
    signature=[]
    for source,box in zip(raw,boxes,strict=True):
        l,t,r,b=box
        transform,points=prepare_planes(box,alpha)
        bg,mask,removable,shine,glint=shapes(source,box,alpha,transform)
        size=(W,H)
        wrap=cv2.warpPerspective(diffuse*alpha[...,None],transform,size,flags=cv2.INTER_LINEAR)
        opaque=np.clip(mask,0,1)
        rgb=wrap/np.maximum(opaque[...,None],.005)
        luma=cv2.cvtColor(np.clip(rgb,0,1),cv2.COLOR_RGB2LAB)
        # Match shade and light traveling together on the curved metal.
        # A bound on reflected highlights keeps dark factory lettering legible.
        response=np.clip((shine-91.)*.21,-22.,25.)
        gloss=old.clamp_ease((shine-91.)/93.)*old.clamp_ease((luma[...,0]-35.)/48.)
        lab=luma.copy()
        lab[...,0]=np.clip((luma[...,0]*.79+3.)+response+14.*gloss*(1-luma[...,0]/113.),0,99)
        lab[...,1:] *= (.90+.04*gloss)[...,None]
        relit=np.rint(255*cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)).clip(0,255).astype(np.uint8)
        flat_lab=luma.copy()
        flat_lab[...,0]=(luma[...,0]*.79+3.).clip(0,99)
        flat_lab[...,1:]*=.90
        flat_rgb=np.rint(255*cv2.cvtColor(flat_lab,cv2.COLOR_LAB2RGB)).clip(0,255).astype(np.uint8)
        yoffset=1.+min(1.7,(r-l)*.012)
        shifted=cv2.warpAffine(opaque,np.float32([[1,0,.6],[0,1,yoffset]]),size)
        contact=(cv2.GaussianBlur(shifted,(0,0),1.6)*(1.-opaque)*.29*removable)
        board=bg.astype(np.float32)*(1-contact[...,None])
        cc=[]
        for given in (relit,flat_rgb):
            out=np.rint(np.clip(board*(1-opaque[...,None])+given*opaque[...,None],0,255)).astype(np.uint8)
            out[~removable]=source[~removable]
            cc.append(out)
        normal.append(cc[0])
        flat.append(cc[1])
        mattes.append(opaque.astype(np.float16))
        bounds.append(removable)
        sources.append(glint)
        pose.append(points)
        signature.append(np.maximum.reduce([opaque,contact,(removable.astype(np.float32)*.33)]).astype(np.float16))
    return {k:np.asarray(v) for k,v in dict(guide=normal,flat=flat,matte=mattes,scope=bounds,
                  pose=pose,source_glint=sources,latent_gate=signature).items()}


def canonical(shot,pts,size):
    w,h=size
    box=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    tx=cv2.getPerspectiveTransform(pts.astype(np.float32),box)
    return cv2.warpPerspective(shot,tx,size)


def region_corr(p,q,yr,xr):
    h,w=p.shape[:2]
    sel=np.s_[int(yr[0]*h):int(yr[1]*h),int(xr[0]*w):int(xr[1]*w)]
    def band(im):
        crop=(im@exp.LUMA)[sel].astype(np.float32)
        detail=crop-cv2.GaussianBlur(crop,(0,0),2.)
        return detail.reshape(-1)
    a,b=band(p),band(q)
    if min(a.std(),b.std())<.1:
        return 0.
    return float(np.corrcoef(a,b)[0,1])


def measure(source,pictures,controls,changed,pre_original,native_influence):
    rows=[]
    bands={'letter':((.067,.199),(.18,.81)),
           'horse':((.450,.643),(.38,.63)),
           'bars':((.188,.534),(.635,.871)),
           'overall':((.085,.859),(.22,.77))}
    total_changes=0
    for i,(base,actual,intent,area,alpha,pose) in enumerate(zip(source,pictures,controls['guide'],controls['scope'],
                                        controls['matte'],controls['pose'],strict=True)):
        a=canonical(actual,pose,(128,160))
        g=canonical(intent,pose,(128,160))
        stats={name:region_corr(a,g,*window) for name,window in bands.items()}
        err=np.abs(actual.astype(np.int16)-base)
        stats.update(frame=i,visible=np.count_nonzero(alpha>.66),
                     mean_rgb_outside=float(err[~area].mean()),
                     local_p83_luma=float(np.percentile((actual@exp.LUMA)[alpha>.66],83)))
        stats['visible']=int(stats['visible'])
        rows.append(stats)
        total_changes+=int(np.count_nonzero(np.any(changed[i]!=pre_original[i],axis=-1)&~area))
    pct=lambda field,q:float(np.percentile([row[field] for row in rows],q))
    metrics={'letter_correlation_p10':pct('letter',10),'horse_correlation_p10':pct('horse',10),
             'bars_correlation_p10':pct('bars',10),'overall_structure_correlation_p10':pct('overall',10),
             'outside_frame_rgb_mae_p95':pct('mean_rgb_outside',95),
             'framewise_metal_light_correlation_with_source':float(np.corrcoef(
                 [row['local_p83_luma'] for row in rows],controls['source_glint'])[0,1]),
             'pre_codec_changed_outside_declared_zone':total_changes,
             'min_frame_visible_badge_pixels':min(row['visible'] for row in rows),
             'model_delta_contribution_before_delivery_rgb':float(native_influence),
             'measured_frame_count':len(rows)}
    checks={
        'real_letter_structure':metrics['letter_correlation_p10']>=PASS['letter_correlation_p10_min'],
        'real_horse_structure':metrics['horse_correlation_p10']>=PASS['horse_correlation_p10_min'],
        'real_stripe_structure':metrics['bars_correlation_p10']>=PASS['bars_correlation_p10_min'],
        'overall_structure':metrics['overall_structure_correlation_p10']>=PASS['local_structure_corr_to_reference_p10_min'],
        'reflects_source_scene':metrics['framewise_metal_light_correlation_with_source']>=PASS['min_relight_correlation_with_source'],
        'hood_and_surround_held':metrics['outside_frame_rgb_mae_p95']<=PASS['max_protected_frame_rgb_mae_p95'],
        'pixel_guard_before_hypit':total_changes==PASS['max_pre_codec_changed_outside_declared_zone'],
        'model_signal_measurable':native_influence>=PASS['retained_model_dim_change_rgb_min'],
        'full_video_readback':len(rows)==PASS['expected_source_frames']}
    return {**metrics,'checks':{k:bool(v) for k,v in checks.items()},'frames':rows}


def board(path,films,titles,boxes):
    font=ROOT/'research/report-fonts'
    title=ImageFont.truetype(font/'NotoSansSC-Bold.ttf',37)
    small=ImageFont.truetype(font/'NotoSansSC-Regular.ttf',22)
    out=Image.new('RGB',(408*len(films),195*len(ANCHORS)+99),'#182C36')
    pen=ImageDraw.Draw(out)
    pen.text((12,8),'真实 Porsche 车标的同秒对照',font=title,fill='white')
    for j,name in enumerate(titles):
        x=12+408*j
        pen.text((x,60),name,font=small,fill='#BADBD6')
        for k,f in enumerate(ANCHORS):
            y=91+195*k
            a=Image.fromarray(films[j][f])
            clear=a.resize((193,128))
            l,t,r,b=map(int,boxes[f])
            zoom=a.crop((l-12,t-13,r+12,b+13))
            zoom.thumbnail((181,158))
            out.paste(clear,(x,y+5))
            out.paste(zoom,(x+202+(181-zoom.width)//2,y))
            pen.text((x,y+137),f'{f/24:.2f} 秒',font=small,fill='white')
    out.save(path,quality=94,optimize=True,subsampling=0)


def prepare_model(raw,controls,lineage):
    stage=WORK/'cpu'
    stage.mkdir(exist_ok=True)
    paths=stage/'base.mp4',stage/'reference.mp4'
    for path,pictures in zip(paths,(raw,controls['guide']),strict=True):
        patch=pictures[:,Y:Y+CH,X:X+CW]
        cropped=np.stack([cv2.resize(a,(VW,VH),interpolation=cv2.INTER_AREA) for a in patch])
        padded=np.concatenate((cropped,np.repeat(cropped[-1:],VC-N,axis=0)))
        if not path.exists():
            lamp_crop.encode_input(path,padded)
    lock(WORK/'frozen.json',{'jobs':{f.name:sha(f) for f in paths},
                            'independent_gates':PASS,'inputs':lineage,'crop':[X,Y,CW,CH],
                            'model_plate':[VW,VH,VC],'recorded_frames':N})
    return stage,paths


def native_finish(raw,controls,stage,paths):
    base,be=lamp_crop.job("encode",paths[0],stage/'base-encode','dequant')
    ref,re=lamp_crop.job("encode",paths[1],stage/'guide-encode','dequant')
    gate=np.stack([cv2.resize(a.astype(np.float32),(VW,VH),interpolation=cv2.INTER_AREA)
                   for a in controls['latent_gate'][:,Y:Y+CH,X:X+CW]])
    gate=np.concatenate((gate,np.repeat(gate[-1:],VC-N,axis=0)))
    fit,weights=lamp_crop.fit(lamp_crop.open_latent(base),lamp_crop.open_latent(ref),gate)
    applied=stage/'projected.latent'
    lamp_crop.write_latent(applied,fit)
    o,bd=lamp_crop.job("decode",base,stage/'base-decode','dequant')
    v,ed=lamp_crop.job("decode",applied,stage/'edited-decode','dequant')
    difference=from_rgb(v,VH,VW,VC)[:N].astype(np.float32)-from_rgb(o,VH,VW,VC)[:N]
    output=controls['guide'].copy()
    model_part=[]
    for i in range(N):
        local=controls['scope'][i,Y:Y+CH,X:X+CW]
        opacity=controls['matte'][i,Y:Y+CH,X:X+CW].astype(np.float32)
        crop=output[i,Y:Y+CH,X:X+CW].astype(np.float32)
        signal=cv2.resize(difference[i],(CW,CH),interpolation=cv2.INTER_LINEAR)
        luma=cv2.GaussianBlur(signal@exp.LUMA,(0,0),2.5)
        model=np.clip(luma,-18.,24.)*.33*opacity
        result=np.rint(np.clip(crop+model[...,None],0,255)).astype(np.uint8)
        output[i,Y:Y+CH,X:X+CW][local]=result[local]
        model_part.append(float(np.abs(model[opacity>.66]).mean()))
    return output,{'model_vae_ops':[be,re,bd,ed],'isolated_projection':weights,
                   'low_frequency_native_signal_rgb':float(np.median(model_part)),
                   'original_h3_main_new_calls':0,'projection_file_sha256':sha(applied)}


def main(stage_only):
    cv2.setNumThreads(1)
    lamp_crop.CPU_W,lamp_crop.CPU_H,lamp_crop.COUNT=VW,VH,VC
    began=time.monotonic()
    WORK.mkdir(exist_ok=True)
    raw,texture,alpha,lineage=decode_assets()
    boxes,support=old.track(raw)
    controls=make_guide(raw,boxes,texture,alpha)
    stage,paths=prepare_model(raw,controls,lineage)
    if stage_only:
        board(WORK/'condition-preview.jpg',(raw,controls['flat'],controls['guide']),
              ('原 H3 无标机盖','固定光的真实徽记引导','按机盖反光适配的引导'),boxes)
        print('Original crest photo and exact VAE inputs frozen:',stage,flush=True)
        return
    output,native=native_finish(raw,controls,stage,paths)
    with close_new_hypit_projects(WORK):
        sized,mother,sound=prepare_master(WORK,(SOURCE,old.MASTER_SHA))
        if sha(sized)!=sha(SIZED):
            raise ValueError('Hypit source plate differs from annotated frames')
        release,receipt=exp.perform_hypit(WORK,output,controls['flat'],(SOURCE,old.MASTER_SHA),mother,sound,'real-crest')
        _,ablated=exp.perform_hypit(WORK,controls['guide'],controls['flat'],(SOURCE,old.MASTER_SHA),mother,sound,'photo-no-native')
    baseline,flat,mid=[from_rgb(release/f'{k}.mp4',H,W,N) for k in ('master','ab','improved')]
    guide_only=from_rgb(WORK/'photo-no-native/improved.mp4',H,W,N)
    primary=measure(baseline,mid,controls,output,raw,
                    native['low_frequency_native_signal_rgb'])
    comparison=measure(baseline,flat,controls,controls['flat'],raw,0.)
    guidance=measure(baseline,guide_only,controls,controls['guide'],raw,0.)
    for r in (primary,comparison,guidance):
        if r['measured_frame_count']!=N:
            raise ValueError('Readback did not cover the full video')
    primary['checks']['varying_light_outperforms_flat_control'] = bool(
        primary['framewise_metal_light_correlation_with_source'] - comparison['framewise_metal_light_correlation_with_source'] > .35)
    published={'primary':primary,'flat_light_negative':comparison,'dynamic_guide_no_vae':guidance,
               'actual_hypit':receipt,'hypit_ablation':ablated,'native':native,'lineage':lineage,
               'native_source_tracking_frames':int(np.count_nonzero(support>=8)),
               'frozen_scope':read(WORK/'frozen.json'),'wall_s':round(time.monotonic()-began,3)}
    dump(release/'review.json',published)
    board(release/'caps.jpg',(baseline,flat,guide_only,mid),('原 H3 无标机盖','固定反光负对照','关闭原 H3 差分','原 H3 隔离解码与真实光学引导'),boxes)
    print(json.dumps({'checks':primary['checks'],
                       'primary_key_values':{k:v for k,v in primary.items() if k not in ('frames','checks')},
                       'flat_curve':comparison['framewise_metal_light_correlation_with_source'],
                       'lineage':native['low_frequency_native_signal_rgb']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage-only',action='store_true')
    main(ap.parse_args().stage_only)
