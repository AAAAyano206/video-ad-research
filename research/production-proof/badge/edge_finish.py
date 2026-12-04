"""Clean the old shield surround without rewriting the signed photo or light stage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import genuine_crest as c


def local_hood(raw, prior_zone):
    zone=prior_zone.astype(np.uint8)
    wide=cv2.dilate(zone,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))).astype(bool)
    y,x=np.where(wide)
    ymin,ymax,xmin,xmax=int(y.min()),int(y.max())+1,int(x.min()),int(x.max())+1
    yy,xx=np.mgrid[ymin:ymax,xmin:xmax].astype(np.float32)
    support=wide[ymin:ymax,xmin:xmax]
    # The freshly exposed strip should follow the painted bonnet rather than
    # the steel crest's old rim. Fit it from independently visible row anchors.
    fill=raw.astype(np.float32).copy()
    patch=fill[ymin:ymax,xmin:xmax]
    for r,row in enumerate(support):
        cols=np.flatnonzero(row)
        if not len(cols):
            continue
        begin,end=xmin+int(cols[0]),xmin+int(cols[-1])
        edge=raw[ymin+r]
        lo=edge[max(0,begin-10):max(1,begin-3)].mean(axis=0)
        hi=edge[min(c.W-2,end+4):min(c.W,end+11)].mean(axis=0)
        wi=((xx[r]-begin)/max(end-begin,1)).clip(0,1)
        patch[r,row]=lo+(hi-lo)*wi[row,None]
    return cv2.GaussianBlur(fill,(0,0),1.25)


def clean_picture(source,base,mask,old_zone):
    matte=mask.astype(np.float32)
    expanded=cv2.dilate(old_zone.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))>0
    distance=cv2.distanceTransform((matte<.06).astype(np.uint8),cv2.DIST_L2,5)
    outside_keep=c.old.clamp_ease((.16-matte)/.16)
    border_keep=c.old.clamp_ease(cv2.distanceTransform(expanded.astype(np.uint8),cv2.DIST_L2,5)/6.5)
    reach=1-c.old.clamp_ease((distance-19.)/10.)
    weight=outside_keep*border_keep*reach*expanded
    shadow=cv2.GaussianBlur(cv2.warpAffine(matte,np.float32([[1,0,.85],[0,1,1.12]]),(c.W,c.H)),(0,0),1.05)
    inferred=local_hood(source,expanded)*(1-.093*shadow[...,None])
    out=np.rint(np.clip(base+weight[...,None]*(inferred-base),0,255)).astype(np.uint8)
    out[~expanded]=source[~expanded]
    return out, weight>.80, inferred, expanded


def make_board(path,source,before,finished,boxes):
    f=c.ROOT/'research/report-fonts'
    title=ImageFont.truetype(f/'NotoSansSC-Bold.ttf',36)
    note=ImageFont.truetype(f/'NotoSansSC-Regular.ttf',24)
    im=Image.new('RGB',(1280,685),'#173444')
    d=ImageDraw.Draw(im)
    d.text((20,6),'真车标贴边清理 · 实际成片近景',font=title,fill='white')
    times=(83,140)
    for j,(name,stream) in enumerate((('原 H3 机盖',source),('初版完整徽章',before),('修正镀铬遗留边',finished))):
        x=18+418*j
        d.text((x,59),name,font=note,fill='#C4E6E0')
        for k,i in enumerate(times):
            y=106+279*k
            l,t,r,b=boxes[i]
            f=Image.fromarray(stream[i]).crop(tuple(map(int,(l-21,t-19,r+21,b+24))))
            f.thumbnail((360,235),Image.Resampling.LANCZOS)
            im.paste(f,(x,y))
            d.text((x,y+239),f'{i/24:.2f} 秒',font=note,fill='white')
    im.save(path,quality=94,optimize=True)


def main():
    cv2.setNumThreads(1)
    raw,texture,alpha,_=c.decode_assets()
    boxes,_=c.old.track(raw)
    controls=c.make_guide(raw,boxes,texture,alpha)
    prior=c.read(c.WORK/'real-crest/review.json')
    plate=c.WORK/'real-crest-improved-before-hypit.mp4'
    if c.sha(plate)!=prior['actual_hypit']['outputs']['improved']['original_input_sha256']:
        raise ValueError('Input ceased to match its real Hypit receipt')
    old=c.from_rgb(plate,c.H,c.W,c.N)
    refined=[]
    checks=[]
    enlarged=[]
    for i,(a,b,m,r) in enumerate(zip(raw,old,controls['matte'],controls['scope'],strict=True)):
        out,foot,inferred,extent=clean_picture(a,b,m,r)
        enlarged.append(extent)
        if np.any(out[m>.67]!=b[m>.67]):
            raise ValueError('Crest source or native luma was modified')
        refined.append(out)
        check={'frame':i,'cleanup_count':int(foot.sum()),
               'initial_border_distance':float(np.abs(b[foot].astype(np.float32)-inferred[foot]).mean()),
               'refined_border_distance':float(np.abs(out[foot].astype(np.float32)-inferred[foot]).mean())}
        checks.append(check)
    candidate=np.stack(refined)
    updated_controls=controls.copy()
    updated_controls["scope"]=np.stack(enlarged)
    with c.close_new_hypit_projects(c.WORK):
        sized,master,sound=c.prepare_master(c.WORK,(c.SOURCE,c.old.MASTER_SHA))
        if c.sha(sized)!=c.sha(c.SIZED):
            raise ValueError('Baseline differs from registered plate')
        path,receipt=c.exp.perform_hypit(c.WORK,candidate,controls['flat'],(c.SOURCE,c.old.MASTER_SHA),master,sound,'refined-surround')
    actual=c.from_rgb(path/'improved.mp4',c.H,c.W,c.N)
    base=c.from_rgb(path/'master.mp4',c.H,c.W,c.N)
    v02=c.from_rgb(c.WORK/'real-crest/improved.mp4',c.H,c.W,c.N)
    quality=c.measure(base,actual,updated_controls,candidate,raw,prior['native']['low_frequency_native_signal_rgb'])
    quality['checks']['varying_light_outperforms_flat_control']=bool(quality['framewise_metal_light_correlation_with_source']-
        prior['flat_light_negative']['framewise_metal_light_correlation_with_source']>.35)
    under_old_scope=[float(np.abs(a.astype(np.int16)-b)[~r].mean()) for a,b,r in
                     zip(actual,base,controls['scope'],strict=True)]
    report={'original_scope_rgb_mae_p95_after_refinement':float(np.percentile(under_old_scope,95)),
            'additional_allowed_surround_pixels_max':int(np.max(np.sum(updated_controls['scope']&~controls['scope'],axis=(1,2)))),
            'from_review_sha256' :c.sha(c.WORK/'real-crest/review.json'),'primary':quality,'manifest':receipt,
            'edge_check':checks,'badge_core_pixels_changed_before_hypit':0,'new_model_jobs':0}
    c.dump(path/'review.json',report)
    make_board(path/'edge-same-time.jpg',base,v02,actual,boxes)
    print(json.dumps({'checks':quality['checks'],
        'end_border_distance':[(r['frame'],r['initial_border_distance'],r['refined_border_distance']) for r in checks[-4:]],
        'native_jobs':0},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
