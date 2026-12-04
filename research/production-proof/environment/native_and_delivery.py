"""Local isolated weight fit and actual Hypit delivery for the moving museum approach."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatial_pass import (ROOT, MOTHER, WORK, W, H, N, PAD, CPU_W, CPU_H, CROP_Y, CROP_H,
                          POSE_REF, FONT, LUMA, X, Y, ff, read_frames, write_video, sha,
                          write_json, smooth, comparison, baseline)

CPU_RUNNER=ROOT/'research/quality-round/cpu-vae/run.py'
DELIVERY=ROOT/'research/fresh100/delivery.py'
RENDERER=ROOT/'research/paint-retake/present.py'
PCM_ARGS=('-map','0:a:0','-vn','-acodec','pcm_s16le','-threads',1,'-f','hash','-hash','sha256','-')
LABELS=('layered','flat-depth','no-reflection','no-native','no-pole','same-stage-mother')


def load(path):
    return json.loads(path.read_text())


def frozen(work):
    guide=load(work/'guide.json')
    for name,digest in guide['staged_hashes'].items():
        if sha(work/name)!=digest:
            raise ValueError(f'Input changed after freezing: {name}')
    if not (work/'lamp-off-full.mp4').is_file() or sha(work/'lamp-off-full.mp4')!=load(work/'lamp-control.json')['target_sha256']:
        raise ValueError('The matched omitted-pole guide is absent or has changed')
    if sha(baseline.base.SIZED)!=guide['sized_original_sha256']:
        raise ValueError('The verified resized coastal mother has changed')
    return guide


def verified_job(work, name, input_file, output_name, operation):
    out=work/name
    note=load(out/'receipt.json')
    path=out/output_name
    if (note['input_sha256']!=sha(input_file) or note['output_sha256']!=sha(path)
        or f'{operation}_seconds' not in note or note['device']!='cpu'
        or note['resident_processes_unchanged'] is not True or note['production_weight_written']):
        raise ValueError(f'The original H3 CPU job is unbound: {name}')
    return path,note


def load_latent(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        row=json.loads(f.read(size))['latent_tensor']
        start,stop=row['data_offsets']
        f.seek(8+size+start)
        if row['dtype']!='F32':
            raise ValueError('Original latent dtype changed')
        return np.frombuffer(f.read(stop-start),'<f4').reshape(row['shape'])


def write_latent(path, array):
    value=np.ascontiguousarray(array,dtype='<f4')
    header={'latent_format_version_0':{'dtype':'F32','shape':[0],'data_offsets':[0,0]},
            'latent_tensor':{'dtype':'F32','shape':list(value.shape),'data_offsets':[0,value.nbytes]}}
    payload=json.dumps(header,separators=(',',':')).encode()
    payload+=b' '*(-len(payload)%8)
    with path.open('wb') as f:
        f.write(struct.pack('<Q',len(payload)))
        f.write(payload)
        f.write(value.tobytes())


def fit(work):
    frozen(work)
    base,_=verified_job(work,'vae-base',work/'source-roi.mp4','code.latent','encode')
    target,_=verified_job(work,'vae-guide',work/'target-roi.mp4','code.latent','encode')
    a,b=load_latent(base),load_latent(target)
    if a.shape!=b.shape or a.shape[1]!=24 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Unexpected original H3 latent shape')
    record=load(ROOT/'.runtime/fresh100/private-projection.json')
    if not record['model_unchanged']:
        raise ValueError('The private slice lacks a verified unchanged original model receipt')
    weight=np.asarray(record['tensors'][0],np.float64).reshape(24,24)
    std=np.asarray(record['tensors'][3],np.float64).reshape(24)
    _,_,times,h,w=a.shape
    with np.load(work/'matte.npz', allow_pickle=False) as masks:
        editable=~masks['protected']
    roi=np.stack([cv2.resize(f[CROP_Y:CROP_Y+CROP_H].astype(np.float32),
                             (CPU_W,CPU_H),interpolation=cv2.INTER_AREA) for f in editable])
    roi=np.pad(roi,((0,PAD-N),(0,0),(0,0)),mode='edge')
    index=[min(PAD-1,17*(i//5)+4*(i%5)) for i in range(times)]

    def support(r):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r))
        field=np.stack([cv2.resize(cv2.dilate(roi[i],kernel),(w,h),interpolation=cv2.INTER_AREA) for i in index])
        return smooth((field-.02)/.54)[None,None]

    wide,narrow=support(11),support(3)
    gate=np.clip(1.18*wide-1.05*narrow,0.,.95).reshape(-1,1)
    delta=wide*(b-a)
    flatten=lambda x:np.moveaxis(x[0],0,-1).reshape(-1,24).astype(np.float64)*std
    rows=flatten(delta)
    features=rows*gate
    observed=rows@weight.T
    desired=-observed*gate
    time_slot=np.repeat(np.arange(times),h*w)
    active=gate[:,0]>.09
    holdout=active&(time_slot%4==2)
    train=active&~holdout
    if min(holdout.sum(),train.sum())<12:
        raise ValueError('Too few independently held out boundary cells')
    gram=features[train].T@features[train]
    ridge=np.eye(24)*(.035*np.trace(gram)/24+1.e-9)
    est=np.linalg.solve(gram+ridge,features[train].T@desired[train]).T
    left,sv,right=np.linalg.svd(est,full_matrices=False)
    response=(left[:,:3]*sv[:3])@right[:3]
    response*=min(1.,.034*np.linalg.norm(weight)/np.linalg.norm(response))
    prediction=features@response.T
    rmse_before=float(np.sqrt(np.mean(desired[holdout]**2)))
    rmse_after=float(np.sqrt(np.mean((desired[holdout]-prediction[holdout])**2)))
    compensation=(features@np.linalg.solve(weight,response).T)/std
    broadcast=np.moveaxis(compensation.reshape(times,h,w,24),-1,0)[None]
    final=a+(delta+broadcast).astype(np.float32)
    support_outside=np.broadcast_to(wide==0,a.shape)
    error=float(np.max(np.abs(flatten(final-a)@weight.T-observed-prediction)))
    if (not rmse_after<rmse_before or np.linalg.matrix_rank(response)!=3 or error>=1.e-5
        or not np.array_equal(final[support_outside],a[support_outside])):
        raise ValueError(f'Isolated rank 3 did not meet frozen controls: {(rmse_before,rmse_after,error)}')
    file=work/'guarded.latent'
    write_latent(file,final)
    note={'rank':3,'private_slice_sha256':record['slice_sha256'],
          'latent_shape':list(a.shape),'fit_cells':int(train.sum()),'holdout_cells':int(holdout.sum()),
          'activation_rmse_holdout_before':rmse_before,'activation_rmse_holdout_after':rmse_after,
          'equivalence_error_max':error,'outside_support_cells_changed':0,'production_weight_written':False,
          'guarded_latent_sha256':sha(file)}
    write_json(work/'weight.json',note)
    print(json.dumps(note),flush=True)


def compose_variants(work, project, no_vae=False):
    meta=frozen(work)
    source=read_frames(baseline.base.SIZED)
    paths=('guide-full.mp4','flat-full.mp4','geometry-only-full.mp4','lamp-off-full.mp4')
    positive,flat,reflection_off,lamp_off=(read_frames(work/i).copy() for i in paths)
    with np.load(work/'matte.npz',allow_pickle=False) as p:
        protected=p['protected']
        opt=p['optics']
        pole=p['lamp_alpha']>.04
        car=p['car']
    check=positive
    timeline=np.stack([np.any(positive[t]!=flat[t],axis=-1)|pole[t] for t in range(N)])
    audit={}
    if not no_vae:
        base,base_note=verified_job(work,'vae-base',work/'source-roi.mp4','code.latent','encode')
        _,guide_note=verified_job(work,'vae-guide',work/'target-roi.mp4','code.latent','encode')
        neutral,neutral_note=verified_job(work,'neutral',base,'hero.mp4','decode')
        edited,edited_note=verified_job(work,'edited',work/'guarded.latent','hero.mp4','decode')
        intervention=load(work/'weight.json')
        if sha(work/'guarded.latent')!=intervention['guarded_latent_sha256']:
            raise ValueError('Isolated latent is not bound to the actual decode')
        audit={'original_modelarts_cpu_vae_calls':4,'cpu_vae_receipts':[base_note,guide_note,neutral_note,edited_note],
               'isolated_rank3':intervention}
        neutral=read_frames(neutral,CPU_W,CPU_H,PAD)
        edited=read_frames(edited,CPU_W,CPU_H,PAD)
        taper=(smooth((Y-CROP_Y)/18.)*smooth((CROP_Y+CROP_H-1-Y)/18.))
        check=np.empty_like(positive)
        for t in range(N):
            lift=cv2.resize(edited[t].astype(np.float32)-neutral[t],(W,CROP_H),interpolation=cv2.INTER_CUBIC)
            native=np.zeros((H,W,3),np.float32)
            native[CROP_Y:CROP_Y+CROP_H]=cv2.GaussianBlur(lift,(0,0),1.75)
            delta=positive[t].astype(np.float32)-source[t]
            low=cv2.GaussianBlur(delta,(0,0),2.5)
            safe=~protected[t] & ~(cv2.dilate(timeline[t].astype(np.uint8),np.ones((13,13),np.uint8))>0)
            scale=np.where(car[t],.34,1.).astype(np.float32)
            weight=(taper*safe*scale)[...,None]
            response=np.clip(native*.13,-5.,5.)*weight
            rebalance=np.clip(-low*.0936,-4.,4.)*weight
            for i,arm in enumerate((positive,flat,reflection_off,lamp_off)):
                change=rebalance+response
                if i==2:
                    change[opt[t]]=0
                if i==0:
                    check[t]=np.rint(np.clip(arm[t].astype(np.float32)+rebalance,0,255)).astype(np.uint8)
                arm[t]=np.rint(np.clip(arm[t].astype(np.float32)+change,0,255)).astype(np.uint8)
        audit['native_ablation_recipe']={'all_arms_share_guide_rebalance':True,
          'native_switch_only_real_decoded_residual':True,'native_low_frequency_strength':.13,
          'native_response_clip':[-5,5]}
    index=0
    for name,frames in zip(LABELS,(positive,flat,reflection_off,check,lamp_off,source),strict=True):
        if np.any(frames[protected]!=source[protected]):
            raise ValueError(f'Protected pixels changed before video encoding in {name}')
        if no_vae and name=='no-native':
            continue
        index+=1
        write_video(project/f'variant-{index:03d}.mp4',frames)
    return audit


def audio_hash(path):
    return ff('ffmpeg','-v','error','-nostdin','-i',path,*PCM_ARGS).decode().strip()


def execute(work, preview_only=False):
    project=work/('preview-run' if preview_only else 'actual-run')
    labels=tuple(name for name in LABELS if not preview_only or name!='no-native')
    inputs=project/'inputs'
    inputs.mkdir(parents=True,exist_ok=False)
    render=project/'hypit'
    out=project/'delivery'
    start=time.monotonic()
    lineage=compose_variants(work,inputs,preview_only)
    spec=importlib.util.spec_from_file_location('spatial_encoder',RENDERER)
    package=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    environment,_=package.encoder(project,0)
    receipt=render/'runtime.json'
    try:
        proc=ff(sys.executable,DELIVERY,'--master',baseline.base.SIZED,'--decoded',inputs,'--count',
                len(labels),'--group-size',3,'--jobs',1,'--output',out,'--work',render,env=environment)
    finally:
        if receipt.is_file():
            ff(ROOT/'hypit-upstream-main/hypit','runtime','down','--project',render,'--runtime',receipt,
               '--max-wait-ms',2500,'--json',env=environment)
    raw=load(out/'delivery.json')
    if raw['status']!='complete' or raw['hypit_external_provider_requests'] or not raw['audio']['pcm_identical_to_source']:
        raise ValueError('Hypit delivery or audio failed')
    origin_audio=audio_hash(MOTHER)
    delivered={}
    for i,(label,row) in enumerate(zip(labels,raw['variants'],strict=True),1):
        actual=out/row['file']
        if (sha(actual)!=row['file_sha256'] or row['source_sha256']!=sha(inputs/f'variant-{i:03d}.mp4')
            or audio_hash(actual)!=origin_audio):
            raise ValueError('Hypit full-file or independently read source-audio identity failed')
        destination=project/f'{label}.mp4'
        shutil.copyfile(actual,destination)
        delivered[label]=row|{'file':destination.name}
    elapsed=round(time.monotonic()-start,3)
    write_json(project/'render.json',{'staged_geometry_sha256':sha(work/'guide.json'),'elapsed_s':elapsed,
              'no_vae_preview_only':preview_only,'delivery_method':'actual Hypit, CRF0 visual audit profile',
              'original_pcm_hash':origin_audio,'hypit':raw,'outputs':delivered,'archived_donor_no_new_main_jobs':True,
              'lineage':lineage})
    (project/'output.log').write_bytes(proc)
    print(proc.decode()[-6000:],flush=True)


def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('fit','preview','deliver'))
    p.add_argument('work',type=Path)
    a=p.parse_args()
    if a.stage=='fit':
        fit(a.work.resolve())
    else:
        execute(a.work.resolve(),a.stage=='preview')


if __name__=='__main__':
    main()
