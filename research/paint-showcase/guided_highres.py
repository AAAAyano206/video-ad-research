"""Measure a native 1.5× H3 paint refinement against a matched resized control."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_h3 as prior

WORK = prior.ROOT/'.runtime/paint-showcase/highres'
COATED = prior.ROOT/'.runtime/paint-showcase/material/coated_weight'
W,H,N = 576,384,144
LATENT_SHAPE = (1,24,47,H//16,W//16)
TAG = f'{W}x{H}'
ref = prior.ref


def read(path):
    data = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-frames:v',str(N),'-an',
                                    '-f','rawvideo','-pix_fmt','rgb24','-'],timeout=35)
    return np.frombuffer(data,np.uint8).reshape(N,H,W,3)


def output(path,frames,qp,tail=0):
    pixels = frames if tail==0 else np.concatenate((frames,np.repeat(frames[-1:],tail,axis=0)))
    tmp=path.with_suffix('.part.mp4')
    sp=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size',TAG,
        '-framerate','24','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast',
        '-qp' if qp==0 else '-crf',str(qp),'-pix_fmt','yuv420p',str(tmp)]
    subprocess.run(sp,input=pixels.tobytes(),check=True,timeout=60)
    tmp.replace(path)


def setup(out,backbone):
    proof = json.loads((backbone/'lineage.json').read_bytes())
    if (proof['master_sha256']!=ref.digest(prior.base.MASTER) or proof['weight_intervention']['rank']!=3
            or ref.digest(backbone/'red.mp4')!=proof['selected_picture_sha256']):
        raise ValueError('Require the verified, same-mother isolated rank-three coated source')
    rgb = ref.read_rgb(backbone/'red.mp4')
    start = np.stack([cv2.resize(frame,(W,H),interpolation=cv2.INTER_LANCZOS4) for frame in rgb])
    fields = prior.WORK/'guided-fields.npz'
    guide_proof = json.loads((prior.WORK/'guides.json').read_bytes())
    if ref.digest(fields)!=guide_proof['tracked_fields_sha256'] or guide_proof['master_sha256']!=proof['master_sha256']:
        raise ValueError('Structure comes from a different source')
    with np.load(fields,allow_pickle=False) as z:
        matte = np.stack([cv2.resize(frame,(W,H),interpolation=cv2.INTER_LINEAR) for frame in z['alpha']])
        locked = np.stack([cv2.resize(frame,(W,H),interpolation=cv2.INTER_NEAREST) for frame in z['rear_guard']])>0
    matte = np.where(locked,0.,matte).astype(np.float32)
    slots = [min(143,17*(idx//5)+4*(idx%5)) for idx in range(47)]
    masks = np.stack([cv2.resize(matte[i],(W//16,H//16),interpolation=cv2.INTER_AREA) for i in slots])
    mask = np.rint(prior.masked.smoothstep(masks,.19,.62)*255.).clip(0,255).astype(np.uint8)
    mask_path = out/'noise-matte.mkv'
    if not mask_path.is_file():
        subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','gray','-video_size',f'{W//16}x{H//16}',
          '-framerate','24','-i','-','-an','-c:v','ffv1','-color_range','pc','-pix_fmt','gray',str(mask_path)],
          input=mask.tobytes(),check=True,timeout=15)
    read_mask = np.frombuffer(prior.masked.decoded_mask(mask_path),np.uint8).reshape(47,H//16,W//16,3)
    if not np.array_equal(read_mask,np.broadcast_to(mask[...,None],read_mask.shape)):
        raise ValueError('The staged high-resolution mask differs from its geometry-derived source')
    anchors = [out/'first.png',out/'last.png']
    for i,p in zip((0,N-1),anchors,strict=True):
        Image.fromarray(start[i]).save(p,compress_level=5)
    output(out/'padded-input.mp4',start,0,tail=14)
    output(out/'control.mp4',start,10)
    return proof,start,matte,locked,mask,mask_path,anchors


def native(out, latent, mask, anchors, *, worker=2, prompt=prior.PROMPT, skip=2, seed=778307403):
    code = [prior.masked.REMOTE,prior.HERE/'guided_h3_remote.py',prior.HERE/'guided_highres_remote.py']
    bootstrap = ('import sys,json;p=json.load(sys.stdin);x={};'
                 '[exec(compile(s,f"guided_highres_{i}.py","exec"),x) for i,s in enumerate(p["code"])];'
                 'print(json.dumps(x["highres_process"](p["request"])))')
    payload = {'latent':base64.b64encode(latent.read_bytes()).decode(),
               'mask':base64.b64encode(mask.read_bytes()).decode(),'worker':worker,'seed':seed,'skip':skip,
               'prompt':prompt,'lora_strength':.88,
               'anchors':[base64.b64encode(p.read_bytes()).decode() for p in anchors]}
    result = subprocess.run([*prior.masked.ssh_argv(),shlex.join(['python3','-c',bootstrap])],
               input=json.dumps({'code':[p.read_text() for p in code],'request':payload}),
               text=True,capture_output=True,timeout=260)
    if result.returncode:
        (out/'native-error.txt').write_text(result.stderr)
        raise RuntimeError('Native high-resolution research graph did not finish normally')
    envelope = json.loads(result.stdout)
    receipt = envelope['receipt']
    ref.dump(out/'native.json',receipt)
    if receipt['status']!='ok':
        raise RuntimeError(receipt.get('errors'))
    if (receipt['latent_sha256']!=ref.digest(latent) or receipt['mask_sha256']!=ref.digest(mask)
            or receipt['guidance']['anchors_sha256']!=[ref.digest(p) for p in anchors]
            or not receipt['processes_unchanged_across_preflight'] or not receipt['processes_unchanged']):
        raise ValueError('High-resolution guard/receipt does not match the job')
    for name,path in (('video','native-hero.mp4'),('latent','edited.latent'),('audio_latent','frozen-audio.latent')):
        bits = base64.b64decode(envelope['assets'][name],validate=True)
        if prior.masked.sha(bits)!=receipt['output_sha256'][name]:
            raise ValueError('High-resolution result failed fingerprint check')
        prior.masked.save(out/path,bits)
    return receipt


class ResizedFlow:
    def __init__(self,motion):
        self.maps=motion
        self.sy,self.sx=np.mgrid[:256,:384].astype(np.float32)
        self.y,self.x=np.mgrid[:H,:W].astype(np.float32)

    def __getitem__(self,pair):
        x,y,valid=self.maps[pair]
        xx=self.x+1.5*cv2.resize(x-self.sx,(W,H),interpolation=cv2.INTER_LINEAR)
        yy=self.y+1.5*cv2.resize(y-self.sy,(W,H),interpolation=cv2.INTER_LINEAR)
        return xx,yy,cv2.resize(valid.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0


def draw_review(out, before, after, control_title, candidate_title):
    indexes=(36,64,104,134,143)
    strips=Image.new('RGB',(3*360,len(indexes)*132),'#f4f4f4')
    draw=ImageDraw.Draw(strips)
    boxes=json.loads(prior.STRUCTURE.read_bytes())['frame_observations']
    panels=((before,control_title),(after,candidate_title),(after-before+127,'encoded residual (signed, +127)'))
    for i,frame in enumerate(indexes):
        x0,y0,x1,y1=(int(x*1.5) for x in boxes[frame]['track_box'])
        for j,(video,label) in enumerate(panels):
            draw.text((j*360+6,i*132+3),f'{frame/24:.2f}s  |  {label}',fill='black')
            crop = Image.fromarray(np.rint(np.clip(video[frame],0,255)).astype(np.uint8)).crop((x0,y0,x1,y1))
            crop.thumbnail((356,109),Image.Resampling.LANCZOS)
            strips.paste(crop,(j*360+(360-crop.width)//2,i*132+20))
    strips.save(out/'highres-review.jpg',quality=94)


def examine(out,start,result,matte,locked, *, control_title='1.5x resized control',
            candidate_title='native H3 576x384'):
    before = read(out/'control.mp4').astype(np.float32)
    after = read(out/'red.mp4').astype(np.float32)
    lum0,lum1 = before@ref.LUMA,after@ref.LUMA
    region = matte>.3
    px = np.count_nonzero(np.any(start!=result,axis=-1)&(matte==0))
    if px or np.any(start[locked]!=result[locked]):
        raise ValueError('Native paint escaped the protected registered geometry')
    squares=[]
    for a,b,m in zip(lum0,lum1,region,strict=True):
        if not np.any(m):
            continue
        av=cv2.GaussianBlur(a,(0,0),1.1)
        bv=cv2.GaussianBlur(b,(0,0),1.1)
        squares.append([np.median(np.abs((a-av)[m])),np.median(np.abs((b-bv)[m]))])
    edges = np.median(squares,axis=0).tolist() if squares else [None,None]
    draw_review(out,before,after,control_title,candidate_title)
    return {'outside_paint_pre_encoding_changed_pixels':int(px),
            'rear_panel_pre_encoding_changed_pixels':0,
            'control_luma_high_frequency_median':edges[0],'candidate_luma_high_frequency_median':edges[1],
            'candidate_mean_abs_luma_change_in_paint':float(np.abs(lum1-lum0)[region].mean()) if squares else None,
            'candidate_mean_abs_luma_difference_outside_after_encoding':float(np.abs(lum1-lum0)[matte==0].mean())}


def clock(path):
    data=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,avg_frame_rate,nb_frames','-of','json',str(path)],timeout=15)
    header=json.loads(data)['streams'][0]
    if (header['width'],header['height'],header['avg_frame_rate'],int(header['nb_frames']))!=(W,H,'24/1',N):
        raise ValueError('Unexpected native geometry or timing')
    return header


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK)
    parser.add_argument('--backbone',type=Path,default=COATED)
    args=parser.parse_args()
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    proof,start,matte,locked,mask,mask_path,anchors=setup(out,args.backbone.resolve())
    latent, encoded=ref.vae_job('encode',out/'padded-input.mp4',out/'initial',2)
    t0=prior.masked.read_tensor(latent)
    if t0.shape!=LATENT_SHAPE or not np.isfinite(t0).all():
        raise ValueError(f'Expected shape {LATENT_SHAPE}, got {t0.shape}')
    print(f'Native VAE encode at {TAG}: {encoded["seconds"]:.3f}s',flush=True)
    baseline, b_decode=ref.vae_job('decode',latent,out/'initial',2)
    start_decoded=read(baseline).astype(np.float32)
    print(f'Native matched control decode: {b_decode["seconds"]:.3f}s',flush=True)
    native_proof=native(out,latent,mask_path,anchors)
    t1=prior.masked.read_tensor(out/'edited.latent')
    unedited=np.broadcast_to(mask[None,None]==0,t1.shape)
    outside=float(np.abs(t1-t0)[unedited].max())
    audio=float(np.abs(prior.masked.read_tensor(out/'frozen-audio.latent')).max())
    if t1.shape!=LATENT_SHAPE or outside>1e-5 or audio>1e-5 or not np.isfinite(t1).all():
        raise ValueError('The native latent video or audio lock failed')
    print(f'Native {TAG} masked graph: {native_proof["seconds"]:.3f}s',flush=True)
    edited,c_decode=ref.vae_job('decode',out/'edited.latent',out/'paired-decode',2)
    deltas=read(edited).astype(np.float32)-start_decoded
    flow=ResizedFlow(ref.flow_maps(ref.read_rgb(prior.base.MASTER)))
    filtered=ref.stabilize_difference(deltas,matte,flow)
    candidate=prior.base.compose(start,filtered,matte)
    output(out/'red.mp4',candidate,10)
    checks=examine(out,start,candidate,matte,locked)
    geometry = {name:clock(out/name) for name in ('control.mp4','native-hero.mp4','red.mp4')}
    ref.dump(out/'lineage.json',{'route':'native_highres_same_shot_fl2va','resolution':[W,H],
        'master_sha256':proof['master_sha256'],'backbone_pre_hypit_sha256':proof['selected_picture_sha256'],
        'backbone_coated_weight_intervention':proof['weight_intervention'],'backbone_lineage_sha256':ref.digest(args.backbone/'lineage.json'),
        'native_vae_encode':encoded,'native_control_decode':b_decode,'native_sample_receipt_sha256':ref.digest(out/'native.json'),
        'native_original_decode':c_decode,'native_model_steps':native_proof['actual_main_model_steps'],
        'native_lora':native_proof['guidance']['lora_strength'],'initial_resolution':[384,256],
        'verified_media_geometry':geometry,
        'exact_restored_outside_latent_error':outside,'frozen_audio_latent_error':audio,
        'resized_control_sha256':ref.digest(out/'control.mp4'),'selected_picture_sha256':ref.digest(out/'red.mp4'),
        'no_direct_h3_as_input':True,'visual_checks':checks,'new_text_to_video_calls':0})
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(2)
    main()
