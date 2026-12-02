"""Write matched native-resolution warm-reflection deltas into the sampled shoulder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import struct
import subprocess

import cv2
import numpy as np

import guided_highres as high

ref=high.ref
ROOT=high.prior.ROOT
OUT=ROOT/'.runtime/paint-showcase/highres-warm'
TARGETS=ROOT/'.runtime/paint-showcase/warm-source'


def worker_state():
    script = '''import json,pathlib,urllib.request
base='http://127.0.0.1:8189'
root=pathlib.Path.home()/'work/minimax-h3-deployment/runtime'
result={'resident_pids':[(root/f'worker-{i}.pid').read_text().strip() for i in range(1,5)]}
for q in ('queue','system_stats'):
    with urllib.request.urlopen(base+'/'+q,timeout=8) as f:
        val=json.load(f)
    if q=='queue': result['idle']=not (val['queue_running'] or val['queue_pending'])
    else: result['free_vram']=[d['vram_free'] for d in val['devices']]
print(json.dumps(result))'''
    argv=[*high.prior.masked.ssh_argv(),shlex.join(['python3','-c',script])]
    out=subprocess.run(argv,text=True,capture_output=True,timeout=24,check=True)
    return json.loads(out.stdout)


def safe_vae(operation,source,out,pids):
    now=worker_state()
    if (not now['idle'] or len(now['free_vram'])!=2 or min(now['free_vram'])<44*(1024**3)
            or now['resident_pids']!=pids):
        raise RuntimeError('Research worker 2 memory/queue/process checks did not pass')
    result,record=ref.vae_job(operation,source,out,2)
    return result,record,now['free_vram']


def save_latent(path,value):
    if value.shape!=high.LATENT_SHAPE or not np.isfinite(value).all():
        raise ValueError('Invalid 576×384 VAE latent')
    value=np.ascontiguousarray(value,dtype='<f4')
    meta={'latent_format_version_0':{'dtype':'F32','shape':[0],'data_offsets':[0,0]},
          'latent_tensor':{'dtype':'F32','shape':list(value.shape),'data_offsets':[0,value.nbytes]}}
    data=json.dumps(meta,separators=(',',':')).encode()
    data+=b' '*(-len(data)%8)
    high.prior.masked.save(path,struct.pack('<Q',len(data))+data+value.tobytes())


def prepare_reference(path,out):
    rgba=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',
        f'scale={high.W}:{high.H}:flags=lanczos','-frames:v',str(high.N),'-an','-f','rawvideo','-pix_fmt','rgb24','-'],timeout=40)
    video=np.frombuffer(rgba,np.uint8).reshape(high.N,high.H,high.W,3)
    high.output(out,video,0,tail=14)


def run(out,inputs,gain):
    out.mkdir(parents=True,exist_ok=True)
    old=high.WORK
    source=json.loads((inputs/'receipt.json').read_bytes())
    before=json.loads((old/'lineage.json').read_bytes())
    native=json.loads((old/'native.json').read_bytes())
    ref_files={'coated':inputs/'coated.mp4','warm':inputs/'warm.mp4'}
    expected={old/'native.json':before['native_sample_receipt_sha256'],old/'red.mp4':before['selected_picture_sha256'],
              old/'edited.latent':native['output_sha256']['latent'],inputs/'masks.npz':source['pre_encode_mask_sha256'],
              old/'paired-decode/hero.mp4':before['native_original_decode']['output_sha256'],
              old/'initial/hero.mp4':before['native_control_decode']['output_sha256'],
              **{path:source['reference_sha256s'][name] for name,path in ref_files.items()}}
    if (source['master_sha256']!=before['master_sha256'] or source['h3_direct_used_as_input']
            or any(ref.digest(p)!=c for p,c in expected.items())):
        raise ValueError('Warm references or native sample do not match their independent receipts')
    replay=out/'replay'; replay.mkdir(exist_ok=True)
    _,start,matte,locked,_,_,_=high.setup(replay,high.COATED)
    if ref.digest(replay/'padded-input.mp4')!=before['native_vae_encode']['input_sha256']:
        raise ValueError('The native sample cannot be reconstructed from the frozen RGB source')
    from_native=high.read(old/'paired-decode/hero.mp4').astype(np.float32)
    baseline=high.read(old/'initial/hero.mp4').astype(np.float32)
    flow=high.ResizedFlow(ref.flow_maps(ref.read_rgb(high.prior.base.MASTER)))
    original=high.prior.base.compose(start,ref.stabilize_difference(from_native-baseline,matte,flow),matte)
    control=out/'control.mp4'
    high.output(control,original,10)
    if ref.digest(control)!=before['selected_picture_sha256']:
        raise ValueError('Native 576×384 final pixels do not replay bit-exactly')
    with np.load(inputs/'masks.npz',allow_pickle=False) as fields:
        fog=fields['shoulder_warm'].astype(np.float32)
    if fog.shape!=(144,256,384) or not np.isfinite(fog).all():
        raise ValueError('Unexpected tracked shoulder support')
    shoulder=np.stack([cv2.resize(cv2.GaussianBlur(g,(0,0),1.2),(high.W,high.H),interpolation=cv2.INTER_LINEAR) for g in fog])
    shade=np.clip(4.1*shoulder,0.,1.)*np.clip(1.8*matte,0.,1.)
    times=[min(143,17*(idx//5)+4*(idx%5)) for idx in range(47)]
    coarse=np.stack([cv2.resize(shade[i],(high.W//16,high.H//16),interpolation=cv2.INTER_AREA) for i in times])
    gate=np.clip(2.5*coarse,0.,1.)[None,None]
    if not np.any(gate>0) or np.any(shade[locked]>0):
        raise ValueError('Shoulder-only direction has an empty scope or intersects a protected panel')
    worker=worker_state()
    codes,encodes={},{}
    budgets={}
    for key,old_path in ref_files.items():
        target=out/f'{key}-576.mp4'
        prepare_reference(old_path,target)
        code,encodes[key],budgets[key]=safe_vae('encode',target,out/key,worker['resident_pids'])
        codes[key]=high.prior.masked.read_tensor(code)
        if codes[key].shape!=high.LATENT_SHAPE:
            raise ValueError(f'Warm reference emitted unexpected input shape {codes[key].shape}')
        print(f'{key} native {high.TAG} encode: {encodes[key]["seconds"]:.3f}s',flush=True)
    anchor=high.prior.masked.read_tensor(old/'edited.latent')
    edited=anchor+np.float32(gain)*gate*(codes['warm']-codes['coated'])
    fixed=np.broadcast_to(gate==0,anchor.shape)
    if not np.array_equal(edited[fixed],anchor[fixed]):
        raise ValueError('Warm highlight escaped the shoulder cells')
    latent=out/'edited.latent'
    save_latent(latent,edited)
    raw,decode,budgets['decode']=safe_vae('decode',latent,out/'paired-decode',worker['resident_pids'])
    after=high.prior.base.compose(original,ref.stabilize_difference(high.read(raw).astype(np.float32)-from_native,shade,flow),shade)
    output=out/'red.mp4'
    high.output(output,after,10)
    checks=high.examine(out,original,after,shade,locked, control_title='Native H3 before shoulder edit',
                        candidate_title='Native H3 with warmer shoulder')
    peak=shoulder[134]>.30
    check_before,check_after=high.read(control)[134].astype(np.float32),high.read(output)[134].astype(np.float32)
    warm=lambda x: x[...,1]-x[...,2]
    checks['frame_134_strong_shoulder_pixels']=int(peak.sum())
    checks['frame_134_source_warmth_green_minus_blue_median_before']=float(np.median(warm(check_before)[peak]))
    checks['frame_134_source_warmth_green_minus_blue_median_after']=float(np.median(warm(check_after)[peak]))
    final_pid_match=worker_state()['resident_pids']==worker['resident_pids']
    if not final_pid_match:
        raise RuntimeError('The resident process fingerprint changed during research')
    ref.dump(out/'lineage.json',{'route':'native_highres_warm_ridge_quantized_h3_delta',
          'master_sha256':before['master_sha256'],'shoulder_gain':gain,'original_native_lineage_sha256':ref.digest(old/'lineage.json'),
          'native_video_latent_sha256':ref.digest(old/'edited.latent'),'warm_source_receipt_sha256':ref.digest(inputs/'receipt.json'),
          'prior_native_lora':before['native_lora'],'rank_three_backbone_projection':before['backbone_coated_weight_intervention'],
          'new_original_vae_encodes':encodes,'new_original_vae_decode':decode,'preflight_free_vram':budgets,
          'verified_media_geometry':{f:high.clock(out/f) for f in ('control.mp4','red.mp4')},
          'reference_direction_latent_sha256':ref.digest(latent),'resized_control_sha256':ref.digest(control),
          'selected_picture_sha256':ref.digest(output),'h3_direct_used_as_input':False,'new_text_to_video_calls':0,
          'new_main_model_steps':0,'resident_processes_unchanged':final_pid_match,'checks':checks})
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--inputs',type=Path,default=TARGETS)
    ap.add_argument('--gain',type=float,default=.68)
    args=ap.parse_args()
    if not 0.<args.gain<=.90:
        ap.error('The focused shoulder test allows 0 < gain ≤ .90')
    cv2.setNumThreads(2)
    run(args.out.resolve(),args.inputs.resolve(),args.gain)
