"""Submit and verify the two controlled original H3 paint-only denoising runs."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'h3-live-studio'),str(ROOT/'research/paint-realism-review')]
from engine.modelarts import save, ssh_argv
from engine.latent_ad_batch import read_latent, sha
from material_transfer import MASTER, source_state
from refine import MASTER_SHA256, PAINT_KEYS, smoothstep

RUN = ROOT/'.runtime/paint-physics-ab/masked'
BASE = ROOT/'.runtime/paint-realism-review/reflection-transfer'
REMOTE = HERE/'masked_h3_remote.py'
SHAPE = [1,24,47,16,24]
PROMPT = (
    'Six-second live-action automotive commercial, the same deep burgundy red metallic sports coupe, '
    'same coastal scene and locked existing motion. Natural optical clearcoat, one narrow warm guardrail '
    'reflection following the shoulder and bending across the front fender into the door, a broad soft cool '
    'sky reflection curving over the hood, separate darker cool reflected road at the lower door. '
    'Keep existing bumper, hood folds, side contours, wheels, lamps, windows, mirror, driver, ground, '
    'shadow and perspective. Continuous, realistic polished car paint with restrained sheen, no text.'
)


def temporal_cells(scope):
    # VAE encoder evaluates each independent 17-frame chunk into five latent
    # positions, retaining the first 47. Track centers in 0,4,8,12,16 order.
    slots = range(47)
    frames = [min(143,17*(idx//5)+4*(idx%5)) for idx in slots]
    low=np.stack([cv2.resize(scope[idx],(24,16),interpolation=cv2.INTER_AREA) for idx in frames])
    return np.rint(np.clip(smoothstep(low,.19,.62),0,1)*255).astype(np.uint8), frames


def decoded_mask(path):
    return subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-'],
                          check=True,capture_output=True,timeout=12).stdout


def matte(out):
    frames, coverage, hood, shoulder, door, car, core, detail, mask_hashes = source_state()
    if sha(MASTER.read_bytes()) != MASTER_SHA256 or frames.shape != (144,256,384,3):
        raise ValueError('Unexpected master')
    broad = smoothstep(np.maximum.reduce((hood,shoulder,door)), .13, .62)
    protected = 1.-smoothstep(core,.05,.35)
    narrow_edges = np.maximum.reduce([detail[key] for key in PAINT_KEYS])
    scope = coverage * broad * car * protected * (1.-smoothstep(narrow_edges,.08,.48))
    mask, source_frames = temporal_cells(scope)
    if not np.any(mask==0) or not np.any(mask>=190):
        raise ValueError('Mask has no locked region or no paint interior')
    path=out/'tracked-paint-mask.mkv'
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','gray','-video_size','24x16','-framerate','24',
             '-i','-','-an','-c:v','ffv1','-color_range','pc','-pix_fmt','gray',str(path)]
    if not path.is_file():
        subprocess.run(command,input=mask.tobytes(),check=True,timeout=12)
    rgb=decoded_mask(path)
    decoded=np.frombuffer(rgb,np.uint8).reshape(47,16,24,3)
    if not np.all(decoded==mask[...,None]):
        raise ArithmeticError('The serialized mask did not roundtrip byte-exact in RGB')
    np.savez_compressed(out/'tracked-paint-fields.npz',alpha=scope.astype(np.float32), latent_mask=mask)
    meta={'master_sha256':MASTER_SHA256,'source_detail_masks_sha256':mask_hashes,
          'source_frame_indices':source_frames,'source_fields_sha256':sha((out/'tracked-paint-fields.npz').read_bytes()),
          'matte_rgb_roundtrip_exact':True,'decoded_rgb_sha256':sha(rgb), 'mkv_sha256':sha(path.read_bytes()),'matte_shape':[47,16,24],
          'latent_nonzero_cells':int(np.count_nonzero(mask)), 'latent_full_strength_cells':int(np.count_nonzero(mask==255)),
          'latent_total_cells':mask.size,'pixel_region_frames':len(frames)}
    (out/'mask-receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
    return path,mask,meta


def read_tensor(path):
    data=path.read_bytes(); start=8+struct.unpack_from('<Q',data)[0]
    tensor=json.loads(data[8:start])['latent_tensor']
    if tensor['dtype'] not in ('F32','F16'):
        raise ValueError(f'Unexpected output dtype: {tensor["dtype"]}')
    dtype='<f4' if tensor['dtype']=='F32' else '<f2'
    a,b=tensor['data_offsets']
    return np.frombuffer(data[start+a:start+b],dtype=dtype).reshape(tensor['shape']).astype(np.float32,copy=False)


def run_case(out, label, skip, worker, seed, source_latent, mask_path, mask, mask_meta):
    folder=out/label
    folder.mkdir(exist_ok=True)
    latent=read_latent(source_latent)
    source=source_latent.read_bytes()
    captured=folder/'input-mask.mkv'
    if not captured.is_file():
        save(captured,mask_path.read_bytes())
    signed_mask=captured.read_bytes()
    if sha(decoded_mask(captured))!=mask_meta['decoded_rgb_sha256']:
        raise ValueError('Archived input mask differs from the requested source matte')
    mask_meta={**mask_meta,'mkv_sha256':sha(signed_mask)}
    request={'latent':base64.b64encode(source).decode(),'mask':base64.b64encode(signed_mask).decode(),
             'worker':worker,'seed':seed,'skip':skip,'prompt':PROMPT}
    bootstrap='import sys,json;x=json.load(sys.stdin);n={};exec(compile(x["code"],"masked_h3_remote.py","exec"),n);print(json.dumps(n["process"](x["request"])))'
    proc=subprocess.run([*ssh_argv(),shlex.join(['python3','-c',bootstrap])],
                        input=json.dumps({'code':REMOTE.read_text(),'request':request}),text=True,capture_output=True,timeout=240)
    if proc.returncode:
        save(folder/'ssh-error.txt',proc.stderr.encode())
        raise RuntimeError(f'{label} failed, see {folder/"ssh-error.txt"}')
    result=json.loads(proc.stdout)
    receipt=result['receipt'] | {'experiment_label':label,'matte':mask_meta,'master_sha256':MASTER_SHA256}
    if receipt['status']!='ok':
        save(folder/'error.json',receipt)
        raise RuntimeError(f'{label} graph failed: {receipt["errors"]}')
    if (receipt['latent_sha256']!=sha(source) or receipt['mask_sha256']!=sha(signed_mask)
            or receipt['seed']!=seed or receipt['worker']!=worker or receipt['skipped_sigmas']!=skip):
        raise ValueError('Remote run is not bound to the requested source, matte and schedule')
    outputs={'video':'hero.mp4','latent':'edited.latent','audio_latent':'audio.latent'}
    for typ,name in outputs.items():
        data=base64.b64decode(result['assets'][typ],validate=True)
        if sha(data)!=receipt['output_sha256'][typ]:
            raise ValueError(f'{typ} transport checksum mismatch')
        save(folder/name,data)
    changed=read_tensor(folder/'edited.latent')
    audio=read_tensor(folder/'audio.latent')
    if list(changed.shape)!=SHAPE or audio.shape!=(1,32,2,263) or not np.isfinite(changed).all():
        raise ValueError('Invalid sampled AV dimensions or nonfinite values')
    outside=np.abs(changed-latent)[np.broadcast_to(mask[None,None]==0,changed.shape)]
    inside=np.abs(changed-latent)[np.broadcast_to(mask[None,None]>0,changed.shape)]
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
                'stream=codec_type,width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(folder/'hero.mp4')],timeout=20))
    streams=info['streams']
    video=streams[0]
    if (len(streams)!=1 or (video['width'],video['height'],video['r_frame_rate'],video['nb_read_frames'])!=(384,256,'24/1','144')
            or abs(float(video['duration'])-6.0)>1e-5):
        raise ValueError(f'Unexpected decoded clock: {info}')
    receipt['verification']={'protected_video_latent_max_abs_error':float(outside.max()),
                             'protected_video_latent_nonzero_error_count':int(np.count_nonzero(outside)),
                             'paint_latent_change_mean_abs':float(inside.mean()),'paint_latent_change_max_abs':float(inside.max()),
                             'synthetic_audio_latent_max_abs':float(np.abs(audio).max()),'decoded':video}
    save(folder/'receipt.json',receipt)
    if outside.max()>1e-5 or np.abs(audio).max()>1e-5 or inside.mean()<=1e-4:
        raise ArithmeticError(f'{label} did not preserve the hard mask or did not edit paint')
    print(f'{label}: {receipt["seconds"]} s, {receipt["actual_main_model_steps"]} steps, protected latent max {outside.max():.5g}, paint mean change {inside.mean():.5g}, audio max {np.abs(audio).max():.5g}',flush=True)
    return receipt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=RUN)
    ap.add_argument('--initial-latent',type=Path,default=BASE/'edited.latent')
    ap.add_argument('--worker',choices=(2,3),type=int,default=2)
    ap.add_argument('--case',choices=('weak','moderate','both'),default='both')
    ap.add_argument('--seed',type=int,default=778307403)
    ap.add_argument('--mask-only',action='store_true')
    args=ap.parse_args()
    out=args.out.resolve(); out.mkdir(exist_ok=True,parents=True)
    mask_path,mask,meta=matte(out)
    if args.mask_only:
        print(json.dumps(meta,indent=2)); return
    labels=[('weak',2),('moderate',1)]
    for label,skip in labels:
        if args.case in (label,'both'):
            run_case(out,label,skip,args.worker,args.seed,args.initial_latent.resolve(),mask_path,mask,meta)


if __name__=='__main__':
    main()
