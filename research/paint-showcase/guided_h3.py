"""Run source-anchored H3 FL2VA paint reconstruction on the existing edited latent."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research/paint-physics-ab'),str(ROOT/'research/paint-retake')]
import masked_h3 as masked
import base
from parts import ANCHORS, component, local_grid

ref = base.ref
WORK = ROOT/'.runtime/paint-showcase/guided'
START = ROOT/'.runtime/paint-b-band/trials/temporal'
START_RECEIPT = ROOT/'research/paint-b-band/evidence/trials/temporal.json'
STRUCTURE = ROOT/'research/fresh100/structure-evidence/master-structure.json'
PROMPT = (
    'Live-action luxury automobile spot. Existing continuous seaside tracking shot with the exact same '
    'low smooth burgundy-red sports coupe and original contours. Moody rich ruby wine metallic lacquer, '
    'broad blue-grey sky reflected across the curved hood, thin warm glint following the real fender and '
    'shoulder, clean uninterrupted smooth door sheet metal and deep red translucent lower side panel. '
    'Preserve original wheels, closed glass, driver, lamps, mirrors, body shape, shadows and camera motion. '
    'Natural optical reflections, gentle highlight roll-off, clean polished continuous painted surfaces.'
)
CASES = {'guided':(True,.88,2),'unanchored':(False,.88,2),'stock':(True,1.,2),'deep':(True,.88,1)}


def frozen_input():
    proof = json.loads(START_RECEIPT.read_bytes())
    expected = {START/'lineage.json':ref.digest(START_RECEIPT),
                START/'edited.latent':proof['video_latent_sha256'],
                START/'hero.mp4':proof['decode']['output_sha256'],
                START/'red.mp4':proof['selected_picture_sha256'],base.MASTER:proof['master_sha256']}
    if not all(ref.digest(path)==digest for path,digest in expected.items()):
        raise ValueError('Editing source differs from the verified previous red trial')
    picture = np.load(START/'picture.npy',allow_pickle=False)
    if picture.shape!=(144,256,384,3) or picture.dtype!=np.uint8:
        raise ValueError('Unexpected frozen RGB shape')
    return proof,picture


def paint_guard(frames, coverage, hood, shoulder, door, car, core, detail):
    boxes = json.loads(STRUCTURE.read_bytes())['frame_observations']
    broad = ref.smoothstep(np.maximum.reduce((hood,shoulder,door)),.12,.62)
    protected = 1.-ref.smoothstep(core,.05,.35)
    detail_edge = np.maximum.reduce([detail[key] for key in masked.PAINT_KEYS])
    scope = coverage*broad*car*protected*(1.-ref.smoothstep(detail_edge,.08,.48))
    rear = np.empty(scope.shape,dtype=np.uint8)
    for i,box in enumerate(boxes):
        x,y = local_grid(frames.shape[1:3],box['track_box'])
        wheel = component(ANCHORS,2,i)
        # The earlier unanchored H3 sample put a second black intake immediately
        # in front of the rear arch. Lock the traced uninterrupted side panel.
        strip = ((x>=wheel[0]+wheel[2]*.70)&(x<=wheel[0]+wheel[2]+.152)&(y>=.44)&(y<=.80)&car[i])
        rear[i] = strip
        keep = 1.-ref.gaussian(cv2.dilate(strip.astype(np.float32),np.ones((3,3),np.uint8)),1.25)
        scope[i] *= np.where(strip,0.,keep)
    return np.clip(scope,0.,1.).astype(np.float32),rear


def guides(out,picture,silver,scope,hood,shoulder,coated):
    paths = []
    for i,label in ((0,'first'),(143,'last')):
        reference = picture[i].astype(np.float32)
        silver_y = silver[i].astype(np.float32)@ref.LUMA
        shine = ref.smoothstep(silver_y,83.,153.)*hood[i]
        warm = ref.smoothstep(silver_y-ref.gaussian(silver_y,2.6),1.5,19.)*shoulder[i]
        spec = shine[...,None]*np.array([[-5.,3.,14.]],np.float32)
        spec += warm[...,None]*np.array([[10.,5.,-.5]],np.float32)
        # Optical cues come from the silver frames. Outside the tracked paint,
        # each guide has the existing red frame's exact authored geometry.
        delta = spec if coated is None else coated[i].astype(np.float32)-reference
        guided = base.compose(reference,delta,scope[i])
        path = out/f'{label}.png'
        Image.fromarray(guided).save(path,compress_level=5)
        paths.append(path)
    return paths


def prepare(out,picture,coated_path):
    frames,coverage,hood,shoulder,door,car,core,detail,hashes = masked.source_state()
    scope,rear = paint_guard(frames,coverage,hood,shoulder,door,car,core,detail)
    mask,cells = masked.temporal_cells(scope)
    if not np.any(mask==0) or not np.any(mask>=190):
        raise ValueError('The tracked paint mask has no hard lock or bright core')
    coated = None
    target_sha = None
    if coated_path is not None:
        report = json.loads((coated_path.parent/'receipt.json').read_bytes())
        target_sha = ref.digest(coated_path)
        if (target_sha!=report['reference_sha256s'][coated_path.stem]
                or report['master_sha256']!=ref.digest(base.MASTER) or report['h3_direct_used_as_input']):
            raise ValueError('Supplied keyframes must use the same physical source, without a direct-H3 input')
        data = subprocess.check_output(['ffmpeg','-v','error','-i',str(coated_path),'-frames:v','144','-an',
                                        '-f','rawvideo','-pix_fmt','rgb24','-'],timeout=30)
        coated = np.frombuffer(data,np.uint8).reshape(picture.shape)
    paths = guides(out,picture,frames,scope,hood,shoulder,coated)
    fp = out/'guided-mask.mkv'
    if not fp.is_file():
        subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','gray','-video_size','24x16',
                        '-framerate','24','-i','-','-an','-c:v','ffv1','-color_range','pc','-pix_fmt','gray',str(fp)],
                       input=mask.tobytes(),check=True,timeout=14)
    binary = masked.decoded_mask(fp)
    if not np.array_equal(np.frombuffer(binary,np.uint8).reshape(47,16,24,3),np.broadcast_to(mask[...,None],(47,16,24,3))):
        raise ValueError('The saved noise mask differs from the tracked mask')
    fields = out/'guided-fields.npz'
    np.savez_compressed(fields,alpha=scope,rear_guard=rear,latent_mask=mask)
    ref.dump(out/'guides.json',{'keyframes':[0,143],'model_keyframes':[0,157],
        'anchors_sha256':[ref.digest(path) for path in paths],'coated_source_sha256':target_sha,'detail_mask_sha256':hashes,
        'master_sha256':ref.digest(base.MASTER),'tracked_fields_sha256':ref.digest(fields),
        'mask_sha256':ref.digest(fp),'source_slots':cells,'active_spatial_temporal_cells':int(np.count_nonzero(mask)),
        'guard_occupied_pixels':int(np.count_nonzero(rear))})
    return frames,scope,rear,mask,paths,fp


def sample(case,out,mask_path,paths,seed):
    guided,lora,skip = CASES[case]
    request = {'latent':base64.b64encode((START/'edited.latent').read_bytes()).decode(),
               'mask':base64.b64encode(mask_path.read_bytes()).decode(),'worker':2,'seed':seed,'skip':skip,
               'prompt':PROMPT,'lora_strength':lora,
               'anchors':[base64.b64encode(p.read_bytes()).decode() for p in paths] if guided else []}
    bootstrap = ('import sys,json;x=json.load(sys.stdin);n={};'
                 'exec(compile(x["core"],"masked_h3_remote.py","exec"),n);'
                 'exec(compile(x["adapter"],"guided_h3_remote.py","exec"),n);'
                 'print(json.dumps(n["guided_process"](x["request"])))')
    response = subprocess.run([*masked.ssh_argv(),shlex.join(['python3','-c',bootstrap])],
        input=json.dumps({'core':masked.REMOTE.read_text(),'adapter':(HERE/'guided_h3_remote.py').read_text(),'request':request}),
        capture_output=True,text=True,timeout=260)
    if response.returncode:
        (out/'ssh-error.txt').write_text(response.stderr)
        raise RuntimeError(f'Original H3 worker return code {response.returncode}')
    envelope = json.loads(response.stdout)
    proof = envelope['receipt']
    if proof['status']!='ok':
        ref.dump(out/'graph-error.json',proof)
        raise RuntimeError(f'Original H3 graph: {proof["errors"]}')
    if (proof['worker']!=2 or proof['seed']!=seed or proof['skipped_sigmas']!=skip
            or not proof['processes_unchanged'] or proof['latent_sha256']!=ref.digest(START/'edited.latent')
            or proof['mask_sha256']!=ref.digest(mask_path) or proof['guidance']['lora_strength']!=lora
            or proof['guidance']['anchors_sha256']!=([ref.digest(p) for p in paths] if guided else [])):
        raise ValueError('The actual job is not bound to the planned source')
    for name,file in (('video','hero.mp4'),('latent','edited.latent'),('audio_latent','audio.latent')):
        content = base64.b64decode(envelope['assets'][name],validate=True)
        if masked.sha(content)!=proof['output_sha256'][name]:
            raise ValueError('Downloaded bytes do not match H3 output')
        masked.save(out/file,content)
    ref.dump(out/'receipt.json',proof)
    return proof


def composite(out,picture,frames,scope,rear,mask,proof,history):
    edited = masked.read_tensor(out/'edited.latent')
    original = masked.read_latent(START/'edited.latent')
    locked = np.broadcast_to(mask[None,None]==0,edited.shape)
    outside = float(np.max(np.abs(edited[locked]-original[locked])))
    audio = float(np.max(np.abs(masked.read_tensor(out/'audio.latent'))))
    if list(edited.shape)!=masked.SHAPE or outside>1e-5 or audio>1e-5:
        raise ValueError('The latent video/audio locks did not hold')
    decoded, receipt = ref.vae_job('decode',out/'edited.latent',out/'paired-decode',2)
    delta = ref.read_rgb(decoded).astype(np.float32)-ref.read_rgb(START/'hero.mp4')
    field = ref.stabilize_difference(delta,scope,ref.flow_maps(frames))
    candidate = base.compose(picture,field,scope)
    guard = rear>0
    assert not np.any(candidate[guard]!=picture[guard])
    result = out/'red.mp4'
    ref.encode(result,candidate)
    ref.dump(out/'lineage.json',{'method':'same_shot_h3_fl2va_masked_latent_redraw',
        'master_sha256':ref.digest(base.MASTER),'previous_trial_sha256':ref.digest(START_RECEIPT),
        'base_latent_sha256':ref.digest(START/'edited.latent'),'previous_picture_sha256':history['selected_picture_sha256'],
        'sampler_receipt_sha256':ref.digest(out/'receipt.json'),'decoded_stock_vae':receipt,
        'guided_anchor_sha256':proof['guidance']['anchors_sha256'],'base_vae_rank_one':history['frozen_prior_projection'],
        'weight_intervention_turbo_lora_strength':proof['guidance']['lora_strength'],
        'main_model_steps':proof['actual_main_model_steps'],'video_latent_outside_max_abs':outside,
        'locked_audio_latent_max_abs':audio,'rear_panel_rgb_changed_before_encoding':0,
        'outside_paint_rgb_changed_before_encoding':0,'selected_picture_sha256':ref.digest(result)})
    return candidate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=WORK)
    ap.add_argument('--case',choices=tuple(CASES),action='append')
    ap.add_argument('--seed',type=int,default=778307403)
    ap.add_argument('--coated-source',type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    history,picture = frozen_input()
    frames,scope,rear,mask,anchors,mask_path = prepare(args.out,picture,args.coated_source)
    for case in args.case or ['guided']:
        out = args.out/case
        out.mkdir(exist_ok=True)
        proof = sample(case,out,mask_path,anchors,args.seed)
        print(f"{case}: native FL2VA steps={proof['actual_main_model_steps']}, {proof['seconds']}s",flush=True)
        composite(out,picture,frames,scope,rear,mask,proof,history)
        print(f'{case}: tracked composite {out/"red.mp4"}',flush=True)


if __name__=='__main__':
    main()
