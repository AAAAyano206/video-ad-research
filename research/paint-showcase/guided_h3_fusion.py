"""Apply recorded native FL2VA highlight residuals to the rank-three coated route."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import guided_h3 as guided

ref, base = guided.ref, guided.base
ROOT = guided.ROOT
RUN = ROOT/'.runtime/paint-showcase'


def load(path):
    return json.loads(path.read_bytes())


def run(out,sampler,backbone,gains):
    out.mkdir(parents=True,exist_ok=True)
    source, prior = guided.frozen_input()
    native = load(sampler/'lineage.json')
    receipt = load(sampler/'receipt.json')
    donor = load(backbone/'lineage.json')
    expected = {sampler/'receipt.json':native['sampler_receipt_sha256'],
                sampler/'edited.latent':receipt['output_sha256']['latent'],
                backbone/'edited.latent':donor['edited_latent_sha256'],
                backbone/'hero.mp4':donor['decode']['output_sha256'],
                backbone/'red.mp4':donor['selected_picture_sha256'],
                RUN/'material-source/receipt.json':donor['inputs_receipt_sha256']}
    if (native['base_latent_sha256']!=source['video_latent_sha256']
            or donor['prior_latent_sha256']!=source['video_latent_sha256']
            or donor['weight_intervention']['rank']!=3
            or any(ref.digest(path)!=value for path,value in expected.items())):
        raise ValueError('Both latent runs must share the checked base and the recorded rank-three material patch')
    frames,_,_,guard,paint,flows = base.state()
    with np.load(RUN/'material-source/masks.npz',allow_pickle=False) as shape:
        projected = shape['paint'].astype(np.float32)
    matte = np.minimum(projected,np.minimum(1.,1.8*paint))*(1.-ref.smoothstep(guard,.035,.58))
    inherited_alpha = np.clip(1.40*matte,0,1)
    backbone_decoded = ref.read_rgb(backbone/'hero.mp4').astype(np.float32)
    previous = ref.read_rgb(guided.START/'hero.mp4').astype(np.float32)
    inherited = base.compose(prior,ref.stabilize_difference(backbone_decoded-previous,matte,flows),inherited_alpha)
    previous_check = out/'material-replayed.mp4'
    ref.encode(previous_check,inherited)
    if ref.digest(previous_check)!=donor['selected_picture_sha256']:
        raise ValueError('Backbone pre-encoding RGB did not replay exactly')
    _,_,hood,shoulder,*_ = guided.masked.source_state()
    with np.load(sampler.parent/'guided-fields.npz',allow_pickle=False) as fields:
        scope = fields['alpha'].astype(np.float32)
        mask = fields['latent_mask'].astype(np.float32)/255
        rear = fields['rear_guard']>0
    painted = scope*np.minimum(1.,1.32*np.maximum(.73*hood,shoulder))
    # The H3 latent residue is already spatially masked. Its second mask keeps
    # this addition on the hood/shoulder, leaving the diffuse palette alone.
    latent = ref.latent_mask(painted)*mask[None,None]
    base_h3 = guided.masked.read_latent(guided.START/'edited.latent')
    stock = guided.masked.read_tensor(sampler/'edited.latent')
    material = guided.masked.read_latent(backbone/'edited.latent')
    for gain in gains:
        variant = out/f'mix-{int(gain*100)}'
        variant.mkdir(exist_ok=True)
        mixed = material+np.float32(gain)*latent*(stock-base_h3)
        if np.any(mixed[np.broadcast_to(latent==0,mixed.shape)]!=material[np.broadcast_to(latent==0,mixed.shape)]):
            raise ValueError('H3 residual escaped a locked latent region')
        code = variant/'edited.latent'
        ref.save_latent(code,mixed)
        decoded, proof = ref.vae_job('decode',code,variant,2)
        decoded_difference = ref.read_rgb(decoded).astype(np.float32)-backbone_decoded
        measured = ref.stabilize_difference(decoded_difference,painted,flows)
        result = base.compose(inherited,measured,np.clip(1.35*painted,0.,1.))
        if np.any(result[rear]!=inherited[rear]) or np.any(result[painted==0]!=inherited[painted==0]):
            raise ValueError('Native reflection changed a retained structural pixel')
        target = variant/'red.mp4'
        ref.encode(target,result)
        ref.dump(variant/'lineage.json',{'route':'rank_three_coated_base_with_native_fl2va_guide_reflections',
            'master_sha256':source['master_sha256'],'coated_lineage_sha256':ref.digest(backbone/'lineage.json'),
            'guided_lineage_sha256':ref.digest(sampler/'lineage.json'),'coated_weight_intervention':donor['weight_intervention'],
            'native_model_steps':native['main_model_steps'],'native_model_lora':native['weight_intervention_turbo_lora_strength'],
            'real_native_reflection_gain':gain,'input_latents_sha256':[ref.digest(x) for x in
                (guided.START/'edited.latent',sampler/'edited.latent',backbone/'edited.latent')],
            'original_vae_decode':proof,'production_weight_written':False,'video_latent_sha256':ref.digest(code),
            'h3_direct_used_as_input':False,'fused_pixels_outside_matte_changed':0,
            'selected_picture_sha256':ref.digest(target)})
        print(f'mix {gain}: {target}',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=guided.WORK/'fusion')
    parser.add_argument('--sampler',type=Path,default=guided.WORK/'coated-set/guided')
    parser.add_argument('--backbone',type=Path,default=RUN/'material/coated_weight')
    parser.add_argument('--gain',type=float,action='append')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    gains = args.gain or [.52]
    if any(not .1<=x<=.9 for x in gains):
        parser.error('reflection gain must be in 0.1–0.9')
    run(args.out,args.sampler,args.backbone,gains)
