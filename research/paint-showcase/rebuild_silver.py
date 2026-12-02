"""Rebuild red paint from the original silver latent instead of a prior red edit."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from material_latent import WORK, base, intervention, load, ref

CASES = {'silver_wine':('coated',.91,1.12),'silver_soft':('soft',.92,1.11),
         'silver_wine_full':('coated',1.06,1.38)}


def run(out, worker):
    out.mkdir(parents=True,exist_ok=True)
    inputs = WORK/'material-source'
    materials = WORK/'material'
    source = load(inputs/'receipt.json')
    run = load(materials/'summary.json')
    if (source['master_sha256']!=ref.digest(base.MASTER) or run['inputs_receipt_sha256']!=ref.digest(inputs/'receipt.json')
            or source['pre_encode_mask_sha256']!=ref.digest(inputs/'masks.npz')):
        raise ValueError('Material targets or original silver master have changed')
    frames,_,_,guard,paint,flows = base.state()
    with np.load(inputs/'masks.npz',allow_pickle=False) as data:
        provided = data['paint'].astype(np.float32)
    scope = np.minimum(provided,np.minimum(1.,1.9*paint))*(1.-ref.smoothstep(guard,.035,.58))
    control = out/'silver-padded.mp4'
    ref.write_reference(control,frames)
    silver, encode = ref.vae_job('encode',control,out/'silver',worker)
    initial = ref.read_latent(silver)
    decoded, decode = ref.vae_job('decode',silver,out/'silver',worker)
    unpainted = ref.read_rgb(decoded).astype(np.float32)
    codes = {}
    for name in ('coated','soft'):
        target = materials/'encode'/name/'code.latent'
        if ref.digest(target)!=run['encodes'][name]['output_sha256']:
            raise ValueError('A source-coated latent has changed')
        codes[name] = ref.read_latent(target)
    layer = ref.projection(ref.PREVIOUS/'tight')
    for name,(material,gain,pixel_gain) in CASES.items():
        folder = out/name
        folder.mkdir(exist_ok=True)
        gate = np.clip(3.30*ref.latent_mask(scope),0,1)
        desired = codes[material]
        edited = initial+np.float32(gain)*gate*(desired-initial)
        edited, repair = intervention(edited,desired,gate,layer)
        guard_latent = np.broadcast_to(gate==0,edited.shape)
        if not np.array_equal(edited[guard_latent],initial[guard_latent]):
            raise ValueError('Unpainted latent cells were changed')
        data = folder/'edited.latent'
        ref.save_latent(data,edited)
        raw,receipt = ref.vae_job('decode',data,folder,worker)
        delta = ref.read_rgb(raw).astype(np.float32)-unpainted
        alpha = np.clip(pixel_gain*scope,0,1)
        candidate = base.compose(frames,ref.stabilize_difference(delta,scope,flows),alpha)
        video = folder/'red.mp4'
        ref.encode(video,candidate)
        ref.dump(folder/'lineage.json',{'case':name,'master_sha256':ref.digest(base.MASTER),'source_vae_encode':encode,
              'source_vae_decode':decode,'material_vae_encode':run['encodes'][material],
              'reference_recipe_sha256':ref.digest(inputs/'receipt.json'),'master_latent_edit_gain':gain,
              'weight_intervention':repair,'intervention_decode':receipt,'edited_latent_sha256':ref.digest(data),
              'before_mask_pixels_changed':0,'outside_mask_pixels_changed_before_encoding':0,
              'new_main_model_calls':0,'selected_picture_sha256':ref.digest(video)})
        print(name,receipt['seconds'],repair['heldout_activation_rmse_before'],repair['heldout_activation_rmse_after'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'silver')
    parser.add_argument('--worker',type=int,choices=(2,3,4),default=4)
    args = parser.parse_args()
    run(args.out.resolve(),args.worker)
