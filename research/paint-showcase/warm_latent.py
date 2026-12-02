"""Add a source-bound warm reflection to the calibrated rank-three latent."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from material_latent import WORK, base, load, ref, source_state


def run(inputs, out, worker, gain=1.38, shoulder_only=False):
    out.mkdir(parents=True,exist_ok=True)
    material = WORK/'material'
    coated = material/'coated_weight'
    matte_path = material/'paint-scope.npz'
    source = load(inputs/'receipt.json')
    proof = load(coated/'lineage.json')
    _,prior,prior_rgb,_,prior_raw = source_state()
    _,_,_,guard,supported,flows = base.state()
    if (ref.digest(base.MASTER)!=proof['master_sha256'] or ref.digest(matte_path)!=proof['scope_sha256']
            or ref.digest(coated/'edited.latent')!=proof['edited_latent_sha256']
            or ref.digest(coated/'hero.mp4')!=proof['decode']['output_sha256']):
        raise ValueError('The fitted rank-three anchor or tracked paint changed')
    anchor = ref.read_latent(coated/'edited.latent')
    actual_raw = ref.read_rgb(coated/'hero.mp4').astype(np.float32)
    with np.load(WORK/'material-source/masks.npz',allow_pickle=False) as fields:
        admitted = fields['paint'].astype(np.float32)
    original_matte = np.minimum(admitted,np.minimum(1.,1.8*supported))*(1.-ref.smoothstep(guard,.035,.58))
    alpha = np.clip(1.4*original_matte,0,1)
    source_rgb = base.compose(prior_rgb,ref.stabilize_difference(actual_raw-prior_raw,original_matte,flows),alpha)
    replay = out/'coated-replay.mp4'
    ref.encode(replay,source_rgb)
    if ref.digest(replay)!=proof['selected_picture_sha256']:
        raise ValueError('Cannot reproduce the fitted candidate exactly before warm adjustment')
    fixed_coated = material/'encode/coated/code.latent'
    if ref.digest(fixed_coated)!=proof['encodes']['coated']['output_sha256']:
        raise ValueError('Mismatched warm reference and coated encoding')
    coated_code = ref.read_latent(fixed_coated)
    common = {'master_sha256':proof['master_sha256'],'prior_trial_sha256':ref.digest(coated/'lineage.json'),
              'prior_fitted_rank_three_projection':proof['weight_intervention'],'prior_edited_latent_sha256':proof['edited_latent_sha256'],
              'coated_reference_encoder':proof['encodes']['coated'],'warm_input_receipt_sha256':ref.digest(inputs/'receipt.json'),
              'new_text_to_video_calls':0,'new_video_denoiser_calls':0}
    mask_path = inputs/'masks.npz'
    if ref.digest(mask_path)!=source['pre_encode_mask_sha256']:
        raise ValueError('The warm shoulder scope fingerprint changed')
    with np.load(mask_path,allow_pickle=False) as fields:
        scope = fields['paint'].astype(np.float32)
        if shoulder_only:
            ridge = fields['shoulder_warm'].astype(np.float32)
            enlarged = np.stack([ref.gaussian(row,1.35) for row in ridge])
            scope *= np.clip(3.8*enlarged,0,1)
    if (scope.shape!=alpha.shape or not np.isfinite(scope).all() or scope.min()<0 or scope.max()>1
            or source['master_sha256']!=common['master_sha256']):
        raise ValueError('Invalid shoulder reflection mask')
    shade = np.minimum(1.,1.70*scope)*np.minimum(1.,2.8*original_matte)
    gate = np.clip(3.4*ref.latent_mask(scope),0,1)*np.clip(4.0*ref.latent_mask(original_matte),0,1)
    for name,expected in source['reference_sha256s'].items():
        if name in ('coated','neutral'):
            live = WORK/'material-source/coated.mp4'
            if ref.digest(live)!=expected or expected!=proof['encodes']['coated']['input_sha256']:
                raise ValueError('Warm target is not based on the same coated file')
            continue
        path = inputs/f'{name}.mp4'
        if ref.digest(path)!=expected:
            raise ValueError('A warm target has changed')
        folder = out/name
        code,encode = ref.vae_job('encode',path,folder,worker)
        direction = ref.read_latent(code)-coated_code
        edited = anchor+np.float32(gain)*gate*direction
        locked = np.broadcast_to(gate==0,anchor.shape)
        if not np.array_equal(edited[locked],anchor[locked]):
            raise ValueError('Warm reflection changed an uneditable latent cell')
        latent = folder/'edited.latent'
        ref.save_latent(latent,edited)
        raw,decode = ref.vae_job('decode',latent,folder,worker)
        delta = ref.read_rgb(raw).astype(np.float32)-actual_raw
        output = base.compose(source_rgb,ref.stabilize_difference(delta,shade,flows),shade)
        video = folder/'red.mp4'
        ref.encode(video,output)
        ref.dump(folder/'lineage.json',common|{'case':name,'reference_encode':encode,'actual_decode':decode,
                 'edited_latent_sha256':ref.digest(latent),'selected_picture_sha256':ref.digest(video),
                 'outside_mask_pixels_changed_before_encoding':0,'reference_direction_gain':gain,
                 'shoulder_only':shoulder_only,
                 'original_variation_frozen_reference_sha256':prior['frozen_reference_sha256']})
        print(name,encode['seconds'],decode['seconds'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=WORK/'warm-source')
    parser.add_argument('--out',type=Path,default=WORK/'warm')
    parser.add_argument('--worker',type=int,choices=(2,3,4),default=4)
    parser.add_argument('--gain',type=float,default=1.38)
    parser.add_argument('--shoulder-only',action='store_true')
    args = parser.parse_args()
    if not 0.<args.gain<=2.:
        parser.error('The test gain must be in (0, 2]')
    run(args.inputs.resolve(),args.out.resolve(),args.worker,args.gain,args.shoulder_only)
