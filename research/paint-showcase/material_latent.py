"""Test whole-paint latent targets with an isolated, fitted H3 VAE projection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'paint-b-band'))
import run_band as prior

ref, base = prior.ref, prior.base
WORK = ROOT/'.runtime/paint-showcase'
MATERIALS = ('neutral','coated','soft')
CASES = {'control':('neutral',False,0.),'coated_latent':('coated',False,1.),
         'coated_weight':('coated',True,1.),'soft_weight':('soft',True,1.),
         'coated_weight_firm':('coated',True,1.24)}


def load(path):
    return json.loads(path.read_bytes())


def intervention(edited, target, gate, layer):
    """Fit a private rank-three post-quant projection, apply it by equivalence."""
    weight, bias, mean, scale, layer_sha = layer
    shape = edited.shape

    def standard(value):
        return np.moveaxis(value[0],0,-1).reshape(-1,shape[1]).astype(np.float64)*scale+mean

    x, y = standard(edited),standard(target)
    g = gate.reshape(-1,1).astype(np.float64)
    times = np.repeat(np.arange(shape[2]),shape[3]*shape[4])
    held = np.rint(np.asarray([64,104,134])/(157/(shape[2]-1))).astype(int)
    keep = np.min(np.abs(times[:,None]-held),axis=1)>1
    admitted = g[:,0]>.17
    train, validate = admitted&keep,admitted&np.isin(times,held)
    if min(train.sum(),validate.sum())<6:
        raise ValueError('Insufficient editable cells for train and test split')
    desired = (y-x)@weight.T
    design = (x*g)[train]
    matrix = design.T@design
    damping = .045*np.trace(matrix)/len(matrix)+1e-9
    fitted = np.linalg.solve(matrix+np.eye(len(matrix))*damping,design.T@desired[train]).T
    u,s,v = np.linalg.svd(fitted,full_matrices=False)
    patch = (u[:,:3]*s[:3])@v[:3]
    patch *= min(1.,.032*np.linalg.norm(weight)/max(np.linalg.norm(patch),1e-12))
    fixed_weight = weight+patch
    original = x@weight.T+bias
    patched = original+g*(x@fixed_weight.T+bias-original)
    equivalent = (np.linalg.solve(weight,(patched-bias).T).T-mean)/scale
    tensor = np.moveaxis(equivalent.reshape(*shape[2:],shape[1]),-1,0)[None].astype(np.float32)
    active = np.broadcast_to(gate>0,shape)
    tensor = np.where(active,tensor,edited)
    error = float(np.max(np.abs(standard(tensor)@weight.T+bias-patched)))
    if error>1e-5 or np.linalg.matrix_rank(patch)!=3:
        raise ValueError('Failed original projection equivalence or intervention rank')

    def residual(mask, estimate):
        return float(np.sqrt(np.mean((desired[mask]-estimate[mask])**2)))

    return tensor, {'projection':'post_quant_conv','matrix_slice_sha256':layer_sha,
                    'rank':3,'relative_weight_delta':float(np.linalg.norm(patch)/np.linalg.norm(weight)),
                    'equivalent_forward_max_abs_error':error,'training_cells':int(train.sum()),
                    'heldout_latent_time_cells':held.tolist(),'heldout_editable_cells':int(validate.sum()),
                    'heldout_activation_rmse_before':residual(validate,np.zeros_like(desired)),
                    'heldout_activation_rmse_after':residual(validate,patched-original),
                    'production_weight_written':False}


def source_state():
    band = prior.WORK/'trials/temporal'
    evidence = ROOT/'research/paint-b-band/evidence'
    summary = load(evidence/'summary.json')
    proof = load(evidence/'trials/temporal.json')
    expected = {band/'edited.latent':proof['video_latent_sha256'],band/'hero.mp4':proof['decode']['output_sha256'],
                band/'red.mp4':proof['selected_picture_sha256'],band/'lineage.json':summary['trials']['temporal']['method_receipt_sha256']}
    if summary['chosen']['selected']!='temporal' or any(ref.digest(p)!=token for p,token in expected.items()):
        raise ValueError('The prior red paint sample is not the expected fixed trial')
    source = np.load(band/'picture.npy',allow_pickle=False)
    initial = ref.read_latent(band/'edited.latent')
    raw = ref.read_rgb(band/'hero.mp4').astype(np.float32)
    return band,proof,source,initial,raw


def run(inputs, out, worker):
    out.mkdir(parents=True,exist_ok=True)
    band, preceding, before, initial, previous_decode = source_state()
    metadata = load(inputs/'receipt.json')
    masks = inputs/'masks.npz'
    if (metadata['master_sha256']!=ref.digest(base.MASTER) or ref.digest(masks)!=metadata['pre_encode_mask_sha256']
            or metadata['frozen_reference_sha256']!=preceding['frozen_reference_sha256']):
        raise ValueError('Material geometry or masks differ from the frozen source')
    refs = {key:inputs/f'{key}.mp4' for key in MATERIALS}
    if {k:ref.digest(p) for k,p in refs.items()}!=metadata['reference_sha256s']:
        raise ValueError('The material reference changed')
    _,_,_,guard,paint,flows = base.state()
    with np.load(masks,allow_pickle=False) as data:
        projected = data['paint'].astype(np.float32)
    if projected.shape!=paint.shape or not np.isfinite(projected).all() or not 0<=projected.min()<=projected.max()<=1:
        raise ValueError('Unusable material paint matte')
    matte = np.minimum(projected,np.minimum(1.,1.8*paint))*(1.-ref.smoothstep(guard,.035,.58))
    alpha = np.clip(1.40*matte,0,1)
    region = np.clip(2.15*ref.latent_mask(matte),0,1)
    with (out/'paint-scope.npz').open('wb') as stream:
        np.savez_compressed(stream,alpha=alpha,latent=region)
    check = out/'control-replay.mp4'
    ref.encode(check,before)
    if ref.digest(check)!=preceding['selected_picture_sha256']:
        raise ValueError('Research control failed to replay the previous RGB exactly')
    encodes,codes = {},{}
    for key,path in refs.items():
        code,encodes[key] = ref.vae_job('encode',path,out/'encode'/key,worker)
        codes[key] = ref.read_latent(code)
        print(f'{key} stock H3 VAE encode: {encodes[key]["seconds"]} s',flush=True)
    layer = ref.projection(ref.PREVIOUS/'tight')
    common = {'master_sha256':ref.digest(base.MASTER),'prior_latent_sha256':ref.digest(band/'edited.latent'),
              'prior_picture_sha256':ref.digest(band/'red.mp4'),'inputs_receipt_sha256':ref.digest(inputs/'receipt.json'),
              'original_projection_sha256':layer[-1],'scope_sha256':ref.digest(out/'paint-scope.npz'),
              'encodes':encodes,'new_text_to_video_calls':0,'new_denoiser_calls':0,'frame_count':len(before)}
    for key,(material,patch,gain) in CASES.items():
        folder = out/key
        folder.mkdir(exist_ok=True)
        fit = None
        if key=='control':
            picture, receipt, latent_sha = before,None,common['prior_latent_sha256']
        else:
            edited = initial+np.float32(gain)*region*(codes[material]-codes['neutral'])
            if patch:
                edited,fit = intervention(edited,codes[material],region,layer)
            outside = np.broadcast_to(region==0,edited.shape)
            if not np.array_equal(edited[outside],initial[outside]):
                raise ValueError('Local edit changed latent cells outside the paint')
            latent_path = folder/'edited.latent'
            ref.save_latent(latent_path,edited)
            latent_sha = ref.digest(latent_path)
            raw,receipt = ref.vae_job('decode',latent_path,folder,worker)
            difference = ref.read_rgb(raw).astype(np.float32)-previous_decode
            diff = ref.stabilize_difference(difference,matte,flows)
            picture = base.compose(before,diff,alpha)
        if not np.array_equal(picture[alpha==0],before[alpha==0]):
            raise ValueError('Candidate changed protected RGB before encoding')
        output = folder/'red.mp4'
        ref.encode(output,picture)
        ref.dump(folder/'lineage.json',common|{'case':key,'material':material,'gain':gain,'weight_intervention':fit,
                 'decode':receipt,'edited_latent_sha256':latent_sha,'selected_picture_sha256':ref.digest(output),
                 'outside_mask_pixels_changed_before_encoding':0})
        print(key, 'control' if receipt is None else f'decode {receipt["seconds"]} s',fit,flush=True)
    ref.dump(out/'summary.json',common|{'cases':{name:load(out/name/'lineage.json') for name in CASES}})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=WORK/'material-source')
    parser.add_argument('--out',type=Path,default=WORK/'material')
    parser.add_argument('--worker',type=int,choices=(2,3,4),default=4)
    args = parser.parse_args()
    run(args.inputs.resolve(),args.out.resolve(),args.worker)
