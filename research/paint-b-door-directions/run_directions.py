"""Encode separate pigment and reflection directions with the original H3 VAE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'paint-b-door'))
import sweep as prior

base, ref = prior.base, prior.ref
WORK = ROOT/'.runtime/paint-b-door-directions'
PREVIOUS = prior.WORK/'sweep'
PUBLISHED = prior.WORK/'publish-v2'
OLD_SUMMARY = HERE.parent/'paint-b-door/evidence/summary.json'
OLD_CASE = HERE.parent/'paint-b-door/evidence/trials/gain-0.850.json'
ORIGINAL_REFERENCE = prior.B2/'reference/red-reference.mp4'
MASTER = base.MASTER
BEFORE = PUBLISHED/'red-after.mp4'
DIRECT = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'
CASES = {'control':(0.,0.),'pigment':(1.30,0.),'reflection':(0.,1.15),
         'combined':(1.30,1.15),'balanced':(1.65,.85),'softer':(1.65,.45),'restrained':(1.65,.25)}


def load(path):
    return json.loads(path.read_bytes())


def check_previous():
    previous_b = prior.verify_previous()
    old, status = load(OLD_CASE), load(OLD_SUMMARY)
    source = prior.folder(PREVIOUS,.85)
    files = {
        MASTER:old['master_sha256'], BEFORE:status['after']['file_sha256'],
        DIRECT:status['direct']['file_sha256'], ORIGINAL_REFERENCE:old['fixed_reference_sha256'],
        prior.B2/'vae/code.latent':old['fixed_reference_code_sha256'],
        PREVIOUS/'door-scope.npz':old['door_matte_sha256'],
        source/'lineage.json':ref.digest(OLD_CASE), source/'edited.latent':old['video_latent_sha256'],
        source/'hero.mp4':old['decode']['output_sha256'], source/'red.mp4':old['selected_picture_sha256'],
    }
    if previous_b['physical_reference_sha256'] != old['fixed_reference_sha256'] or not all(
            ref.digest(path)==sha for path,sha in files.items()):
        raise ValueError('The frozen B source or preceding 0.85× trial changed')
    return old, source


def level_cosine(first, second):
    x, y = (item.ravel().astype(np.float64) for item in (first,second))
    return float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))


def run(targets, out, worker):
    out.mkdir(parents=True,exist_ok=True)
    previous, source = check_previous()
    targets_record = targets/'targets.json'
    if not targets_record.is_file():
        raise FileNotFoundError(targets_record)
    target_metadata = load(targets_record)
    actual = {name:ref.digest(targets/f'{name}.mp4') for name in ('neutral','pigment','reflection')}
    if (actual != target_metadata['reference_sha256s']
            or target_metadata['source_reference_sha256']!=previous['fixed_reference_sha256']
            or target_metadata['master_sha256']!=previous['master_sha256']
            or target_metadata['door_scope_sha256']!=previous['door_matte_sha256']):
        raise ValueError('Auxiliary controls are not bound to this reference and door')
    frames, _, _, guard, support, flows = base.state()
    with np.load(prior.B2/'reference/masks.npz',allow_pickle=False) as data:
        paint = np.minimum(data['paint'].astype(np.float32),np.minimum(1.,1.65*support))
    paint *= 1.-ref.smoothstep(guard,.08,.55)
    with np.load(PREVIOUS/'door-scope.npz',allow_pickle=False) as data:
        alpha, gate = data['final'], data['latent']
    if alpha.shape!=frames.shape[:-1] or np.any(alpha[paint==0]) or not np.all(np.any(alpha>0,axis=(1,2))):
        raise ValueError('Previous door gate and original paint disagree')
    frozen_rgb = np.load(source/'picture.npy',allow_pickle=False)
    preflight = out/'control-replay.mp4'
    ref.encode(preflight,frozen_rgb)
    if ref.digest(preflight)!=previous['selected_picture_sha256']:
        raise ValueError('The preceding edit could not be reconstructed from its saved RGB')
    anchor = ref.read_latent(source/'edited.latent')
    decoded = ref.read_rgb(source/'hero.mp4').astype(np.float32)
    encodes, codes = {}, {}
    for name in ('neutral','pigment','reflection'):
        code, encodes[name] = ref.vae_job('encode',targets/f'{name}.mp4',out/'encodes'/name,worker)
        codes[name] = ref.read_latent(code)
        print(f'Original VAE encoded {name}: {encodes[name]["seconds"]:.3f} s',flush=True)
    pigment = gate*(codes['pigment']-codes['neutral'])
    reflection = gate*(codes['reflection']-codes['neutral'])
    if not np.any(pigment) or not np.any(reflection):
        raise ValueError('At least one reference direction is empty')
    cosine = level_cosine(pigment,reflection)
    off = np.broadcast_to(gate==0,anchor.shape)
    bound = {'master_sha256':ref.digest(MASTER),'prior_door_lineage_sha256':ref.digest(OLD_CASE),
             'frozen_reference_sha256':previous['fixed_reference_sha256'],'prior_delivered_sha256':ref.digest(BEFORE),
             'frozen_prior_projection':previous['fixed_projection'],'frozen_prior_latent_sha256':previous['video_latent_sha256'],
             'door_scope_sha256':previous['door_matte_sha256'],'targets_receipt_sha256':ref.digest(targets_record),
             'direction_cosine_in_door':cosine,'reference_encodes':encodes,'new_text_to_video_calls':0,
             'new_video_denoiser_calls':0,'frames':len(frames)}
    for name,(p,r) in CASES.items():
        case = out/name
        case.mkdir(exist_ok=True)
        if name=='control':
            picture = frozen_rgb
            receipt = None
            input_sha = previous['video_latent_sha256']
        else:
            # The existing rank-one correction remains baked into the anchor.
            edited = anchor + np.float32(p)*pigment + np.float32(r)*reflection
            if not np.array_equal(edited[off],anchor[off]):
                raise ArithmeticError('A latent adjustment escaped the tracked door')
            code = case/'edited.latent'
            ref.save_latent(code,edited)
            raw, receipt = ref.vae_job('decode',code,case,worker)
            diff = ref.stabilize_difference(ref.read_rgb(raw).astype(np.float32)-decoded,paint,flows)
            picture = base.compose(frozen_rgb,diff,alpha)
            input_sha = ref.digest(code)
        if not np.array_equal(picture[alpha==0],frozen_rgb[alpha==0]):
            raise ArithmeticError('An RGB change escaped the tracked door')
        target = case/'red.mp4'
        ref.encode(target,picture)
        np.save(case/'picture.npy',picture,allow_pickle=False)
        if name=='control' and ref.digest(target)!=previous['selected_picture_sha256']:
            raise ArithmeticError('The control differs from the prior picture')
        ref.dump(case/'lineage.json', bound|{'case':name,'pigment_gain':p,'reflection_gain':r,
                 'decode':receipt,'video_latent_sha256':input_sha,'selected_picture_sha256':ref.digest(target),
                 'outside_door_rgb_changed_before_encoding':0,
                 'focus_changed_pixels':int(np.count_nonzero(np.any(picture[134]!=frozen_rgb[134],axis=-1)))})
        print(f'{name}: {receipt["seconds"] if receipt else "exact control"}',flush=True)
    ref.dump(out/'run.json',bound|{'cases':CASES})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets',type=Path,default=WORK/'targets')
    parser.add_argument('--out',type=Path,default=WORK/'trials')
    parser.add_argument('--worker',type=int,choices=(3,4),default=4)
    args = parser.parse_args()
    run(args.targets.resolve(),args.out.resolve(),args.worker)
