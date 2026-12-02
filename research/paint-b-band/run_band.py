"""Keep door pigment fixed while testing the reflection direction over time."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'paint-b-door-directions'))
import run_directions as old

base, ref, load = old.base, old.ref, old.load
WORK = ROOT/'.runtime/paint-b-band'
SOURCE = old.WORK/'trials'
OLD_EVIDENCE = HERE.parent/'paint-b-door-directions/evidence'
OLD_TARGETS = old.WORK/'targets'
MASTER, DIRECT = old.MASTER, old.DIRECT
BEFORE = old.WORK/'publish-v2/red-after.mp4'
CASES = ('control','temporal','conservative','latent','blended','contrast')
REFERENCE_BRANCHES = ('temporal','conservative')
DIRECTION_WEIGHTS = {'temporal':{'temporal':1.},'conservative':{'conservative':1.},'latent':{'latent':1.},
                     'blended':{'original':.45,'temporal':.55},'contrast':{'temporal':1.18}}


def frozen():
    prior_receipt, original = old.check_previous()
    record = load(OLD_EVIDENCE/'summary.json')
    selected_name = record['chosen']['selected']
    selected_path = OLD_EVIDENCE/'trials'/f'{selected_name}.json'
    selected = load(selected_path)
    case = SOURCE/selected_name
    actual = record['trials'][selected_name]
    expected = {MASTER:record['master']['file_sha256'],BEFORE:record['after']['file_sha256'],
                DIRECT:record['direct']['file_sha256'],case/'lineage.json':actual['method_receipt_sha256'],
                selected_path:actual['method_receipt_sha256'],case/'edited.latent':selected['video_latent_sha256'],
                case/'hero.mp4':selected['decode']['output_sha256'],case/'red.mp4':selected['selected_picture_sha256'],
                OLD_TARGETS/'targets.json':record['run']['targets_receipt_sha256']}
    if not all(ref.digest(p)==sha for p,sha in expected.items()):
        raise ValueError('The previous selected door or its reference changed')
    if any(selected.get(k)!=v for k,v in record['run'].items() if k!='cases'):
        raise ValueError('Selected door does not have the particular frozen base and encodes')
    return prior_receipt, original, selected, selected_path, case


def verify_targets(targets, previous):
    proof = load(targets/'targets.json')
    prior_targets = load(OLD_TARGETS/'targets.json')
    expected = {'source_reference_sha256':previous['frozen_reference_sha256'],
                'master_sha256':previous['master_sha256'],'door_scope_sha256':previous['door_scope_sha256'],
                'previous_targets_receipt_sha256':previous['targets_receipt_sha256'],
                'fields_sha256':prior_targets['fields_sha256'],
                'previous_neutral_sha256':prior_targets['reference_sha256s']['neutral'],
                'previous_reflection_sha256':prior_targets['reference_sha256s']['reflection'],
                'reference_sha256s':{name:ref.digest(targets/f'{name}.mp4') for name in REFERENCE_BRANCHES}}
    if any(proof.get(k)!=value for k,value in expected.items()):
        raise ValueError('Reflection targets are not from the tracked source and unchanged pigment')
    return proof


def mapping(to_frame, from_frame, yy, xx, flows, scale):
    if to_frame==from_frame:
        return xx,yy,np.ones_like(xx,dtype=bool)
    direction = 1 if from_frame>to_frame else -1
    height,width = scale
    x,y = (xx+.5)*width-.5,(yy+.5)*height-.5
    keep = np.ones_like(x,dtype=bool)
    for i in range(to_frame,from_frame,direction):
        mx,my,valid = flows[i,i+direction]
        good = cv2.remap(valid.astype(np.uint8),x,y,cv2.INTER_NEAREST)
        keep &= good>0
        x,y = (cv2.remap(v,x,y,cv2.INTER_LINEAR) for v in (mx,my))
    gridx,gridy = (x+.5)/width-.5,(y+.5)/height-.5
    return gridx,gridy,keep


def stabilize_latent(delta, gate, source_shape, flows):
    """Average neighboring reflection differences in tracked latent coordinates."""
    support = gate[0,0]
    values = np.moveaxis(delta[0],0,-1)
    cells,h,w,_ = values.shape
    yy,xx = np.indices((h,w),dtype=np.float32)
    n,sh,sw = source_shape
    sample = np.minimum(n-1,np.rint(np.linspace(0,n+13,cells)).astype(int))
    scale = (sh/h,sw/w)
    smooth = np.empty_like(values)
    for i in range(cells):
        total = values[i].copy()
        amount = np.ones((h,w),np.float32)
        for j in (i-1,i+1):
            if not 0<=j<cells or sample[i]==sample[j]:
                continue
            x,y,valid = mapping(sample[i],sample[j],yy,xx,flows,scale)
            covered = cv2.remap(support[j],x,y,cv2.INTER_LINEAR)
            confidence = .7*np.minimum(support[i],covered)*valid
            carried = cv2.remap(values[j],x,y,cv2.INTER_LINEAR)
            total += carried*confidence[...,None]
            amount += confidence
        smooth[i] = total/amount[...,None]
    return np.moveaxis(smooth,-1,0)[None]*gate


def run(targets, out, worker):
    out.mkdir(parents=True,exist_ok=True)
    original_receipt, original, previous, selected_path, prev_case = frozen()
    verify_targets(targets,previous)
    frames, _, _, guard, support, flows = base.state()
    with np.load(old.prior.B2/'reference/masks.npz',allow_pickle=False) as fields:
        paint = np.minimum(fields['paint'].astype(np.float32),np.minimum(1.,1.65*support))
    paint *= 1.-ref.smoothstep(guard,.08,.55)
    with np.load(old.PREVIOUS/'door-scope.npz',allow_pickle=False) as fields:
        alpha, gate = fields['final'], fields['latent']
    if ref.digest(old.PREVIOUS/'door-scope.npz')!=previous['door_scope_sha256'] or np.any(alpha[paint==0]):
        raise ValueError('Door scope is not the prior scope')
    frozen_red = np.load(original/'picture.npy',allow_pickle=False)
    source_decoded = ref.read_rgb(original/'hero.mp4').astype(np.float32)
    anchor = ref.read_latent(original/'edited.latent')
    code = {}
    for name, record in previous['reference_encodes'].items():
        p = SOURCE/'encodes'/name/'code.latent'
        if ref.digest(p)!=record['output_sha256']:
            raise ValueError('The existing pigment/reflection/matched control encoding changed')
        code[name] = ref.read_latent(p)
    p, r = previous['pigment_gain'],previous['reflection_gain']
    pigment = gate*(code['pigment']-code['neutral'])
    previous_direction = gate*(code['reflection']-code['neutral'])
    pigment_anchor = anchor+np.float32(p)*pigment
    if not np.array_equal(pigment_anchor+np.float32(r)*previous_direction,ref.read_latent(prev_case/'edited.latent')):
        raise ValueError('Could not reconstruct the previous latent exactly')
    directions = {'original':previous_direction,
                  'latent':stabilize_latent(code['reflection']-code['neutral'],gate,frames.shape[:-1],flows)}
    new_encodes = {}
    for name in REFERENCE_BRANCHES:
        path, receipt = ref.vae_job('encode',targets/f'{name}.mp4',out/'encodes'/name,worker)
        directions[name] = gate*(ref.read_latent(path)-code['neutral'])
        new_encodes[name] = receipt
        print(f'{name} original H3 VAE encode {receipt["seconds"]:.3f} s',flush=True)
    norm = float(np.linalg.norm(previous_direction))
    locked = np.broadcast_to(gate==0,anchor.shape)
    context = {'previous_lineage_sha256':ref.digest(selected_path),'previous_picture_sha256':ref.digest(BEFORE),
                'frozen_reference_sha256':previous['frozen_reference_sha256'],'master_sha256':ref.digest(MASTER),
                'frozen_pigment_encode_sha256':previous['reference_encodes']['pigment']['output_sha256'],
                'frozen_prior_projection':original_receipt['fixed_projection'],'door_scope_sha256':previous['door_scope_sha256'],
                'targets_receipt_sha256':ref.digest(targets/'targets.json'),'new_reference_encodes':new_encodes,
                'pigment_gain':p,'reflection_gain':r,'new_text_to_video_calls':0,'new_video_denoiser_calls':0}
    for name in CASES:
        case = out/name
        case.mkdir(exist_ok=True)
        if name=='control':
            picture = np.load(prev_case/'picture.npy',allow_pickle=False)
            receipt = None
            input_sha = previous['video_latent_sha256']
            ratio = 1.
        else:
            direction = sum(np.float32(w)*directions[key] for key,w in DIRECTION_WEIGHTS[name].items())
            edited = pigment_anchor+np.float32(r)*direction
            ratio = float(np.linalg.norm(direction))/norm
            if not np.array_equal(edited[locked],anchor[locked]):
                raise ValueError('A changed reflection escaped latent door cells')
            path = case/'edited.latent'
            ref.save_latent(path,edited)
            raw, receipt = ref.vae_job('decode',path,case,worker)
            delta = ref.read_rgb(raw).astype(np.float32)-source_decoded
            picture = base.compose(frozen_red,ref.stabilize_difference(delta,paint,flows),alpha)
            input_sha = ref.digest(path)
        if not np.array_equal(picture[alpha==0],frozen_red[alpha==0]):
            raise ValueError('At least one pixel outside door changed before encoding')
        target = case/'red.mp4'
        ref.encode(target,picture)
        np.save(case/'picture.npy',picture,allow_pickle=False)
        if name=='control' and ref.digest(target)!=previous['selected_picture_sha256']:
            raise ValueError('The last pre-encoding RGB control is not exact')
        ref.dump(case/'lineage.json',context|{'case':name,'reflection_energy_ratio':ratio,
                'reflection_direction_weights':DIRECTION_WEIGHTS.get(name,{'original':1.}),
                'decode':receipt,'video_latent_sha256':input_sha,'selected_picture_sha256':ref.digest(target),
                'outside_door_rgb_changed_before_encoding':0})
        print(f'{name}: {receipt["seconds"] if receipt else "exact control"}',flush=True)
    ref.dump(out/'run.json',context|{'cases':list(CASES)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--targets',type=Path,default=WORK/'targets')
    cli.add_argument('--out',type=Path,default=WORK/'trials')
    cli.add_argument('--worker',type=int,choices=(3,4),default=4)
    args = cli.parse_args()
    run(args.targets.resolve(),args.out.resolve(),args.worker)
