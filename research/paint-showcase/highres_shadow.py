"""Refine the lower door's shading from the actual native-resolution H3 latent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess

import cv2
import numpy as np

import guided_highres as high
from guided_highres_warm import save_latent

ref = high.ref
WORK = high.WORK.parent


def state(worker):
    py = '''import json,pathlib,sys,urllib.request
base='http://127.0.0.1:'+str(8187+int(sys.argv[1]))
d=pathlib.Path.home()/'work/minimax-h3-deployment/runtime'
q=json.load(urllib.request.urlopen(base+'/queue',timeout=7))
s=json.load(urllib.request.urlopen(base+'/system_stats',timeout=7))
print(json.dumps({'busy':bool(q['queue_running'] or q['queue_pending']),
                  'free':[a['vram_free'] for a in s['devices']],
                  'pids':[(d/f'worker-{i}.pid').read_text().strip() for i in range(1,5)]}))'''
    command = [*high.prior.masked.ssh_argv(),shlex.join(['python3','-c',py,str(worker)])]
    raw = subprocess.run(command,capture_output=True,check=True,timeout=24)
    return json.loads(raw.stdout)


def vae(op, src, out, worker, pids):
    status = state(worker)
    if status['busy'] or not status['free'] or min(status['free'])<40*(1024**3) or status['pids']!=pids:
        raise RuntimeError('The high resolution research worker does not meet the idle/memory/PID check')
    return ref.vae_job(op,src,out,worker)


def main(out, source, worker, strength):
    out.mkdir(parents=True,exist_ok=True)
    old = high.WORK
    proof = json.loads((old/'lineage.json').read_bytes())
    recipe = json.loads((source/'receipt.json').read_bytes())
    raw = old/'paired-decode/hero.mp4'
    if (ref.digest(old/'edited.latent')!=proof['native_original_decode']['input_sha256'] or
            ref.digest(raw)!=proof['native_original_decode']['output_sha256'] or
            ref.digest(old/'red.mp4')!=proof['selected_picture_sha256']):
        raise ValueError('The frozen native H3 base differs from its proof')
    with np.load(source/'masks.npz',allow_pickle=False) as masks:
        matte = masks['shadow'].astype(np.float32)
    if matte.shape!=(high.N,high.H,high.W) or not np.isfinite(matte).all() or not 0<=matte.min()<=matte.max()<=1:
        raise ValueError('Invalid tracked door mid-shadow matte')
    if recipe['master_sha256']!=proof['master_sha256'] or recipe['native_source_sha256']!=proof['selected_picture_sha256']:
        raise ValueError('New shadow target came from a different source or native image')
    before,back = high.read(raw).astype(np.float32),high.read(old/'initial/hero.mp4').astype(np.float32)
    replay = out/'replay'
    replay.mkdir(exist_ok=True)
    _,canvas,full,protected,_,_,_ = high.setup(replay,high.COATED)
    flows = high.ResizedFlow(ref.flow_maps(ref.read_rgb(high.prior.base.MASTER)))
    compiled = high.prior.base.compose(canvas,ref.stabilize_difference(before-back,full,flows),full)
    high.output(out/'control.mp4',compiled,10)
    if ref.digest(out/'control.mp4')!=proof['selected_picture_sha256']:
        raise ValueError('Cannot reconstruct native starting material byte for byte')
    matte[protected] = 0
    gate_times = [min(143,17*(i//5)+4*(i%5)) for i in range(47)]
    coarse = np.stack([cv2.resize(matte[i],(high.W//16,high.H//16),interpolation=cv2.INTER_AREA) for i in gate_times])
    gate = np.clip(2.45*coarse,0.,1.)[None,None]
    shot = high.prior.masked.read_tensor(old/'edited.latent')
    pid = state(worker)['pids']
    codes,encodes = {},{}
    for name in ('neutral','shadow'):
        p = source/f'{name}.mp4'
        if ref.digest(p)!=recipe['reference_sha256s'][name]:
            raise ValueError('The matched target has changed')
        code,encodes[name] = vae('encode',p,out/'encodes'/name,worker,pid)
        codes[name] = high.prior.masked.read_tensor(code)
        print(name,encodes[name]['seconds'],flush=True)
    edited = shot+np.float32(strength)*gate*(codes['shadow']-codes['neutral'])
    blocked = np.broadcast_to(gate==0,shot.shape)
    if not np.array_equal(edited[blocked],shot[blocked]):
        raise ValueError('Shadow delta escaped the permitted tracked latent')
    latent = out/'edited.latent'
    save_latent(latent,edited)
    new,decode = vae('decode',latent,out/'decoded',worker,pid)
    change = ref.stabilize_difference(high.read(new).astype(np.float32)-before,matte,flows)
    image = high.prior.base.compose(compiled,change,matte)
    if np.any(image[protected]!=compiled[protected]):
        raise ValueError('The preserved rear shape changed before encoding')
    picture = out/'red.mp4'
    high.output(picture,image,10)
    if state(worker)['pids']!=pid:
        raise RuntimeError('Production worker PID changed during research')
    check = high.examine(out,compiled,image,matte,protected)
    ref.dump(out/'lineage.json',{'route':'native_h3_same_shot_lower_panel_depth','resolution':[high.W,high.H],
         'master_sha256':proof['master_sha256'],'prior_rank_three':proof['backbone_coated_weight_intervention'],
         'prior_native_lineage_sha256':ref.digest(old/'lineage.json'),'reference_recipe_sha256':ref.digest(source/'receipt.json'),
         'encodes':encodes,'decode':decode,'gain':strength,'candidate_latent_sha256':ref.digest(latent),
         'selected_picture_sha256':ref.digest(picture),'resized_control_sha256':ref.digest(out/'control.mp4'),
         'checks':check,'unchanged_production_processes':True,'h3_direct_used_as_input':False,
         'new_text_to_video_calls':0,'new_main_model_steps':0})
    print(decode['seconds'],check,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=WORK/'highres-shadow')
    parser.add_argument('--source',type=Path,default=WORK/'highres-shadow-source')
    parser.add_argument('--worker',type=int,choices=(2,3,4),default=4)
    parser.add_argument('--gain',type=float,default=1.15)
    args = parser.parse_args()
    if not 0.<args.gain<=1.6:
        parser.error('Gain must be in (0, 1.6]')
    cv2.setNumThreads(2)
    main(args.out.resolve(),args.source.resolve(),args.worker,args.gain)
