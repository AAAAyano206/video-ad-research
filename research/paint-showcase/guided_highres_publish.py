"""Deliver each measured high-resolution lane with native Hypit and original sound."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import guided_highres as study


def launch(out,source):
    out.mkdir(parents=True,exist_ok=True)
    proof=json.loads((source/'lineage.json').read_bytes())
    raw=source/'red.mp4'
    if (study.ref.digest(raw)!=proof['selected_picture_sha256']
            or study.ref.digest(source/'control.mp4')!=proof['resized_control_sha256']
            or study.ref.digest(study.prior.base.MASTER)!=proof['master_sha256']):
        raise ValueError('High-resolution either source or control no longer matches the earlier receipt')
    master=out/'sized-silver-mother.mp4'
    if not master.is_file():
        tmp=master.with_suffix('.part.mp4')
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(study.prior.base.MASTER),
                        '-map','0:v:0','-map','0:a:0','-vf',f'scale={study.W}:{study.H}:flags=lanczos',
                        '-c:v','libx264','-crf','10','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(tmp)],
                       check=True,timeout=45)
        tmp.replace(master)
    spec=importlib.util.spec_from_file_location('showcase_hypit',study.prior.ROOT/'research/paint-retake/present.py')
    if spec is None or spec.loader is None:
        raise ImportError('Could not load the native shared Hypit verification')
    presentation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presentation)
    pcm0=presentation.layout(study.prior.base.MASTER)['pcm48k_sha256']
    mother= presentation.layout(master,study.W,study.H)
    if pcm0!=mother['pcm48k_sha256']:
        raise ValueError('Resized mother does not preserve the original recorded sound')
    inp=out/'inputs'; inp.mkdir(exist_ok=True)
    for index,path in enumerate((source/'control.mp4',raw),1):
        shutil.copyfile(path,inp/f'variant-{index:03}.mp4')
    existing=out/'delivery/delivery.json'
    if not existing.is_file():
        env, _=presentation.encoder(out,8)
        cmd=[sys.executable,str(study.prior.ROOT/'research/fresh100/delivery.py'),
               '--master',str(master),'--decoded',str(inp),'--count','2','--group-size','2',
               '--jobs','1','--output',str(out/'delivery'),'--work',str(out/'hypit')]
        subprocess.run(cmd,env=env,check=True,timeout=100)
    report=json.loads(existing.read_bytes())
    if (report['status']!='complete' or report['hypit_local_operations']!=9
            or report['hypit_external_provider_requests'] or report['master']['source_sha256']!=mother['file_sha256']):
        raise ValueError('The recorded publication was not the two matched native Hypit lanes')
    after=[]
    for p,s in zip(report['variants'],(source/'control.mp4',raw),strict=True):
        check=presentation.layout(out/'delivery'/p['file'],study.W,study.H)
        if (p['source_sha256']!=study.ref.digest(s) or check['file_sha256']!=p['file_sha256'] or check['pcm48k_sha256']!=pcm0):
            raise ValueError('Published Hypit picture and sound did not match the bound inputs')
        after.append(check)
    study.ref.dump(out/'lineage.json',{'scope':'native_highres_ab_in_original_recorded_sound',
        'original_master_sha256':proof['master_sha256'],'original_48khz_pcm_sha256':pcm0,
        'source_isolated_h3_receipt_sha256':study.ref.digest(source/'lineage.json'),
        'native_delivery_receipt_sha256':study.ref.digest(existing),'resized_master':mother,
        'decoded_control':after[0],'decoded_candidate':after[1],'equal_quality_to_independent_h3_certified':False})
    print('Verified native 576×384 Hypit control and candidate with exact source sound',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=study.WORK)
    ap.add_argument('--out',type=Path,default=study.WORK/'hypit-ab')
    arg=ap.parse_args()
    launch(arg.out.resolve(),arg.source.resolve())
