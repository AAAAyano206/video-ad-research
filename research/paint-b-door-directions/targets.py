"""Derive distinct door pigment and reflected-light VAE targets from one frozen reference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/'.runtime/paint-b-door-directions/targets'
MASTER = ROOT/'.runtime/fresh100/sources/master.mp4'
REFERENCE = ROOT/'.runtime/paint-b-refinement/reference/red-reference.mp4'
SCOPE = ROOT/'.runtime/paint-b-door/sweep/door-scope.npz'
ROLES = ('neutral', 'pigment', 'reflection')
FRAME_SHAPE = (144,256,384)
PAD_FRAMES = 14
FOCUS = 134

# Reuse the existing fixed-clip color and visualization utilities.
sys.path.insert(0,str(HERE.parent/'paint-material-refine'))
from recolor import LUMA, smoothstep
sys.path.insert(0,str(HERE.parent/'paint-retake'))
from present import font


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def frozen_inputs():
    record = json.loads((HERE.parent/'paint-b-refinement/evidence/lineage.json').read_text())
    previous = json.loads((HERE.parent/'paint-b-door/evidence/summary.json').read_text())
    files = {'master':MASTER,'reference':REFERENCE,'prior_door_scope':SCOPE}
    actual = {name:digest(path) for name,path in files.items()}
    expected = {'master':record['master_sha256'],'reference':record['physical_reference_sha256'],
                'prior_door_scope':previous['fixed_input']['door_matte_sha256']}
    if actual != expected:
        raise ValueError('Frozen silver source, red reference or door mask differs from the preceding receipt')
    return actual


def raw_rgb(path):
    fps = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,nb_frames','-of','json',str(path)],timeout=20)
    expected_count = 158 if path==REFERENCE else 144
    stream = json.loads(fps)['streams'][0]
    if (stream['width'],stream['height'],stream['avg_frame_rate'],int(stream['nb_frames'])) != (384,256,'24/1',expected_count):
        raise ValueError(f'Incorrect source clock or geometry for {path.name}')
    raw = subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',str(path),'-map','0:v:0',
        '-frames:v','144','-an','-pix_fmt','rgb24','-threads','1','-f','rawvideo','-'],timeout=40)
    return np.frombuffer(raw,np.uint8).reshape(*FRAME_SHAPE,3)


def encode_padded(path, frames):
    padded = np.concatenate((frames,np.repeat(frames[-1:],PAD_FRAMES,axis=0)))
    partial = path.with_suffix('.part.mp4')
    subprocess.run(['ffmpeg','-v','error','-xerror','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size','384x256',
        '-framerate','24','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-qp','0','-pix_fmt',
        'yuv420p',str(partial)],input=padded.tobytes(),check=True,timeout=55)
    partial.replace(path)


def silver_ridge(gray, door):
    # A vertical opening and a two-scale contrast check pick the existing
    # lower-door stripe. The blur rejects short high-frequency spots.
    fine = cv2.GaussianBlur(gray,(0,0),1.10)
    broad = cv2.GaussianBlur(gray,(0,0),1.80)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,9))
    stripe = fine-cv2.morphologyEx(fine,cv2.MORPH_OPEN,kernel)
    response = .6*(fine-broad)+.4*stripe
    response = cv2.GaussianBlur(response,(0,0),1.45)
    ridge = smoothstep(response,3.,16.)*smoothstep(fine,55.,105.)
    return door*ridge


def branch_targets(neutral, silver, door):
    pigment = neutral.copy()
    reflection = neutral.copy()
    pigment_scope = np.zeros(FRAME_SHAPE,np.float16)
    reflection_band = np.zeros(FRAME_SHAPE,np.float16)
    for i in range(len(neutral)):
        gate = door[i]
        original = neutral[i].astype(np.float32)
        source = silver[i].astype(np.float32)
        gray = original@LUMA
        band = silver_ridge(source@LUMA,gate)
        relative_red = original[...,0]-(original[...,1]+original[...,2])*.5
        active = (gate*smoothstep(relative_red,14.,48.)*(1.-.84*smoothstep(gray,34.,88.))
                  *(.66+.34*smoothstep(gray,7.,22.))*(1.-.78*band))
        # Attenuating the chroma vector around luma preserves the 709 weighted
        # luma before rounding and retains the frozen source's shade pattern.
        greyscale = gray[...,None]
        color = original-.36*active[...,None]*(original-greyscale)
        pigment[i] = np.rint(np.clip(color,0.,255.)).astype(np.uint8)

        # Add a narrow specular lobe with bounded, source-dependent hue. A
        # neutral glint stays near neutral and the shadow/paint outside stays put.
        warm = np.clip(.19+(source[...,0]-source[...,2])*.024,0.,.55)
        hue = np.stack((1.+warm,1.-.21*warm,1.-.85*warm),axis=-1)
        hue /= (hue@LUMA)[...,None]
        positive = 26.*band*(1.-.65*smoothstep(gray,82.,151.))
        color = original+positive[...,None]*hue
        reflection[i] = np.rint(np.clip(color,0.,255.)).astype(np.uint8)
        pigment_scope[i] = active
        reflection_band[i] = band
    return pigment, reflection, pigment_scope, reflection_band


def figure(path, silver, neutral, pigment, reflection, door, band):
    y,x = np.where(door[FOCUS]>0)
    rect = (max(0,int(x.min())-12),max(0,int(y.min())-9),min(384,int(x.max())+13),min(256,int(y.max())+10))
    masked = silver[FOCUS].astype(np.float32)
    tint = band[FOCUS,...,None]*.72
    masked = np.rint(masked*(1.-tint)+np.array((32,245,153))*tint).astype(np.uint8)
    canvas = Image.new('RGB',(1600,380),'#f1f6f8')
    draw = ImageDraw.Draw(canvas)
    draw.text((25,13),'5.58 秒 · 门板的两份参考',font=font(33,True),fill='#162b37')
    draw.text((26,62),'绿线标出银灰母版同一门板内的反光。右两栏是编码输入，整片结果另行验证。',
              font=font(21),fill='#35586b')
    columns = (('银灰母版 · 反光位置',masked),('冻结红漆 · 匹配对照',neutral[FOCUS]),
               ('底色参考 · 降低暗面红感',pigment[FOCUS]),('反光参考 · 加强原有窄亮带',reflection[FOCUS]))
    for i,(label,arr) in enumerate(columns):
        left = 25+390*i
        draw.text((left,113),label,font=font(20,True),fill='#162b37')
        crop = Image.fromarray(arr).crop(rect)
        crop.thumbnail((380,220))
        crop = crop.resize((375,round(crop.height*375/crop.width)),Image.Resampling.LANCZOS)
        canvas.paste(crop,(left,153))
    canvas.save(path,quality=94,subsampling=0)


def metrics(neutral, picture, scope, support):
    delta = picture.astype(np.float32)-neutral
    if np.any(delta[scope==0]):
        raise ValueError('Reference changed source RGB outside the door before encoding')
    active = support[FOCUS]>.30
    if not np.any(active):
        raise ValueError('The focus frame has no qualified branch-support pixels')
    values = delta[FOCUS][active]
    return {'focus_support_pixels_alpha_gt_030':int(np.count_nonzero(active)),
            'focus_mean_luma_change_rgb':round(float((values@LUMA).mean()),5),
            'focus_mean_red_minus_cyan_change_rgb':round(float(np.mean(values[:,0]-(values[:,1]+values[:,2])*.5)),5),
            'focus_changed_pixels':int(np.count_nonzero(np.any(delta[FOCUS]!=0,axis=-1))),
            'outside_door_changed_pixels_before_local_encoding':0}


def run(out):
    started = time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    sources = frozen_inputs()
    silver,neutral = map(raw_rgb,(MASTER,REFERENCE))
    with np.load(SCOPE,allow_pickle=False) as model:
        door = model['final'].astype(np.float32)
    if (door.shape!=FRAME_SHAPE or not np.all(np.isfinite(door)) or door.min()<0 or door.max()>1
            or not np.all(np.any(door>0,axis=(1,2)))):
        raise ValueError('Expected a valid moving, nonempty door matte')
    pigment,reflection,pigment_scope,reflection_band = branch_targets(neutral,silver,door)
    support = {'pigment':metrics(neutral,pigment,door,pigment_scope),
               'reflection':metrics(neutral,reflection,door,reflection_band)}
    files = {}
    for name,clip in zip(ROLES,(neutral,pigment,reflection),strict=True):
        target = out/(name+'.mp4')
        encode_padded(target,clip)
        files[name] = {'file':target.name,'sha256':digest(target),
                       'rgb_sha256_before_local_encoding':hashlib.sha256(clip.tobytes()).hexdigest()}
    fields = out/'fields.npz'
    np.savez_compressed(fields,door=door.astype(np.float16),pigment_scope=pigment_scope,reflection_band=reflection_band)
    exhibit = out/'target-focus.jpg'
    figure(exhibit,silver,neutral,pigment,reflection,door,reflection_band)
    result = {'method':'two RGB auxiliary targets from one frozen red reference with identical codec control',
              'sources_sha256':sources, 'source_reference_sha256':sources['reference'],'master_sha256':sources['master'],
              'door_scope_sha256':sources['prior_door_scope'],
              'reference_sha256s':{name:item['sha256'] for name,item in files.items()},
              'fields_sha256':digest(fields),'files':files,'target_focus_sha256':digest(exhibit),
              'frame_count':144,'tail_padding':PAD_FRAMES,'fps':24,'shapes':list(FRAME_SHAPE),
              'local_reference_codec':'h264 yuv420p qp=0, same RGB decode/re-encode and last-frame padding on all targets',
              'field_definitions':{'door':'preceding frozen actual write-back matte',
                  'pigment_scope':'gated dark/mid red chroma attenuation, preserving 709 weighted luma until RGB rounding',
                  'reflection_band':'positive local vertical silver luma ridge and absolute light evidence inside door'},
              'pigment_strength':.36,'reflection_peak_luma_rgb':26.,'focus_frame':FOCUS,'focus_metrics':support,
              'h3_direct_used_as_input':False,'seconds':round(time.perf_counter()-started,3)}
    (out/'targets.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(support,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=WORK)
    run(cli.parse_args().out.resolve())
