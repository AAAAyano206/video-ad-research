"""Export real demo candidates and compare source-preserving paint changes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

from material_latent import ROOT, WORK, base, ref

sys.path.insert(0,str(ROOT/'research/paint-b-door-directions'))
from publish_directions import verify_lanes
from review_door import delivery, qa, shared, three_way

MASTER = base.MASTER
BEFORE = ROOT/'.runtime/paint-b-band/publish-v2/red-after.mp4'
DIRECT = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'
ORIGINAL = ROOT/'research/paint-b-band/evidence/summary.json'
TRACK = ROOT/'research/fresh100/structure-evidence/master-structure.json'
SAMPLES = (20,64,104,134)
LABELS = {'master':'银灰母版','before':'上一轮 B','direct':'独立 H3 直出',
          'coated_latent':'深红 · 单独潜变量','coated_weight':'深红 · 加隔离权重',
          'soft_weight':'柔光深红 · 隔离权重','coated_weight_firm':'深红加强 · 隔离权重',
          'guided':'双锚 · 权重 0.88','unanchored':'无双锚 · 权重 0.88','stock':'双锚 · 权重 1.0',
          'deep':'双锚 · 3 步','coated-anchors':'材质双锚','coat-guided':'材质权重与双锚融合',
          'silver_wine':'银车潜变量 · 深红','silver_soft':'银车潜变量 · 柔光','silver_wine_full':'银车潜变量 · 深红加强',
          'warm':'隔离权重与暖反光','warm_reduced':'暖反光 · 温和幅度','warm_scoped':'暖反光 · 只限肩线'}


def read(path):
    return json.loads(path.read_bytes())


def audit(master, before, clip, matte):
    protocol = qa.read(qa.PROTOCOL)
    regions = qa.frame_boxes(protocol)
    results = {}
    measures = {}
    unit = np.asarray(protocol['baseline_cases']['red']['target_rgb'],dtype=np.float32)
    unit -= unit.mean()
    unit /= np.linalg.norm(unit)
    for region in ('hood','door'):
        source = qa.track(master,regions[region])
        frames = qa.track(clip,regions[region])
        numbers = qa.paint_metrics(source,frames,unit,protocol['thresholds'])
        results[region] = {'gain_p95_temporal':numbers['flash']['p95_rgb'],
                           'red_coverage_median_pct':numbers['median_coverage_pct']}
    for region in ('glass','wheel'):
        source = qa.track(master,regions[region])
        old = qa.guard_metrics(source,qa.track(before,regions[region]),unit)['median_rgb_mae']
        new = qa.guard_metrics(source,qa.track(clip,regions[region]),unit)['median_rgb_mae']
        measures[region] = {'before':old,'after':new,
                            'passes':new-old<=protocol['thresholds']['guard_rgb_mae_allowance_vs_baseline']}
    cols = clip[134][matte[134]>.50].astype(np.float32)
    if len(cols)<30:
        raise ValueError('Frozen paint matte is empty at review time')
    light = np.quantile(cols@ref.LUMA,[.10,.50,.90])
    background = protocol['fixed_background_xyxy']
    camera = qa.camera_metrics(qa.gradient_patches(master,background),clip,background)
    return {'frames':len(clip),'background_zero_shift_frames':camera['zero_translation_count'],
             'background_p05_gradient_cosine':camera['p05_gradient_cosine'],'paint_regions':results,'guard':measures,
             'focus_134_paint':{'sampled_pixels':len(cols),'red_minus_cyan_median_rgb':float(np.median(cols[:,0]-(cols[:,1]+cols[:,2])*.5)),
                               'luma_p90_minus_p10_rgb':float(light[-1]-light[0]),'luma_median_rgb':float(light[1])}}


def contact(out, clips, names, tracks):
    margin,w,h = 18,304,148
    row_height = 174
    canvas = Image.new('RGB',(len(names)*(w+margin)+margin,102+len(SAMPLES)*row_height),'#edf3f5')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin,10),'同母版真实成片 · 车身阴影与反光对照',font=shared.font(28,True),fill='#143747')
    draw.text((margin,50),'各时点采用原车框。独立 H3 的角度及光照不同，只看材质。',font=shared.font(16),fill='#325768')
    for j,name in enumerate(names):
        draw.text((margin+j*(w+margin),80),LABELS.get(name,name),font=shared.font(16,True),fill='#143747')
    for i,frame in enumerate(SAMPLES):
        top = 105+i*row_height
        draw.text((margin,top),f'{frame/24:.2f} 秒',font=shared.font(15,True),fill='#315667')
        x0,y0,x1,y1 = tracks[frame]
        box = max(0,x0-9),max(0,y0-10),min(384,x1+9),min(256,y1+9)
        for j,name in enumerate(names):
            recorded = Image.fromarray(clips[name][frame])
            picture = recorded.crop((20,75,375,217) if name=='direct' else box)
            scale = min(w/picture.width,h/picture.height)
            picture = picture.resize((round(scale*picture.width),round(scale*picture.height)),Image.Resampling.LANCZOS)
            canvas.paste(picture,(margin+j*(w+margin),top+19))
    canvas.save(out,quality=94,subsampling=0)


def run(cases, out, pick=None):
    out.mkdir(parents=True,exist_ok=True)
    master,before,direct = map(shared.layout,(MASTER,BEFORE,DIRECT))
    original = read(ORIGINAL)
    if any(media['file_sha256']!=original[key]['file_sha256'] for key,media in (('master',master),('after',before),('direct',direct))):
        raise ValueError('The three predecessor media files changed')
    if pick and pick not in cases:
        raise ValueError('Selected candidate is not present')
    lanes = {}
    for name,folder in cases.items():
        proof = read(folder/'lineage.json')
        if proof['master_sha256']!=master['file_sha256']:
            raise ValueError(f'{name} used a different master')
        lane = delivery.prepare_lane(name,LABELS.get(name,name),folder/'red.mp4',None,folder/'lineage.json')
        if not lane['method_selected_input_verified']:
            raise ValueError(f'Unbound latent delivery for {name}')
        lanes[name] = lane
    native = verify_lanes(out,lanes,master)
    clips = {'master':ref.read_rgb(MASTER),'before':ref.read_rgb(BEFORE),'direct':ref.read_rgb(DIRECT)}
    tracks = [row['track_box'] for row in read(TRACK)['frame_observations']]
    with np.load(WORK/'material-source/masks.npz',allow_pickle=False) as data:
        matte = data['paint']
    checks = {'before':audit(clips['master'],clips['before'],clips['before'],matte)}
    for name,lane in lanes.items():
        clips[name] = ref.read_rgb(lane['shown'])
        checks[name] = audit(clips['master'],clips['before'],clips[name],matte)
    for index in range(0,len(cases),4):
        names = ('before',*tuple(cases)[index:index+4],'direct')
        contact(out/f'study-{index//4+1}.jpg',clips,names,tracks)
    result = {'master':master,'before':before,'direct':direct|{'used_as_input':False},
              'measurements':checks,'visual_approval':'pending','hypit':{'operations':native['hypit_local_operations'],
              'wall_s':native['local_wall_s']},'deliveries':{name:{'output':entry['delivered'],
              'lineage_sha256':entry['method_receipt_sha256'],'input':entry['input']} for name,entry in lanes.items()}}
    for name,check in checks.items():
        print(name,check,flush=True)
    if pick:
        selected = out/'research-candidate.mp4'
        shutil.copyfile(lanes[pick]['shown'],selected)
        film = three_way((BEFORE,selected,DIRECT),out,title='红车材质 · 原 H3 潜变量对照',
                         labels=('上一轮 B','本轮潜变量候选',LABELS['direct']))
        if film['pcm48k_sha256']!=master['pcm48k_sha256']:
            raise ValueError('Unexpected audio in comparison')
        contact(out/'comparison.jpg',clips,('master','before',pick,'direct'),tracks)
        result |= {'selected_for_review':pick,'selected':shared.layout(selected),'comparison':film}
    ref.dump(out/'summary.json',result)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--candidate',action='append',required=True,help='case-name=/path/to/candidate-folder')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--pick')
    args = cli.parse_args()
    cases = dict(item.split('=',1) for item in args.candidate)
    run({key:Path(value).resolve() for key,value in cases.items()},args.out.resolve(),args.pick)
