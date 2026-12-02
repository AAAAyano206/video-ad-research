"""Review raw same-shot candidates by region before native Hypit assembly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import guided_h3 as study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=study.WORK)
    cli.add_argument('--coated',action='store_true')
    cli.add_argument('--fusion',action='store_true')
    args = cli.parse_args()
    out = args.out
    panels = [('silver mother',study.base.MASTER),('prior red',study.START/'red.mp4')]
    if args.fusion:
        panels += [('rank-3 material',out.parent/'material/coated_weight/red.mp4'),
                   ('native guide mix',out/'fusion/mix-52/red.mp4')]
    else:
        panels += [(name,out/name/'red.mp4') for name in study.CASES if (out/name/'lineage.json').is_file()]
        if args.coated and (out/'coated-set/guided/lineage.json').is_file():
            panels.append(('coated guides',out/'coated-set/guided/red.mp4'))
    panels += [('direct H3 only for comparison',study.ROOT/'.runtime/fresh100/sources/direct-red.mp4')]
    boxes = json.loads(study.STRUCTURE.read_bytes())['frame_observations']
    with np.load(out/'guided-fields.npz',allow_pickle=False) as masks:
        alpha,rear = masks['alpha'],masks['rear_guard']>0
    before = study.ref.read_rgb(study.START/'red.mp4').astype(np.float32)
    frames = (32,64,104,134,143)
    width,height = 288,120
    result = Image.new('RGB',(len(panels)*width,len(frames)*height),'#f4f4f4')
    labels = ImageDraw.Draw(result)
    quality = {}
    for k,(name,path) in enumerate(panels):
        rgb = study.ref.read_rgb(path)
        for j,i in enumerate(frames):
            a,b,c,d = (0,83,384,219) if k==len(panels)-1 else boxes[i]['track_box']
            image = Image.fromarray(rgb[i]).crop((max(0,a-9),max(0,b-6),min(384,c+9),min(256,d+6)))
            image.thumbnail((width-4,height-22),Image.Resampling.LANCZOS)
            result.paste(image,(k*width+(width-image.width)//2,j*height+19))
            labels.text((k*width+6,j*height+3),f'{i / 24:.2f}s  |  {name}',fill='black')
        if k in (0,1,len(panels)-1):
            continue
        change = (rgb.astype(np.float32)-before)@study.ref.LUMA
        quality[name] = {'pre_hypit_output_sha256':study.ref.digest(path),
            'mean_abs_luma_difference_in_paint':float(np.mean(np.abs(change[alpha>.2]))),
            'frame_134_vent_guard_pixel_count':int(np.count_nonzero(rear[134])),
            'frame_134_vent_guard_darkened_over_20_levels':int(np.count_nonzero((change[134]<-20.)&rear[134])),
            'pre_hypit_guard_median_absolute_luma_difference':float(np.median(np.abs(change[rear])))}
    label = 'fusion' if args.fusion else 'guided'
    result.save(out/f'{label}-comparison.jpg',quality=94)
    study.ref.dump(out/f'{label}-review.json',quality)
    print(json.dumps(quality,indent=2))


if __name__=='__main__':
    main()
