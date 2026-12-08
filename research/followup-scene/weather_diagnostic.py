#!/usr/bin/env python3
"""Exploratory two-frame spatial audit following the frozen weather measurement."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from measure import HERE, RAIN, ellipse, load, luma, paired_rows, rgbmae

WIDTH, HEIGHT = 384, 256
NARROW, WIDE = (18, 6), (31, 15)
FRAMES = (40, 100)
BIT_LEVEL = 2
TEAL, GOLD = '#49F6D4', '#FFE369'
INK = '#162E42'
FONTS = HERE.parent/'report-fonts'
PATHS = {'active': RAIN/'audit-active-light-rain.mp4',
         'late': RAIN/'audit-spray-delay.mp4',
         'no_spray': RAIN/'audit-no-tire-spray.mp4'}


def font(points, bold=False):
    return ImageFont.truetype(str(FONTS/f'NotoSansSC-{"Bold" if bold else "Regular"}.ttf'),points)


def region_metrics(diff, mask):
    delta = luma(diff)[mask]
    rgb = rgbmae(diff)[mask]
    return {'pixels': int(mask.sum()), 'rgb_changed': int(np.count_nonzero(rgb)),
            'rgb_mae_gt_2': int(np.count_nonzero(rgb > BIT_LEVEL)),
            'luma_gt_2': int(np.count_nonzero(delta > BIT_LEVEL)),
            'luma_lt_minus_2': int(np.count_nonzero(delta < -BIT_LEVEL)),
            'luma_min': float(delta.min()), 'luma_max': float(delta.max())}


def diagnostic():
    poses = load(RAIN/'review.json')['original_source']['wheels_native_pixels']
    yy, xx = np.ogrid[:HEIGHT,:WIDTH]
    pictures = {}

    def measure(i, frames):
        if i not in FRAMES:
            return {}
        rx,ry,*_ = poses[i]
        cx,cy = rx-16,ry-2
        masks = {'narrow': ellipse(xx,yy,cx,cy,*NARROW), 'widened': ellipse(xx,yy,cx,cy,*WIDE),
                 'whole': np.ones((HEIGHT,WIDTH),bool)}
        baseline = frames['no_spray'].astype(np.float32)
        selected = {key: frames[key]-baseline for key in ('active','late')}
        pictures[i] = (frames['no_spray'],frames['active'],luma(selected['active']),cx,cy)
        return {'roi_center': [cx,cy], **{arm: {region: region_metrics(diff,mask)
                        for region,mask in masks.items()} for arm,diff in selected.items()}}

    manifest, rows = paired_rows(PATHS,measure)
    return manifest,[r for r in rows if r['frame'] in FRAMES],pictures


def make_board(pictures, rows, output):
    image = Image.new('RGB',(1930,974),'#F2F7FA')
    draw = ImageDraw.Draw(image)
    draw.text((33,16),'飞水首段｜冻结近轮窗口与轮后散射',font=font(48,True),fill=INK)
    draw.text((35,82),'事后定位诊断。两行均为原归档视频同一时刻。颜色只标识解码差分和空间测量窗口。',font=font(30),fill='#3E5968')
    multiplier = 5
    width,height = 596,290

    for r,row in enumerate(rows):
        i = row['frame']
        baseline,active,delta,cx,cy = pictures[i]
        x0, y0 = round(cx)-62, min(round(cy)-31,HEIGHT-height//multiplier)
        box = (x0,y0,x0+width//multiplier,y0+height//multiplier)
        context = baseline.mean(axis=-1).astype(np.float32)
        colored = np.repeat((context*.43+18)[...,None],3,axis=2)
        pos,neg = delta > BIT_LEVEL,delta < -BIT_LEVEL
        colored[pos] = np.column_stack([np.full(pos.sum(),255),180-np.clip(6*delta[pos],0,100),
                                         np.full(pos.sum(),36)])
        colored[neg] = np.array([74,171,251])
        heat = colored.astype(np.uint8)
        y = 141+r*365
        for n,(data,title) in enumerate([(baseline,'飞水关闭'),(active,'飞水正位相'),(heat,'正排减关闭｜亮度差')]):
            x = 32+633*n
            pic = Image.fromarray(data).crop(box).resize((width,height),Image.Resampling.NEAREST)
            image.paste(pic,(x,y+33))
            draw.text((x,y),f'帧 {i:03d} · {title}',font=font(27,True),fill=INK)
            if n > 0:
                for (rx,ry),color in [(WIDE,GOLD),(NARROW,TEAL)]:
                    draw.ellipse((x+(cx-rx-x0)*multiplier,y+33+(cy-ry-y0)*multiplier,
                                  x+(cx+rx-x0)*multiplier,y+33+(cy+ry-y0)*multiplier),
                                 outline=color,width=4)
        pair = [row['active'][key]['luma_gt_2'] for key in ('narrow','widened')]
        control = [row['late'][key]['luma_gt_2'] for key in ('narrow','widened')]
        draw.text((33,y+325),f'亮度差 >2 的像素｜窄窗 正排 {pair[0]}，迟排 {control[0]}｜宽窗 正排 {pair[1]}，迟排 {control[1]}',
                  font=font(25),fill=INK)
    for x,color,label in [(34,TEAL,'冻结窄窗 18 × 6'),(428,GOLD,'事后宽窗 31 × 15'),
                          (826,'#FF9730','亮度差 >2'),(1219,'#4AABFB','亮度差 <−2')]:
        draw.rounded_rectangle((x,915,x+42,942),radius=3,fill=color,outline='#A0ACA5',width=2)
        draw.text((x+58,928),label,font=font(27),anchor='lm',fill=INK)
    image.save(output,optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'weather-spatial-diagnostic.json')
    parser.add_argument('--figure',type=Path,default=HERE/'weather-spatial-diagnostic.png')
    args = parser.parse_args()
    manifest,rows,pictures = diagnostic()
    result = {'kind': 'posthoc_location_diagnostic_excluded_from_primary_gate',
              'narrow_radii_px': NARROW, 'widened_radii_px': WIDE, 'luma_threshold_code_levels': BIT_LEVEL,
              'manifest': manifest, 'frames': rows}
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    make_board(pictures,rows,args.figure)


if __name__ == '__main__':
    main()
