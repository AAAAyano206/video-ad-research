#!/usr/bin/env python3
"""Show actual rain readback and the archived occlusion mask for two checked frames."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rain_contact import EXAMPLES, HERE, ROOT, module


FONTS = ROOT/'research/report-fonts'
INK, TEAL, GOLD = '#183342', '#00857d', '#bf6a17'


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS/f'NotoSansSC-{"Bold" if bold else "Regular"}.ttf'), size)


def frames_from_files(readback):
    chosen = {}
    paths = {'base': HERE/'evidence/unchanged.mp4', 'v1': HERE/'evidence/registered.mp4',
             'v2': HERE/'visible-evidence/registered.mp4'}

    def read(i, frames):
        if i in EXAMPLES:
            chosen[i] = frames.copy()
        return {}

    readback.paired_rows(paths, read)
    return chosen


def draw_panel(board, surface, frame, role, i, x, y, box, rx, ry):
    scale = 4
    a, b, c, d = box
    w, h = (c-a)*scale, (d-b)*scale
    board.paste(Image.fromarray(frame).crop(box).resize((w, h),Image.Resampling.NEAREST),(x,y+35))
    surface.text((x,y),role,font=font(24,True),fill=INK)
    for (cx, cy, sx, sy), color in [((rx-16,ry-2,18,6),'#51F0CA'),((rx-20,ry+8,25,9),'#F8D55B')]:
        window = (x+(cx-sx-a)*scale,y+35+(cy-sy-b)*scale,x+(cx+sx-a)*scale,y+35+(cy+sy-b)*scale)
        surface.ellipse(window, outline=color, width=4)


def graphic(first, second, readback, frames, cars, wheels):
    board = Image.new('RGB',(1610,1120),'#f1f6f7')
    draw = ImageDraw.Draw(board)
    draw.text((32,17),'飞水接地点：保住车体遮挡，再找可见路面',font=font(43,True),fill=INK)
    draw.text((35,79),'真实 Hypit 解码，同一底板及原声。旧窗仍按原条件判断。右两栏色块只显示解码差。',
              font=font(24),fill='#496470')
    for row, i in enumerate(EXAMPLES):
        chosen = frames[i]
        rx,ry,*_ = wheels[i]
        x,y = round(rx)-55,min(round(ry)-34,256-53)
        box = (x,y,x+94,y+53)
        baseline = chosen['base'].astype(np.float32)
        tinted = baseline.copy()
        tinted[cars[i]] = .65*baseline[cars[i]] + .35*np.array([52,215,158])
        progressive = [tinted]
        for role in ('v1','v2'):
            diff = readback.luma(chosen[role].astype(np.float32)-baseline)
            background = np.repeat((baseline.mean(axis=2)*.43+17)[...,None],3,axis=-1)
            positive = diff > 2.
            background[positive] = [255, 174, 45]
            progressive.append(background)
        panel = (chosen['base'],*progressive)
        for column,(img,label) in enumerate(zip(panel,('关闭新增层','原车体前景蒙版','第一轮增亮 > 2','第二轮增亮 > 2'),strict=True)):
            draw_panel(board,draw,img.astype(np.uint8),label,i,30+397*column,125+314*row,box,rx,ry)
        row_part = second['source_window_visibility'][i]
        one = first['frame_readback'][i]['registered']['narrow_pixels_over_two_levels']
        update = second['visible_road_frame_readback'][i]['registered']['visible_pixels_over_two_levels']
        draw.text((32,377+314*row),f'{i/24:.2f} 秒｜原窄窗前景覆盖 {row_part["foreground_fraction"]:.1%} · '
                  f'第一轮原窄窗 {one} 个增亮点 · 第二轮可见路面窗 {update} 个增亮点',font=font(23),fill=INK)
    draw.text((33,722),'实际成片亮度增量｜第 33–45、96–107 帧窗口',font=font(28,True),fill=INK)
    x0, x1, top, bottom = 113,1575,775,1008
    ymax= max(5., np.ceil(max(row['registered']['visible_positive_luma_mean'] or 0.
                             for row in second['visible_road_frame_readback'])))
    convert = lambda t: x0+(x1-x0)*t/6
    ys = lambda val: bottom-(bottom-top)*val/ymax
    for start,end in ((33,45),(96,107)):
        draw.rectangle((convert(start/24),top,convert(end/24),bottom),fill='#d9e8e7')
    for t in range(7):
        px=convert(t)
        draw.line((px,top,px,bottom), fill='#cddfe5',width=2)
        draw.text((px,bottom+10),str(t),font=font(18),anchor='mt',fill=INK)
    for tick in np.linspace(0,ymax,5):
        draw.line((x0,ys(tick),x1,ys(tick)), fill='#cddfe5',width=2)
        draw.text((x0-12,ys(tick)),f'{tick:.1f}',font=font(17),anchor='rm',fill=INK)
    lines = [(first['frame_readback'],'registered','narrow_positive_luma_mean','#286093','第一轮原窄窗'),
             (second['visible_road_frame_readback'],'delayed','visible_positive_luma_mean',GOLD,'第二轮可见路面 · 迟位'),
             (second['visible_road_frame_readback'],'registered','visible_positive_luma_mean',TEAL,'第二轮可见路面 · 同位')]
    for k,(rows,role,name,color,desc) in enumerate(lines):
        points=[(convert(row['time_s']),ys(row[role][name])) for row in rows if row[role][name] is not None]
        draw.line(points,fill=color,width=4)
        lx=103+k*420
        draw.line((lx,1082,lx+38,1082),fill=color,width=4)
        draw.text((lx+48,1082),desc,font=font(20),anchor='lm',fill=INK)
    draw.text((1540,1044),'时间（秒）',font=font(17),anchor='rm',fill=INK)
    board.save(HERE/'visible-road.png',optimize=True)


def main():
    rain = module('active_rain', ROOT/'research/production-proof/weather/active_rain.py')
    readback = module('scene_measure', HERE.parent/'measure.py')
    _, cars, wheels, _ = rain.load_source()
    results = [json.loads((HERE/key).read_text()) for key in ('results.json','visible-road-results.json')]
    graphic(*results, readback, frames_from_files(readback), cars, wheels)


if __name__ == '__main__':
    main()
