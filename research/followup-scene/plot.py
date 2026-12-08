#!/usr/bin/env python3
"""Draw paired archive readback from results.json with repository fonts."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT_ROOT = HERE.parent/'report-fonts'
INK = '#162E42'
MUTED = '#405969'
TEAL = '#087C72'
ORANGE = '#A7512C'
SHADING = '#DFEFED'
GRID = '#D9E3EB'


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_ROOT/f'NotoSansSC-{"Bold" if bold else "Regular"}.ttf'), size)


def panel(d, origin, title, scale, ylabel, data, active, remark):
    x, y = origin
    d.rounded_rectangle((x,y,x+1050,y+560), radius=18, fill='#FFFFFF', outline=GRID, width=2)
    d.text((x+32,y+22),title,font=font(36,True),fill=INK)
    d.text((x+32,y+76),ylabel,font=font(23),fill=MUTED)

    x0, x1, y0, y1 = x+96, x+1009, y+131, y+409

    def plot_x(t):
        return x0 + (x1-x0)*t/6

    def plot_y(value):
        return y1 - (y1-y0)*(value-scale[0])/(scale[-1]-scale[0])

    for index in active:
        d.rectangle((plot_x(max(0,(index-.5)/24)),y0,plot_x((index+.5)/24),y1),fill=SHADING)
    for level in scale:
        q = plot_y(level)
        d.line((x0,q,x1,q),fill='#9BAFB9' if level==0 else GRID,width=2)
        d.text((x0-12,q),f'{level:g}',font=font(20),fill=MUTED,anchor='rm')
    for tick in range(7):
        q = plot_x(tick)
        d.line((q,y0,q,y1),fill=GRID,width=2)
        d.text((q,y1+8),'6 秒' if tick==6 else str(tick),
               font=font(21),fill=MUTED,anchor='mt')

    for n,(label, values) in enumerate(data):
        color = (TEAL,ORANGE)[n]
        previous = None
        for i,value in enumerate(values):
            if value is None:
                previous = None
                continue
            coords = (plot_x(i/24),plot_y(value))
            if previous is not None:
                d.line((*previous,*coords),fill=color,width=5)
            else:
                d.ellipse((coords[0]-2,coords[1]-2,coords[0]+2,coords[1]+2),fill=color)
            previous = coords
        legend_x = x+34+370*n
        d.line((legend_x,y+467,legend_x+48,y+467),fill=color,width=6)
        d.text((legend_x+57,y+467),label,font=font(25),fill=INK,anchor='lm')

    d.text((x+34,y+501),remark,font=font(24),fill=MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infile',type=Path,default=HERE/'results.json')
    parser.add_argument('--out',type=Path,default=HERE/'paired-readback.png')
    args = parser.parse_args()
    records = json.loads(args.infile.read_text(encoding='utf-8'))['cases']
    image = Image.new('RGB',(2240,1320),'#F3F7FA')
    draw = ImageDraw.Draw(image)
    draw.text((48,23),'环境与光学编辑的同帧对照',font=font(49,True),fill=INK)
    draw.text((50,89),'真实 Hypit 归档成片复算｜每个方向 1 个固定母版，画面 144 帧、24 fps，同组音轨一致',
              font=font(27),fill=MUTED)

    def lines(case, *fields):
        rows = records[case]['frame_readback']
        return [(label,[r[key] for r in rows]) for label,key in fields]

    joined = records['environment']['frame_readback']
    early = records['environment']['results']['archive_tracks_on_joint_valid_frames']['first']['metrics']
    shifted = []
    for label,key in [('独立深度','layered_near_minus_far_x'),('同深度','flat_near_minus_far_x')]:
        start = early[key]['median']
        shifted.append((label,[r[key]-start if r[key] is not None else None for r in joined]))
    all_environment = [v for _,series in shifted for v in series if v is not None]
    lowest = min(-60, int(min(all_environment)//20)*20)
    highest = max(40, (int(max(all_environment)//20)+1)*20)
    panel(draw,(48,144),'A  环境几何｜近杆相对远立面',range(lowest,highest+1,20),'相对早段中位数的变化（像素）',shifted,
          [i for i in range(144) if 6 <= i <= 23 or 114 <= i <= 135],
          '早晚窗口，分层 −37.96 px；同深度 +1.18 px')

    rows = records['weather']['frame_readback']
    weather = lines('weather',('飞水正位相','active_spray_positive_luma'),
                    ('迟 26 帧','late_spray_positive_luma'))
    highest = max(10, int(max(v for _,series in weather for v in series)//2+1)*2)
    panel(draw,(1144,144),'B  天气｜近轮飞水',range(0,highest+1,2), '相对有雨无飞水的正亮度均值（码值）',weather,
          [r['frame'] for r in rows if r['scheduled_power']>=.5 and r['delayed_power']<=.08],
          '首窗中位均为 0；次窗中位 2.984 / 0.578')

    rows = records['sunrise']['frame_readback']
    panel(draw,(48,730),'C  光照｜投影暗化方向',[-1,-.5,0,.5,1],'右减左暗化份额（负值表示左侧占优）',
          lines('sunrise',('同向约束','coupled_right_minus_left_share'),
                ('反方向控制','opposite_right_minus_left_share')),
          [r['frame'] for r in rows if r['holdout']],
          '保留窗 50/50 同帧反向，中位 −0.196 / +0.996')

    rows = records['lamps']['frame_readback']
    lamp = lines('lamps',('双脉冲','two_lens_mean_luma'),('等指令量单脉冲','single_lens_mean_luma'))
    panel(draw,(1144,730),'D  车灯｜两次制动间隙',[-1,0,2,4,6,8],'同母版尾灯多边形的亮度差（码值）',lamp,
          [r['frame'] for r in rows if 2.65 <= r['time_s'] <= 2.94],
          '7 帧间隙，中位 −0.231 / +4.156')
    image.save(args.out,optimize=True)


if __name__ == '__main__':
    main()
