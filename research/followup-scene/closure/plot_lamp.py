#!/usr/bin/env python3
"""Plot decoded wet-road changes for the existing pair of brake-order clips."""

import json

from PIL import Image, ImageDraw

from plot import HERE, INK, font


def main():
    result = json.loads((HERE/'wet-lamp-results.json').read_text())
    image = Image.new('RGB',(1560,685),'#f2f7f8')
    draw = ImageDraw.Draw(image)
    draw.text((31,14),'湿路行驶：交换两次制动的强弱次序',font=font(43,True),fill=INK)
    draw.text((32,79),'读取四条已归档 Hypit 实片。纵轴为相对同一原片的解码亮度变化，单位是 8 位码值。',
              font=font(24),fill='#496470')
    rows = result['frame_readback']
    arms=[('first_soft','先弱后强','#00877c'),('first_strong','先强后弱','#ba661d'),('control','原双脉冲','#697b85')]
    for col, (region,label) in enumerate((('lens','尾灯镜片'),('wet_road','湿路反光粗窗'))):
        x0,x1,top,bottom=90+770*col,754+770*col,177,500
        minimum=-1.
        maximum=5*round(max(row[role][region] for row in rows for role,_,_ in arms)/5)+5
        xpos=lambda t: x0+(x1-x0)*t/6
        ypos=lambda value: bottom-(bottom-top)*(value-minimum)/(maximum-minimum)
        draw.text((x0-5,134),label,font=font(26,True),fill=INK)
        for lo,hi in ((35,56),(78,104)):
            draw.rectangle((xpos(lo/24),top,xpos(hi/24),bottom),fill='#d5e7e7')
        draw.rectangle((xpos(64/24),top,xpos(71/24),bottom),fill='#fbebd8')
        for idx in range(7):
            x=xpos(idx)
            draw.line((x,top,x,bottom),fill='#c9dde0',width=2)
            draw.text((x,bottom+13),str(idx),font=font(17),anchor='mt',fill=INK)
        for idx in range(0,maximum+1,5):
            y=ypos(idx)
            draw.line((x0,y,x1,y),fill='#c9dde0',width=2)
            draw.text((x0-13,y),str(idx),font=font(17),anchor='rm',fill=INK)
        for role,_,color in arms[::-1]:
            draw.line([(xpos(row['time_s']),ypos(row[role][region])) for row in rows], fill=color,width=4)
        m=[item['median_strong_minus_weak_luma'][region] for item in result['windows']]
        draw.text((x0-3,550),f'强减弱中位数：第一段 {m[0]:.2f}；第二段 {m[1]:.2f}',font=font(21),fill=INK)
        draw.text((x1,542),'时间（秒）',font=font(16),anchor='rt',fill='#496470')
    for j,(_,label,color) in enumerate(arms):
        x=97+j*430
        draw.line((x,634,x+47,634),fill=color,width=5)
        draw.text((x+56,634),label,font=font(22),anchor='lm',fill=INK)
    image.save(HERE/'wet-lamp-readback.png',optimize=True)


if __name__ == '__main__':
    main()
