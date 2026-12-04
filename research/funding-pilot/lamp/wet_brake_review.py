"""Make a visual review plate from authentic delivered wet-road media."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import moving_brake as m


def main():
    cv2.setNumThreads(1)
    evidence=m.WORK/'wet-transfer'
    fp=m.ROOT/'research/report-fonts'
    bold=ImageFont.truetype(fp/'NotoSansSC-Bold.ttf',35)
    label=ImageFont.truetype(fp/'NotoSansSC-Regular.ttf',22)
    small=ImageFont.truetype(fp/'NotoSansSC-Regular.ttf',17)
    films=[m.exp.high.read(evidence/f'{key}.mp4') for key in ('master','ab','improved')]
    minutes=(39,66,92,119)
    board=Image.new('RGB',(1320,970),'#133141')
    info=ImageDraw.Draw(board)
    info.text((18,12),'雨天行驶中，两次制动能否照到保险杠和湿路',font=bold,fill='#F0F7F7')
    for j,label_text in enumerate(('原 H3 母版','只亮灯芯的 Hypit 对照','三处同步的 Hypit 成片')):
        info.text((20+432*j,66),label_text,font=label,fill='#BEE4E0')
    for i,n in enumerate(minutes):
        y=100+i*216
        for j,film in enumerate(films):
            x=20+432*j
            full=Image.fromarray(film[n]).resize((244,163))
            crop=Image.fromarray(film[n,155:384,5:342]).resize((173,118))
            board.paste(full,(x,y))
            board.paste(crop,(x+246,y+23))
            info.text((x+246,y+143),'局部放大',font=small,fill='#BEE4E0')
        state=('第一次制动' if i==0 else '中间回落' if i==1 else '第二次制动' if i==2 else '制动结束')
        info.text((20,y+166),f'{n/24:.2f} 秒　{state}',font=label,fill='white')
    board.save(evidence/'transfer-comparison.jpg',quality=94,subsampling=0)
    s=m.exp.read(evidence/'summary.json')
    curves=s['results']['series']
    frame=Image.new('RGB',(1380,490),'#EDF5F6')
    d=ImageDraw.Draw(frame)
    d.text((20,11),'实际出片的三处亮度回读',font=bold,fill='#183C4E')
    d.text((23,64),'各曲线测实际发布帧比原片多出的亮度。灯芯、保险杠和路面分别取自己的跟踪区域。',font=label,fill='#335967')
    x0,y0,x1,y1=70,121,1325,392
    most=max(float(max(value)) for value in curves.values())
    ymax=max(10.,np.ceil(most/5)*5+5)
    x=lambda sec:x0+(x1-x0)*sec/6
    y=lambda lum:y1-(y1-y0)*lum/ymax
    d.rectangle((x(2.63),y0,x(2.97),y1),fill='#D5E8E7')
    for tick in range(0,int(ymax),5):
        py=y(tick)
        d.line((x0,py,x1,py),fill='#CDDFE2',width=2)
        d.text((x0-12,py),str(tick),font=small,anchor='rm',fill='#335967')
    for sec in range(7):
        px=x(sec)
        d.line((px,y0,px,y1),fill='#DCE7E9',width=2)
        d.text((px,y1+19),str(sec),font=small,anchor='mt',fill='#335967')
    for j,(key,name,color) in enumerate((('lens_luma','灯芯','#007267'),('bumper_luma','保险杠','#AD602B'),('ground_luma','湿路','#2C6097'))):
        d.line([(x(t),y(v)) for t,v in zip(m.CLOCK,curves[key],strict=True)],fill=color,width=4)
        d.line((x0+190*j,455,x0+190*j+35,455),fill=color,width=5)
        d.text((x0+190*j+43,455),name,font=label,anchor='lm',fill='#335967')
    d.text((x1,y1+47),'时间（秒）',font=small,anchor='rs',fill='#335967')
    frame.save(evidence/'wet-output-traces.jpg',quality=94,optimize=True)

if __name__=='__main__':
    main()
