from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from retime import CLOCK,N,PULSES,ROOT,STAMP,PUBLISHED,close_new_hypit_projects,exp,per_frame_delta,pulse,prepare_archived
from run import prepare_master

def make_plot(folder,positive,control):
    path=ROOT/'research/report-fonts'
    font=ImageFont.truetype(path/'NotoSansSC-Regular.ttf',28)
    bold=ImageFont.truetype(path/'NotoSansSC-Bold.ttf',40)
    image=Image.new('RGB',(1720,595),'#F1F7F7')
    draw=ImageDraw.Draw(image)
    draw.text((28,17),'两次制动灯动作，三处受光同步',font=bold,fill='#17394C')
    draw.text((29,78),'真实 Hypit 成片逐帧回读。各区域相对母版的亮度增量，单位为 8 位亮度级。',font=font,fill='#3C5F6B')
    x0,x1,y0,y1=104,1662,150,469
    rect=lambda sec: x0+(x1-x0)*sec/6.
    pos=lambda j: y1-(y1-y0)*j/21
    draw.rectangle((rect(2.65),y0,rect(2.94),y1),fill='#DAE9E7')
    for item in range(0,21,5):
        y=pos(item)
        draw.line((x0,y,x1,y),fill='#CEDFE1',width=2)
        draw.text((x0-13,y),f'{item}',font=font,anchor='rm',fill='#3C5F6B')
    for i in range(7):
        x=rect(i)
        draw.line((x,y0,x,y1),fill='#DFE9E9',width=2)
        draw.text((x,y1+17),str(i),font=font,anchor='mt',fill='#3C5F6B')
    def curve(values,color,width):
        draw.line([(rect(t),pos(v)) for t,v in zip(CLOCK,values,strict=True)],fill=color,width=width)
    curve(control['lens'],'#92999C',3)
    for key,color in [('lens','#006963'),('bumper','#BE643C'),('ground','#205A97')]:
        curve(positive[key],color,5)
    draw.text((rect(2.795),y0+3),'回到原位置灯',font=ImageFont.truetype(path/'NotoSansSC-Regular.ttf',22),
              anchor='mt',fill='#17394C')
    for i,(label,color) in enumerate([('灯芯','#006963'),('保险杠','#BE643C'),('地面','#205A97'),('等指令总量单段对照','#92999C')]):
        left=[x0,x0+240,x0+500,x0+710][i]
        draw.line((left,548,left+50,548),fill=color,width=5)
        draw.text((left+65,548),label,font=font,anchor='lm',fill='#17394C')
    draw.text((x1,513),'时间（秒）',font=font,anchor='ra',fill='#3C5F6B')
    image.save(folder/'lamp-timing-traces.jpg',quality=94,optimize=True)


def main():
    cv2.setNumThreads(1)
    _,carrier,arrays,settings=prepare_archived()
    out=STAMP/'independent'
    out.mkdir(exist_ok=True)
    with close_new_hypit_projects(out):
        source,mother,sound=prepare_master(out,settings)
        raw=exp.high.read(source)
        archived=exp.high.read(carrier)
        latest=exp.read(STAMP/'metrics.json')
        command=np.maximum.reduce([pulse(*window) for window in PULSES])
        scalar=float(np.sum(command)/np.sum(arrays['power']))
        fit=raw.copy()
        footprint=arrays['scope']>.022
        for i in range(N):
            if arrays['power'][i]>0:
                frame=np.rint(raw[i]+scalar*(archived[i].astype(np.float32)-raw[i])).clip(0,255).astype(np.uint8)
                fit[i,footprint[i]]=frame[footprint[i]]
        raw_candidate=exp.high.read(STAMP/'retime-improved-before-hypit.mp4')
        out_lamp, manifest=exp.perform_hypit(out,raw_candidate,fit,settings,mother,sound,'single-vs-dual')
    baseline=exp.high.read(out_lamp/'master.mp4')
    control=exp.high.read(out_lamp/'ab.mp4')
    verified=exp.high.read(STAMP/'retime/improved.mp4')
    assert latest['manifest']['outputs']['improved']['file_sha256']==exp.digest(STAMP/'retime/improved.mp4')
    assert manifest['outputs']['master']['decoded_rgb_frames_sha256']==latest['manifest']['outputs']['master']['decoded_rgb_frames_sha256']
    assert manifest['outputs']['ab']['decoded_pcm_sha256']==latest['manifest']['outputs']['improved']['decoded_pcm_sha256']
    old=exp.high.read(PUBLISHED/'improved.mp4')
    a,_=per_frame_delta(baseline,old,arrays,command)
    b,tb=per_frame_delta(baseline,control,arrays,command)
    c,tc=per_frame_delta(baseline,verified,arrays,command)
    assert max(b['gap_median_luma_delta'].values())>1.3
    assert max(c['gap_median_luma_delta'].values())<=1.3
    both={'old_continuous':a,'equal_command_energy_continuous_hypit':b,'two_events_hypit':c,
          'scheduled_sum_ratio':scalar,'control_output_file_sha256':exp.digest(out_lamp/'ab.mp4'),
          'positive_output_file_sha256':exp.digest(STAMP/'retime/improved.mp4'),
          'pcm_sha256':manifest['outputs']['ab']['decoded_pcm_sha256'],'independent_hypit_manifest':manifest}
    exp.dump(STAMP/'retime-ablation.json',both)
    make_plot(STAMP,tc,tb)
    print(json.dumps({'negative_gap':b['gap_median_luma_delta'],'new_gap':c['gap_median_luma_delta'],'command_sum_ratio':scalar}))

if __name__=='__main__':
    main()
