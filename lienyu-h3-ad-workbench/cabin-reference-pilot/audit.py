"""Decode eight original model outputs, quantify image and audio preservation, and plot the native frames."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'results'
OLD = ROOT.parent/'cabin-passenger-pilot'/'results'
DESIGN = json.loads((ROOT/'design.json').read_text())
T = DESIGN['eval_frames']


def cmd(args):
    return subprocess.check_output(args)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def video(path):
    data=cmd(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','-'])
    f=np.frombuffer(data,dtype=np.uint8).reshape(-1,256,384,3)
    info=json.loads(cmd(['ffprobe','-v','error','-of','json','-show_streams',str(path)]))
    v=next(s for s in info['streams'] if s['codec_type']=='video')
    assert (len(f),v['r_frame_rate'],int(v['width']),int(v['height']))==(144,'24/1',384,256)
    pcm=cmd(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-c:a','pcm_s16le','-f','s16le','-'])
    return f,sha(pcm)


def mad(x,y):
    return round(float(np.abs(x.astype(np.int16)-y.astype(np.int16)).mean()),3)


def write(name,obj):
    (RESULTS/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def load_font(path,size):
    return ImageFont.truetype(path,size)


def contact(frames,font,dense=False):
    """Each historical and experimental clip shown at the same, non-initial times."""
    rows=([(seed,arm,kind) for seed in DESIGN['seeds'] for arm in ['empty','occupied']
                for kind in ['first_frame']] if dense else
          [(seed,'occupied',kind) for seed in DESIGN['seeds'] for kind in ['text','first_frame']])
    times = [0,12,48,84,120,143] if dense else T
    iw,ih=(230,153) if dense else (294,196)
    indent=198 if dense else 224
    top=104;header_font=load_font(font,34);small=load_font(font,22);body=load_font(font,23)
    sheet=Image.new('RGB',(indent+(iw+6)*len(times)+12,top+(ih+7)*len(rows)+10),'#f5f8f7')
    draw=ImageDraw.Draw(sheet)
    draw.text((15,10),'空座与已就坐参考的两组原 H3 成片' if dense else
                '同样要求“开场已经坐好”，增加首帧前后的结果',font=header_font,fill='#173741')
    for j,t in enumerate(times):
        draw.text((indent+j*(iw+6),62),f'{t/24:.2f} 秒　帧 {t}',font=small,fill='#254e55')
    for i,(seed,arm,kind) in enumerate(rows):
        y=top+i*(ih+7)
        for j,s in enumerate([str(seed), '自由文字' if kind=='text' else '首帧条件','空副驾' if arm=='empty' else '黄衣乘客']):
            draw.text((16,y+24+j*34),s,font=body,fill='#195764')
        for j,t in enumerate(times):
            im=Image.fromarray(frames[(seed,arm,kind)][t]).resize((iw,ih),Image.Resampling.LANCZOS)
            sheet.paste(im,(indent+j*(iw+6),y))
    sheet.save(RESULTS/('states.jpg' if dense else 'comparison.jpg'),quality=91)


def main(font):
    resources=json.loads((RESULTS/'remote-receipt.json').read_text())
    assert resources['design_sha256']==sha((ROOT/'design.json').read_bytes())
    rec={k['case']:k for k in resources['runs']}
    fr={}; audio={};metrics={}
    for seed in DESIGN['seeds']:
        for arm in DESIGN['arms']:
            key=f'{seed}-{arm}'
            refpng=ROOT/'inputs'/f'{key}.png'
            ref=np.asarray(Image.open(refpng).convert('RGB'))
            assert sha(refpng.read_bytes())==rec[key]['first_frame_sha256']
            for kind,base in [('text',OLD),('first_frame',RESULTS)]:
                clip=base/key/'video.mp4'
                f,a=video(clip);fr[seed,arm,kind]=f;audio[seed,arm,kind]=a
                if kind=='first_frame':assert sha(clip.read_bytes())==rec[key]['video_sha256']
                elif arm=='empty':assert sha(clip.read_bytes())==DESIGN['references'][key]['empty_source']
                elif arm=='occupied':assert sha(clip.read_bytes())==DESIGN['references'][key]['occupied_source']
                metrics[key+'-'+kind]={
                    'frames':len(f),'distinct_rgb_frames':len({sha(frame.tobytes()) for frame in f}),
                    'first_to_last_rgb_mae':mad(f[0],f[-1]),
                    'mean_adjacent_frame_rgb_mae':mad(f[1:],f[:-1]),
                    'driver_side_after_frame_zero_rgb_mae_to_input':mad(f[1:,:,214:],ref[None,:,214:]),
                    'audio_sha256':a,
                }
    pair_results={}
    for seed in DESIGN['seeds']:
        pair_results[str(seed)]={}
        for kind in ['text','first_frame']:
            left=fr[seed,'empty',kind][1:,:,214:];right=fr[seed,'occupied',kind][1:,:,214:]
            pair_results[str(seed)][kind]={
                'between_empty_and_occupied_right_roi_mae':mad(left,right),
                'decoded_audio_same_across_states':audio[seed,'empty',kind]==audio[seed,'occupied',kind],
            }
    write('quality-measurements.json',{'sample_points':T,'physical_roi':'x214..383, y0..255, RGB values 0..255; all 143 frames after frame zero',
        'cases':metrics,'paired':pair_results,
        'audio_same_as_prior_text':{f'{s}-{a}':audio[s,a,'text']==audio[s,a,'first_frame'] for s in DESIGN['seeds'] for a in DESIGN['arms']}})
    contact(fr,font);contact(fr,font,True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--font',default='/System/Library/Fonts/STHeiti Medium.ttc')
    main(p.parse_args().font)
