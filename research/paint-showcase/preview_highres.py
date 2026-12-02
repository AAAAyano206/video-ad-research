"""Make an honest matched-size comparison from native Hypit exports."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from compare import DIRECT, MASTER, WORK, read, ref, shared

WIDTH, HEIGHT = 576,384
PCM = 'pcm48k_sha256'


def run(folder, out, highres, control_label, candidate_label):
    out.mkdir(parents=True,exist_ok=True)
    native_source = highres/'red.mp4'
    master = folder/'delivery/master.mp4'
    control = folder/'delivery/variants/variant-001.mp4'
    candidate = folder/'delivery/variants/variant-002.mp4'
    record = read(folder/'delivery/delivery.json')
    methods = read(highres/'lineage.json')
    proof = read(folder/'lineage.json')
    original = shared.layout(MASTER)
    original_h3 = shared.layout(DIRECT)
    media = [shared.layout(path,WIDTH,HEIGHT) for path in (master,control,candidate)]
    source_only = methods.get('no_direct_h3_as_input') is True or methods.get('h3_direct_used_as_input') is False
    if (methods['master_sha256']!=original['file_sha256'] or not source_only
            or record['status']!='complete' or record['variant_count']!=2
            or ref.digest(native_source)!=record['variants'][1]['source_sha256']
            or ref.digest(native_source)!=methods['selected_picture_sha256']):
        raise ValueError('Native H3 input or Hypit delivery differs from its proof')
    for info, archived in zip(media,(record['master'],*record['variants']),strict=True):
        if info['file_sha256']!=archived['file_sha256'] or info[PCM]!=original[PCM]:
            raise ValueError('Re-read high resolution video or its audio differs')
    width,height = 4*14+3*WIDTH, HEIGHT+72
    positions = (14,WIDTH+28,2*WIDTH+42)
    labels = (control_label,candidate_label,'独立 H3 直出 · 材质对照')
    plate = Image.new('RGBA',(width,height))
    draw = ImageDraw.Draw(plate)
    draw.rectangle((0,0,width,56),fill='#102128')
    draw.rectangle((0,57+HEIGHT,width,height),fill='#102128')
    draw.text((14,4),'原 H3 潜空间材质精修 · 同源完整片',font=shared.font(24,True),fill='#eef6f5')
    for x,label in zip(positions,labels,strict=True):
        draw.text((x,34),label,font=shared.font(17,True),fill='#c9e8e2')
    overlay = out/'layout.png'
    plate.save(overlay)
    comparison = out/'highres-comparison.mp4'
    display_filter = ';'.join(f'[{i}:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,setpts=PTS-STARTPTS[v{i}]' for i in range(3))
    grid = '|'.join(f'{x}_56' for x in positions)
    display_filter += f';[v0][v1][v2]xstack=inputs=3:shortest=1:fill=0x102128:layout={grid},'
    display_filter += f'pad={width}:{height}:0:0:color=0x102128[grid];[grid][3:v]overlay=eof_action=repeat[v]'
    shared.run('ffmpeg','-nostdin','-v','error','-y','-i',control,'-i',candidate,'-i',DIRECT,'-i',overlay,
               '-filter_complex_threads',1,'-filter_complex',display_filter,'-map','[v]','-map','1:a:0',
               '-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',comparison)
    watch = shared.layout(comparison,width,height)
    if watch[PCM]!=original[PCM]:
        raise ValueError('Comparison did not retain original decoded audio')
    figure = out/'focus-558.jpg'
    shared.run('ffmpeg','-nostdin','-v','error','-y','-ss','5.583333','-i',comparison,'-frames:v','1',
               '-q:v','2','-threads','1',figure)
    ref.dump(out/'summary.json',{'master':media[0],'control':media[1],'selected':media[2],
        'direct':original_h3|{'used_as_input':False},'comparison':watch,'focus_seconds':134/24.,
        'native_h3_receipt_sha256':ref.digest(highres/'lineage.json'),'hypit_delivery_sha256':ref.digest(folder/'delivery/delivery.json'),
        'hypit_lineage_sha256':ref.digest(folder/'lineage.json'),'hypit_source_proof':proof,
        'comparison_labels':list(labels),'visual_approval':'pending','indistinguishable_from_h3_demonstrated':False})
    print('Verified native 576×384 delivery, three-way video and original audio',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=WORK/'highres')
    parser.add_argument('--delivery',type=Path,default=WORK/'highres/hypit-ab')
    parser.add_argument('--out',type=Path,default=WORK/'highres/preview')
    parser.add_argument('--control-label',default='同源 384×256 试片 · 放大对照')
    parser.add_argument('--candidate-label',default='576×384 · 原 H3 潜变量精修，Hypit 导出')
    args = parser.parse_args()
    run(args.delivery.resolve(),args.out.resolve(),args.source.resolve(),args.control_label,args.candidate_label)
