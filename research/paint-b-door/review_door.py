"""Evaluate fixed-reference door gains and present aligned six-second comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

from sweep import B2, HERE, ROOT, WORK, base, folder, ref

sys.path.insert(0, str(HERE.parent/'paint-physics-ab'))
import present as delivery
import quality as qa

shared = delivery.shared
MASTER = base.MASTER
BEFORE = B2/'publish/delivery/variants/variant-001.mp4'
DIRECT = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'
FOCUS = 134


def three_way(clips, out, *, title='门板反光  ·  完整六秒对照',
              labels=('修前  ·  上一版 B','修后  ·  门板强度调整','H3 直出  ·  独立材质对照')):
    width, height = 1196, 326
    positions = (14, 406, 798)
    overlay = Image.new('RGBA',(width,height))
    draw = ImageDraw.Draw(overlay)
    for y0,y1 in ((0,55),(312,height)):
        draw.rectangle((0,y0,width,y1),fill='#101a20')
    draw.text((14,4),title,font=shared.font(21,True),fill='#edf6f3')
    for x,label in zip(positions,labels,strict=True):
        draw.text((x,32),label,font=shared.font(15,True),fill='#d2eae6')
    plate = out/'triptych-overlay.png'
    overlay.save(plate)
    graph = ';'.join(f'[{i}:v]setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{i}]' for i in range(3))
    layout = '|'.join(f'{x}_56' for x in positions)
    graph += f';[v0][v1][v2]xstack=inputs=3:shortest=1:fill=0x101A20:layout={layout},pad={width}:{height}:0:0:color=0x101A20[base]'
    graph += ';[base][3:v]overlay=0:0:eof_action=repeat[out]'
    inputs = [item for path in (*clips,plate) for item in ('-i',path)]
    movie = out/'red-door-comparison.mp4'
    shared.run('ffmpeg','-nostdin','-v','error','-y',*inputs,'-filter_complex_threads',1,'-filter_complex',graph,
               '-map','[out]','-map','0:a:0','-c:v','libx264','-preset','fast','-crf','15','-pix_fmt','yuv420p',
               '-c:a','copy','-movflags','+faststart',movie)
    return {'file':movie.name, **shared.layout(movie,width,height)}


def gain_label(gain, bright=None):
    if bright is None or gain == 1.:
        return f'{gain:g} 倍'
    return f'暗 {gain:g}／亮 {bright:g}'


def focus_figure(path, images, alpha, gain, bright):
    yy, xx = np.where(alpha[FOCUS] > 0)
    x0, x1 = max(0,int(xx.min())-20), min(384,int(xx.max())+18)
    y0, y1 = max(0,int(yy.min())-29), min(256,int(yy.max())+12)
    box = (x0,y0,x1,y1)
    # The independent shot has a different angle. Its crop is separately
    # located on the homologous door solely for material viewing.
    boxes = (box,box,(x0,y0-2,x1,y1-2))
    labels = ('修前 · 上一版 B',f'修后 · 门板 {gain_label(gain,bright)}','H3 直出 · 独立材质对照')
    canvas = Image.new('RGB',(1536,443),'#edf3f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((22,13),'5.58 秒 · 后轮前方门板放大',font=shared.font(31,True),fill='#173645')
    draw.text((22,59),'前两栏同一帧、同一裁切。最右看暗面和倒影质感，车身角度及光照不同。',
              font=shared.font(17),fill='#315566')
    for i,(video,crop,label) in enumerate(zip(images,boxes,labels,strict=True)):
        left = 22+506*i
        draw.text((left,102),label,font=shared.font(19,True),fill='#173645')
        cropped = Image.fromarray(video[FOCUS]).crop(crop)
        scale = min(480/cropped.width,280/cropped.height)
        resized = cropped.resize((round(cropped.width*scale),round(cropped.height*scale)),Image.Resampling.LANCZOS)
        canvas.paste(resized,(left+(480-resized.width)//2,140+(280-resized.height)//2))
    canvas.save(path,quality=95,subsampling=0)
    return [list(x) for x in boxes]


def checks_figure(path, scores, selected, bright):
    canvas = Image.new('RGB',(1360,135+68*len(scores)),'#edf3f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((22,9),'门板强度试验 · 144 帧与 5.58 秒',font=shared.font(28,True),fill='#173645')
    draw.text((22,53),'暗面跨度越大表示暗部越有层次。跨帧差越小表示越稳。各档均用同一参考。',
              font=shared.font(18),fill='#315566')
    positions = (24,240,449,690,914,1122)
    heads = ('门板混合档','整段暗部跨度','5.58 秒暗部','整段波动','5.58 秒波动','样片状态')
    for x,title in zip(positions,heads,strict=True):
        draw.text((x,101),title,font=shared.font(17,True),fill='#173645')
    for i,(gain,value) in enumerate(sorted(scores.items())):
        top=129+i*68
        draw.rectangle((16,top,1344,top+55),fill='#d1e7dd' if gain==selected else '#e3edf0')
        door=value['door']; focus=door['focus_134']
        items=(gain_label(gain,bright),f"{door['dark_span_median_rgb']:.2f}",f"{focus['dark_span_rgb']:.2f}",
               f"{door['direction_jump_p95_rgb']:.2f}",f"{door['flow_focus_134_rgb']:.2f}",
               '本轮对照' if gain==selected else ('原版' if gain==1 else '候选'))
        for x,entry in zip(positions,items,strict=True):
            draw.text((x,top+14),entry,font=shared.font(23,gain==selected),fill='#173645')
    canvas.save(path,quality=94,subsampling=0)


def verify_protection(master, before, after, scorer):
    boxes = scorer.boxes
    limits = scorer.protocol['thresholds']
    background = scorer.protocol['fixed_background_xyxy']
    camera = qa.camera_metrics(qa.gradient_patches(master,background),after,background)
    parts = {}
    for name in ('glass','wheel'):
        source = qa.track(master,boxes[name])
        parts[name] = {}
        for key,picture in (('before',before),('after',after)):
            value = qa.guard_metrics(source,qa.track(picture,boxes[name]),scorer.direction)
            parts[name][key] = value['median_rgb_mae']
        parts[name]['passed'] = parts[name]['after']-parts[name]['before']<=limits['guard_rgb_mae_allowance_vs_baseline']
    return {'background_zero_shift_frames':camera['zero_translation_count'],
            'background_p05_gradient_cosine':camera['p05_gradient_cosine'],'glass_wheel':parts}


def run(sweep, out, gains):
    out.mkdir(parents=True,exist_ok=True)
    master_info,before_info,direct_info = map(shared.layout,(MASTER,BEFORE,DIRECT))
    old = json.loads((HERE.parent/'paint-b-refinement/evidence/summary.json').read_bytes())
    pcm = master_info['pcm48k_sha256']
    if (master_info['file_sha256']!=old['master']['file_sha256'] or before_info['file_sha256']!=old['refined_file']['file_sha256']
            or direct_info['file_sha256']!=old['appearance_control']['file_sha256'] or before_info['pcm48k_sha256']!=pcm):
        raise ValueError('Comparison sources differ from the verified prior round')
    if 1. not in gains:
        raise ValueError('The Hypit comparison must include the reconstructed 1× control')
    lanes = {}
    for gain in gains:
        case = folder(sweep,gain)
        lanes[gain] = delivery.prepare_lane(str(gain),'门板试片',case/'red.mp4',None,case/'lineage.json')
        if not lanes[gain]['method_selected_input_verified']:
            raise ValueError(f'Hypit input lacks a bound latent receipt for gain {gain:g}')
    native_receipt = out/'delivery/delivery.json'
    if native_receipt.is_file():
        native = json.loads(native_receipt.read_bytes())
        if (native['status']!='complete' or native['master']['source_sha256']!=master_info['file_sha256']
                or not native['audio']['pcm_identical_to_source'] or native['hypit_external_provider_requests']
                or len(native['variants'])!=len(lanes)):
            raise ValueError('Existing Hypit delivery does not match the experiment')
        for lane,entry in zip(lanes.values(),native['variants'],strict=True):
            lane['shown'] = out/'delivery'/entry['file']
            observed = shared.layout(lane['shown'])
            if (entry['source_sha256']!=lane['input']['file_sha256'] or observed['file_sha256']!=entry['file_sha256']
                    or observed['pcm48k_sha256']!=pcm):
                raise ValueError('Existing Hypit candidate does not match its latent input or audio')
            lane['delivered'] = {'file':entry['file'], **observed}
    else:
        native = delivery.build(out,list(lanes.values()),master_info['file_sha256'],pcm,8)
    from metrics import DoorScoring, choose
    master,previous = map(ref.read_rgb,(MASTER,BEFORE))
    control = np.load(sweep/'control.npy',allow_pickle=False)
    with np.load(sweep/'door-scope.npz',allow_pickle=False) as data:
        alpha = data['final']
    flows = ref.flow_maps(master)
    before_encoder = DoorScoring(master,control,alpha,flows)
    after_encoder = DoorScoring(master,previous,alpha,flows)
    pre = {1.:before_encoder.measure(control)}
    post = {1.:after_encoder.measure(previous)}
    bound = {}
    for gain,lane in lanes.items():
        case = folder(sweep,gain)
        bound[gain] = {'lineage_sha256':lane['method_receipt_sha256'],'delivered':lane['delivered'],
                       'source_sha256':lane['input']['file_sha256']}
        if gain == 1.:
            continue
        raw = np.load(case/'picture.npy',allow_pickle=False)
        pre[gain] = before_encoder.measure(raw)
        if np.any(raw[alpha==0]!=control[alpha==0]):
            raise ValueError(f'Changed protected pre-encoding pixels in {gain:g}×')
        post[gain] = after_encoder.measure(ref.read_rgb(lane['shown']))
    decision = choose(post, scoped=pre)
    gain = decision['selected_gain']
    if gain == 1.:
        raise ValueError('Review requires a real edited sample even when the control remains preferable')
    final = out/'red-after.mp4'
    shutil.copyfile(lanes[gain]['shown'],final)
    finished = shared.layout(final)
    final_rgb = ref.read_rgb(final)
    compare = three_way((BEFORE,final,DIRECT),out)
    if finished['pcm48k_sha256']!=pcm or compare['pcm48k_sha256']!=pcm:
        raise ValueError('Original audio did not survive the export')
    protected = verify_protection(master,previous,final_rgb,after_encoder)
    replay_rgb = ref.read_rgb(lanes[1.]['shown'])
    control_replay = {'file_sha256_matches_original_delivery':lanes[1.]['delivered']['file_sha256']==before_info['file_sha256'],
                      'decoded_rgb_exact':bool(np.array_equal(replay_rgb,previous)),
                      'same_batch_control_protection':after_encoder.measure(replay_rgb)['protection']}
    common = json.loads((sweep/'sweep.json').read_bytes())
    bright = common.get('bright_door_gain')
    photos = focus_figure(out/'focus-558.jpg',(previous,final_rgb,ref.read_rgb(DIRECT)),alpha,gain,bright)
    checks_figure(out/'gain-checks.jpg',post,gain,bright)
    ledger = {'master':master_info,'before':before_info,'after':finished,'direct':direct_info|{'used_as_input':False},
              'comparison':compare,'selection':decision,'pre_encoding':pre,'post_hypit':post,'candidates':bound,
              'fixed_input':common,'hypit_operations':native['hypit_local_operations'],'hypit_batches':len(native['hypit_builds']),
              'hypit_wall_s':native['local_wall_s'],'focus_frame':FOCUS,'focus_seconds':FOCUS/24.,'focus_boxes':photos,
              'outside_door_pixels_changed_before_encoding':0,'protection_after_hypit':protected,
              'control_replay':control_replay}
    ref.dump(out/'summary.json', ledger)
    print(json.dumps({'decision':decision,'pre':pre[gain],'post':post[gain]},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',type=Path,default=WORK/'sweep')
    parser.add_argument('--out',type=Path,default=WORK/'publish')
    parser.add_argument('--gains',nargs='+',type=float)
    args = parser.parse_args()
    run(args.sweep.resolve(),args.out.resolve(),args.gains or json.loads((args.sweep/'sweep.json').read_bytes())['tested_gains'])
