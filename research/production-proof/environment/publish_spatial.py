"""Archive actual native-input environment media, bindings and reviewed same-frame evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatial_pass import ROOT, N, FONT, MOTHER, DONOR, DONOR_FRAME, LAMP_HEAD, LAMP_STALK, ff, read_frames, sha, write_json
from assess_spatial import load


def stream_info(file):
    result=load_json(ff('ffprobe','-v','error','-show_streams','-show_format','-of','json',file))
    video=next(s for s in result['streams'] if s['codec_type']=='video')
    audio=next(s for s in result['streams'] if s['codec_type']=='audio')
    if video['nb_frames']!='144' or video['avg_frame_rate']!='24/1' or abs(float(video['duration'])-6)>1.e-5:
        raise ValueError(f'Invalid media clock: {file.name}')
    return {'video':{k:video[k] for k in ('profile','codec_name','width','height','nb_frames','avg_frame_rate','duration')},
            'audio':{k:audio[k] for k in ('codec_name','sample_rate','channels','duration')}}


def load_json(value):
    return json.loads(value)


def rgb_graph(path, values):
    tracks=values['tracks']
    board=Image.new('RGB',(1160,526),'#102a38')
    d=ImageDraw.Draw(board)
    big=ImageFont.truetype(FONT,29)
    normal=ImageFont.truetype(FONT,18)
    d.text((32,22),'六秒内，灯柱与建筑的横向位移',font=big,fill='white')
    d.text((32,60),'从实际 Hypit 画面识别；左移为负。按第 0.50–0.96 秒的实际中位数归零。',font=normal,fill='#b5e1e9')
    x0,y0,x1,y1=105,121,1102,432
    values_list=[('near_post','#ecbc72','分层时，前方灯柱'),
                 ('facade','#94d5c9','中景建筑'),
                 ('same_depth_post','#c7b0ef','平面反例，灯柱跟随建筑')]
    minpos,maxpos=-122,30
    def ycoord(v):
        return y1-(v-minpos)/(maxpos-minpos)*(y1-y0)
    for x in range(7):
        loc=x0+(x1-x0)*x/6
        d.line((loc,y0,loc,y1),fill='#335363',width=1)
        d.text((loc-6,y1+8),f'{x}',font=normal,fill='#c4e6e8')
    for y in (-120,-90,-60,-30,0,30):
        loc=ycoord(y)
        d.line((x0,loc,x1,loc),fill='#335363' if y else '#779bab',width=1)
        d.text((40,loc-8),str(y),font=normal,fill='#c4e6e8')
    d.text((32,y0-32),'像素',font=normal,fill='#c4e6e8')
    d.text((x1-28,y1+30),'秒',font=normal,fill='#c4e6e8')
    for col,(key,color,label) in enumerate(values_list):
        source=np.asarray([np.nan if x is None else x for x in tracks[key]],dtype=np.float32)
        source-=np.nanmedian(source[12:24])
        points=[]
        for idx,item in enumerate(source):
            if not np.isfinite(item):
                if len(points)>1:
                    d.line(points,fill=color,width=4)
                points=[]
                continue
            points.append((x0+(x1-x0)*idx/(7*24-24),ycoord(item)))
        if len(points)>1:
            d.line(points,fill=color,width=4)
        left=111+col*309
        d.line((left,494,left+25,494),fill=color,width=5)
        d.text((left+36,483),label,font=normal,fill='#e6f2f2')
    board.save(path,quality=95,subsampling=0)


def close_inspection(path, run):
    labels=(('layered','灯柱运动与原漆面响应'),
            ('flat-depth','平面负对照'),
            ('no-reflection','关闭玻璃、肩线反光'),
            ('same-stage-mother','对应时刻的原母版'))
    selected=(10,35,73,117,134)
    frame_sets={k:read_frames(run/f'{k}.mp4') for k,_ in labels}
    board=Image.new('RGB',(1472,82+166*len(selected)),'#142938')
    d=ImageDraw.Draw(board)
    title=ImageFont.truetype(FONT,31)
    normal=ImageFont.truetype(FONT,19)
    d.text((24,13),'灯柱从车后经过，车漆与车窗取得新环境反光',fill='white',font=title)
    d.text((24,50),'实际 Hypit 成片的同秒局部。本例锁住玻璃内驾驶员、道路与车轮。',fill='#c4e8eb',font=normal)
    for row,t in enumerate(selected):
        y=78+row*166
        for col,(key,name) in enumerate(labels):
            x=22+361*col
            image=Image.fromarray(frame_sets[key][t]).crop((60,78,563,247))
            image=image.resize((350,118),Image.Resampling.LANCZOS)
            d.text((x,y+4),f'{t/24:.2f} 秒  {name}',fill='#eaf6f6',font=normal)
            board.paste(image,(x,y+30))
    board.save(path,quality=94,subsampling=0)


def source_geometry_panel(path, run):
    legacy=ROOT/'research/mixed-order-pilot/media/environment-02-repair.mp4'
    def extract(path, frame, width, height):
        payload=ff('ffmpeg','-v','error','-nostdin','-threads',1,'-i',path,'-vf',
                   f'select=eq(n\\,{frame})', '-frames:v',1,'-an','-pix_fmt','rgb24','-f','rawvideo','-')
        return Image.frombytes('RGB',(width,height),payload)
    donor=extract(DONOR,DONOR_FRAME,384,256)
    former=extract(legacy,36,384,256)
    current=extract(run/'layered.mp4',36,576,384)
    img=Image.new('RGB',(1470,414),'#142938')
    d=ImageDraw.Draw(img)
    large=ImageFont.truetype(FONT,31)
    small=ImageFont.truetype(FONT,20)
    d.text((16,10),'同一博物馆素材，改变的是景物之间的关系',fill='white',font=large)
    d.text((16,48),'左列是参考档案第 10 帧，后两列是同一母版的 1.50 秒实际输出。',fill='#b1e0e9',font=small)
    for i,(source,label) in enumerate(((donor,'档案 H3 供体'),(former,'前次修正版 · 仍有海色接缝'),
                                       (current,'新成片 · 灯柱和建筑各有相对运动'))):
        x=14+488*i
        info=source.resize((448,298),Image.Resampling.LANCZOS)
        if i==0:
            trace=ImageDraw.Draw(info)
            trace.line([(float(q[0])*448/384,float(q[1])*298/256) for q in np.vstack((LAMP_HEAD,LAMP_HEAD[0]))],
                       fill='#f3c861',width=2)
            trace.line([(float(q[0])*448/384,float(q[1])*298/256) for q in np.vstack((LAMP_STALK,LAMP_STALK[0]))],
                       fill='#f3c861',width=2)
        img.paste(info,(x,83))
        d.text((x,386),label,fill='white',font=small)
    img.save(path,quality=95,subsampling=0)


def publish(work):
    run=work/'actual-run'
    output=ROOT/'research/production-proof/environment'
    evidence=output/'evidence'
    evidence.mkdir(parents=True,exist_ok=True)
    measurements=load(run/'metrics.json')
    media=load(run/'render.json')
    if media['no_vae_preview_only'] or sum(measurements['checks'].values())!=len(measurements['checks']):
        raise ValueError('Do not archive a passed case unless actual native VAE and all gates are verified')
    if measurements['report_input_sha256']!=sha(run/'render.json'):
        raise ValueError('Local actual-output manifest has changed')
    passthrough={'source-original.mp4':MOTHER,'scene-layered-audit.mp4':run/'layered.mp4',
                 'flat-depth-audit.mp4':run/'flat-depth.mp4','reflection-off-audit.mp4':run/'no-reflection.mp4'}
    all_media={}
    for target,source in passthrough.items():
        framed=evidence/target
        shutil.copyfile(source,framed)
        all_media[target]=stream_info(framed)|{'sha256':sha(framed),'source_sha256':sha(source)}
    for name,key in (('scene-layered.mp4','layered'),('flat-depth.mp4','flat-depth'),('reflection-off.mp4','no-reflection')):
        original=run/f'{key}.mp4'
        proxy=evidence/name
        ff('ffmpeg','-v','error','-nostdin','-y','-threads',1,'-i',original,'-map','0:v:0','-map','0:a:0',
           '-c:v','libx264','-preset','fast','-crf',17,'-threads',1,'-profile:v','high','-pix_fmt','yuv420p',
           '-movflags','+faststart','-c:a','copy',proxy)
        all_media[name]=stream_info(proxy)|{'sha256':sha(proxy),'source_audit_sha256':sha(original),
                                           'label':'web presentation proxy, visual verification uses actual audit files'}
    rgb_graph(evidence/'relative-tracks.jpg',measurements)
    close_inspection(evidence/'same-time-optics.jpg',run)
    shutil.copyfile(run/'comparison.jpg',evidence/'same-time.jpg')
    shutil.copyfile(work/'guide.jpg',evidence/'geometry-guide.jpg')
    source_geometry_panel(evidence/'source-geometry.jpg',run)
    write_json(evidence/'record.json',measurements|{'published_media':all_media,'lineage':media['lineage'],
                 'original_audio':media['original_pcm_hash'],'hypit':media['hypit'],
                 'elapsed_local_delivery_and_model_delta_s':media['elapsed_s'],
                 'guide_sha256':sha(work/'guide.json'),
                 'geometry_optics_preview':load(work/'preview-run/metrics.json')['checks']})
    write_readme(output, measurements, media)
    for file in ('spatial_pass.py','native_and_delivery.py','assess_spatial.py','publish_spatial.py'):
        shutil.copyfile(Path(__file__).with_name(file),output/file)


def write_readme(output, measurements, media):
    v=measurements['measurements']
    passes=sum(measurements['checks'].values())
    scene=media['lineage']
    ops=scene['cpu_vae_receipts']
    sec=sum(x['seconds'] for x in ops)
    guard=scene['isolated_rank3']
    elapsed=media['elapsed_s']
    build=media['hypit']['local_wall_s']
    (output/'README.md').write_text(f'''# 中近景替换 · 行驶镜头的博物馆入口

**用同一条原 H3 海岸公路的运镜和银车，产出六秒博物馆入口样片，{passes}/{len(measurements['checks'])} 项检查通过。** 背景来自可核验的原 H3 博物馆第 10 帧。把临路灯柱和后方建筑拆开后，灯柱在实际成片中多移动 **{v['near_minus_facade_displacement_px']:.2f} 像素**。把它们绑在同一个深度的对照中，位移差只有 **{abs(v['same_depth_post_minus_facade_displacement_px']):.2f} 像素**。

![实际成片、同深度负对照和关闭反光的同秒对比](evidence/same-time.jpg)

## 先定位镜头运动，再分层改变环境

1. 保留母版道路、车、护栏及原声。先用原护栏附近的纹理连续跟踪近处移动，再用原天空中的远处点估计相对镜头转向。母版护栏约束沿海一侧的遮挡顺序。
2. 档案第 10 帧没有供体车辆，把实有的混凝土翼楼、玻璃幕墙、草带和灯柱作为取样素材。提取灯柱并补齐它原先遮盖的小片立面。灯柱靠近道路，建筑位于它后方。两层采用不同幅度的相对运动，车身所在范围保持在灯柱前面。把灯柱跟建筑绑在同一层，是这一步的失败对照。位移是影像尺度下的相对像素测量，无需推断真实场地的米制距离。
3. 在玻璃和肩线上补充从新环境采样的低频反光。亮暗和色度随分层建筑移动更新，轮毂、车灯、驾驶员、路面与其余车漆沿用原片。对照组关闭玻璃和车漆的颜色响应，保持其余步骤相同。
4. 把母版与最终引导的同坐标带状裁片各自降采样为 **192×80**。画面原长 144 帧，补齐至原 H3 编解码要求的 158 帧后执行 **两编两解**。使用原 VAE 的已核验权重切片做隔离秩三边界补偿，实测留出误差 **{guard['activation_rmse_holdout_before']:.6f}→{guard['activation_rmse_holdout_after']:.6f}**，保护域外潜变量改动 **0**。只取两份实际解码差在可编辑区域贡献的稳定低频，建筑轮廓、灯柱与车的遮挡继续使用分层几何引导。
5. 交由实际 Hypit 统一出片。所有六秒变体为 **576×384、24 fps、144 帧**，独立解码音轨与原母版逐样本一致。展示版采用浏览器兼容编码，数值从实际 Hypit 审计档读取。[冻结检查与运行回执](evidence/record.json)

## 打开成片和对照

- [分层新成片](evidence/scene-layered.mp4) · [原 H3 银车母版](evidence/source-original.mp4)
- [灯柱与建筑共深度反例](evidence/flat-depth.mp4) · [关闭玻璃与漆面响应](evidence/reflection-off.mp4)
- [实际 Hypit 审计成片](evidence/scene-layered-audit.mp4) · [审计同深度对照](evidence/flat-depth-audit.mp4) · [审计关闭反光对照](evidence/reflection-off-audit.mp4)
- [同秒遮挡与反光放大](evidence/same-time-optics.jpg) · [实际位移图](evidence/relative-tracks.jpg) · [模型运行前的引导](evidence/geometry-guide.jpg) · [原供体与前次边界问题](evidence/source-geometry.jpg)

| 实际读数 | 结果 |
| --- | --- |
| 真实成片的近灯柱、远建筑横向位移 | {abs(v['actual_near_post_displacement_px']):.2f}、{abs(v['actual_far_facade_displacement_px']):.2f} 像素 |
| 计划中的灯柱与原车重叠 | {v['archived_track_known_foreground_overlap_frames']}／144 帧；遮挡车身原样误差 P95 {v['original_car_under_expected_post_mean_rgb_mae_p95']:.3f}/255 |
| 车窗、漆面与关闭反光对照的平均绝对差中位数 | {v['glass_optic_median']:.2f}、{v['paint_optic_median']:.2f}/255 |
| 道路、非编辑车身的逐帧保护误差 P95 | {v['original_protected_road_mean_rgb_mae_p95']:.4f}、{v['original_protected_car_mean_rgb_mae_p95']:.4f}/255 |
| 实际原 H3 解码补充与无模型引导的差异中位数 | {v['original_native_addition_mean_abs_rgb_median']:.2f}/255 |
| 本轮真正的 CPU 模型工序 | 4 个原 H3 VAE 作业，ModelArts 任务墙钟累计 {sec:.2f} 秒 |
| 本地 Hypit 工序 | 六个对照与主片的同批处理 {build:.2f} 秒；从组装至复读 {elapsed:.2f} 秒 |

## 适用范围

本例验证移动镜头中，近处小型路侧构件、中景建筑、玻璃及漆面反光可以共用同一时钟。该场地是同一原 H3 档案镜头供体的受控空间重排。大体积近处遮挡物、原车轨迹变化、精确场景光传输和环境声重建需分别验证。没有增加新的原 H3 视频生成任务。

可复算时从仓库根目录运行 `python research/production-proof/environment/spatial_pass.py prepare`，并使用保存的原 H3 源片与跟踪输入。原 H3 VAE 的两次编码结果写为 `vae-base`、`vae-guide` 后运行 `native_and_delivery.py fit .runtime/production-proof/environment/v01`。校验两次实际解码收据后运行 `native_and_delivery.py deliver .runtime/production-proof/environment/v01`，再用 `assess_spatial.py .runtime/production-proof/environment/v01` 读取实际交付。
''',encoding='utf-8')


if __name__=='__main__':
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    args=parser.parse_args()
    publish(args.work.resolve())
