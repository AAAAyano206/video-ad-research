from contextlib import contextmanager
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[3]
LIGHT=ROOT/'research/quality-round/light-lamp'
sys.path.insert(0,str(LIGHT))
import experiment as exp
from run import prepare_master

STAMP=ROOT/'.runtime/dec04-breakthrough/root/lamp'
FROZEN=ROOT/'.runtime/quality-round/light-lamp/lamp-v3'
PUBLISHED=LIGHT/'evidence/taillamp'
N,H,W=144,384,576
LUMA=exp.LUMA
CLOCK=np.arange(N)/24
GAP=(CLOCK>=2.65)&(CLOCK<=2.94)
PULSES=((1.44,1.63,2.43,2.64),(2.96,3.13,4.10,4.37))


@contextmanager
def close_new_hypit_projects(work):
    backend=work/'hypit'
    existing=set(backend.glob('*/hypit/runtime.json'))
    try:
        yield
    finally:
        for profile in set(backend.glob('*/hypit/runtime.json'))-existing:
            native=exp.delivery.native
            native.cli(profile.parent,'retime-runtime-down','runtime','down',
                       '--project',profile.parent,'--runtime',profile,'--max-wait-ms',2500,timeout=10)


def smooth(x,left,right):
    fraction=np.clip((x-left)/(right-left),0,1)
    return fraction*fraction*(3-2*fraction)


def pulse(a,b,c,d):
    return smooth(CLOCK,a,b)*(1-smooth(CLOCK,c,d))


def prepare_archived():
    proof=exp.read(PUBLISHED/'summary.json')
    present=proof['manifest']['outputs']['improved']
    source=FROZEN/'ab-cpu-dequant-improved-before-hypit.mp4'
    controls=FROZEN/'controls.npz'
    settings=(exp.DUSK_MASTER, exp.DUSK_SHA)
    if exp.digest(settings[0])!=settings[1] or exp.digest(controls)!=proof['controls']['controls_sha256']:
        raise ValueError('Frozen lamp source or control changed')
    if exp.digest(source)!=present['original_input_sha256'] or exp.digest(PUBLISHED/'improved.mp4')!=present['file_sha256']:
        raise ValueError('Archived pre-Hypit carrier does not match the original delivered lamp')
    if proof['native_proof']['isolated_projection']['outside_context_cells_changed']!=0:
        raise ValueError('Expected the frozen original-H3 isolated local decode')
    with np.load(controls,allow_pickle=False) as inputs:
        bundle={key:inputs[key] for key in ('scope','lens','body','road','guard','power')}
    return proof, source, bundle, settings


def make_pictures(raw,carrier,bundle):
    original_scope=bundle['scope'].astype(np.float32)>.022
    source_schedule=bundle['power']
    schedule=np.maximum.reduce([pulse(*window) for window in PULSES]).astype(np.float32)
    ratio=(schedule/np.maximum(source_schedule,1.e-4)).clip(0,1.28)
    baseline=raw.copy()
    treated=raw.copy()
    assert np.count_nonzero((schedule>0)&(source_schedule<.08))==0
    for i in range(N):
        if schedule[i]<=1.e-6:
            continue
        base=raw[i].astype(np.float32)
        old=carrier[i].astype(np.float32)
        changed=(old-base)*ratio[i]
        far=bundle['road'][i].astype(np.float32)
        road=(far>.023)&(~bundle['guard'][i])&(bundle['lens'][i]<.018)&(bundle['body'][i]<.035)
        foot=original_scope[i]&road
        base_luma=base@LUMA
        mean=cv2.GaussianBlur(base_luma,(0,0),2.4)
        medium=cv2.GaussianBlur(base_luma,(0,0),.80)
        detail=(medium-mean).clip(-6,6)
        surface=(.064*detail).clip(-.23,.23)
        road_ramp=smooth(far,.023,.23)
        add=changed*surface[...,None]*road_ramp[...,None]
        add[~foot]=0.
        combined=changed+add
        for target,field in ((baseline,changed),(treated,combined)):
            value=np.rint(np.clip(base+field,0.,255.)).astype(np.uint8)
            target[i,original_scope[i]]=value[original_scope[i]]
    for target in (baseline,treated):
        if np.any(target[~original_scope]!=raw[~original_scope]) or np.any(target[GAP]!=raw[GAP]):
            raise ValueError('Lamp retime escaped the frozen authoring mask or lit the off interval')
    return schedule,ratio,baseline,treated


def per_frame_delta(source,actual,bundle,schedule):
    masks={'lens':bundle['lens']>.45,'bumper':bundle['body']>.25,'ground':bundle['road']>.23}
    traces={name:[] for name in masks}
    for a,b,i in zip(actual,source,range(N),strict=True):
        diff=(a.astype(np.int16)-b.astype(np.int16))@LUMA
        for name,mask in masks.items():
            traces[name].append(float(np.mean(diff[mask[i]])) if mask[i].any() else 0.)
    m={name:np.array(a) for name,a in traces.items()}
    full=schedule>.91
    groups=[(CLOCK>=b)&(CLOCK<=c)&full for _,b,c,_ in PULSES]
    counts=[int(np.count_nonzero(group&(m['lens']>5)&(m['bumper']>.4)&(m['ground']>1.1))) for group in groups]
    metric={
        'all_three_full_on_frames':counts,
        'gap_decoded_frames':int(GAP.sum()),
        'gap_median_luma_delta':{name:float(np.median(np.abs(val[GAP]))) for name,val in m.items()},
        'schedule_correlations':{name:float(np.corrcoef(val,schedule)[0,1]) for name,val in m.items()},
    }
    return metric,traces


def diagram(out,images):
    rgb=[12,46,65,79,97,133]
    font=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Regular.ttf',25)
    bold=ImageFont.truetype(ROOT/'research/report-fonts/NotoSansSC-Bold.ttf',29)
    board=Image.new('RGB',(1440,1025),'#EDF5F5')
    d=ImageDraw.Draw(board)
    d.text((28,14),'同一份 H3 VAE 灯光中间态，派生两次独立亮灭',font=bold,fill='#17394C')
    names=('原片','原灯光节奏','双次亮灭＋路面纹理')
    for c,(name,stream) in enumerate(zip(names,images,strict=True)):
        x=27+c*471
        d.text((x,57),name,font=font,fill='#006963')
        for r,n in enumerate(rgb):
            pic=Image.fromarray(stream[n]).resize((190,127),Image.Resampling.LANCZOS)
            crop=Image.fromarray(stream[n][165:340,246:576]).resize((236,125),Image.Resampling.LANCZOS)
            y=94+r*150
            board.paste(pic,(x,y))
            board.paste(crop,(x+197,y))
            d.text((x+1,y+125),f'{n/24:.2f} 秒',font=font,fill='#17394C')
    board.save(out/'lamp-compare.jpg',quality=91)


def main():
    cv2.setNumThreads(1)
    STAMP.mkdir(parents=True,exist_ok=True)
    proof, carrier_path, bundle, settings=prepare_archived()
    with close_new_hypit_projects(STAMP):
        sized,mother,sound=prepare_master(STAMP,settings)
        raw=exp.high.read(sized)
        carrier=exp.high.read(carrier_path)
        schedule,ratio,timing,treated=make_pictures(raw,carrier,bundle)
        folder,manifest=exp.perform_hypit(STAMP,treated,timing,settings,mother,sound,'retime')
    base=exp.high.read(folder/'master.mp4')
    control=exp.high.read(folder/'ab.mp4')
    actual=exp.high.read(folder/'improved.mp4')
    use=bundle.copy()
    use['power']=schedule
    use['scope']=bundle['scope']*(schedule>1.e-6)[:,None,None]
    measures,_=exp.lamp_metrics(base,raw,control,actual,use,treated)
    measures.pop('lens_only_control_median_luma_delta')
    measures['strict_gates']={key:bool(val) for key,val in measures['strict_gates'].items()}
    new,traces=per_frame_delta(base,actual,bundle,schedule)
    metrics={
      'distinct_episodes':all(val>=16 for val in new['all_three_full_on_frames']),
      'off_gap_measured':bool(new['gap_decoded_frames']>=6 and max(new['gap_median_luma_delta'].values())<=1.3),
      'three_receivers_follow_commands':all(val>=.92 for val in new['schedule_correlations'].values()),
    }
    data={
      'scope':'one fixed original H3 dusk shot, existing paint/road/genuine VAE difference carrier, independent light commands',
      'source_archive_sha256':exp.digest(PUBLISHED/'summary.json'),
      'actual_original_h3_and_rank3_receipts_reused':proof['native_proof']['native_job_evidence'],
      'pre_hypit_carrier_sha256':exp.digest(carrier_path),
      'new_h3_reference_jobs':0,
      'new_original_h3_video_jobs':0,'new_vae_jobs':0,
      'production_weights_written':False,
      'new_command_pulses_seconds':list(PULSES),
      'largest_carrier_gain':float(ratio.max()),
      'manifest':manifest,'frozen_quality_metrics':measures,'new_timing_metrics':new,
      'new_timing_gates':metrics,'measurements_by_frame':traces,
    }
    data['pass']=all(measures['strict_gates'].values()) and all(metrics.values())
    exp.dump(STAMP/'metrics.json',data)
    diagram(STAMP,(base,exp.high.read(PUBLISHED/'improved.mp4'),actual))
    print(json.dumps({'frozen_gates':measures['strict_gates'],'retime':metrics,'new_timing':new,'pass':data['pass']},ensure_ascii=False))


if __name__=='__main__':
    main()
