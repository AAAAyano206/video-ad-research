"""Read back Hypit exports and compare isolated VAE door material edits."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from run_directions import BEFORE, CASES, DIRECT, MASTER, OLD_SUMMARY, PREVIOUS, WORK, load, ref
from evaluate import DEFINITIONS, DoorDirectionScoring, delta_scores
from review_door import delivery, shared, three_way, verify_protection

FOCUS = 134
LABELS = {'control':'修前 · 门板 0.85 倍','pigment':'只改底色','reflection':'只改反光',
          'combined':'底色与反光合用','balanced':'底色 1.65 倍 · 反光 0.85 倍',
          'softer':'底色 1.65 倍 · 反光 0.45 倍','restrained':'底色 1.65 倍 · 反光 0.25 倍',
          'direct':'H3 直出 · 独立材质对照'}


def verify_lanes(out, lanes, master):
    ledger = out/'delivery/delivery.json'
    pcm = master['pcm48k_sha256']
    if not ledger.is_file():
        return delivery.build(out,list(lanes.values()),master['file_sha256'],pcm,8)
    record = load(ledger)
    if (record['status']!='complete' or record['master']['source_sha256']!=master['file_sha256']
            or not record['audio']['pcm_identical_to_source'] or record['hypit_external_provider_requests']
            or len(lanes)!=len(record['variants'])):
        raise ValueError('The Hypit receipt does not belong to this run')
    for lane,entry in zip(lanes.values(),record['variants'],strict=True):
        lane['shown'] = out/'delivery'/entry['file']
        proof = shared.layout(lane['shown'])
        if (lane['input']['file_sha256']!=entry['source_sha256'] or proof['file_sha256']!=entry['file_sha256']
                or proof['pcm48k_sha256']!=pcm):
            raise ValueError('The Hypit stream does not match its bound source')
        lane['delivered'] = {'file':entry['file'],**proof}
    return record


def decision(scores, raw):
    before = scores['control']
    original = before['direction']
    evaluated = {}
    for name in ('combined','balanced','softer','restrained'):
        candidate = scores[name]
        changes = delta_scores(before,candidate)
        pigment = changes['pigment']
        reflection = changes['reflection']
        band = reflection.get('focus_134_band_contrast_rgb')
        color = pigment.get('focus_134_red_excess_rgb')
        motion = candidate['door']['flow_focus_134_rgb']-before['door']['flow_focus_134_rgb']
        raw_motion = raw[name]['door']['flow_focus_134_rgb']-raw['control']['door']['flow_focus_134_rgb']
        dark = (candidate['door']['focus_134']['dark_span_rgb']-before['door']['focus_134']['dark_span_rgb'])
        gates = {
            'focus_broad_red_reduced':color is not None and color<0,
            'focus_band_contrast_increased':band is not None and band>0,
            'focus_dark_span_retained':dark>=0,
            'focus_motion_not_worse_in_both':motion<=0 and raw_motion<=0,
        }
        evaluated[name] = {'focus_dark_span_delta_rgb':round(dark,6),'focus_flow_delta_rgb':round(motion,6),
                           'raw_focus_flow_delta_rgb':round(raw_motion,6),'direction_deltas':changes,'checks':gates}
    # Prefer variants that meet more checks, then favor the lower worst-stage
    # increase in flicker. Record the rejected checks with the result.
    def rank(name):
        value = evaluated[name]
        return (sum(value['checks'].values()), -max(0., value['focus_flow_delta_rgb'], value['raw_focus_flow_delta_rgb']),
                value['direction_deltas']['reflection'].get('focus_134_band_contrast_rgb',-np.inf))

    selected = max(evaluated,key=rank)
    return {'selected':selected,'met_all_comparison_checks':all(evaluated[selected]['checks'].values()),
            'comparison_checks':evaluated, 'visual_approval':'pending',
            'pigment_only':delta_scores(before,scores['pigment']),
            'reflection_only':delta_scores(before,scores['reflection']),
            'focus_baseline_band_pixels':original['reflection']['focus_134_core_pixels']}


def photograph(path, videos, names, alpha, subtitle, heading, *, labels=LABELS):
    yy,xx = np.nonzero(alpha[FOCUS]>0)
    x0,x1 = max(0,int(xx.min())-20),min(384,int(xx.max())+18)
    y0,y1 = max(2,int(yy.min())-29),min(256,int(yy.max())+12)
    width = 475 if len(names)==3 else 309
    height = round(width*(y1-y0)/(x1-x0))
    gap = 16
    canvas = Image.new('RGB',(width*len(names)+gap*(len(names)+1),height+141),'#edf3f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((gap,12),heading,font=shared.font(29,True),fill='#173645')
    draw.text((gap,58),subtitle,font=shared.font(17),fill='#315566')
    for j,name in enumerate(names):
        x = gap+j*(width+gap)
        shift = 2 if name=='direct' else 0
        im = Image.fromarray(videos[name][FOCUS]).crop((x0,y0-shift,x1,y1-shift))
        draw.text((x,99),labels[name],font=shared.font(16,True),fill='#173645')
        canvas.paste(im.resize((width,height),Image.Resampling.LANCZOS),(x,125))
    canvas.save(path,quality=94,subsampling=0)


def run(trials, targets, out):
    out.mkdir(parents=True,exist_ok=True)
    master, before, direct = map(shared.layout,(MASTER,BEFORE,DIRECT))
    prior = load(OLD_SUMMARY)
    if (before['file_sha256']!=prior['after']['file_sha256'] or direct['file_sha256']!=prior['direct']['file_sha256']
            or master['file_sha256']!=prior['master']['file_sha256']):
        raise ValueError('Unexpected source, preceding B or H3 comparison clip')
    run_proof = load(trials/'run.json')
    target_receipt = targets/'targets.json'
    if (run_proof['targets_receipt_sha256']!=ref.digest(target_receipt)
            or run_proof['door_scope_sha256']!=ref.digest(PREVIOUS/'door-scope.npz')):
        raise ValueError('Cannot compare candidates against different target support')
    for name,(p,r) in CASES.items():
        proof = load(trials/name/'lineage.json')
        if (proof['case']!=name or (proof['pigment_gain'],proof['reflection_gain'])!=(p,r)
                or any(proof.get(k)!=v for k,v in run_proof.items() if k!='cases')):
            raise ValueError('Candidate lineage differs from the declared case')
    lanes = {key:delivery.prepare_lane(key,LABELS[key],trials/key/'red.mp4',None,trials/key/'lineage.json') for key in CASES}
    if not all(value['method_selected_input_verified'] for value in lanes.values()):
        raise ValueError('Every candidate must bind a verified VAE lineage')
    native = verify_lanes(out,lanes,master)
    videos = {key:ref.read_rgb(value['shown']) for key,value in lanes.items()}
    before_rgb = ref.read_rgb(BEFORE)
    control_replay = np.array_equal(before_rgb,videos['control'])
    if not control_replay or before['file_sha256']!=lanes['control']['delivered']['file_sha256']:
        raise ValueError('The Hypit control does not reproduce the previous B delivery')
    with np.load(PREVIOUS/'door-scope.npz',allow_pickle=False) as data:
        alpha = data['final']
    fields_path = targets/'fields.npz'
    metadata = load(targets/'targets.json')
    if metadata['fields_sha256']!=ref.digest(fields_path):
        raise ValueError('Frozen metric fields differ from the targets receipt')
    master_rgb = ref.read_rgb(MASTER)
    raw_before = np.load(trials/'control/picture.npy',allow_pickle=False)
    flow = ref.flow_maps(master_rgb)
    with np.load(fields_path,allow_pickle=False) as fields:
        post = DoorDirectionScoring(master_rgb,before_rgb,alpha,fields,flow)
        pre = DoorDirectionScoring(master_rgb,raw_before,alpha,fields,flow)
    score = {key:post.measure(clip) for key,clip in videos.items()}
    raw_score = {key:pre.measure(np.load(trials/key/'picture.npy',allow_pickle=False)) for key in CASES}
    if any(c['protection']['outside_door']['changed_pixels'] for c in raw_score.values()):
        raise ValueError('Raw comparison found a change outside the door')
    chosen = decision(score,raw_score)
    key = chosen['selected']
    after = out/'red-after.mp4'
    shutil.copyfile(lanes[key]['shown'],after)
    compare = three_way((BEFORE,after,DIRECT),out,title='红车门板底色与反光  ·  完整六秒对照',
                        labels=('修前 · 门板 0.85 倍','本轮 · '+LABELS[key],'H3 直出 · 独立材质对照'))
    if compare['pcm48k_sha256']!=master['pcm48k_sha256']:
        raise ValueError('Original soundtrack changed in comparison')
    protection = verify_protection(master_rgb,before_rgb,videos[key],post.original)
    study = ('control','pigment','reflection','combined')
    if key not in study:
        study += (key,)
    photograph(out/'study-focus.jpg',videos,study,alpha,
               '同一时点同一裁切，各栏均经过原 H3 VAE 路径与 Hypit 核验。','5.58 秒 · 底色和反光分开验证')
    videos['direct'] = ref.read_rgb(DIRECT)
    photograph(out/'focus-558.jpg',videos,('control',key,'direct'),alpha,
               '前两栏同一母版和坐标，最右为独立 H3 直出，车身角度与光照有差异。','5.58 秒 · 后轮前方门板放大')
    extracted = {'master':master,'before':before,'after':shared.layout(after),'direct':direct|{'used_as_input':False},
                 'comparison':compare,'chosen':chosen,'definitions':DEFINITIONS,'baseline_control_file_identical':True,
                 'post_hypit':score,'pre_encoding':raw_score,'protection_after_hypit':protection,
                 'trials':{k:{'source_sha256':v['input']['file_sha256'],'method_receipt_sha256':v['method_receipt_sha256'],
                              'delivered':v['delivered']} for k,v in lanes.items()},
                 'hypit':{'local_operations':native['hypit_local_operations'],'wall_s':native['local_wall_s']},
                 'run':run_proof,'focus_frame':FOCUS,'focus_seconds':FOCUS/24.}
    ref.dump(out/'summary.json',extracted)
    print(chosen,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trials',type=Path,default=WORK/'trials')
    cli.add_argument('--targets',type=Path,default=WORK/'targets')
    cli.add_argument('--out',type=Path,default=WORK/'publish')
    args = cli.parse_args()
    run(args.trials.resolve(),args.targets.resolve(),args.out.resolve())
