"""Verify the tracked narrow reflection before and after Hypit delivery."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np

from run_band import BEFORE, CASES, DIRECT, MASTER, OLD_EVIDENCE, OLD_TARGETS, WORK, old, load, ref
from evaluate import DEFINITIONS, DoorDirectionScoring
from publish_directions import photograph, verify_lanes
from review_door import delivery, shared, three_way, verify_protection

LABELS = {'control':'修前 · 底色 1.65 倍，反光 0.45 倍','temporal':'沿银灰运动对齐平滑',
          'conservative':'保原形，稳亮度','latent':'原反光潜变量对齐','blended':'对齐方向与原方向混合',
          'contrast':'对齐方向恢复亮带对比','direct':'H3 直出 · 独立材质对照'}
FOCUS = 134
CONTRAST_TOLERANCE = 1.
RED_TOLERANCE = 2.


def select(pre, post):
    roles = ('focus_134_motion_residual_rgb','motion_residual_median_rgb')
    compare = {}
    for name in CASES[1:]:
        delta = {}
        for key,phase in (('pre_encoding',pre),('post_hypit',post)):
            before, after = (phase[k]['direction']['reflection'] for k in ('control',name))
            delta[key] = {r:round(after[r]-before[r],6) for r in (*roles,'focus_134_band_contrast_rgb',
                                                                  'band_contrast_median_rgb')}
        after_red = post[name]['direction']['pigment']['focus_134_red_excess_rgb']
        delta['focus_red_delta_rgb'] = round(after_red-post['control']['direction']['pigment']['focus_134_red_excess_rgb'],6)
        raw, ready = (delta[k] for k in ('pre_encoding','post_hypit'))
        # A focal improvement must survive delivery and avoid making the
        # whole shot more variable. One luma level is the retention margin.
        checks = {
            'focus_stable_in_both':max(raw[roles[0]],ready[roles[0]])<=0 and min(raw[roles[0]],ready[roles[0]])<0,
            'whole_band_stable_in_both':max(raw[roles[1]],ready[roles[1]])<=0,
            'band_contrast_retained':min(ready['focus_134_band_contrast_rgb'],ready['band_contrast_median_rgb'])>=-CONTRAST_TOLERANCE,
            'pigment_red_retained':abs(delta['focus_red_delta_rgb'])<=RED_TOLERANCE,
        }
        compare[name] = {'changes':delta,'checks':checks}
    def rank(name):
        record = compare[name]
        raw, ready = (record['changes'][k] for k in ('pre_encoding','post_hypit'))
        return (sum(record['checks'].values()),record['checks']['focus_stable_in_both'],
                -max(raw[roles[0]],ready[roles[0]]),ready['focus_134_band_contrast_rgb'])
    chosen = max(compare,key=rank)
    return {'selected':chosen,'passed_all_temporal_checks':all(compare[chosen]['checks'].values()),
            'visual_approval':'pending','contrast_retention_tolerance_luma':CONTRAST_TOLERANCE,
            'pigment_retention_tolerance_rgb':RED_TOLERANCE,'candidates':compare}


def run(trials, targets, out):
    out.mkdir(parents=True,exist_ok=True)
    master, before, direct = map(shared.layout,(MASTER,BEFORE,DIRECT))
    previous = load(OLD_EVIDENCE/'summary.json')
    if any(actual['file_sha256']!=previous[key]['file_sha256'] for key,actual in
           (('master',master),('after',before),('direct',direct))):
        raise ValueError('Review inputs differ from the exact preceding round')
    proof = load(trials/'run.json')
    if (proof['cases']!=list(CASES) or proof['targets_receipt_sha256']!=ref.digest(targets/'targets.json')
            or proof['previous_picture_sha256']!=before['file_sha256']):
        raise ValueError('Review scope does not match this band study')
    for name in CASES:
        case = load(trials/name/'lineage.json')
        if case['case']!=name or any(case.get(k)!=v for k,v in proof.items() if k!='cases'):
            raise ValueError('Candidate does not share the frozen pigment, reference and source')
    lanes = {key:delivery.prepare_lane(key,LABELS[key],trials/key/'red.mp4',None,trials/key/'lineage.json') for key in CASES}
    if not all(v['method_selected_input_verified'] for v in lanes.values()):
        raise ValueError('Hypit input must match the VAE result')
    native = verify_lanes(out,lanes,master)
    if lanes['control']['delivered']['file_sha256']!=before['file_sha256']:
        raise ValueError('Hypit control did not repeat the previous delivery byte for byte')
    if not np.array_equal(ref.read_rgb(BEFORE),ref.read_rgb(lanes['control']['shown'])):
        raise ValueError('Hypit control decoded to different RGB')
    master_rgb = ref.read_rgb(MASTER)
    videos = {key:ref.read_rgb(lane['shown']) for key,lane in lanes.items()}
    raw_base = np.load(trials/'control/picture.npy',allow_pickle=False)
    with np.load(old.PREVIOUS/'door-scope.npz',allow_pickle=False) as p:
        alpha = p['final']
    field_file = OLD_TARGETS/'fields.npz'
    if ref.digest(field_file)!=load(OLD_TARGETS/'targets.json')['fields_sha256']:
        raise ValueError('Measurement uses different original silver-ridge fields')
    flow = ref.flow_maps(master_rgb)
    with np.load(field_file,allow_pickle=False) as fields:
        raw_scoring = DoorDirectionScoring(master_rgb,raw_base,alpha,fields,flow)
        finished_scoring = DoorDirectionScoring(master_rgb,videos['control'],alpha,fields,flow)
    pre = {key:raw_scoring.measure(np.load(trials/key/'picture.npy',allow_pickle=False)) for key in CASES}
    post = {key:finished_scoring.measure(rgb) for key,rgb in videos.items()}
    if any(p['protection']['outside_door']['changed_pixels'] for p in pre.values()):
        raise ValueError('Door mask did not preserve pixels in a composed candidate')
    chosen = select(pre,post)
    key = chosen['selected']
    after = out/'red-after.mp4'
    shutil.copyfile(lanes[key]['shown'],after)
    movie = three_way((BEFORE,after,DIRECT),out,title='红车门板窄亮带  ·  完整六秒对照',
                      labels=('修前 · 反光 0.45 倍','本轮 · '+LABELS[key],LABELS['direct']))
    if movie['pcm48k_sha256']!=master['pcm48k_sha256']:
        raise ValueError('Comparison audio differs from the master')
    protection = verify_protection(master_rgb,videos['control'],videos[key],finished_scoring.original)
    tiles = CASES[:4] + ((key,) if key not in CASES[:4] else ())
    photograph(out/'study-focus.jpg',videos,tiles,alpha,'同一时点和裁切。各组均按 Hypit 成片回读。',
               '5.58 秒 · 固定底色，稳定窄亮带',labels=LABELS)
    videos['direct'] = ref.read_rgb(DIRECT)
    photograph(out/'focus-558.jpg',videos,('control',key,'direct'),alpha,'前两栏同母版同裁切。最右是独立 H3 材质参照。',
               '5.58 秒 · 门板下缘的窄亮带',labels=LABELS)
    result = {'master':master,'before':before,'after':shared.layout(after),'direct':direct|{'used_as_input':False},
              'comparison':movie,'chosen':chosen,'definitions':DEFINITIONS,'baseline_control_file_identical':True,
              'pre_encoding':pre,'post_hypit':post,'protection_after_hypit':protection,'run':proof,
              'trials':{k:{'source_sha256':v['input']['file_sha256'],'method_receipt_sha256':v['method_receipt_sha256'],
                           'delivered':v['delivered']} for k,v in lanes.items()},
              'hypit':{'local_operations':native['hypit_local_operations'],'wall_s':native['local_wall_s']},
              'focus_frame':FOCUS,'focus_seconds':FOCUS/24.}
    ref.dump(out/'summary.json',result)
    print(chosen,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=Path,default=WORK/'trials')
    parser.add_argument('--targets',type=Path,default=WORK/'targets')
    parser.add_argument('--out',type=Path,default=WORK/'publish')
    args = parser.parse_args()
    run(args.trials.resolve(),args.targets.resolve(),args.out.resolve())
