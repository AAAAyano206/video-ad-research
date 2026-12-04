"""Calibrate four-frame symmetry ambiguity from motion, without using the road to select a phase branch."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'.runtime/production-proof/wheel'
sys.path.insert(0,str(ROOT/'research/transfer-validation/wheels'))
import screen
import long_window

cv2.setNumThreads(1)
prior=ROOT/'.runtime/funding-pilot/wheel'
frozen_source=prior/'screen/zurich-stock/wheel-poses.json'
records=json.loads(frozen_source.read_text())['frames']
cohort=('stock-master-hypit','stock-rolling','stock-reversed','source-motion-reference')
reference=HERE/'source-motion-reference.mp4'
period=2*np.pi/5

def decode(case):
    if case=='source-motion-reference':
        # Input footage 116–187 in the source, repeated at half playback speed.
        # The original uploaded 6-second prepared master begins at footage frame 48.
        return reference,[records[68+min(i//2,71)]|{'frame':i} for i in range(144)]
    return prior/(case+'.mp4'),records

def unwrap(four,phase):
    score = []
    for w in four['measured']:
        observed=w['stock_rotation_rad']
        road=w['road_rotation_rad']
        if observed is None:
            continue
        a,b=w['frames']
        one=phase[a:b]
        if len(one)!=4 or not all(p['resolvable'] and abs(p['best_step_rad'])<=.40 for p in one):
            continue
        one_steps=np.array([p['best_step_rad'] for p in one])
        direction=np.sign(one_steps[np.abs(one_steps)>=.045])
        # At least two independent moving adjacent pairs; both must agree.
        # This also permits alternating duplicate frames in the half-speed reference.
        if len(direction)<2 or not np.all(direction==direction[0]):
            continue
        total=float(np.sum(one_steps))
        phase_branches=float(observed)+np.arange(-2,3)*period
        choice=np.argsort(abs(phase_branches-total))
        distance=float(abs(phase_branches[choice[0]]-total))
        alternate=float(abs(phase_branches[choice[1]]-total))
        if distance>.15 or alternate-distance<.35:
            continue
        selected=float(phase_branches[choice[0]])
        if abs(selected)<.13 or abs(selected)>1.85:
            continue
        score.append({'frames':[a,b],'raw_phase_rad':float(observed),'chosen_phase_rad':selected,
                      'image_only_adjacent_sum_rad':total,'joint_road_phase_rad':road,
                      'alias_residual_rad':distance,'nearest_alternate_branch_rad':alternate,
                      'full_period_offset':int(choice[0]-2)})
    raw=[w for w in score if w['joint_road_phase_rad'] is not None]
    return {'accepted_image_windows':len(score),'joint_road_windows':len(raw),
            'raw_same_direction':sum(w['raw_phase_rad']*w['joint_road_phase_rad']>0 for w in raw),
            'unaliased_same_direction':sum(w['chosen_phase_rad']*w['joint_road_phase_rad']>0 for w in raw),
            'different_branch_windows':sum(w['full_period_offset']!=0 for w in raw),'windows':score}

def run(case):
    source,rows=decode(case)
    folder=HERE/'calibration'/'screen'/case
    folder.mkdir(parents=True,exist_ok=True)
    screen.write(folder/'wheel-poses.json',{'width':screen.WIDTH,'height':screen.HEIGHT,'frames':rows})
    frames=screen.old.read(source,normalize=False)
    gray=np.stack([cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY) for rgb in frames])
    adjacent,_ = screen.motion_evidence(gray,rows)
    native_spoke=screen.motion.original_spoke_check(gray,rows)['rear']['observations']
    long_window.WORK=HERE/'calibration'
    long_window.old=type('SourcePixels',(),{'read':lambda *_args, **_kwargs:frames})
    long_window.source_for=lambda _case:source
    four=long_window.observe(case)
    alias=unwrap(four,native_spoke)
    result={'case':case,'decoded_file_sha256':screen.sha(source),'adjacent_frozen':adjacent,
            'four_frame_frozen':{k:v for k,v in four.items() if k!='measured'},
            'four_frame_symmetry_diagnostic':alias}
    print(case,'adjacent motion/stock/joint/same', *(adjacent[key] for key in ('two_wheel_road_motion_pairs','nonzero_stock_spoke_pairs','joint_pairs','joint_same_direction_pairs')),
          'raw four road/stock/joint/same',four['road_windows'],four['stock_windows'],four['joint_windows'],four['matching_direction'],
          'calibrated joint/raw_same/alias_same',alias['joint_road_windows'],alias['raw_same_direction'],alias['unaliased_same_direction'],flush=True)
    return result

if __name__=='__main__':
    rows=[run(case) for case in cohort]
    result={'scope':'Real-stock/Hypit timing calibration. Candidate gate and denominators from previous H3 inventories stay frozen.',
        'symmetry_known_from_five_visible_spokes':True,'period_rad':period,
        'phase_branch_selection':'Nearest four-frame stock-phase branch to image-only adjacent stock phase sum. No road data is used for branch selection.',
        'poses_sha256':screen.sha(frozen_source),'tests':rows}
    screen.write(HERE/'alias-calibration.json',result)
