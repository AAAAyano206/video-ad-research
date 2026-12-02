"""Audit A/B outputs independently after the same actual Hypit packaging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research'/name) for name in ('paint-retake','blue-hood-fix')]
import quality as q
from qa import same_clock

RUNTIME = ROOT/'.runtime'
MASTER = RUNTIME/'fresh100/sources/master.mp4'
BEFORE = RUNTIME/'paint-realism-review/final/delivery/variants/variant-001.mp4'


def reduce(metrics):
    return {'video_sha256':metrics['media']['file_sha256'],
        'frames':metrics['media']['frames'],'pcm_sha256':metrics['media']['audio_pcm48k_stereo_sha256'],
        'background_zero_shift_frames':metrics['camera']['zero_translation_count'],
        'background_gradient_p05':metrics['camera']['p05_gradient_cosine'],
        'glass_wheel_rgb_mae':{k:metrics['guards'][k]['median_rgb_mae'] for k in ('glass','wheel')},
        'hood_door_p95_jump':{k:metrics['paint'][k]['flash']['p95_rgb'] for k in ('hood','door')},
        'hood_door_color_coverage':{k:metrics['paint'][k]['median_coverage_pct'] for k in ('hood','door')}}


def audit(folder,out):
    pack = json.loads((folder/'receipt.json').read_text())
    native = json.loads((folder/'delivery/delivery.json').read_text())
    if not native['audio']['pcm_identical_to_source'] or pack['comparison']['pcm48k_sha256'] != pack['pcm48k_sha256']:
        raise ValueError('The comparison lost the decoded master soundtrack')
    source = q.all_frames(MASTER)
    before = q.all_frames(BEFORE)
    if (source.file_sha256 != pack['master_sha256'] or not same_clock(before,source)
            or before.file_sha256 != pack['lanes'][1]['input']['file_sha256']):
        raise ValueError('Unexpected master or red control')
    protocol = q.read(q.PROTOCOL)
    boxes = q.frame_boxes(protocol)
    direction = np.asarray(protocol['baseline_cases']['red']['target_rgb'],dtype=np.float32)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    tracks = {key:q.track(source.pictures,points) for key,points in boxes.items()}
    gradient = q.gradient_patches(source.pictures,protocol['fixed_background_xyxy'])
    base = q.metrics(tracks,gradient,before,boxes,protocol,direction)
    reads = {}
    cases = {}
    for lane in pack['lanes'][2:]:
        name = lane['id']
        if lane['status']!='candidate':
            cases[name] = {'status':lane['status'],'presentation_label':lane['label']}
            continue
        media = lane['delivered']
        match = next(x for x in native['variants'] if x['file']==media['file'])
        after = q.all_frames(folder/'delivery'/media['file'])
        if (after.file_sha256 != media['file_sha256'] or media['file_sha256']!=match['file_sha256']
             or match['source_sha256']!=lane['input']['file_sha256'] or not same_clock(after,source)):
            raise ValueError(f'Delivery or audio chain verification failed for {name}')
        value = q.metrics(tracks,gradient,after,boxes,protocol,direction)
        small = reduce(value)
        guard = protocol['thresholds']['guard_rgb_mae_allowance_vs_baseline']
        cases[name] = {'status':lane['status'],'presentation_label':lane['label'],**small,
          'guard_within_current_red_allowance':all(small['glass_wheel_rgb_mae'][k]-base['guards'][k]['median_rgb_mae']<=guard
                                                  for k in ('glass','wheel')),
          'audio_matches_master':True,'actual_source_sha256':match['source_sha256'],
          'hypit_build_id':match['hypit_build_id']}
        reads[name] = value
    summary = {'master_sha256':source.file_sha256,'frames_each':len(source.frames),
               'original_pcm_sha256':source.audio_sha256,'baseline':reduce(base),'cases':cases,
               'hypit_local_operations':native['hypit_local_operations'],'hypit_build_wall_s':native['local_wall_s'],
               'scope':'one fixed silver master and one target paint; technical proxies are separate from visual acceptance'}
    out.mkdir(parents=True,exist_ok=True)
    q.save(out,'audit.json',summary|{'full_baseline':base,'full_after':reads})
    q.save(out,'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    folder = RUNTIME/'paint-physics-ab'
    parser.add_argument('--publish',type=Path,default=folder/'publish')
    parser.add_argument('--out',type=Path,default=folder/'audit')
    args=parser.parse_args()
    audit(args.publish,args.out)
