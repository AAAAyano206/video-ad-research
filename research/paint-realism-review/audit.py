"""Verify the red realism pilot against the newest same-master delivery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research'/name) for name in ('paint-retake','blue-hood-fix')]
import quality as quality
from qa import same_clock

WORK = ROOT/'.runtime/paint-realism-review'
MASTER = ROOT/'.runtime/fresh100/sources/master.mp4'
BEFORE = ROOT/'.runtime/paint-detail-finish/publish/final/delivery/variants/variant-001.mp4'
OLD = ROOT/'research/paint-detail-finish/evidence/delivery.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--publish',type=Path,default=WORK/'publish')
    p.add_argument('--lineage',type=Path,default=WORK/'transfer/lineage.json')
    p.add_argument('--out',type=Path,default=WORK/'audit')
    args = p.parse_args()
    lineage = json.loads(args.lineage.read_text())
    native = json.loads((args.publish/'delivery/delivery.json').read_text())
    entry = native['variants'][0]
    source = quality.all_frames(MASTER)
    prior = quality.all_frames(BEFORE)
    after = quality.all_frames(args.publish/'delivery'/entry['file'])
    if (entry['source_sha256'] != lineage['selected_picture_sha256']
            or entry['file_sha256'] != after.file_sha256 or source.file_sha256 != lineage['master_sha256']
            or prior.file_sha256 != json.loads(OLD.read_text())['variants'][0]['file_sha256']
            or not all(same_clock(x,source) for x in (prior, after))):
        raise ValueError('Actual red pilot does not match its source, clock or original PCM.')
    protocol = quality.read(quality.PROTOCOL)
    boxes = quality.frame_boxes(protocol)
    source_tracks = {key:quality.track(source.pictures,points) for key,points in boxes.items()}
    direction = np.asarray(protocol['baseline_cases']['red']['target_rgb'],dtype=np.float32)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    source_gradient = quality.gradient_patches(source.pictures,protocol['fixed_background_xyxy'])
    old, new = [quality.metrics(source_tracks,source_gradient,clip,boxes,protocol,direction) for clip in (prior, after)]
    want = [key for key in ('hood','door')]
    measures = {k:{'flash_p95_rgb_before_after':[v['paint'][k]['flash']['p95_rgb'] for v in (old,new)],
                   'coverage_pct_before_after':[v['paint'][k]['median_coverage_pct'] for v in (old,new)]} for k in want}
    glass_wheel = {k:[row['guards'][k]['median_rgb_mae'] for row in (old,new)] for k in ('glass','wheel')}
    limits = protocol['thresholds']
    guard = all(values[1]-values[0] <= limits['guard_rgb_mae_allowance_vs_baseline'] for values in glass_wheel.values())
    report = {'scope':'one red candidate for research, visual approval pending', 'master_sha256':source.file_sha256,
              'previous_sha256':prior.file_sha256,'pilot_sha256':after.file_sha256,'frames':len(after.frames),
              'pcm_original_identical':after.audio_sha256==source.audio_sha256,
              'background_zero_shift_frames':new['camera']['zero_translation_count'],
              'background_p05_gradient_cosine_before_after':[v['camera']['p05_gradient_cosine'] for v in (old,new)],
              'glass_wheel_rgb_mae_before_after':glass_wheel,'glass_wheel_within_prior_based_guard':guard,
              'hood_door_measurements':measures,'comparison_scope':'Prior technical checks were about geometry and color stability; user rejected paint appearance.',
              'unique_h3_donor_calls':lineage['new_H3_reference_jobs'],'new_h3_text_to_video_calls':lineage['new_T2V_jobs']}
    args.out.mkdir(parents=True,exist_ok=True)
    quality.save(args.out,'audit.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
