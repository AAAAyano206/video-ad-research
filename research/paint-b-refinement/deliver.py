"""Export the refined red shot with Hypit and audit its frozen comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'paint-physics-ab'))
import present as prior_delivery
import audit as prior_audit

q = prior_audit.q
shared = prior_delivery.shared
WORK = ROOT/'.runtime/paint-b-refinement'
MASTER = prior_delivery.MASTER
OLD = prior_delivery.WORK/'publish/delivery/variants/variant-002.mp4'
OLD_PROOF = HERE.parent/'paint-physics-ab/evidence/summary.json'
DIRECT = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'


def verify(source, old, new):
    protocol = q.read(q.PROTOCOL)
    boxes = q.frame_boxes(protocol)
    direction = np.asarray(protocol['baseline_cases']['red']['target_rgb'], np.float32)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    gradient = q.gradient_patches(source.pictures, protocol['fixed_background_xyxy'])
    tracks = {k:q.track(source.pictures, indices) for k, indices in boxes.items()}
    before = prior_audit.reduce(q.metrics(tracks, gradient, old, boxes, protocol, direction))
    after = prior_audit.reduce(q.metrics(tracks, gradient, new, boxes, protocol, direction))
    allowed = protocol['thresholds']['guard_rgb_mae_allowance_vs_baseline']
    prior_red = q.read(OLD_PROOF)['baseline']
    passed = {part: after['glass_wheel_rgb_mae'][part]-prior_red['glass_wheel_rgb_mae'][part] <= allowed
              for part in ('glass','wheel')}
    return {'old_b':before, 'refined_b':after, 'guard_pass_against_prior_red':passed,
            'guard_allowance_rgb_mae':allowed,
            'same_clock_and_original_pcm':prior_audit.same_clock(new, source)}


def run(candidate, out):
    method = candidate/'lineage.json'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'inputs').exists():
        raise FileExistsError('Use a new output directory to preserve the earlier Hypit run')
    previous, source, direct = map(shared.layout, (OLD, MASTER, DIRECT))
    pcm = source['pcm48k_sha256']
    locked = q.read(OLD_PROOF)
    if (previous['file_sha256'] != locked['cases']['B']['video_sha256']
            or source['file_sha256'] != locked['master_sha256'] or previous['pcm48k_sha256'] != pcm):
        raise ValueError('The prior B or its mother video differs from the verified trial')
    lane = prior_delivery.prepare_lane('B2', '分层修后', candidate/'red.mp4', None, method)
    if not lane['method_selected_input_verified']:
        raise ValueError('The prepared input is missing its VAE lineage proof')
    native = prior_delivery.build(out, [lane], source['file_sha256'], pcm, 8)
    shared.ROLES = (('master','银灰母版'), ('before','上一轮 B'),
                    ('after','本轮 B · 分层红漆'), ('direct','既有 H3 直出 · 独立材质参考'))
    movie = out/'red-b-comparison.mp4'
    composition = shared.four_way([MASTER,OLD,lane['shown'],DIRECT], movie,
                                  out/'comparison-overlay.png', '红车 B 方案修前修后', '#9a4a4d')
    media = verify(*(q.all_frames(path) for path in (MASTER, OLD, lane['shown'])))
    if composition['pcm48k_sha256'] != pcm or not media['same_clock_and_original_pcm']:
        raise ValueError('Video delivery changed the original clock or decoded PCM')
    value = {'master':source, 'comparison':{'file':movie.name, **composition},
             'appearance_control':direct|{'used_as_input':False}, 'proof_sha256':shared.sha(method),
             'hypit_operations':native['hypit_local_operations'], 'hypit_builds':native['hypit_builds'],
             'hypit_seconds':native['local_wall_s'], 'hypit_external_requests':native['hypit_external_provider_requests'],
             'refined_file':lane['delivered'], 'media_checks':media}
    q.save(out,'summary.json',value)
    print(json.dumps(media, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--candidate',type=Path,default=WORK/'vae')
    cli.add_argument('--out',type=Path,default=WORK/'publish')
    args = cli.parse_args()
    run(args.candidate.resolve(), args.out.resolve())
