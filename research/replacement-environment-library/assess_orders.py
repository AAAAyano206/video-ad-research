"""Resolve the 100 environment requests against audited source and delivery records."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path

from inventory import ROOT, digest, load, write_json
from plates import EVIDENCE, HERE


ROUTES = {
    'far': {'alignment': '配准天空和地平线，使用原运镜锚点和护栏上沿限制编辑',
            'guard': '整车、近路和护栏全程保护，声轨沿用母版',
            'reflection': '先比较新旧环境光。误差明显时，只测车窗与漆面反射，保护驾驶员、灯具与轮毂。'},
    'depth': {'alignment': '分出近物、环境中景和远景，逐帧检查视差、遮挡顺序和运镜匹配',
              'guard': '保护轨迹、司机、标识和轮胎接地，只有已核实的遮挡可以覆盖车身',
              'reflection': '反光形状随可见物范围更新，需用等角度的 H3 参考和表面分区。'},
    'road': {'alignment': '对准路线切线、坡度、消失点和摄像机高度，逐帧核验轮胎和路面的相对位置',
             'guard': '锁定接地、路线和声轨，路面仅在符合接触与遮挡边界的区域内更新',
             'reflection': '单独验收低位路面反光、车底阴影和轮拱周围的光照。'},
    'overhead': {'alignment': '先对齐顶部和侧柱轮廓，再把遮挡进入、离开的时间对齐原行驶速度',
                 'guard': '保住原轮廓、转向和接地点，按同一遮挡轨迹更新车身与地面明暗',
                 'reflection': '同一遮挡同时进入车窗和漆面，避免只把背景调暗而车身仍亮。'},
    'enclosed': {'alignment': '用匹配的室内／半室内镜头重新校准车辆姿态、路面和相机光照',
                 'guard': '分别核查车壳、车窗、人物、轮毂和接地，另选适合室内结构的道路',
                 'reflection': '需与同角度 H3 室内参考对齐墙面、顶光、路面和玻璃反射。'},
}

DELIVERY = {
    11213: ('research/replacement-environment-library/evidence/river-bridge-actual.json',),
    9224: ('research/replacement-environment-library/evidence/museum-actual.json',),
    23101: ('research/replacement-environment/evidence/summary.json',),
    23108: ('research/replacement-environment-batch/evidence/actual-delivery.json',
            'research/replacement-environment-batch/evidence/surface-actual.json'),
}

ISSUES = {
    12212: ('cpu_geometry_or_optics_rework', '树冠时间插值出现重影，供体视差超过可补偿范围。'),
    9208: ('cpu_geometry_or_optics_rework', '近屋尺度过大，门楣有伪文字，需独立近景层或匹配母版。'),
    23104: ('archived_background_only', '有园区玻璃结构，原片有彩色伪影，需要重验可用窗口和反光。'),
    11101: ('archived_background_only', '开敞码头存在候选画面，初筛范围为 f84–112 距顶端 80 像素内。原片其他时段有黑色弧形伪影。'),
    11104: ('archived_background_only', '有独立服务隧道结构。模拟顶光、地面阴影须配合室内母版。'),
    12104: ('archived_background_only', '有独立近距离连排工位。门洞和道路接缝须一起对准，黄昏反射需重验。'),
    9203: ('material_only', '只有窄岩坡条带，需另取宽画幅背景。'),
    12101: ('material_only', '只有摄影棚墙面的局部条带，需另取完整墙面、地面与顶光。'),
}

REJECTED_ARCHIVE_SCENES = {
    11211: '河岸结构与水桥同类，原始归档有彩色外溢，留作对照。',
    11212: '与 11211 是同一叙事的连续场景，存在外溢帧，留作对照。',
    12109: '主要可辨差异为湿路和雨天材质，当前画幅无法确认独立停车带几何，归入天气方向。',
}


def archived_delivery(paths, base):
    checks = []
    for relative in paths:
        path = ROOT / relative
        row = load(path)
        native = row.get('native', row.get('new_scene_native'))
        hypit = row.get('hypit', row.get('new_scene_hypit'))
        if (hypit['original_master_sha256'] != base or native['master_sha256'] != base
                or native['variant_text_to_video_calls'] != 0 or not native['weight_interventions']
                or not hypit['audio']['pcm_identical_to_source'] or hypit['variant']['decoded_frames'] != 144):
            raise ValueError(f'Unverified historical end-to-end environment evidence: {relative}')
        checks.append({'evidence': relative, 'evidence_sha256': digest(path),
                       'variant_sha256': hypit['variant']['file_sha256'], 'audio_pcm_identical': True,
                       'local_actual_wall_s': row.get('local_actual_wall_s')})
    return checks


def resolve(requests, sources, guide_base):
    seen_seed = set()
    archive = {row['seed']: row for row in sources}
    resolved = []
    for request in requests:
        value = request['seed']
        row = {key: value for key, value in request.items() if key != 'seed'} | ROUTES[request['route']]
        if value == '-':
            row['stage'] = 'missing_source'
            row['gate'] = '需要独立的原 H3 环境参考或已获授权的实景，取得后核验构图、遮挡与可用帧。'
        else:
            seed = int(value)
            if seed in seen_seed:
                raise ValueError(f'The same source must not back multiple order IDs: {seed}')
            original = archive[seed]
            seen_seed.add(seed)
            row['source'] = original
            if seed in DELIVERY:
                row['prior_hypit_technical_pilots'] = archived_delivery(DELIVERY[seed], guide_base)
                row['stage'] = 'historical_hypit_pilot'
                row['gate'] = '已有完整链路研究样片。同一地点的分支版本只算一个地点，仍需业务审核。'
            else:
                row['stage'], row['gate'] = ISSUES.get(
                    seed, ('archived_background_only', '已有可复核的环境参考，先验证景深、原车受光与道路几何。'))
        resolved.append(row)
    return resolved, archive


def assess(order_path, evidence):
    inventory = load(evidence / 'inventory.json')
    first = load(evidence / 'coastal-cpu-guide-audit.json')['reports']
    landscape = load(evidence / 'landscape-pilot-audit.json')
    with order_path.open(newline='', encoding='utf-8') as stream:
        requests = list(csv.DictReader(stream, delimiter='\t'))
    if (len(requests) != 100 or {r['order_id'] for r in requests} != {f'ENV-{i:03d}' for i in range(1, 101)}
            or len({r['scene'] for r in requests}) != 100 or len({r['signature'] for r in requests}) != 100):
        raise ValueError('Expected 100 distinct environment requests and visual signatures')
    matched, archive = resolve(requests, inventory['manifest'], first[0]['source_sha256'])
    excluded = [{'source': archive[seed], 'reason': reason} for seed, reason in REJECTED_ARCHIVE_SCENES.items()]
    stage_counts = dict(Counter(row['stage'] for row in matched))
    local = [v['local_seconds_two_controls_and_anchored_preview'] for v in landscape['results']]
    ferry = next(row for row in matched if row['order_id'] == 'ENV-002')
    river = next(row for row in matched if row['order_id'] == 'ENV-001')
    reflections = evidence / 'river-reflection-audit.json'
    if reflections.is_file():
        proof = load(reflections)
        if proof['base_river_controls_sha256'] != first[0]['control_sha256']:
            raise ValueError('Reflection evidence must follow the approved river control')
        river['reflection_cpu_trial'] = {
            'evidence_filename': reflections.name, 'evidence_sha256': digest(reflections),
            'median_frame_changed_reflection_pixels': proof['median_frame_changed_reflection_pixels'],
            'median_frame_mean_rgb_change': proof['median_frame_mean_rgb_change_in_changed_reflection_pixels'],
            'protected_pixels_changed': proof['changed_driver_lamp_road_outside_vehicle_pixels'],
        }
    repair_path = evidence / 'river-bridge-sky-repair.json'
    playable = evidence / 'river-bridge-actual.mp4'
    repair = load(repair_path)
    before = load(evidence / 'river-bridge-actual.json')['hypit']
    selected = repair['new_delivery']
    if (repair['actual_video_sha256_before'] != before['variant']['file_sha256']
            or selected['native_receipt_sha256'] != before['native_receipt_sha256']
            or selected['original_master_sha256'] != before['original_master_sha256']
            or selected['variant']['file_sha256'] != digest(playable)
            or not selected['audio']['pcm_identical_to_source'] or repair['new_modelarts_calls'] != 0):
        raise ValueError('The selected river bridge clip does not match its original H3 and repair receipts.')
    river['selected_hypit_variant'] = {'evidence': repair_path.name, 'evidence_sha256': digest(repair_path),
                                       'file': playable.name, 'sha256': digest(playable)}
    write_json(evidence / 'environment-order-assessment.json', {
        'scope': '100 distinct visual requests and currently verified technical pilots',
        'same_frozen_coastal_mother_sha256': first[0]['source_sha256'],
        'request_count': len(matched),
        'stage_counts': stage_counts,
        'unique_technical_hypit_environment_pilots': stage_counts['historical_hypit_pilot'],
        'unique_published_business_approved_environment_orders': 0,
        'new_h3_or_hypit_runs': 0,
        'routes': dict(Counter(row['route'] for row in matched)),
        'measured_throughput': {
            'new_cpu_controls': len(local) * 2,
            'new_cpu_controls_supply_scope': 'two control projections and one local 144-frame preview for each donor',
            'cpu_seconds_per_donor_measured': local,
            'cpu_seconds_total': landscape['measured_local_camera_and_output_stage_s_excluding_warm_master_read'],
            'archived_ferry_wall_seconds_single_native_and_hypit_run_examples':
                [row['local_actual_wall_s'] for row in ferry['prior_hypit_technical_pilots']],
            'scaling_boundary': 'Source sourcing, shot compatibility, retesting and acceptance remain the measured bottlenecks.',
        },
        'orders': matched,
        'discarded_source_scenes': excluded,
    })
    print(stage_counts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--orders', type=Path, default=HERE / 'environment-orders.tsv')
    cli.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = cli.parse_args()
    assess(args.orders, args.evidence)
