"""Adapt the audited original-H3 passenger cohort to the offline review package."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from package_cohort import OUTPUT, RUNTIME, dump, fingerprint, load, sha


AUDIT = RUNTIME / 'person-audit/results.json'
ROSTER = RUNTIME / 'person-synthetic/bulk-ready.json'
REPAIR = RUNTIME / 'person-repair/final-hypit/review.json'
REPAIR_STAGE = RUNTIME / 'person-repair/final-batch'
PILOTS = {'passenger-e', 'passenger-f'}
FRAMES = 144
SCOPE = '同一条原 H3 车内母版，替换同一座位的虚构副驾，保留主驾、仪表台、玻璃边框和原声。'
METHOD = '虚构人像参考 → 原 H3 潜空间编解码与隔离权重'
TIMES = [.5, 1.5, 3, 4, 5, 5.83]


def pilot_review(row):
    quality = row['quality']
    protected = quality['candidate_to_source_in_protected']
    measures = (quality['source_to_guide'], quality['candidate_to_guide'],
                quality['candidate_to_source_in_edit'], *protected.values())
    if (set(protected) != {'driver', 'dashboard', 'glass_trim', 'outside'}
            or any(row['frames'] != FRAMES for row in measures)):
        raise ValueError(f'Incomplete pilot quality record: {row["id"]}.')
    before, after, edit, *_ = (measure['median_frame_rgb_mae'] for measure in measures)
    guard = max(measure['p95_frame_rgb_mae'] for measure in protected.values())
    if before <= 0 or after >= .66 * before or edit < 2.5 or guard > 1.8:
        raise ValueError(f'Pilot missed its independent reference-match or protection check: {row["id"]}.')
    return (f'独立核验通过。相对母版，到人物参考的颜色差下降 {(1 - after / before):.1%}，'
            f'四项保护区的逐帧 RGB 差 P95 最高为 {guard:.2f}/255。')


def source_record(row):
    key, source = row['id'], row['source']
    if source['original_h3_source'] is not False:
        raise ValueError(f'Invalid portrait reference provenance: {key}.')
    if key in PILOTS:
        if source['image_id'] != key or source['entirely_fictional'] is not True:
            raise ValueError(f'Invalid independently generated portrait reference: {key}.')
        return {'asset_id': key, 'label': 'ImageGen 单独生成的虚构副驾参考图', 'generator': source['generator'],
                'reference_sha256': fingerprint(source['sha256'], key)}
    plate = source['sheet_file'].removeprefix('plate-').removesuffix('.png').upper()
    if plate not in ('A', 'B', 'C', 'D') or source['source_medium'] != 'fictional ImageGen portrait grid':
        raise ValueError(f'Invalid fictional portrait grid provenance: {key}.')
    return {'asset_id': key, 'label': f'ImageGen 虚构人像图集 {plate}，第 {source["row"]} 行第 {source["column"]} 列',
            'generator': 'ImageGen', 'reference_sha256': fingerprint(source['crop_sha256'], key)}


def appearance_risks(audit, identifiers):
    review = audit.get('near_identity_review')
    suggestions = defaultdict(list)
    if review:
        count = len(identifiers)
        if review['pairs_compared'] != count * (count - 1) // 2:
            raise ValueError('The appearance shortlist was not computed on these audited passenger clips.')
        for pair in review['flagged_pairs']:
            left, right = pair['ids']
            if left == right or left not in identifiers or right not in identifiers:
                raise ValueError('An appearance flag points outside the actual passenger cohort.')
            suggestions[left].append(right)
            suggestions[right].append(left)
    return suggestions, review


def checked_audit(audit_path, roster_path, allow_partial, observations):
    audit_bytes = audit_path.read_bytes()
    audit, roster = json.loads(audit_bytes), load(roster_path)
    registered = roster['selected_100_identities']
    entries = {entry['id']: entry for entry in registered}
    rows = audit['rows']
    ids = {row['id'] for row in rows}
    if (audit['schema_version'] != 1 or sha(roster_path) != audit['roster_sha256']
            or len(entries) != audit['verified_distinct_source_count'] or len(entries) != audit['selected_count']
            or len(entries) != len(registered) or len(entries) != 100
            or not PILOTS.issubset(entries) or not ids.issubset(entries)
            or audit['verified_new_text_to_video_calls_for_variants'] != 0
            or len(rows) != len(ids) or len(rows) != audit['verified_actual_count']
            or len(rows) != audit['verified_distinct_decoded_picture_count']
            or set(audit['missing_ids']) != set(entries) - ids
            or set(audit['group_checkpoint_ids_pending_batch_final']) != {row['id'] for row in rows
                                                                        if row['status'] == 'group-checkpoint'}):
        raise ValueError('The passenger roster and verified current actual outputs disagree.')
    if not allow_partial:
        if (audit['complete'] is not True or ids != set(entries) or audit['missing_ids']
                or audit['group_checkpoint_ids_pending_batch_final'] or audit['batch_technical_pass_count'] != 98
                or audit['pilot_count_without_same_batch_quality_gate'] != 2):
            raise ValueError('The official passenger ZIP requires 98 final batch clips and both independent pilots.')
    seen_film, seen_picture = set(), set()
    source_pcm = audit['source_master']['decoded_pcm_sha256']
    master = audit['source_master']['normalized_hypit_master']
    if (not master or master['decoded_pcm_sha256'] != source_pcm
            or master['original_input_sha256'] != audit['source_master']['file_sha256']
            or master['decoded_frames'] != FRAMES or master['decoded_rgb_frames_sha256'] is None):
        raise ValueError('The audited normalization of the original H3 mother is missing.')
    risks, similar = appearance_risks(audit, ids)
    verified = []
    for row in rows:
        key = row['id']
        receipt = row['delivery']
        if (row['source'] != entries[key]['source'] or row['control_sha256'] != entries[key]['control_sha256']
                or receipt['decoded_pcm_sha256'] != source_pcm or receipt['decoded_frames'] != FRAMES
                or receipt['changed_frames_vs_master'] != FRAMES or receipt['file_sha256'] in seen_film
                or receipt['decoded_rgb_frames_sha256'] in seen_picture
                or receipt['decoded_rgb_frames_sha256'] == master['decoded_rgb_frames_sha256']):
            raise ValueError(f'Unregistered, repeated or wrong-audio delivery: {key}.')
        seen_film.add(receipt['file_sha256'])
        seen_picture.add(receipt['decoded_rgb_frames_sha256'])
        notes = []
        if key in PILOTS:
            if row['status'] != 'pilot-final' or row['technical_pass'] is not None:
                raise ValueError(f'Invalid status for independently reviewed pilot: {key}.')
            group = '独立复核样片'
            notes.append(pilot_review(row))
        else:
            stages = ('batch-final', 'group-checkpoint') if allow_partial else ('batch-final',)
            if row['status'] not in stages or row['technical_pass'] is not True:
                raise ValueError(f'The passenger clip is missing batch technical qualification: {key}.')
            group = '已完成批次' if row['status'] == 'batch-final' else '已回传小组实片 · 等整批回执'
            notes.append('已核对局部变更、原驾驶员与车内保护区、原声及亮度稳定性。')
        observation = observations.get(key, {})
        if observation.get('video_sha256') == receipt['file_sha256'] and observation.get('note'):
            notes.append('接缝抽查。' + observation['note'])
        else:
            notes.append('接缝待逐条复核。建议在 0.50、3.00 和 5.00 秒对照发际边缘、下巴和衣领。')
        if risks[key]:
            notes.append('同角度成片外观接近，建议对照 ' + '、'.join(risks[key]) + '。')
        verified.append((row, group, ' '.join(notes)))
    return audit, hashlib.sha256(audit_bytes).hexdigest(), verified, similar


def normalized(audit_path, roster_path, sample, observations):
    audit, audit_sha, verified, similarity = checked_audit(audit_path, roster_path, sample is not None, observations)
    if sample is not None:
        if not 1 <= sample < 100 or len(verified) < sample:
            raise ValueError('--sample requires 1 to 99 already verified actual clips.')
        batch_and_group = [record for record in verified if record[0]['id'] not in PILOTS]
        checked = [record for record in verified if record[0]['id'] in PILOTS]
        verified = (checked + batch_and_group)[:sample]
    master = audit['source_master']['normalized_hypit_master']
    rows = [{'id': row['id'], 'label': (f'虚构副驾 {row["id"][-1].upper()}' if row['id'] in PILOTS else
                                        f'虚构副驾 · {row["id"]}'),
             'path': str((audit_path.parent / row['actual_mp4']).resolve(strict=True)),
             'receipt': row['delivery'], 'technical_pass': True, 'source': source_record(row),
             'evidence_sha256': audit_sha, 'group': group, 'note': note}
            for row, group, note in verified]
    limitations = [
        '统一座位、构图和正面。副驾使用同一条座位与眼位轨迹，额外的转头、唇动、主动表情和对白需要分别验证。',
        '接缝风险独立观察。重点看发际边缘、下巴和衣领，以及邻近玻璃的反光与人物肤色。',
        '独立核验样片为 E/F。批量技术筛查、同角度外观接近提示和业务画面验收各有不同口径。',
    ]
    if any(observations.get(row['id'], {}).get('video_sha256') == row['delivery']['file_sha256']
           for row, _, _ in verified):
        limitations.append('已看的局部样片可见下巴亮边，部分发际边缘细节发糊。对应实片的提示附在每条下方。')
    if similarity:
        limitations.append(f'成片同角度外观筛查比较了 {similarity["pairs_compared"]:,} 对，'
                           f'有 {len(similarity["flagged_pairs"])} 对进入近似复看。差异量用于定位目测样片。')
    if sample is not None:
        limitations.insert(0, '播放器小验包。此包仅选取少数已实际导出的样片验证离线打开与回执。')
    category = '人物 · 播放器小验' if sample is not None else '人物'
    return {'category': category, 'scope': SCOPE,
            'method': METHOD + ' → Hypit 输出', 'limitations': limitations,
            'audit_summary': ('小验样片通过实际文件复核。' if sample is not None else
                              '98 条批量实片通过技术检查，E/F 两条使用独立的参考贴合和保护区核验。业务画面验收待确认。'),
            'expected_count': len(rows), 'reference_second': 3, 'review_checkpoints': TIMES,
            'cohort_proof_sha256': audit_sha,
            'master': {'path': str((audit_path.parent / master['actual_mp4']).resolve(strict=True)), 'receipt': master},
            'rows': rows}


def repair_record(row, original, stage):
    key = row['id']
    path = stage / ('pilots' if key in PILOTS else original['run']) / key / 'repair-receipt.json'
    raw = path.read_bytes()
    signature = hashlib.sha256(raw).hexdigest()
    repaired = json.loads(raw)
    supplied = row['repair_receipt_sha256']
    old_sha = original['delivery']['file_sha256']
    source = repaired['B-face-and-collar']
    receipt = row['delivery']
    if (supplied != signature or repaired['id'] != key
            or old_sha != row['for_original_edit']['file_sha256'] or old_sha != repaired['source_sha256']
            or old_sha != repaired['original_provenance']['original_hypit_delivery']['file_sha256']
            or receipt['source_sha256'] != receipt['original_input_sha256']
            or receipt['original_input_sha256'] != source['file_sha256']
            or sha(Path(source['path'])) != source['file_sha256']):
        raise ValueError(f'Broken original latent edit or repair-input lineage: {key}.')

    original_face = repaired['opaque_face_seat_residue_highpass_luma_correlation']
    original_collar = repaired['collar_luma_p90_before_A_B_0_to_255_median_over_timeline']
    face = row['face_blank_seat_luma_correlation_before_and_after']
    collar = row['collar_p90_before_and_after']
    if (face != [original_face[1], original_face[3]] or collar != [original_collar[0], original_collar[2]]
            or not all(math.isfinite(value) for value in (*face, *collar))):
        raise ValueError(f'Redelivery metrics disagree with the sampled repair evidence: {key}.')
    return signature, face, collar


def repaired_normalized(audit_path, roster_path, repair_path, stage, sample, observations, appearance):
    old, _, verified, old_similarity = checked_audit(audit_path, roster_path, sample is not None, observations)
    original_master = old['source_master']['normalized_hypit_master']
    original = {row['id']: row for row, _, _ in verified}
    original_risks, _ = appearance_risks(old, set(original))
    raw = repair_path.read_bytes()
    repair_sha = hashlib.sha256(raw).hexdigest()
    review = json.loads(raw)
    records = {row['id']: row for row in review['rows']}
    master = review['master']
    if (not records or len(records) != len(review['rows']) or not records.keys() <= original.keys()
            or review['redelivered'] != len(records)
            or any(review[key] != 0 for key in ('new_VAE_encodes', 'new_VAE_decodes', 'new_T2V_calls'))
            or any(master[key] != original_master[key] for key in ('file_sha256', 'decoded_rgb_frames_sha256',
                                                                    'decoded_pcm_sha256', 'original_input_sha256',
                                                                    'decoded_frames'))):
        raise ValueError('The seam-repaired set does not match the audited original clips and common mother.')
    if sample is None:
        if (review['complete'] is not True or records.keys() != original.keys()
                or len(records) != 100 or review['technical_pass_count'] != 100):
            raise ValueError('The official portrait ZIP requires 100 seam-repaired, audited Hypit MP4 files.')
    elif not 1 <= sample < 100 or sample > len(records):
        raise ValueError('--sample requires 1 to 99 actual seam-repaired clips when --repair is set.')
    if appearance and appearance['repair_review_sha256'] != repair_sha:
        raise ValueError('The post-repair appearance review references different final media evidence.')
    repaired_risks, new_similarity = appearance_risks(appearance or review, set(records))

    rows, movies = [], {master['file_sha256']}
    pictures = {master['decoded_rgb_frames_sha256']}
    for key, item in records.items():
        old_row = original[key]
        receipt = item['delivery']
        old_receipt = old_row['delivery']
        if (item['technical_pass'] is not True or not item['technical_checks']
                or not all(value is True for value in item['technical_checks'].values())
                or receipt['id'] != key or receipt['decoded_pcm_sha256'] != master['decoded_pcm_sha256']
                or receipt['changed_frames_vs_master'] != FRAMES or receipt['decoded_frames'] != FRAMES
                or receipt['file_sha256'] == old_receipt['file_sha256']
                or receipt['decoded_rgb_frames_sha256'] == old_receipt['decoded_rgb_frames_sha256']
                or receipt['file_sha256'] in movies or receipt['decoded_rgb_frames_sha256'] in pictures):
            raise ValueError(f'Repaired delivery lacks its technical checks or unique preserved-clock media: {key}.')
        movies.add(receipt['file_sha256'])
        pictures.add(receipt['decoded_rgb_frames_sha256'])
        evidence, face, collar = repair_record(item, old_row, stage)
        note = [f'修复回执记录。面部与空座椅的纹理相关值 {face[0]:.3f} → {face[1]:.3f}，'
                f'领口亮部 P90 {collar[0]:.1f} → {collar[1]:.1f}（0 到 255）。',
                '修后仍需在 0.50、3.00、5.00 秒看下巴、衣领、发际与玻璃边缘。']
        observation = observations.get(key, {})
        if observation.get('video_sha256') == receipt['file_sha256'] and observation.get('note'):
            note.append('修后接缝抽查。' + observation['note'])
        elif observation.get('video_sha256') == old_receipt['file_sha256'] and observation.get('note'):
            note.append('修前接缝留档。' + observation['note'])
        if original_risks[key]:
            note.append('修前同角度外观接近：' + '、'.join(original_risks[key]) + '。')
        if repaired_risks[key]:
            note.append('修后同角度外观接近：' + '、'.join(repaired_risks[key]) + '。')
        label = f'虚构副驾 {key[-1].upper()}' if key in PILOTS else f'虚构副驾 · {key}'
        group = 'E/F 独立来源复核' if key in PILOTS else '批量来源复核'
        rows.append({'id': key, 'label': label, 'group': group, 'technical_pass': True,
                     'path': str((repair_path.parent / item['actual_mp4']).resolve(strict=True)),
                     'receipt': receipt, 'source': source_record(old_row), 'evidence_sha256': evidence,
                     'note': ' '.join(note)})
    if sample is not None:
        rows = rows[:sample]
    sample_title = '人物修后小验包 · ' if sample is not None else '人物'
    limits = ['同一座位、机位与副驾眼位轨迹。额外转头、唇动、主动表情和对白需要分别验证。',
              '面部纹理、下巴和领口使用局部修复。发丝、衣领与邻近玻璃的接缝需独立审看。',
              '修后成片已逐条核验共同母版、原声和修复回执。独立业务画面验收待确认。']
    if old_similarity:
        limits.append(f'修前同角度外观筛查比较了 {old_similarity["pairs_compared"]:,} 对，'
                      f'有 {len(old_similarity["flagged_pairs"])} 对作复看线索。修后筛查单独登记。')
    if new_similarity:
        limits.append(f'修后同角度外观筛查比较了 {new_similarity["pairs_compared"]:,} 对，'
                      f'有 {len(new_similarity["flagged_pairs"])} 对供目测复核。')
    if sample is not None:
        limits.insert(0, '播放器小验包，展示少数已实际修后导出的 Hypit 实片。')
    return {'category': sample_title, 'scope': SCOPE,
            'method': METHOD + ' → 去除空座椅串纹与修整领口 → Hypit 重新出片',
            'limitations': limits, 'expected_count': len(rows), 'reference_second': 3, 'review_checkpoints': TIMES,
            'cohort_proof_sha256': repair_sha,
            'audit_summary': ('少量修后实片播放器检查。' if sample is not None else
                              '98 条批量来源和 E/F 两条独立来源都完成修后技术核验。'
                              '此返工环节新增 H3 编解码和文生视频调用均为 0 次。'),
            'master': {'path': str((repair_path.parent / review['master_path']).resolve(strict=True)), 'receipt': master},
            'rows': rows}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', type=Path, default=AUDIT)
    cli.add_argument('--roster', type=Path, default=ROSTER)
    cli.add_argument('--sample', type=int, help='Explicitly label a small real-player test using N already verified clips')
    cli.add_argument('--repair', type=Path, help='Verified seam-repair report. Required for all full packages.')
    cli.add_argument('--repair-stage', type=Path, default=REPAIR_STAGE)
    cli.add_argument('--repair-appearance', type=Path, help='Same-view appearance comparisons for these exact repaired files')
    cli.add_argument('--observations', type=Path, help='Optional visual notes keyed to actual MP4 receipt SHA-256')
    cli.add_argument('--output', type=Path, help='Override the normalized JSON output path')
    args = cli.parse_args()
    target = args.output or OUTPUT / ('.checks/portrait-small.json' if args.sample is not None else 'portrait-final.json')
    observations = load(args.observations) if args.observations else {}
    appearance = load(args.repair_appearance) if args.repair_appearance else None
    if args.sample is None or args.repair:
        spec = repaired_normalized(args.audit, args.roster, args.repair or REPAIR, args.repair_stage,
                                   args.sample, observations, appearance)
    else:
        spec = normalized(args.audit, args.roster, args.sample, observations)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix='.portrait-manifest-', delete=False,
                            mode='w', encoding='utf-8') as temporary:
        temporary.write(dump(spec))
    Path(temporary.name).replace(target)
    print(f'{target.resolve()} ({len(spec["rows"])} authenticated actual variants)')
