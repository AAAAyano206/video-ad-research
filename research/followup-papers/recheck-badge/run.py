"""Rebuild three same-input crest arms with the original ModelArts H3 VAE and Hypit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / '.runtime/recheck-badge'
BADGE = ROOT / 'research/production-proof/badge'
ARCHIVE = ROOT / '.runtime/production-proof/badge/v02'
GEOMETRY = ROOT / 'research/followup-structure/peer-review/badge-roi-geometry.json'
REAL = BADGE / 'evidence'
CHECKPOINT = '924832324df60052c8bca092f0e78d76fe82e9c6583d7fd1131c53e11876ff06'
ROLES = ('guide-only', 'vae-rank0', 'vae-rank3')
ARCHIVED = {'master': 'source-hood.mp4', 'guide-only': 'without-native-delta.mp4',
            'vae-rank3': 'photo-real-badge.mp4', 'fixed-light': 'fixed-light-control.mp4'}
CONTRASTS = (('vae-rank0', 'guide-only'), ('vae-rank3', 'vae-rank0'),
             ('vae-rank3', 'guide-only'), ('guide-only', 'fixed-light'))
KEYFRAMES = (16, 46, 70, 83, 111, 134)
LUMA = np.array([.2126, .7152, .0722], np.float32)
W, H, N = 576, 384, 144


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def launch(args, timeout):
    return subprocess.run(args, cwd=ROOT, capture_output=True, check=True, timeout=timeout).stdout


def verify_native(source, outdir, operation):
    out = outdir / ('code.latent' if operation == 'encode' else 'hero.mp4')
    note = load(outdir / 'receipt.json')
    expected = {'input_sha256': sha(source), 'output_sha256': sha(out),
                'checkpoint_header_sha256': CHECKPOINT, 'matrix_mode': 'dequant',
                'production_weight_written': False, 'worker_queue_submissions': 0,
                'resident_processes_unchanged': True, 'checkpoint_disk_identity_unchanged': True}
    if any(note[k] != val for k, val in expected.items()):
        raise ValueError(f'{outdir.name} does not match the signed original H3 CPU operation')
    return out, note


def archived_native():
    root = ARCHIVE / 'cpu'
    frozen = load(ARCHIVE / 'frozen.json')
    published = load(REAL / 'review.json')
    for name, digest in frozen['jobs'].items():
        if sha(root / name) != digest:
            raise ValueError('Input movie does not agree with the historical frozen plate')
    projected = root / 'projected.latent'
    if sha(projected) != published['native']['projection_file_sha256']:
        raise ValueError('Historical rank-three input fingerprint differs')
    base, a = verify_native(root / 'base.mp4', root / 'base-encode', 'encode')
    target, b = verify_native(root / 'reference.mp4', root / 'guide-encode', 'encode')
    neutral, c = verify_native(base, root / 'base-decode', 'decode')
    rank_three, d = verify_native(projected, root / 'edited-decode', 'decode')
    if [a, b, c, d] != published['native']['model_vae_ops']:
        raise ValueError('Underlying receipts differ from the first trial publication')
    return (base, target, projected, neutral, rank_three), (a, b, c, d)


def setup_guide():
    crest = module('crest_original', BADGE / 'genuine_crest.py')
    crest.lamp_crop.CPU_W, crest.lamp_crop.CPU_H, crest.lamp_crop.COUNT = crest.VW, crest.VH, crest.VC
    raw, texture, photo_alpha, lineage = crest.decode_assets()
    rectangles, tracking = crest.old.track(raw)
    controls = crest.make_guide(raw, rectangles, texture, photo_alpha)
    geometry = load(GEOMETRY)
    if (geometry['source_sha256'] != lineage['sized_source_sha256']
            or geometry['reference_cutout_sha256'] != lineage['source_crest_photo_derivative_sha256']
            or geometry['tracking_script_sha256'] != sha(Path(crest.old.__file__))
            or geometry['warp_script_sha256'] != sha(BADGE / 'genuine_crest.py')):
        raise ValueError('Frozen badge source, donor, tracker or warp implementation changed')
    original_pose = geometry['points_clockwise_top_left_top_right_bottom_right_bottom_left']
    if not np.array_equal(np.float32(original_pose), controls['pose']):
        raise ValueError('Rebuilt overlay geometry must match the previously frozen source-only track')
    if list(geometry['tracking_support_count']) != tracking.tolist():
        raise ValueError('Original tracker support changed')
    return crest, raw, controls, lineage


def stage(crest, raw, controls, paths):
    for field, target, plates in (('base', ARCHIVE / 'cpu/base.mp4', raw),
                                   ('reference', ARCHIVE / 'cpu/reference.mp4', controls['guide'])):
        area = plates[:, crest.Y:crest.Y + crest.CH, crest.X:crest.X + crest.CW]
        scaled = np.stack([cv2.resize(frame, (crest.VW, crest.VH), interpolation=cv2.INTER_AREA) for frame in area])
        padded = np.concatenate([scaled, np.repeat(scaled[-1:], crest.VC - N, axis=0)])
        repro = WORK / f'frozen-{field}.mp4'
        crest.lamp_crop.encode_input(repro, padded)
        if sha(repro) != sha(target):
            raise ValueError(f'Recomputed {field} H3 plate must byte-match archive')
    base, target = [crest.lamp_crop.open_latent(path) for path in paths[:2]]
    _, _, slots, h, w = base.shape
    alpha = controls['latent_gate'][:, crest.Y:crest.Y + crest.CH, crest.X:crest.X + crest.CW]
    gate = np.stack([cv2.resize(mask.astype(np.float32), (crest.VW, crest.VH), interpolation=cv2.INTER_AREA)
                     for mask in alpha])
    gate = np.concatenate((gate, np.repeat(gate[-1:], crest.VC - N, axis=0)))
    scope = crest.lamp_crop.project_response(gate, h, w, slots, 15)
    rank0 = base + (scope * (target - base)).astype(np.float32)
    rank3, projection = crest.lamp_crop.fit(base, target, gate)
    repro = WORK / 'rank3-rebuilt.latent'
    crest.lamp_crop.write_latent(repro, rank3)
    if sha(repro) != sha(paths[2]):
        raise ValueError('Original rank-three projection cannot be reproduced byte-for-byte')
    protect = np.broadcast_to(scope == 0, rank0.shape)
    if not (np.array_equal(rank0[protect], base[protect]) and np.array_equal(rank3[protect], base[protect])):
        raise ValueError('A latent arm has escaped its registered support')
    rank0_path = WORK / 'rank0.latent'
    crest.lamp_crop.write_latent(rank0_path, rank0)
    save(WORK / 'stage.json', {
        'frozen_history_sha256': sha(ARCHIVE / 'frozen.json'), 'frozen_public_receipt_sha256': sha(REAL / 'review.json'),
        'rank3_public_projection_heldout': projection, 'protocol_sha256': sha(HERE / 'PROTOCOL.md'),
        'source_roi_sha256': sha(GEOMETRY), 'badge_original_script_sha256': sha(BADGE / 'genuine_crest.py'),
        'rank0_tensor_sha256': sha(rank0_path), 'rank3_tensor_sha256': sha(repro), 'rank_shape': list(base.shape),
        'rank0_changed_components': int(np.count_nonzero(rank0 != base)),
        'rank3_minus_rank0_changed_components': int(np.count_nonzero(rank3 != rank0)),
        'outside_scope_latent_changes': 0, 'crop_xywh': [crest.X, crest.Y, crest.CW, crest.CH],
        'native_input_width_height_frames': [crest.VW, crest.VH, crest.VC], 'output_frames': N,
        'rebuilt_input_mp4_sha256': {key: sha(WORK / f'frozen-{key}.mp4') for key in ('base', 'reference')},
    })


def decode_rank0():
    plan = load(WORK / 'stage.json')
    source = WORK / 'rank0.latent'
    if sha(source) != plan['rank0_tensor_sha256'] or sha(HERE / 'PROTOCOL.md') != plan['protocol_sha256']:
        raise ValueError('Rank-zero input or protocol differs from the preparation manifest')
    if (WORK / 'decode/receipt.json').exists():
        raise ValueError('An actual decode already exists. Use verify or export to reuse it')
    audit = module('isolated_cpu_preflight', ROOT / 'research/paper/module-attribution/run.py')
    before = audit.modelarts_probe()
    if (before['memory_available_gib'] < 64 or before['cpu_affinity'] < 8 or before['cpu_research_busy']
            or before['checkpoint_header_sha256'] != CHECKPOINT or before['worker_count'] != 4):
        raise RuntimeError('Original H3 transaction preflight did not find an available isolated CPU slot')
    save(WORK / 'probe-before.json', before)
    width, height, length = plan['native_input_width_height_frames']
    started = time.monotonic()
    try:
        stdout = launch([sys.executable, '-B', str(ROOT / 'research/quality-round/cpu-vae/run.py'), 'decode', str(source),
                         '--out', str(WORK / 'decode'), '--width', str(width), '--height', str(height), '--frames', str(length),
                         '--matrix', 'dequant', '--timeout', '150'], timeout=185)
        (WORK / 'decode-stdout.log').write_bytes(stdout)
    except subprocess.CalledProcessError as error:
        (WORK / 'decode-stderr.log').write_bytes(error.stderr)
        raise
    finally:
        after = audit.modelarts_probe()
        save(WORK / 'probe-after.json', after)
    if (after['cpu_research_busy'] or any(before[k] != after[k] for k in
                                         ('checkpoint_identity_sha256', 'existing_worker_fingerprint'))):
        raise RuntimeError('Remote original H3 process/checkpoint identity or lock status changed')
    verify_native(source, WORK / 'decode', 'decode')
    save(WORK / 'decode-timing.json', {'wall_seconds_including_SSH_and_shutdown_probe':
                                      round(time.monotonic() - started, 3)})


def composition(crest, raw, controls, neutral, arm):
    decode = lambda path: crest.from_rgb(path, crest.VH, crest.VW, crest.VC)[:N]
    delta = decode(arm).astype(np.float32) - decode(neutral)
    output = controls['guide'].copy()
    stats = []
    crop = np.s_[:, crest.Y:crest.Y + crest.CH, crest.X:crest.X + crest.CW]
    for i, (value, alpha, allowed) in enumerate(zip(delta, controls['matte'][crop], controls['scope'][crop], strict=True)):
        signal = cv2.resize(value, (crest.CW, crest.CH), interpolation=cv2.INTER_LINEAR)
        soft = cv2.GaussianBlur(signal @ LUMA, (0, 0), 2.5)
        transfer = soft.clip(-18, 24) * .33 * alpha.astype(np.float32)
        patch = output[crop][i]
        patch[allowed] = np.rint(np.clip(patch + transfer[..., None], 0, 255)).astype(np.uint8)[allowed]
        stats.append(float(np.abs(transfer[alpha > .66]).mean()))
    if np.any(output[~controls['scope']] != raw[~controls['scope']]):
        raise ValueError('The pre-Hypit arm changed a protected pixel')
    return output, float(np.median(stats))


def qp_plate_ok(crest, output, label, group):
    probe = WORK / f'{label}-archived-qp0.mp4'
    crest.exp.high.output(probe, output, 0)
    if sha(probe) != group['outputs']['improved']['original_input_sha256']:
        raise ValueError(f'{label} reconstruction differs from its prior high-quality Hypit carrier')
    return sha(probe)


def export(crest, raw, controls, lineage, paths, history):
    neutral, rank3 = paths[-2:]
    rank0, receipt = verify_native(WORK / 'rank0.latent', WORK / 'decode', 'decode')
    group = load(REAL / 'review.json')
    pictures, influence = {'guide-only': controls['guide']}, {'guide-only': 0.}
    for key, decoded in (('vae-rank0', rank0), ('vae-rank3', rank3)):
        pictures[key], influence[key] = composition(crest, raw, controls, neutral, decoded)
    expected_carriers = {
        'guide-only': qp_plate_ok(crest, pictures['guide-only'], 'guide-only', group['hypit_ablation']),
        'vae-rank3': qp_plate_ok(crest, pictures['vae-rank3'], 'vae-rank3', group['actual_hypit']),
    }
    rendered = {}
    if np.any(pictures['guide-only'][~controls['scope']] != raw[~controls['scope']]):
        raise ValueError('Shared guide has escaped the protected region')
    before = time.monotonic()
    with crest.close_new_hypit_projects(WORK):
        plate, master, sound = crest.prepare_master(WORK, (crest.SOURCE, crest.old.MASTER_SHA))
        del plate  # The already-signed input plate was used for both original encodes.
        for role in ROLES:
            out, hypit = crest.exp.perform_hypit(WORK, pictures[role], controls['flat'],
                                                (crest.SOURCE, crest.old.MASTER_SHA), master, sound, role)
            rendered[role] = hypit
            for key in ('master', 'ab'):
                if hypit['outputs'][key]['decoded_rgb_frames_sha256'] != group['actual_hypit']['outputs'][key]['decoded_rgb_frames_sha256']:
                    raise ValueError(f'{role} changed the common decoded {key} control')
            if role in expected_carriers:
                old = group['hypit_ablation' if role == 'guide-only' else 'actual_hypit']['outputs']['improved']
                for field in ('original_input_sha256', 'decoded_rgb_frames_sha256', 'decoded_pcm_sha256'):
                    if hypit['outputs']['improved'][field] != old[field]:
                        raise ValueError(f'{role} replay differs from its historical {field}')
            shutil.copyfile(out / 'improved.mp4', HERE / f'{role}.mp4')
    # Source and fixed-light controls use their original signed publications.
    for role in ('master', 'fixed-light'):
        source = REAL / ARCHIVED[role]
        if sha(source) != group['published_files'][source.name]['file_sha256']:
            raise ValueError(f'{role} publication fingerprint changed')
    save(HERE / 'run-receipt.json', {
        'prepared': load(WORK / 'stage.json'), 'original_source': lineage,
        'local_tools': {'python': sys.version.split()[0], 'numpy': np.__version__, 'opencv': cv2.__version__,
                        'pillow': pillow_version, 'ffmpeg': launch(['ffmpeg', '-version'], 10).decode().splitlines()[0]},
        'archived_original_vae_operations': history, 'rank0_new_modelarts_cpu_decode': receipt,
        'remote_preflight': load(WORK / 'probe-before.json'), 'remote_shutdown_probe': load(WORK / 'probe-after.json'),
        'wall': {'new_rank0_end_to_end': load(WORK / 'decode-timing.json'),
                 'export_command_s_including_cached_replays_and_shutdown': round(time.monotonic() - before, 3)},
        'ypre_native_signal_median_abs_levels': influence, 'hypit': rendered,
        'hypit_mother_version': master['hypit_version'], 'hypit_mother_build': master['build'],
        'historical_replay_byte_identical_pre_hypit': expected_carriers,
        'historical_replay_identical_decoded_video_and_pcm': ['guide-only', 'vae-rank3'],
        'main_h3_calls': 0, 'npu_allocated': 0,
    })


def provenance_regions():
    geometry = load(GEOMETRY)
    photo = REAL / 'crest-photo-cutout.png'
    if sha(photo) != geometry['reference_cutout_sha256']:
        raise ValueError('Published donor cutout differs from the frozen geometry')
    with Image.open(photo) as image:
        alpha = np.array(image.convert('RGBA'))[..., 3]
    ys, xs = np.where(alpha > 245)
    alpha = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255
    height, width = alpha.shape
    donor = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    points = np.float32(geometry['points_clockwise_top_left_top_right_bottom_right_bottom_left'])
    for pose in points:
        xform = cv2.getPerspectiveTransform(donor, pose)
        matte = cv2.warpPerspective(alpha, xform, (W, H), flags=cv2.INTER_LINEAR)
        expanded = cv2.dilate(np.uint8(matte > .02), ellipse).astype(bool)
        yield {'core': matte > .66, 'edge': (matte > .02) & (matte <= .66), 'hood_ring': expanded & (matte <= .02)}


def publish_inputs(crest, controls):
    # Compact archive of pixel ownership and the original guide at normalized donor coordinates.
    # Used only for reproducible readback, never for the experimental processor.
    structure = np.stack([crest.canonical(frame, pose, (128, 160))
                          for frame, pose in zip(controls['guide'], controls['pose'], strict=True)])
    path = HERE / 'measure-inputs.npz'
    np.savez_compressed(path, scope=np.packbits(controls['scope'].reshape(N, -1), axis=1),
                        source_glint=controls['source_glint'], canonical_guide=structure)
    doc = load(HERE / 'run-receipt.json')
    doc['public_measurement_inputs_sha256'] = sha(path)
    save(HERE / 'run-receipt.json', doc)


def highfreq_corr(p, q, yr, xr):
    h, w = p.shape[:2]
    roi = np.s_[int(yr[0] * h):int(yr[1] * h), int(xr[0] * w):int(xr[1] * w)]
    arrays = []
    for image in (p, q):
        level = image[roi] @ LUMA
        arrays.append((level - cv2.GaussianBlur(level, (0, 0), 2.)).reshape(-1))
    if min(a.std() for a in arrays) < .1:
        return 0.
    return float(np.corrcoef(*arrays)[0, 1])


def compare():
    audit = module('badge_public_media_audit', ROOT / 'research/followup-structure/audit.py')
    receipt = load(HERE / 'run-receipt.json')
    historical = load(REAL / 'review.json')
    roi = load(GEOMETRY)
    if (sha(GEOMETRY) != receipt['prepared']['source_roi_sha256']
            or sha(HERE / 'measure-inputs.npz') != receipt['public_measurement_inputs_sha256']):
        raise ValueError('Measurement inputs changed after registration')
    files = {key: HERE / f'{key}.mp4' for key in ROLES}
    files.update({key: REAL / ARCHIVED[key] for key in ('master', 'fixed-light')})
    media = {key: audit.media(path) for key, path in files.items()}
    for key in files:
        record = (receipt['hypit'][key]['outputs']['improved'] if key in ROLES
                  else historical['published_files'][files[key].name])
        if (media[key]['file_sha256'] != record['file_sha256']
                or [media[key]['width'], media[key]['height']] != roi['resolution']):
            raise ValueError(f'{key} no longer matches its registered file')
    if (not audit.same_pcm(*media.values()) or
            {entry['audio']['decoded_samples_per_channel'] for entry in media.values()} != {288000}):
        raise ValueError('Hypit changed the same-clock original 288000 stereo samples per channel')
    frames = {key: audit.frames(p, media[key]) for key, p in files.items()}
    with np.load(HERE / 'measure-inputs.npz', allow_pickle=False) as frozen:
        guide = frozen['canonical_guide']
        source_glint = frozen['source_glint']
        scope = np.unpackbits(frozen['scope'], axis=1, count=W * H).reshape(N, H, W).astype(bool)
    canonical_box = np.float32([[0, 0], [127, 0], [127, 159], [0, 159]])
    structure_bands = {'letter': ((.067, .199), (.18, .81)), 'horse': ((.450, .643), (.38, .63)),
                       'bars': ((.188, .534), (.635, .871)), 'overall': ((.085, .859), (.22, .77))}
    rows = []
    for i, zones in enumerate(provenance_regions()):
        zones['outside_declared_scope'] = ~scope[i]
        frame_row = {'frame': i, 'roi_pixel_counts': {reg: int(mask.sum()) for reg, mask in zones.items()},
                     'contrasts': {}, 'structure_to_original_guide': {}, 'badge_core_p83_Y': {}}
        if frame_row['roi_pixel_counts']['core'] < 1000 or any(count == 0 for count in frame_row['roi_pixel_counts'].values()):
            raise ValueError('One of the preregistered regions lacks sufficient pixels')
        for hi, lo in CONTRASTS:
            diff = frames[hi][i].astype(np.float32) - frames[lo][i]
            rgb = np.abs(diff).mean(axis=-1)
            luminance = diff @ LUMA
            frame_row['contrasts'][f'{hi}_minus_{lo}'] = {
                key: {'rgb_mae': float(rgb[reg].mean()), 'y_mae': float(np.abs(luminance[reg]).mean()),
                      'y_signed': float(luminance[reg].mean())} for key, reg in zones.items()}
        transform = cv2.getPerspectiveTransform(np.float32(roi['points_clockwise_top_left_top_right_bottom_right_bottom_left'][i]),
                                                canonical_box)
        for role in (*ROLES, 'fixed-light'):
            frame = frames[role][i]
            deprojected = cv2.warpPerspective(frame, transform, (128, 160))
            frame_row['structure_to_original_guide'][role] = {
                name: highfreq_corr(deprojected, guide[i], *window) for name, window in structure_bands.items()}
            frame_row['badge_core_p83_Y'][role] = float(np.percentile((frame @ LUMA)[zones['core']], 83))
        rows.append(frame_row)
    if len(rows) != N:
        raise ValueError('Incomplete readback from the originally logged video clock')
    summary = {}
    for name, contrast in rows[0]['contrasts'].items():
        stats = summary.setdefault(name, {})
        for region, fields in contrast.items():
            for key in fields:
                values = [r['contrasts'][name][region][key] for r in rows]
                p50, p95 = np.percentile(values, [50, 95])
                stats.setdefault(region, {})[key] = {'p50': float(p50), 'p95': float(p95)}
    structure = {role: {name: float(np.percentile([r['structure_to_original_guide'][role][name] for r in rows], 10))
                        for name in structure_bands} for role in (*ROLES, 'fixed-light')}
    clock = {role: float(np.corrcoef([r['badge_core_p83_Y'][role] for r in rows], source_glint)[0, 1])
             for role in (*ROLES, 'fixed-light')}
    report = {'measured_frames': N, 'independent_shots': 1, 'media': media, 'summary': summary,
              'target_structure_to_original_guide_P10_correlation': structure,
              'source_light_clock_correlation': clock, 'source_light_clock_trace': source_glint.tolist(), 'frame_rows': rows}
    return report, frames, roi


def check_values(actual, posted, path='results'):
    if isinstance(actual, dict) and isinstance(posted, dict) and actual.keys() == posted.keys():
        for key in actual:
            check_values(actual[key], posted[key], f'{path}/{key}')
        return
    if isinstance(actual, list) and isinstance(posted, list) and len(actual) == len(posted):
        for i, (current, expected) in enumerate(zip(actual, posted, strict=True)):
            check_values(current, expected, f'{path}/{i}')
        return
    if type(actual) is type(posted) is float and math.isclose(actual, posted, abs_tol=1.e-6):
        return
    if actual != posted:
        raise ValueError(f'Recomputed results differ at {path}: {actual!r} vs {posted!r}')


def board(frames, geometry):
    regular = ROOT / 'research/report-fonts/NotoSansSC-Regular.ttf'
    bold = ROOT / 'research/report-fonts/NotoSansSC-Bold.ttf'
    headings = ('原片银盾', 'A · 仅动态引导', 'B · A 加原 H3 VAE，rank 0', 'C · A 加原 H3 VAE，rank 3')
    path = HERE / 'same-time.jpg'
    canvas = Image.new('RGB', (1490, 1452), '#edf4f3')
    pen = ImageDraw.Draw(canvas)
    label = ImageFont.truetype(regular, 24)
    title = ImageFont.truetype(bold, 33)
    pen.text((24, 17), '真车标三臂对照 · 同一母版、同秒局部', font=title, fill='#163448')
    for i, (name, role) in enumerate(zip(headings, ('master', *ROLES), strict=True)):
        x = 25 + i * 366
        pen.text((x, 74), name, font=label, fill='#006968')
        for j, frame_no in enumerate(KEYFRAMES):
            pose = np.float32(geometry['points_clockwise_top_left_top_right_bottom_right_bottom_left'][frame_no])
            low = np.floor(pose.min(axis=0) - 20).astype(int)
            high = np.ceil(pose.max(axis=0) + 20).astype(int)
            image = Image.fromarray(frames[role][frame_no]).crop((*low, *high))
            scale = min(326 / image.width, 180 / image.height)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
            y = 117 + j * 218
            canvas.paste(image, (x + (326 - image.width) // 2, y + (180 - image.height) // 2))
            pen.text((x, y + 181), f'{frame_no / 24:.2f} 秒 · 原帧 {frame_no:03d}', font=label, fill='#163448')
    canvas.save(path, quality=92, subsampling=0)


def residual_board(frames, geometry):
    regular = ROOT / 'research/report-fonts/NotoSansSC-Regular.ttf'
    bold = ROOT / 'research/report-fonts/NotoSansSC-Bold.ttf'
    label = ImageFont.truetype(regular, 25)
    title = ImageFont.truetype(bold, 35)
    canvas = Image.new('RGB', (1000, 790), '#edf4f3')
    pen = ImageDraw.Draw(canvas)
    pen.text((24, 15), '有符号亮度差 · 增加每一步之后，哪些像素变了？', font=title, fill='#163448')
    neutral, positive, negative = (np.float32(rgb) for rgb in ((231, 232, 227), (182, 32, 43), (9, 103, 142)))
    pen.text((24, 65), '红色表示增亮，蓝色表示变暗，浅灰表示零。四图共用 ±8 码值色标。', font=label, fill='#163448')
    captions = ('加入原 H3 VAE 差分（B − A）', '加入秩三补偿（C − B）')
    for row, frame_no in enumerate((83, 134)):
        pose = np.float32(geometry['points_clockwise_top_left_top_right_bottom_right_bottom_left'][frame_no])
        low = np.floor(pose.min(axis=0) - 27).astype(int)
        high = np.ceil(pose.max(axis=0) + 27).astype(int)
        y = 151 + row * 309
        for col, (hi, lo) in enumerate(CONTRASTS[:2]):
            x = 25 + col * 490
            a, b = [frames[role][frame_no, low[1]:high[1], low[0]:high[0]] for role in (hi, lo)]
            levels = np.clip(((a.astype(np.float32) - b) @ LUMA) / 8, -1, 1)[..., None]
            patch = neutral + np.maximum(levels, 0) * (positive - neutral) + np.maximum(-levels, 0) * (negative - neutral)
            image = Image.fromarray(np.rint(patch).astype(np.uint8))
            scale = min(455 / image.width, 250 / image.height)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.NEAREST)
            canvas.paste(image, (x + (455 - image.width) // 2, y + (250 - image.height) // 2))
            if row == 0:
                pen.text((x, 109), captions[col], font=label, fill='#006968')
            pen.text((x, y + 254), f'{frame_no / 24:.2f} 秒 · 原帧 {frame_no:03d}', font=label, fill='#163448')
    canvas.save(HERE / 'signed-luma-residual.png', optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'decode', 'export', 'verify'))
    phase = parser.parse_args().phase
    cv2.setNumThreads(1)
    if phase == 'verify':
        current, _, _ = compare()
        check_values(current, load(HERE / 'results.json'))
        print(json.dumps({'frames_verified': N, 'rois': current['summary'],
                          'light_clock': current['source_light_clock_correlation'], 'read_only': True}, ensure_ascii=False))
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if phase == 'decode':
        decode_rank0()
        return
    crest, raw, controls, lineage = setup_guide()
    paths, history = archived_native()
    if phase == 'prepare':
        stage(crest, raw, controls, paths)
        return
    export(crest, raw, controls, lineage, paths, history)
    publish_inputs(crest, controls)
    report, frames, geometry = compare()
    save(HERE / 'results.json', report)
    board(frames, geometry)
    residual_board(frames, geometry)


if __name__ == '__main__':
    main()
