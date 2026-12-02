"""Test denser native H3 VAE edits against the same HDRI result resized from 576."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
from highres_shadow import state
from material_target import codec
from native_vae_budget import bounded_vae, stock_budget

WORK = high.WORK.parent
OUT = WORK / 'highres-native768'
SOURCE = WORK / 'highres-normal/gain-0.86'
HDRI = WORK / 'highres-hdri-source'
LOW = WORK / 'highres-hdri/gain-0.86'
REF = high.ref
W, H, N = 768, 512, 144
SHAPE = (1, 24, 47, H // 16, W // 16)
TIMES = (36, 64, 104, 113, 134, 143)
GAIN = .86


def geometry(path, frames):
    value = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                    'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(path)], timeout=15)
    stream = json.loads(value)['streams'][0]
    shape = (stream['width'], stream['height'], int(stream['nb_frames']), stream['avg_frame_rate'])
    if shape != (W, H, frames, '24/1'):
        raise ValueError(f'768 trial media {path.name} did not have the requested clock and geometry: {shape}')
    return stream


def rgb(path):
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', str(N), '-an',
                                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], timeout=55)
    return np.frombuffer(data, np.uint8).reshape(N, H, W, 3)


def resized(source, output, frames, qp):
    temporary = output.with_suffix('.staging.mp4')
    process = ['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-frames:v', str(frames), '-an',
               '-vf', f'scale={W}:{H}:flags=lanczos', '-c:v', 'libx264', '-preset', 'fast', '-threads', '2',
               '-qp' if qp == 0 else '-crf', str(qp), '-pix_fmt', 'yuv420p', str(temporary)]
    subprocess.run(process, check=True, timeout=55)
    geometry(temporary, frames)
    temporary.replace(output)


def emit(output, pixels):
    temporary = output.with_suffix('.staging.mp4')
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-video_size', f'{W}x{H}',
            '-framerate', '24', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-threads', '2',
            '-crf', '10', '-pix_fmt', 'yuv420p', str(temporary)]
    subprocess.run(args, input=pixels.tobytes(), check=True, timeout=65)
    geometry(temporary, N)
    temporary.replace(output)


def checked_inputs():
    original = json.loads((SOURCE / 'lineage.json').read_bytes())
    hdr = json.loads((HDRI / 'receipt.json').read_bytes())
    low = json.loads((LOW / 'lineage.json').read_bytes())
    fields = high.prior.WORK / 'guided-fields.npz'
    registry = json.loads((high.prior.WORK / 'guides.json').read_bytes())
    files = {SOURCE / 'red.mp4': original['selected_picture_sha256'], HDRI / 'masks.npz': hdr['pre_encode_mask_sha256'],
             LOW / 'red.mp4': low['selected_picture_sha256'], HDRI / 'receipt.json': low['target_sha256'],
             SOURCE / 'lineage.json': low['prior_clearcoat_lineage_sha256'], fields: registry['tracked_fields_sha256'],
             **{HDRI / (k + '.mp4'): hdr['reference_sha256s'][k] for k in ('neutral', 'normal')}}
    if (len({original['master_sha256'], hdr['master_sha256'], low['master_sha256'], registry['master_sha256'],
             REF.digest(high.prior.base.MASTER)}) != 1
            or hdr['native_source_sha256'] != original['selected_picture_sha256']
            or low['latent_gain'] != GAIN or original['h3_direct_used_as_input'] or hdr['h3_direct_used_as_input']
            or low['h3_direct_used_as_input'] or any(REF.digest(name) != value for name, value in files.items())):
        raise ValueError('768 references do not match the exact archived 576 HDRI and source geometry')
    return original, hdr, low, fields


def scope_576(fields):
    with np.load(HDRI / 'masks.npz', allow_pickle=False) as loaded:
        support = loaded['normal'].astype(np.float32)
    with np.load(fields, allow_pickle=False) as z:
        paint = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_LINEAR) for x in z['alpha']])
        guarded = np.stack([cv2.resize(x, (high.W, high.H), interpolation=cv2.INTER_NEAREST) for x in z['rear_guard']])
    if support.shape != (N, high.H, high.W) or not np.isfinite(support).all() or not 0. <= support.min() <= support.max() <= 1.:
        raise ValueError('HDRI scope has wrong bounds or geometry')
    paint[guarded > 0] = 0.
    prior_alpha = REF.smoothstep(support, .02, .24) * REF.smoothstep(paint, .11, .58)
    prior_alpha[guarded > 0] = 0.
    return prior_alpha, guarded


def masks(fields):
    prior_alpha, guarded = scope_576(fields)
    enlarged = lambda x, mode: cv2.resize(x, (W, H), interpolation=mode)
    alpha = np.stack([enlarged(x, cv2.INTER_LINEAR) for x in prior_alpha])
    protect = np.stack([enlarged(x, cv2.INTER_NEAREST) for x in guarded]) > 0
    alpha[protect] = 0.
    # Use the same physical footprint as the 576 run, then sample the same
    # tracked surface into the denser latent lattice.
    slots = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(SHAPE[2])]
    edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    pooled = [cv2.resize(enlarged(cv2.dilate(prior_alpha[i], edge), cv2.INTER_LINEAR),
                         (W // 16, H // 16), interpolation=cv2.INTER_AREA) for i in slots]
    gate = REF.smoothstep(np.stack(pooled), .025, .44)[None, None]
    return alpha, protect, gate


def stock_memory_for_native_canvas():
    proof = stock_budget()
    reserve = proof['reserve_bytes']
    resident = proof['weight_resident_upper_bytes']
    encode = round((9.5 * proof['encoder_tile_frames'] * H * W + 1_300_000_000) * 4 * 1.03)
    decode = round((9.5 * 158 * H * W + 270_000_000) * 4 * 1.03)
    return proof | {'target_resolution': [W, H], 'encode_activation_upper_bytes': encode,
                    'decode_activation_upper_bytes': decode,
                    'encode_required_free_bytes': resident + encode + reserve,
                    'decode_required_free_bytes': resident + decode + reserve}


def tensor_file(path, value):
    value = np.ascontiguousarray(value, dtype='<f4')
    if value.shape != SHAPE or not np.isfinite(value).all():
        raise ValueError('Actual H3 768 latent has unexpected shape or values')
    description = {'latent_format_version_0': {'dtype': 'F32', 'shape': [0], 'data_offsets': [0, 0]},
                   'latent_tensor': {'dtype': 'F32', 'shape': list(value.shape), 'data_offsets': [0, value.nbytes]}}
    header = json.dumps(description, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 8)
    high.prior.masked.save(path, struct.pack('<Q', len(header)) + header + value.tobytes())


class ScaledMotion:
    def __init__(self):
        self.flows = REF.flow_maps(REF.read_rgb(high.prior.base.MASTER))
        self.source_y, self.source_x = np.mgrid[:256, :384].astype(np.float32)
        self.target_y, self.target_x = np.mgrid[:H, :W].astype(np.float32)

    def __getitem__(self, key):
        x, y, valid = self.flows[key]
        component = lambda data, mode: cv2.resize(data, (W, H), interpolation=mode)
        return (self.target_x + 2. * component(x - self.source_x, cv2.INTER_LINEAR),
                self.target_y + 2. * component(y - self.source_y, cv2.INTER_LINEAR),
                component(valid.astype(np.uint8), cv2.INTER_NEAREST) > 0)


def review(out, source, low, candidate, cue, alpha):
    base_y = source.astype(np.float32) @ REF.LUMA
    low_effect = low.astype(np.float32) @ REF.LUMA - base_y
    native_effect = candidate.astype(np.float32) @ REF.LUMA - base_y
    scope = alpha > .25
    per_frame = {}
    for label, band in [(str(i), [i]) for i in TIMES] + [('all_144', np.arange(N))]:
        choice = scope[band]
        goal, before, after = (pixels[band][choice] for pixels in (cue, low_effect, native_effect))
        if len(goal):
            per_frame[label] = {'samples': int(len(goal)),
                                'matched_cue_mean_abs_luma': float(np.abs(goal).mean()),
                                'target_mse_upscaled_576': float(np.mean((before - goal) ** 2)),
                                'target_mse_native_768': float(np.mean((after - goal) ** 2)),
                                'mean_abs_luma_change_native_vs_upscaled': float(np.abs(after - before).mean())}
    frames = (64, 104, 134, 143)
    board = Image.new('RGB', (1536, 831), '#eef3f6')
    draw = ImageDraw.Draw(board)
    font = codec.font
    draw.text((16, 9), '同一 HDRI 参考 · H3 潜空间分辨率对照', font=font(31, True), fill='#143643')
    draw.text((16, 52), '两路使用同一画面素材。中栏的原始潜空间较小，右栏在更密的原生潜空间内执行同样的编辑。',
              font=font(18), fill='#325264')
    labels = ('归一化同母版原画', '576×384 结果，放大到同尺寸', '768×512 原生 H3 VAE')
    tracks = json.loads(high.prior.STRUCTURE.read_bytes())['frame_observations']
    for col, (title, pictures) in enumerate(zip(labels, (source, low, candidate), strict=True)):
        draw.text((16 + col * 504, 88), title, font=font(21, True), fill='#143643')
        for j, i in enumerate(frames):
            rect = tuple(round(2. * coord) for coord in tracks[i]['track_box'])
            crop = Image.fromarray(pictures[i]).crop(rect)
            ratio = min(480. / crop.width, 151. / crop.height)
            crop = crop.resize((round(crop.width * ratio), round(crop.height * ratio)), Image.Resampling.LANCZOS)
            board.paste(crop, (16 + col * 504, 120 + 171 * j))
            if col == 0:
                draw.text((16, 271 + 171 * j), f'{i / 24:.2f} 秒', font=font(17), fill='#325264')
    board.save(out / 'frame-review.jpg', quality=94, subsampling=0)
    return per_frame


def run(out, worker):
    out.mkdir(parents=True, exist_ok=True)
    original, hdr, low, fields = checked_inputs()
    budgets = stock_memory_for_native_canvas()
    active = state(worker)
    if active['busy'] or len(active['free']) != 2 or min(active['free']) < budgets['encode_required_free_bytes']:
        raise RuntimeError('Worker 2 is not idle or cannot meet the measured 768 VAE memory bound')
    alpha, protect, gate = masks(fields)
    base = out / 'geometry-control.mp4'
    resized(SOURCE / 'red.mp4', base, N, 0)
    resized(LOW / 'red.mp4', out / 'upscaled-576.mp4', N, 0)
    references, encodes, codes = {}, {}, {}
    for name in ('neutral', 'normal'):
        clip = out / f'reference-{name}.mp4'
        resized(HDRI / (name + '.mp4'), clip, 158, 0)
        references[name] = REF.digest(clip)
        latent, encodes[name] = bounded_vae('encode', clip, out / 'encode' / name, worker, active['pids'], budgets)
        codes[name] = latent, high.prior.masked.read_tensor(latent)
        if codes[name][1].shape != SHAPE:
            raise ValueError('Original H3 768 encoder did not emit expected native latent geometry')
        print(f'{name} 768 encode: {encodes[name]["seconds"]:.3f}s', flush=True)
    baseline, decode_empty = bounded_vae('decode', codes['neutral'][0], out / 'neutral-decode', worker, active['pids'], budgets)
    print(f'matched 768 neutral decode: {decode_empty["seconds"]:.3f}s', flush=True)
    neutral, edit = (codes[name][1] for name in ('neutral', 'normal'))
    field = neutral + np.float32(GAIN) * (gate * (edit - neutral))
    fixed = np.broadcast_to(gate == 0., field.shape)
    if not np.array_equal(neutral[fixed], field[fixed]):
        raise ArithmeticError('An edit escaped the 768 protected latent space')
    tensor = out / 'edited.latent'
    tensor_file(tensor, field)
    raw, decoded = bounded_vae('decode', tensor, out / 'edited-decode', worker, active['pids'], budgets)
    print(f'actual 768 edited decode: {decoded["seconds"]:.3f}s', flush=True)
    geometry(raw, N)
    source = rgb(base)
    flow = ScaledMotion()
    residual = rgb(raw).astype(np.float32) - rgb(baseline)
    filtered = REF.stabilize_difference(residual, alpha, flow)
    candidate = high.prior.base.compose(source, filtered, alpha)
    if np.any(candidate[protect] != source[protect]):
        raise ArithmeticError('Raw 768 candidate changed a protected original panel')
    picture = out / 'red.mp4'
    emit(picture, candidate)
    cue = (rgb(out / 'reference-normal.mp4').astype(np.float32) - rgb(out / 'reference-neutral.mp4')) @ REF.LUMA
    checks = review(out, source, rgb(out / 'upscaled-576.mp4'), rgb(picture), cue, alpha)
    if state(worker)['pids'] != active['pids']:
        raise RuntimeError('Resident production process changed during 768 VAE experiment')
    record = {'route': 'original_native_h3_vae_spatial_density_768', 'master_sha256': original['master_sha256'],
              'source_lineage_sha256': REF.digest(SOURCE / 'lineage.json'), 'hdr_recipe_sha256': REF.digest(HDRI / 'receipt.json'),
              'original_lower_resolution_lineage_sha256': REF.digest(LOW / 'lineage.json'), 'reference_scaled_sha256s': references,
              'reference_codec': 'matched Lanczos 768, H.264 qp0, 24fps, 144+14 frames', 'prior_rank_three': low['prior_reflection_rank_three'],
              'encodes': encodes, 'neutral_decode': decode_empty, 'candidate_decode': decoded, 'latent_shape': list(SHAPE),
              'gain': GAIN, 'paint_support_not_retracked_at_768': True, 'new_photographed_detail': False,
              'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'h3_direct_used_as_input': False,
              'no_change_latent_elsewhere_max_absolute_error': 0., 'pre_encoding_outside_changed_rgb_pixels': 0,
              'pre_encoding_rear_guard_changed_rgb_pixels': 0, 'resident_processes_unchanged': True,
              'preflight_free_memory': active['free'], 'stock_vae_budget': budgets, 'target_luma_comparison': checks,
              'candidate_sha256': REF.digest(picture), 'paired_upscaled_576_sha256': REF.digest(out / 'upscaled-576.mp4'),
              'frame_review_sha256': REF.digest(out / 'frame-review.jpg')}
    REF.dump(out / 'lineage.json', record)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    cli = parser.parse_args()
    cv2.setNumThreads(2)
    run(cli.out.resolve(), 2)
