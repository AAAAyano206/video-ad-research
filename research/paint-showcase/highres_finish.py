"""Use a real bounded H3 denoise pass to shape the edited broad reflection."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image

import guided_highres as high
from highres_merge import checked, load
from highres_shadow import state, vae

WORK, REF = high.WORK.parent, high.ref
PROMPT = (
    'A real luxury sports car photographed in one moving seaside tracking shot. '
    'The existing dark ruby red glossy paint has a natural continuous amber environment reflection '
    'across the upper side panel, with soft and uneven smooth transitions that follow the real curved '
    'metal, preserved small clearcoat glints, and rich deep red lower door shadows. '
    'Keep the existing original exact body and panel shapes, camera path, seascape, driver, '
    'glass, wheels, mirror, intake and door boundaries. The reflection moves continuously in the '
    'clear coat with the original motion; a single premium automotive live-action shot.'
)


def stage(out, source, target, proof):
    guide = load(target / 'receipt.json')
    if (proof['master_sha256'] != guide['master_sha256'] or proof['h3_direct_used_as_input'] is not False
            or REF.digest(target / 'receipt.json') != proof['reference_recipe_sha256']):
        raise ValueError('The starting edit and broad support must be from the same frozen input')
    chosen = checked(source / 'red.mp4', proof['selected_picture_sha256'])
    raw = checked(source / 'decoded/hero.mp4', proof['decode']['output_sha256'])
    latent = checked(source / 'edited.latent', proof['candidate_latent_sha256'])
    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, _, paint, protected, _, _, _ = high.setup(replay, high.COATED)
    with np.load(checked(target / 'masks.npz', guide['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        support = fields['reflection'].astype(np.float32)
    matte = REF.smoothstep(support, .035, .32) * REF.smoothstep(paint, .15, .67)
    matte[protected] = 0
    indices = [min(143, 17 * (i // 5) + 4 * (i % 5)) for i in range(high.LATENT_SHAPE[2])]
    coarse = np.stack([cv2.resize(matte[i], (high.W // 16, high.H // 16), interpolation=cv2.INTER_AREA) for i in indices])
    mask = np.rint(255 * REF.smoothstep(coarse, .07, .55)).astype(np.uint8)
    if not np.any(mask == 0) or not np.any(mask > 128):
        raise ValueError('Animated reflection support has no protected or strong latent core')
    mask_path = out / 'noise-matte.mkv'
    if not mask_path.is_file():
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-video_size',
                        f'{high.W // 16}x{high.H // 16}', '-framerate', '24', '-i', '-', '-an', '-c:v', 'ffv1',
                        '-fflags', '+bitexact', '-flags:v', '+bitexact', '-color_range', 'pc', '-pix_fmt', 'gray',
                        str(mask_path)], input=mask.tobytes(), check=True, timeout=15)
    raster = np.frombuffer(high.prior.masked.decoded_mask(mask_path), np.uint8).reshape(*mask.shape, 3)
    if not np.array_equal(raster, np.broadcast_to(mask[..., None], raster.shape)):
        raise ValueError('Native H3 mask did not survive its lossless transport')
    original = high.read(chosen)
    anchors = [out / 'first.png', out / 'last.png']
    for frame, path in zip((original[0], original[-1]), anchors, strict=True):
        Image.fromarray(frame).save(path, compress_level=5)
    return chosen, raw, latent, original, matte, protected, mask, mask_path, anchors


def run(out, source, target, worker, decoder, skip):
    out.mkdir(parents=True, exist_ok=True)
    proof = load(source / 'lineage.json')
    chosen, raw, latent, original, matte, protected, mask, mask_path, anchors = stage(out, source, target, proof)
    pids = state(worker)['pids']
    native_record = out / 'native.json'
    if not (native_record.is_file() and (out / 'edited.latent').is_file()):
        high.native(out, latent, mask_path, anchors, worker=worker, prompt=PROMPT, skip=skip, seed=778307403)
    sampled = load(native_record)
    if (sampled['status'] != 'ok' or sampled['latent_sha256'] != REF.digest(latent)
            or sampled['mask_sha256'] != REF.digest(mask_path) or sampled['worker'] != worker
            or sampled['skipped_sigmas'] != skip or sampled['prompt'] != PROMPT
            or sampled['guidance']['anchors_sha256'] != [REF.digest(path) for path in anchors]):
        raise ValueError('The local checkpoint is for another native H3 pass')
    checked(out / 'edited.latent', sampled['output_sha256']['latent'])
    checked(out / 'frozen-audio.latent', sampled['output_sha256']['audio_latent'])
    initial = high.prior.masked.read_tensor(latent)
    finish = high.prior.masked.read_tensor(out / 'edited.latent')
    outside = np.broadcast_to(mask[None, None] == 0, initial.shape)
    outside_error = float(np.abs(initial[outside] - finish[outside]).max())
    audio_error = float(np.abs(high.prior.masked.read_tensor(out / 'frozen-audio.latent')).max())
    if initial.shape != finish.shape or outside_error > 1e-5 or audio_error > 1e-5:
        raise ValueError('Original H3 moved a protected latent or the locked audio')
    decoded, decode = vae('decode', out / 'edited.latent', out / 'decoded', decoder, pids)
    delta = high.read(decoded).astype(np.float32) - high.read(raw)
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    adjusted = REF.stabilize_difference(delta, matte, flows)
    if state(worker)['pids'] != pids:
        raise RuntimeError('A resident H3 process changed during the fine pass')
    for weight in (.55, .85):
        lane = out / f'blend-{weight:.2f}'
        lane.mkdir(exist_ok=True)
        control = lane / 'control.mp4'
        control.write_bytes(chosen.read_bytes())
        result = high.prior.base.compose(original, np.float32(weight) * adjusted, matte)
        picture = lane / 'red.mp4'
        high.output(picture, result, 10)
        report = high.examine(lane, original, result, matte, protected,
                             control_title='Original VAE wide reflection', candidate_title='Original H3 local reflection finish')
        REF.dump(lane / 'lineage.json', {
            'route': 'original_h3_local_denoise_of_existing_edit', 'master_sha256': proof['master_sha256'],
            'source_lineage_sha256': REF.digest(source / 'lineage.json'),
            'native_job_sha256': REF.digest(out / 'native.json'), 'decode': decode,
            'h3_direct_used_as_input': False, 'new_text_to_video_calls': 0,
            'original_h3_local_denoising_steps': sampled['actual_main_model_steps'], 'lora_strength': .88,
            'prior_rank_three': proof['prior_rank_three'], 'outside_latent_max_error': outside_error,
            'locked_audio_latent_max_abs': audio_error, 'blend': weight, 'checks': report,
            'selected_picture_sha256': REF.digest(picture), 'resized_control_sha256': REF.digest(control),
            'resident_processes_unchanged': True,
        })
        print(f'{lane.name}: {report}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-finish')
    cli.add_argument('--source', type=Path, default=WORK / 'highres-reflection/gain-0.90')
    cli.add_argument('--target', type=Path, default=WORK / 'highres-reflection-source')
    cli.add_argument('--worker', type=int, choices=(2, 3), default=3)
    cli.add_argument('--vae-worker', type=int, choices=(2, 3, 4), default=4)
    cli.add_argument('--skip', type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.source.resolve(), args.target.resolve(), args.worker, args.vae_worker, args.skip)
