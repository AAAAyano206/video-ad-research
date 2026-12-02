"""Vary only tracked door-paint strength over the fixed B latent and reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'paint-physics-ab'))
import base
from matte import door_scope

ref = base.ref
WORK = ROOT/'.runtime/paint-b-door'
B2 = ROOT/'.runtime/paint-b-refinement'
RECORD = HERE.parent/'paint-b-refinement/evidence/lineage.json'
DEFAULT_GAINS = (0., .50, .85, 1., 1.075, 1.15, 1.25, 1.50, 2.)


def folder(root, gain):
    return root/f'gain-{gain:.3f}'


def verify_previous():
    path = B2/'vae/lineage.json'
    if ref.digest(path) != ref.digest(RECORD):
        raise ValueError('The previous B runtime lineage differs from its checked in copy')
    record = json.loads(path.read_bytes())
    if record['master_sha256'] != ref.digest(base.MASTER):
        raise ValueError('The source master changed')
    expected = {
        'reference/red-reference.mp4': record['physical_reference_sha256'],
        'reference/silver-validation.json': record['silver_calibration_receipt_sha256'],
        'reference/masks.npz': record['physical_mask_sha256'],
        'vae/code.latent': record['reference_encode']['output_sha256'],
        'vae/edited.latent': record['edited_decode']['input_sha256'],
        'vae/hero.mp4': record['edited_decode']['output_sha256'],
        'vae/red.mp4': record['selected_picture_sha256'],
    }
    for relative, sha in expected.items():
        if ref.digest(B2/relative) != sha:
            raise ValueError(f'Previous B artifact changed: {relative}')
    return record


def shadow_support(frozen_rgb, door_gate):
    gray = frozen_rgb @ ref.LUMA
    weights = np.zeros_like(door_gate)
    for i, (luma, gate) in enumerate(zip(gray,door_gate,strict=True)):
        denominator = ref.gaussian(gate,2.)
        mean = np.divide(ref.gaussian(luma*gate,2.),denominator,out=luma.copy(),where=denominator>.04)
        low, high = np.quantile(mean[gate>.35],(.25,.65))
        weights[i] = gate*(1.-ref.smoothstep(mean,low,max(low+1.,high)))
    return ref.latent_mask(weights)


def run(gains, out, worker, bright_gain=None):
    out.mkdir(parents=True, exist_ok=True)
    if (len({folder(out, x) for x in gains}) != len(gains) or any(not 0. <= x <= 3. for x in gains)
            or (bright_gain is not None and not 0. <= bright_gain <= 3.)):
        raise ValueError('Gains must be unique to three decimals and in [0,3]')
    record = verify_previous()
    frames, old, old_decode, guard, supported, flows = base.state()
    mask_file = B2/'reference/masks.npz'
    with np.load(mask_file, allow_pickle=False) as pack:
        admitted = pack['paint'].astype(np.float32)
    paint = np.minimum(admitted, np.minimum(1., 1.65*supported))*(1.-ref.smoothstep(guard,.08,.55))
    drive = door_scope(paint, guard)
    if (drive.shape != paint.shape or not np.isfinite(drive).all() or drive.min()<0
            or drive.max()>1 or not np.all(np.any(drive>0,axis=(1,2)))):
        raise ValueError('Expected a nonempty door matte contained in [0,1] for all 144 frames')
    if np.any(drive[paint==0]):
        raise ValueError('The door matte exceeds original B paint support')
    door_gate = np.minimum(1.,2.0*drive)
    delivery_alpha = door_gate*np.minimum(1.,1.70*paint)
    latent_gate = ref.latent_mask(door_gate)
    np.savez_compressed(out/'door-scope.npz', door=drive, final=delivery_alpha, latent=latent_gate)
    b2_raw = ref.read_rgb(B2/'vae/hero.mp4').astype(np.float32)
    original_delta = ref.stabilize_difference(b2_raw-old_decode,paint,flows)
    frozen_rgb = base.compose(old,original_delta,np.minimum(1.,1.70*paint))
    frozen_file = out/'control.mp4'
    ref.encode(frozen_file,frozen_rgb)
    if ref.digest(frozen_file) != record['selected_picture_sha256']:
        raise ValueError('Previous B picture did not replay byte-for-byte')
    np.save(out/'control.npy', frozen_rgb, allow_pickle=False)
    frozen_latent = ref.read_latent(B2/'vae/edited.latent')
    original = ref.read_latent(base.BASELINE/'code.latent')
    reference = ref.read_latent(B2/'vae/code.latent')
    reference_delta = np.clip(.47+2.*ref.latent_mask(paint),.47,1.26)*(reference-original)
    scoped_delta = latent_gate*reference_delta
    dark_delta = None
    if bright_gain is not None:
        dark_delta = np.minimum(shadow_support(frozen_rgb,door_gate),latent_gate)*reference_delta
    locked = np.broadcast_to(latent_gate==0, frozen_latent.shape)
    proof_common = {'master_sha256':ref.digest(base.MASTER),'previous_b_lineage_sha256':ref.digest(RECORD),
        'fixed_reference_sha256':record['physical_reference_sha256'], 'fixed_reference_code_sha256':record['reference_encode']['output_sha256'],
        'fixed_projection':record['isolated_projection'], 'frozen_b_latent_sha256':record['edited_decode']['input_sha256'],
        'frozen_b_decode_sha256':record['edited_decode']['output_sha256'], 'frozen_b_pre_encoding_sha256':ref.digest(frozen_file),
        'door_matte_sha256':ref.digest(out/'door-scope.npz'), 'frames':len(frames),
        'new_h3_full_video_generation_calls':0,'new_h3_denoiser_calls':0,'new_h3_reference_encodes':0,
        'latent_coordinates_allowed':int(np.count_nonzero(latent_gate)), 'latent_coordinates_total':int(latent_gate.size),
        'door_pixels_frame_134':int(np.count_nonzero(delivery_alpha[134])),
        'median_editable_door_pixels':float(np.median(np.count_nonzero(delivery_alpha>0,axis=(1,2))))}
    if bright_gain is not None:
        proof_common['bright_door_gain'] = bright_gain
        proof_common['gain_pattern'] = 'lower and middle door luminance from the previous composed B, blended toward the fixed glint gain'
    for gain in gains:
        case = folder(out, gain)
        case.mkdir(exist_ok=True)
        if gain == 1.:
            result = frozen_rgb
            receipt = None
            input_sha = record['edited_decode']['input_sha256']
        else:
            # Keep the already applied B rank-one correction exactly fixed.
            # Only the door contribution of the original encoded direction moves.
            if bright_gain is None:
                adjustment = np.float32(gain-1.)*scoped_delta
            else:
                adjustment = np.float32(bright_gain-1.)*scoped_delta + np.float32(gain-bright_gain)*dark_delta
            edited = frozen_latent + adjustment
            if not np.array_equal(edited[locked], frozen_latent[locked]):
                raise ValueError('Latent changes leaked beyond the door gate')
            path = case/'edited.latent'
            ref.save_latent(path, edited)
            raw, receipt = ref.vae_job('decode', path, case, worker)
            delta = ref.read_rgb(raw).astype(np.float32)-b2_raw
            stabilized = ref.stabilize_difference(delta,paint,flows)
            result = base.compose(frozen_rgb,stabilized,delivery_alpha)
            input_sha = ref.digest(path)
        outside = int(np.count_nonzero(np.any(result!=frozen_rgb,axis=-1)&(delivery_alpha==0)))
        if outside:
            raise ValueError('Decoder edit leaked beyond the door at picture composition')
        np.save(case/'picture.npy',result,allow_pickle=False)
        target = case/'red.mp4'
        ref.encode(target,result)
        ref.dump(case/'lineage.json', proof_common|{
            'route':'fixed_b2_door_gain_residual_through_stock_h3_vae', 'door_gain':gain,
            'decode':receipt, 'video_latent_sha256':input_sha, 'outside_gate_rgb_changed_pixels_before_encoding':outside,
            'focus_changed_rgb_pixels':int(np.count_nonzero(np.any(result[134]!=frozen_rgb[134],axis=-1))),
            'selected_picture_sha256':ref.digest(target)})
        if gain == 1. and ref.digest(target)!=record['selected_picture_sha256']:
            raise ValueError('1.0× control could not replay previous B exactly')
        print(f'Door gain {gain:.3f}×, decode {receipt["seconds"] if receipt else "cached control"}, {target}',flush=True)
    ref.dump(out/'sweep.json', proof_common|{'tested_gains':list(gains)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK/'sweep')
    cli.add_argument('--worker', type=int, choices=(3,4), default=4)
    cli.add_argument('--gains', nargs='+', type=float, default=DEFAULT_GAINS)
    cli.add_argument('--bright-gain', type=float, help='Keep this gain on glints while testing different dark-paint gains')
    args=cli.parse_args()
    run(args.gains,args.out.resolve(),args.worker,args.bright_gain)
