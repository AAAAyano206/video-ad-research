"""Write the calibrated physical reflection target back through stock H3 VAE."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import base

ref = base.ref


def run(source, out, worker):
    reference = source/'red-reference.mp4'
    calibration = source/'silver-validation.json'
    mask_file = source/'masks.npz'
    previous = base.validated_baseline()
    for path in (reference, calibration, mask_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    frames, old, old_decode, guard, supported, flows = base.state()
    with np.load(mask_file,allow_pickle=False) as pack:
        admitted = np.asarray(pack['paint'],dtype=np.float32)
    if admitted.shape != frames.shape[:-1] or not np.isfinite(admitted).all() or admitted.min()<0 or admitted.max()>1:
        raise ValueError('Expected valid time-coherent paint alpha')
    # Both pipelines obey the same common master and protected boundaries.
    matte = np.minimum(admitted, np.minimum(1.,1.65*supported))
    matte *= 1.-ref.smoothstep(guard,.08,.55)
    if np.count_nonzero(matte) == 0:
        raise ValueError('The calibrated paint region is empty')
    code, enc = ref.vae_job('encode',reference,out,worker)
    original_reference = ref.read_latent(base.BASELINE/'code.latent')
    locked = ref.read_latent(base.BASELINE/'edited.latent')
    change = ref.read_latent(code)-original_reference
    scope = np.clip(.47+2.*ref.latent_mask(matte),.47,1.26)
    editable = locked + scope*change
    patched, patch = ref.weight_guard(editable,locked,ref.latent_mask(guard),ref.projection(ref.PREVIOUS/'tight'))
    if patch['rank'] != 1 or patch['equivalence_abs_max'] > 1e-5:
        raise ArithmeticError('Isolated rank-one projection is unverified')
    edited = out/'edited.latent'
    ref.save_latent(edited,patched)
    raw, dec = ref.vae_job('decode',edited,out,worker)
    difference = ref.read_rgb(raw).astype(np.float32)-old_decode
    # Only the calibrated appearance change is stabilized, then composited
    # back on the exact earlier RGB state, preserving protected detail.
    change = ref.stabilize_difference(difference,matte,flows)
    picture = base.compose(old,change,np.minimum(1.,1.70*matte))
    result = out/'red.mp4'
    ref.encode(result,picture)
    ref.dump(out/'lineage.json',{'route':'calibrated_silver_differential_through_stock_H3_VAE',
          'master_sha256':ref.digest(base.MASTER),'baseline_red_sha256':previous['selected_picture_sha256'],
          'silver_calibration_receipt_sha256':ref.digest(calibration),'physical_mask_sha256':ref.digest(mask_file),
          'physical_reference_sha256':ref.digest(reference),'reference_encode':enc,'edited_decode':dec,
          'isolated_projection':patch,'out_of_matte_pixels_changed_before_encoding':0,
          'median_matte_area_px':float(np.median(np.count_nonzero(matte>.10,axis=(1,2)))),
          'new_H3_denoiser_calls':0,'new_text_to_video_calls':0,'selected_picture_sha256':ref.digest(result)})
    print(f'Physical red through VAE: {enc["seconds"]:.2f}s encode, {dec["seconds"]:.2f}s decode. {result}',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=base.OUT/'physical')
    cli.add_argument('--out',type=Path,default=base.OUT/'vae-physics')
    cli.add_argument('--worker',type=int,choices=(3,4),default=4)
    args = cli.parse_args()
    run(args.source.resolve(),args.out.resolve(),args.worker)
