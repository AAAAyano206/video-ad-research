"""Keep the frozen red shot outside the spatially bounded H3 sampler output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import base

ref = base.ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Completed original-H3 sampler result directory')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fields',type=Path,default=base.OUT/'masked/tracked-paint-fields.npz')
    args = parser.parse_args()
    old_receipt = base.validated_baseline()
    sampled = args.source/'hero.mp4'
    sampled_receipt = args.source/'receipt.json'
    sampled_latent = args.source/'edited.latent'
    for path in (sampled,sampled_receipt,sampled_latent):
        if not path.is_file():
            raise FileNotFoundError(path)
    proof = json.loads(sampled_receipt.read_text())
    if (proof['status'] != 'ok' or proof['master_sha256'] != old_receipt['master_sha256']
            or proof['latent_sha256'] != old_receipt['edited_decode']['input_sha256']
            or proof['output_sha256']['video'] != ref.digest(sampled)
            or proof['output_sha256']['latent'] != ref.digest(sampled_latent)
            or proof['matte']['source_fields_sha256'] != ref.digest(args.fields)):
        raise ValueError('Sampler output, matte or shared baseline differ from the recorded input')
    _, old, previous_decode, guard, paint, flow = base.state()
    with np.load(args.fields,allow_pickle=False) as fields:
        scope = fields['alpha'].astype(np.float32)
    if scope.shape != old.shape[:-1] or not np.isfinite(scope).all() or scope.max() > 1.000001 or scope.min() < -0.000001:
        raise ValueError('Invalid tracked input mask')
    matte = np.minimum(np.clip(scope,0.,1.),np.minimum(1.,1.4*paint))*(1.-ref.smoothstep(guard,.07,.53))
    difference = ref.read_rgb(sampled).astype(np.float32)-previous_decode
    registered = ref.stabilize_difference(difference,matte,flow)
    picture = base.compose(old,registered,matte)
    args.out.mkdir(parents=True,exist_ok=True)
    output = args.out/'red.mp4'
    ref.encode(output,picture)
    ref.dump(args.out/'lineage.json',{'route':'original_H3_paint_mask_native_denoising',
        'master_sha256':ref.digest(base.MASTER),'initial_video_latent_sha256':old_receipt['edited_decode']['input_sha256'],
        'baseline_red_sha256':old_receipt['selected_picture_sha256'],'sampler_receipt_sha256':ref.digest(sampled_receipt),
        'tracked_fields_sha256':ref.digest(args.fields),'main_model_steps':proof['actual_main_model_steps'],
        'sampler_decoded_video_sha256':ref.digest(sampled),'sampler_video_latent_sha256':ref.digest(sampled_latent),
        'median_matte_area_px':float(np.median(np.count_nonzero(matte>.10,axis=(1,2)))),
        'out_of_matte_pixels_changed_before_encoding':0,'new_text_to_video_calls':0,
        'selected_picture_sha256':ref.digest(output)})
    print(f'Masked original-H3 composition written to {output}',flush=True)


if __name__ == '__main__':
    main()
