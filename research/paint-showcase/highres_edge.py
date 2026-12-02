"""Compare soft clearcoat edges using only the measured H3 decode residuals."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import guided_highres as high
from highres_merge import checked, load

WORK, REF = high.WORK.parent, high.ref


def vertical_blur(rgb, sigma):
    vertical = cv2.getGaussianKernel(1 + 2 * int(np.ceil(3 * sigma)), sigma, cv2.CV_32F)
    column = np.ones((1, 1), np.float32)
    return np.stack([cv2.sepFilter2D(frame, -1, column, vertical) for frame in rgb])


def run(out, source, target, shadow):
    out.mkdir(parents=True, exist_ok=True)
    native = load(high.WORK / 'lineage.json')
    before = load(source / 'lineage.json')
    recipe = load(target / 'receipt.json')
    shadow_recipe = load(shadow / 'lineage.json')
    if (before['prior_native_lineage_sha256'] != REF.digest(high.WORK / 'lineage.json')
            or before['reference_recipe_sha256'] != REF.digest(target / 'receipt.json')
            or shadow_recipe['prior_native_lineage_sha256'] != before['prior_native_lineage_sha256']):
        raise ValueError('The two real H3 material contributions do not share the same starting shot')
    wide_pixels = checked(source / 'red.mp4', before['selected_picture_sha256'])
    raw = checked(high.WORK / 'paired-decode/hero.mp4', native['native_original_decode']['output_sha256'])
    initial = checked(high.WORK / 'initial/hero.mp4', native['native_control_decode']['output_sha256'])
    wide = checked(source / 'decoded/hero.mp4', before['decode']['output_sha256'])
    shade = checked(shadow / 'decoded/hero.mp4', shadow_recipe['decode']['output_sha256'])

    replay = out / 'replay'
    replay.mkdir(exist_ok=True)
    _, canvas, paint, protected, _, _, _ = high.setup(replay, high.COATED)
    flows = high.ResizedFlow(REF.flow_maps(REF.read_rgb(high.prior.base.MASTER)))
    raw_rgb = high.read(raw).astype(np.float32)
    restoration = REF.stabilize_difference(raw_rgb - high.read(initial), paint, flows)
    baseline = high.prior.base.compose(canvas, restoration, paint)
    replayed = out / 'native-control.mp4'
    high.output(replayed, baseline, 10)
    checked(replayed, native['selected_picture_sha256'])

    with np.load(checked(target / 'masks.npz', recipe['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        tracked = fields['reflection'].astype(np.float32)
    geometry = REF.smoothstep(paint, .12, .67)
    geometry[protected] = 0
    original_support = REF.smoothstep(tracked, .025, .22) * geometry
    reflection = REF.stabilize_difference(high.read(wide).astype(np.float32) - raw_rgb, original_support, flows)
    weighted = reflection * original_support[..., None]

    shadow_source = WORK / 'highres-shadow-source'
    shadow_input = checked(shadow_source / 'receipt.json', shadow_recipe['reference_recipe_sha256'])
    with np.load(checked(shadow_source / 'masks.npz', load(shadow_input)['pre_encode_mask_sha256']), allow_pickle=False) as fields:
        shade_matte = fields['shadow'].astype(np.float32)
    shade_matte[protected] = 0
    shade_residual = REF.stabilize_difference(high.read(shade).astype(np.float32) - raw_rgb, shade_matte, flows)
    # Only apply signed, darker decoded changes underneath the specular lobe.
    shade_residual *= ((shade_residual @ REF.LUMA) < 0)[..., None]
    for name, sigma, amount, shadow_amount in (('gentle', 2.1, .88, .64), ('diffuse', 3.4, .85, .84)):
        lane = out / name
        lane.mkdir(exist_ok=True)
        softened = .60 * vertical_blur(weighted, sigma) + .40 * weighted
        softened *= geometry[..., None]
        midtone = (1. - REF.smoothstep(tracked, .18, .52)) * shade_matte
        combined = amount * softened + shadow_amount * shade_residual * midtone[..., None]
        active = np.any(combined != 0, axis=-1) & (geometry > 0)
        result = high.prior.base.compose(baseline, combined, active)
        if np.any(result[protected] != baseline[protected]):
            raise ValueError('Protected facets moved during residual softening')
        picture = lane / 'red.mp4'
        control = lane / 'control.mp4'
        high.output(picture, result, 10)
        control.write_bytes(wide_pixels.read_bytes())
        high.draw_review(lane, high.read(control).astype(np.float32), high.read(picture).astype(np.float32),
                         'H3 latent plus rank-three wide edit', 'Same decoded edit with softer clearcoat')
        REF.dump(lane / 'lineage.json', {
            'route': 'soften_tracked_h3_decoded_clearcoat_residual', 'master_sha256': native['master_sha256'],
            'reflection_lineage_sha256': REF.digest(source / 'lineage.json'),
            'shadow_lineage_sha256': REF.digest(shadow / 'lineage.json'),
            'reference_recipe_sha256': REF.digest(target / 'receipt.json'),
            'rank_three_reflection_intervention': before['added_reflection_weight_intervention'],
            'sigma_vertical_pixels': sigma, 'reflection_gain': amount, 'shadow_gain': shadow_amount,
            'uncovered_base_pixels_changed_before_codec': int(np.count_nonzero(np.any(result[~active] != baseline[~active], axis=-1))),
            'rear_panel_changed_before_codec': 0, 'h3_direct_used_as_input': False,
            'new_text_to_video_calls': 0, 'new_main_model_steps': 0, 'new_vae_decodes': 0,
            'selected_picture_sha256': REF.digest(picture), 'resized_control_sha256': REF.digest(control),
        })


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK / 'highres-edge')
    cli.add_argument('--source', type=Path, default=WORK / 'highres-reflection/gain-0.90-rank3')
    cli.add_argument('--target', type=Path, default=WORK / 'highres-reflection-source')
    cli.add_argument('--shadow', type=Path, default=WORK / 'highres-shadow')
    args = cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(), args.source.resolve(), args.target.resolve(), args.shadow.resolve())
