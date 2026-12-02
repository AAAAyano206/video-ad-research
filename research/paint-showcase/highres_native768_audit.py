"""Compare the two local model outputs after the same delivery-picture encoding."""
from __future__ import annotations

import json

import cv2
import numpy as np

import highres_native768 as study


def disturbance(picture, scope, flow):
    luma = picture.astype(np.float32) @ study.REF.LUMA
    medians = []
    for index in range(1, study.N):
        x, y, valid = flow[index, index - 1]
        previous = cv2.remap(scope[index - 1].astype(np.uint8), x, y, cv2.INTER_NEAREST) > 0
        jointly_visible = previous & scope[index] & valid
        if np.count_nonzero(jointly_visible) > 20:
            reprojected = cv2.remap(luma[index - 1], x, y, cv2.INTER_LINEAR)
            medians.append(float(np.median(np.abs(luma[index] - reprojected)[jointly_visible])))
    return {'frame_pairs': len(medians), 'registered_abs_luma_frame_median_p95': float(np.percentile(medians, 95))}


def reproject_low(out, fields, same_base, alpha, archived):
    high, ref = study.high, study.REF
    old_raw = study.LOW / 'decoded/hero.mp4'
    neutral = study.LOW.parent / 'neutral-decode/hero.mp4'
    if (ref.digest(old_raw) != archived['edited_decode']['output_sha256']
            or ref.digest(neutral) != archived['neutral_matched_decode']['output_sha256']):
        raise ValueError('The paired original 576 VAE decode records are no longer exact')
    source = high.read(study.SOURCE / 'red.mp4')
    before_alpha, _ = study.scope_576(fields)
    flow = high.ResizedFlow(ref.flow_maps(ref.read_rgb(high.prior.base.MASTER)))
    measured = ref.stabilize_difference(high.read(old_raw).astype(np.float32) - high.read(neutral), before_alpha, flow)
    old_picture = high.prior.base.compose(source, measured, before_alpha)
    reconstructed = out / 'original-576-reconstructed.mp4'
    high.output(reconstructed, old_picture, 10)
    if ref.digest(reconstructed) != archived['selected_picture_sha256']:
        raise ArithmeticError('Could not reproduce the archived 576 final picture byte for byte')
    physical_offset = old_picture.astype(np.float32) - source
    resized = np.stack([cv2.resize(picture, (study.W, study.H), interpolation=cv2.INTER_LANCZOS4)
                        for picture in physical_offset])
    projected = high.prior.base.compose(same_base, resized, (alpha > 0.).astype(np.float32))
    control = out / 'isolated-576-residual-crf10.mp4'
    study.emit(control, projected)
    return control, ref.digest(reconstructed)


def main():
    cv2.setNumThreads(2)
    root, ref = study.OUT, study.REF
    out = root / 'matched-codec'
    out.mkdir(exist_ok=True)
    receipt = json.loads((root / 'lineage.json').read_bytes())
    native, resized = root / 'red.mp4', root / 'upscaled-576.mp4'
    if ref.digest(native) != receipt['candidate_sha256'] or ref.digest(resized) != receipt['paired_upscaled_576_sha256']:
        raise ValueError('Candidate pair does not match its model receipt')
    _, _, archived, fields = study.checked_inputs()
    alpha, _, _ = study.masks(fields)
    same = out / 'upscaled-576-crf10.mp4'
    study.emit(same, study.rgb(resized))
    before, after = study.rgb(same), study.rgb(native)
    source = study.rgb(root / 'geometry-control.mp4')
    target = (study.rgb(root / 'reference-normal.mp4').astype(np.float32) - study.rgb(root / 'reference-neutral.mp4')) @ ref.LUMA
    metrics = study.review(out, source, before, after, target, alpha)
    flow = study.ScaledMotion()
    temporal = {key: disturbance(picture, alpha > .25, flow)
                for key, picture in (('upscaled_576', before), ('native_768', after))}
    result = {'matched_picture_codec': 'libx264 fast, CRF 10, yuv420p, 24fps',
              'paired_resized_proof_sha256': ref.digest(same), 'native_proof_sha256': ref.digest(native),
              'source_decode_lineage_sha256': ref.digest(root / 'lineage.json'),
              'target_luma_comparison': metrics, 'registered_temporal_luma': temporal,
              'motion_metric': 'P95 over adjacent tracked regions of the median absolute luma difference per pair'}
    ref.dump(out / 'audit.json', result)
    print(json.dumps({'all_144': metrics['all_144'], 'f134': metrics['134'], 'temporal': temporal}, indent=2), flush=True)
    equivalent = root / 'single-final-encode'
    equivalent.mkdir(exist_ok=True)
    single, rebuilt_sha = reproject_low(equivalent, fields, source, alpha, archived)
    new_before = study.rgb(single)
    single_check = study.review(equivalent, source, new_before, after, target, alpha)
    single_temporal = {'upscaled_576_residual': disturbance(new_before, alpha > .25, flow),
                       'native_768': temporal['native_768']}
    single_result = {'method': 'both same 768 original RGB base; only the validated 576 VAE residual is enlarged',
                     'matched_picture_codec': result['matched_picture_codec'],
                     'archived_576_reconstruction_sha256': rebuilt_sha, 'archived_576_reconstruction_byte_exact': True,
                     'resampled_576_residual_candidate_sha256': ref.digest(single), 'native_768_candidate_sha256': ref.digest(native),
                     'source_decode_lineage_sha256': result['source_decode_lineage_sha256'],
                     'target_luma_comparison': single_check, 'registered_temporal_luma': single_temporal}
    ref.dump(equivalent / 'audit.json', single_result)
    print(json.dumps({'single_encode_all_144': single_check['all_144'], 'single_encode_f134': single_check['134'],
                      'single_encode_temporal': single_temporal}, indent=2), flush=True)


if __name__ == '__main__':
    main()
