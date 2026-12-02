"""Check actual HDRI brightness transport for the two verified Hypit exports."""
from __future__ import annotations

import json

import numpy as np

import highres_hdri_ref2va as study


def main():
    high, ref = study.high, study.REF
    folder, base = study.OUT, study.BASE
    condition = json.loads((study.TARGET / 'receipt.json').read_bytes())
    existing = json.loads((base / 'lineage.json').read_bytes())
    inputs = {study.TARGET / (name + '.mp4'): digest for name, digest in condition['reference_sha256s'].items()}
    inputs[base / 'control.mp4'] = existing['resized_control_sha256']
    inputs[study.TARGET / 'masks.npz'] = condition['pre_encode_mask_sha256']
    if any(ref.digest(path) != digest for path, digest in inputs.items()):
        raise ValueError('HDRI audit input does not match its clip/mask receipt')
    video = folder / 'hypit-ab' / 'delivery'
    receipt = json.loads((video / 'delivery.json').read_bytes())
    if receipt['status'] != 'complete' or len(receipt['variants']) != 2:
        raise ValueError('HDRI audit requires both actual Hypit variant exports')
    clips = [video / row['file'] for row in receipt['variants']]
    if any(ref.digest(p) != row['file_sha256'] for p, row in zip(clips, receipt['variants'], strict=True)):
        raise ValueError('HDRI audit requires the verified exact video delivery')
    with np.load(study.TARGET / 'masks.npz', allow_pickle=False) as mask:
        scope = mask['normal'].astype(np.float32) > .18
    desired = (high.read(study.TARGET / 'normal.mp4').astype(np.float32) - high.read(study.TARGET / 'neutral.mp4')) @ ref.LUMA
    frozen = high.read(base / 'control.mp4').astype(np.float32) @ ref.LUMA
    results = [(high.read(clip).astype(np.float32) @ ref.LUMA) - frozen for clip in clips]
    metrics = {}
    for name, frames in [('all_144', slice(None)), *((str(i), i) for i in (64, 104, 113, 134, 143))]:
        where = scope[frames]
        target = desired[frames][where]
        values = [x[frames][where] for x in results]
        before, after = [float(np.mean((v - target) ** 2)) for v in values]
        added = values[1] - values[0]
        error = target - values[0]
        energy = float(added @ added)
        blend = float(np.clip((added @ error) / max(energy, 1e-9), 0., 1.))
        metrics[name] = {'samples': int(len(target)), 'hdr_only_mse': before, 'hdr_and_ref2va_mse': after,
                         'ref2va_mean_abs_y_change_vs_hdr_only': float(np.abs(added).mean()),
                         'diagnostic_best_positive_luma_mix_fraction': blend,
                         'diagnostic_best_positive_luma_mix_mse': float(np.mean((error - blend * added) ** 2))}
    ref.dump(folder / 'hdri-audit.json', {
        'metric': 'difference from the frozen matching 576 geometry to HDRI brightness delta at registered paint pixels',
        'clip_sha256s': [ref.digest(path) for path in clips], 'target_matte_threshold': .18,
        'delivery_receipt_sha256': ref.digest(video / 'delivery.json'), 'actual_delivery_paints': metrics})
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
