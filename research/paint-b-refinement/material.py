"""Build paint-layer references for the frozen silver H3 shot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/paint-physics-ab'))
import physical as prior

ref = prior.ref
WORK = ROOT/'.runtime/paint-b-refinement'
OLD = ROOT/'.runtime/paint-physics-ab/physical'
TRACK = ROOT/'research/fresh100/structure-evidence/master-structure.json'
PIGMENT = np.array([.94, .064, .033], np.float32)


def average(signal, support, radius):
    denominator = ref.gaussian(support, radius)
    return np.divide(ref.gaussian(signal*support, radius), denominator,
                     out=signal.copy(), where=denominator>.025)


def rgb_target(source, alpha, maps, model_fraction, model_color, silver_model):
    luma = source@ref.LUMA
    hood, shoulder, door = maps
    fine = average(luma, alpha, 1.45)
    wide = average(luma, alpha, 6.5)
    ridge = np.maximum(fine-wide-.008, 0.)
    edge = np.maximum(luma-fine-.004, 0.)
    # Positive local contrast follows the reflections already recorded on
    # the master. The fitted silver field only supplies a soft confidence.
    model_support = ref.smoothstep(silver_model, .18, .65)
    sky_band = (ref.smoothstep(luma, .26, .65)*ref.smoothstep(luma-wide+.04, .005, .07)
                *(.62+.38*model_support))
    specular = (.03+.17*hood+.08*shoulder+.07*door)*sky_band*luma
    specular += (1.00+.23*shoulder+.20*door)*ridge + (1.08+.25*shoulder)*edge
    specular *= .87+.30*np.clip(model_fraction/.35, 0., 1.)
    specular = np.minimum(specular, .48*luma)
    # Shadow depth and moderate highlights stay in the red base layer.
    diffuse = np.maximum(luma-specular, 0.)
    diffuse *= .86 + .23*ref.smoothstep(wide, .09, .45)
    # Color only the narrow highlights that agree with the source's local
    # contrast. Largely neutral clearcoat prevents a sheet of blue over red.
    tint_gate = ref.smoothstep(specular/(luma+.012), .13, .36)
    source_tint = np.clip(source/np.maximum(luma,.033)[...,None], .55, 1.70)
    tint = 1. + tint_gate[...,None]*(.29*(source_tint-1.)+.16*(model_color-1.))
    painted = diffuse[...,None]*PIGMENT + specular[...,None]*tint
    return np.clip(painted, 0., 1.), specular, tint_gate


def build(out, geometry=None):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    calibration_file = OLD/'silver-validation.json'
    calibration = json.loads(calibration_file.read_bytes())
    calibration_sha = ref.digest(calibration_file)
    master = prior.previous.MASTER
    master_sha = ref.digest(master)
    track_record = json.loads(TRACK.read_bytes())
    if master_sha != calibration['master_sha256'] or master_sha != track_record['h3_master_sha256']:
        raise ValueError('The recorded silver master has changed')
    frames, _, hood, shoulder, door, car, _, _, _ = prior.previous.source_state()
    track = [r['track_box'] for r in track_record['frame_observations']]
    with np.load(OLD/'masks.npz', allow_pickle=False) as pack:
        mask = pack['paint'].astype(np.float32)
    silver_correction = None
    geometry_sha = None
    if geometry:
        geometry_sha = ref.digest(geometry)
        evidence = json.loads(geometry.with_name('geometry.json').read_bytes())
        if (evidence['fields_sha256'] != geometry_sha or evidence['master_sha256'] != master_sha
                or evidence['prior_silver_calibration_sha256'] != calibration_sha
                or evidence['held_out_frames'] != list(prior.HOLDOUT)
                or evidence['excluded_neighbor_radius'] != 5
                or evidence['trained_frames'] != calibration['trained_frames']
                or any(abs(f-h) <= 5 for f in evidence['trained_frames'] for h in prior.HOLDOUT)):
            raise ValueError('The silver fit does not match this master or its holdout')
        with np.load(geometry, allow_pickle=False) as pack:
            silver_correction = pack['silver_luma_calibrated'].astype(np.float32)
        if silver_correction.shape != mask.shape or not np.isfinite(silver_correction).all():
            raise ValueError('Calibrated silver shape or values differ from the reference')
    old = prior.previous.reference_rgb(prior.BASE_RED, frames.shape)
    if ref.digest(prior.BASE_RED) != calibration['existing_red_reference_sha256']:
        raise ValueError('The frozen red reference has changed')
    fitted = calibration['fit_methods']['curved']
    colors = np.asarray(calibration['calibrated_illumination_linear_rgb_basis'], dtype=np.float32)
    params = np.asarray(fitted['parameters'])
    weights = np.asarray(fitted['coefficients'])
    result = old.copy()
    fractions = []
    for i, pixels in enumerate(frames):
        alpha = mask[i]
        roi = alpha > .0
        coordinates = prior.coordinate_field(track[i], i, alpha.shape, car[i])[roi]
        basis = prior.fields(coordinates, params)*weights
        model = basis@colors
        env = basis[:,3:]@colors[3:]
        env_luma = env@ref.LUMA
        observed = ref.to_linear(pixels.astype(np.float32)/255.)
        model_luma = model@ref.LUMA
        silver = observed@ref.LUMA
        silver[roi] = model_luma if silver_correction is None else silver_correction[i,roi]
        model_fraction = np.zeros_like(alpha)
        model_fraction[roi] = env_luma/np.maximum(model_luma, .03)
        model_color = np.ones_like(observed)
        model_color[roi] = np.clip(env/np.maximum(env_luma,.02)[:,None], .55, 1.70)
        painted, specular, tint = rgb_target(observed, alpha, (hood[i], shoulder[i], door[i]),
                                             model_fraction, model_color, silver)
        amount = np.clip(alpha*.96, 0., 1.)[...,None]
        former = ref.to_linear(old[i].astype(np.float32)/255.)
        rgb = ref.to_rgb(former*(1.-amount)+painted*amount)
        result[i,roi] = np.rint(rgb[roi]*255).astype(np.uint8)
        fractions.append([float(np.mean(specular[alpha>.53])), float(np.mean(tint[alpha>.53]>.50))])
    if np.any(result[mask==0] != old[mask==0]):
        raise ArithmeticError('The material reference changed outside the paint support')
    padded = out/'red-reference.mp4'
    if padded.exists():
        padded.unlink()
    ref.write_reference(padded, result)
    ref.encode(out/'reference-144.mp4', result)
    masks = out/'masks.npz'
    masks.write_bytes((OLD/'masks.npz').read_bytes())
    ref.dump(out/'silver-validation.json', {
        'method':'source_observed_clearcoat_and_red_pigment', 'master_sha256':master_sha,
        'prior_calibration_sha256':calibration_sha,
        'old_red_reference_sha256':ref.digest(prior.BASE_RED), 'paint_mask_sha256':ref.digest(masks),
        'silver_correction_fields_sha256':geometry_sha, 'linear_red_pigment':PIGMENT.tolist(),
        'reference_padded_sha256':ref.digest(padded), 'reference_144_sha256':ref.digest(out/'reference-144.mp4'),
        'outside_matte_pixels_changed':0, 'median_mean_clearcoat_linear':float(np.median(np.asarray(fractions)[:,0])),
        'median_share_of_paint_with_strong_reflection_tint':float(np.median(np.asarray(fractions)[:,1])),
        'local_seconds':round(time.perf_counter()-start, 3), 'h3_direct_used_as_input':False,
    })
    print(f'Built 144-frame reference with separate red pigment and bounded clearcoat: {out}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK/'reference')
    cli.add_argument('--geometry', type=Path, help='Optional holdout-tested silver geometry fields')
    args = cli.parse_args()
    build(args.out.resolve(), args.geometry)
