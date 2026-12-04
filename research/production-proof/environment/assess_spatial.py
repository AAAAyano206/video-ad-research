"""Measure decoded motion, occlusion, optics and preservation of complete Hypit output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spatial_pass import (MOTHER, W, H, N, POSE_REF, FONT, LUMA, X, Y, ff, read_frames,
                          comparison, sha, write_json)
from native_and_delivery import LABELS, load


def grayscale(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)


def facade_positions(clip, expected):
    ref=grayscale(clip[POSE_REF]).astype(np.float32)
    gx,gy=np.rint(expected[POSE_REF,:2]).astype(int)
    rx,ry=17,14
    template=ref[gy-ry:gy+ry+1,gx-rx:gx+rx+1]
    observed=[]
    for i,image in enumerate(clip):
        sample=grayscale(image).astype(np.float32)
        x,y=np.rint(expected[i,:2]).astype(int)
        left,top=max(0,x-rx-19),max(0,y-ry-10)
        right,bottom=min(W,x+rx+20),min(H,y+ry+11)
        response=cv2.matchTemplate(sample[top:bottom,left:right],template,cv2.TM_CCOEFF_NORMED)
        _,confidence,_,corner=cv2.minMaxLoc(response)
        observed.append([corner[0]+left+rx,corner[1]+top+ry,confidence])
    return np.asarray(observed)


def pole_positions(reference_without, clip, marks, branch):
    observed=[]
    for i,(positive,control) in enumerate(zip(clip,reference_without,strict=True)):
        # The matched control has exactly the same projected architecture and
        # shading. Absolute differences isolate the rendered lamp head even
        # when brighter than the dark glass directly behind it.
        focus_x=marks[i,2 if branch=='layered' else 4]
        focus_y=marks[i,3]
        x,y=np.rint((focus_x,focus_y)).astype(int)
        # Use a wider-than-object search. Estimate position purely from decoded
        # pixel measurements, not from the planned position reported in the guide.
        x1,x2=max(0,x-25),min(W,x+26)
        y1,y2=max(0,y-6),min(H,y+8)
        a=grayscale(positive[y1:y2,x1:x2]).astype(np.float32)
        b=grayscale(control[y1:y2,x1:x2]).astype(np.float32)
        mass=np.clip(np.abs(b-a)-4.,0,50.)
        weight=float(mass.sum())
        if weight<50 or np.count_nonzero(mass>0)<7:
            observed.append([np.nan,np.nan,weight])
            continue
        local_y,local_x=np.indices(mass.shape)
        observed.append([(mass*local_x).sum()/weight+x1,(mass*local_y).sum()/weight+y1,weight])
    return np.asarray(observed)


def displacement(track):
    first=np.nanmedian(track[6:24,0])
    last=np.nanmedian(track[114:136,0])
    if not np.isfinite([first,last]).all():
        raise ValueError('Measured landmarks are unavailable at clip endpoints')
    return float(last-first)


def median_error(track, reference, core):
    return float(np.sqrt(np.mean(np.square((track[core]-reference[core])
                     -np.median(track[core]-reference[core])))))


def per_frame_clipped_mean(a,b,m):
    active=[]
    for a0,b0,matte in zip(a,b,m,strict=True):
        if matte.any():
            active.append(float(np.abs(a0[matte].astype(np.float32)-b0[matte]).mean()))
    return np.asarray(active)


def notes_from_track(far,far_negative,near,near_negative):
    good=far[:,2]>=.60
    no_neg=far_negative[:,2]>=.60
    return {'facade':far[:,0].tolist(),'flat_facade':far_negative[:,0].tolist(),
            'facade_confidence':far[:,2].tolist(),'flat_facade_confidence':far_negative[:,2].tolist(),
            'near_post':[float(z) if np.isfinite(z) else None for z in near[:,0]],
            'same_depth_post':[float(z) if np.isfinite(z) else None for z in near_negative[:,0]],
            'valid_facade_frames':int(good.sum()),'valid_same_depth_facade_frames':int(no_neg.sum()),
            'valid_near_frames':int(np.isfinite(near[:,0]).sum()),
            'valid_same_depth_near_frames':int(np.isfinite(near_negative[:,0]).sum())}


def analyze(work, preview):
    run=work/('preview-run' if preview else 'actual-run')
    render=load(run/'render.json')
    meta=load(work/'guide.json')
    marks=np.asarray(meta['per_frame_landmarks'])
    images={name:read_frames(run/f'{name}.mp4') for name in LABELS if (run/f'{name}.mp4').is_file()}
    if preview:
        images['no-native']=images['layered']
    A,B=images['layered'],images['flat-depth']
    D,E,C=images['no-pole'],images['same-stage-mother'],images['no-reflection']
    far=facade_positions(A,marks)
    far_neg=facade_positions(B,marks)
    near=pole_positions(D,A,marks,'layered')
    near_neg=pole_positions(D,B,marks,'flat-depth')
    track=notes_from_track(far,far_neg,near,near_neg)
    far_dx,far_negative_dx,near_dx,near_negative_dx=[displacement(a) for a in (far,far_neg,near,near_neg)]
    crop=(-far_dx,-near_dx,-far_negative_dx,-near_negative_dx)
    post_good=np.isfinite(near[:,0])
    stable_facade=far[:,2]>=.60
    post_err=median_error(near[:,0],marks[:,2],post_good)
    architectural_err=median_error(far[:,0],marks[:,0],stable_facade)
    with np.load(work/'matte.npz',allow_pickle=False) as masks:
        alpha=masks['lamp_alpha'].astype(np.float32)
        protected,car,optic=masks['protected'],masks['car'],masks['optics']
        guard_glass=masks['glass']>.24
        guard_paint=masks['paint']>.22
    overlap=car & (alpha>.32)
    clear=(alpha>.32) & ~car
    road=protected & ~car & (Y[None]>190)
    car_body=protected&car
    geometry=~protected&~car&(Y[None]>=40)&(Y[None]<135)
    before_visible=np.count_nonzero(np.any(overlap,axis=(1,2)))
    exact_overlap=per_frame_clipped_mean(C,E,overlap)
    exact_pavement=per_frame_clipped_mean(A,E,road)
    exact_vehicle=per_frame_clipped_mean(A,E,car_body)
    held_lamp=per_frame_clipped_mean(A,D,clear&~protected)
    optics_error=per_frame_clipped_mean(A,C,optic)
    glass_error=per_frame_clipped_mean(A,C,guard_glass & optic)
    paint_error=per_frame_clipped_mean(A,C,guard_paint & optic)
    native_error=per_frame_clipped_mean(A,images['no-native'],geometry)
    corr=[]
    for a,b,m in zip(A,images['no-native'],geometry,strict=True):
        aa,bb=(grayscale(z).astype(np.float32) for z in (a,b))
        ax=aa-cv2.GaussianBlur(aa,(0,0),1.5)
        bx=bb-cv2.GaussianBlur(bb,(0,0),1.5)
        corr.append(float(np.corrcoef(ax[m],bx[m])[0,1]))
    fields={
        'actual_far_facade_displacement_px':far_dx,
        'actual_near_post_displacement_px':near_dx,
        'actual_same_depth_facade_displacement_px':far_negative_dx,
        'actual_same_depth_post_displacement_px':near_negative_dx,
        'near_minus_facade_displacement_px':float(crop[1]-crop[0]),
        'same_depth_post_minus_facade_displacement_px':float(crop[3]-crop[2]),
        'actual_near_landmark_tracking_drift_rmse_px':post_err,
        'actual_far_landmark_tracking_drift_rmse_px':architectural_err,
        'archived_track_known_foreground_overlap_frames':int(before_visible),
        'original_car_under_expected_post_mean_rgb_mae_p95':float(np.percentile(exact_overlap,95)),
        'visible_post_mean_rgb_difference_to_post_removed_median':float(np.median(held_lamp)),
        'original_protected_road_mean_rgb_mae_p95':float(np.percentile(exact_pavement,95)),
        'original_protected_car_mean_rgb_mae_p95':float(np.percentile(exact_vehicle,95)),
        'optics_mean_absolute_difference_to_no_optics_rgb':float(np.median(optics_error)),
        'glass_optic_median':float(np.median(glass_error)),
        'paint_optic_median':float(np.median(paint_error)),
        'original_native_addition_mean_abs_rgb_median':float(np.median(native_error)),
        'high_frequency_facade_correlation_median':float(np.median(corr)),
    }
    targets=meta['frozen_thresholds']
    checks={
        'camera_near_vs_far_motion':fields['near_minus_facade_displacement_px']>=targets['near_minus_facade_displacement_min_px'],
        'same_depth_negative_divergence':abs(fields['same_depth_post_minus_facade_displacement_px'])<=targets['negative_near_minus_facade_displacement_max_px'],
        'measured_landmark_track':max(post_err,architectural_err)<=targets['tracked_landmark_position_rmse_max_px'],
        'observed_near_coverage':track['valid_near_frames']>=targets['min_valid_observed_near_frames'],
        'car_foreground_occludes_lamp':before_visible>=targets['min_true_car_overlap_frames'] and fields['original_car_under_expected_post_mean_rgb_mae_p95']<=1.5 and fields['visible_post_mean_rgb_difference_to_post_removed_median']>=8,
        'original_road_protection':fields['original_protected_road_mean_rgb_mae_p95']<=targets['max_road_mae_frame_p95'],
        'original_car_other_regions_protection':fields['original_protected_car_mean_rgb_mae_p95']<=targets['max_car_protected_mae_frame_p95'],
        'environment_optics_visible_vs_off':fields['optics_mean_absolute_difference_to_no_optics_rgb']>=targets['min_optic_delta_vs_matched_no_optics_rgb'],
        'measurable_native_addition':targets['range_native_luma_contribution_median_in_pixels'][0]<=fields['original_native_addition_mean_abs_rgb_median']<=targets['range_native_luma_contribution_median_in_pixels'][1],
        'preserve_detail_as_geometric_guide':fields['high_frequency_facade_correlation_median']>=targets['min_museum_area_texture_correlation'],
    }
    comparison(run/'comparison.jpg',(E,B,A,C),('原 H3 母版','共深度对照','分层加表面响应','关闭玻璃漆面响应'),True)
    write_json(run/'metrics.json',{'thresholds':targets,'scope':'independent relative movement on one shot; not measured real scene depth',
                                  'measurements':fields,'checks':checks,'tracks':track,
                                  'distance_units':'source image pixels at 576 by 384',
                                  'temporal_landmark_intervals':[[6,23],[114,135]],
                                  'original_source_visual_and_audio':MOTHER.relative_to(MOTHER.parents[3]).as_posix(),
                                  'report_input_sha256':sha(run/'render.json'),'hypit_actual_outputs':render['outputs']})
    print(json.dumps({'measurements':fields,'checks':checks},indent=2),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    analyze(a.work.resolve(),a.preview)
