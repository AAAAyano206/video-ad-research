"""Stabilize the previous reflection target without changing its red-paint source."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT/'.runtime/paint-b-door-directions/targets'
OUT = ROOT/'.runtime/paint-b-band/targets'
FOCUS = 134

spec = importlib.util.spec_from_file_location('door_target_source', HERE.parent/'paint-b-door-directions/targets.py')
if spec is None or spec.loader is None:
    raise ImportError('The frozen door direction source is unavailable')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
sys.path.insert(0, str(HERE.parent/'paint-retake'))
from retake import flow_maps

LUMA = prior.LUMA


def aligned_average(edit, band, flows):
    """Average estimates of the increment at the same moving surface position."""
    for _ in range(2):
        reconstructed = np.empty_like(edit)
        for i, center in enumerate(edit):
            total = center.copy()
            count = np.ones(center.shape[:2], np.float32)
            for j in (i-1, i+1):
                if not 0 <= j < len(edit):
                    continue
                x, y, valid = flows[i,j]
                entry = cv2.remap(edit[j], x, y, cv2.INTER_LINEAR)
                paired_ridge = cv2.remap(band[j], x, y, cv2.INTER_LINEAR)
                # Weight corresponding ridges, not surrounding body color.
                # Reduce influence when the silver ridge evidence disappears.
                overlap = prior.smoothstep(paired_ridge, .06, .44) * valid
                weight = .82 * overlap * prior.smoothstep(band[i], .02, .24)
                total += weight[...,None]*entry
                count += weight
            reconstructed[i] = total/count[...,None]
        edit = reconstructed
    return edit


def conservative_average(edit, reflection, band, flows):
    """Fit a small scalar correction per frame while keeping the ridge shape."""
    increment = edit@LUMA
    luma = reflection@LUMA
    length = len(edit)
    normal = np.eye(length)*95.
    rhs = np.zeros(length)
    for i in range(1,length-1):
        core = band[i]>.30
        previous, following = [], []
        for j, rows in ((i-1,previous),(i+1,following)):
            x,y,valid = flows[i,j]
            neighbor_ridge = cv2.remap(band[j],x,y,cv2.INTER_LINEAR)
            core &= valid & (neighbor_ridge>.14)
            rows.extend(cv2.remap(field[j],x,y,cv2.INTER_LINEAR) for field in (increment,luma))
        count = np.count_nonzero(core)
        if count < 8:
            continue
        delta = (2.*luma[i]-previous[1]-following[1])[core]
        design = np.stack((-previous[0][core],2.*increment[i][core],-following[0][core]))
        weight = 1./(count*np.maximum(1.,np.abs(delta)/8.))
        rows = np.arange(i-1,i+2)
        normal[np.ix_(rows,rows)] += (design*weight)@design.T
        rhs[rows] -= design@(weight*delta)
    adjacent = np.diff(np.eye(length),axis=0)
    normal += 220.*(adjacent.T@adjacent)
    gain = np.clip(1.+np.linalg.solve(normal,rhs),.86,1.14).astype(np.float32)
    return edit*gain[:,None,None,None],gain


def raw_rgb_sha(video):
    return hashlib.sha256(video.tobytes()).hexdigest()


def reflection_motion(luma, band, flows):
    marks = []
    for i in range(1,len(luma)-1):
        core = band[i]>.30
        paired = []
        for j in (i-1,i+1):
            x,y,valid = flows[i,j]
            nearby_ridge = cv2.remap(band[j],x,y,cv2.INTER_LINEAR)
            core &= valid & (nearby_ridge>.14)
            paired.append(cv2.remap(luma[j],x,y,cv2.INTER_LINEAR))
        if np.count_nonzero(core) >= 8:
            residual = (2.*luma[i]-paired[0]-paired[1])[core]
            marks.append((i,float(np.percentile(np.abs(residual),95))))
    return dict(marks)


def vertical_width(luma):
    """Measure positive increment's vertical RMS within individual columns."""
    y = np.arange(luma.shape[1],dtype=np.float32)[None,:,None]
    total = luma.sum(axis=1,keepdims=True)
    center = (luma*y).sum(axis=1,keepdims=True)/np.maximum(total,1e-6)
    variance = (luma*(y-center)**2).sum(axis=1)/np.maximum(total[:,0],1e-6)
    mass = total[:,0]
    return (np.sqrt(variance)*mass).sum(axis=1)/mass.sum(axis=1)


def properties(video, control, door, band, flows):
    if np.any(video[door==0]!=control[door==0]):
        raise AssertionError('Reflection target escaped the frozen door')
    delta = (video.astype(np.float32)-control)@LUMA
    unchanged = band==0
    if np.any(video[unchanged]!=control[unchanged]):
        raise AssertionError('Reflection target escaped the original ridge')
    edit_motion = reflection_motion(delta,band,flows)
    image_motion = reflection_motion(video@LUMA,band,flows)
    width = vertical_width(np.maximum(delta,0))
    return {
        'motion_samples':len(image_motion),
        'focus_gain_rgb':float(delta[FOCUS][band[FOCUS]>.30].mean()),
        'focus_positive_pixels':int(np.count_nonzero(delta[FOCUS]>0)),
        'median_positive_pixels':float(np.median(np.count_nonzero(delta>0,axis=(1,2)))),
        'focus_width_vertical_rms_px':float(width[FOCUS]),
        'median_width_vertical_rms_px':float(np.median(width)),
        'focus_increment_motion_p95_rgb':edit_motion.get(FOCUS),
        'median_increment_motion_p95_rgb':float(np.median(list(edit_motion.values()))),
        'focus_reference_motion_p95_rgb':image_motion.get(FOCUS),
        'median_reference_motion_p95_rgb':float(np.median(list(image_motion.values()))),
        'outside_door_changed_before_local_encoding':0,
        'outside_original_ridge_changed_before_local_encoding':0,
    }


def figure(path, silver, views, band):
    labels = ('银灰母版 · 反光位置','上轮反光参考','沿车对齐后平滑','保形 · 只平滑亮度')
    span = (FOCUS-1, FOCUS, FOCUS+1)
    x0,y0,x1,y1 = 49, 126, 166, 181
    canvas = Image.new('RGB',(1600,753),'#f1f6f8')
    draw = ImageDraw.Draw(canvas)
    draw.text((25,12),'门板下缘 · 窄亮带时序参考',font=prior.font(33,True),fill='#162b37')
    draw.text((25,63),'绿线标记银灰母版里的真实亮带。红车三栏是送入 VAE 的参考，整片结果另行比较。',
              font=prior.font(21),fill='#35586b')
    for column,label in enumerate(labels):
        draw.text((25+390*column,111),label,font=prior.font(20,True),fill='#162b37')
    for row,i in enumerate(span):
        marked = silver[i].astype(np.float32)
        tint = .73*band[i,...,None]
        marked = np.rint(marked*(1.-tint)+tint*np.array([35,244,149])).astype(np.uint8)
        top = 156+197*row
        for column,arr in enumerate((marked,*(v[i] for v in views))):
            crop = Image.fromarray(arr[y0:y1,x0:x1]).resize((375,176),Image.Resampling.LANCZOS)
            canvas.paste(crop,(25+390*column,top+19))
        draw.text((25,top),f'{i/24.:.2f} 秒',font=prior.font(16,True),fill='#35586b')
    canvas.save(path,quality=93,subsampling=0)


def run(out):
    start = time.perf_counter()
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    sources = prior.frozen_inputs()
    previous = PREVIOUS/'targets.json'
    expected = json.loads(previous.read_bytes())
    fields = PREVIOUS/'fields.npz'
    for name in prior.ROLES:
        if prior.digest(PREVIOUS/f'{name}.mp4')!=expected['reference_sha256s'][name]:
            raise ValueError(f'Unexpected previous {name} target')
    if prior.digest(fields)!=expected['fields_sha256']:
        raise ValueError('Unexpected previous reflection field')
    silver,control = map(prior.raw_rgb,(prior.MASTER,prior.REFERENCE))
    with np.load(prior.SCOPE,allow_pickle=False) as data:
        door = data['final'].astype(np.float32)
    _,reflection,_,band = prior.branch_targets(control,silver,door)
    if (raw_rgb_sha(control)!=expected['files']['neutral']['rgb_sha256_before_local_encoding']
            or raw_rgb_sha(reflection)!=expected['files']['reflection']['rgb_sha256_before_local_encoding']):
        raise ValueError('Could not reproduce previous reflection and neutral before video encoding')
    with np.load(fields,allow_pickle=False) as data:
        if not np.array_equal(data['reflection_band'],band):
            raise ValueError('Recreated silver ridge differs from the fixed field')
    band = band.astype(np.float32)
    flows = flow_maps(silver)
    raw = reflection.astype(np.float32)-control
    temporal = aligned_average(raw,band,flows)
    conservative,gain = conservative_average(raw,reflection,band,flows)
    # Do not let a smoothed neighbor add reflection to previously blank RGB.
    blank = ~np.any(raw>0,axis=-1)
    temporal[blank] = 0.
    conservative[blank] = 0.
    new = {name:np.rint(np.clip(control+edit,0,255)).astype(np.uint8)
           for name,edit in (('temporal',temporal),('conservative',conservative))}
    measurements = {name:properties(video,control,door,band,flows)
                    for name,video in {'previous':reflection,**new}.items()}
    files = {}
    for name,video in new.items():
        path = out/f'{name}.mp4'
        prior.encode_padded(path,video)
        files[name] = {'file':path.name,'sha256':prior.digest(path),
                       'rgb_sha256_before_local_encoding':raw_rgb_sha(video)}
    exhibit = out/'target-focus.jpg'
    figure(exhibit,silver,(reflection,*new.values()),band)
    summary = {
        'method':'prior reflection-only RGB increment stabilized before original H3 VAE encoding',
        'source_reference_sha256':sources['reference'],'master_sha256':sources['master'],
        'door_scope_sha256':sources['prior_door_scope'],'fields_sha256':prior.digest(fields),
        'previous_targets_receipt_sha256':prior.digest(previous),
        'previous_neutral_sha256':expected['reference_sha256s']['neutral'],
        'previous_reflection_sha256':expected['reference_sha256s']['reflection'],
        'previous_pigment_sha256':expected['reference_sha256s']['pigment'],
        'reference_sha256s':{name:value['sha256'] for name,value in files.items()},'files':files,
        'target_focus_sha256':prior.digest(exhibit),'frame_count':len(control),'fps':24,
        'tail_padding':prior.PAD_FRAMES,'focus_frame':FOCUS,
        'temporal_support':'2 passes using silver master bidirectional optical flow and current/neighbor ridge evidence',
        'conservative_support':'fit band-wide gain to motion-aligned full-target luma second differences, robust and temporally regularized, clipped to [0.86,1.14]',
        'conservative_gain_range':[float(gain.min()),float(gain.max())],
        'measurements_pre_encoding':measurements,'h3_direct_used_as_input':False,
        'seconds':round(time.perf_counter()-start,3),
    }
    (out/'targets.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(measurements,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
