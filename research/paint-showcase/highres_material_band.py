"""Construct a paired reference for the archived same-shot paint's middle spatial frequencies."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
from highres_merge import checked, load
from highres_normal_target import smooth_area
from material_target import codec, rounded, tracking

WORK, REF = high.WORK.parent, high.ref
ORIGINAL = high.prior.ROOT / '.runtime/paint-realism-review/red-reference'
LANDMARKS = high.prior.ROOT / 'research/paint-realism-review/red-anchors.json'
FRAMES = (64, 104, 134)


def transition_band(frame, support):
    y = np.log1p((frame.astype(np.float32) @ REF.LUMA) / 17.)
    return smooth_area(y, support, 1.4) - smooth_area(y, support, 5.0)


def target_field(current, donor, alpha, shell):
    old = current.astype(np.float32)
    luma = old @ REF.LUMA
    registered_luma = donor @ REF.LUMA
    donor_red = donor[..., 0] - .5 * (donor[..., 1] + donor[..., 2])
    certainty = alpha * shell * REF.smoothstep(donor_red, 5., 24.)
    certainty *= REF.smoothstep(registered_luma, 13., 34.)
    luma_lock = REF.smoothstep(luma, 14., 33.) * (1. - REF.smoothstep(luma, 86., 116.))
    safe = certainty * luma_lock
    observed = transition_band(donor, certainty)
    present = transition_band(old, certainty)
    delta = np.clip(62. * (.95 * observed - .70 * present), -13., 13.)
    # A window trim or a newly resolved door edge in the guide has too much
    # high frequency to describe its clearcoat illumination.
    guide_edge = np.abs(cv2.Laplacian(registered_luma, cv2.CV_32F))
    safe *= 1. - REF.smoothstep(guide_edge, 18., 54.)
    baseline_mean = float(np.sum(delta * safe) / max(1e-5, safe.sum()))
    return safe.astype(np.float32), ((delta - baseline_mean) * safe).astype(np.float32)


def figure(out, source, after, field):
    canvas = Image.new('RGB', (1540, 650), '#eff4f6')
    draw = ImageDraw.Draw(canvas)
    draw.text((16,12),'同源车漆参考的中尺度明暗 · 原 H3 VAE 输入',font=codec.font(29,True), fill='#193442')
    draw.text((16,52),'参考视频只提供局部亮度起伏。只在原车漆内部调整，底色、原轮廓和背景保留。',
              font=codec.font(18),fill='#365566')
    titles = ('连续画面底稿','加入明暗起伏的编码参考','带内亮度变化（中灰为零）')
    for j, title in enumerate(titles):
        draw.text((16+j*511,88),title,font=codec.font(19,True),fill='#193442')
    boxes = load(high.prior.STRUCTURE)['frame_observations']
    for i, frame in enumerate(FRAMES):
        box = tuple(round(x*1.5) for x in boxes[frame]['track_box'])
        change = np.broadcast_to(np.clip(128.+9.*field[frame][...,None],0,255).astype(np.uint8),source[frame].shape)
        for j, panel in enumerate((source[frame],after[frame],change)):
            crop = Image.fromarray(panel).crop(box)
            scale = min(490./crop.width,141./crop.height)
            display = crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
            canvas.paste(display,(16+j*511,120+i*168))
        draw.text((16,263+i*168),f'{frame/24.:.2f} 秒',font=codec.font(15),fill='#365566')
    canvas.save(out,quality=94,subsampling=0)


def run(out, base):
    out.mkdir(parents=True, exist_ok=True)
    proof = load(base / 'lineage.json')
    donor_record = load(ORIGINAL / 'receipt.json')
    if donor_record['reference_sha256'] != proof['master_sha256'] or proof['h3_direct_used_as_input'] is not False:
        raise ValueError('The archived material and current base must use the same verified mother')
    frozen = checked(base / 'red.mp4', proof['selected_picture_sha256'])
    donor = codec.raw_rgb(checked(ORIGINAL / 'hero.mp4', donor_record['video_sha256']))
    current = high.read(frozen)
    silver, _, _, shoulder, door, _, guard, _, _ = tracking.source_state()
    master_points, donor_points = tracking.aligned_landmarks(load(LANDMARKS), high.N)
    yy, xx = np.indices(silver.shape[1:3], dtype=np.float32)
    grid = np.stack((xx, yy), axis=-1).reshape(-1,2)
    preparation = out / 'geometry'
    preparation.mkdir(exist_ok=True)
    _, _, paint, protected, _, _, _ = high.setup(preparation, high.COATED)
    fields, change = np.empty_like(paint), np.empty_like(paint)
    for i, picture in enumerate(current):
        aligned = tracking.warp(donor[i], master_points[i], donor_points[i], grid).astype(np.float32)
        aligned = cv2.resize(aligned, (high.W, high.H), interpolation=cv2.INTER_CUBIC)
        panel = np.maximum(.85*door[i],shoulder[i]) * (1. - REF.smoothstep(guard[i], .02, .42))
        panel = cv2.resize(panel, (high.W, high.H), interpolation=cv2.INTER_LINEAR)
        scope = REF.smoothstep(paint[i], .13, .62)
        scope[protected[i]] = 0
        fields[i], change[i] = target_field(picture, aligned, scope, panel)
    fields = fields.astype(np.float16).astype(np.float32)
    change[fields == 0] = 0
    flows = high.ResizedFlow(REF.flow_maps(silver))
    filtered = REF.stabilize_difference(np.repeat(change[...,None],3,axis=-1), fields, flows)[...,0]
    filtered = np.where(fields==0,0.,.45*change+.55*filtered)
    original = current.astype(np.float32)/255.
    brightness = (original @ REF.LUMA)*255.
    ratio = np.clip((brightness+filtered+4.)/np.maximum(4.,brightness+4.),.72,1.28)**2.08
    target = rounded(REF.to_rgb(REF.to_linear(original)*ratio[...,None]))
    target[fields==0] = current[fields==0]
    if np.any(target[protected]!=current[protected]):
        raise ValueError('Archived medium-scale variation escaped protected mother pixels')
    masks = out/'masks.npz'
    np.savez_compressed(masks,medium=fields.astype(np.float16))
    diagnostics = {}
    for i in FRAMES:
        select = fields[i]>.22
        difference = (target[i].astype(np.float32)-current[i]) @ REF.LUMA
        diagnostics[str(i)] = {'samples':int(select.sum()),'mean_absolute_luma':float(np.abs(difference[select]).mean()),
                               'p10_p90_luma':np.percentile(difference[select],(10,90)).tolist()}
    figure(out/'focus.jpg', current, target, filtered)
    assets = {}
    for name, frames in (('neutral', current),('medium',target)):
        path = out/f'{name}.mp4'
        high.output(path,frames,0,tail=14)
        assets[name] = REF.digest(path)
    REF.dump(out/'receipt.json', {'method':'registered archived same-mother H3 Ref2VA luminance-only spatial band',
             'native_source_sha256':proof['selected_picture_sha256'],'master_sha256':proof['master_sha256'],
             'donor_reference_sha256':donor_record['video_sha256'],'landmarks_sha256':REF.digest(LANDMARKS),
             'h3_direct_used_as_input':False,'pre_encode_mask_sha256':REF.digest(masks),'frame_metrics':diagnostics,
             'reference_sha256s':assets,'figure_sha256':REF.digest(out/'focus.jpg'),
             'outside_edit_rgb_changes_before_encode':0,'protected_rgb_changes_before_encode':0})
    print(diagnostics,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,default=WORK/'highres-normal/gain-0.86')
    cli.add_argument('--out',type=Path,default=WORK/'highres-material-band-source')
    args=cli.parse_args()
    cv2.setNumThreads(2)
    run(args.out.resolve(),args.base.resolve())
