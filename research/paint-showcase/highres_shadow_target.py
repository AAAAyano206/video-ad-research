"""Derive a matched native-resolution door-depth direction from the frozen silver shot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
import material_target as material

ref = material.ref
OUT = high.WORK.parent/'highres-shadow-source'
TIMES = (64,104,134)


def masked_blur(field, alpha, radius):
    mass = ref.gaussian(alpha,radius)
    return np.divide(ref.gaussian(field*alpha,radius),mass,out=field.copy(),where=mass>.035)


def resize(field):
    return cv2.resize(field,(high.W,high.H),interpolation=cv2.INTER_LINEAR)


def scale_field(rgb, silver, door, guard, coverage):
    """Scale all three linear channels with anchored paint tone, preserving their ratios."""
    # Door, shade and actual high-frequency limits come from the original
    # source, not a drawn dark line or a guessed reflection map.
    region = np.clip(1.56*door,0,1)*ref.smoothstep(coverage,.23,.63)
    region *= 1.-ref.smoothstep(guard,.015,.35)
    silver_luma = silver.astype(np.float32)@ref.LUMA
    form = masked_blur(silver_luma,region,5.30)
    near = masked_blur(silver_luma,region,1.20)
    silver_glint = ref.smoothstep(silver_luma-form,10.,23.)*ref.smoothstep(silver_luma,69.,101.)
    silver_glint = np.maximum(silver_glint,ref.smoothstep(silver_luma-near,7.,16.))
    dark_field = (1.-ref.smoothstep(form,51.,68.))*ref.smoothstep(form,37.,52.)
    mid_field = ref.smoothstep(form,57.,78.)*(1.-ref.smoothstep(form,85.,105.))
    gain = resize(.37*mid_field-.35*dark_field)
    mask = resize(region*(1.-silver_glint))
    source = rgb.astype(np.float32)/255.
    y = (source@ref.LUMA)*255.
    core = resize(region)>.48
    threshold = max(8.,float(np.percentile(y[core],7))) if np.any(core) else 10.
    red_floor = y<=threshold
    red_low = masked_blur(y,resize(region),4.8)
    red_glint = (y-red_low)>9.5
    gloss = (y>=69.)|red_glint
    mask *= ref.smoothstep(y,threshold,threshold+10.)*(1.-ref.smoothstep(y,43.,69.))
    mask *= 1.-ref.smoothstep(y-red_low,4.,9.5)
    mask[red_floor|gloss] = 0.
    offset = np.clip(y*gain*mask,-8.5,9.)
    ratio = np.power((y+offset+4.)/(y+4.),2.12)
    result = material.rounded(ref.to_rgb(ref.to_linear(source)*ratio[...,None]))
    result[mask==0] = rgb[mask==0]
    if (not np.array_equal(result[mask==0],rgb[mask==0])
            or not np.array_equal(result[red_floor|gloss],rgb[red_floor|gloss])):
        raise ArithmeticError('The reference changed protected input RGB')
    return result,mask,red_floor,gloss,threshold,resize(region)


def evidence(path, master, before, after, fields):
    fill = '#eef3f6'
    canvas = Image.new('RGB',(1500,720),fill)
    draw = ImageDraw.Draw(canvas)
    font = material.codec.font
    draw.text((16,15),'同母版高清门板暗部 · 潜变量编码输入',font=font(32,True),fill='#132d38')
    draw.text((16,58),'用银灰原片的低频光影带动门板过渡。深暗端、亮点与门板以外的原画保留。',
              font=font(19),fill='#325269')
    labels = ('银灰原片与门板范围','冻结高清原画','暗面连续过渡目标')
    for j,label in enumerate(labels):
        draw.text((16+495*j,93),label,font=font(21,True),fill='#132d38')
    for k,i in enumerate(TIMES):
        rect = material.crop_for(fields[i])
        a = .56*fields[i,...,None]
        mapped = np.rint(master[i].astype(np.float32)*(1.-a)+a*np.array([65,225,157])).astype(np.uint8)
        for j,frame in enumerate((mapped,before[i],after[i])):
            box = rect if j==0 else tuple(round(v*1.5) for v in rect)
            sample = Image.fromarray(frame).crop(box)
            multiplier = min(474/sample.width,169/sample.height)
            sample = sample.resize((round(sample.width*multiplier),round(sample.height*multiplier)),Image.Resampling.LANCZOS)
            canvas.paste(sample,(16+495*j,124+192*k))
        draw.text((16,298+192*k),f'{i/24:.2f} 秒',font=font(17),fill='#325269')
    canvas.save(path,quality=94,subsampling=0)


def run(out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    source = high.WORK/'red.mp4'
    proof = json.loads((high.WORK/'lineage.json').read_bytes())
    if (ref.digest(source)!=proof['selected_picture_sha256'] or proof['resolution']!=[576,384]
            or proof['master_sha256']!=ref.digest(material.MASTER) or not proof['no_direct_h3_as_input']):
        raise ValueError('Unexpected native-resolution source or frozen mother')
    old = high.read(source)
    silver,coverage,_,_,door,_,guard,_,mask_hashes = material.tracking.source_state()
    expected = material.codec.raw_rgb(material.MASTER)
    if not np.array_equal(silver,expected):
        raise ValueError('Tracked pixels use another frozen silver master')
    edited = old.copy()
    support = np.empty(old.shape[:-1],np.float16)
    metrics = {}
    for i,frame in enumerate(old):
        result,mask,floor,gloss,threshold,region = scale_field(frame,silver[i],door[i],guard[i],coverage[i])
        edited[i] = result
        support[i] = mask
        if not np.array_equal(result[support[i]==0],frame[support[i]==0]):
            raise ArithmeticError('Float16 archival matte lost applied nonzero edits')
        if i in TIMES:
            a,b = frame.astype(np.float32)@ref.LUMA,result.astype(np.float32)@ref.LUMA
            select = region>.48
            delta = b-a
            before,after = (np.percentile(v[select],(10,25,50,75,90)).round(3).tolist() for v in (a,b))
            metrics[str(i)] = {'luma_p10_p25_p50_p75_p90_before':before,'luma_p10_p25_p50_p75_p90_after':after,
                               'mean_luma_delta_darker_pixels':float(delta[select&(delta<0)].mean()),
                               'mean_luma_delta_lighter_pixels':float(delta[select&(delta>0)].mean()),
                               'largest_abs_luma_change':float(np.abs(delta).max()),'changed_pixels':int(np.any(result!=frame,axis=-1).sum()),
                               'door_core_samples':int(select.sum()),'dark_floor_luma':threshold,
                               'protected_dark_floor_pixels':int((floor&select).sum()),'protected_glint_pixels':int((gloss&select).sum())}
    if np.any(edited[support==0]!=old[support==0]):
        raise ArithmeticError('A reference edit escaped tracked door support')
    assets = {}
    for name,pixels in (('neutral',old),('shadow',edited)):
        output = out/(name+'.mp4')
        high.output(output,pixels,0,tail=14)
        assets[name] = {'sha256':ref.digest(output),'rgb_before_encode_sha256':hashlib.sha256(pixels).hexdigest()}
    matte = out/'masks.npz'
    np.savez_compressed(matte,shadow=support)
    exhibit = out/'focus.jpg'
    evidence(exhibit,silver,old,edited,door)
    ref.dump(out/'receipt.json',{'method':'native door depth from low-frequency registered silver luminance, RGB linear ratio preserved',
        'native_source_sha256':proof['selected_picture_sha256'],'native_lineage_sha256':ref.digest(high.WORK/'lineage.json'),
        'master_sha256':proof['master_sha256'],'tracking_inputs':mask_hashes,'h3_direct_used_as_input':False,
        'source_resolution':[high.W,high.H],'source_frames':144,'padded_frames':158,'fps':24,
        'codec':'identical qp 0, yuv420p, H.264','reference_sha256s':{k:v['sha256'] for k,v in assets.items()},
        'variants':assets,'pre_encode_mask_sha256':ref.digest(matte),'figure_sha256':ref.digest(exhibit),
        'outside_mask_pixels_changed_before_encoding':0,'protected_dark_floor_changed_pixels_before_encoding':0,
        'protected_glint_changed_pixels_before_encoding':0,'frame_metrics':metrics})
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
