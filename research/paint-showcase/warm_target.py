"""Add a source-tracked warm shoulder cue to the whole-paint showcase target."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import material_target as material

ROOT, ref = material.ROOT, material.ref
OLD = material.OUT
OUT = OLD.parent/'warm-source'
INSPIRATION = ROOT/'.runtime/paint-realism-review/red-reference/hero.mp4'
ANCHORS = ROOT/'research/paint-realism-review/red-anchors.json'
TIMES = (64,104,134)


def hash_rgb(frames):
    return hashlib.sha256(frames).hexdigest()


def row_smooth(x, sigma):
    return cv2.GaussianBlur(x[None].astype(np.float32),(0,0),sigma)[0]


def warm_ridge(frame, shoulder, paint, frame_no, y):
    rgb = frame.astype(np.float32)
    gold = ref.gaussian(.55*(rgb[...,0]-rgb[...,2])+.45*(rgb[...,1]-rgb[...,2]),.82)
    slope = np.maximum(cv2.Sobel(gold,cv2.CV_32F,0,1,ksize=3,scale=.125),0.)
    illuminance = ref.smoothstep(rgb@ref.LUMA,52.,108.)
    score = (ref.smoothstep(gold,0.,18.)*(.52+.48*ref.smoothstep(slope,.5,5.5))
             *illuminance*shoulder*ref.smoothstep(paint,.14,.68))
    # Only find a locus in columns where the silver original already records
    # a positive warmth crossing. The Ref2VA does not select any coordinates.
    peaked = score**4
    mass = peaked.sum(axis=0)
    keep = (mass>.003).astype(np.float32)
    center = (peaked*y).sum(axis=0)/np.maximum(mass,1e-7)
    center = row_smooth(center*keep,3.25)/np.maximum(row_smooth(keep,3.25),1e-6)
    shape = np.exp(-.5*((y-center[None])/(1.06+.70*ref.smoothstep(frame_no,18.,72.)))**2)
    confidence = row_smooth(ref.smoothstep(score.max(axis=0),.08,.46),2.45)
    return (shape*confidence[None]*ref.smoothstep(gold,-4.,10.)*shoulder*ref.smoothstep(paint,.12,.64)).astype(np.float32)


def stabilize_warmth(values, paint, flows):
    output = np.empty_like(values)
    for i, current in enumerate(values):
        total, weight = current.copy(), np.ones_like(current)
        for j in (i-1,i+1):
            if 0<=j<len(values):
                x,y,valid = flows[i,j]
                overlap = valid*np.minimum(paint[i],cv2.remap(paint[j],x,y,cv2.INTER_LINEAR))
                total += 1.15*overlap*cv2.remap(values[j],x,y,cv2.INTER_LINEAR)
                weight += 1.15*overlap
        output[i] = total/weight
    return output


def filmstrip(output, master, shut, warm, strength, gate):
    layout = Image.new('RGB',(1488,585),'#eef3f6')
    draw = ImageDraw.Draw(layout)
    font = material.codec.font
    draw.text((18,13),'同母版肩线暖反光 · VAE 输入',font=font(34,True),fill='#132f3d')
    draw.text((18,57),'冻结深红参考新增暖反光。几何与反光位置来自银灰母版，已归档参考只测幅度。',font=font(18),fill='#325269')
    rows = [('银灰的实际暖反射位置',master),('冻结深红输入',shut),('暖反光输入',warm)]
    for col,(name,_) in enumerate(rows):
        draw.text((18+489*col,91),name,font=font(20,True),fill='#132f3d')
    for j,i in enumerate(TIMES):
        box = material.crop_for(gate[i])
        for col,(_,seq) in enumerate(rows):
            frame = seq[i]
            if col==0:
                a = .72*strength[i,...,None]
                frame = np.rint(np.clip(frame*(1.-a)+a*np.array([74,226,152]),0,255)).astype(np.uint8)
            crop = Image.fromarray(frame).crop(box)
            crop.thumbnail((467,128),Image.Resampling.LANCZOS)
            scale = min(467/crop.width,128/crop.height)
            crop = crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
            layout.paste(crop,(18+489*col,121+150*j))
        draw.text((18,251+150*j),f'{i/24:.2f} 秒',font=font(15),fill='#325269')
    layout.save(output,quality=94,subsampling=0)


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    source = json.loads((OLD/'receipt.json').read_bytes())
    donor_receipt = json.loads((INSPIRATION.parent/'receipt.json').read_bytes())
    if (ref.digest(material.MASTER)!=source['master_sha256']
            or ref.digest(material.REFERENCE)!=source['frozen_reference_sha256']
            or source['master_sha256']!=donor_receipt['reference_sha256']
            or ref.digest(INSPIRATION)!=donor_receipt['video_sha256']):
        raise ValueError('Paint and source-conditioned material reference must match the frozen silver shot')
    silver, previous, guide = map(material.codec.raw_rgb,(material.MASTER,material.REFERENCE,INSPIRATION))
    tracked, _, hood, shoulder, _, _, core, _, _ = material.tracking.source_state()
    if not np.array_equal(tracked,silver):
        raise ValueError('Material coverage uses another master')
    with np.load(material.SOURCE_MASK,allow_pickle=False) as existing:
        old_paint = existing['paint'].astype(np.float32)
    paint = old_paint*(1.-ref.smoothstep(core,.09,.60))
    with np.load(OLD/'masks.npz',allow_pickle=False) as bound:
        gate = bound['paint']
    if ref.digest(OLD/'masks.npz')!=source['pre_encode_mask_sha256'] or not np.array_equal(paint.astype(np.float16),gate):
        raise ValueError('Paint matte did not reproduce the bound raster')
    master_points,guide_points = material.tracking.aligned_landmarks(json.loads(ANCHORS.read_bytes()),len(silver))
    y,x = np.mgrid[:silver.shape[1],:silver.shape[2]].astype(np.float32)
    grid = np.stack((x,y),axis=-1).reshape(-1,2)
    original = np.empty_like(previous)
    ridge = np.empty_like(paint)
    donor_intensity = np.empty(len(silver),np.float32)
    for i,(frame,old) in enumerate(zip(silver,previous,strict=True)):
        source_rgb = old.astype(np.float32)/255.
        observed = material.observe(frame,paint[i],hood[i],shoulder[i],i)
        ratio = np.minimum(1.,1.37*paint[i])[...,None]
        original[i] = material.rounded(source_rgb+ratio*(material.coat(observed,*material.OPTIONS['coated'])-source_rgb))
        area = warm_ridge(frame,shoulder[i],paint[i],i,y)
        ridge[i] = area
        aligned = material.tracking.warp(guide[i],master_points[i],guide_points[i],grid).astype(np.float32)
        plausible = (shoulder[i]>.35)&(paint[i]>.35)&(aligned[...,0]>35.)
        gold = aligned[...,1]-aligned[...,2]
        donor_intensity[i] = np.percentile(gold[plausible],92) if np.count_nonzero(plausible)>8 else 0.
    if hash_rgb(original)!=source['variants']['coated']['before_encoding_rgb_sha256']:
        raise ValueError('Base coat did not replay raw RGB for a matched encode pair')
    temporal = row_smooth(donor_intensity,3.)
    gain = .74+.34*ref.smoothstep(temporal,0.,26.)
    weighted = ridge*gain[:,None,None]
    flows = ref.flow_maps(silver)
    tracked_warmth = stabilize_warmth(weighted,paint,flows)
    # Balance the carry along the body with the native score at every frame.
    # This also prevents a reflected trace from crossing the real shoulder.
    strength = np.minimum(.63*tracked_warmth+.37*weighted,ridge*1.18)
    edited = original.copy()
    light_color = np.array([.176,.044,.008],np.float32)
    for i, frame in enumerate(original):
        pixel = ref.to_linear(frame.astype(np.float32)/255.)
        light = pixel@ref.LUMA
        coat_gloss = (hood[i]*paint[i]*(.08+.04*ref.smoothstep(light,.07,.31)))
        soft_hood = pixel+coat_gloss[...,None]*(light[...,None]-pixel)
        # Mildly blue-shift paint facing the existing sky through the
        # original cleaned hood field. The shoulder cue remains amber.
        edited[i] = material.rounded(ref.to_rgb(np.clip(soft_hood+strength[i,...,None]*light_color,0.,1.)))
    edited[gate==0] = original[gate==0]
    if np.any(edited[gate==0]!=original[gate==0]):
        raise ArithmeticError('Target changed protected RGB outside the paint')
    assets = {}
    for name,picture in (('coated',original),('warm',edited)):
        path = out/f'{name}.mp4'
        material.codec.encode_padded(path,picture)
        assets[name] = {'filename':path.name,'sha256':ref.digest(path),'before_encoding_rgb_sha256':hash_rgb(picture)}
    if assets['coated']['sha256']!=source['reference_sha256s']['coated']:
        raise ValueError('Matched base codec did not reproduce the already encoded coat')
    data = out/'masks.npz'
    np.savez_compressed(data,paint=gate,shoulder_warm=strength.astype(np.float16))
    exhibit = out/'focus.jpg'
    filmstrip(exhibit,silver,original,edited,strength,gate)
    measures = {}
    for i in TIMES:
        active = strength[i]>.20
        delta = edited[i].astype(np.float32)-original[i]
        values = delta[active]
        measures[str(i)] = {'high_confidence_count':int(active.sum()),
                            'mean_srgb_delta':np.round(np.mean(values,axis=0),4).tolist() if len(values) else None,
                            'mean_luma_delta':float(np.mean(values@ref.LUMA)) if len(values) else None,
                            'donor_warmth_p92':float(donor_intensity[i]),'whole_frame_changed_rgb_pixels':int(np.count_nonzero(np.any(delta!=0,axis=-1)))}
    ref.dump(out/'receipt.json',{'master_sha256':source['master_sha256'],'frozen_reference_sha256':source['frozen_reference_sha256'],
        'method':'silver-observed shoulder color-transition geometry with source-conditioned Ref2VA intensity only',
        'h3_direct_used_as_input':False,'source_conditioned_ref2va_archive_sha256':donor_receipt['video_sha256'],
        'guide_source_sha256':donor_receipt['reference_sha256'],'material_receipt_sha256':ref.digest(OLD/'receipt.json'),
        'landmark_file_sha256':ref.digest(ANCHORS),'pre_encode_mask_sha256':ref.digest(data),
        'outside_matte_pixels_changed_before_encoding':0,
        'reference_sha256s':{k:v['sha256'] for k,v in assets.items()},'variants':assets,
        'figure_sha256':ref.digest(exhibit),'frame_metrics':measures})
    print(json.dumps(measures,ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
