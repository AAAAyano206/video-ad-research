"""Make paint-only material references on the frozen silver showcase shot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'paint-b-door-directions'))
import targets as codec
sys.path.insert(0, str(HERE.parent/'paint-realism-review'))
import material_transfer as tracking

ref = tracking.ref
MASTER = codec.MASTER
REFERENCE = codec.REFERENCE
OUT = ROOT/'.runtime/paint-showcase/material-source'
SOURCE_MASK = ROOT/'.runtime/paint-b-refinement/reference/masks.npz'
PREVIOUS_PROOF = HERE.parent/'paint-b-refinement/evidence/lineage.json'
STAMP = (20,64,104,134)
OPTIONS = {'coated':(1.00,1.00),'soft':(.78,.63)}


def rounded(rgb):
    return np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)


def local_mean(image, mask, sigma):
    weight = ref.gaussian(mask,sigma)
    return np.divide(ref.gaussian(image*mask,sigma),weight,out=image.copy(),where=weight>.045)


def observe(silver, support, hood, shoulder, frame):
    """Isolate body shading and observed ridge strength without copying a donor."""
    source = ref.to_linear(silver.astype(np.float32)/255.)
    luma = source@ref.LUMA
    scale = 1.1+1.35*ref.smoothstep(frame,12.,70.)
    fine = local_mean(luma,support,.73*scale)
    main = local_mean(luma,support,2.45*scale)
    detail = np.clip(luma-fine,-.10,.13)
    ridge = np.maximum(fine-main-.010,0.)
    # A narrow, genuine highlight or contour contributes more than the
    # broad silver shading, which belongs to the colored base layer.
    line = (.76+.28*shoulder)*ridge + 1.1*np.maximum(detail-.009,0.)
    sky = ref.smoothstep(luma,.11,.52)
    coherent = ref.smoothstep(luma-main+.035,.002,.085)
    sky_weight = sky*(.45+.55*coherent)
    sky_weight *= .78+.22*hood
    # Silver's actual reflected environment determines whether the coat
    # tends cool or warm. This keeps a cool sky tint at the shoulder rather
    # than applying a red or orange shift to the entire silhouette.
    dy = np.maximum(luma,.027)
    measured_tint = np.clip(source/dy[...,None],.52,1.72)
    sky_tint = 1.+.82*(measured_tint-1.)
    warmth = ref.smoothstep((source[...,0]-source[...,2])/dy,-.08,.35)
    line_tint = .77+.23*measured_tint
    line_tint += warmth[...,None]*np.array([.33,-.03,-.35],np.float32)
    line_tint /= np.maximum(line_tint@ref.LUMA,.12)[...,None]
    broad = (.094+.18*sky_weight)*luma
    return luma,detail,line,broad,sky_tint,line_tint


def coat(observed, broad_gain, line_gain):
    luma,detail,line,broad,sky_tint,line_tint = observed
    wide_spec = broad_gain*broad
    narrow_spec = np.minimum(line*line_gain,.46*luma)
    # Keep shadow depth from the source form. This dark cherry material
    # uses a red absorption scale in the pigment rather than a global hue
    # rotation, and a separate largely uncolored clearcoat term.
    body = np.maximum(luma-.54*wide_spec-.77*narrow_spec,0.)
    body = body**1.10 * (.78+.16*ref.smoothstep(body,.045,.19))
    body = np.maximum(body+.165*np.minimum(detail,0.),0.)
    pigment = np.array([.79,.027,.053],np.float32)
    result = body[...,None]*pigment + wide_spec[...,None]*sky_tint + narrow_spec[...,None]*line_tint
    return ref.to_rgb(np.clip(result,0,1))


def crop_for(mask):
    y,x = np.nonzero(mask>.15)
    if not x.size:
        raise ValueError('Empty paint crop')
    return max(0,x.min()-14),max(0,y.min()-25),min(384,x.max()+15),min(256,y.max()+25)


def figure(path, silver, original, pictures, support):
    names = [('银灰母版',silver),('上一版红漆参考',original),('深红光泽参考',pictures['coated']),('柔光深红参考',pictures['soft'])]
    canvas = Image.new('RGB',(1516,904),'#eff4f7')
    draw = ImageDraw.Draw(canvas)
    draw.text((25,16),'同母版车漆分层参考',font=codec.font(34,True),fill='#132f3d')
    draw.text((25,60),'由银灰母版的明暗、环境反色及原有反光生成。这些是待编码参考图。',font=codec.font(20),fill='#325269')
    for col,(title,_) in enumerate(names):
        draw.text((25+374*col,109),title,font=codec.font(22,True),fill='#132f3d')
    for row,frame in enumerate(STAMP):
        y = 140+188*row
        box = crop_for(support[frame])
        for col,(_,seq) in enumerate(names):
            crop = Image.fromarray(seq[frame]).crop(box)
            crop.thumbnail((354,155),Image.Resampling.LANCZOS)
            if crop.width < 354 and crop.height < 155:
                gain = min(354/crop.width,155/crop.height)
                crop = crop.resize((round(crop.width*gain),round(crop.height*gain)),Image.Resampling.LANCZOS)
            canvas.paste(crop,(25+374*col,y))
        draw.text((25,y+158),f'{frame/24:.2f} 秒 · 第 {frame+1} 帧',font=codec.font(15),fill='#325269')
    canvas.save(path,quality=94,subsampling=0)


def run(out):
    started = time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    proof = json.loads(PREVIOUS_PROOF.read_bytes())
    sources = {'master_sha256':ref.digest(MASTER),'frozen_reference_sha256':ref.digest(REFERENCE),
               'prior_mask_sha256':ref.digest(SOURCE_MASK)}
    if sources != {'master_sha256':proof['master_sha256'],'frozen_reference_sha256':proof['physical_reference_sha256'],
                   'prior_mask_sha256':proof['physical_mask_sha256']}:
        raise ValueError('Material inputs disagree with the preceding checked receipt')
    silver,original = map(codec.raw_rgb,(MASTER,REFERENCE))
    tracked, _, hood, shoulder, _, _, core, _, mask_hashes = tracking.source_state()
    if tracked.shape != silver.shape or not np.array_equal(tracked,silver):
        raise ValueError('Master used by the geometry tracking also has to match exactly')
    with np.load(SOURCE_MASK,allow_pickle=False) as archive:
        previous = archive['paint'].astype(np.float32)
    support = previous*(1.-ref.smoothstep(core,.09,.60))
    if support.shape!=silver.shape[:-1] or not np.isfinite(support).all() or support.min()<0 or support.max()>1:
        raise ValueError('Paint mask must be finite and match each frame')
    painted = {name:original.copy() for name in OPTIONS}
    for i,(frame,surface) in enumerate(zip(silver,support,strict=True)):
        observed = observe(frame,surface,hood[i],shoulder[i],i)
        strength = np.minimum(1.,1.37*surface)[...,None]
        base = original[i].astype(np.float32)/255.
        for name,option in OPTIONS.items():
            painted[name][i] = rounded(base+strength*(coat(observed,*option)-base))
    results = {}
    for name,rgb in {'neutral':original,**painted}.items():
        if np.any(rgb[support==0] != original[support==0]):
            raise ArithmeticError('Reference altered nonpaint input RGB')
        output = out/f'{name}.mp4'
        codec.encode_padded(output,rgb)
        use = support[134]>.65
        values = rgb[134,use].astype(np.float32)
        stats = {'median_red_excess':float(np.median(values[:,0]-.5*(values[:,1]+values[:,2]))),
                 'luma_percentiles':np.percentile(values@ref.LUMA,(10,50,90)).round(4).tolist(),
                 'changed_paint_pixels_at_134':int(np.count_nonzero(np.any(original[134]!=rgb[134],axis=-1))),
                 'changed_pixels_outside_before_encode':0}
        results[name] = {'filename':output.name,'sha256':ref.digest(output),
                         'before_encoding_rgb_sha256':hashlib.sha256(rgb).hexdigest(),'frame_134':stats}
    mask_file = out/'masks.npz'
    np.savez_compressed(mask_file,paint=support.astype(np.float16))
    exhibit = out/'focus.jpg'
    figure(exhibit,silver,original,painted,support)
    ref.dump(out/'receipt.json',sources|{'method':'silver-observed diffuse and continuous clearcoat decomposition',
        'codec':'h264 qp=0 yuv420p, 144 source frames plus 14 copies of final frame, 24 fps',
        'pre_encode_mask_sha256':ref.digest(mask_file),'tracking_inputs':mask_hashes,
        'outside_matte_pixels_changed_before_encoding':0,'h3_direct_used_as_input':False,
        'variants':results,'reference_sha256s':{k:v['sha256'] for k,v in results.items()},
        'figure_sha256':ref.digest(exhibit),'runtime_seconds':round(time.monotonic()-started,3)})
    print(json.dumps({k:v['frame_134'] for k,v in results.items()},ensure_ascii=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    run(cli.parse_args().out.resolve())
