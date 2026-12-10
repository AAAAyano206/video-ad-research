"""Rebuild the external car's paint and optical boundaries without swapping its shot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PANELS = runpy.run_path(str(HERE / "front_panels.py"))
CASE, PAINT, FOREST, DELIVERY = (PANELS[k] for k in ("CASE", "PAINT", "FOREST", "DELIVERY"))
ROOT = CASE["ROOT"]
BASE = PANELS["WORK"]
WORK = ROOT / ".runtime/dual-intake-material-v2"
W, H, COUNT = (PANELS[k] for k in ("WIDTH", "HEIGHT", "FRAMES"))
LUMA = FOREST.LUMA
SMOOTH = FOREST.smooth
BEFORE = HERE / "media/external-front-panels-shadow-uniform.mp4"
FILENAME = "external-front-material-latent.mp4"
STAMPS = (0, 18, 48, 72, 96, 106, 116, 124, 132, 143)
LEFT_LENS = np.array([
    [-15,-12], [-9,-14], [2,-12], [10,-9], [17,-6], [20,-2], [17,3],
    [9,7], [1,9], [-7,6], [-13,0], [-15,-6],
], dtype=np.float32)
RIGHT_LENS = np.array([
    [-21,-1], [-18,-6], [-8,-10], [2,-12], [13,-16], [16,-12], [14,-6],
    [8,1], [1,6], [-6,8], [-13,6], [-19,3],
], dtype=np.float32)
levels = np.arange(256,dtype=np.float32) / 255.
LINEAR = np.where(levels <= .04045, levels / 12.92, ((levels + .055) / 1.055) ** 2.4)


def traces(track, source):
    """Track the cowl's dark seam as an ordered path through source luminance."""
    xs = np.linspace(.138, .862, 101, dtype=np.float32)
    offsets = np.arange(-10, 12, dtype=np.int32)
    paths = []
    for rgb, (left, right, top, *_) in zip(source, track, strict=True):
        y = rgb @ LUMA
        y = cv2.GaussianBlur(y, (11, 3), 0)
        cols = np.rint((left + xs * (right-left)) * 2).astype(np.int32)
        prior = np.rint(top * 2 - 9.5 * ((xs-.5)/.362)**2).astype(np.int32)
        tested = offsets[:, None] + prior
        valley = y[tested, cols]
        above, below = y[tested-3, cols], y[tested+4, cols]
        quality = (.82 * np.maximum(below-valley, 0.) + .36 * np.maximum(above-valley, 0.)
                   - .078 * offsets[:, None]**2)
        acc = quality[:, 0]
        arrows = np.zeros_like(quality, np.int16)
        transition = .80 * (offsets[:, None] - offsets[None, :])**2
        for j in range(1, len(cols)):
            routes = acc[:, None] - transition
            arrows[:, j] = np.argmax(routes, axis=0)
            acc = quality[:, j] + np.max(routes, axis=0)
        indices = np.empty(len(cols), dtype=np.int16)
        indices[-1] = np.argmax(acc)
        for j in range(len(cols)-1, 0, -1):
            indices[j-1] = arrows[indices[j], j]
        curve = tested[indices, np.arange(len(cols))].astype(np.float32)
        paths.append((cols, curve, prior))
    relative = np.stack([curve-prior for _,curve,prior in paths])
    # Soften weak one-frame measurements without moving the camera path.
    temporal = cv2.GaussianBlur(relative, (1, 5), .8)
    return [(cols, prior+temporal[i]) for i,(cols,_,prior) in enumerate(paths)]


def lens_bounds(original, track):
    output = []
    pad = np.ones((3, 3), np.uint8)
    for image, row in zip(original,track,strict=True):
        lights = np.zeros((H,W), dtype=np.uint8)
        shape_scale = np.clip((row[1] - row[0]) / 130., .93, 1.12)
        for relative, center in ((LEFT_LENS,row[6:8]),(RIGHT_LENS,row[8:10])):
            a = relative * shape_scale + 2. * center
            cv2.fillPoly(lights,[np.rint(a).astype(np.int32)],1)
        # Keep the actual LED bloom if it extends beyond the traced housing.
        search = cv2.dilate(lights, np.ones((9,9),np.uint8))
        emitter = (image @ LUMA > 159.) & (search > 0)
        output.append(cv2.dilate(lights | emitter.astype(np.uint8), pad) > 0)
    return np.stack(output)


def refined_scope(source, prior):
    track = PANELS["landmark_tracks"](source)
    cowl = traces(track, source)
    lenses = lens_bounds(source, track)
    alpha = np.empty_like(prior["alpha"], dtype=np.float32)
    cowl_guard = np.zeros_like(lenses)
    body_alpha = prior["alpha"].astype(np.float32)
    rows = np.arange(H, dtype=np.float32)[:,None]
    for i, ((left,right,top,front,lower,skirt,*_), (cols,seam), lens) in enumerate(
            zip(track,cowl,lenses,strict=True)):
        exterior = PANELS["EXTERIOR"].copy()
        exterior[:,0] = left + exterior[:,0]*(right-left)
        exterior[:,1] = np.interp(exterior[:,1],[-.5,0.,1.,2.,2.2],
                                  [top-.5*(front-top),top,front,lower,skirt-1.])
        shell = PANELS["polygon"]((H,W),exterior)>0
        silhouette_lock = ~shell
        glass = np.zeros((H,W),bool)
        x = np.arange(cols[0]+3,cols[-1]-2)
        cutoff = np.interp(x,cols,seam)+1.6
        glass[:,x] = rows <= cutoff[None]
        cowl_guard[i] = glass & shell
        # Replace the generic lens holes with the shapes of these two housings.
        guard = silhouette_lock | glass | lens | prior["badges"][i] | prior["intakes"][i]
        floor = cv2.distanceTransform((~guard).astype(np.uint8),cv2.DIST_L2,5)
        border = SMOOTH(floor,.8,3.7)
        # Re-cover only regions just vacated by the old lamp contour.
        around_old_lamp = cv2.dilate(prior["lamps"][i].astype(np.uint8),np.ones((7,7),np.uint8))>0
        paint = np.maximum(body_alpha[i], around_old_lamp.astype(np.float32)*border)
        alpha[i] = paint * border
    return alpha, lenses, cowl_guard, track


def srgb(linear):
    linear = np.clip(linear,0.,1.)
    return np.where(linear<=.0031308, 12.92*linear,1.055*linear**(1/2.4)-.055)


def pigment_reference(source, alpha, lenses, cowl, track, pigment, donor_field):
    result=np.empty_like(source)
    strengths=np.empty_like(alpha,dtype=np.float16)
    yy, xx = np.mgrid[:H,:W].astype(np.float32)
    for i,(frame,scope,glass,optical,bound) in enumerate(zip(source,alpha,cowl,lenses,track,strict=True)):
        original = LINEAR[frame]
        y = original @ LUMA
        denom = cv2.GaussianBlur(scope,(0,0),6.1)
        base = np.divide(cv2.GaussianBlur(y*scope,(0,0),6.1),denom,out=y.copy(),where=denom>.035)
        peak = SMOOTH((y-base)/(.009+.32*base),.12,.95)
        sky = SMOOTH((original[...,2]-original[...,0])/(y+.013),.09,.62)
        # Keep measured neutral and blue reflected light, especially around the
        # headlights and across the exposed upper flank of each fender.
        clear = .19 + .29*SMOOTH(y,.032,.23) + .34*peak + .13*sky*SMOOTH(y,.023,.114)
        clear = np.minimum(.87,clear)
        diffuse = y * (1.-clear)
        full_paint = original*clear[...,None] + diffuse[...,None]*pigment
        left, right, top, bottom = bound[:4].astype(np.float32) * 2
        u = (xx-left) / (right-left)
        v = (yy-top) / (bottom-top)
        response = cv2.remap(donor_field, (donor_field.shape[1]-1)*u,
                             (donor_field.shape[0]-1)*(v+.12)/1.22,
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        footage=original+response[...,None]*(full_paint-original)
        rendered = 255.*srgb(footage)
        contour = cv2.distanceTransform((~(glass|optical)).astype(np.uint8),cv2.DIST_L2,5)
        tone = .76+.24*SMOOTH(contour,.9,4.9)
        strengths[i] = ((1.-clear)*tone).astype(np.float16)
        mixed = frame + (scope*tone)[...,None]*(rendered-frame)
        result[i] = np.rint(np.clip(mixed,0,255)).astype(np.uint8)
    return result, strengths


def aspect_donor():
    """Measure low-frequency paint response in matching frontal regions of the H3 reference."""
    path = WORK/"h3-material-reference/hero.mp4"
    fallback = np.array([1.83,.106,.148],np.float32)
    flat = np.full((88,128), .84, dtype=np.float32)
    if not path.is_file():
        return fallback, flat, {"used":False,"reason":"the reference worker produced no verified shot"}
    remote = PAINT.load(path.with_name("receipt.json"))
    FOREST.demand_hash(path, remote["video_sha256"])
    clip = PANELS["read"](path,scale=True)
    # Visually checked frontal swatches from the sunlit part of the H3 clip.
    # Coordinates describe only the paint rectangle. The moving shot and its
    # glass, badge, headlamps and changed intake never enter the finished MP4.
    anchors = ((43, 119, 501, 202, 278), (54, 105, 520, 203, 280),
               (64, 94, 506, 198, 282), (72, 92, 513, 199, 283))
    v,u = np.mgrid[-.12:1.10:88j,0.:1.:128j].astype(np.float32)
    # The cowl, headlamps, badge and lower intake are outside measured swatches.
    common = ((u>.105)&(u<.90)&(v>.04)&(v<.86)
              & ~(((u<.24)|(u>.75))&(v>.41)&(v<.83))
              & ~((u>.45)&(u<.57)&(v>.66)))
    samples, swatches = [], []
    for frame,left,right,top,lower in anchors:
        xx=left+(right-left)*u
        yy=top+(lower-top)*v
        pixels=cv2.remap(clip[frame],xx,yy,cv2.INTER_LINEAR).astype(np.float32)/255.
        rgb=LINEAR[np.rint(pixels*255).astype(np.uint8)]
        y=rgb@LUMA
        red=(pixels[...,0]-.5*(pixels[...,1]+pixels[...,2]))
        safe=common&(y>.011)&(red>.007)
        strength=cv2.GaussianBlur(safe.astype(np.float32),(0,0),6.4)
        fill=np.divide(cv2.GaussianBlur(red*safe,(0,0),6.4),strength,
                       out=np.full_like(red,.075),where=strength>.035)
        samples.append(fill)
        stable=safe&(red>.10)&(y>.016)&(y<.23)
        rgb=rgb[stable]
        if len(rgb)>50:
            swatches.append(np.median(rgb[:,1:]/np.maximum(rgb[:,:1],.001),axis=0))
    chroma = np.median(samples,axis=0).astype(np.float32)
    trace = .57 + .61*SMOOTH(chroma,.037,.185)
    reply=fallback.copy()
    if swatches:
        hue=np.median(swatches,axis=0)
        reply[1:]=np.clip(.71*fallback[1:]+.29*.92*hue,.068,.20)
    return reply,trace,{
        "used":True,"mode":"low-frequency garnet and neutral-reflection field only; no donor geometry or pixels",
        "response":reply.tolist(),"front_view_swatch_frames":[row[0] for row in anchors],
        "source_to_reference_geometry":"front paint normalized by outer body, cowl and top of intake",
        "response_field_quantiles":np.percentile(trace,[5,50,95]).round(5).tolist(),
        "model_receipt":remote,
    }


def load_plate():
    source=PANELS["read"](BASE/"source.mp4")
    with np.load(BASE/"scope.npz", allow_pickle=False) as archive:
        prior={k:archive[k] for k in archive.files}
    return source,prior


def preview(out, images, names, stamps=STAMPS, crop=(194,148,572,354)):
    w=378
    h=206
    board=Image.new("RGB",(w*len(names),(h+25)*len(stamps)),"#102531")
    draw=ImageDraw.Draw(board)
    font=ImageFont.load_default(size=15)
    for row,i in enumerate(stamps):
        for j,(name,seq) in enumerate(zip(names,images,strict=True)):
            y=row*(h+25)
            tile=Image.fromarray(seq[i]).crop(crop).resize((w,h),Image.Resampling.LANCZOS)
            board.paste(tile,(j*w,y+25))
            draw.text((j*w+5,y+4),f"{name}  {i/24:.3f}s",fill="white",font=font)
    board.save(out,quality=94)


def prepare():
    WORK.mkdir(exist_ok=True,parents=True)
    source, prior=load_plate()
    alpha,lenses,cowl,track=refined_scope(source,prior)
    pigment, field, donor=aspect_donor()
    guide,strength=pigment_reference(source,alpha,lenses,cowl,track,pigment,field)
    np.savez_compressed(WORK/"material-scope.npz",cowl=cowl,lenses=lenses,strength=strength,
                        pigment=pigment, field=field, track=track)
    np.savez_compressed(WORK/"scope.npz",alpha=alpha.astype(np.float16),lamps=lenses,
                        badges=prior["badges"],intakes=prior["intakes"],parts=prior["parts"])
    PAINT.save(WORK/"reference.json",donor)
    shutil.copy2(BASE/"source.mp4",WORK/"source.mp4")
    for key in ("neutral-encode","neutral-decode"):
        shutil.copytree(BASE/key,WORK/key,dirs_exist_ok=True)
    small=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in guide])
    FOREST.cropped_input(WORK/"guide.mp4",small)
    preview(WORK/"material-preview.jpg",(source,PANELS["read"](BEFORE),guide),
            ("Original","Rejected shot","Refined guide"))


def boundary_readback(source, before, after, guards):
    ledger = {}
    for region, zones in guards.items():
        rows = []
        for a,b,c,m in zip(source,before,after,zones,strict=True):
            if m.any():
                base = a[m].astype(np.float32)
                rows.append((float(np.abs(b[m]-base).mean()),float(np.abs(c[m]-base).mean())))
        measures = np.asarray(rows)
        ledger[region] = {"frames":len(rows),
                          "before_rgb_mae_p95":round(float(np.percentile(measures[:,0],95)),5),
                          "after_rgb_mae_p95":round(float(np.percentile(measures[:,1],95)),5)}
    return ledger


def inspect_strips(source, before, after, track):
    labels = ("Original", "Before", "After")
    scenes = (source,before,after)
    font=ImageFont.load_default(size=16)
    width=400
    # Keep both frontal and tight optical crops from the same source time.
    rows = (
        (72, "Lower windshield", (255,167,540,292)),
        (106, "Left lamp and fender", (220,192,398,320)),
        (116, "Entering shadow", (224,227,508,333)),
        (143, "Deep shadow", (221,176,544,316)),
    )
    height=192
    board=Image.new("RGB",(width*3,(height+32)*len(rows)),"#102531")
    draw=ImageDraw.Draw(board)
    for row,(i, description, crop) in enumerate(rows):
        y=row*(height+32)
        for col,(label,frames) in enumerate(zip(labels,scenes,strict=True)):
            im=Image.fromarray(frames[i]).crop(crop)
            ratio=min(width/im.width,height/im.height)
            im=im.resize((round(im.width*ratio),round(im.height*ratio)),Image.Resampling.LANCZOS)
            pos=(col*width+(width-im.width)//2,y+32)
            board.paste(im,pos)
            draw.text((col*width+7,y+8),f"{label} {i/24:.3f}s | {description}",fill="white",font=font)
    board.save(WORK/"external-material-detail.jpg",quality=95)
    # Dense chronological review, with a separate look at the shadow transition.
    for name, stamps in (("full-shot",tuple(range(0,COUNT,4))+(143,)),
                         ("shadow",tuple(range(100,144,2))+(143,))):
        per_row, tw, th = 6, 220, 123
        height=((len(stamps)+per_row-1)//per_row)*(th+22)
        sheet=Image.new("RGB",(per_row*tw,height),"#102531")
        draw=ImageDraw.Draw(sheet)
        for j,i in enumerate(stamps):
            x,y=(j%per_row)*tw,(j//per_row)*(th+22)
            left,right,top,front,_,skirt=track[i,:6]*2
            crop=(int(left-14),int(top-72),int(right+14),int(skirt+11))
            tile=Image.fromarray(after[i]).crop(crop).resize((tw-5,th),Image.Resampling.LANCZOS)
            sheet.paste(tile,(x+2,y+21))
            draw.text((x+5,y+3),f"{i/24:.3f}s",fill="white")
        sheet.save(WORK/f"{name}-review.jpg",quality=94)


def finish():
    source=PANELS["read"](WORK/"source.mp4")
    before=PANELS["read"](BEFORE)
    with np.load(WORK/"scope.npz",allow_pickle=False) as archive:
        alpha=archive["alpha"].astype(np.float32)
        lamps,badges,intakes,parts=(archive[k] for k in ("lamps","badges","intakes","parts"))
    with np.load(WORK/"material-scope.npz",allow_pickle=False) as archive:
        cowl,pigment,field,track=(archive[k] for k in ("cowl","pigment","field","track"))
    guide,_=pigment_reference(source,alpha,lamps,cowl,track,pigment,field)
    base=FOREST.from_cpu(WORK/"neutral-decode/hero.mp4").astype(np.float32)
    painted=FOREST.from_cpu(WORK/"edited-decode/hero.mp4").astype(np.float32)
    result, disabled, gain=PANELS["compose"](source,guide,alpha,painted-base)
    guards={"cowl":cowl,"lenses":lamps,"emblem":badges,"intakes":intakes}
    if any(not np.array_equal(result[mask],source[mask]) for mask in guards.values()):
        raise ValueError("The unencoded material moved a protected optical component.")
    path, receipt=PANELS["deliver"](result,WORK,FILENAME,BEFORE)
    after=PANELS["read"](path)
    audit=PANELS["audit"](source,before,after,disabled,alpha,lamps,badges,intakes,parts)
    readback=boundary_readback(source,before,after,guards)
    preview(WORK/"external-material-comparison.jpg",(source,before,after),
            ("Original","Before","Material retake"),stamps=(18,72,106,116,132,143))
    inspect_strips(source,before,after,track)
    before_pcm=DELIVERY.pcm(CASE["FFMPEG"],BEFORE)
    publish_checks={
        "same_144_frame_clock":len(DELIVERY.picture_frames(CASE["FFMPEG"],path,24,COUNT))==COUNT,
        "original_pcm_unchanged":before_pcm==DELIVERY.pcm(CASE["FFMPEG"],path),
        "protected_before_encode_identical":True,
        "cowl_and_optics_rgb_mae_under_2":max(r["after_rgb_mae_p95"] for r in readback.values())<2.,
        "cowl_and_lens_improved_vs_rejected":all(readback[k]["after_rgb_mae_p95"]<
                                                  readback[k]["before_rgb_mae_p95"] for k in ("cowl","lenses")),
        "shadow_brightness_trend_preserved":audit["lighting"]["luma_trend_r"]>.98,
    }
    PAINT.save(WORK/"material-boundary-results.json",audit | {
        "technical_checks":publish_checks,
        "optical_boundary_readback":readback,
        "before_sha256":FOREST.digest(BEFORE),"source_sha256":FOREST.digest(WORK/"source.mp4"),
        "new_material_reference":PAINT.load(WORK/"reference.json"),
        "paint_scope_sha256":FOREST.digest(WORK/"scope.npz"),
        "rank3":PAINT.load(WORK/"rank3.json"),
        "new_vae_jobs":{key:PAINT.load(WORK/key/"receipt.json") for key in ("guide-encode","edited-decode")},
        "native_composition_gain":gain,"hypit":receipt,"visual_review":"pending",
    })
    print(json.dumps({"technical_checks":publish_checks,"optics":readback},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("prepare","native","finish"))
    step=parser.parse_args().step
    if step=="prepare":
        prepare()
    elif step=="native":
        PANELS["native"](WORK)
    else:
        finish()
