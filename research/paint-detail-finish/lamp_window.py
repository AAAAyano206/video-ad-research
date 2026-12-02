"""Track paint-only strips around the lamps and lower window seam of the frozen H3 shot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"research"/folder) for folder in ("fresh100", "paint-retake")]
from edit_batch import MASTER_SHA256, digest, dump, read_rgb
from parts import ANCHORS, component, local_grid, raster_poly

TRACK = ROOT/"research/fresh100/structure-evidence/master-structure.json"
FRESH = ROOT/".runtime/fresh100"
OUT = ROOT/".runtime/paint-detail-finish/lamp-window"
KEYS = (0, 16, 32, 48, 64, 80, 96, 112, 128, 143)
# Manually located on the frozen master. Coordinates are fractions of each
# tracked vehicle box. The first contour encloses the visible housing and LEDs.
# The second is the far lamp, foreshortened as the vehicle turns.
NEAR = (
    ((.336,.405),(.376,.385),(.429,.432),(.476,.516),(.495,.574),(.463,.603),(.407,.585),(.360,.537),(.336,.462)),
    ((.386,.407),(.419,.383),(.466,.422),(.512,.507),(.538,.566),(.511,.604),(.452,.581),(.410,.520),(.386,.452)),
    ((.450,.421),(.479,.391),(.523,.420),(.567,.495),(.596,.563),(.558,.609),(.501,.579),(.471,.512),(.450,.463)),
    ((.506,.418),(.534,.391),(.576,.426),(.624,.505),(.652,.575),(.615,.613),(.563,.586),(.529,.533),(.507,.469)),
    ((.575,.418),(.599,.384),(.644,.416),(.695,.495),(.728,.569),(.691,.611),(.643,.588),(.603,.536),(.575,.463)),
    ((.621,.425),(.652,.395),(.695,.429),(.745,.501),(.770,.553),(.740,.596),(.685,.571),(.644,.515),(.620,.463)),
    ((.646,.420),(.674,.393),(.719,.428),(.769,.505),(.793,.555),(.767,.582),(.706,.560),(.662,.498),(.645,.453)),
    ((.650,.414),(.674,.386),(.719,.425),(.768,.492),(.796,.541),(.766,.579),(.710,.551),(.666,.492),(.649,.447)),
    ((.652,.416),(.676,.390),(.722,.429),(.773,.503),(.797,.546),(.765,.580),(.711,.555),(.667,.495),(.650,.451)),
    ((.646,.419),(.675,.391),(.719,.429),(.767,.503),(.791,.551),(.761,.586),(.703,.563),(.661,.501),(.645,.452)),
)
FAR = (
    ((.897,.355),(.919,.368),(.949,.439),(.973,.524),(.962,.574),(.930,.543),(.903,.468)),
    ((.906,.357),(.922,.359),(.947,.419),(.971,.494),(.971,.553),(.942,.551),(.912,.473)),
    ((.909,.351),(.927,.360),(.951,.412),(.972,.493),(.970,.542),(.946,.542),(.915,.467)),
    ((.922,.350),(.940,.371),(.960,.428),(.974,.480),(.967,.523),(.947,.501),(.926,.438)),
    ((.909,.323),(.927,.345),(.949,.403),(.967,.462),(.966,.488),(.951,.478),(.928,.413)),
    ((.904,.330),(.922,.360),(.945,.418),(.956,.464),(.952,.483),(.936,.464),(.918,.414)),
    ((.909,.324),(.929,.355),(.946,.413),(.955,.455),(.950,.468),(.935,.453),(.921,.400)),
    ((.910,.327),(.928,.354),(.947,.415),(.960,.456),(.956,.478),(.938,.461),(.925,.407)),
    ((.909,.332),(.929,.371),(.951,.432),(.962,.484),(.958,.504),(.943,.483),(.925,.416)),
    ((.909,.326),(.931,.364),(.949,.424),(.961,.478),(.954,.496),(.939,.466),(.925,.412)),
)
# Lower edge of the original window rubber, following the painted-metal side.
# The mirror is kept out of this strip so its own contour controls that area.
SEAM = (
    ((.163,.274),(.213,.348),(.260,.299),(.430,.298),(.605,.302),(.750,.309)),
    ((.155,.270),(.221,.337),(.273,.322),(.438,.315),(.607,.320),(.750,.320)),
    ((.143,.229),(.206,.284),(.267,.332),(.431,.322),(.593,.324),(.728,.322)),
    ((.141,.211),(.202,.263),(.250,.302),(.410,.315),(.579,.314),(.712,.315)),
    ((.151,.199),(.214,.242),(.273,.276),(.409,.302),(.574,.298),(.697,.298)),
    ((.153,.177),(.210,.220),(.284,.252),(.411,.284),(.561,.285),(.689,.282)),
    ((.160,.177),(.220,.223),(.292,.262),(.411,.287),(.557,.285),(.681,.289)),
    ((.165,.177),(.218,.226),(.292,.263),(.413,.285),(.559,.284),(.681,.290)),
    ((.163,.186),(.220,.240),(.288,.276),(.418,.299),(.561,.296),(.683,.294)),
    ((.168,.191),(.224,.241),(.294,.272),(.415,.303),(.557,.299),(.682,.300)),
)
LUMA = np.asarray((.2126,.7152,.0722),dtype=np.float32)


def interpolate(track, index):
    right = int(np.searchsorted(KEYS, index))
    if KEYS[right] == index:
        return np.asarray(track[right], dtype=np.float32)
    left = right-1
    mix = (index-KEYS[left])/(KEYS[right]-KEYS[left])
    return ((1.-mix)*np.asarray(track[left], dtype=np.float32) +
            mix*np.asarray(track[right], dtype=np.float32))


def polygon_alpha(points, shape, box):
    box = np.asarray(box)
    absolute = points*(box[2:]-box[:2]) + box[:2]
    # Rasterize below pixel scale, then reduce using area coverage.
    scale = 4
    layer = np.zeros((shape[0]*scale, shape[1]*scale), np.uint8)
    polygon = np.rint((absolute+.5)*scale-.5).astype(np.int32)
    cv2.fillPoly(layer, [polygon], 255, lineType=cv2.LINE_8)
    return cv2.resize(layer, shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)/255.


def ramp(values, low, high):
    unit = np.clip((values-low)/(high-low), 0., 1.)
    return unit*unit*(3.-2.*unit)


def band_outside(core, outer, inner):
    distance = cv2.distanceTransform((core < .50).astype(np.uint8), cv2.DIST_L2, 5)
    return ramp(distance, .45, inner)*(1.-ramp(distance, outer-.75, outer))


def mask_frame(frame, index, box, car, wheel, mirror=None):
    shape = car.shape
    x, y = local_grid(shape, box)
    car = car > 0
    wheel = wheel > 0
    luminance = (frame.astype(np.float32) @ LUMA)/255.
    near = polygon_alpha(interpolate(NEAR,index), shape,box)
    far = polygon_alpha(interpolate(FAR,index), shape,box)
    lamp_core = np.maximum(near,far) * car
    rings = np.maximum(band_outside(near,4.35,1.08),
                       .78*band_outside(far,2.65,1.28))
    # The near housing must never be reinterpreted as paint. Retain partial
    # lens/paint pixels and stop before dark wheel wells or the body silhouette.
    cabin = raster_poly(component(ANCHORS,0,index), shape,box)
    body_dist = cv2.distanceTransform(car.astype(np.uint8),cv2.DIST_L2,5)
    lamp_paint = (rings*ramp(luminance,.19,.36)*ramp(body_dist,.75,2.) *
                  (~(lamp_core>0)&~wheel&~cabin&car))
    seam = interpolate(SEAM,index)
    center = np.interp(x, seam[:,0], seam[:,1])
    dist = (y-center)*(box[3]-box[1])
    weight = ramp(dist,.35,1.55)*(1.-ramp(dist,5.,7.5))
    ends = ramp(x,seam[0,0],seam[0,0]+.025)*(1.-ramp(x,seam[-1,0]-.025,seam[-1,0]-.002))
    mirror_x = component(ANCHORS,5,index)[0]
    # At this angle the base falls between the dark lower window seam and the
    # shoulder. Leave it out rather than allow the window pass to paint it.
    mirror_clearance = ramp(abs(x-mirror_x),.052,.090)
    if mirror is not None:
        shell, stem = mirror
        # Release the wide approximate mirror gap only as the traced cap
        # comes into view. Its narrow physical base remains protected.
        visible = ramp(index, 17, 48)
        traced_clearance = 1.-np.maximum(ramp(stem,.04,.36),ramp(shell,.07,.48))
        mirror_clearance = (1.-visible)*mirror_clearance + visible*traced_clearance
    window_paint = (weight*ends*mirror_clearance*ramp(luminance,.18,.32) *
                    (car & ~wheel & (lamp_core==0)))
    # Keep existing glass/trim protection until there is positive paint-side
    # evidence. Paint strengths can override only that explicitly traced band.
    window_core = cabin & car & (window_paint < .21)
    window_paint *= ~window_core
    return dict(lamp_core=lamp_core, lamp_paint=lamp_paint,
                window_core=window_core, window_paint=window_paint)


def masks(frames, boxes, parts, edges, mirror=None):
    if frames.shape != (144, 256, 384, 3):
        raise ValueError("Lamp and window tracing applies to the frozen 144-frame master")
    rows = [mask_frame(frame, index, box, car,wheel,
                       (mirror[0][index], mirror[1][index]) if mirror is not None else None)
            for index,(frame,box,car,wheel) in enumerate(
                zip(frames,boxes,parts["car"],edges["wheel_core"],strict=True))]
    return {key:np.stack([row[key] for row in rows]).astype(np.float32)
            for key in rows[0]}


def chart(frames, boxes, arrays, out):
    picks = (16,64,112,134)
    label = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 20)
    canvas = Image.new('RGB',(1200,684),'#101b24')
    draw = ImageDraw.Draw(canvas)
    draw.text((15,10),'母版关键帧：青色为保留的灯罩与窗，橙色为可修的喷漆侧',font=label,fill='white')
    for row,index in enumerate(picks):
        left,top,right,bottom = boxes[index]
        w,h = right-left,bottom-top
        base = frames[index]
        for col,(major,sub) in enumerate((('lamp',(.52,.32,1.,.64)),('window',(.13,-.03,.77,.39)))):
            x1,x2 = (int(left+w*t) for t in (sub[0],sub[2]))
            y1,y2 = (int(top+h*t) for t in (sub[1],sub[3]))
            if major == 'lamp' and index <= 16:
                x1 = int(left+.35*w)
            alpha_core = arrays[major+'_core'][index][...,None]*.45
            alpha_paint = arrays[major+'_paint'][index][...,None]*.75
            marked = base*(1.-alpha_core-alpha_paint) + np.array([80,210,235])*alpha_core + np.array([255,133,50])*alpha_paint
            crop = Image.fromarray(np.rint(marked[y1:y2,x1:x2]).astype(np.uint8))
            crop = crop.resize((560,122),Image.Resampling.LANCZOS)
            x,y = 20+col*600,68+154*row
            draw.text((x,y-24),f'{index/24:.2f} 秒  '+('前灯附近' if col==0 else '窗线附近'),font=label,fill='white')
            canvas.paste(crop,(x,y))
    canvas.save(out,quality=94,subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--mirror',type=Path,help='Confirmed mirror cap and stem mattes')
    args = parser.parse_args()
    master = FRESH/'sources/master.mp4'
    annotations = json.loads(TRACK.read_text())
    if digest(master) != MASTER_SHA256 or annotations['h3_master_sha256'] != MASTER_SHA256:
        raise ValueError("Reference annotations do not match master")
    frames = read_rgb(master)
    boxes = [entry['track_box'] for entry in annotations['frame_observations']]
    mirror = None
    if args.mirror:
        with np.load(args.mirror,allow_pickle=False) as mask:
            mirror = (mask['mirror_paint'],mask['mirror_core'])
    with np.load(FRESH/'paint-retake/parts-masks.npz',allow_pickle=False) as parts, np.load(
          FRESH/'paint-retake/edge-masks.npz',allow_pickle=False) as edges:
        refined = masks(frames,boxes,parts,edges,mirror)
    args.out.mkdir(parents=True,exist_ok=True)
    output = args.out/'lamp-window.npz'
    np.savez_compressed(output, **{key: np.rint(value*255).astype(np.uint8)
                                   for key,value in refined.items()})
    median = {key:float(np.median((value>.15).sum(axis=(1,2)))) for key,value in refined.items()}
    for part in ("lamp", "window"):
        assert not np.any((refined[part+'_core']>0)&(refined[part+'_paint']>0))
    receipt = dict(master_sha256=MASTER_SHA256,keyframes=KEYS,median_weighted_pixels=median,
                   frames=len(frames),support_sha256=digest(output),
                   confirmed_mirror_guard=bool(args.mirror))
    dump(args.out/'lamp-window.json',receipt)
    chart(frames,boxes,refined,args.out/'lamp-window.jpg')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__ == '__main__':
    main()
