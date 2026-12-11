"""Derive a rear vehicle material partition from its observed parts and source pixels."""
from __future__ import annotations

import cv2
import numpy as np
from point_segmentation import refine
from rear_boundary import dilate, snap_contours, tracked_side


def chip(mask, r):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    return cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,kernel)>0


def delta_distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)


def component_masks(bitmap, minimum=10):
    n, names, stats, _=cv2.connectedComponentsWithStats(bitmap.astype(np.uint8))
    return [names==i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=minimum]


def lamp_from_source(parts, rgb, rear, side, scale):
    """Constrain each red emitter to an optical assembly and follow the glass edge."""
    car=parts["car"]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    chroma=lab[...,1].astype(np.float32)-128
    lightness=lab[...,0].astype(np.float32)
    approx=parts["rear_light"]&car
    rear_x,rear_y,rear_w,rear_h=cv2.boundingRect(rear.astype(np.uint8))
    h,w=car.shape
    side_margin=dilate(side,max(2,round(4*scale)))
    strong=(chroma>=22)&(lightness>=47)&car&~side_margin
    red_groups=component_masks(strong,max(5,round(8*scale)))
    optical=np.zeros_like(car)
    for red in red_groups:
        x,y,ww,hh=cv2.boundingRect(red.astype(np.uint8))
        top=y+.5*hh<rear_y+.24*rear_h and ww>1.75*hh and bool((red&dilate(rear,max(4,round(8*scale)))).any())
        main=rear_y+.79*rear_h<=y<.72*h and x+ww>=rear_x-.13*w and x<=rear_x+rear_w+.20*w
        if top or main:
            optical|=red
    result=optical.copy()
    for region in component_masks(approx,max(7,round(10*scale))):
        x,y,ww,hh=cv2.boundingRect(region.astype(np.uint8))
        seeds=optical & dilate(region,max(1,round(2*scale)))
        if not seeds.any():
            continue
        if y>.47*h and ww>.16*w:
            # Break long bumper-box detections at the two separate reflectors.
            near=np.zeros_like(region)
            for seed in component_masks(seeds,4):
                near|=dilate(seed,max(2,round(.64*hh)))
            region&=near
        if (region&side_margin).sum()>.28*region.sum() or y+.5*hh<rear_y+.52*rear_h:
            continue
        xx,yy,wide,tall=cv2.boundingRect((region|seeds).astype(np.uint8))
        rx=max(3,round(3.6*scale))
        ry=max(2,round(2.8*scale))
        st=np.s_[max(0,yy-ry):min(h,yy+tall+ry),max(0,xx-rx):min(w,xx+wide+rx)]
        inside=region[st]
        base_seed=seeds[st]&~side_margin[st]
        inner=(cv2.erode(inside.astype(np.uint8),np.ones((3,3),np.uint8))>0)
        # Dark and clear areas inside the modeled housing supply foreground
        # samples alongside the red emitter. Neighboring silver is background.
        aperture=(dilate(inside,rx)|dilate(base_seed,ry))&car[st]&~side_margin[st]
        samples=np.full(inside.shape,cv2.GC_BGD,np.uint8)
        samples[aperture]=cv2.GC_PR_BGD
        samples[inside]=cv2.GC_PR_FGD
        samples[inner|(base_seed&aperture)]=cv2.GC_FGD
        if np.any(samples==cv2.GC_FGD) and np.any(samples==cv2.GC_BGD):
            fg=np.zeros((1,65),np.float64)
            bg=fg.copy()
            cv2.grabCut(np.ascontiguousarray(lab[st]),samples,None,bg,fg,1,cv2.GC_INIT_WITH_MASK)
            cleaned=((samples==cv2.GC_PR_FGD)|(samples==cv2.GC_FGD))&aperture
            result[st]|=cleaned
        else:
            result[st]|=inside
    # At parts that lacked a detector box, the original red core is still
    # protected. Keep the halo soft in delivery rather than relabeling paint.
    return chip(result,1)&car


def window_from_source(rgb, car, rear, side, lamps, scale):
    """Find the dark seal and removable painted surround with ordered color profiles."""
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    glass=(snap_contours(lab,rear,max(2,round(4.1*scale)),lamps)
           |snap_contours(lab,side,max(2,round(3.6*scale)),lamps))&car&~lamps
    side_glass=glass&dilate(side,max(2,round(4*scale)))
    rear_glass=glass&~side_glass
    distance=delta_distance(glass)
    side_distance=delta_distance(side_glass)
    rear_distance=delta_distance(rear_glass)
    light=lab[...,0].astype(np.float32)
    red=lab[...,1].astype(np.float32)-128
    # Absolute black and local contrast both matter. A polarized dark reflection
    # on bodywork is insufficient unless it continues from the aperture.
    light_near=cv2.GaussianBlur(light,(0,0),3.8*scale)
    neutral=(abs(red)<17)
    side_ring=(side_distance<=max(7.,13.5*scale))&car&~(glass|lamps)
    dark=neutral & (light<np.maximum(62.,.76*light_near)) & (light<100)
    seal_side=((side_distance<=max(1.3,2.45*scale)) | (side_ring&dark)) & car & ~lamps
    connects=dilate(side_glass,2)
    for group in component_masks(seal_side,6):
        if not (group&connects).any():
            seal_side&=~group
    rear_band=(rear_distance<=max(2.1,3.15*scale)) & ((light+4<light_near)|(rear_distance<=max(1.5,2.15*scale)))
    seal=(seal_side|rear_band)&car&~(lamps|glass)
    # Paint follows the visible body surrounding the window, with the black
    # assembly excluded. This band only selects the narrow-surface color model.
    outer=(distance<=max(4.,7.2*scale)) & car
    metal=outer&~(lamps|glass|seal)
    return glass,seal,metal


def estimate_frame(frame, labels, rear, side):
    car=labels["car"]
    x,y,w,h=cv2.boundingRect(car.astype(np.uint8))
    region=np.s_[y:y+h,x:x+w]
    parts={k:v[region] for k,v in labels.items()}
    source=frame[region]
    scale=np.clip(h/195.,.55,1.55)
    roof=rear[region]
    sash=side[region]
    core=refine(frame,labels)
    lamps=lamp_from_source(parts,source,roof,sash,scale)
    prior=core["light"][region]
    # Preserve the model's lens lip where connected to an observed emitter.
    # The sidelights and rear lens groups can overlap neither a side window
    # nor its weather stripping.
    window_guard=dilate(sash,max(2,round(3.8*scale)))
    connected=np.zeros_like(lamps)
    for cluster in component_masks(prior & ~window_guard,4):
        if (cluster & dilate(lamps, max(2,round(3*scale)))).any():
            connected|=cluster
    lamps|=connected
    glass,seal,metal=window_from_source(source,parts["car"],roof,sash,lamps,scale)
    locked=lamps|glass|seal
    wheel=core["wheel"][region]&~locked
    hardware=core["hardware"][region]&~(locked|wheel)
    metal&=~(wheel|hardware)
    paint=parts["car"]&~(locked|metal|wheel|hardware)
    local={"paint":paint,"metal":metal,"glass":glass,"seal":seal,"light":lamps,"wheel":wheel,"hardware":hardware}
    full={k:np.zeros_like(car) for k in local}
    for k,v in local.items():
        full[k][region]=v
    return full


def material_partition(source, frames):
    dense={name:np.stack([parts[name] for parts in frames])
           for name in ("car","rear_glass","front_side","rear_side")}
    rear,side=tracked_side(source,dense)
    return [estimate_frame(image,labels,a,b) for image,labels,a,b in zip(source,frames,rear,side,strict=True)]
