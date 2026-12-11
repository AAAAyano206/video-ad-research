"""Refine one-click rear-view masks from source boundaries and tracked part semantics."""
from __future__ import annotations

import cv2
import numpy as np


def dilate(area, radius):
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    return cv2.dilate(area.astype(np.uint8), footprint) > 0


def tracked_side(source,dense):
    rear=dense["rear_glass"]
    side=np.stack((dense["front_side"],dense["rear_side"]),axis=-1)
    car=dense["car"]
    side&=(car&~rear)[...,None]
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in source]
    yy,xx=np.mgrid[:gray[0].shape[0],:gray[0].shape[1]].astype(np.float32)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow.setUseSpatialPropagation(True)
    observed=side.sum(axis=(1,2))>=45
    # Warp both side windows with the same frame-to-frame field. A missing
    # detection has no authority to erase the previously observed boundary.
    nearest=np.full(observed.shape,24)
    result=side.copy()
    for order in (range(len(gray)),range(len(gray)-1,-1,-1)):
        carried=np.zeros(side.shape[1:],np.float32)
        age=np.full(side.shape[-1],24)
        previous=None
        for i in order:
            age+=1
            missing=(age<24)&~observed[i]
            if missing.any() and previous is not None:
                shift=flow.calc(gray[i],gray[previous],None)
                warped=cv2.remap(carried,xx+shift[:,:,0],yy+shift[:,:,1],cv2.INTER_LINEAR)
                carried=(car[i]&~rear[i])[...,None]*warped
                for j in np.flatnonzero(missing&(age<nearest[i])):
                    result[i,...,j]=carried[...,j]>.36
                    nearest[i,j]=age[j]
            carried[...,observed[i]]=side[i,...,observed[i]].transpose(1,2,0)
            age[observed[i]]=0
            previous=i
    return rear,result.any(axis=-1)


def snap_contours(lab,mask,radius,exclude=None):
    """Move each supported border a short distance toward coherent image edges."""
    regions,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    out=np.zeros_like(mask,dtype=np.uint8)
    smooth=cv2.GaussianBlur(lab.astype(np.float32),(3,3),.70)
    offsets=np.arange(-radius,radius+1,dtype=np.float32)[None,:]
    for region in regions:
        if len(region)<14:
            continue
        xy=region[:,0,:].astype(np.float32)
        tangent=np.roll(xy,-4,axis=0)-np.roll(xy,4,axis=0)
        normal=np.column_stack((-tangent[:,1],tangent[:,0]))
        normal/=np.maximum(1,np.linalg.norm(normal,axis=1,keepdims=True))
        pos=xy[:,None,:]+normal[:,None,:]*offsets[...,None]
        grad=[]
        for delta in (-1.5,1.5):
            taps=pos+normal[:,None,:]*delta
            grad.append(cv2.remap(smooth,taps[...,0],taps[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
        diff=grad[1]-grad[0]
        contrast=np.minimum(30,np.sqrt(diff[...,0]**2+.6*np.sum(diff[...,1:]**2,axis=-1)))
        # At clipped frame edges there is no observed exterior sample.
        shape=np.array([lab.shape[1]-1,lab.shape[0]-1])
        valid=((pos>1)&(pos<shape-1)).all(axis=-1)
        if exclude is not None:
            valid&=cv2.remap(exclude.astype(np.uint8),pos[...,0],pos[...,1],cv2.INTER_NEAREST)==0
        score=np.where(valid,contrast,0)-2.5*np.abs(offsets)
        nearby=np.stack([np.roll(score,k,axis=0) for k in (-4,-2,0,2,4)]).mean(axis=0)
        best=(score*.35+nearby*.65).argmax(axis=1)
        shift=offsets[0,best]
        shift=np.stack([np.roll(shift,k) for k in (-3,-2,-1,0,1,2,3)]).mean(axis=0)
        revised=np.rint(xy+normal*shift[:,None]).astype(np.int32)
        cv2.fillPoly(out,[revised],1)
    return out>0
