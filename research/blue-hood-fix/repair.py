"""Stabilize the blue hood via a same-shot latent difference and HQ source composition."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "research/paint-retake"), str(REPO / "research/fresh100")]
from edit_batch import (FRAME_COUNT, MASTER_SHA256, digest, dump, latent_mask, projection,
                        read_latent, read_rgb, save_latent, vae_job, weight_guard, write_reference)
from quality import PROTOCOL, frame_boxes, read
from retain import encode, restored_frames
from retake import flow_maps

FRESH = REPO / ".runtime/fresh100"
PREVIOUS = REPO / ".runtime/paint-retake"
WORK = REPO / ".runtime/blue-hood-fix"
OLD_HQ = PREVIOUS / "hq-presentation/delivery/variants/variant-002.mp4"
# Frozen prior readout before this experiment. The reported focal event is
# n113/n114. Other centers are smaller instances of the same local behavior.
HOOD_CENTERS = (37, 50, 51, 88, 89, 104, 113, 114, 122, 132, 133)


def activation_window(centers, radius):
    dist = np.min(abs(np.arange(FRAME_COUNT)[:, None] - np.asarray(centers)[None, :]), axis=1)
    return np.where(dist < radius, (.5 + .5*np.cos(np.pi*dist/radius)), 0).astype(np.float32)


def hood_matte(boxes, guard, padding, blur):
    mats = []
    for (x0,y0,x1,y1), protect in zip(boxes,guard,strict=True):
        im=Image.new("L",(384,256))
        ImageDraw.Draw(im).rounded_rectangle((x0-padding,y0-padding,x1+padding,y1+padding),4,fill=255)
        soft=np.asarray(im.filter(ImageFilter.GaussianBlur(blur)),dtype=np.float32)/255
        mats.append(soft*(1-np.clip(protect*2.3,0,1)))
    return np.asarray(mats)


def registered_reference(master, previous, matte, active):
    """Smooth only the blue color residual after motion registration."""
    flows=flow_maps(master)
    delta=previous.astype(np.float32)-master
    for _ in range(3):
        result=delta.copy()
        for i in range(FRAME_COUNT):
            total=.44*delta[i]
            weight=np.full(delta.shape[1:3],.44,dtype=np.float32)
            for j in (i-1,i+1):
                if not 0<=j<FRAME_COUNT:
                    continue
                x,y,valid=flows[i,j]
                registered=cv2.remap(delta[j],x,y,cv2.INTER_LINEAR)
                coverage=cv2.remap(matte[j],x,y,cv2.INTER_LINEAR)
                overlap=valid*np.minimum(matte[i],coverage)
                total+=overlap[...,None]*registered
                weight+=overlap
            result[i]=total/weight[...,None]
        delta=result
    alpha=matte*active[:,None,None]
    return np.rint(np.clip(previous+1.13*alpha[...,None]*(master+delta-previous),0,255)).astype(np.uint8)


def encode_basis(path, pixels, worker):
    path.mkdir(parents=True,exist_ok=True)
    ref=path/"reference.mp4"
    write_reference(ref,pixels)
    code,receipt=vae_job("encode",ref,path,worker)
    return read_latent(code),receipt


def verify_sources(master, raw, prior_latent):
    hq=read(HERE.parent/"paint-retake/quality-hypit-hq.json")["colors"]["blue"]["after"]["media"]["file_sha256"]
    receipts=read(PREVIOUS/"blue-mixed/decode.json")
    if digest(master)!=MASTER_SHA256 or digest(OLD_HQ)!=hq:
        raise ValueError("The frozen master or prior HQ comparison changed")
    if digest(raw)!=receipts["output_sha256"] or digest(prior_latent)!=receipts["input_sha256"]:
        raise ValueError("The earlier blue latent/decode do not match their graph")
    return hq


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--out",type=Path,default=WORK/"reproduced")
    args=p.parse_args()
    work,out=args.work.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    master=FRESH/"sources/master.mp4"
    old_video=PREVIOUS/"blue-mixed/hero.mp4"
    prior_latent=PREVIOUS/"blue-mixed/edited.latent"
    before=verify_sources(master,old_video,prior_latent)
    master_rgb,old_rgb=read_rgb(master),read_rgb(old_video)
    latent=read_latent(prior_latent)
    masks=FRESH/"paint-retake"
    edges_file,parts_file=masks/"edge-masks.npz",masks/"parts-masks.npz"
    with np.load(edges_file,allow_pickle=False) as edges,np.load(parts_file,allow_pickle=False) as parts:
        guard=edges["guard"].astype(np.float32)/255
        body=parts["car"]
        cores=np.maximum(parts["glass"],edges["wheel_core"])
    boxes=frame_boxes(read(PROTOCOL))["hood"]
    support=hood_matte(boxes,guard,3,2.0)
    active=activation_window(HOOD_CENTERS,5)
    current,reference_receipt=encode_basis(work/"observed",old_rgb,2)
    target=registered_reference(master_rgb,old_rgb,support,active)
    new,encoded=encode_basis(work/"full-hood",target,3)
    region=np.clip(2.5*latent_mask(support),0,1)
    taper=latent_mask(np.broadcast_to(active[:,None,None],support.shape))
    edit=latent+1.5*region*np.sqrt(taper)*(new-current)
    equivalent,effect=weight_guard(edit,latent,latent_mask(guard)*np.sqrt(taper),projection(PREVIOUS/"tight"))
    if effect["rank"]!=1 or effect["equivalence_abs_max"]>1e-5:
        raise ValueError("The isolated VAE projection was not exercised")
    case=work/"full-hood"
    written=case/"edited.latent"
    save_latent(written,equivalent)
    raw,decoded=vae_job("decode",written,case,3)
    if digest(written)!=decoded["input_sha256"] or digest(raw)!=decoded["output_sha256"]:
        raise ValueError("Decoded VAE output does not match the graph receipt")
    # Rebuild the *pre-encoding* previous picture from the pristine master
    # and the prior VAE decode. Do not re-encode the old compressed HQ MP4 as
    # the visual base. Outside the current matte stays exactly equal here.
    base_rgb,_=restored_frames(master_rgb,old_rgb,body,cores)
    distance=np.min(abs(np.arange(144)[:,None]-np.asarray(HOOD_CENTERS)[None,:]),axis=1)
    temporal=np.where(distance<5,np.sqrt(.5+.5*np.cos(np.pi*distance/5)),0)
    final_matte=hood_matte(boxes,guard,4,2.2)*np.sqrt(temporal)[:,None,None]
    raw_change=read_rgb(raw).astype(np.float32)-old_rgb
    new_rgb=np.rint(np.clip(base_rgb+final_matte[...,None]*raw_change,0,255)).astype(np.uint8)
    changed=np.any(new_rgb!=base_rgb,axis=-1)
    assert not np.any(changed & (final_matte==0))
    frame_ids=np.flatnonzero(changed.any(axis=(1,2))).tolist()
    assert {113,114} <= set(frame_ids)
    output=out/"blue.mp4"
    encode(output,new_rgb)
    dump(out/"lineage.json",{"master_sha256":MASTER_SHA256,"before_hq_sha256":before,
         "source_vae_latent_sha256":digest(prior_latent),"prior_decode_sha256":digest(old_video),
         "hood_centers_zero_based":HOOD_CENTERS,"edge_mask_sha256":digest(edges_file),
         "parts_mask_sha256":digest(parts_file),"new_t2v_calls":0,"reference_encode":reference_receipt,
         "target_encode":encoded,"decode":decoded,"weight_intervention":effect,
         "changed_frames_before_h264":frame_ids,"changed_pixels_outside_feather":int(np.count_nonzero(changed & (final_matte==0))),
         "scope":"registered same-master temporal color reference; local real VAE difference; intact pre-encode sources outside the hood",
         "output_sha256":digest(output)})
    print("Blue composed from the new original-H3 VAE output",digest(output),flush=True)


if __name__=="__main__":
    main()
