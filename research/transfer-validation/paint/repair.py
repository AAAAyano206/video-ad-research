"""Test a matched encoding branch and a motion-consistent paint-color fallback."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import subprocess
import time

import cv2
import numpy as np

from forest import (ROOT, HERE, OUT, MOTHER, REFERENCE, STUDY, digest, demand_hash, stage, board,
                    read, write, delivery, metrics, numeric_gate, LUMA, FRAMES)

FIRST = OUT / "strict-final"
EVIDENCE = HERE / "evidence"
# A modest blue/red movement with enough green headroom to keep cobalt within the target direction.
DIRECTION = np.array([-.55, .08, .45], np.float32)
DIRECTION -= DIRECTION @ LUMA


def pcm(path):
    return subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",path,"-map","0:a:0",
                                    "-c:a","pcm_s16le","-ar","48000","-ac","2","-f","s16le","-"],timeout=25)


def normalized_master(path, source):
    picture=path.with_name("master-picture.mp4")
    write(picture,source)
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",picture,"-i",MOTHER,
                    "-map","0:v:0","-map","1:a:0","-c","copy",path],timeout=35,check=True)
    if not np.array_equal(source,read(path)) or pcm(path)!=pcm(MOTHER):
        raise ValueError("RGB normalization changed original mother frames or PCM")


def anchor_newly_visible(picture, source, guide, alpha, guard):
    """Use the aligned guide when a newly visible patch has little temporal history."""
    measurements=(alpha>=.42)&(guard<.35)
    count=measurements.sum(axis=(1,2))
    visible=np.clip((count-250.)/(950.-250.),0.,1.)
    temporal_reliability=visible*visible*(3.-2.*visible)
    target_delta=guide.astype(np.float32)-picture
    pigment=target_delta-(target_delta@LUMA)[...,None]
    blending=.94*(1.-temporal_reliability)[:,None,None]*np.minimum(1.,alpha/.42)
    blending*=np.clip(1.-guard/.65,0.,1.)
    delta=pigment*blending[...,None]
    available=np.where(delta>=0.,np.maximum(249.-picture,0),picture)
    limiter=np.minimum(1.,np.min(available/np.maximum(np.abs(delta),1.e-6),axis=-1))
    fixed=np.rint(np.clip(picture+delta*limiter[...,None],0,255)).astype(np.uint8)
    if not np.array_equal(fixed[alpha==0],source[alpha==0]):
        raise ValueError("Newly visible paint anchor escaped the frozen support")
    return fixed,[int(i) for i in np.flatnonzero((count>=55)&(temporal_reliability<.99))]


def temporal(picture, source, guide, alpha, guard):
    src, out, desired=(x[...,2].astype(np.float32)-x[...,0] for x in (source,picture,guide))
    residual=out-desired
    core=(alpha>=.42)&(guard<.35)&((desired-src)>=9)
    centers=np.interp(np.arange(FRAMES),STUDY["frames"],STUDY["nose_x"])
    result=picture.copy()
    correction=[]
    max_drift=0.
    for frame in range(FRAMES):
        pts=core[frame]
        if pts.sum()<55:
            correction.append(0.)
            continue
        original=float(np.median(residual[frame][pts]))
        medians=[]
        reliability=[]
        for neighbor in range(max(0,frame-4),min(FRAMES,frame+5)):
            translation=np.float32([[1,0,centers[frame]-centers[neighbor]],[0,1,0]])
            matched=cv2.warpAffine(core[neighbor].astype(np.uint8),translation,pts.shape[::-1],
                                   flags=cv2.INTER_NEAREST).astype(bool)&pts
            if matched.sum()<38:
                continue
            layer=cv2.warpAffine(residual[neighbor],translation,pts.shape[::-1],flags=cv2.INTER_LINEAR)
            medians.append(float(np.median(layer[matched])))
            # An entering surface is better observed in its next tracked frames.
            size_fraction=min(1.,float(core[neighbor].sum())/1200.)
            same_surface=float(matched.sum())/float(pts.sum())
            proximity=np.exp(-.5*((neighbor-frame)/1.8)**2)
            reliability.append(size_fraction*same_surface*proximity)
        if not reliability:
            correction.append(0.)
            continue
        forecast=float(np.average(medians,weights=reliability))
        # Keep the locally measured residual when there is full motion overlap.
        # Around crop entry use a more confident matched sample of the same surface.
        change=np.clip(.94*(forecast-original),-48.,48.)
        gate=np.minimum(1.,alpha[frame]/.42)*np.clip(1.-guard[frame]/.65,0.,1.)
        rgb_shift=change*gate[...,None]*DIRECTION
        room=np.where(rgb_shift>=0,np.maximum(249.-picture[frame],0),picture[frame])
        factor=np.minimum(1.,np.min(room/np.maximum(np.abs(rgb_shift),1.e-6),axis=-1))
        new=np.rint(np.clip(picture[frame]+rgb_shift*factor[...,None],0,255)).astype(np.uint8)
        result[frame]=new
        max_drift=max(max_drift,float(np.max(np.abs((new.astype(np.float32)-picture[frame])@LUMA))))
        correction.append(round(float(change),4))
    if not np.array_equal(result[alpha==0],source[alpha==0]) or max_drift>.501:
        raise ValueError("Motion-aligned correction reached outside original paint or perceptual luma")
    return result,correction,max_drift


def spare_entry_jerk(picture, source, guide, alpha, guard):
    """At crop entry admit bounded curvature correction only with two visible neighbors."""
    src, out, wanted=(x[...,2].astype(np.float32)-x[...,0] for x in (source,picture,guide))
    core=(alpha>=.42)&(guard<.35)&((wanted-src)>=9)
    counts=core.sum(axis=(1,2))
    curve=np.array([float(np.median((out[i]-wanted[i])[zone])) if counts[i]>=55 else np.nan
                    for i,zone in enumerate(core)])
    fixed=picture.copy()
    receipts=[]
    for i in range(1,FRAMES-1):
        trio=curve[i-1:i+2]
        if counts[i]>=950 or not np.isfinite(trio).all():
            continue
        bend=.5*(trio[0]+trio[2])-trio[1]
        change=float(np.clip(.85*bend,-8.,8.)) if abs(bend)>=3. else 0.
        if not change:
            continue
        matte=np.minimum(1.,alpha[i]/.42)*np.clip(1.-guard[i]/.65,0.,1.)
        difference=change*matte[...,None]*DIRECTION
        margin=np.where(difference>=0.,np.maximum(249.-picture[i],0),picture[i])
        weight=np.minimum(1.,np.min(margin/np.maximum(np.abs(difference),1.e-6),axis=-1))
        fixed[i]=np.rint(np.clip(picture[i]+weight[...,None]*difference,0,255)).astype(np.uint8)
        receipts.append({"frame":i,"paint_pixels":int(counts[i]),"bounded_chroma_only_change":round(change,4)})
    if not np.array_equal(fixed[alpha==0],source[alpha==0]):
        raise ValueError("Crop-entry color correction escaped original paint support")
    return fixed,receipts


def run(crf, label, publish, new_surface=False):
    source,reference,target,alpha,guard,_=stage()
    trial=OUT/label
    trial.mkdir(exist_ok=False)
    frozen=json.loads((FIRST/"report.json").read_text())
    raw=FIRST/"raw/variant-002.mp4"
    demand_hash(raw,frozen["hypit_output_records"][2]["source_sha256"])
    picture=read(raw)
    seed,vis=(anchor_newly_visible(picture,source,target,alpha,guard) if new_surface else (picture,[]))
    fixed,delta,drift=temporal(seed,source,target,alpha,guard)
    fixed,entry=(spare_entry_jerk(fixed,source,target,alpha,guard) if new_surface else (fixed,[]))
    mother=trial/"normalized-source-master.mp4"
    normalized_master(mother,source)
    begin=time.monotonic()
    clips,ledger=delivery(mother,[picture,fixed],trial,crf)
    baseline,profile,render=[read(clip) for clip in clips]
    a,b=[metrics(baseline,c,target,alpha,guard) for c in (profile,render)]
    arms={"matched_codec_only":{"metrics":a,"strict":numeric_gate(a)},
          "matched_codec_and_tracked_color":{"metrics":b,"strict":numeric_gate(b)}}
    report={"frozen_attempt":frozen,
            "case":"same frozen forest 9208 full independent master and same isolated original H3 crop",
            "fixed_rubric_sha256":digest(HERE/"forest.json"),"same_actual_source_rgb_and_pcm":True,
            "normalized_master_sha256":digest(mother),"register_source_sha256":digest(MOTHER),
            "hypit_crf_both_arms_and_master":crf,"hypit_delivery_sha256":digest(trial/"delivery/delivery.json"),
            "native_stage_reused":True,"new_modelarts_calls_in_local_recovery":0,
            "local_delivery_wall_s":round(time.monotonic()-begin,3),
            "framewise_bounded_color_recovery":delta,"max_chromatic_luma_rounding_rgb":drift,
            "newly_visible_source_guide_frames":vis,
            "bounded_entry_color_corrections":entry,
            "outside_preencode_changed":0,"actual_hypit_receipt":ledger,"arms":arms}
    report["strict_pass"]=all(arms["matched_codec_and_tracked_color"]["strict"].values())
    board(trial/"comparison.jpg",baseline,target,alpha,guard,reference,(profile,render),
          ("仅同步编码", "同步编码与时间配准"))
    path=trial/"repair.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    if publish and not report["strict_pass"]:
        raise ValueError(f"Publication requires every frozen gate to pass: {path}")
    if publish:
        for source_file,target in [
                (FIRST/"report.json",EVIDENCE/"forest-first-receipt.json"),
                (FIRST/"delivery/variants/variant-002.mp4",EVIDENCE/"forest-first-candidate.mp4"),
                (FIRST/"delivery/variants/variant-001.mp4",EVIDENCE/"forest-native-crop-before.mp4"),
                (FIRST/"forest-compare.jpg",EVIDENCE/"forest-first-compare.jpg")]:
            if not target.exists():
                shutil.copyfile(source_file,target)
        for source_file,target in [
                (path,EVIDENCE/"forest-receipt.json"),(trial/"comparison.jpg",EVIDENCE/"forest-compare.jpg"),
                (clips[0],EVIDENCE/"forest-master.mp4"),(clips[1],EVIDENCE/"forest-codec-control.mp4"),
                (clips[2],EVIDENCE/"forest-cobalt-after.mp4")]:
            shutil.copyfile(source_file,target)
    for name,arm in arms.items():
        print(label,name,arm,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--crf",type=int,choices=(0,1,2),default=2)
    cli.add_argument("--publish",action="store_true")
    cli.add_argument("--new-surface",action="store_true")
    settings=cli.parse_args()
    run(settings.crf,settings.label,settings.publish,settings.new_surface)
