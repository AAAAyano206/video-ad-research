"""Polish the remaining red reflection edges, preserving the accepted forest core."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from forest import HERE, OUT, STUDY, LUMA, FRAMES, WIDTH, HEIGHT, digest, demand_hash, stage, read, delivery, metrics, numeric_gate, smooth, present

CORE=OUT/"frozen-recovery"
SPEC=json.loads((HERE/"edge-protocol.json").read_text())
ROOF=json.loads((HERE/"roof-protocol.json").read_text())
EVIDENCE=HERE/"evidence"
CORE_REPORT=EVIDENCE/"forest-receipt.json"
MASTER=CORE/"normalized-source-master.mp4"


def red_component(pic):
    p=pic.astype(np.float32)
    return p[...,0]-np.maximum(p[...,1],p[...,2])


def mark_edges(source, alpha, guard, roof_refined=False):
    yy,xx=np.mgrid[:HEIGHT,:WIDTH]
    clock=np.arange(FRAMES)
    traces={name:np.interp(clock, STUDY["frames"], STUDY[name])
            for name in ("nose_x","front_wheel_x","rear_wheel_x","wheel_y")}
    points=np.array([[-289,133],[-265,124],[-243,118],[-220,115],[-198,114],
                     [-177,118],[-156,124],[-135,135],[-117,145]],np.float32)
    observed=np.asarray(ROOF["arc_x_y"],np.float32)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    marks={k:np.zeros(alpha.shape,bool) for k in SPEC["zone_frame_start"]}
    all_protect=np.zeros(alpha.shape,bool)
    red=red_component(source)
    for i in clock:
        nose=traces["nose_x"][i]
        fw,rw,wy=(traces[name][i] for name in ("front_wheel_x","rear_wheel_x","wheel_y"))
        relative=xx-nose
        wheel_shape=(((xx-fw)/29.)**2+((yy-wy)/31.)**2<=1.04)|(((xx-rw)/30.)**2+((yy-wy)/30.)**2<=1.04)
        mirror=(relative>=-174)&(relative<=-131)&(yy>=137)&(yy<=167)
        head_glass=(relative>=-83)&(relative<=-9)&(yy>=148)&(yy<=184)
        rear_lens=(relative>=-359)&(relative<=-316)&(yy>=141)&(yy<=190)
        frontage=(relative>=-47)&(relative<=-2)&(yy>=184)&(yy<=211)
        excluded=(guard[i]>=.35)|wheel_shape|mirror|head_glass|rear_lens|frontage
        # An edge must touch the earlier actual paint footprint. The footprint
        # cannot expand beyond 6 pixels, and explicit contours limit red porch.
        near=cv2.dilate(np.uint8(alpha[i]>.48),kernel).astype(bool)
        red_source=(red[i]>=15.)&((source[i]@LUMA)>=18.)
        all_protect[i]=excluded|~near
        valid=near&red_source&~excluded
        arc=np.interp(relative,points[:,0],points[:,1])
        roof=(relative>=points[0,0])&(relative<=points[-1,0])&(np.abs(yy-arc)<=4.25)&(yy<=151)
        if roof_refined:
            shifted=relative+.62*(nose-fw-67.)
            fitted=np.interp(shifted,observed[:,0],observed[:,1])
            more=(shifted>=observed[0,0])&(shifted<=observed[-1,0])&(np.abs(yy-fitted)<=ROOF["radius_px"])
            source_rim=near&~excluded&(red[i]>=ROOF["paint_source_red_min"])&((source[i]@LUMA)>=ROOF["paint_source_luma_min"])
        else:
            source_rim=np.zeros(valid.shape,bool)
        # The rocker begins outside each tire, contains only the painted
        # vertical edge, and never reaches the asphalt beneath the wheels.
        rocker=(xx>=rw+33)&(xx<=fw-33)&(yy>=207)&(yy<=222)
        # The bumper's low lip is isolated from the grille and lamp housings.
        bumper=(relative>=-44)&(relative<=-2)&(yy>=211)&(yy<=223)
        for name,zone in (("roof",roof),("rocker",rocker),("bumper",bumper)):
            if i>=SPEC["zone_frame_start"][name]:
                marks[name][i]=valid&zone
                if name=="roof" and roof_refined:
                    marks[name][i]|=more&source_rim
    # Each pixel enters at most one independent physical zone.
    for a,b in (("roof","rocker"),("roof","bumper"),("rocker","bumper")):
        if np.any(marks[a]&marks[b]):
            raise ValueError("Independently declared edge bands overlap")
    return marks, all_protect


def refine(source, original, zones, protected):
    total=np.logical_or.reduce(list(zones.values()))
    residual=red_component(original)
    # Use the visible red diagnostic only to dose the modification within the
    # frozen geometrical supports. The same edge-pixel gate is scored for A/B.
    dosage=smooth(residual,-3.,13.)*total
    repaired=original.copy()
    for i in range(FRAMES):
        value=original[i].astype(np.float32)
        y=value@LUMA
        # Continue nearby cool paint through the edge by preserving the input
        # light exactly while adding a gently brightness-dependent chroma.
        br=16.+15.*smooth(y,26.,108.)
        gr=.28*br
        start=y-LUMA[1]*gr-LUMA[2]*br
        target=np.stack((start,start+gr,start+br),axis=-1)
        delta=(target-value)*dosage[i,...,None]
        room=np.where(delta>=0.,np.maximum(249.-value,0.),value)
        scale=np.minimum(1.,np.min(room/np.maximum(np.abs(delta),1.e-6),axis=-1))
        repaired[i]=np.rint(np.clip(value+delta*scale[...,None],0,255)).astype(np.uint8)
    changed=np.any(original!=repaired,axis=-1)
    if np.any(changed & (protected | ~total)):
        raise ValueError("Edge process changed outside declared fringe or entered protected optics")
    return repaired


def edge_gate(before, after, zones):
    a,b=[np.maximum(red_component(v)-5.,0.) for v in (before,after)]
    evidence={}
    for name,zone in zones.items():
        counts=zone.sum(axis=(1,2))
        eligible=counts>=8
        m=zone&eligible[:,None,None]
        scores=[round(float(v[m].mean()),6) for v in (a,b)]
        evidence[name]={"visible_frames":int(eligible.sum()),"paint_pixel_frames":int(m.sum()),
                       "reference_mean_red":scores[0],"output_mean_red":scores[1],
                       "relative_red_reduction":round(1-scores[1]/max(scores[0],.01),6)}
    joined=np.logical_or.reduce(list(zones.values()))
    value=round(1-float(b[joined].sum())/max(float(a[joined].sum()),.01),6)
    return {"per_zone":evidence,"total_red_energy_reduction":value,
            "reduction_gate":value>=SPEC["red_energy_total_reduction_min"],
            "all_zones_min_reduction_gate":all(v["relative_red_reduction"]>=SPEC["red_energy_min_each_zone_reduction"] for v in evidence.values()),
            "all_zones_visibility_gate":all(v["visible_frames"]>=SPEC["each_zone_min_visible_frames"] for v in evidence.values())}


def evidence_image(path, master, before, after, zones, edition):
    sheet=Image.new("RGB",(1392,1090),"#142432")
    draw=ImageDraw.Draw(sheet)
    font=present.font
    captions=("原 H3 母版","严格主体漆面版","窄边固定几何与去残红")
    draw.text((22,17),f"林间深钴蓝｜门槛通过后的边缘保真 {edition}",font=font(35,True),fill="white")
    for index,title in enumerate(captions):
        draw.text((20+460*index,76),title,font=font(26,True),fill="#bbd2da")
    for row,frame in enumerate((48,80,132)):
        yy=126+row*304
        for col,p in enumerate((master,before,after)):
            im=Image.fromarray(p[frame]).resize((436,291),Image.Resampling.LANCZOS)
            sheet.paste(im,(20+460*col,yy))
            draw.rounded_rectangle((26+460*col,yy+6,119+460*col,yy+35),5,fill="#142432")
            draw.text((34+460*col,yy+7),f"{frame/24:.2f} 秒",font=font(19),fill="white")
    draw.text((21,1048),"重点观察车顶窗沿、前杠下沿和轮间侧裙。镜壳、玻璃、轮胎与路面冻结。",
              font=font(21),fill="#bbd2da")
    sheet.save(path,quality=94,subsampling=0)


def run(label, publish, roof_refined=False):
    start=time.monotonic()
    master,_,guide,alpha,guard,_=stage()
    old=json.loads(CORE_REPORT.read_text())
    key=old["actual_hypit_receipt"]["variants"][-1]
    old_raw=CORE/"raw/variant-002.mp4"
    demand_hash(old_raw,key["source_sha256"])
    old_final=CORE/"delivery/variants/variant-002.mp4"
    demand_hash(old_final,key["file_sha256"])
    zones,protect=mark_edges(master,alpha,guard,roof_refined)
    before=read(old_raw)
    fixed=refine(master,before,zones,protect)
    path=OUT/label
    stage_rgb=read(old_final)
    clips,ledger=delivery(MASTER,[before,fixed],path,SPEC["hypit_crf"])
    plate,reissue,final=[read(clip) for clip in clips]
    if not np.array_equal(stage_rgb,reissue):
        raise ValueError("Same-profile edge A/B did not reissue the exact prior candidate picture")
    fresh=metrics(plate,final,guide,alpha,guard)
    core=numeric_gate(fresh)
    changes=np.any(before!=fixed,axis=-1)
    edge=edge_gate(reissue,final,zones)
    control=edge_gate(reissue,reissue,zones)
    if control["reduction_gate"] or control["all_zones_min_reduction_gate"]:
        raise ValueError("Unchanged control unexpectedly improved against itself")
    evidence={"strict_pass":all(core.values()) and all(edge[name] for name in (
                  "reduction_gate","all_zones_min_reduction_gate","all_zones_visibility_gate")),
              "same_frozen_original_gates":core,"same_frozen_core_measurements":fresh,
              "edge_results":edge,"zero_edit_negative":control,
              "tracked_refined_roof_arc":roof_refined,
              "roof_arc_protocol_sha256":digest(HERE/"roof-protocol.json") if roof_refined else None,
              "new_modelarts_calls":0,"new_npu_calls":0,"actual_hypit_receipt":ledger,
              "protocol_sha256":digest(HERE/"edge-protocol.json"),"forest_rubric_sha256":digest(HERE/"forest.json"),
              "source_earlier_actual_sha256":digest(old_final),
              "actual_edge_changed_pixels":int(changes.sum()),
              "preencode_outside_declared_band_changed":int(np.count_nonzero(changes&~np.logical_or.reduce(list(zones.values())))),
              "preencode_changed_protected_pixels":int(np.count_nonzero(changes&protect)),
              "maximum_target_rgb_edge_luma_delta":float(np.max(np.abs((fixed.astype(np.int16)-before.astype(np.int16))@LUMA))),
              "total_local_s":round(time.monotonic()-start,3)}
    report=path/"edge-receipt.json"
    report.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")
    if publish and not evidence["strict_pass"]:
        raise ValueError(f"An edge requirement remains unsatisfied. See {report}")
    evidence_image(path/"edge-compare.jpg",plate,reissue,final,zones,"A/B")
    if publish:
        for src,dst in ((clips[1],"forest-edge-before.mp4"),(clips[2],"forest-edge-after.mp4"),
                        (report,"forest-edge-receipt.json"),(path/"edge-compare.jpg","forest-edge-compare.jpg")):
            shutil.copyfile(src,EVIDENCE/dst)
    print(json.dumps({k:evidence[k] for k in ("strict_pass","same_frozen_original_gates","edge_results","actual_edge_changed_pixels")},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--publish",action="store_true")
    parser.add_argument("--roof-arc",action="store_true")
    args=parser.parse_args()
    run(args.label,args.publish,args.roof_arc)
