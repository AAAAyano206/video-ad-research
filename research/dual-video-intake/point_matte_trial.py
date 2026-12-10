"""Compare a point-selected local segmentation with hand-drawn source masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

import point_segmentation as segmentation

HERE=Path(__file__).resolve().parent
LIB=runpy.run_path(str(HERE/"panel_light.py"))
PANELS,CASE,PAINT,FOREST=(LIB[k] for k in ("PANELS","CASE","PAINT","FOREST"))
ROOT=CASE["ROOT"]
WORK=ROOT/".runtime/external-point-matte"
SOURCE=WORK/"source.mp4"
W,H,N=(LIB[k] for k in ("W","H","COUNT"))
LUMA=LIB["LUMA"]
REFERENCE=HERE/"panel-light-results.json"
ANCHOR=18
MOMENTS=(0,18,36,60,84,112,143)
GROUPS=segmentation.GROUPS
COLORS={
    "paint":[47,224,118],"metal":[245,161,34],"glass":[56,141,236],
    "seal":[236,235,45],"light":[243,55,75],"wheel":[157,99,226],"hardware":[75,219,233],
}


def paint_profile():
    data=PAINT.load(REFERENCE)["reference"]
    palette=data["relative_red_low_high_and_blue_share"]
    paints=[]
    for s in ("sun","transition","shade"):
        d=np.array([palette[s][key] for key in LIB["PARTS"]],np.float32)
        paints.append([np.median(d,axis=0),d[0]])
    return np.asarray(paints),data["reference_frames_by_lighting"]


def mask_stack(frame_labels):
    return {name:np.stack([frame[name] for frame in frame_labels]) for name in GROUPS}


def polygon(polys):
    mask=np.zeros((H,W),np.uint8)
    for poly in polys:
        cv2.fillPoly(mask,[np.asarray(poly,np.int32)],1)
    return mask.astype(bool)


def manual_labels(source):
    data=PAINT.load(WORK/"manual.json")
    keyframes={}
    for index,entry in data.items():
        masks={k:polygon(value) for k,value in entry.items()}
        shell=masks["car"]
        masks["seal"]=masks.pop("seal_outer") & ~masks["glass"] & shell
        masks["metal"]=masks.pop("metal_outer") & ~(masks["glass"]|masks["seal"]) & shell
        masks["paint"]=shell & ~np.logical_or.reduce([masks[k] for k in GROUPS if k!="paint"])
        keyframes[int(index)]={name:masks[name] for name in GROUPS}
    return segmentation.optical_states(source,keyframes)


def draw_comparison(path,source,masks,names,indices=MOMENTS):
    tw,th=314,163
    canvas=Image.new("RGB",(tw*len(masks),(th+24)*len(indices)),"#102631")
    draw=ImageDraw.Draw(canvas)
    for row,i in enumerate(indices):
        frame=source[i]
        union=np.logical_or.reduce([scope["paint"][i]|scope["metal"][i]|scope["glass"][i] for scope in masks])
        x,y,w,h=cv2.boundingRect(union.astype(np.uint8))
        bounds=(max(0,x-14),max(0,y-16),min(W,x+w+12),min(H,y+h+14))
        for j,(scope,name) in enumerate(zip(masks,names,strict=True)):
            tint=frame.copy()
            for kind in GROUPS:
                area=scope[kind][i]
                tint[area]=np.rint(tint[area].astype(np.float32)*.53+.47*np.array(COLORS[kind])).astype(np.uint8)
            x,y=j*tw,row*(th+24)
            pic=Image.fromarray(tint).crop(bounds)
            pic.thumbnail((tw-5,th),Image.Resampling.LANCZOS)
            canvas.paste(pic,(x+(tw-pic.width)//2,y+24))
            draw.text((x+5,y+3),f"{name} | {i/24:.3f} s",fill="white")
    canvas.save(path,quality=95)


def auto_masks(source,point,stride,checkpoints):
    vehicle=segmentation.Model(checkpoints[0])
    parts=[segmentation.Model(p) for p in checkpoints[1:]]
    return segmentation.collect(source,point,ANCHOR,vehicle,parts,stride)


def prepare_masks(arm,point,interactive,stride,checkpoints):
    source=PANELS["read"](SOURCE)
    out=WORK/arm
    out.mkdir(exist_ok=True)
    user_wall=None
    if arm=="automatic":
        if interactive:
            path=WORK/"click-frame.png"
            Image.fromarray(source[ANCHOR]).save(path)
            choice=segmentation.click_in_browser(path,W,H)
            point=choice["point"]
            user_wall=choice["wall_seconds"]
        if point is None:
            raise ValueError("Choose one vehicle point")
    start=time.perf_counter()
    if arm=="automatic":
        frames,support=auto_masks(source,point,stride,checkpoints)
    else:
        frames,support=manual_labels(source),{}
    arrays=mask_stack(frames)
    finished=time.perf_counter()-start
    np.savez_compressed(out/"masks.npz",**arrays)
    if arm=="automatic":
        receipt={"point":list(point),"anchor_frame":ANCHOR,"input_points":1,
                 "point_wait_wall_s":user_wall,
                 "mask_model_and_tracking_wall_s":round(finished,3),
                 "key_detector_report":support,
                 "checkpoints":[{"name":p.name,"sha256":FOREST.digest(p)} for p in checkpoints]}
    else:
        clock=WORK/"manual-clock.json"
        receipt=PAINT.load(clock) if clock.is_file() else {}
        receipt["mask_tracking_wall_s"]=round(finished,3)
        receipt["annotation_keyframes"]=list(map(int,PAINT.load(WORK/"manual.json")))
    PAINT.save(out/"mask-receipt.json",receipt)
    empty={name:np.zeros((N,H,W),bool) for name in GROUPS}
    draw_comparison(out/"masks-review.jpg",source,(empty,arrays),("Camera",arm))
    print(arm, {k: round(float(np.median(v.sum((1,2)))),1) for k,v in arrays.items()},receipt["mask_model_and_tracking_wall_s" if arm=="automatic" else "mask_tracking_wall_s"],flush=True)


def guide(arm):
    source=PANELS["read"](SOURCE)
    out=WORK/arm
    with np.load(out/"masks.npz",allow_pickle=False) as z:
        paint=z["paint"]; metal=z["metal"]; lights=z["light"]
        protected=np.logical_or.reduce([z[key] for key in segmentation.PROTECTED])
    exposed=(paint|metal) & ~protected
    alpha=np.stack([LIB["SMOOTH"](cv2.distanceTransform(frame.astype(np.uint8),cv2.DIST_L2,5),.55,2.7) for frame in exposed])
    measure=np.stack((paint & (alpha>=.65),metal & (alpha>=.38)),axis=1)
    model,refs=paint_profile()

    def part_weights():
        for region in metal:
            soft=cv2.GaussianBlur(region.astype(np.float32),(5,5),.9)
            yield np.stack((1.-soft,soft),axis=-1)

    def vertical_field():
        yy=np.repeat(np.linspace(0,1,H,dtype=np.float32)[:,None],W,axis=1)
        yield from (yy for _ in range(N))

    # The same photographed clock is used for both treatment arms.
    # No H3 frame matching: color samples are pooled by state.
    guidance,lighting=LIB["guide_from_panels"](source,alpha,lights,measure,part_weights(),vertical_field(),model,
                                            sun_frames=slice(28,57),shade_frames=slice(91,117),fascia=(0,),
                                            narrow_metal=metal.astype(np.float32))
    small=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in guidance])
    FOREST.cropped_input(out/"guide.mp4",small)
    np.save(out/"guide.npy",guidance,allow_pickle=False)
    np.save(out/"alpha.npy",alpha.astype(np.float16),allow_pickle=False)
    PAINT.save(out/"guide-receipt.json",{"reference_frames_by_lighting":refs,"source_lighting":lighting.round(4).tolist()})
    print(f"{arm}: prepared source-conditioned guide",flush=True)


def native(arm):
    out=WORK/arm
    neutral=WORK/"neutral-encode/code.latent"
    FOREST.demand_hash(neutral,PAINT.load(neutral.with_name("receipt.json"))["output_sha256"])
    target,_=CASE["job"](out,"guide-encode","encode",out/"guide.mp4")
    alpha=np.load(out/"alpha.npy",allow_pickle=False).astype(np.float32)
    scale=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in alpha])
    FOREST.OUT=out
    edited,rank=FOREST.fit_code(neutral,target,FOREST.cut(scale,pad=True))
    PAINT.save(out/"rank3.json",rank)
    CASE["job"](out,"edited-decode","decode",edited)


def prepare_neutral():
    source=PANELS["read"](SOURCE)
    reduced=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in source])
    neutral=WORK/"neutral.mp4"
    FOREST.cropped_input(neutral,reduced)
    latent,_=CASE["job"](WORK,"neutral-encode","encode",neutral)
    CASE["job"](WORK,"neutral-decode","decode",latent)


def finish(arm):
    out=WORK/arm
    shutil.copy2(SOURCE,out/"source.mp4")
    source=PANELS["read"](SOURCE)
    guide_frame=np.load(out/"guide.npy",mmap_mode="r",allow_pickle=False)
    alpha=np.load(out/"alpha.npy",allow_pickle=False).astype(np.float32)
    neutral=FOREST.from_cpu(WORK/"neutral-decode/hero.mp4").astype(np.float32)
    decoded=FOREST.from_cpu(out/"edited-decode/hero.mp4").astype(np.float32)
    result,disabled,gain=PANELS["compose"](source,guide_frame,alpha,decoded-neutral)
    with np.load(out/"masks.npz",allow_pickle=False) as z:
        guards={k:z[k] for k in segmentation.PROTECTED}
        eligible={k:z[k] for k in ("paint","metal")}
    for mask in (alpha==0,*guards.values()):
        if not np.array_equal(result[mask],source[mask]):
            raise ValueError("Protected pixels differ before final codec")
    name=f"rear-point-{arm}.mp4"
    path,receipt=PANELS["deliver"](result,out,name,SOURCE)
    after=PANELS["read"](path)
    optics=LIB["MATERIAL"]["boundary_readback"](source,source,after,guards)
    side=runpy.run_path(str(HERE/"side_transfer.py"))
    readings={k:side["region_readback"](source,after,disabled,mask&(alpha>=.40)) for k,mask in eligible.items()}
    palette=PAINT.load(out/"guide-receipt.json")
    PAINT.save(out/"export-receipt.json",{"hypit":receipt,"gain":gain,
                                        "protection":optics,"color":readings,"guide":palette,
                                        "rank3":PAINT.load(out/"rank3.json"),
                                        "vae_jobs":{key:PAINT.load(out/key/"receipt.json") for key in ("guide-encode","edited-decode")}})
    print(arm,readings,optics,flush=True)


def scores(auto,manual):
    table={}
    for key in GROUPS:
        candidate,truth=auto[key],manual[key]
        shared=(candidate & truth).sum(axis=(1,2))
        candidate_count=candidate.sum(axis=(1,2))
        truth_count=truth.sum(axis=(1,2))
        union=candidate_count+truth_count-shared
        seen=union>0
        iou=shared[seen]/union[seen]
        table[key]={
            "median_iou":round(float(np.median(iou)),4),
            "anchor_iou":[round(float(shared[i]/max(union[i],1)),4) for i in (0,36,60,84,112,143)],
            "precision":round(float(shared.sum()/max(candidate_count.sum(),1)),4),
            "recall":round(float(shared.sum()/max(truth_count.sum(),1)),4),
        }
    auto_paint=auto["paint"]|auto["metal"]
    for key in segmentation.PROTECTED:
        raw=manual[key]
        inner=np.stack([cv2.erode(shape.astype(np.uint8),np.ones((5,5),np.uint8))>0 for shape in raw])
        total=inner.sum(axis=(1,2))
        observed=total>0
        touched=(inner&auto_paint).sum(axis=(1,2))
        table[key]["reference_core_intersection_p50"]=(
            round(float(np.median(touched[observed]/total[observed])),4) if observed.any() else None
        )
    return table


def frame_board(path,streams,names,indices,auto,manual,wide=314,tall=161):
    board=Image.new("RGB",(wide*len(streams),(tall+22)*len(indices)),"#102631")
    draw=ImageDraw.Draw(board)
    supports=(auto["paint"]|auto["glass"]|auto["wheel"]|manual["paint"]|manual["glass"])
    for row,i in enumerate(indices):
        x,y,w,h=cv2.boundingRect(supports[i].astype(np.uint8))
        crop=(max(0,x-15),max(0,y-17),min(W,x+w+15),min(H,y+h+13))
        for col,(clip,name) in enumerate(zip(streams,names,strict=True)):
            ix,iy=col*wide,row*(tall+22)
            photo=Image.fromarray(clip[i]).crop(crop)
            photo.thumbnail((wide-5,tall),Image.Resampling.LANCZOS)
            board.paste(photo,(ix+(wide-photo.width)//2,iy+22))
            draw.text((ix+5,iy+4),f"{name} | {i/24:.3f}s",fill="white")
    board.save(path,quality=95)


def review():
    source=PANELS["read"](SOURCE)
    automatic=PANELS["read"](WORK/"automatic/rear-point-automatic.mp4")
    manual=PANELS["read"](WORK/"manual/rear-point-manual.mp4")
    with np.load(WORK/"automatic/masks.npz",allow_pickle=False) as a,np.load(WORK/"manual/masks.npz",allow_pickle=False) as b:
        a_masks={k:a[k] for k in GROUPS}
        b_masks={k:b[k] for k in GROUPS}
    images=(source,manual,automatic)
    names=("Camera source","Manual tracing","One point")
    frame_board(WORK/"rear-point-detail.jpg",images,names,MOMENTS,a_masks,b_masks)
    blank={name:np.zeros((N,H,W),bool) for name in GROUPS}
    draw_comparison(WORK/"rear-point-masks.jpg",source,(blank,b_masks,a_masks),
                    ("Camera source","Manual tracing","One point"))
    for k in range(4):
        stamps=tuple(range(k*36,(k+1)*36,3))
        frame_board(WORK/f"review-{k}.jpg",images,names,stamps,a_masks,b_masks,249,132)
    timing=PAINT.load(WORK/"manual/mask-receipt.json")
    automatic_timing=PAINT.load(WORK/"automatic/mask-receipt.json")
    measured_click=WORK/"point-click-receipt.json"
    if measured_click.is_file():
        automatic_timing["browser"]=PAINT.load(measured_click)
        click_time=automatic_timing["browser"]["browser_point_to_ack_seconds"]
    else:
        click_time=automatic_timing["point_wait_wall_s"]
    auto_wall=automatic_timing["mask_model_and_tracking_wall_s"]
    automatic_wall=auto_wall+click_time if click_time is not None else None
    manual_wall=None
    if "wall_start_epoch" in timing and "wall_stop_epoch" in timing:
        manual_wall=timing["wall_stop_epoch"]-timing["wall_start_epoch"]+timing["mask_tracking_wall_s"]
    measured=None
    if automatic_wall is not None and manual_wall is not None:
        measured={"automatic":round(automatic_wall,3),"manual":round(manual_wall,3),
                  "seconds_saved":round(manual_wall-automatic_wall,3),
                  "relative_reduction":round(1.-automatic_wall/manual_wall,4)}
    # Compare the same surviving core on the trunk under different illumination.
    potential=a_masks["paint"] & b_masks["paint"]
    paint_luma=[]
    for i,scope in enumerate(potential):
        gx,gy,gw,gh=cv2.boundingRect(a_masks["glass"][i].astype(np.uint8))
        fixed=scope.copy()
        fixed[:gy+gh,:]=False
        fixed[(gy+gh+max(8,int(gh*.55))):,:]=False
        fixed[:,:gx+gw//4]=False
        fixed[:,gx+3*gw//4:]=False
        if fixed.sum()<20:
            fixed=scope
        paint_luma.append([float(np.median(clip[i][fixed]@LUMA)) for clip in images])
    inspection=WORK/"inspection-clock.json"
    data={
        "source":{"external_asset":"https://www.pexels.com/video/car-driving-through-lush-forest-road-34607403/",
                  "license":"https://www.pexels.com/license/","capture_frames":[69,212],"input_fps":60,
                  "output_fps":24,"source_audio_stream":False,"output_audio":"shared silence",
                  "normalized_input_sha256":FOREST.digest(SOURCE)},
        "masks":scores(a_masks,b_masks),"manual_timing":timing,"automatic_timing":automatic_timing,
        "inspection":PAINT.load(inspection) if inspection.is_file() else None,
        "local_mask_wall_s":measured,
        "source_and_variant_luma":np.asarray(paint_luma).round(4).tolist(),
        "exports":{k:PAINT.load(WORK/k/"export-receipt.json") for k in ("manual","automatic")},
        "neutral_vae":{k:PAINT.load(WORK/k/"receipt.json") for k in ("neutral-encode","neutral-decode")},
        "visual_review":"pending",
    }
    PAINT.save(WORK/"rear-point-results.json",data)
    print(data["masks"],"timing",data["local_mask_wall_s"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("neutral","mask","guide","native","finish","review"))
    cli.add_argument("arm",nargs="?",choices=("automatic","manual"))
    cli.add_argument("--point",type=int,nargs=2)
    cli.add_argument("--pick",action="store_true")
    cli.add_argument("--stride",type=int,default=6)
    cli.add_argument("--models",type=Path,nargs="+",
                     default=[WORK/"yolo11n-seg.onnx",WORK/"real-cars-800.onnx",WORK/"car_parts_seg.onnx"])
    options=cli.parse_args()
    if options.step=="neutral":
        prepare_neutral()
    elif options.step=="review":
        review()
    elif options.arm is None:
        cli.error("specify the automatic or manual arm")
    elif options.step=="mask":
        prepare_masks(options.arm,options.point,options.pick,options.stride,options.models)
    else:
        {"guide":guide,"native":native,"finish":finish}[options.step](options.arm)
