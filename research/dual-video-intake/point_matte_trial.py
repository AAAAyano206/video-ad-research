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


def auto_masks(source,point,stride,checkpoints,rear_boundary=False,native_rail=None):
    vehicle=segmentation.Model(checkpoints[0])
    parts=[segmentation.Model(p) for p in checkpoints[1:]]
    if rear_boundary:
        from rear_material_scope import material_partition
        return segmentation.collect(source,point,ANCHOR,vehicle,parts,stride,
                                    boundary_refiner=native_rail or material_partition)
    return segmentation.collect(source,point,ANCHOR,vehicle,parts,stride)


def prepare_masks(arm,point,interactive,stride,checkpoints,rear_boundary=False,rail_inputs=None,optics_transfer=False):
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
        frames,support=auto_masks(source,point,stride,checkpoints,rear_boundary,
                                   make_rail_partition(out,rail_inputs,stride,optics_transfer) if rail_inputs else None)
    else:
        frames,support=manual_labels(source),{}
    arrays=mask_stack(frames)
    finished=time.perf_counter()-start
    np.savez_compressed(out/"masks.npz",**arrays)
    if arm=="automatic":
        receipt={"point":list(point),"anchor_frame":ANCHOR,"input_points":1,
                 "rear_boundary_refinement":rear_boundary,
                 "native_rail_refinement":rail_inputs is not None,
                 "rear_optics_transfer":optics_transfer,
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


def make_rail_partition(out,inputs,stride,optics_transfer=False):
    from native_rail import patch_rails
    from rear_boundary import tracked_side
    from rear_material_scope import material_partition
    from window_material_prior import material_keys

    capture,weights,first_frame=inputs

    def partition(source,dense):
        base=mask_stack(material_partition(source,dense))
        keys=("car","rear_glass","front_side","rear_side","roof_skin","paint_skin")
        states={name:np.stack([masks[name] for masks in dense]) for name in keys}
        rear,side=tracked_side(source,states)
        evidence=material_keys(source,dense,weights,stride)
        materials={name:np.stack([masks[name] for masks in evidence]) for name in evidence[0]}
        result,rail,expanded,alignment=patch_rails(source,states,base,side,rear,materials,capture,first_frame)
        if optics_transfer:
            from rear_optics import protect_rear_optics
            additions=protect_rear_optics(source,dense,rear,result,rail)
            PAINT.save(out/"rear-optics.json",{"columns":["seal","light","hardware"],"new_guard_pixels":additions})
        kernel=np.ones((5,5),np.uint8)
        protected=base["glass"]|base["seal"]
        optical_core=np.stack([cv2.erode(frame.astype(np.uint8),kernel)>0 for frame in protected])
        np.savez_compressed(out/"rail.npz",confirmed=rail,expanded=expanded,optical_core=optical_core)
        PAINT.save(out/"rail-registration.json",{"source_sha256":FOREST.digest(capture),
                                                "first_capture_frame":first_frame,
                                                "material_model_sha256":FOREST.digest(weights),
                                                "frames":alignment})
        return [{name:values[i] for name,values in result.items()} for i in range(len(source))]

    return partition


def guide(arm):
    source=PANELS["read"](SOURCE)
    out=WORK/arm
    with np.load(out/"masks.npz",allow_pickle=False) as z:
        paint=z["paint"]; metal=z["metal"]; lights=z["light"]
        protected=np.logical_or.reduce([z[key] for key in segmentation.PROTECTED])
    mask_receipt=out/"mask-receipt.json"
    mask_config=PAINT.load(mask_receipt) if mask_receipt.is_file() else {}
    matched_boundaries=mask_config.get("rear_boundary_refinement",False)
    rail_path=out/"rail.npz"
    rail=None
    if mask_config.get("native_rail_refinement",False):
        with np.load(rail_path,allow_pickle=False) as areas:
            rail=areas["confirmed"]
    exposed=(paint|metal) & ~protected
    alpha=[]
    for i,(bitmap,lamp) in enumerate(zip(exposed,lights,strict=True)):
        distance=cv2.distanceTransform(bitmap.astype(np.uint8),cv2.DIST_L2,5)
        feather=LIB["SMOOTH"](distance,.55,2.7)
        if matched_boundaries:
            from_lamp=cv2.distanceTransform((~lamp).astype(np.uint8),cv2.DIST_L2,5)
            near_lamp=1.-LIB["SMOOTH"](from_lamp,2.0,5.0)
            tight=LIB["SMOOTH"](distance,.48,1.85)
            feather+=near_lamp*(tight-feather)
        if rail is not None:
            feather[rail[i]]=LIB["SMOOTH"](distance[rail[i]],.25,1.68)
        alpha.append(feather)
    alpha=np.stack(alpha)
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
                                            narrow_metal=metal.astype(np.float32),
                                            lamp_halo=(1.,5.,.12) if matched_boundaries else (2.,14.,.30))
    if rail is not None:
        from native_rail import reinforce_pigment
        reinforce_pigment(source,guidance,alpha,rail,paint,LUMA)
    if mask_config.get("rear_optics_transfer",False):
        from rear_optics import preserve_reflections
        preserve_reflections(source,guidance,alpha,LUMA)
    small=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in guidance])
    FOREST.cropped_input(out/"guide.mp4",small)
    np.save(out/"guide.npy",guidance,allow_pickle=False)
    np.save(out/"alpha.npy",alpha.astype(np.float16),allow_pickle=False)
    PAINT.save(out/"guide-receipt.json",{"reference_frames_by_lighting":refs,"source_lighting":lighting.round(4).tolist(),
                                       "tight_lens_feather":matched_boundaries,
                                       "native_rail_diffuse_fit":rail is not None})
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


def finish(arm,recover_rail_chroma=False,rail_delivery_reference=None):
    out=WORK/arm
    shutil.copy2(SOURCE,out/"source.mp4")
    source=PANELS["read"](SOURCE)
    guide_frame=np.load(out/"guide.npy",mmap_mode="r",allow_pickle=False)
    alpha=np.load(out/"alpha.npy",allow_pickle=False).astype(np.float32)
    palette=PAINT.load(out/"guide-receipt.json")
    rail_file=out/"rail.npz"
    optical_core=None
    confirmed=None
    if palette.get("native_rail_diffuse_fit",False):
        with np.load(rail_file,allow_pickle=False) as rail:
            optical_core=rail["optical_core"]
            confirmed=rail["confirmed"] if recover_rail_chroma else None
    elif recover_rail_chroma:
        raise ValueError("Rail chroma recovery requires the registered single-point rail masks")
    neutral=FOREST.from_cpu(WORK/"neutral-decode/hero.mp4").astype(np.float32)
    decoded=FOREST.from_cpu(out/"edited-decode/hero.mp4").astype(np.float32)
    result,disabled,gain=PANELS["compose"](source,guide_frame,alpha,decoded-neutral)
    if optical_core is not None:
        result[optical_core]=source[optical_core]
        disabled[optical_core]=source[optical_core]
        alpha[optical_core]=0.
    with np.load(out/"masks.npz",allow_pickle=False) as z:
        guards={k:z[k] for k in segmentation.PROTECTED}
        eligible={k:z[k] for k in ("paint","metal")}
    if optical_core is not None:
        from native_rail import protect_shared_chroma
        optical = guards["glass"]|guards["seal"]|guards["light"]|optical_core
        protect_shared_chroma(source,result,alpha,optical,LUMA,confirmed,guards["light"])
        if rail_delivery_reference is not None:
            from native_rail import compensate_delivery_loss
            reference = PANELS["read"](rail_delivery_reference)
            held = optical|guards["hardware"]|guards["wheel"]
            compensate_delivery_loss(source,result,reference,alpha,confirmed,optical,held,guards["light"],LUMA)
    for mask in (alpha==0,*guards.values()):
        if not np.array_equal(result[mask],source[mask]):
            raise ValueError("Protected pixels differ before final codec")
    name=f"rear-point-{arm}.mp4"
    path,receipt=PANELS["deliver"](result,out,name,SOURCE)
    after=PANELS["read"](path)
    optics=LIB["MATERIAL"]["boundary_readback"](source,source,after,guards)
    side=runpy.run_path(str(HERE/"side_transfer.py"))
    readings={k:side["region_readback"](source,after,disabled,mask&(alpha>=.40)) for k,mask in eligible.items()}
    PAINT.save(out/"export-receipt.json",{"hypit":receipt,"gain":gain,
                                        "protection":optics,"color":readings,"guide":palette,
                                        "native_optical_core_restored":optical_core is not None,
                                        "rail_chroma_recovery":recover_rail_chroma,
                                        "rail_delivery_reference_sha256":FOREST.digest(rail_delivery_reference) if rail_delivery_reference is not None else None,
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
    cli.add_argument("--workspace",type=Path,default=WORK)
    cli.add_argument("--rear-boundary",action="store_true",
                     help="Track both side windows and refine their borders and the rear lights")
    cli.add_argument("--native-rail",type=Path,help="Original camera file preceding the scaled delivery input")
    cli.add_argument("--material-weights",type=Path,help="Local DMS46 material weights for the native rail")
    cli.add_argument("--rear-optics-transfer",action="store_true",help="Protect paired rear lamps, rubber, and reflective hardware with source evidence")
    cli.add_argument("--recover-rail-chroma",action="store_true",help="Recover diffuse metal color in shared chroma samples during finish")
    cli.add_argument("--rail-delivery-reference",type=Path,help="Prior same-source export for measuring confirmed rail color loss")
    cli.add_argument("--first-capture-frame",type=int,default=69)
    cli.add_argument("--models",type=Path,nargs="+",
                     default=[WORK/"yolo11n-seg.onnx",WORK/"real-cars-800.onnx",WORK/"car_parts_seg.onnx"])
    options=cli.parse_args()
    WORK=options.workspace.resolve()
    SOURCE=WORK/"source.mp4"
    if options.native_rail and not (options.rear_boundary and options.material_weights):
        cli.error("--native-rail requires --rear-boundary and --material-weights")
    if options.rear_optics_transfer and not options.native_rail:
        cli.error("--rear-optics-transfer requires --native-rail")
    if options.recover_rail_chroma and options.step!="finish":
        cli.error("--recover-rail-chroma applies to the finish step")
    if options.rail_delivery_reference and not options.recover_rail_chroma:
        cli.error("--rail-delivery-reference requires --recover-rail-chroma")
    if options.step=="neutral":
        prepare_neutral()
    elif options.step=="review":
        review()
    elif options.arm is None:
        cli.error("specify the automatic or manual arm")
    elif options.step=="mask":
        inputs=(options.native_rail,options.material_weights,options.first_capture_frame) if options.native_rail else None
        prepare_masks(options.arm,options.point,options.pick,options.stride,options.models,options.rear_boundary,inputs,options.rear_optics_transfer)
    elif options.step=="finish":
        finish(options.arm,options.recover_rail_chroma,options.rail_delivery_reference)
    else:
        {"guide":guide,"native":native}[options.step](options.arm)
