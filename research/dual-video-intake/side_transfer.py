"""Transfer the archived light-state paint recipe to a side-front camera source."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PAINT_RUN = runpy.run_path(str(HERE/"panel_light.py"))
PANELS, CASE, PAINT, FOREST = (PAINT_RUN[k] for k in ("PANELS","CASE","PAINT","FOREST"))
ROOT = CASE["ROOT"]
WORK = ROOT/".runtime/external-paint-transfer"
STOCK = ROOT/".runtime/cross-master-followup/root/stock/13796124.mp4"
SOURCE = WORK/"source.mp4"
WIDTH, HEIGHT, FRAMES = (PAINT_RUN[k] for k in ("W","H","COUNT"))
LUMA, SMOOTH = (PAINT_RUN[k] for k in ("LUMA","SMOOTH"))
ANCHOR = 72
START = 34.5
VARIANT = "external-side-garnet-latent.mp4"
PARTS = ("hood","fenders","bumper","side","window_metal")
SUN, SHADE = slice(22,73), slice(94,111)
DETAIL_FRAMES = (24, 58, 86, 98, 118, 142)

# Full-size coordinates on anchor frame 72. Chrome intake and black glazing seals
# belong to protected geometry. The painted A-pillar and roof rail stay in the shell.
SHELL = (
    (221,276),(218,261),(222,241),(234,224),(250,211),(279,200),(307,188),
    (326,176),(343,153),(365,127),(381,114),(415,109),(469,105),(523,105),
    (574,105),(597,111),(614,121),(631,140),(644,156),(657,172),(676,188),
    (684,198),(692,213),(697,235),(697,258),(690,271),(671,272),(655,278),
    (627,292),(607,315),(594,337),(566,343),(514,347),(462,350),(396,350),
    (328,349),(268,346),(237,338),(224,328),(219,309),
)
WINDSHIELD = (
    (327,174),(346,151),(369,127),(383,119),(418,114),(477,111),(530,111),
    (576,111),(587,117),(589,138),(587,173),(583,178),(533,176),(462,175),(400,175),
)
SIDE_GLASS = (
    (603,119),(612,122),(625,136),(638,151),(646,161),(632,166),(613,164),
    (605,157),(601,138),
)
WIPERS = (
    (330,171),(371,171),(407,171),(442,170),(474,168),(514,170),(553,171),
    (576,173),(584,176),(581,182),(540,178),(505,177),(469,176),(444,177),
    (410,177),(381,176),(348,175),(329,176),
)
MIRROR = (
    (614,151),(629,150),(642,151),(651,155),(653,162),(647,169),
    (634,172),(621,169),(614,175),(607,173),(608,162),
)
LAMPS = (
    ((229,246),(233,235),(243,222),(254,214),(266,210),(272,214),(270,232),
     (269,262),(258,259),(246,257),(237,250)),
    ((464,252),(478,233),(493,217),(507,210),(522,210),(542,214),(545,218),
     (540,230),(527,246),(514,252),(499,254),(480,255)),
)
WHEELS = (
    ((570,257),(577,233),(586,218),(593,221),(601,232),(607,252),(611,285),(609,319),
     (603,341),(593,359),(580,358),(572,343),(566,321),(565,290)),
    ((679,224),(683,210),(690,208),(697,218),(702,242),(704,274),(703,296),(696,306),
     (688,300),(681,283),(678,259)),
)
INTAKE = (
    (248,309),(274,310),(302,313),(341,313),(402,312),(465,309),(492,309),
    (494,338),(480,347),(446,349),(392,349),(333,348),(285,343),(260,334),
)
BADGES = (
    ((594,236),(599,234),(604,237),(606,243),(603,249),(598,249),(594,245)),
)
WINDOW_METAL = (
    (322,178),(347,148),(372,122),(382,113),(416,108),(469,104),(528,104),(577,104),
    (603,109),(619,122),(639,146),(651,164),(659,176),(639,178),(618,178),(602,183),
    (570,181),(470,179),(385,179),
)
WINDOW_RAIL = ((382,113),(415,108),(470,104),(528,104),(575,104),
               (590,107),(585,113),(530,112),(470,112),(416,117),(386,120))
NEAR_PILLAR = ((588,110),(600,113),(604,133),(605,150),(610,167),
               (610,176),(588,181),(585,173),(590,153),(591,129))
REGIONS = {
    0: ((261,263),(272,217),(324,184),(459,183),(546,184),(554,199),(514,208),(477,252),(454,267)),
    2: ((218,262),(277,263),(454,260),(501,257),(535,246),(560,254),(562,321),(546,347),
     (486,361),(337,361),(229,348),(218,318)),
    3: ((596,198),(625,171),(655,171),(681,189),(689,206),(688,265),(656,290),(615,308),(587,301)),
    4: WINDOW_METAL,
}


def polygon(poly):
    mask = np.zeros((HEIGHT,WIDTH),np.uint8)
    cv2.fillPoly(mask,[np.asarray(poly,np.int32)],1)
    return mask


def union(polys):
    return np.maximum.reduce([polygon(poly) for poly in polys])


def track(source):
    # Forward/backward optical flow on adjacent source frames, constrained to
    # visible structural edges. No appearance or donor image enters these transforms.
    shell=polygon(SHELL)
    exclude=union((WINDSHIELD,SIDE_GLASS,*WHEELS))
    trace=(cv2.dilate(shell,np.ones((5,5),np.uint8)) & (1-exclude)).astype(np.uint8)
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(12,8))
    gray=[clahe.apply(cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)) for frame in source]
    features=cv2.goodFeaturesToTrack(gray[ANCHOR],200,.013,5,mask=trace,blockSize=5)
    transforms=np.empty((FRAMES,3,3),np.float64)
    supports=np.zeros((FRAMES,2),np.int32)
    transforms[ANCHOR]=np.eye(3)
    supports[ANCHOR]=len(features)
    for direction in (-1,1):
        old=gray[ANCHOR]
        current=features.copy()
        start=features.copy()
        for i in range(ANCHOR+direction,FRAMES if direction>0 else -1,direction):
            options={"winSize":(21,21),"maxLevel":2,
                     "criteria":(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01)}
            next_points,st,_=cv2.calcOpticalFlowPyrLK(old,gray[i],current,None,**options)
            back,rt,_=cv2.calcOpticalFlowPyrLK(gray[i],old,next_points,None,**options)
            good=(st.ravel()==1)&(rt.ravel()==1)&(np.linalg.norm(back-current,axis=2).ravel()<1.2)
            start,current=start[good],next_points[good]
            matrix,fit=cv2.findHomography(start,current,cv2.RANSAC,2.25)
            if matrix is None or fit.sum()<19:
                raise ValueError(f"Insufficient registration support at source frame {i}")
            transforms[i]=matrix/matrix[2,2]
            supports[i]=(len(start),fit.sum())
            old=gray[i]
    # Smooth local tracking noise without retiming the photographed shot.
    flat=cv2.GaussianBlur(transforms.reshape(FRAMES,9),(1,5),.7)
    return flat.reshape(FRAMES,3,3),supports


def make_scope(matrices):
    basis = {
        "shell":polygon(SHELL),"glass":union((WINDSHIELD,SIDE_GLASS,WIPERS)),"mirror":polygon(MIRROR),
        "lamp":cv2.dilate(union(LAMPS),np.ones((3,3),np.uint8)),
        "wheel":cv2.dilate(union(WHEELS),np.ones((3,3),np.uint8)),
        "intake":polygon(INTAKE),"badge":union(BADGES),
    }
    core = basis["shell"] & (1-np.maximum.reduce([basis[k] for k in ("glass","mirror","lamp","wheel","intake","badge")]))
    masks=[None]*len(PARTS)
    occupied=np.zeros_like(core)
    for j in (4,3,0,2):
        masks[j]=polygon(REGIONS[j]) & core & (1-occupied)
        occupied|=masks[j]
    masks[1]=core & (1-occupied)
    # Derive feathered affiliation from distance to each semantic panel.
    dist=np.stack([cv2.distanceTransform(1-region,cv2.DIST_L2,5) for region in masks],axis=-1)
    dist[:,:,4]=np.where(masks[4]>0,0.,dist[:,:,4]+12.)
    for j in range(4):
        dist[:,:,j]+=np.where(masks[4]>0,12.,0.)
    raw=np.exp(-np.minimum(dist,45.)/3.5)
    weights=(raw/raw.sum(axis=-1,keepdims=True)).astype(np.float32)
    vertical=(np.mgrid[:HEIGHT,:WIDTH][0].astype(np.float32)-176.)/147.

    def warp(mat,transform,interpolation):
        return cv2.warpPerspective(mat,transform,(WIDTH,HEIGHT),flags=interpolation)

    def weights_each():
        for affine in matrices:
            yield warp(weights,affine,cv2.INTER_LINEAR)

    def vertical_each():
        for affine in matrices:
            yield warp(vertical,affine,cv2.INTER_LINEAR)

    alphas,part_masks=[],[]
    guards={k:[] for k in basis if k!="shell"}
    for m in matrices:
        tracked={name:warp(mask,m,cv2.INTER_NEAREST)>0 for name,mask in basis.items()}
        approved=tracked["shell"] & ~np.logical_or.reduce([tracked[k] for k in guards])
        for name in guards:
            guards[name].append(tracked[name])
        distance=cv2.distanceTransform(approved.astype(np.uint8),cv2.DIST_L2,5)
        alpha=SMOOTH(distance,.60,3.30)
        memberships=warp(weights,m,cv2.INTER_LINEAR).argmax(axis=-1)
        alphas.append(alpha)
        part_masks.append(np.stack([(memberships==j)&(alpha>=.84) for j in range(len(PARTS))]))
    return np.stack(alphas),{k:np.stack(v) for k,v in guards.items()},np.stack(part_masks),weights_each,vertical_each


def project_regions(matrices, polygons):
    mask=union(polygons)
    return np.stack([cv2.warpPerspective(mask,m,(WIDTH,HEIGHT),flags=cv2.INTER_NEAREST)>0 for m in matrices])


def reference():
    path = HERE/"panel-light-results.json"
    record=PAINT.load(path)["reference"]
    old=record["relative_red_low_high_and_blue_share"]
    # Map the former fender, fascia and hood material profiles onto corresponding
    # side-view surfaces. Glass/seal geometry and donor pixels never transfer.
    rows=[]
    for state in ("sun","transition","shade"):
        d={key:np.asarray(value,np.float32) for key,value in old[state].items()}
        wing=(d["left_fender"]+d["right_fender"])*.5
        bumper=(d["left_bumper"]+d["right_bumper"])*.5
        rows.append([d["hood"],wing,bumper,.55*wing+.45*d["hood"],d["hood"]])
    return np.asarray(rows,np.float32), {
        "reference_archive_video_sha256":record["reused_reference"]["video_sha256"],
        "reference_archive_receipt":str(path.relative_to(ROOT)),
        "reference_frames_by_lighting":record["reference_frames_by_lighting"],
        "reference_generation_calls":0,
        "pairing":"component and lighting statistics from the prior H3 reference; no frame matching",
    }


def make_source():
    if not SOURCE.exists():
        CASE["call"](CASE["FFMPEG"],"-nostdin","-v","error","-y","-ss",START,"-i",STOCK,"-t",6,
                     "-map","0:v:0","-map","0:a:0","-vf","scale=768:432:flags=lanczos,pad=768:512:0:40",
                     "-c:v","libx264","-threads",2,"-qp",0,"-pix_fmt","yuv420p",
                     "-c:a","aac","-b:a","192k","-ar",48000,SOURCE)


def overview(filename, clips, names, indices, window=False):
    width, height = 300, 150 if not window else 122
    board=Image.new("RGB",(width*len(clips),(height+20)*len(indices)),"#102531")
    draw=ImageDraw.Draw(board)
    with np.load(WORK/"scope.npz",allow_pickle=False) as data:
        matrices=data["registration"]
    corners = ([(318,97),(664,192)] if window else [(208,93),(705,365)])
    for row,i in enumerate(indices):
        box=cv2.perspectiveTransform(np.array([corners],np.float32),matrices[i])[0].round().astype(int)
        bounds=(max(0,box[0,0]-5),max(0,box[0,1]-4),min(WIDTH,box[1,0]+6),min(HEIGHT,box[1,1]+4))
        for col,(name,clip) in enumerate(zip(names,clips,strict=True)):
            x,y=col*width,row*(height+20)
            tile=Image.fromarray(clip[i]).crop(bounds)
            tile.thumbnail((width-4,height),Image.Resampling.LANCZOS)
            board.paste(tile,(x+(width-tile.width)//2,y+20))
            draw.text((x+5,y+3),f"{name} | {i/24:.3f}s",fill="white")
    board.save(WORK/filename,quality=95)


def prepare():
    WORK.mkdir(exist_ok=True,parents=True)
    make_source()
    source=PANELS["read"](SOURCE)
    small=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in source])
    FOREST.cropped_input(WORK/"neutral.mp4",small)
    matrices,support=track(source)
    alpha,protected,parts,weights,vertical=make_scope(matrices)
    model,refs=reference()
    narrow_metal=project_regions(matrices,(WINDOW_RAIL,NEAR_PILLAR))
    narrow_metal=np.stack([cv2.GaussianBlur(mask.astype(np.float32),(5,5),.9)
                           for mask in narrow_metal])
    guide,light=PAINT_RUN["guide_from_panels"](source,alpha,protected["lamp"],parts,weights(),vertical(),model,
                                               sun_frames=SUN,shade_frames=SHADE,fascia=(2,),narrow_metal=narrow_metal)
    small=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in guide])
    FOREST.cropped_input(WORK/"guide.mp4",small)
    np.save(WORK/"guide.npy",guide,allow_pickle=False)
    np.savez_compressed(WORK/"scope.npz",alpha=alpha.astype(np.float16),parts=parts,registration=matrices,
                        optical_support=support,part_lighting=light,**protected)
    PAINT.save(WORK/"reference.json",refs)
    overlays=np.stack([np.rint(frame*(1-.4*matte[...,None])+.4*matte[...,None]*[30,224,110]).astype(np.uint8)
                       for frame,matte in zip(source,alpha,strict=True)])
    overview("scope-preview.jpg",(source,overlays,guide),("Source","Paint mask","Guide"),(0,24,48,72,96,120,143))
    overview("window-preview.jpg",(source,overlays,guide),("Source","Window mask","Guide"),(0,48,72,96,143),window=True)
    print(f"Prepared {FRAMES} frames, optical-flow inliers {support[:,1].min()}–{support[:,1].max()}",flush=True)


def native():
    neutral,_=CASE["job"](WORK,"neutral-encode","encode",WORK/"neutral.mp4")
    CASE["job"](WORK,"neutral-decode","decode",neutral)
    guide,_=CASE["job"](WORK,"guide-encode","encode",WORK/"guide.mp4")
    with np.load(WORK/"scope.npz",allow_pickle=False) as scope:
        alpha=scope["alpha"].astype(np.float32)
    reduced=np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in alpha])
    FOREST.OUT=WORK
    edited,rank=FOREST.fit_code(neutral,guide,FOREST.cut(reduced,pad=True))
    PAINT.save(WORK/"rank3.json",rank)
    CASE["job"](WORK,"edited-decode","decode",edited)


def region_readback(source, after, no_latent, mask):
    red=np.array([1.,-.5,-.5],np.float32)
    values=[]
    for raw,edit,disabled,area in zip(source,after,no_latent,mask,strict=True):
        y=raw[area].astype(np.float32) @ LUMA
        delta=(edit[area].astype(np.float32)-raw[area]) @ red
        ablated=(disabled[area].astype(np.float32)-raw[area]) @ red
        visible=(y>=9)&(y<=157)
        values.append([int(area.sum()),float(np.median(delta)),float(np.median(ablated)),
                       float(np.mean(delta[visible]>=8.)) if np.any(visible) else np.nan])
    data=np.asarray(values)
    if not np.isfinite(data[:,:3]).all() or not np.isfinite(data[:,3]).any():
        raise ValueError("A registered paint region could not be measured")
    return {
        "area_p50":round(float(np.median(data[:,0])),1),
        "red_change_p50":round(float(np.median(data[:,1])),2),
        "red_change_no_latent_p50":round(float(np.median(data[:,2])),2),
        "frames_red_change_at_least_15":int(np.count_nonzero(data[:,1]>=15.)),
        "non_glint_color_coverage_p10":round(float(np.nanpercentile(data[:,3],10)),4),
    }


def direct_mask_audit(alpha,protected,matrices,window_metal):
    # Source-normalized baseline: fit the former front matte to the new visible
    # hood/fascia rectangle once, then give it the same correct motion transform.
    with np.load(PAINT_RUN["WORK"]/"scope.npz",allow_pickle=False) as archive:
        old=(archive["alpha"][72]>=.84).astype(np.uint8)
    x,y,w,h=cv2.boundingRect(old)
    hood_box=(218,176,388,176)
    bx,by,bw,bh=hood_box
    placement=np.zeros((HEIGHT,WIDTH),np.uint8)
    placement[by:by+bh,bx:bx+bw]=cv2.resize(old[y:y+h,x:x+w],(bw,bh),interpolation=cv2.INTER_NEAREST)
    inherited=np.stack([cv2.warpPerspective(placement,m,(WIDTH,HEIGHT),flags=cv2.INTER_NEAREST)>0 for m in matrices])
    core=alpha>=.84
    iou=(inherited&core).sum((1,2))/(inherited|core).sum((1,2))
    protection=np.logical_or.reduce(tuple(protected.values()))
    window=(inherited&window_metal).sum((1,2))/window_metal.sum((1,2))
    return inherited,{
        "method":"old front matte at frame 72, fit once to the new front plate box and using the same new temporal tracking",
        "median_iou_to_relabelled_matte":round(float(np.median(iou)),4),
        "median_window_metal_coverage":round(float(np.median(window)),4),
        "median_pixels_overlapping_new_protected_regions":round(float(np.median((inherited&protection).sum((1,2)))),1),
    }


def preserve_window_color(source, guide, alpha, matrices, composite):
    # The encoded plate is 192 px wide. On the few-pixel rail keep the
    # source-resolution guide's color where decoding under-resolves the edge.
    supports=project_regions(matrices,(WINDOW_RAIL,NEAR_PILLAR))
    for raw,target,matte,strip,edited in zip(source,guide,alpha,supports,composite,strict=True):
        edge=cv2.GaussianBlur(strip.astype(np.float32),(5,5),.9)*SMOOTH(matte,.38,.85)
        active=edge>.001
        original=raw[active].astype(np.float32)
        expected=PANELS["chroma"](target[active].astype(np.float32)-original)
        existing=PANELS["chroma"](edited[active].astype(np.float32)-original)
        contribution=(existing*expected).sum(axis=1)/np.maximum((expected**2).sum(axis=1),1.)
        additional=np.clip(.91-contribution,0.,.34)*edge[active]
        edited[active]=np.rint(np.clip(edited[active]+additional[:,None]*expected,0,255)).astype(np.uint8)


def finish():
    source=PANELS["read"](SOURCE)
    guide=np.load(WORK/"guide.npy",mmap_mode="r",allow_pickle=False)
    with np.load(WORK/"scope.npz",allow_pickle=False) as a:
        alpha=a["alpha"].astype(np.float32)
        parts=a["parts"]
        matrices,support,light=(a[k] for k in ("registration","optical_support","part_lighting"))
        protected={k:a[k] for k in ("lamp","glass","mirror","wheel","intake","badge")}
    neutral=FOREST.from_cpu(WORK/"neutral-decode/hero.mp4").astype(np.float32)
    decoded=FOREST.from_cpu(WORK/"edited-decode/hero.mp4").astype(np.float32)
    result,disabled,gain=PANELS["compose"](source,guide,alpha,decoded-neutral)
    for composite in (result,disabled):
        preserve_window_color(source,guide,alpha,matrices,composite)
    for m in (alpha==0,*protected.values()):
        if not np.array_equal(result[m],source[m]):
            raise ValueError("Pre-export paint escaped into protected camera pixels")
    path,receipt=PANELS["deliver"](result,WORK,VARIANT,SOURCE)
    after=PANELS["read"](path)
    old_matte,transfer=direct_mask_audit(alpha,protected,matrices,parts[:,4])
    report=PANELS["audit"](source,source,after,disabled,alpha,protected["lamp"],
                          protected["badge"],protected["intake"],parts)
    counts={key:region_readback(source,after,disabled,parts[:,j]) for j,key in enumerate(PARTS)}
    for key,vertices in (("roof_rail",WINDOW_RAIL),("near_a_pillar",NEAR_PILLAR)):
        tracked=project_regions(matrices,(vertices,))
        counts[key]=region_readback(source,after,disabled,tracked & (alpha>=.63))
    protection=PAINT_RUN["MATERIAL"]["boundary_readback"](source,source,after,protected)
    overview("external-side-detail.jpg",(source,after),("Before","After"),DETAIL_FRAMES)
    overview("external-side-window.jpg",(source,after),("Before","After"),(24,72,98,142),window=True)
    overlays=[]
    for masks,color in ((old_matte,[245.,160.,50.]),(alpha,[30.,224.,110.])):
        overlays.append(np.stack([np.rint(frame*(1-.43*m[...,None])+.43*m[...,None]*color).astype(np.uint8)
                                  for frame,m in zip(source,masks,strict=True)]))
    overview("external-side-masks.jpg",(source,*overlays),("Source","Old matte transferred","New labels"),(24,72,98,142))
    shade_samples=[24,72,98,142]
    timing={str(i):{"time_s":round(i/24,3),
                    "source_luma":report["lighting"]["source_luma_p50_by_frame"][i],
                    "result_luma":report["lighting"]["after_luma_p50_by_frame"][i],
                    "lighting_by_part":light[i].round(4).tolist()}
            for i in shade_samples}
    checks={
        "source_frame_clock":receipt["decoded_frames"]==FRAMES,
        "same_audio_pcm":receipt["audio"]["pcm_identical_to_source"],
        "optical_protection_p95_under_2_5":max(row["after_rgb_mae_p95"] for row in protection.values())<2.5,
        "core_parts_recolored":all(counts[k]["frames_red_change_at_least_15"]==FRAMES for k in PARTS),
        "window_rail_and_a_pillar_recolored":all(counts[k]["non_glint_color_coverage_p10"]>=.90
                                                 for k in ("roof_rail","near_a_pillar")),
        "source_luma_matches_through_shade":report["lighting"]["luma_trend_r"]>.95,
    }
    record={
        "source":{"url":"https://www.pexels.com/video/black-car-on-road-13796124/",
                  "license":"https://www.pexels.com/license/","start_seconds":START,"duration_seconds":6,
                  "raw_file_sha256":FOREST.digest(STOCK),"input_file_sha256":FOREST.digest(SOURCE)},
        "reference":PAINT.load(WORK/"reference.json"),
        "registration":{"annotated_frames":[ANCHOR],"tracked_frames":FRAMES,
                        "inliers_p10_p50_min":[float(np.percentile(support[:,1],10)),
                                               float(np.median(support[:,1])),int(support[:,1].min())]},
        "direct_matte_transfer":transfer,"parts":counts,"protected":protection,"lighting":timing,
        "luma_trend_r":report["lighting"]["luma_trend_r"],"luma_texture_r_p50":report["lighting"]["luma_texture_r_p50"],
        "composition_gain":gain,"narrow_metal_finish":"retain source-resolution guide chroma when low-resolution decode weakens the rail",
        "checks":checks,"rank3":PAINT.load(WORK/"rank3.json"),
        "vae_jobs":{k:PAINT.load(WORK/k/"receipt.json") for k in ("neutral-encode","neutral-decode","guide-encode","edited-decode")},
        "hypit":receipt,"visual_review":"pending",
    }
    PAINT.save(WORK/"side-transfer-results.json",record)
    print(counts,transfer,checks,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("prepare","native","finish"))
    {"prepare":prepare,"native":native,"finish":finish}[cli.parse_args().step]()
