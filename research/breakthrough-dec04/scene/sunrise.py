"""Correct a frozen, failed directional sunrise using a signed H3 VAE pair."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
WORK = ROOT / ".runtime/dec04-breakthrough/scene"
MIXED = ROOT / ".runtime/mixed-order-pilot"
BASE = MIXED / "base/coast"
OLD = MIXED / "orders/time-02/repair"
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
FAIL = ROOT / "research/mixed-order-pilot/media/time-02-repair.mp4"
POSE = ROOT / ".runtime/replacement-wheel/geometry/poses.json"
MASKS = ROOT / ".runtime/fresh100/structure/structure-masks.npz"
W, H, N = 384, 256, 144
Y, X = np.mgrid[:H, :W].astype(np.float32)
LUMA = np.array([.2126, .7152, .0722], np.float32)
HOLDOUT = [i for a, b in ((27,39), (46,68), (127,140)) for i in range(a, b + 1)]
MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
ARMS = ("failed", "matched", "opposite", "no_shadow")
GATES = {
    "holdout_frame_count": len(HOLDOUT),
    "matched_minus_reversed_shadow_center_px_median_min": 18.0,
    "matched_shadow_impact_rgb_median_min": 5.0,
    "holdout_minimum_directionally_correct_fraction": .90,
    "protected_contact_road_rgb_p95_mean_max": 1.65,
    "car_region_luma_detail_corr_median_min": .95,
    "sky_warm_lobe_spatial_contrast_rgb_median_min": 6.0,
    "car_sunward_paint_warmth_rgb_median_min": 3.0,
}


def jsonread(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def ff(*command, source=None, env=None):
    return subprocess.run([str(arg) for arg in command], check=True, input=source,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, env=env).stdout


def read(path):
    raw = ff("ffmpeg", "-nostdin", "-v", "error", "-threads", 1, "-i", path, "-an",
             "-frames:v", N, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if frames.shape != (N, H, W, 3):
        raise ValueError(f"Unexpected video scale or clock: {path}")
    return frames


def write(path, rgb):
    ff("ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{W}x{H}", "-r", 24, "-i", "-", "-threads", 1, "-c:v", "libx264rgb", "-crf", 0,
       "-preset", "veryfast", path, source=rgb.tobytes())


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t*t*(3.-2.*t)


def gauss(image, sigma):
    return cv2.GaussianBlur(image.astype(np.float32), (0,0), sigma)


def lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x < .04045, x/12.92, ((x+.055)/1.055)**2.4)


def rgb8(x):
    x = np.clip(x, 0, 1)
    return np.rint(255 * np.where(x < .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)).astype(np.uint8)


def signed(directory, verb, source, output):
    note = jsonread(directory / f"{verb}.json")
    if (note["operation"] != verb or note["model"] != MODEL
            or note["input_sha256"] != digest(source) or note["output_sha256"] != digest(output)
            or note["history_status"]["status_str"] != "success"):
        raise ValueError("Original H3 VAE artifact has invalid provenance")
    return {key: note[key] for key in ("operation", "model", "input_sha256", "output_sha256", "seconds")}


def archive():
    replay = jsonread(OLD / "render.json")
    master_receipt = jsonread(ROOT / "research/fresh100/inputs/master-receipt.json")
    control = jsonread(OLD / "controls.json")
    weight = replay["weight"]
    frozen = jsonread(OLD / "delivery.json")
    if not (master_receipt["video_sha256"] == control["source_sha256"] == digest(MASTER)
            and frozen["video_sha256"] == digest(FAIL) and weight["applied_rank"] == 3
            and not weight["production_weights_written"]
            and weight["activation_rmse_after"] < weight["activation_rmse_before"]
            and jsonread(POSE)["source_sha256"] == digest(MASTER)):
        raise ValueError("Frozen source, failed output, track, or isolated weight does not match")
    base_picture = BASE / "decode.mp4"
    edited = OLD / "vae-edited/decode.mp4"
    notes = [
        signed(BASE, "encode", BASE / "rgb-padded.mp4", BASE / "code.latent"),
        signed(BASE, "decode", BASE / "code.latent", base_picture),
        signed(OLD / "vae-target", "encode", OLD / "guide-padded.mp4", OLD / "vae-target/code.latent"),
        signed(OLD / "vae-edited", "decode", OLD / "changed.latent", edited),
    ]
    reference = next(row["source"] for row in
        jsonread(ROOT / ".runtime/replacement-environment-library/plates.json")["sources"]
        if row["key"] == "industrial-yard")
    ref_path = ROOT / reference["source_path"]
    if reference["source_sha256"] != control["time_reference_sha256"] or digest(ref_path) != reference["source_sha256"]:
        raise ValueError("Failed order's cached original H3 lighting reference changed")
    info = {"master_sha256": digest(MASTER), "prior_hypit_sha256": digest(FAIL),
            "reference_sha256": digest(ref_path), "reference_role": "prior time-02 original H3 statistics; no direct image pixels",
            "original_h3_archived_io": notes, "isolated_weight": weight,
            "new_h3_or_vae_calls": 0, "wheel_pose_sha256": digest(POSE), "structure_masks_sha256": digest(MASKS)}
    return read(edited).astype(np.float32)-read(base_picture).astype(np.float32),info


def resample(a):
    return np.stack([cv2.resize(x.astype(np.float32),(W,H),interpolation=cv2.INTER_AREA) for x in a])


def cast(car, rear, front, side, scale):
    """Project height above the tracked contact line to a low-angle road ray."""
    contours,_ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1,2).astype(np.float32)
    ground = rear[1] + (front[1] - rear[1]) * np.clip((contour[:,0] - rear[0]) / max(front[0]-rear[0], 12), -.13, 1.15)
    height = np.clip(ground-contour[:,1],0,200)
    # Project along the solved road-plane proxy. Near-image shadow is broader as a low sun hits higher body panels.
    end = np.stack((contour[:,0] - side * (1.58*height + .20 * height**2 / max(scale,15)),
                    ground + .47*height + .065*height**2/max(scale,15)), axis=1)
    shadow = np.zeros((H,W),np.float32)
    cv2.fillPoly(shadow,[np.rint(end).astype(np.int32)],1)
    return np.clip(gauss(shadow, max(.95, scale*.072)),0,1)


def local_color(original, delta, scale, branch, car, paint, guard, wheel, silhouette):
    torso = original.astype(np.float32)/255.
    source = lin(torso)
    luma = source @ LUMA
    rear,front = (np.array(branch[key]["tire_contact"],np.float32)/1.5 for key in ("rear","front"))
    yfloor=rear[1]+(front[1]-rear[1])*np.clip((X-rear[0])/max(front[0]-rear[0],9), -.16,1.16)
    x_span=max(front[0]-rear[0],14)
    axis=np.clip((X-rear[0])/x_span, -.3,1.43)
    hood_y=np.clip((yfloor - Y)/max(scale, 18),0,3.6)
    # Horizon estimates are tied to water-to-sky transition in the source,
    # near the right edge with no foreground occluder.
    luma_row = np.median(torso[:,342:380].mean(axis=-1),axis=1)
    difference = np.diff(gauss(luma_row, 1.1).ravel())
    horizon = float(79+np.argmin(difference[79:118]))
    sun_x = 327 + (96 - horizon)*.22
    sun_y = horizon - 12.0
    sky = (1.-smooth(horizon-8,horizon-1,Y)) * (1.-smooth(.02,.8,car))
    local_brush=np.exp(-.5*((X-sun_x)/118)**2 - .5*((Y-sun_y)/39)**2).astype(np.float32)
    ocean_band = smooth(horizon, horizon+4,Y)*(1.-smooth(horizon+9,horizon+15,Y)) * (1-car)
    sunward=smooth(.33,1.08,axis)
    hood=smooth(.41,.95,axis)*smooth(.29,1.0,hood_y)*(1.-smooth(1.46,2.14,hood_y))
    # Observed car-relative supports instead of replacing or rescaling body silhouettes.
    allowed=np.clip(paint, 0, 1)*(1.-wheel)*(1.-guard)
    front_term=np.clip(.58*sunward+.42*hood,0,1)
    shadow_w=1.-smooth(.1,.83,axis)
    physical_bounce=gauss(np.clip((86.-np.abs(X-sun_x))/80,0,1),1.4).astype(np.float32)
    # Driver/front glass structure is preserved. Add only a low-frequency right-hand rim response.
    glass=((car > .35) & (paint < .31) & (Y < yfloor-scale*1.10) & (Y >= yfloor-scale*2.31))
    rim=np.clip(gauss(glass.astype(np.float32),1.6),0,1)*sunward*(1-wheel)*(1-guard)
    # Chill the pre-existing late-day warm scene, then keep the signed native VAE sky response.
    signed_sky=lin(np.clip(torso+np.clip(delta,-26.,27.)/255.,0,1))-source
    grade=source*np.array([.81,.83,.89],np.float32)
    grade+=.74*sky[...,None]*signed_sky
    grade+=sky[...,None]*local_brush[...,None]*np.array([.216,.100,.032],np.float32)
    aura=np.exp(-.5*((X-sun_x)/39)**2-.5*((Y-sun_y)/16)**2)
    grade+=sky[...,None]*aura[...,None]*np.array([.109,.057,.015],np.float32)
    grade+=ocean_band[...,None]*local_brush[...,None]*np.array([.037,.021,.010],np.float32)
    paint_tint = (luma*(.105+.26*front_term)+.043*front_term)*allowed
    paint_tint*=1.-.67*smooth(.43,.84,luma)
    grade += paint_tint[...,None]*np.array([1.,.47,.14],np.float32)
    grade -= (luma*.075*allowed*shadow_w)[...,None]*np.array([1.,.81,.46],np.float32)
    grade += (rim*.022*physical_bounce)[...,None]*np.array([1.,.56,.22],np.float32)
    # Retain the brightest painted stripes' physical contrast and original boundaries.
    near = 1.-smooth(2.0,6.0,np.minimum(np.hypot(X-rear[0],Y-rear[1]),np.hypot(X-front[0],Y-front[1])))
    # Crisp protected foreground is treated consistently using the ambient grade before any directional correction.
    anchor_guard = np.maximum(np.clip(wheel,0,1),near)
    grade = grade*(1-anchor_guard[...,None]) + (source*np.array([.81,.83,.89],np.float32))*anchor_guard[...,None]
    road=smooth(yfloor-4.,yfloor+6.,Y)*(1.-smooth(.01,.28,car))*(1-anchor_guard)
    road*=1.-smooth(.48,.80,near)
    supports = {}
    frames = {}
    for name, side in (("matched",1.),("opposite",-1.),("no_shadow",0.)):
        profile = np.zeros_like(X) if side==0 else cast(silhouette,rear,front,side,scale)*road
        # Linear-light diffuse energy removal, with colored skylight reaching the shadow.
        ratio = .46 * profile
        frames[name]=rgb8(grade*(1-ratio[...,None]*np.array([1.,.91,.78],np.float32)))
        supports[name]=profile
    data = {"right_sky": (Y >= horizon-37)&(Y<=horizon-8)&(X>=286)&(X<=349)&(sky>.8),
            "left_sky": (Y >= horizon-37)&(Y<=horizon-8)&(X>=135)&(X<=198)&(sky>.8),
            "lit_paint": (allowed>.3)&(axis>.76)&(axis<1.32)&(hood_y>.22),
            "car_detail": (allowed>.3)&(hood_y>.22),
            "protected_contacts": near>.8, "support_matched": supports["matched"],"support_opposite":supports["opposite"],
            "shadow_start_x": float((rear[0]+front[0])/2)}
    return frames, data


def synthesize():
    cv2.setNumThreads(1)
    delta, provenance = archive()
    orig = read(MASTER)
    wheels = jsonread(POSE)["frames"]
    with np.load(MASKS, allow_pickle=False) as z:
        car, paint, guard = [z[k].astype(np.float32)/max(float(z[k].max()),1.) for k in ("car","paint","guard")]
    with np.load(ROOT / ".runtime/replacement-wheel/geometry/rim-mattes.npz", allow_pickle=False) as z:
        wheel = np.clip(resample(np.maximum.reduce((z["front"],z["rear"],z["arch"],z["contact"]))),0,1)
    outputs = {name: [] for name in ARMS[1:]}
    metrics = []
    for i,(image,step) in enumerate(zip(orig,wheels,strict=True)):
        scale=(step["front"]["axes"][1]+step["rear"]["axes"][1])/1.5
        frames, data = local_color(image,delta[i],scale,step,car[i],paint[i],guard[i],wheel[i],car[i]>.5)
        for name,picture in frames.items():
            outputs[name].append(picture)
        metrics.append(data)
    return orig, {key:np.stack(value) for key,value in outputs.items()},metrics,provenance


def deliver(work, pictures):
    input_dir=work/"inputs"
    input_dir.mkdir(exist_ok=False)
    (input_dir/"variant-001.mp4").write_bytes(FAIL.read_bytes())
    for i,name in enumerate(ARMS[1:],2):
        write(input_dir/f"variant-{i:03d}.mp4",pictures[name])
    spec=importlib.util.spec_from_file_location("same_project_hypit",ROOT/"research/paint-retake/present.py")
    presentation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presentation)
    env,_=presentation.encoder(work,2)
    hypit_project = work / "hypit"
    runtime_profile = hypit_project / "runtime.json"
    try:
        log=ff(sys.executable, ROOT/"research/fresh100/delivery.py","--master",MASTER,"--decoded",input_dir,
               "--count",len(ARMS),"--group-size",len(ARMS),"--jobs",1,"--output",work/"delivery","--work",hypit_project,env=env)
    finally:
        if runtime_profile.is_file():
            ff(ROOT/"hypit-upstream-main/hypit", "runtime", "down", "--project", hypit_project,
               "--runtime", runtime_profile, "--max-wait-ms", 2500, "--json", env=env)
    print(log.decode(),flush=True)
    receipt=jsonread(work/"delivery/delivery.json")
    if (receipt["status"]!="complete" or receipt["hypit_external_provider_requests"]
            or not receipt["audio"]["pcm_identical_to_source"]
            or receipt["master"]["source_sha256"]!=digest(MASTER)):
        raise ValueError("Hypit verification failed for the actual master or output PCM")
    result={}
    for i,name in enumerate(ARMS,1):
        row=receipt["variants"][i-1]
        path=work/"delivery"/row["file"]
        if row["file_sha256"]!=digest(path) or row["source_sha256"]!=digest(input_dir/f"variant-{i:03d}.mp4"):
            raise ValueError("Hypit input-to-output binding mismatch")
        result[name]=path
    return result,receipt


def contrast(rgb, a, b):
    rb=rgb[...,0] - rgb[...,2]
    return float(np.median(rb[a])-np.median(rb[b]))


def corr(a,b,mask):
    if mask.sum()<20:
        return None
    luma=(a@LUMA)[mask]
    other=(b@LUMA)[mask]
    return float(np.corrcoef(luma,other)[0,1])


def evaluate(paths, orig, inputs, controls):
    output={k:read(p).astype(np.float32) for k,p in paths.items()}
    rows=[]
    for i in range(N):
        ctl=controls[i]
        baseline=output["no_shadow"][i]
        cand=output["matched"][i]
        opp=output["opposite"][i]
        bad=output["failed"][i]
        def shadow(a):
            return (baseline-a)@LUMA
        valid=((ctl["support_matched"]>.35)|(ctl["support_opposite"]>.35)) & (Y>160)
        left=ctl["support_matched"]>.42
        right=ctl["support_opposite"]>.42
        def center(d):
            values=np.where(valid,np.maximum(d-2.,0),0.)
            return float(np.sum(values*X)/max(float(values.sum()),1.0))
        warm_mask=ctl["lit_paint"]
        source=orig[i].astype(np.float32)
        warm_delta=((cand-bad)[...,0]-(cand-bad)[...,2])
        p=ctl["protected_contacts"]
        rows.append({
            "frame":i, "contact_midpoint_x":ctl["shadow_start_x"],
            "matched_shadow_center_x":center(shadow(cand)),
            "opposite_shadow_center_x":center(shadow(opp)),
            "matched_shadow_target_strength":float(np.median(shadow(cand)[left])) if left.any() else None,
            "opposite_shadow_target_strength":float(np.median(shadow(opp)[right])) if right.any() else None,
            "contact_zone_rgb_mae_matched_vs_no_shadow":float(np.abs(cand-baseline)[p].mean()),
            "car_luma_corr_to_master":corr(cand,source,ctl["car_detail"]),
            "paint_warmth_increase_vs_prior_failed":float(np.median(warm_delta[warm_mask])) if warm_mask.any() else None,
            "sky_warm_contrast":contrast(cand,ctl["right_sky"],ctl["left_sky"]),
            "frozen_failed_sky_warm_contrast":contrast(bad,ctl["right_sky"],ctl["left_sky"]),
            "pre_hypit_contact_exact":bool(np.array_equal(inputs["matched"][i][p],inputs["no_shadow"][i][p])),
        })
    hold=[rows[i] for i in HOLDOUT]
    med=lambda key:float(np.median([r[key] for r in hold if r[key] is not None]))
    direction=float(np.median([r["opposite_shadow_center_x"] - r["matched_shadow_center_x"] for r in hold]))
    left_good=sum(row["matched_shadow_center_x"] < row["contact_midpoint_x"] for row in hold)
    right_good=sum(row["opposite_shadow_center_x"] > row["contact_midpoint_x"] for row in hold)
    vals={"reversed_vs_matched_shadow_center_dx_median":direction,
          "matched_center_is_left_frames":left_good,"opposite_center_is_right_frames":right_good,
          "holdout_frames":len(hold),
          "matched_shadow_target_strength_rgb_median":med("matched_shadow_target_strength"),
          "opposite_shadow_target_strength_rgb_median":med("opposite_shadow_target_strength"),
          "contact_p95_frame_rgb_mae":float(np.percentile([r["contact_zone_rgb_mae_matched_vs_no_shadow"] for r in rows],95)),
          "car_luma_corr_to_master_median":med("car_luma_corr_to_master"),
          "warm_sky_spatial_contrast_rgb_median":med("sky_warm_contrast"),
          "prior_failed_warm_sky_spatial_contrast_rgb_median":med("frozen_failed_sky_warm_contrast"),
          "sunward_paint_warmth_gain_vs_failed_rgb_median":med("paint_warmth_increase_vs_prior_failed"),
          "pre_hypit_contacts_exact_frames":sum(r["pre_hypit_contact_exact"] for r in rows)}
    checks={"reversing_shadow_moves_it_to_opposite_side":direction>=GATES["matched_minus_reversed_shadow_center_px_median_min"],
            "geo_side_correct_in_holdout":min(left_good,right_good)/len(hold)>=GATES["holdout_minimum_directionally_correct_fraction"],
            "preencode_contact_pixel_match_all_frames":vals["pre_hypit_contacts_exact_frames"]==N,
            "matched_shadow_visible": vals["matched_shadow_target_strength_rgb_median"]>=GATES["matched_shadow_impact_rgb_median_min"],
            "opposite_shadow_visible": vals["opposite_shadow_target_strength_rgb_median"]>=GATES["matched_shadow_impact_rgb_median_min"],
            "contact_tone_held_fixed": vals["contact_p95_frame_rgb_mae"]<=GATES["protected_contact_road_rgb_p95_mean_max"],
            "car_luma_preserved":vals["car_luma_corr_to_master_median"]>=GATES["car_region_luma_detail_corr_median_min"],
            "right_horizon_warm_lobe":vals["warm_sky_spatial_contrast_rgb_median"]>=GATES["sky_warm_lobe_spatial_contrast_rgb_median_min"],
            "sunward_paint_warmth_couples":vals["sunward_paint_warmth_gain_vs_failed_rgb_median"]>=GATES["car_sunward_paint_warmth_rgb_median_min"]}
    return vals,checks,rows,output


def plate(work, source, outputs):
    frames=(16,40,94,122)
    pictures=[source,*[outputs[name] for name in ARMS]]
    box=384
    big=Image.new("RGB",(len(pictures)*(box+11)+18, 57+len(frames)*(H+41)+10),(15,31,45))
    canvas=ImageDraw.Draw(big)
    font=ImageFont.truetype(str(ROOT/"research/report-fonts/NotoSansSC-Regular.ttf"),22)
    large=ImageFont.truetype(str(ROOT/"research/report-fonts/NotoSansSC-Bold.ttf"),26)
    canvas.text((10,8),"同母版 / 右侧低位日出 / 实际 Hypit 成片与反向投影消融",font=large,fill="#e6f0f5")
    labels=("原 H3 母版","冻结退回片","同一低位光向","仅反转落影","去除新增落影")
    for j,i in enumerate(frames):
        y=58+j*(H+41)
        for k,(name,stack) in enumerate(zip(labels,pictures,strict=True)):
            x=10+k*(box+11)
            canvas.text((x,y),f"{i/24:.2f} 秒  {name}",font=font,fill="#f0f4f7")
            big.paste(Image.fromarray(stack[i].astype(np.uint8)),(x,y+33))
    big.save(work/"same-time.jpg",quality=91)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    args=parser.parse_args()
    work=WORK/args.label
    work.mkdir(parents=True)
    dump(work/"frozen-gates.json",GATES|{"holdout_frames":HOLDOUT})
    orig, inputs, controls, provenance=synthesize()
    dump(work/"provenance.json",provenance)
    paths,delivery=deliver(work,inputs)
    vals, checks, rows, output=evaluate(paths, orig, inputs,controls)
    plate(work,orig,output)
    report={"scope":"specific 6-second right-side coastal sunrise correction; paired reverse-shadow and no-shadow controls",
            "gates":GATES,"measurements":vals,"checks":checks,"frame_checks":rows,"provenance":provenance,
            "hypit_delivery":delivery,"whole_video_visual_review": "see complete A/B and paired control cut",
            "claim_boundary":"Approximate 2.5D silhouette projection along one historically failed scene; no physically measured sun ephemeris or independent second mother; output measured, not a proxy.",
            "outputs":{name:{"file":str(path.relative_to(work)),"sha256":digest(path)} for name,path in paths.items()}}
    dump(work/"review.json",report)
    print(json.dumps({"checks":checks,"measurements":vals},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
