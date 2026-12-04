"""Check whether local brake light control transfers to a moving wet-road H3 shot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/quality-round/light-lamp"))
import experiment as exp
import lamp_crop
from guides import REF, gaussian, ramp, resize
from run import prepare_master
sys.path.insert(0, str(ROOT / "research/breakthrough-dec04/lamp"))
from retime import close_new_hypit_projects

WORK = ROOT / ".runtime/funding-pilot/root/wet-brake"
R2 = ROOT / "lienyu-h3-ad-workbench/r2/results/runs"
CASE = "rainy-layby-12109"
MASTER = R2 / f"{CASE}--base/video.mp4"
SOURCE_RECEIPT = MASTER.with_name("receipt.json")
MASKS = R2 / f"{CASE}--automatic/masks.npz"
SHA = "a91fa64e1500b93ee70ef9a8db616878dee29648b66853c678c14642a4446718"
N, H, W = exp.high.N, exp.H, exp.W
YY, XX = np.mgrid[:H, :W].astype(np.float32)
CLOCK = np.arange(N) / 24
# Original plate measured on 24-frame and intermediate anchors. Rows are near
# inner and outer center, half axes, and visible far assembly center/half axes.
ANCHORS = np.asarray([
    [24, 98,187, 145,180, 17,10, 39,13, -43,179, 14,12],
    [36, 104,196, 154,185, 17,10, 39,13, -34,184, 14,12],
    [48, 116,198, 173,185, 17,10, 37,13, -15,184, 15,12],
    [60, 139,201, 187,190, 17,10, 36,13, 3,187, 13,13],
    [72, 150,195, 199,186, 16,10, 34,13, 14,185, 14,13],
    [84, 168,196, 216,185, 16,10, 34,13, 26,184, 14,13],
    [96, 180,198, 225,189, 15,10, 31,13, 50,187, 14,13],
    [108,195,198, 239,192, 16,10, 30,13, 64,190, 14,13],
    [120,207,200, 250,192, 15,10, 30,13, 75,187, 13,13],
], dtype=np.float32)
WINDOWS = ((1.18,1.44,2.36,2.61),(2.99,3.22,4.37,4.71))
GAP = (CLOCK >= 2.63) & (CLOCK <= 2.97)
X, Y, CROP_W, CROP_H = 0, 118, 352, 266
CPU_W, CPU_H = 256, 192
START, COUNT = 19, 107


def soft(cx, cy, half_x, half_y, slope):
    nx = (XX-cx)/half_x
    ny = (YY-cy-slope*(XX-cx))/half_y
    return (1-ramp(np.hypot(nx,ny),.55,1.18)).astype(np.float32)


def schedule():
    return np.maximum.reduce([ramp(CLOCK,a,b)*(1-ramp(CLOCK,c,d)) for a,b,c,d in WINDOWS])


def load_inputs(owned):
    receipt = exp.read(SOURCE_RECEIPT)
    matte = exp.read(MASKS.with_name("receipt.json"))
    if exp.digest(MASTER) != SHA or receipt["video_sha256"] != SHA or receipt["status"] != "completed":
        raise ValueError("Original H3 moving source failed archive hash check")
    if matte["source_sha256"] != SHA or matte["mask_sha256"] != exp.digest(MASKS):
        raise ValueError("Moving source matte lost original source binding")
    sized,mother,sound = prepare_master(owned,(MASTER,SHA))
    with np.load(MASKS,allow_pickle=False) as saved:
        foreground = resize(saved["foreground"].astype(np.float32)) > .5
        protected = resize(saved["protected"].astype(np.float32)) > .5
    return exp.high.read(sized),foreground,protected,mother,sound,matter_proof(receipt,matte)


def matter_proof(receipt,matte):
    return {"original_h3_mother_sha256": SHA,"receipt_sha256": exp.digest(SOURCE_RECEIPT),
            "original_seed": receipt["seed"], "archived_native_generation_wall_s": receipt["elapsed_s"],
            "foreground_matte_sha256": matte["mask_sha256"],"source_condition":"independent moving H3 rainy lay-by mother"}


def build_guides(raw,foreground,protected):
    power = schedule().astype(np.float32)
    streams = {key:[] for key in ("guide","ab_guide","scope","lens","body","road","guard")}
    for i,image in enumerate(raw):
        coords = [np.interp(i,ANCHORS[:,0],values) for values in ANCHORS[:,1:].T]
        ix,iy,ox,oy,iw,ih,ow,oh,fx,fy,fw,fh = coords
        values = image.astype(np.float32)/255.
        rgb = REF.to_linear(values)
        luma = rgb @ REF.LUMA
        emission = ramp(values[:,:,0]-(.65*values[:,:,1]+.35*values[:,:,2]),.26,.61)
        actual_optics = .25+.75*ramp(values[:,:,0],.38,.86)
        near = np.maximum(.84*soft(ix,iy,iw,ih,-.25),soft(ox,oy,ow,oh,-.21))
        far = .77*soft(fx,fy,fw,fh,.35)
        core = np.maximum(near,far)*foreground[i]*emission*actual_optics
        lock = cv2.dilate(protected[i].astype(np.uint8),np.ones((3,3),np.uint8)) > 0
        guard = lock & (np.maximum(near,far)<.20)
        paint_gate = foreground[i] & (~lock) & (core<.07)
        body = np.maximum(gaussian(ox-1,oy+33,29,23),.56*gaussian(fx+5,fy+30,18,24))
        body *= paint_gate * ramp(YY,oy+9,oy+24)* (1-ramp(YY,315,324))
        # Keep a reflected strip below the chassis. The foreground and its
        # dilated border occlude that strip; it never writes on either wheel.
        floor = cv2.dilate(foreground[i].astype(np.uint8),np.ones((9,7),np.uint8))==0
        vx = (ox+ix)/2 - 5
        rprofile = (.70*gaussian(vx+11,353,37,40)+.30*gaussian(vx+21,379,46,34))
        rprofile *= ramp(YY,310,337)*floor*~guard
        rprofile *= (.92-.38*luma)
        case_window = (XX<CROP_W-2)&(YY>=Y+2)
        core *= case_window
        body *= case_window
        road = rprofile*case_window
        active = power[i]
        core_rgb = active*core[...,None]*np.asarray((.38,.10,.036),np.float32)
        body_rgb = active*body[...,None]*np.asarray((.065,.015,.007),np.float32)
        road_rgb = active*road[...,None]*np.asarray((.093,.026,.014),np.float32)
        scope = np.maximum.reduce((core,.75*body,.85*road))*(active>0.)
        output = np.rint(255*REF.to_rgb(np.clip(rgb+core_rgb+body_rgb+road_rgb,0.,1.))).astype(np.uint8)
        control = np.rint(255*REF.to_rgb(np.clip(rgb+core_rgb,0.,1.))).astype(np.uint8)
        output[scope<=.022]=image[scope<=.022]
        control[(core<.022)|(active==0)]=image[(core<.022)|(active==0)]
        output[guard]=image[guard]
        control[guard]=image[guard]
        for key,value in zip(streams,(output,control,scope,core,body,road,guard),strict=True):
            streams[key].append(value)
    return {**{k:np.stack(v) for k,v in streams.items()},"power":power}


def configure_crop():
    lamp_crop.X0,lamp_crop.Y0,lamp_crop.CROP_W,lamp_crop.CROP_H = X,Y,CROP_W,CROP_H
    lamp_crop.CPU_W,lamp_crop.CPU_H = CPU_W,CPU_H
    lamp_crop.START,lamp_crop.COUNT = START,COUNT


def make_preview(raw, controls):
    canvas=Image.new("RGB",(1152,4*204),"#162E3B")
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(ROOT/"research/report-fonts/NotoSansSC-Regular.ttf",19)
    for row,i in enumerate((39,66,87,102)):
        overlay=raw[i].copy().astype(np.float32)
        for k, tint in [('lens',(18,214,237)),('body',(255,169,57)),('road',(183,109,228))]:
            weight=controls[k][i]*.5
            overlay=overlay*(1-weight[...,None])+np.asarray(tint)[None,None,:]*weight[...,None]
        for col,picture in enumerate((raw[i],overlay,controls["guide"][i])):
            im=Image.fromarray(picture.astype(np.uint8)).resize((374,249)).crop((0,67,374,244))
            canvas.paste(im,(col*384+5,row*204+5))
        draw.text((9,row*204+180),f"{i/24:.2f} 秒  母版｜灯芯、保险杠与湿路引导｜交付前的参考目标",font=font,fill="white")
    canvas.save(WORK/"input-guide.jpg",quality=91)


def stage(raw,controls):
    cpu=WORK/"cpu"
    cpu.mkdir(exist_ok=True)
    paths=[cpu/f"{a}.mp4" for a in ("base","guide")]
    bounds=lamp_crop.bounds(controls["scope"])
    for inputs,path in zip((raw,controls["guide"]),paths,strict=True):
        if not path.exists():
            lamp_crop.encode_input(path,lamp_crop.cut(inputs))
    frozen={"crop_xywh":[X,Y,CROP_W,CROP_H],"cpu_size":[CPU_W,CPU_H],"crop_frames":[START,COUNT],
            "active_frames":bounds,"timing":WINDOWS,"bounds_marker":"xy baseline 576×384",
            "anchors":ANCHORS.tolist(),"inputs":{p.name:exp.digest(p) for p in paths}}
    state=WORK/"staging.json"
    if state.exists() and exp.read(state)!=json.loads(json.dumps(frozen)):
        raise ValueError("Staged inputs or controls moved after prior run")
    exp.dump(state,frozen)
    gates = WORK/"frozen-gates.json"
    definition = {
        "original": exp.GATES["lamp"],
        "within_shot": {"both_episodes_each_at_least_frames":16,"two_episode_total_at_least_frames":41,
                        "gap_at_least_frames":7,"gap_max_median_luma":1.3},
        "source": SHA, "stage_sha256": exp.digest(state),
    }
    if gates.exists() and exp.read(gates) != definition:
        raise ValueError("Readout gates no longer match the frozen trial")
    if not gates.exists():
        exp.dump(gates, definition)
    make_preview(raw,controls)
    return cpu,paths


def metric(source, candidate, control, raw, final, a):
    result, traces = exp.lamp_metrics(source,raw,control,candidate,a,final)
    signals={k:np.asarray(v) for k,v in traces.items()}
    groups=[(CLOCK>=b)&(CLOCK<=c)&(a["power"]>.91) for _,b,c,_ in WINDOWS]
    common=(signals["lens_luma"]>5)&(signals["bumper_luma"]>.4)&(signals["ground_luma"]>1.1)
    each=[int((g&common).sum()) for g in groups]
    gap={k:float(np.median(np.abs(v[GAP]))) for k,v in signals.items()}
    result["strict_gates"] = {key:bool(value) for key,value in result["strict_gates"].items()}
    result["new_transfer_checks"]={
        "separate_command_episodes":min(each)>=16,
        "gap_returns_to_original":int(GAP.sum())>=7 and max(gap.values())<=1.3,
        "both_shots_cover_time":int(sum(each))>=41,
    }
    result["three_receiver_plateau_frames_by_event"]=each
    result["gap_abs_luma_medians"]=gap
    result["series"]={k:v.tolist() for k,v in signals.items()}
    return result


def run(stage_only):
    configure_crop()
    cv2.setNumThreads(1)
    WORK.mkdir(parents=True,exist_ok=True)
    now=time.monotonic()
    with close_new_hypit_projects(WORK):
        raw,fg,guard,mother,sound,proof=load_inputs(WORK)
        controls=build_guides(raw,fg,guard)
        cpu,paths=stage(raw,controls)
        if stage_only:
            peaks=((k,float(np.median([np.mean(im[im>threshold]) if (im>threshold).any() else 0.
                for im in controls[k][controls["power"]>.91]]))) for k,threshold in (("lens",.45),("body",.25),("road",.23)))
            print({"moving_shot":proof,"maps":dict(peaks)},flush=True)
            return
        neutral,ae=lamp_crop.job("encode",paths[0],cpu/"base-encode","dequant")
        guide,be=lamp_crop.job("encode",paths[1],cpu/"guide-encode","dequant")
        fitted,projection=lamp_crop.fit(lamp_crop.open_latent(neutral),lamp_crop.open_latent(guide),lamp_crop.cut(controls["scope"]))
        intervention=cpu/"isolation-rank-three.latent"
        lamp_crop.write_latent(intervention,fitted)
        before,ad=lamp_crop.job("decode",neutral,cpu/"base-decode","dequant")
        after,bd=lamp_crop.job("decode",intervention,cpu/"isolated-decode","dequant")
        delta=lamp_crop.from_cpu(after).astype(np.int16)-lamp_crop.from_cpu(before)
        full=np.zeros_like(raw,dtype=np.int16)
        for i,frame in enumerate(delta,START):
            full[i,Y:Y+CROP_H,X:X+CROP_W]=cv2.resize(frame,(CROP_W,CROP_H),interpolation=cv2.INTER_LINEAR)
        final=exp.compose("lamp",raw,controls,full,True)
        final[controls["scope"]<=.022]=raw[controls["scope"]<=.022]
        final[controls["guard"]]=raw[controls["guard"]]
        folder,manifest=exp.perform_hypit(WORK,final,controls["ab_guide"],(MASTER,SHA),mother,sound,"wet-transfer")
        outputs=[exp.high.read(folder/f"{k}.mp4") for k in ("master","ab","improved")]
    scores=metric(outputs[0],outputs[2],outputs[1],raw,final,controls)
    locked=exp.read(WORK/"frozen-gates.json")
    if exp.digest(WORK/"staging.json")!=locked["stage_sha256"] or exp.GATES["lamp"]!=locked["original"]:
        raise ValueError("Frozen lamp gates or staged inputs changed")
    exp.report_images("lamp",folder/"actual-comparison.jpg",outputs)
    proof.update({"controls_sha256":exp.digest(WORK/"staging.json"),"native_job_evidence":[ae,be,ad,bd],
                  "isolated_projection":projection,"actual_heldout_mother":True,"new_h3_main_calls":0})
    result={"input_proof":proof,"frozen_gates":locked,"results":scores,"actual_hypit":manifest,"stage_wall_s":round(time.monotonic()-now,3)}
    result["numeric_pass"]=all(scores["strict_gates"].values()) and all(scores["new_transfer_checks"].values())
    exp.dump(folder/"summary.json",result)
    print(json.dumps({"gates":scores["strict_gates"],"new":scores["new_transfer_checks"],"photometry":scores["full_on_median_luma_delta"],
                      "supported":scores["three_receiver_plateau_frames_by_event"],"artifact":str(folder)},ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage-only",action="store_true")
    run(parser.parse_args().stage_only)
