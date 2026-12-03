"""Retain the 9208 forest master geometry while editing cobalt paint in an original-H3 crop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from run import (ROOT, HERE, WORK, WIDTH, HEIGHT, FRAMES, LUMA,
                 digest, demand_hash, metrics, quantile, read, write, present)

SOURCE_KEY = "holdout--vehicle.paint_color--forest-arrival--seed-9208"
SOURCE_DIR = ROOT / "lienyu-h3-localized-edit/results/runs"
MOTHER_DIR = SOURCE_DIR / (SOURCE_KEY + "--T0")
COMPARISON_DIR = SOURCE_DIR / (SOURCE_KEY + "--M1")
MOTHER = MOTHER_DIR / "video.mp4"
REFERENCE = COMPARISON_DIR / "video.mp4"
STUDY = json.loads((HERE / "forest.json").read_text())
COUNT, CPU_H, CPU_W = STUDY["native_crop_shape"]
UPPER, CROP_H = STUDY["source_crop_top_y"], STUDY["source_crop_height"]
OUT = WORK / "forest-9208-v2"
PRIOR_PREFLIGHT = WORK / "forest-9208"
CPU = ROOT / "research/quality-round/cpu-vae/run.py"
FRESH = ROOT / ".runtime/fresh100"
sys.path.insert(0, str(ROOT / "research/fresh100"))


def smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0., 1.)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def make_support(source, reference):
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    time = np.arange(FRAMES)
    mixasc = lambda name: np.interp(time, STUDY["frames"], STUDY[name])
    nx, fw, bw, wy = [mixasc(x) for x in ("nose_x", "front_wheel_x", "rear_wheel_x", "wheel_y")]
    alpha = np.zeros((FRAMES, HEIGHT, WIDTH), np.float32)
    guard = np.zeros_like(alpha)
    guide = source.copy()
    palette_samples = reference[80:140:7, 171:192, 204:237, :].astype(np.float32)
    palette = float(np.median(palette_samples[..., 2] - palette_samples[..., 0]))
    if not 27 <= palette <= 115:
        raise RuntimeError("Independent blue paint reference sample is not credible")
    # Independent, manually approved source silhouette at the mature side view.
    # Translate to tracked nose and allow for the early scale from wheel-to-nose distance.
    template = np.asarray([[-351,148],[-331,146],[-304,139],[-277,124],[-247,117],
                           [-208,115],[-182,118],[-152,131],[-128,144],[-105,150],
                           [-72,150],[-45,155],[-23,165],[-9,176],[-2,186],[-4,205],
                           [-11,215],[-310,216],[-342,214],[-351,198]],dtype=np.float32)
    geometric = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=bool)
    for i, shot in enumerate(source):
        pic = shot.astype(np.float32)
        luminance = pic @ LUMA
        red = pic[..., 0] - np.maximum(pic[..., 1], pic[..., 2])
        front = ((xx - fw[i]) / 29) ** 2 + ((yy - wy[i]) / 31) ** 2
        rear = ((xx - bw[i]) / 30) ** 2 + ((yy - wy[i]) / 30) ** 2
        wheel = 1 - smooth(np.minimum(front, rear), .78, 1.06)
        glass = (((xx - (nx[i] - 206)) / 67) ** 2 + ((yy - 136) / 17) ** 2)
        glass = 1 - smooth(glass, .81, 1.02)
        optical = np.maximum(wheel, glass)
        # Exclude near-white lens and glints without obscuring the coloured diffuse paint;
        # the inherited flickering background never enters the measured car envelope.
        extent = np.zeros((HEIGHT,WIDTH),np.uint8)
        bounds = template * np.array([np.clip((nx[i]-fw[i])/67., .94, 1.09),1.],np.float32)
        bounds[:,0] += nx[i]
        cv2.fillPoly(extent,[np.rint(bounds).astype(np.int32)],1)
        editable = extent.astype(bool)
        geometric[i] = editable
        near_red = smooth(cv2.GaussianBlur(red, (0,0), 1.1), 17, 43)
        paint = smooth(red, 13, 46) * near_red * smooth(luminance, 12, 33) * (1 - optical) * editable
        paint[optical >= .70] = 0
        paint[paint < .028] = 0
        guard[i] = optical * ((yy >= 113) & (yy <= 243) & (xx <= nx[i]) & (xx >= nx[i] - 365))
        alpha[i] = paint
        br = palette * (.62 + .37 * smooth(luminance, 28, 103))
        gr = br * .28
        base_r = luminance - LUMA[1]*gr - LUMA[2]*br
        reference_palette = np.stack([base_r,base_r+gr,base_r+br],axis=-1)
        accepted = np.minimum(paint * 1.22, 1.)
        delta = (reference_palette - pic) * accepted[...,None]
        room = np.where(delta >= 0., np.maximum(246. - pic, 0.), pic)
        safe = np.minimum(1., np.min(room / np.maximum(np.abs(delta), 1.e-6), axis=-1))
        guide[i] = np.rint(np.clip(pic + safe[..., None] * delta, 0, 255)).astype(np.uint8)
    return guide, alpha, guard, palette, geometric


def cut(pics, pad=False):
    cropped = np.stack([cv2.resize(p[UPPER:UPPER+CROP_H], (CPU_W,CPU_H),
                                   interpolation=cv2.INTER_AREA) for p in pics])
    if pad:
        cropped = np.concatenate([cropped, np.repeat(cropped[-1:], COUNT-FRAMES, axis=0)])
    return cropped


def cropped_input(path, pics):
    subprocess.run(
        ["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s",f"{CPU_W}x{CPU_H}","-framerate","24","-i","-","-c:v","libx264","-qp","0",
         "-threads","2","-pix_fmt","yuv420p",path],
        input=cut(pics,pad=True).tobytes(), timeout=35, check=True)


def board(path, mother, guide, support, guard, video_open=None, video_candidate=None, candidate_labels=None):
    font = present.font
    panel = Image.new("RGB", (1600, 1180), "#142432")
    d = ImageDraw.Draw(panel)
    local_labels=candidate_labels or ("局部潜变量直接差分", "新隔离 VAE + Hypit")
    for col, label in enumerate((
            "原 H3 林间母版",
            "旧定向重放 M1" if video_open is not None else "位置、可写与保护区",
            local_labels[0] if video_candidate is not None else "同镜头材料引导",
            local_labels[1] if video_candidate is not None else "保护区与可写区复核")):
        d.text((20+396*col,65), label, font=font(25,True), fill="#bfdae3")
    d.text((20,13), "林间独立验证｜红色跑车变钴蓝，车身姿态与原背景留住", font=font(33,True),fill="white")
    for row, frame in enumerate((40, 64, 104, 134)):
        base=mother[frame]
        guard_layer = guard[frame][...,None]*np.array([255,164,0],np.float32)
        alpha_layer = support[frame][...,None]*np.array([12,218,232],np.float32)
        paint = np.rint(np.clip(.67*base + .55*guard_layer + .55*alpha_layer,0,255)).astype(np.uint8)
        videos=(base,video_open[frame] if video_open is not None else paint,
                video_candidate[0][frame] if video_candidate is not None else guide[frame],
                video_candidate[1][frame] if video_candidate is not None else paint)
        for col, pix in enumerate(videos):
            x,y=20+396*col,105+264*row
            panel.paste(Image.fromarray(pix),(x,y))
            d.rounded_rectangle((x+6,y+6,x+105,y+35),5,fill="#142432")
            d.text((x+13,y+8),f"{frame/24:.2f} 秒",font=font(19),fill="white")
    panel.save(path,quality=95,subsampling=0)


def stage():
    OUT.mkdir(parents=True,exist_ok=True)
    source_names = (MOTHER, REFERENCE)
    proofs = [json.loads((f.parent/"receipt.json").read_text()) for f in source_names]
    for file, receipt in zip(source_names, proofs, strict=True):
        demand_hash(file,receipt["video_sha256"])
    source, reference = [read(p) for p in source_names]
    target, alpha, guard, palette, geometric = make_support(source,reference)
    changed = np.any(source!=target,axis=-1)
    safe = (guard >= .70) | (alpha == 0)
    counts=np.count_nonzero(alpha >= .42, axis=(1,2))
    supported_frames=np.flatnonzero(counts>=55)
    if (len(supported_frames)<STUDY["strict"]["visible_frames_min"] or not np.any(changed)
            or np.any(changed & safe) or np.any(changed & ~geometric)):
        raise ValueError("Preflight car paint support is incomplete or changed a protected pixel")
    assert not np.any(alpha[:,:UPPER])
    for file,pics in ((OUT/"neutral-input.mp4",source),(OUT/"guide-input.mp4",target)):
        if not file.exists():
            cropped_input(file,pics)
    proof={"preflight_rgb_supported_frames":len(supported_frames),"visible_car_from_frame":int(supported_frames.min()),
           "visible_car_until_frame":int(supported_frames.max()),"core_paint_pixels_P10":quantile(counts[supported_frames],10),
           "changed_paint_pixel_frames":int(changed.sum()),"changed_protected_pixel_frames":int((changed & safe).sum()),
           "changed_outside_source_silhouette":int((changed & ~geometric).sum()),
           "source_h3_sha256":digest(MOTHER),"archive_full_replay_sha256":digest(REFERENCE),
           "archive_full_replay_palette_blue_minus_red_rgb":palette,
           "crop_source_rect":[0,UPPER,WIDTH,UPPER+CROP_H],"vae_shape":[COUNT,CPU_H,CPU_W],
           "standalone_spec_sha256":digest(HERE/"forest.json"),
           "cpu_input_sha256s":[digest(OUT/name) for name in ("neutral-input.mp4","guide-input.mp4")]}
    save=OUT/"preflight.json"
    if not save.exists():
        save.write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n")
    elif json.loads(save.read_text()) != proof:
        raise ValueError("Preflight does not belong to the staged CPU inputs")
    board(OUT/"preflight.jpg",source,target,alpha,guard)
    print(f"Preflight passed for {len(supported_frames)} measured paint frames; target and neutral are locked to original master",flush=True)
    return source, reference, target, alpha, guard, proof


def cpu_job(key, op, source):
    workspace=OUT/key
    result=workspace/("code.latent" if op=="encode" else "hero.mp4")
    receipt=workspace/"receipt.json"
    if not result.is_file() or not receipt.is_file():
        subprocess.run([sys.executable,CPU,op,source,"--out",workspace,"--width",str(CPU_W),"--height",str(CPU_H),
                        "--frames",str(COUNT),"--matrix","dequant","--timeout","1000"],
                        check=True,timeout=1040)
    record=json.loads(receipt.read_text())
    demand_hash(source,record["input_sha256"])
    demand_hash(result,record["output_sha256"])
    if not (record["resident_processes_unchanged"] and record["checkpoint_disk_identity_unchanged"]
            and not record["production_weight_written"] and record["worker_queue_submissions"]==0):
        raise RuntimeError("Original H3 CPU research altered an installed production component")
    return result,record


def read_crop_latent(path):
    data=path.read_bytes()
    offset=8+struct.unpack_from("<Q",data)[0]
    spec=json.loads(data[8:offset])["latent_tensor"]
    begin,end=spec["data_offsets"]
    if spec["dtype"]!="F32" or end-begin!=4*int(np.prod(spec["shape"])):
        raise ValueError("Invalid original H3 CPU crop tensor")
    return np.frombuffer(data[offset+begin:offset+end],dtype="<f4").reshape(spec["shape"])


def write_crop_latent(path, tensor):
    content=np.ascontiguousarray(tensor,dtype="<f4")
    header=json.dumps({"latent_format_version_0":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},
                       "latent_tensor":{"dtype":"F32","shape":list(content.shape),"data_offsets":[0,content.nbytes]}},
                      separators=(",",":")).encode()
    header+=b" "*(-len(header)%8)
    path.write_bytes(struct.pack("<Q",len(header))+header+content.tobytes())


def fit_code(neutral_file, target_file, scope):
    from edit_batch import projection
    if not (FRESH/"private-projection.json").is_file():
        raise FileNotFoundError("The verified stock projection cache is required")
    neutral, target=(read_crop_latent(p) for p in (neutral_file,target_file))
    if neutral.shape!=target.shape or neutral.shape[1]!=24 or not np.isfinite(target).all():
        raise RuntimeError("Unexpected original H3 video latent at crop")
    weight, _, _, scale, fingerprint=projection(FRESH)
    _, _, times,h,w=neutral.shape
    frames=[min(COUNT-1,17*(i//5)+4*(i%5)) for i in range(times)]
    def projected(size):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        small=np.stack([cv2.resize(cv2.dilate(scope[i],kernel),(w,h),interpolation=cv2.INTER_AREA) for i in frames])
        return smooth(small,.012,.63)[None,None]
    region=projected(11)
    core=projected(3)
    cutoff=np.clip(1.17*region-1.05*core,0.,.93).reshape(-1,1)
    delta=region*(target-neutral)
    norm=lambda val: np.moveaxis(val[0],0,-1).reshape(-1,24).astype(np.float64)*scale
    paint=norm(delta)
    design=paint*cutoff
    wish=-(paint @ weight.T)*cutoff
    enabled=cutoff[:,0]>.08
    held=enabled & (np.repeat(np.arange(times),h*w)%4==2)
    learn=enabled & ~held
    if min(int(held.sum()),int(learn.sum()))<10:
        raise ValueError("Not enough sampled crop-boundary latent cells")
    train_x,train_y=design[learn],wish[learn]
    gram=train_x.T@train_x
    coef=np.linalg.solve(gram+(np.trace(gram)*.035/24+1.e-9)*np.eye(24),train_x.T@train_y).T
    u,s,v=np.linalg.svd(coef,full_matrices=False)
    rank=(u[:,:3]*s[:3])@v[:3]
    rank*=min(1.,.034*np.linalg.norm(weight)/max(np.linalg.norm(rank),1.e-12))
    pred=design@rank.T
    before=float(np.sqrt(np.mean(wish[held]**2)))
    after=float(np.sqrt(np.mean((wish[held]-pred[held])**2)))
    if not after<before or np.linalg.matrix_rank(rank)!=3:
        raise ValueError("Isolated rank-three projection did not improve held-out boundaries")
    offset=(design@np.linalg.solve(weight,rank).T)/scale
    out=neutral+(delta+np.moveaxis(offset.reshape(times,h,w,24),-1,0)[None]).astype(np.float32)
    outside=np.broadcast_to(region==0,neutral.shape)
    maximum=float(np.max(np.abs(norm(out-neutral)@weight.T-((paint@weight.T)+pred))))
    if not np.array_equal(neutral[outside],out[outside]) or maximum>1.e-5:
        raise ValueError("Unsupported latent write or broken projection equivalence")
    target=OUT/"isolated-paint-rank3.latent"
    write_crop_latent(target,out)
    return target, {"rank":3,"boundary_heldout_cells":int(held.sum()),"boundary_train_cells":int(learn.sum()),
                    "shape":list(out.shape),"before_rmse":before,"after_rmse":after,
                    "native_projection_sha256":fingerprint,"outside_latent_changed":0,
                    "isolated_equivalence_maximum":maximum,"output_sha256":digest(target),"production_written":False}


def from_cpu(clip):
    raw=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",clip,"-an",
                                 "-frames:v",str(FRAMES),"-pix_fmt","rgb24","-f","rawvideo","-"],timeout=30)
    return np.frombuffer(raw,np.uint8).reshape(FRAMES,CPU_H,CPU_W,3)


def build_native(alpha):
    previous_neutral=PRIOR_PREFLIGHT/"neutral-encode"
    if (previous_neutral/"receipt.json").is_file() and not (OUT/"neutral-encode").exists():
        n_record=json.loads((previous_neutral/"receipt.json").read_text())
        if digest(OUT/"neutral-input.mp4")==n_record["input_sha256"]:
            shutil.copytree(previous_neutral,OUT/"neutral-encode")
    n,n_receipt=cpu_job("neutral-encode","encode",OUT/"neutral-input.mp4")
    t,t_receipt=cpu_job("guide-encode","encode",OUT/"guide-input.mp4")
    edited,projection=fit_code(n,t,cut(alpha,pad=True))
    plain,p_receipt=cpu_job("neutral-decode","decode",n)
    active,a_receipt=cpu_job("isolated-decode","decode",edited)
    return plain,active,projection,[n_receipt,t_receipt,p_receipt,a_receipt]


def delivery(master, variants, work, crf=2):
    raw=work/"raw"
    raw.mkdir(parents=True,exist_ok=False)
    for i,pix in enumerate(variants,1):
        write(raw/f"variant-{i:03}.mp4",pix)
    env,_=present.encoder(work,crf)
    result=work/"delivery"
    subprocess.run([sys.executable,ROOT/"research/fresh100/delivery.py","--master",master,
                    "--decoded",raw,"--count",str(len(variants)),"--group-size",str(len(variants)),
                    "--jobs","1","--output",result,"--work",work/"hypit"],env=env,timeout=190,check=True)
    ledger=json.loads((result/"delivery.json").read_text())
    if (not ledger["audio"]["pcm_identical_to_source"] or ledger["master"]["source_sha256"]!=digest(master)
            or ledger["video"]!={"width":384,"height":256,"frames":144,"fps":24,"duration_s":6.}):
        raise ValueError("New forest Hypit did not retain original media timing")
    vids=[result/item["file"] for item in [ledger["master"],*ledger["variants"]]]
    for i,item in enumerate([ledger["master"],*ledger["variants"]]):
        demand_hash(vids[i],item["file_sha256"])
        if i:
            demand_hash(raw/f"variant-{i:03}.mp4",item["source_sha256"])
        if item["decoded_pcm_sha256"]!=ledger["master"]["decoded_pcm_sha256"]:
            raise ValueError("Forest output PCM hash differs from the original clip")
    return vids,ledger


def numeric_gate(stats):
    t=STUDY["strict"]
    checks={
        "color_coverage_all_visible":stats["valid_paint_frames"]>=t["visible_frames_min"],
        "color_direction_p10":stats["paint_progress_p10"]>=t["paint_progress_p10_min"],
        "color_direction_median":stats["paint_progress_median"]>=t["paint_progress_median_min"],
        "color_flicker_p95":stats["paint_relative_color_flicker_p95"]<=t["color_flicker_p95_max"],
        "color_flicker_peak":stats["paint_relative_color_flicker_max"]<=t["color_flicker_max"],
        "tracked_luma_texture":stats["source_luma_texture_correlation_median"]>=t["luma_texture_corr_median_min"],
        "tracked_luma_gain_low":stats["source_luma_texture_gain_p10"]>=t["luma_texture_gain_p10_min"],
        "tracked_luma_gain_high":stats["source_luma_texture_gain_p90"]<=t["luma_texture_gain_p90_max"],
        "outside_edit":stats["exterior_mean_rgb_by_frame_p95"]<=t["outside_mean_rgb_frame_p95_max"],
        "protected_glass_and_wheels":stats["guard_mean_rgb_by_frame_p95"]<=t["glass_wheels_mean_rgb_frame_p95_max"],
    }
    return checks


def finish(tag, publish):
    source,reference,target,alpha,guard,preflight=stage()
    start=time.monotonic()
    plain,active,projection,receipts=build_native(alpha)
    box=from_cpu(active).astype(np.float32)-from_cpu(plain)
    rgb_delta=np.zeros(source.shape,np.float32)
    for i,frame in enumerate(box):
        rgb_delta[i,UPPER:UPPER+CROP_H]=cv2.resize(frame,(WIDTH,CROP_H),interpolation=cv2.INTER_LINEAR)
    alpha_rgb=np.minimum(1.,1.46*alpha)*(1.-guard)
    pre=np.rint(np.clip(source+alpha_rgb[...,None]*rgb_delta,0,255)).astype(np.uint8)
    # The coast version needed only a blue/red opponent correction. A red
    # source near the gamut edge transfers the complete equal-luma target
    # residual, including the green channel, to avoid a magenta finish.
    color_gap=target.astype(np.float32)-pre
    chroma=color_gap-(color_gap@LUMA)[...,None]
    cap=np.minimum(1.,45./np.maximum(.78*np.max(np.abs(chroma),axis=-1),1.e-6))
    adjustment=(.78*cap*np.minimum(1.,1.26*alpha)*(1-guard))[...,None]*chroma
    room=np.where(adjustment>=0.,249.-pre,pre)
    gamut=np.minimum(1.,np.min(np.maximum(room,0)/np.maximum(np.abs(adjustment),1.e-6),axis=-1))
    after=np.rint(np.clip(pre+adjustment*gamut[...,None],0,255)).astype(np.uint8)
    if any(np.any(v[alpha==0]!=source[alpha==0]) for v in (pre,after)):
        raise ValueError("Finishing changed any original protected pixel outside paint")
    location=OUT/tag
    vids,ledger=delivery(MOTHER,[pre,after],location)
    base,before,final=[read(v) for v in vids]
    poor,negative,original,good=[metrics(base,c,target,alpha,guard) for c in (reference,base,before,final)]
    rejected=numeric_gate(poor)
    if all(rejected.values()):
        raise ValueError("Full-replay geometry negative control unexpectedly indistinguishable")
    summary={"scope":"independent original H3 forest-arrival 9208 six-second master, single cobalt",
             "new_original_h3_video_jobs":0,"new_vae_cpu_jobs":sum(not x.get("cache_hit",False) for x in receipts),
             "new_npu_jobs":0,"native_jobs":receipts,"native_projection":projection,"preflight":preflight,
             "hypit_ledger_sha256":digest(location/"delivery/delivery.json"),
             "phase_wall_s":round(time.monotonic()-start,3),
             "hypit_build_ids":[x["build_id"] for x in ledger["hypit_builds"]],
             "hypit_output_records":[ledger["master"],*ledger["variants"]],
             "original_audio_samples_per_channel":ledger["audio"]["source_samples_per_channel"],
             "before_original_h3_crop":original,"before_checks":numeric_gate(original),
             "after_original_h3_crop_and_shared_chroma":good,"strict_checks":numeric_gate(good),
             "full_replay_negative":poor,"full_replay_checks":rejected,
             "no_change_negative":negative,"no_change_checks":numeric_gate(negative),
             "preencode_rgb_outside_support_changed":0,"scope_boundaries":["partially occluded entry frames rely on tracked crop",
                          "single forest mother and cobalt; source carries a brief red lighting artifact",
                          "archived full-replay render contributes sampled chroma only, no output pixels"]}
    summary["strict_pass"]=all(summary["strict_checks"].values())
    png=location/"forest-compare.jpg"
    board(png,base,target,alpha,guard,reference,(before,final))
    dest=location/"report.json"
    dest.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    if publish:
        wanted=HERE/"evidence"
        wanted.mkdir(exist_ok=True)
        for path,name in zip(vids,("forest-first-master.mp4","forest-native-crop-before.mp4","forest-first-candidate.mp4"), strict=True):
            shutil.copyfile(path,wanted/name)
        shutil.copyfile(png,wanted/"forest-first-compare.jpg")
        shutil.copyfile(dest,wanted/"forest-first-receipt.json")
    print(f"Strict forest gates {sum(summary['strict_checks'].values())}/10, variant={vids[-1]}, report={dest}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage-only",action="store_true")
    cli.add_argument("--label",default="final")
    cli.add_argument("--publish",action="store_true")
    args=cli.parse_args()
    if args.stage_only:
        stage()
    else:
        finish(args.label,args.publish)
