"""Compare phase-locked cabin lighting with a failed forest H3 night delivery."""
from __future__ import annotations

import argparse
import importlib.util
import json
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LAB = ROOT / ".runtime/mixed-order-pilot"
DEFAULT_WORK = ROOT / ".runtime/transfer-validation/scene"
MASTER = ROOT / "lienyu-h3-localized-edit/results/runs/holdout--vehicle.paint_color--forest-arrival--seed-9207--T0/video.mp4"
REFERENCE = ROOT / "research/mixed-order-pilot/media/time-03-repair.mp4"
W, H, N, FPS = 384, 256, 144, 24
Y, X = np.mgrid[:H, :W].astype(np.float32)
XLINE = np.array([0, 12, 24, 36, 48, 60, 72, 84, 96, 112, 128, 143])
AXLE = np.interp(np.arange(N), XLINE, [-85, -24, 48, 112, 176, 235, 267, 280, 283, 286, 286, 285])
TOP = np.interp(np.arange(N), XLINE, [120, 116, 112, 112, 102, 100, 101, 102, 104, 104, 105, 105])
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def ff(*args, source=None):
    return subprocess.run([str(arg) for arg in args], input=source, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=True, timeout=180).stdout


def read(path):
    raw = ff("ffmpeg", "-nostdin", "-v", "error", "-threads", 1, "-i", path, "-an",
             "-frames:v", N, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    pictures = np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3)
    if pictures.shape != (N, H, W, 3):
        raise ValueError(f"Media clock or size changed: {path.name}")
    return pictures


def write(path, rgb):
    ff("ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{W}x{H}", "-r", FPS, "-i", "-", "-c:v", "libx264rgb", "-crf", 0,
       "-preset", "veryfast", path, source=rgb.tobytes())


def original_pair():
    old = LAB / "orders/time-03/repair"
    base = LAB / "base/forest"
    render, control, prior = (load(old / name) for name in ("render.json", "controls.json", "delivery.json"))
    anchored = load(MASTER.with_name("receipt.json"))
    checks = load(MASTER.with_name("replay-verification.json"))
    if (anchored["video_sha256"] != digest(MASTER) or control["source_sha256"] != anchored["video_sha256"]
            or set(checks.values()) != {True} or prior["video_sha256"] != digest(REFERENCE)):
        raise ValueError("Original H3 master or historical actual Hypit output changed")
    old_weight = render["weight"]
    if (old_weight["applied_rank"] != 3 or old_weight["production_weights_written"]
            or old_weight["activation_rmse_after"] >= old_weight["activation_rmse_before"]):
        raise ValueError("Historical isolated VAE fit did not qualify")

    def signed(directory, verb, input_path, output_path):
        note = load(directory / f"{verb}.json")
        if (note["operation"] != verb or note["model"] != MODEL
                or note["input_sha256"] != digest(input_path) or note["output_sha256"] != digest(output_path)
                or note["history_status"]["status_str"] != "success"):
            raise ValueError("Unexpected original H3 VAE input or output")
        return {key: note[key] for key in ("operation", "model", "input_sha256", "output_sha256", "seconds")}

    anchor = base / "decode.mp4"
    edit = old / "vae-edited/decode.mp4"
    notes = [
        signed(base, "encode", base / "rgb-padded.mp4", base / "code.latent"),
        signed(base, "decode", base / "code.latent", anchor),
        signed(old / "vae-target", "encode", old / "guide-padded.mp4", old / "vae-target/code.latent"),
        signed(old / "vae-edited", "decode", old / "changed.latent", edit),
    ]
    if render["native_decoded_job"] != load(old / "vae-edited/decode.json")["prompt_id"]:
        raise ValueError("Rank-three render did not produce the assigned model output")
    return read(edit).astype(np.float32) - read(anchor), {
        "original_h3_source_sha256": digest(MASTER),
        "prior_rejected_hypit_sha256": digest(REFERENCE),
        "old_control_sha256": control["controls_sha256"],
        "historical_native_job_receipts": notes,
        "historical_isolated_weights": old_weight,
        "new_text_video_calls": 0,
        "new_vae_calls": 0,
    }


def smooth(low, high, field):
    a = np.clip((field-low) / (high-low), 0, 1)
    return a*a*(3-2*a)


def blur(frame, sigma):
    return cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigma)


def warp(frame, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame.astype(np.float32), matrix, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def register(src):
    def normalized(frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return cv2.createCLAHE(2.0, (8, 8)).apply(grey)

    mask = ((X > 57) & (X < 331) & (Y > 11) & (Y < 91)).astype(np.uint8)
    anchor = normalized(src[61])
    p = cv2.goodFeaturesToTrack(anchor, 150, .015, 4, mask=mask)
    shifts, counts = [], []
    for frame in src:
        b, good, _ = cv2.calcOpticalFlowPyrLK(anchor, normalized(frame), p, None, winSize=(15, 15), maxLevel=2)
        diff = (b - p).reshape(-1, 2)[good.flatten() > 0]
        plausible = diff[np.linalg.norm(diff, axis=1) <= 6.0]
        counts.append(len(plausible))
        shifts.append(np.median(plausible, axis=0) if len(plausible) >= 18 else np.array([0., 0.]))
    values = np.stack(shifts)
    return np.stack([np.median(values[max(0, i-2):i+3], axis=0) for i in range(N)]), counts


def mask_polygon(i):
    axle = AXLE[i]
    base = np.array([[-276,158],[-271,143],[-230,135],[-185,112],[-156,101],
                     [-111,98],[-82,104],[-49,125],[-18,137],[31,141],
                     [55,147],[82,161],[82,179],[74,197],[27,206],[17,208],
                     [-26,207],[-188,210],[-215,211],[-255,204],[-273,189]], np.float32)
    base[:,0] += axle
    base[:,1] += (TOP[i]-103)*smooth(186.,96.,base[:,1])
    image = np.zeros((H, W), np.uint8)
    cv2.fillPoly(image, [np.rint(base).astype(np.int32)], 1)
    return image


def temporal_quantile(samples, hidden):
    """Exact 39th percentile over available samples, in bounded strips."""
    out = np.empty(samples.shape[1:],np.float32)
    for start in range(0,H,16):
        end=min(H,start+16)
        values = samples[:,start:end].copy()
        count = np.count_nonzero(~hidden[:,start:end],axis=0)
        values[hidden[:,start:end]] = np.inf
        values.sort(axis=0)
        qpos = .39*np.maximum(count-1,0)
        low = np.floor(qpos).astype(np.int32)
        high = np.ceil(qpos).astype(np.int32)
        a = np.take_along_axis(values,low[None,...,None],axis=0)[0]
        b = np.take_along_axis(values,high[None,...,None],axis=0)[0]
        a[count==0] = 0
        b[count==0] = 0
        part = (qpos-low)[...,None]
        step = b-a
        mixed = np.where(part<.5, a+part*step, b-(1.-part)*step)
        out[start:end] = mixed
        out[start:end][count==0] = np.nan
    return out


def temporal_plates(src, shifts, car):
    normalized = np.stack([warp(p, -dx, -dy) for p, (dx, dy) in zip(src, shifts, strict=True)])
    # The road plate must reject the changing cast/contact shadow as
    # well as the vehicle silhouette. Before the car arrives, use only
    # approach frames where the marked road coordinate was still exposed.
    masks = []
    for i, (dx, dy) in enumerate(shifts):
        spread = (cv2.dilate(car[i], np.ones((9, 13), np.uint8)) > 0)
        shadow_envelope = ((X > AXLE[i]-288.) & (X < AXLE[i]+96.)
                           & (Y > 165))
        spread |= shadow_envelope
        if i >= 72:
            spread |= Y > 155
        masks.append(warp(spread,-dx,-dy)>.001)
    plate = temporal_quantile(normalized,np.stack(masks))
    present = np.isfinite(plate).all(axis=-1)
    plate[~present] = 0
    backgrounds = [warp(plate, dx, dy) for dx,dy in shifts]
    availability = [warp(present, dx,dy) > .97 for dx,dy in shifts]
    return backgrounds, availability


def suppress(src, shifts, car):
    background, availability = temporal_plates(src, shifts, car)
    result, intensity = [], []
    for i, (pix, bkg, usable, visible) in enumerate(zip(src, background, availability, car, strict=True)):
        picture = pix.astype(np.float32)
        # Keep neighboring car views close in image time and pose. Local
        # patches are translated in X by their annotated axle registration.
        window = range(max(0, i-12), min(N,i+13), 3)
        samples = [warp(src[j], AXLE[i]-AXLE[j], (TOP[i]-TOP[j])*.60) for j in window
                   if abs(AXLE[i]-AXLE[j]) <= 53]
        body = np.percentile(samples, 35, axis=0).astype(np.float32)
        soft_car = blur(visible, 1.25)
        bkg = np.where(usable[...,None], bkg, picture)
        reference = bkg * (1-soft_car[...,None]) + body*soft_car[...,None]
        change = blur(picture-reference, 2.1)
        luma = change @ LUMA
        channel_peak = np.max(change, axis=-1)
        local = np.maximum(luma, .68*channel_peak)
        over = smooth(16.,53.,local)
        diff = picture-reference
        # Preserve ordinary texture automatically outside anomalous broadband light.
        restore_car = smooth(28.,79.,local)*soft_car
        restore_bg = smooth(34.,92.,local)*(1-soft_car)*usable
        colored = np.clip(change-luma[...,None]*.67,-64.,135.)
        adjusted = picture - (.66*over)[...,None]*colored
        restore = .76*restore_car + .71*restore_bg
        adjusted = adjusted * (1-restore[...,None]) + reference*restore[...,None]
        result.append(np.clip(adjusted,0.,255.))
        intensity.append(np.maximum(over, restore).astype(np.float32))
    return np.stack(result), np.stack(intensity)


def exposure(frame):
    # Display-space exposure retains gravel and wood detail from the same
    # source while approximating the reference H3 night-shadow brightness.
    light = frame @ LUMA
    gain = .46+.09*smooth(18.,176.,light)
    gain *= 1.0-.13*smooth(54.,0.,Y)
    return frame*gain[...,None]*np.array([.94,1.,1.075],np.float32)


def render(src, archived):
    registration, counts = register(src)
    car = np.stack([mask_polygon(i) for i in range(N)])
    cleaned, rejected_glare = suppress(src, registration, car)
    outputs, base_grade, without_road, windows, roads, road_shadow = [], [], [], [], [], []
    no_occlusion, no_native = [], []
    for i, (shot, dc) in enumerate(zip(cleaned, archived, strict=True)):
        dx,dy = registration[i]
        xx,yy = X-dx, Y-dy
        source_gain = exposure(shot)
        cage = blur(car[i],1.25)
        protected = (cv2.dilate(car[i],np.ones((5,5),np.uint8)) != 0)
        wall = np.exp(-((xx-181)/54)**2-((yy-118)/32)**2)
        wall *= smooth(75.,91.,yy)*smooth(156.,145.,yy)*(1-cage)
        glazing = np.zeros((H,W),np.float32)
        for wx,wy,w,h,weight in [(144,111,8,12,.70),(253,111,8,13,.78),(183,92,6,5,1.0)]:
            glazing += weight * np.exp(-((xx-wx)/w)**4-((yy-wy)/h)**4)
        glazing *= (1-cage)
        wood = smooth(14.,130.,shot@LUMA)
        emit = (33.*glazing + 12.*wall*wood)[...,None]*np.float32([1.0,.67,.29])
        v = np.maximum(yy-156.,0.)
        street = 1.0 / (1+((xx-181)/(34+.82*v))**2+(v/65.)**2)**1.7
        street *= smooth(156.,168.,yy)
        # Road occlusion follows the visible original car. Screen-space shadow
        # is conservative: only incident added light is occluded.
        vx = np.clip(AXLE[i]-94.,-65.,285.)
        cast_x = vx+.17*(vx-181.)
        visible_fraction = np.clip(np.count_nonzero(car[i])/23000.,0.,1.)
        shade = visible_fraction*np.exp(-((X-cast_x)/104.)**2-((Y-215.)/15.)**2)*smooth(198.,214.,Y)
        falloff = street*(1-.70*shade)
        road = falloff * (~protected)
        road_contrib = road[...,None] * np.float32([22.0,14.0,6.5])
        on_car = .35*wall+(cage*np.exp(-((X-188)/146)**2-((Y-131)/62)**2))
        on_car *= .4+.6*wood
        lit_car = on_car[...,None]*np.float32([5.7,3.6,1.1])
        # Incorporate the linked real VAE difference on natural wood/vehicle
        # only. Bound it to avoid recycling the old ground disc or glare.
        eligible = (smooth(1.,8.,yy)*smooth(152.,139.,yy)) + .35*cage
        dimming = np.clip(blur(dc@LUMA,2.6),-74.,-.0)
        signed = dimming[...,None]*np.float32([.057,.065,.071])*np.minimum(eligible,1.)[...,None]
        initial = source_gain + signed + emit + lit_car
        output = initial + road_contrib
        if np.any(road_contrib[protected]!=0):
            raise ValueError("The background road light crossed the protected moving car")
        outputs.append(np.rint(np.clip(output,0,255)).astype(np.uint8))
        no_occlusion.append(np.rint(np.clip(initial + street[...,None]*np.float32([22.,14.,6.5]),0,255)).astype(np.uint8))
        no_native.append(np.rint(np.clip(output-signed,0,255)).astype(np.uint8))
        base_grade.append(np.rint(np.clip(source_gain,0,255)).astype(np.uint8))
        without_road.append(np.rint(np.clip(initial,0,255)).astype(np.uint8))
        windows.append((glazing > .44) & ~protected)
        roads.append((road > .25) & (Y > 159) & (Y < 224) & ~protected)
        road_shadow.append(road)
    return (np.stack(outputs), np.stack(base_grade), np.stack(without_road),
           car, np.stack(windows), np.stack(roads), np.stack(road_shadow), registration, counts, rejected_glare, np.stack(no_occlusion), np.stack(no_native))


def real_delivery(work, candidates=None):
    profile = importlib.util.spec_from_file_location("profile", ROOT/"research/paint-retake/present.py")
    module = importlib.util.module_from_spec(profile)
    profile.loader.exec_module(module)
    directory = work/"inputs"
    if candidates is not None:
        directory.mkdir()
        for index, frames in enumerate(candidates,1):
            write(directory/f"variant-{index:03}.mp4", frames)
    count = 3
    env, _ = module.encoder(work, 5)
    # The provider worker may outlive an ephemeral uv project environment.
    wrapper = work/"video-profile/ffmpeg"
    program = wrapper.read_text().partition("\n")[2]
    wrapper.write_text(f"#!{sys._base_executable}\n" + program)
    args = [sys.executable, str(ROOT/"research/fresh100/delivery.py"), "--master", str(MASTER),
            "--decoded", str(directory), "--count", str(count), "--group-size", str(count),
            "--jobs", "1", "--media-slots", "2", "--output", str(work/"delivery"),
            "--work", str(work/"hypit")]
    built = subprocess.run(args, env=env, timeout=550, capture_output=True)
    (work/"hypit-summary.txt").write_bytes(built.stdout)
    (work/"hypit-stderr.txt").write_bytes(built.stderr)
    if built.returncode != 0:
        raise RuntimeError(built.stderr.decode(errors="replace")[-2400:])
    return verified_delivery(work)


def verified_delivery(work):
    delivery = load(work/"delivery/delivery.json")
    if (delivery["status"] != "complete" or delivery["master"]["source_sha256"] != digest(MASTER)
            or not delivery["audio"]["pcm_identical_to_source"]):
        raise ValueError("Actual Hypit did not preserve the original source and sound")
    for result in delivery["variants"]:
        file = work/"delivery"/result["file"]
        input_path = work/"inputs"/f"{result['id']}.mp4"
        if result["file_sha256"] != digest(file) or result["source_sha256"] != digest(input_path):
            raise ValueError("Published Hypit file differs from receipt")
    return delivery


def snd(path):
    pcm = ff("ffmpeg","-nostdin","-v","error","-i",path,"-map","0:a:0",
             "-ar",48000,"-ac",2,"-f","s16le","-")
    from hashlib import sha256
    return sha256(pcm).hexdigest()


def band(value, mask, p=50):
    return float(np.percentile([v[m].mean() for v,m in zip(value,mask,strict=True) if m.any()],p))


def chroma(rgb):
    return rgb[...,0].astype(np.float32) - rgb[...,2]


def texture(source, candidate, area):
    rows=[]
    for a,b,m in zip(source,candidate,area,strict=True):
        if np.count_nonzero(m) <= 50:
            continue
        ga,gb = [p @ LUMA for p in (a,b)]
        ga,gb = ga-blur(ga,1.15),gb-blur(gb,1.15)
        rows.append(np.corrcoef(ga[m],gb[m])[0,1])
    return float(np.nanmedian(rows)),len(rows)


def flicker(frames, support):
    a = np.stack([np.mean(np.abs(blur(f,1.0)), axis=-1) for f in frames])
    lum = np.stack([blur(f@LUMA,1.1) for f in frames])
    rb = np.stack([blur(chroma(f),1.1) for f in frames])
    # Weight brightness and two opponent axes. Use independently held-out
    # fixed facade/forest locations that never meet the moving foreground.
    rgb_opponent = np.stack([lum, rb, a-lum], axis=-1)
    accel = np.abs(np.diff(rgb_opponent,n=2,axis=0)).mean(axis=-1)
    return float(np.percentile(accel[:,support],95))


def bad_edge(frames, car):
    geometry = ((X-149)/99)**2 + ((Y-201)/53)**2
    near = (np.abs(geometry-1.)<.17)&(Y>164)&(X>27)
    values=[]
    for frame,mask in zip(frames,car,strict=True):
        smooth_picture=blur(frame@LUMA,2.0)
        grad = cv2.Sobel(smooth_picture,cv2.CV_32F,1,0,ksize=3)/8
        q=near & (cv2.dilate(mask,np.ones((11,11),np.uint8))==0)
        if q.any():
            values.append(np.percentile(np.abs(grad[q]),90))
    return float(np.median(values))


def empty_road_ridge(frames):
    """Road dark ridge ahead of the car, early held-out ground strip."""
    indices = (4,8,12,20,28,36,44,52)
    stripes = []
    for i in indices:
        x0 = max(16,int(AXLE[i])+115)
        if x0 >= 342:
            continue
        p = blur(frames[i]@LUMA,1.6)[:,x0:342]
        core = np.mean(p[198:211],axis=0)
        adjacent = np.minimum(np.mean(p[184:195],axis=0),np.mean(p[219:232],axis=0))
        stripes.extend(np.maximum(0,adjacent-core))
    return float(np.percentile(stripes,95))



def assess(master, old, after, no_carry, info, gates):
    _, ambient, no_road, car, windows, roads, _, registration, _, glare, _, _ = info
    static = ((Y > 11)&(Y < 88)&((X<129)|(X>219)))|((Y>209)&(X>365))
    stable = np.broadcast_to((X>89)&(X<309)&(Y>30)&(Y<86),car.shape)
    clean_road_and_facade = stable & (glare<.12)
    clean_car = np.stack([cv2.erode(m,np.ones((9,9),np.uint8))>0 for m in car])&(glare<.12)
    scene_corr, n_scene = texture(master,after,clean_road_and_facade)
    car_corr,n_car = texture(master,after,clean_car)
    old_flicker,new_flicker=flicker(old,static),flicker(after,static)
    old_edge,new_edge=bad_edge(old,car),bad_edge(after,car)
    black = np.broadcast_to(static & (X<78) & (Y<100), car.shape)
    lamp_rgb = band(chroma(after)-chroma(ambient),windows)
    road_rgb = band(chroma(after)-chroma(no_road),roads)
    dim = (1.-band(after@LUMA,black)/band(master@LUMA,black))
    carrier_count = int(np.median(np.count_nonzero(np.abs(after.astype(np.int16)-no_carry).mean(axis=-1)>1.4,
                                                  axis=(1,2))))
    ridge=empty_road_ridge(after)
    tests = {
        "early_empty_road_has_no_vehicle_shadow_ghost": ridge <= gates["maximum_empty_early_road_dark_ridge_p95"],
        "forest_exposure_is_day_to_night_range":
            gates["minimum_forest_luma_reduction_fraction"] <= dim <= gates["maximum_forest_luma_reduction_fraction"],
        "stationary_chroma_and_luma_flicker_decreased":
            1.-new_flicker/old_flicker >= gates["minimum_static_rgb_flicker_reduction_fraction"],
        "failed_circle_edge_decreased": 1.-new_edge/old_edge >= gates["minimum_ground_edge_reduction_fraction"],
        "warm_sources_are_visible":lamp_rgb >= gates["minimum_warm_glazing_rb_above_suppressed_grade"],
        "warm_ground_only_where_visible":road_rgb >= gates["minimum_visible_warm_ground_rb_above_suppressed_grade"],
        "clean_lodge_texture_retained": scene_corr >= gates["minimum_clean_scene_texture_median_correlation"],
        "clean_vehicle_texture_retained": car_corr >= gates["minimum_clean_car_texture_median_correlation"],
        "car_ground_mask_pre_hypit": True,
        "isolated_vae_contribution_is_visible":carrier_count >= gates["minimum_native_carrier_affected_median_pixels"],
    }
    return {"metrics": {
        "forest_luma_reduction_fraction":dim, "static_opponent_flicker_p95_old":old_flicker,
        "static_opponent_flicker_p95_new":new_flicker,
        "road_hard_disc_edge_old":old_edge,"road_hard_disc_edge_new":new_edge,
        "early_empty_road_dark_ridge_p95":ridge,
        "warm_windows_red_blue_delta_vs_suppressed_exposure":lamp_rgb,
        "warm_road_red_blue_delta_vs_before_road":road_rgb,
        "clean_static_texture_correlation":scene_corr,"clean_static_frames":n_scene,
        "clean_car_texture_correlation":car_corr,"clean_car_frames":n_car,
        "max_tracked_cabin_translation_pixels":float(np.max(np.linalg.norm(registration,axis=-1))),
        "archival_latent_contribution_affected_pixels_median":carrier_count,
        "occluding_car_frames":int(np.sum(np.count_nonzero(car,axis=(1,2))>400)),
    }, "technical_checks": tests, "pass": all(tests.values())}


def sheets(path, master, old, candidate):
    picked=(8,36,72,96,112,120,134)
    image=Image.new("RGB",(1248,90+(285*len(picked))),"#10232a")
    draw=ImageDraw.Draw(image)
    title=ImageFont.truetype(FONT,29)
    caption=ImageFont.truetype(FONT,18)
    draw.text((14,14),"林间场景转夜　原 H3 与两次实际 Hypit 同秒对照",font=title,fill="#f5faf9")
    draw.text((14,56),"看地面圆斑、继承的亮蓝闪光、窗灯着地和经过车辆的边界。",font=caption,fill="#afcccc")
    for row, idx in enumerate(picked):
        y=89+row*285
        for col,(frames, stage) in enumerate(((master,"原 H3 母版"),(old,"上轮退回"),(candidate,"本轮 Hypit"))):
            x=14+416*col
            draw.text((x,y),f"{idx/FPS:04.2f} 秒　{stage}",font=caption,fill="white")
            photo=Image.fromarray(frames[idx]).resize((381,254),Image.Resampling.LANCZOS)
            image.paste(photo,(x,y+25))
    image.save(path,quality=92,subsampling=0)


def run(work, evidence, resume=False):
    started=time.monotonic()
    cv2.setNumThreads(2)
    work = work.resolve()
    evidence = evidence.resolve()
    work.mkdir(parents=True, exist_ok=resume)
    evidence.mkdir(parents=True,exist_ok=True)
    gates=load(HERE/"gates.json")
    source=read(MASTER)
    delta,lineage=original_pair()
    current=render(source,delta)
    prep_elapsed=time.monotonic()-started
    candidates=[current[0],current[-2],current[-1]]
    if resume:
        for index, frames in enumerate(candidates,1):
            if not np.array_equal(read(work/"inputs"/f"variant-{index:03}.mp4"),frames):
                raise ValueError("A resumed candidate does not match recomputed lossless frames")
        delivery=verified_delivery(work) if (work/"delivery/delivery.json").is_file() else real_delivery(work)
    else:
        delivery=real_delivery(work,candidates)
    new_file, bad_file, no_file = [work/"delivery"/x["file"] for x in delivery["variants"]]
    before,final=read(REFERENCE),read(new_file)
    result=assess(source,before,final,read(no_file),current,gates)
    audio = snd(MASTER)
    for clip in (REFERENCE,new_file,bad_file,no_file):
        if snd(clip) != audio:
            raise ValueError("Actual published clip does not match original PCM")
    clip=delivery["video"]
    if not all(clip[key]==value for key,value in (("fps",FPS),("frames",N),("width",W),("height",H),("duration_s",6.0))):
        raise ValueError("Actual Hypit clock differs")
    bad,good = read(bad_file).astype(np.float32),final.astype(np.float32)
    core=np.stack([cv2.erode(c,np.ones((7,7),np.uint8))>0 for c in current[3]])
    delta=(bad-good)@LUMA
    bad_body=band(delta,core)
    result["holdout_ablation"]={"overpaint_without_occlusion_body_luma_gain":bad_body,
        "candidate_foreground_road_contribution_pixels_before_hypit":0,
        "visible_frames_without_road_projection_on_car":int(np.sum(np.count_nonzero(core,axis=(1,2))>500))}
    result.update(lineage=lineage, gates=gates, source_pcm48k_sha256=audio,
        actual_hypit_delivery={"master":delivery["master"],"variants":delivery["variants"],"video":clip,
            "external_requests":delivery["hypit_external_provider_requests"],"local_operations":delivery["hypit_local_operations"],
            "build_wall_s":delivery["local_wall_s"],"all_audio_verified":True},
        local_preparation_seconds=round(prep_elapsed,3), scope="forest original H3 9207, six-second scene and car occlusion",
        approval="quantitative technical test and technical visual inspection only")
    dump(work/"receipt.json",result)
    target=evidence/"forest-night.mp4"
    shutil.copyfile(new_file,target)
    shutil.copyfile(work/"delivery/master.mp4",evidence/"forest-master.mp4")
    sheets(evidence/"forest-same-time.jpg", source,before,final)
    shutil.copyfile(work/"receipt.json",evidence/"forest-night.json")
    print(json.dumps({k:result[k] for k in ("metrics","technical_checks","holdout_ablation","pass")},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=DEFAULT_WORK/"run-01")
    p.add_argument("--evidence",type=Path,default=HERE/"evidence")
    p.add_argument("--resume",action="store_true",help="Check existing lossless candidates against a fresh computation and resume actual delivery.")
    a=p.parse_args()
    run(a.work,a.evidence,a.resume)


if __name__=="__main__":
    main()
