"""Re-Hypit a rolling positive and freeze/reversal/stationary challenge controls."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from screen import ROOT, WORK, HERE, sha, read, write, load, old, motion

prior_path = ROOT / "research/quality-round/wheel-badge/finish.py"
finish = load("prior_optical_finish", prior_path)
native = finish.native
wheels = finish.wheels
audit = finish.wheel_audit
high = native.high
MASKS = wheels.MATTES
COAST = ROOT / ".runtime/replacement-wheel-batch"
TRAM = ROOT / ".runtime/replacement-wheel-transfer"
EVIDENCE = HERE / "evidence"
NATIVE_PRIOR = ROOT / ".runtime/quality-round/wheel-badge"
COAST_KEY = "wheel-027"
TRAM_KEY = "wheel-transfer-finish"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
GATES = {"stationary_max_p95_adjacent_deg":7., "stationary_max_p95_drift_deg":7.,
         "stationary_min_phase_pairs":100, "guard_max_p95_near_rgb":3.25,
         "guard_max_p95_other_rgb":2.5, "changed_rear_core_p50_rgb":2.5}
COAST_FRAMES = (21, 35, 51, 134)
TRAM_FRAMES = (14, 27, 54, 134)
DELIVERY_VIEWS = {"coast":(35,134),"tram":(27,134)}


def review_frames(frames, indices):
    return {i:frames[i].copy() for i in indices}


def require(path: Path, digest: str) -> Path:
    if not path.is_file() or sha(path) != digest:
        raise ValueError(f"Missing or changed frozen experiment input: {path.name}")
    return path


def phase_perturb(pictures, positive, counterfactual, matte):
    """Inject differences between two matched designs with phase as their only changed input."""
    result = pictures.copy()
    for out, frame, real, wrong, m in zip(result,pictures,positive,counterfactual,matte,strict=True):
        inside = m > 0
        delta = wrong[inside].astype(np.int16) - real[inside]
        out[inside] = np.clip(frame[inside].astype(np.int16)+delta,0,255)
        if not np.array_equal(out[~inside],frame[~inside]):
            raise ValueError("Phase stress changed protected pixels before Hypit.")
    return result


class StreamingAudit(audit.WheelAudit):
    """Use the established polar tests without materializing a full luma movie."""

    def phase(self, frames, groups):
        harmonics = np.exp(1j*np.arange(1,13)[:,None]*audit.THETA)
        result = {}
        for side, maps in self.phase_sampling.items():
            phase = {}
            for index, x, y in maps:
                rings = cv2.remap(frames[index] @ audit.LUMA,x,y,cv2.INTER_LINEAR)
                frequencies = 2*rings @ harmonics.T/audit.ANGLE_COUNT
                aggregate = frequencies.mean(axis=0)
                note = aggregate[groups-1]
                noise = np.median(np.abs(np.delete(aggregate,groups-1)))
                agreement = abs(note)/max(float(np.abs(frequencies[:,groups-1]).mean()),.05)
                if abs(note)>=1. and abs(note)/max(float(noise),.25)>=1.10 and agreement>=.40:
                    phase[index] = float(np.degrees(np.angle(note))/groups)
            result[side] = phase
        return result

    def difference(self, candidate):
        result = {}
        for key, samples in self.guard_samples.items():
            values = []
            for frame, index in samples:
                diff = abs(candidate[frame][index].astype(np.int16)-self.actual_master[frame][index])
                values.append(float(diff.mean()))
            result[key] = {"frames":len(values),"median_rgb_mae":float(np.median(values)),
                           "p95_rgb_mae":float(np.quantile(values,.95))}
        return result


def ref_coast():
    first = read(COAST/"delivery"/f"{COAST_KEY}.json")
    prior = read(NATIVE_PRIOR/COAST_KEY/f"{COAST_KEY}-summary.json")
    mother = read(COAST/"hypit/mother.json")
    master = require(COAST/"delivery/master.mp4",mother["outputs"][0]["file_sha256"])
    sized = require(COAST/"hypit"/mother["run"]/"sized-master.mp4",first["sized_master_sha256"])
    # Hold the original H3 isolated native contribution and downstream optical
    # finish fixed. The control perturbation happens after that decode.
    model = first["original_h3"]
    if model["weight_guard"]["rank"] != 3 or model["weight_guard"]["production_weight_written"]:
        raise ValueError("Archived isolated-coast lineage cannot be verified.")
    native_dir = COAST/"native"/COAST_KEY
    require(native_dir/"isolated.latent", model["decode"]["input_sha256"])
    require(native_dir/"isolated/hero.mp4", model["decode"]["output_sha256"])
    guide = require(native_dir/"reference.mp4",model["guide_sha256"])
    plate = high.read(sized)
    cached = require(NATIVE_PRIOR/COAST_KEY/f"{COAST_KEY}-input.mp4",
                     prior["hypit"]["output"]["original_input_sha256"])
    size, poses = wheels.wheel_review.geometry(require(wheels.POSES, first["poses_sha256"]))
    masks = wheels.wheel_review.read_masks(require(MASKS, first["mattes_sha256"]), size)
    motion_file = require(wheels.MOTION, first["motion_sha256"])
    time = read(motion_file)["frames"]
    view = finish.tracked_shot(plate, poses, masks, wheels.PARTS)
    return master, high.read(cached), high.read(guide), view, time, {
        "comparison_master_sha256":sha(master),
        "archived_original_h3_master_sha256":first["frozen_master_sha256"],
        "original_h3_isolated_latent_sha256":model["decode"]["input_sha256"],
        "original_h3_isolated_video_sha256":model["decode"]["output_sha256"],
        "cached_optical_candidate_sha256":sha(cached), "phase_guide_sha256":sha(guide),
        "poses_sha256":first["poses_sha256"], "mattes_sha256":first["mattes_sha256"],
        "motion_sha256":sha(motion_file), "original_h3_isolated_rank":3
    }


def guide_coast(view, steps):
    planned = object.__new__(wheels.Shot)
    planned.plate, planned.masks, planned.matte = view.plate, view.masks, view.matte
    exposure = dict(wheels.illumination(view.plate,view.masks))
    planned.tiles = [(i,side,rect,pose,steps[i][side],exposure[side][i])
                     for i,side,rect,pose in view.tiles]
    _, structure, material = wheels.orders()[26]
    return planned.render(structure, material)


def coast(folder, publish, snapshots):
    master, source, native_guide, view, steps, lineage = ref_coast()
    results = {}
    meter = StreamingAudit(view,master)
    snapshots["coast-source"] = (review_frames(meter.actual_master,DELIVERY_VIEWS["coast"]),view.poses)
    references = {harmonic:meter.phase(native_guide,harmonic) for harmonic in (5,10)}
    del native_guide
    expected = references.__getitem__
    # The original stock wheel is evaluated independently, because successful
    # matching of a design guide by itself does not establish ground truth.
    stock = motion.original_spoke_check(
        np.stack([cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in meter.actual_master]),view.poses)
    stock_check = {}
    for side,value in stock.items():
        resolved = [p for p in value["observations"] if p["resolvable"] and p["start"] < 66]
        stock_check[side] = {"early_resolved_pairs":len(resolved),
                             "early_nonzero_stock_phase_pairs":sum(abs(p["best_step_rad"])>=.045 for p in resolved)}
    true_track = None
    for name, sign in (("coast-roll",1),("coast-frozen",0),("coast-reversed",-1)):
        pixels = source
        if sign != 1:
            if true_track is None:
                true_track = guide_coast(view,steps)
            wrong_steps = copy.deepcopy(steps)
            for i,row in enumerate(wrong_steps):
                for wheel in wheels.PARTS:
                    pivot = steps[-1][wheel]["phase_rad"]
                    row[wheel]["phase_rad"] = pivot+(steps[i][wheel]["phase_rad"]-pivot)*sign
            pixels = phase_perturb(source,true_track,guide_coast(view,wrong_steps),view.matte)
        output, hypit = finish.finish_arm(folder/name,name,pixels,COAST)
        del pixels
        frames = high.read(output)
        difference = meter.difference(frames)
        phases = audit.measure_phase(meter,frames,expected,5)
        gates = audit.screen(difference,phases)
        results[name] = {"phase":phases,"guards":difference,"gates":gates,"passing_gates":sum(gates.values()),
                         "passes":all(gates.values()),"hypit":hypit}
        snapshots[name] = (review_frames(frames,COAST_FRAMES),view.poses)
        del frames
        write(folder/f"{name}-diagnostic.json",results[name])
        print(name,results[name]["passing_gates"],"/",len(gates),flush=True)
        if name == "coast-roll" and publish and all(gates.values()):
            shutil.copyfile(output,EVIDENCE/"coast-roll.mp4")
    return lineage | {"stock_spoke_preflight":stock_check,"arms":results}


def ref_tram():
    lineage = read(TRAM/"summary.json")
    publishing = read(TRAM/"delivery/delivery.json")
    registration = read(TRAM/"control/control.json")
    prior = read(NATIVE_PRIOR/"wheel-transfer"/f"{TRAM_KEY}-summary.json")
    h3 = lineage["native"]
    model = h3["decodes"][publishing["candidate"]["native_decode"]]
    original_decode = TRAM/"native/wheel-transfer"
    require(original_decode/"isolated.latent", model["input_sha256"])
    require(original_decode/"isolated/hero.mp4", model["output_sha256"])
    patch = h3["weight_interventions"]["wheel-transfer"]
    if patch["rank"] != 3 or patch["production_weight_written"]:
        raise ValueError("Archived isolated-tram lineage cannot be verified.")
    delivery_master = require(TRAM/"delivery/master.mp4",publishing["master"]["file_sha256"])
    cached = require(NATIVE_PRIOR/"wheel-transfer"/f"{TRAM_KEY}-input.mp4",
                        prior["hypit"]["output"]["original_input_sha256"])
    mother = read(TRAM/"hypit/mother.json")
    sized = require(TRAM/"hypit"/mother["run"]/"sized-master.mp4",registration["sized_source_sha256"])
    plate = high.read(sized)
    with np.load(require(TRAM/"control/controls.npz", registration["controls_sha256"]),allow_pickle=False) as data:
        matte = data["matte"]
        guide = data["guide"]
        guards = {k.removeprefix("guard_"):data[k] for k in data.files if k.startswith("guard_")}
    _, poses = wheels.wheel_review.geometry(TRAM/"control/wheel-poses.json")
    if not registration["motion"]["phase_is_neutral"]:
        raise ValueError("Tram control did not qualify for the stationary policy.")
    return delivery_master, high.read(cached), plate, guide, guards, matte, poses, {
        "comparison_master_sha256":sha(delivery_master),
        "archived_original_h3_master_sha256":lineage["original_master_sha256"],
        "original_h3_isolated_latent_sha256":model["input_sha256"],
        "original_h3_isolated_video_sha256":model["output_sha256"],
        "cached_optical_candidate_sha256":sha(cached),
        "original_h3_isolated_rank":3, "source_phase_is_neutral":True,
        "source_did_not_establish_roll":True
    }


def tram_phase(frames, guide, poses, matte):
    estimate, planned = ({}, {})
    for i,row in enumerate(poses):
        for items, ref in ((frames,estimate),(guide,planned)):
            probe = wheels.wheel_review.angle_probe(items[i],row["rear"],matte[i])
            if wheels.wheel_review.enough(probe):
                ref[i] = probe["angle_degrees_modulo_72"]
    match = sorted(set(estimate) & set(planned))
    wrap = lambda deg: (deg+36.)%72.-36.
    phase_delta = [wrap(estimate[i]-planned[i]) for i in match]
    angle_steps = [wrap(estimate[i]-estimate[i-1]) for i in match if i-1 in estimate and i-1 in planned]
    if len(phase_delta) < 2 or len(angle_steps) < 2:
        return {"common_clear_frames":len(phase_delta),"phase_pairs":len(angle_steps),
                "stationary_step_p95_deg":None,"stationary_drift_p95_deg":None}
    return {"common_clear_frames":len(phase_delta),"phase_pairs":len(angle_steps),
            "stationary_step_p95_deg":float(np.quantile(np.abs(angle_steps),.95)),
            "stationary_drift_p95_deg":float(np.quantile(np.abs(wrap(np.asarray(phase_delta)-np.median(phase_delta))),.95))}


def tram(folder,publish,snapshots):
    master,baseline,plate,guide,guards,matte,poses,lineage = ref_tram()
    # Apply a phase-only failure stimulus to the verified static rim. The
    # identical source and guide geometry are used for the proper control.
    rims = old.load("guide")
    annotations, _ = old.provenance()
    contours = [old.three_wheels(annotations,i) for i in range(high.N)]
    rate = .21
    parked = np.full(high.N,.15,np.float32)
    forced = parked + np.arange(high.N)*rate
    exact = old.make_guide(plate,poses,contours,parked,np.zeros(high.N),rims)[0]
    attack = old.make_guide(plate,poses,contours,forced,np.zeros(high.N),rims)[0]
    variants = {"tram-hold":baseline,"tram-false-spin":phase_perturb(baseline,exact,attack,matte)}
    results = {}
    actual_master = high.read(master)
    snapshots["tram-source"] = (review_frames(actual_master,DELIVERY_VIEWS["tram"]),poses)
    del exact,attack
    for name,pixels in variants.items():
        delivered,hypit = finish.finish_arm(folder/name,name,pixels,TRAM)
        actual = high.read(delivered)
        phase = tram_phase(actual,guide,poses,matte)
        samples = {key:[] for key in guards}
        core = []
        for i,(frame,reference) in enumerate(zip(actual,actual_master,strict=True)):
            diff = abs(frame.astype(np.int16)-reference).mean(axis=-1)
            for key, guard_mask in guards.items():
                active = guard_mask[i]
                if np.count_nonzero(active)>=12:
                    samples[key].append(float(diff[active].mean()))
            active = matte[i]>=.65
            if np.count_nonzero(active)>12:
                core.append(float(diff[active].mean()))
        guard = {key:float(np.quantile(values,.95)) for key,values in samples.items()}
        change = float(np.median(core))
        valid_p95 = lambda k,t: phase[k] is not None and phase[k] <= t
        gates = {"wheel_face_is_edited":change >= GATES["changed_rear_core_p50_rgb"],
                 "protected_body_and_other_wheel":max(guard["outside"],guard["front_held"])<=GATES["guard_max_p95_other_rgb"],
                 "protected_contact_tire_and_arch":max(guard["road_contact"],guard["tire"],guard["arch"])<=GATES["guard_max_p95_near_rgb"],
                 "minimum_phase_pairs":phase["phase_pairs"]>=GATES["stationary_min_phase_pairs"],
                 "low_step_when_held":valid_p95("stationary_step_p95_deg",GATES["stationary_max_p95_adjacent_deg"]),
                 "low_drift_when_held":valid_p95("stationary_drift_p95_deg",GATES["stationary_max_p95_drift_deg"])}
        results[name] = {"phase":phase,"guard_p95_rgb":guard,"rim_change_p50_rgb":change,"gates":gates,
                         "passes":all(gates.values()),"hypit":hypit}
        snapshots[name] = (review_frames(actual,TRAM_FRAMES),poses)
        del actual
        write(folder/f"{name}-diagnostic.json",results[name])
        print(name,sum(gates.values()),"/",len(gates),flush=True)
        if publish and name=="tram-hold" and all(gates.values()):
            shutil.copyfile(delivered,EVIDENCE/"tram-hold.mp4")
    return lineage | {"arms":results,"injected_negative_control_rotation_rad_per_frame":rate}


def diagram(snapshots, file, kind):
    label = ("海岸｜有滚动引导的正负对照" if kind == "coast" else "电车站｜轮辐应保持相位")
    rows = ("coast-roll","coast-frozen","coast-reversed") if kind=="coast" else ("tram-hold","tram-false-spin")
    tags = ("冻结方案重投 Hypit","人为停止旋转","人为反向旋转") if kind=="coast" else ("保留相位","人为强加旋转")
    indices = COAST_FRAMES if kind=="coast" else TRAM_FRAMES
    size = (300,185)
    panel = Image.new("RGB",(1330,105+(size[1]+35)*len(rows)), "#eff5f5")
    draw = ImageDraw.Draw(panel)
    title, normal = (ImageFont.truetype(FONT,font) for font in (29,20))
    draw.text((20,11),label,font=title,fill="#183744")
    draw.text((20,54),"实际 Hypit 成片同秒近侧后轮。人工负对照用于验证校验器，主流程不会采用这些转动。",font=normal,fill="#254e59")
    for i,key in enumerate(rows):
        y = 103+i*(size[1]+35)
        draw.text((18,y),tags[i],font=normal,fill="#0b645d")
        frames,poses = snapshots[key]
        for j,k in enumerate(indices):
            cx,cy=poses[k]["rear"]["center"]
            rx,ry=poses[k]["rear"]["axes"]
            region = tuple(map(round,(cx-1.40*rx,cy-1.25*ry,cx+1.40*rx,cy+1.50*ry)))
            image = Image.fromarray(frames[k]).crop(region)
            picture = ImageOps.contain(image,size,Image.Resampling.LANCZOS)
            x_start=35+327*j
            panel.paste(picture,(x_start+(300-picture.width)//2,y+24))
            draw.text((x_start,y+26),f"{k/24:.2f}s",font=normal,fill="#183744")
    panel.save(file,quality=93,subsampling=0)


def delivery_comparison(snapshots, file):
    panel = Image.new("RGB",(1295,612),"#eff5f5")
    draw = ImageDraw.Draw(panel)
    title, normal = (ImageFont.truetype(FONT,font) for font in (29,21))
    draw.text((22,10),"轮毂同秒对照｜原 H3 母版和最终 Hypit 成片",font=title,fill="#183744")
    tracks = (("coast","coast-roll","海岸 · 跟随滚动引导"),("tram","tram-hold","电车站 · 保持相位"))
    for row,(group,candidate,label) in enumerate(tracks):
        y = 65 + row*269
        draw.text((22,y),label,font=normal,fill="#0b645d")
        for column, index in enumerate(DELIVERY_VIEWS[group]):
            for inner,key in enumerate((f"{group}-source",candidate)):
                frames,poses = snapshots[key]
                cx,cy = poses[index]["rear"]["center"]
                rx,ry = poses[index]["rear"]["axes"]
                radius = 1.48 * max(rx,ry)
                rect = tuple(map(round,(cx-radius,cy-radius,cx+radius,cy+radius)))
                picture = Image.fromarray(frames[index]).crop(rect).resize((212,212),Image.Resampling.LANCZOS)
                ordinal = ("原 H3 母版","Hypit 成片")[inner]
                x = 25 + (2*column+inner)*317
                draw.text((x,y+32),f"{index/24:.2f}s  {ordinal}",font=normal,fill="#183744")
                panel.paste(picture,(x,y+57))
    panel.save(file,quality=93,subsampling=0)


def run(publish):
    snapshots = {}
    folder = WORK/"control-delivery"
    data = {"scope":"re-Hypit across two archived H3 masters; independently introduced phase stress controls",
            "native_jobs_this_round":0,"word_tokens_this_round":0,"gates":GATES}
    data["coast"] = coast(folder,publish,snapshots)
    data["tram"] = tram(folder,publish,snapshots)
    flags = {name:row["passes"] for category in ("coast","tram") for name,row in data[category]["arms"].items()}
    data["acceptance_control_pass"] = flags == {
        "coast-roll":True,"coast-frozen":False,"coast-reversed":False,"tram-hold":True,"tram-false-spin":False}
    for grouping in ("coast","tram"):
        diagram(snapshots,folder/f"{grouping}-phase-controls.jpg",grouping)
    delivery_comparison(snapshots,folder/"wheel-delivery-comparison.jpg")
    write(folder/"hypit-motion-controls.json",data)
    print(flags,flush=True)
    if publish and data["acceptance_control_pass"]:
        for name in ("coast-phase-controls.jpg","tram-phase-controls.jpg","wheel-delivery-comparison.jpg","hypit-motion-controls.json"):
            shutil.copyfile(folder/name,EVIDENCE/name)
    if not data["acceptance_control_pass"]:
        raise SystemExit("A causal control disagreed with its expected admission. Archived full diagnostic above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.publish)
