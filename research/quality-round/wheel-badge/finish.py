"""Recheck archived H3/isolated-weight wheel and crest work with localized optical finishing."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/quality-round/wheel-badge"
sys.path.insert(0, str(ROOT / "research/replacement-wheel-batch"))
import audit as wheel_audit
import batch as wheels

native = wheels.native
spec = importlib.util.spec_from_file_location("macro_badge", ROOT / "research/replacement-badge-closeup/control.py")
badge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(badge)

LUMA = np.array((.2126, .7152, .0722), np.float32)
FRAMES = 144
WHEEL_REFERENCE = ROOT / ".runtime/replacement-wheel-batch"
WHEEL_TRANSFER = ROOT / ".runtime/replacement-wheel-transfer"
BADGE_REFERENCE = ROOT / ".runtime/replacement-badge-closeup"
BADGE_BATCH = ROOT / ".runtime/replacement-badge-batch"
WHEEL_ARMS = {
    "wheel-027": 5,
    "wheel-046": 6,
}
BADGE_ASSETS = ROOT / "research/replacement-badge-closeup/evidence"


def read(path):
    return json.loads(path.read_text())


def same(path, fingerprint):
    native.delivery.require_hash(path, fingerprint)
    return path


def finish_arm(folder, key, pixels, previous):
    folder.mkdir(parents=True, exist_ok=True)
    build_dir = folder / "hypit"
    build_dir.mkdir(exist_ok=True)
    before = previous / "hypit"
    mother = read(before / "mother.json")
    audio = same(before / mother["run"] / "continuous-audio.m4a", mother["audio_file_sha256"])
    path = folder / f"{key}-input.mp4"
    if path.exists():
        path.unlink()
    native.high.output(path, pixels, 0)
    fingerprint = native.digest(path)
    tool = (shutil.which("ffmpeg"), shutil.which("ffprobe"))
    group = native.delivery.group_build(build_dir, f"{key}-{fingerprint[:12]}", {key: path},
                                        {key: fingerprint}, *tool, 1, 1,
                                        (audio, mother["audio"]), mother["master_frame_hashes"])
    row = group["outputs"][0]
    expected = mother["outputs"][0]["decoded_pcm_sha256"]
    if (row["decoded_pcm_sha256"] != expected or row["decoded_frames"] != FRAMES
            or row["original_input_sha256"] != fingerprint):
        raise ValueError("Hypit did not retain the source audio, timeline, and registration")
    final = native.delivery.verified_output(build_dir / group["run"], row)
    result = folder / f"{key}.mp4"
    shutil.copyfile(final, result)
    same(result, row["file_sha256"])
    native.delivery.video_clock(tool[1], result, master=True)
    return result, {"build": group["build"], "output": row, "original_audio_pcm_verified": True}


def expand_angle(profile, angles):
    radians = (np.arctan2(*angles[::-1]) % (2.*np.pi)) * (len(profile) / (2.*np.pi))
    coordinates = np.arange(len(profile) + 1, dtype=np.float32)
    return np.interp(radians, coordinates, np.r_[profile, profile[0]]).astype(np.float32)


def tracked_shot(plate, poses, masks, names):
    matte = np.maximum.reduce([masks[name] for name in names])
    tiles = []
    for i,row in enumerate(poses):
        for name in names:
            ys,xs = np.where(masks[name][i] > 0)
            if len(xs):
                if not row[name]["visible"]:
                    raise ValueError(f"Recorded matte on a hidden {name} wheel at frame {i}.")
                box = (int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)
                tiles.append((i,name,box,row[name]))
    return SimpleNamespace(plate=plate,poses=poses,tiles=tiles,masks=masks,matte=matte)


def angular_basis(shot):
    theta = np.arange(120, dtype=np.float32) * (2 * np.pi / 120)
    radii = np.linspace(.38, .85, 19, dtype=np.float32)
    polar = (np.outer(radii, np.cos(theta)), np.outer(radii, np.sin(theta)))
    result = []
    minimum_support = 7
    for frame, name, box, pose in shot.tiles:
        matrix = np.asarray(pose["rim_to_image"], np.float32).T
        x, y = wheels.wheel_review.project(matrix, *polar)
        alpha = shot.masks[name][frame]
        valid = cv2.remap(alpha, x, y, cv2.INTER_LINEAR) >= .68
        if (valid.sum(axis=0) >= minimum_support).mean() < .66:
            continue
        result.append((frame, name, box, matrix, x, y, valid))
    return result


def low_order_profile(rgb, x, y, valid):
    raster = cv2.remap(rgb @ LUMA, x, y, cv2.INTER_LINEAR)
    enough = valid.sum(axis=0) >= 7
    indices = np.flatnonzero(enough)
    measured = np.array([np.quantile(raster[valid[:, i], i], .73) for i in indices])
    profile = np.interp(np.arange(valid.shape[1]), indices, measured, period=valid.shape[1])
    terms = np.fft.rfft(profile)
    terms[0] = 0.
    terms[4:] = 0.
    return np.fft.irfft(terms, n=len(profile)).astype(np.float32)


def wheel_finish(master, baseline_input, shot, basis):
    """Transfer the broad scene-facing reflection without rotating it with the spokes."""
    restored = baseline_input.copy()
    analysis = {}
    for frame, name, box, matrix, x, y, valid in basis:
        original_band = low_order_profile(master[frame], x, y, valid)
        current_band = low_order_profile(baseline_input[frame], x, y, valid)
        analysis[frame, name] = (original_band, current_band)
    for frame, name, box, matrix, x, y, valid in basis:
        x0, y0, x1, y1 = box
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = wheels.wheel_review.project(np.linalg.inv(matrix), xx, yy)
        phases = []
        for step in (-2, -1, 0, 1, 2):
            record = analysis.get((frame + step, name))
            if record is not None:
                weight = 3 - abs(step)
                phases.append((weight, record[0] - record[1]))
        field = sum(weight * delta for weight, delta in phases) / sum(weight for weight, _ in phases)
        correction = np.clip(expand_angle(field, (u, v)) * .70, -13., 13.)
        source = baseline_input[frame, y0:y1, x0:x1].astype(np.float32)
        alpha = shot.masks[name][frame, y0:y1, x0:x1]
        luma = source @ LUMA
        # The cavity receives a small bounce contribution. Rim faces carry
        # most of the reflected horizon response, and the tire remains held.
        reflection = [.25, .91]
        retained = reflection[0] + (reflection[1] - reflection[0]) * np.clip((luma-26)/48, 0, 1)
        adjusted = source + (alpha * retained * correction)[..., None]
        restored[frame, y0:y1, x0:x1] = np.rint(adjusted).clip(0, 255).astype(np.uint8)
    if not np.array_equal(restored[shot.matte == 0], baseline_input[shot.matte == 0]):
        raise ValueError("Wheel optical finishing spilled beyond the original editable matte.")
    return restored


def wheel_optical(master, candidate, basis):
    errors = {}
    for frame, name, _, _, x, y, valid in basis:
        expected = low_order_profile(master[frame], x, y, valid)
        real = low_order_profile(candidate[frame], x, y, valid)
        errors.setdefault(name, []).append(float(np.sqrt(np.mean((expected-real)**2))))
    return {side: {"frames":len(data), "median_angular_low_order_luma_rmse":float(np.median(data)),
                   "p95_angular_low_order_luma_rmse":float(np.percentile(data, 95))}
            for side,data in errors.items()}


def badge_line(target, boxes, mattes):
    _, donor_line, donor_alpha = badge.donor_fields(target)
    for box, matte in zip(boxes, mattes, strict=True):
        left, top, right, bottom = box
        width = round(right - left)
        l, t, r, b = max(0, int(left)-4), max(0, int(top)-4), min(576, int(right)+5), min(384, int(bottom)+5)
        box_local = np.asarray(box) - (l, t, l, t)
        transform = cv2.getPerspectiveTransform(badge.DONOR_BOX, badge.corners(box_local))
        alpha = cv2.warpPerspective(donor_alpha, transform, (r-l,b-t))
        line = cv2.warpPerspective(donor_line, transform, (r-l,b-t)) / np.maximum(.02, alpha)
        cut = matte[t:b, l:r]
        strength = badge.clamp_ease((line-1.5)/15.)
        visible = cut > .65
        line_mask = (strength > .50) & visible
        # This band is geometry derived independent of either result.
        radius = max(2, round(width/30))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        around = cv2.dilate(line_mask.astype(np.uint8), kernel) > 0
        band = around & (strength < .10) & visible
        if np.count_nonzero(band) < 12 or np.count_nonzero(line_mask) < 12:
            raise ValueError("The H3 silver line and the adjacent enamel band must both be measurable.")
        yield np.s_[t:b, l:r], strength, cut, line_mask, band, radius


def badge_finish(original, baseline_input, geometry):
    restored = baseline_input.copy()
    for i,(tile, feature, matte, _, _, width) in enumerate(geometry):
        scene = original[i][tile].astype(np.float32) @ LUMA
        pixels = baseline_input[i][tile].astype(np.float32)
        light = pixels @ LUMA
        highlight = badge.clamp_ease((scene-72.)/72.)
        y, x = np.indices(feature.shape, np.float32)
        displaced = cv2.remap(feature, x+.36*width, y-.44*width, cv2.INTER_LINEAR)
        # Preserve the original moving sheen. A short engraving footprint
        # only adds a lip and a small opposing shadow along the donor line.
        lip = feature * (7.2 - 2.4*highlight)
        shadow = np.clip(displaced-feature, 0., 1.) * (5.0 - 1.0*highlight)
        relief = np.clip(lip - shadow, -6., 9.)
        saturation = .14 * feature * matte
        neutral = pixels + saturation[..., None] * (light[..., None] - pixels)
        restored[i][tile] = np.rint(neutral + (matte * relief)[..., None]).clip(0,255).astype(np.uint8)
    return restored


def badge_optical(original, candidate, geometry, matte):
    contrast = []
    for index,(tile, _, _, line, enamel, _) in enumerate(geometry):
        light = candidate[index][tile] @ LUMA
        contrast.append(float(np.median(light[line])-np.median(light[enamel])))
    positions = np.arange(FRAMES)
    specular = lambda images: np.array([np.percentile(frame[pick] @ LUMA, 95)
                                       for frame,pick in zip(images, matte > .7, strict=True)])
    baseline, observed = specular(original), specular(candidate)
    curve = np.asarray(contrast)
    return {"frames": len(curve), "silver_line_to_adjacent_enamel_p10_luma_gap":float(np.quantile(curve,.10)),
            "silver_line_to_adjacent_enamel_median_luma_gap":float(np.median(curve)),
            "frames_with_positive_luma_gap":int(np.count_nonzero(curve>0)),
            "source_peak_luma_correlation":float(np.corrcoef(baseline, observed)[0, 1]),
            "contrast_step_p95_luma":float(np.quantile(np.abs(curve[positions[1:]]-curve[positions[:-1]]), .95))}


def sheet(path, title, groups, files, seconds):
    font = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    header, small = ImageFont.truetype(font,30), ImageFont.truetype(font,20)
    size = (430, 170)
    canvas = Image.new("RGB", (1400, 78+(size[1]+18)*len(seconds)), "#e9f2f3")
    draw = ImageDraw.Draw(canvas)
    draw.text((16,9), title, fill="#153743", font=header)
    labels = ("原 H3 母版", "A · 归档交付", "B · 光学调整后 Hypit")
    for col,label in enumerate(labels):
        draw.text((80+col*438, 48), label, fill="#146052", font=small)
    for row,(index, crop) in enumerate(zip(seconds, groups, strict=True)):
        y = 78+row*(size[1]+18)
        draw.text((8, y+55), f"{index/24:.2f}s", fill="#153743", font=small)
        for col,frames in enumerate(files):
            photo = Image.fromarray(frames[index]).crop(crop)
            photo = ImageOps.contain(photo, size, Image.Resampling.BICUBIC)
            canvas.paste(photo, (78+438*col+(430-photo.width)//2,y))
    canvas.save(path, quality=94, subsampling=0)


def wheel_case(key, folder):
    base = WHEEL_REFERENCE
    group = base / "delivery"
    old = read(group / f"{key}.json")
    model = old["original_h3"]
    inputs = base / "native" / key
    native_latent = same(inputs / "isolated.latent", model["decode"]["input_sha256"])
    native_video = same(inputs / "isolated/hero.mp4", model["decode"]["output_sha256"])
    guide = native.high.read(same(inputs / "reference.mp4", model["guide_sha256"]))
    mother = read(base / "hypit/mother.json")
    sized = same(base / "hypit" / mother["run"] / "sized-master.mp4", old["sized_master_sha256"])
    master = native.high.read(sized)
    actual_master = native.high.read(same(group / "master.mp4", mother["outputs"][0]["file_sha256"]))
    old_result = native.high.read(same(group / old["delivery"]["file"], old["delivery"]["file_sha256"]))
    current = native.high.read(same(inputs / "input-to-hypit.mp4", old["delivery"]["original_input_sha256"]))
    if model["weight_guard"]["rank"] != 3 or model["weight_guard"]["production_weight_written"]:
        raise ValueError("Missing isolated-rank-three source lineage.")
    size, poses = wheels.wheel_review.geometry(same(wheels.POSES,old["poses_sha256"]))
    masks = wheels.wheel_review.read_masks(same(wheels.MATTES,old["mattes_sha256"]),size)
    shot = tracked_shot(master,poses,masks,wheels.PARTS)
    basis = angular_basis(shot)
    candidate = wheel_finish(master, current, shot, basis)
    result, hypit = finish_arm(folder, key, candidate, base)
    actual = native.high.read(result)
    checker = wheel_audit.WheelAudit(shot, group / "master.mp4")
    groups = WHEEL_ARMS[key]
    screens = {}
    for name, frames in (("A",old_result), ("B",actual)):
        guard = checker.difference(frames)
        direction = wheel_audit.measure_phase(checker,frames,lambda count: checker.phase(guide,count),groups)
        screens[name] = {"screen":wheel_audit.screen(guard,direction), "phase":direction, "guard":guard,
                         "reflection":wheel_optical(actual_master,frames,basis)}
    frames = (8,54,113,134)
    crops = [wheels.wheel_review.crop_box(shot.poses[i],actual.shape[1:3],wheels.PARTS) for i in frames]
    sheet(folder / f"{key}-compare.jpg", f"同镜头轮毂换材质对照 · {key}", crops, (actual_master,old_result,actual),frames)
    strict = all(screens["B"]["screen"].values())
    optical = all(
        screens["B"]["reflection"][side]["median_angular_low_order_luma_rmse"]
        < .88 * screens["A"]["reflection"][side]["median_angular_low_order_luma_rmse"]
        for side in wheels.PARTS
    )
    summary = {"key": key, "hypit":hypit, "technical_candidate_pass":strict,
               "reflection_proxy_improves_by_at_least_12pct_both_sides":optical,
               "A_final_sha256":old["delivery"]["file_sha256"],
               "reused_h3_isolated_latent_sha256":native.digest(native_latent),
               "reused_h3_isolated_decode_sha256":native.digest(native_video),
               "new_modelarts_calls":0, "measurement":screens}
    native.dump(folder / f"{key}-summary.json",summary)
    print(json.dumps({"key":key,"strict":strict,"optical":optical,
                      "before":screens["A"]["reflection"],"after":screens["B"]["reflection"]},ensure_ascii=False),flush=True)


def wheel_transfer_case(folder):
    base = WHEEL_TRANSFER
    delivery = read(base / "delivery/delivery.json")
    control = read(base / "control/control.json")
    receipt = read(base / "summary.json")
    model = receipt["native"]["decodes"][delivery["candidate"]["native_decode"]]
    native_path = base / "native/wheel-transfer"
    latent = same(native_path / "isolated.latent", model["input_sha256"])
    video = same(native_path / "isolated/hero.mp4", model["output_sha256"])
    if receipt["native"]["weight_interventions"]["wheel-transfer"]["rank"] != 3:
        raise ValueError("Missing second master isolated projection.")
    mother = read(base / "hypit/mother.json")
    sized = same(base / "hypit" / mother["run"] / "sized-master.mp4", control["sized_source_sha256"])
    actual_master = native.high.read(same(base / "delivery/master.mp4",delivery["master"]["file_sha256"]))
    source = native.high.read(sized)
    a = native.high.read(same(base / "delivery/replacement.mp4",delivery["variant"]["file_sha256"]))
    current = native.high.read(same(base / "wheel-transfer.mp4",delivery["candidate"]["sha256"]))
    with np.load(same(base / "control/controls.npz",control["controls_sha256"]), allow_pickle=False) as file:
        matte, guide = file["matte"],file["guide"]
        guards = {key.removeprefix("guard_"):file[key] for key in file.files if key.startswith("guard_")}
    _, poses = wheels.wheel_review.geometry(base / "control/wheel-poses.json")
    shot = tracked_shot(source,poses,{"rear":matte},("rear",))
    basis = angular_basis(shot)
    if len(basis) < 100:
        raise ValueError("Not enough visible rear-wheel reflection evidence to compare a full transfer clip.")
    candidate = wheel_finish(source,current,shot,basis)
    result,hypit = finish_arm(folder, "wheel-transfer-finish",candidate,base)
    b = native.high.read(result)
    before, after = wheel_optical(actual_master,a,basis)["rear"], wheel_optical(actual_master,b,basis)["rear"]
    measured = {}
    for key,pictures in (("A",a),("B",b)):
        difference = np.abs(pictures.astype(np.int16)-actual_master).mean(axis=-1,dtype=np.float32)
        guarded = {name:float(np.quantile([frame[mask].mean() for frame,mask in zip(difference,fields,strict=True)],.95))
                   for name,fields in guards.items()}
        scope = (matte > .65)
        change = float(np.median([frame[mask].mean() for frame,mask in zip(difference,scope,strict=True)]))
        phase = []
        for i,row in enumerate(poses):
            data = wheels.wheel_review.angle_probe(pictures[i],row["rear"],matte[i])
            desired = wheels.wheel_review.angle_probe(guide[i],row["rear"],matte[i])
            if wheels.wheel_review.enough(data) and wheels.wheel_review.enough(desired):
                d = data["angle_degrees_modulo_72"] - desired["angle_degrees_modulo_72"]
                phase.append(abs((d+36.)%72.-36.))
        measured[key] = {"guard_p95":guarded,"center_median_rgb_change":change,
                         "clear_phase_frames":len(phase),"p95_still_phase_error":float(np.quantile(phase,.95))}
    p = measured["B"]
    candidate_gates = {
        "contact_and_arch":max(p["guard_p95"][name] for name in ("arch","tire","road_contact")) <= 3.25,
        "held_front_and_outside":max(p["guard_p95"][name] for name in ("front_held","outside")) <= 2.5,
        "visible_rear_replacement":p["center_median_rgb_change"] >= 2.5,
        "reference_stationary_phase":p["clear_phase_frames"] >= 100 and p["p95_still_phase_error"] <= 7.0,
    }
    frames = (8,54,113,134)
    crops = [wheels.wheel_review.crop_box(poses[i],b.shape[1:3],("rear",)) for i in frames]
    sheet(folder / "wheel-transfer-finish-compare.jpg","第二条母版 · 红车后轮金属反射",crops,(actual_master,a,b),frames)
    summary = {"key":"wheel-transfer-finish","hypit":hypit,"A_final_sha256":delivery["variant"]["file_sha256"],
               "reused_h3_isolated_latent_sha256":native.digest(latent),
               "reused_h3_isolated_decode_sha256":native.digest(video),
               "new_modelarts_calls":0,"measurement":measured,
               "source_rolling_phase_not_observable":True,
               "reflection":{"A":before,"B":after},"gates":candidate_gates,
               "technical_candidate_pass":all(candidate_gates.values())}
    native.dump(folder / "wheel-transfer-finish-summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def badge_case(folder):
    base = BADGE_REFERENCE
    archived = read(base / "summary.json")
    controls = archived["controls"]
    previous = archived["hypit"]
    upstream = archived["native"]
    source_material = same(base / "macro-teal-shield.mp4", previous["candidate"]["sha256"])
    original = native.high.read(same(badge.SIZED,controls["sized_source_sha256"]))
    actual_master = native.high.read(same(base / "delivery/master.mp4", previous["master"]["file_sha256"]))
    old_result = native.high.read(same(base / "delivery/replacement.mp4", previous["variant"]["file_sha256"]))
    current = native.high.read(source_material)
    ref_image = np.asarray(Image.open(same(BADGE_ASSETS / "target-reference.png", controls["target_png_sha256"])).convert("RGB"))
    ref_model = upstream["decodes"][previous["candidate"]["native_decode"]]
    isolated = base / "native/macro-teal-shield/isolated"
    latent = same(isolated.parent / "isolated.latent", ref_model["input_sha256"])
    video = same(isolated / "hero.mp4", ref_model["output_sha256"])
    if upstream["weight_interventions"]["macro-teal-shield"]["rank"] != 3:
        raise ValueError("Missing archived badge isolated projection.")
    with np.load(same(base / "control/controls.npz",controls["controls_sha256"]), allow_pickle=False) as data:
        matte, guide = data["matte"], data["guide"]
        guards = {name.removeprefix("guard_"): data[name] for name in data.files if name.startswith("guard_")}
    boxes = [row["bounds"] for row in controls["per_frame"]]
    geometry = list(badge_line(ref_image, boxes, matte))
    pixels = badge_finish(original,current,geometry)
    if not np.array_equal(pixels[matte==0],current[matte==0]):
        raise ValueError("Badge finish touched areas outside its approved matte.")
    result, proof = finish_arm(folder, "badge-crest-relief", pixels, base)
    actual = native.high.read(result)
    scores = {}
    reference = np.abs(actual_master.astype(np.int16)-guide).mean(axis=-1,dtype=np.float32)
    mask = matte>.6
    per_frame_reference = np.array([value[roi].mean() for value,roi in zip(reference,mask,strict=True)])
    for name,frames in (("A",old_result),("B",actual)):
        delta = np.abs(frames.astype(np.int16)-actual_master).mean(axis=-1,dtype=np.float32)
        toward = np.abs(frames.astype(np.int16)-guide).mean(axis=-1,dtype=np.float32)
        by_frame = np.array([value[roi].mean() for value,roi in zip(toward,mask,strict=True)])
        guard = {name: float(np.percentile([rgb[pick].mean() for rgb,pick in zip(delta,fence,strict=True)],95))
                 for name,fence in guards.items()}
        photo = badge_optical(actual_master,frames,geometry,matte)
        stats = {"reference_mae_improvement_pct":100.*float(1.-np.median(by_frame)/np.median(per_frame_reference)),
                 "reference_mae_median":float(np.median(by_frame)),
                 "fraction_toward_reference":float(np.mean(by_frame < per_frame_reference)),
                 "change_from_original_mae":float(np.median([rgb[pick].mean() for rgb,pick in zip(delta,mask,strict=True)])),
                 "protected_region_p95_rgb_mae":guard, "relief":photo}
        stats["technical"] = {
            "target_appearance_changed": stats["change_from_original_mae"] >= 4.,
            "guide_improvement": stats["reference_mae_improvement_pct"] >= 13. and stats["fraction_toward_reference"] >= .90,
            "preserve_chrome_hood_and_seam":guard["chrome"]<=2.8 and max(guard["hood"],guard["seam"])<=1.6,
            "preserve_specular_timeline":photo["source_peak_luma_correlation"]>=.87,
        }
        scores[name] = stats
    a,b = scores["A"]["relief"],scores["B"]["relief"]
    relief_gate = (b["silver_line_to_adjacent_enamel_p10_luma_gap"] >= a["silver_line_to_adjacent_enamel_p10_luma_gap"]+1.5
                   and b["frames_with_positive_luma_gap"]>=a["frames_with_positive_luma_gap"]
                   and b["contrast_step_p95_luma"] <= a["contrast_step_p95_luma"] + 1.5)
    indexes = (12,66,113,134)
    crops = [tuple(int(p+e) for p,e in zip(boxes[i],(-13,-13,13,13),strict=True)) for i in indexes]
    sheet(folder / "badge-crest-compare.jpg","同镜头盾形车标 · 银纹边缘与暖反光",crops,
          (actual_master,old_result,actual),indexes)
    summary = {"key":"badge-crest-relief","hypit":proof,"A_final_sha256":previous["variant"]["file_sha256"],
               "reused_h3_isolated_latent_sha256":native.digest(latent),
               "reused_h3_isolated_decode_sha256":native.digest(video),
               "new_modelarts_calls":0,"measurement":scores,
               "technical_candidate_pass":all(scores["B"]["technical"].values()),
               "relief_gate":relief_gate}
    native.dump(folder / "badge-crest-summary.json",summary)
    print(json.dumps({"key":"badge","strict":summary["technical_candidate_pass"],"relief_gate":relief_gate,
                      "before":a,"after":b},ensure_ascii=False),flush=True)


def batch_badge_geometry(guides, motif):
    for i,(roi,*_) in enumerate(guides.recipes):
        stroke = guides.transforms[motif][i]
        matte = guides.matte[i][roi]
        visible = matte > .65
        core = (stroke > .80) & visible
        radius = max(2, round(stroke.shape[1]/30))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        near = cv2.dilate(core.astype(np.uint8), kernel) > 0
        enamel = near & (stroke < .10) & visible
        if core.sum() < 12 or enamel.sum() < 12:
            raise ValueError(f"Unobservable pattern or enamel at frame {i}")
        yield roi, stroke, matte, core, enamel, radius


def badge_batch_case(folder, key):
    sys.path.insert(0, str(ROOT / "research/replacement-badge-batch"))
    from badge_delivery import quality
    from guide_grid import Guides

    archive = read(BADGE_BATCH / "delivery/manifest.json")
    old = next(row for row in archive["variants"] if row["id"] == key)
    assert old == read(BADGE_BATCH / "delivery/variants" / f"{key}.json")
    record = old["native_h3_vae_decode"]
    model_files = BADGE_BATCH / "model" / key
    latent = same(model_files / "edited.latent", record["input_sha256"])
    video = same(model_files / "hero.mp4", record["output_sha256"])
    if (record["model"] != wheels.MODEL or old["isolated_weight_intervention"]["rank"] != 3
            or old["isolated_weight_intervention"]["production_weight_written"]):
        raise ValueError("Missing original H3 isolated-weight batch badge lineage")
    master_file = same(BADGE_BATCH / "delivery/master.mp4", archive["master"]["file_sha256"])
    prior = same(BADGE_BATCH / "delivery" / old["hypit"]["file"], old["hypit"]["file_sha256"])
    current_file = same(BADGE_BATCH / "sources" / f"{key}.mp4", old["hypit"]["original_input_sha256"])
    guides = Guides(same(badge.SIZED, archive["source"]["sized_source_sha256"]))
    geometry = list(batch_badge_geometry(guides, old["motif"]))
    current = native.high.read(current_file)
    candidate = badge_finish(guides.original,current,geometry)
    if not np.array_equal(candidate[guides.matte == 0], current[guides.matte == 0]):
        raise ValueError("Batch badge relief touched protected pixels.")
    result, hypit = finish_arm(folder, key, candidate, BADGE_BATCH)
    master = native.high.read(master_file)
    before = native.high.read(prior)
    after = native.high.read(result)
    observed = {}
    for arm, pictures in (("A",before),("B",after)):
        observed[arm] = quality(master, pictures, old, guides)
        observed[arm]["relief"] = badge_optical(master, pictures, geometry, guides.matte)
    a,b = observed["A"]["relief"],observed["B"]["relief"]
    relief = (b["silver_line_to_adjacent_enamel_p10_luma_gap"] >= a["silver_line_to_adjacent_enamel_p10_luma_gap"]+1.5
              and b["frames_with_positive_luma_gap"]>=a["frames_with_positive_luma_gap"]
              and b["contrast_step_p95_luma"] <= a["contrast_step_p95_luma"]+1.5)
    frames = (12,66,113,134)
    crops = [tuple(int(p+e) for p,e in zip(guides.boxes[i],(-13,-13,13,13),strict=True)) for i in frames]
    sheet(folder / f"{key}-compare.jpg",f"同镜头车标材质对照 · {old['color_label']} {old['motif_label']}",
          crops,(master,before,after),frames)
    strict = all(observed["B"]["gates"].values()) and hypit["original_audio_pcm_verified"]
    summary = {"key":key,"motif":old["motif"],"enamel":old["color"],
               "hypit":hypit,"A_final_sha256":old["hypit"]["file_sha256"],
               "reused_h3_isolated_latent_sha256":native.digest(latent),
               "reused_h3_isolated_decode_sha256":native.digest(video),
               "new_modelarts_calls":0,"measurement":observed,
               "technical_candidate_pass":strict, "relief_gate":relief}
    native.dump(folder / f"{key}-summary.json",summary)
    print(json.dumps({"key":key,"strict":strict,"relief_gate":relief,"before":a,"after":b},
                     ensure_ascii=False),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=(*WHEEL_ARMS, "wheel-transfer", "badge", "variant-050", "variant-099"))
    opts = cli.parse_args()
    folder = WORK / opts.case
    folder.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    if opts.case == "badge":
        badge_case(folder)
    elif opts.case == "wheel-transfer":
        wheel_transfer_case(folder)
    elif opts.case.startswith("variant-"):
        badge_batch_case(folder,opts.case)
    else:
        wheel_case(opts.case,folder)


if __name__ == "__main__":
    main()
