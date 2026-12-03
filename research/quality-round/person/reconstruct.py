"""Reconstruct a complete H3 passenger from the paired native decodes and re-export with Hypit."""
from collections import namedtuple
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research"
for location in ("replacement-cabin-transfer", "replacement-wheel"):
    sys.path.insert(0, str(RESEARCH / location))

from run import deliver, digest, dump, high
from prepare import ARCHIVE, SIZED_MOTHER, evidence_inputs
from identity_probes import A_EYES, B_EYES, track_eyes

WORK = ROOT / ".runtime/quality-round/person"
REVIEW_FRAMES = (12, 48, 84, 120, 134)
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
RGB_LUMA = np.float32([.2126, .7152, .0722])
CFG = namedtuple("Arm", "archive controls native_id donor eye_anchors")
ARMS = {
    "b": CFG(".runtime/replacement-cabin-transfer/h3-hypit",
             ".runtime/replacement-cabin-transfer", "passenger-b", "25202-occupied", B_EYES),
    "a": CFG(".runtime/replacement-cabin-v2",
             ".runtime/replacement-cabin-v2/control", "cabin-passenger-v2", "25201-occupied", A_EYES),
}


def read_json(path):
    return json.loads(path.read_text())


def smoothstep(lo, hi, value):
    unit = np.clip((value - lo) / (hi - lo), 0., 1.)
    return unit * unit * (3. - 2. * unit)


def hd(frame, sigma=1.4):
    return frame - cv2.GaussianBlur(frame, (0, 0), sigma)


def rms(source, target, mask):
    selected = (source[mask] - target[mask]).astype(np.float64)
    return np.sqrt(np.mean(selected * selected))


def bandstats(frame, neutral, candidate, guide, matte, face):
    mask = (matte > .94) & face
    if np.count_nonzero(mask) < 500:
        raise ValueError("Insufficient opaque face coverage")
    seat = hd((frame - neutral) @ RGB_LUMA)[mask]
    correction = hd((candidate - frame) @ RGB_LUMA)[mask]
    foreground = hd((candidate - guide) @ RGB_LUMA)[mask]
    return {
        "seat_texture_projection": float(np.dot(seat, foreground) / max(1., np.dot(seat, seat))),
        "guide_rgb_rms": float(rms(candidate, guide, mask)),
        "visible_delta_rgb_rms": float(np.sqrt(np.mean(correction * correction))),
    }


def choose_vision():
    file = ROOT / "research/replacement-cabin-transfer/synthetic_face_landmarks.swift"
    binary = WORK / "vision-face"
    if not binary.is_file():
        subprocess.run(["swiftc", "-O", str(file), "-o", str(binary)], check=True, timeout=80)
    return binary


def landmarks(candidate_sources, target, runner):
    result = {}
    target.mkdir(exist_ok=True, parents=True)
    crop = (111, 56, 263, 207)
    size = np.array([crop[2]-crop[0], crop[3]-crop[1]], dtype=np.float64)
    for label, video in candidate_sources.items():
        folder = target / label
        folder.mkdir(exist_ok=True)
        paths = [folder / f"{i:03}.png" for i in range(len(video))]
        for p, frame in zip(paths, video, strict=True):
            Image.fromarray(frame).crop(crop).resize((304, 302), Image.Resampling.LANCZOS).save(p)
        rows = json.loads(subprocess.check_output([runner, *paths], timeout=90))
        values = []
        for record in rows:
            faces = [face for face in record["faces"]
                     if face["confidence"] >= .72 and len(face["eyes"]) == 2
                     and len(face["jaw"]) >= 8 and len(face["lips"]) >= 8 and len(face["nose"]) >= 4]
            if len(faces) != 1:
                values.append(None)
                continue
            face = faces[0]
            lips = np.array(face["lips"]) * size
            eyes = np.array(face["eyes"]) * size
            jaw = np.array(face["jaw"]) * size
            values.append({"eyes": eyes.tolist(), "jaw_extent": np.ptp(jaw, axis=0).tolist(),
                           "lip_height_width": float(np.ptp(lips[:, 1]) / max(1., np.ptp(lips[:, 0]))),
                           "yaw_degrees": None if face.get("yaw") is None else float(np.rad2deg(face["yaw"]))})
        result[label] = values
    return result


def face_measures(values, anchor):
    matched = [(a,b) for a,b in zip(values, anchor, strict=True) if a is not None and b is not None]
    offset = [np.linalg.norm(np.asarray(a["eyes"])-np.asarray(b["eyes"]), axis=-1).mean() for a,b in matched]
    lip_difference = [abs(a["lip_height_width"]-b["lip_height_width"]) for a,b in matched]
    lip_signal = np.asarray([row["lip_height_width"] for row in values if row is not None])
    return {"one_valid_face_frames": sum(x is not None for x in values),
            "valid_same_time_guide_pairs": len(matched),
            "eye_center_to_guide_p95_px": float(np.percentile(offset,95)) if matched else None,
            "lip_aspect_to_guide_mae": float(np.mean(lip_difference)) if matched else None,
            "detected_lip_aspect_interdecile_range": float(np.ptp(np.percentile(lip_signal,[10,90]))) if len(lip_signal) else None,
            "detected_lip_aspect_adjacent_acceleration_p95": float(np.percentile(np.abs(np.diff(lip_signal,n=2)),95)) if len(lip_signal)>2 else None}


def board(path, title, parts):
    width, row_h = 344, 246
    sheet = Image.new("RGB", (len(parts)*width+16, 85+len(REVIEW_FRAMES)*row_h), "#152c38")
    draw = ImageDraw.Draw(sheet)
    draw.text((14,10), title, fill="#ffffff", font=ImageFont.truetype(FONT,31))
    small = ImageFont.truetype(FONT,19)
    for column, (text, data) in enumerate(parts.items()):
        x = 12 + column*width
        draw.text((x,53), text, fill="#d1eceb", font=small)
        for row,i in enumerate(REVIEW_FRAMES):
            y = 85 + row*row_h
            patch = Image.fromarray(data[i]).crop((91,44,287,237))
            patch = patch.resize((214,211), Image.Resampling.LANCZOS)
            sheet.paste(patch,(x,y))
            still=Image.fromarray(data[i])
            still.thumbnail((113,82),Image.Resampling.LANCZOS)
            sheet.paste(still,(x+220,y+112))
            draw.text((x+5,y+4),f"{i/24:.2f} 秒", fill="white",font=small,stroke_width=2,stroke_fill="#1b3341")
    path.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(path,quality=94,subsampling=0)


def pcm_id(clip):
    return digest_bytes(subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",clip,"-map","0:a:0",
                                                "-c:a","pcm_s16le","-f","s16le","-"],timeout=20))


def digest_bytes(raw):
    from hashlib import sha256
    return sha256(raw).hexdigest()


def stabilize_face_delta(current, guide, matte, eyes, wide=False, guide_mix=0.):
    # Bring neighboring *residuals* into the current head coordinate frame.
    # The matched moving guide itself supplies the expression and eye motion.
    centers = eyes.mean(axis=1)
    height, width = current.shape[1:3]
    yy, xx = np.mgrid[:height, :width]
    difference = current.astype(np.float32) - guide
    stabilized = current.copy()
    gains = ((-2, .23), (-1, .56), (1, .56), (2, .23))
    if wide:
        gains = ((-4, .16), (-3, .32), (-2, .65), (-1, .95), (1, .95), (2, .65), (3, .32), (4, .16))
    for i, (origin, weight, center) in enumerate(zip(current, matte, centers, strict=True)):
        x, y = xx - center[0], yy - center[1]
        mouth = (1.-smoothstep(27., 39., abs(x))) * smoothstep(18., 29., y)
        mouth *= (1.-smoothstep(55., 66., y)) * smoothstep(.83, .985, weight)
        if not np.any(mouth):
            raise ValueError("Missing registered lower face on a delivered frame")
        patch = difference[i].copy()
        total = np.ones(weight.shape, np.float32)
        for step, gain in gains:
            j = i + step
            if not 0 <= j < len(current):
                continue
            x_shift, y_shift = centers[i] - centers[j]
            transform = np.float32([[1, 0, x_shift], [0, 1, y_shift]])
            eligible = gain * np.minimum(weight,cv2.warpAffine(matte[j], transform, (width,height)))
            patch += eligible[...,None] * cv2.warpAffine(difference[j], transform, (width,height))
            total += eligible
        residual = patch / total[...,None]
        change = np.clip((1. - guide_mix) * residual - difference[i], -14., 14.)
        value = origin + mouth[...,None]*change
        stabilized[i] = np.rint(value.clip(0.,255.)).astype(np.uint8)
    return stabilized


def run(label, stabilize=True, wide=False, guide_mix=0.):
    cfg = ARMS[label]
    archive, controls = ROOT / cfg.archive, ROOT / cfg.controls
    strategy = "wide-face-stabilization" if wide else "standard"
    if guide_mix:
        strategy = f"guide-residual-{guide_mix:g}"
    if not stabilize:
        strategy = "no-face-stabilization"
    output = WORK / (label if strategy == "standard" else f"{label}-{strategy}")
    output.mkdir(exist_ok=True, parents=True)
    registry, _ = evidence_inputs()
    source = ARCHIVE / "25201-empty" / "video.mp4"
    donor = ARCHIVE / cfg.donor / "video.mp4"
    master = (source, registry["25201-empty"]["video_sha256"])
    assert digest(source) == master[1] and digest(donor) == registry[cfg.donor]["video_sha256"]
    meta = read_json(controls / "control.json")
    native = read_json(archive / "native.json")
    old_delivery = read_json(archive / "delivery/delivery.json")
    raw = archive / "native" / cfg.native_id / "isolated/hero.mp4"
    z = raw.parent.parent / "isolated.latent"
    neutral_path = archive / "native/original/decode/hero.mp4"
    raw_id = f"{cfg.native_id}-isolated"
    isolated = native["weight_interventions"][cfg.native_id]
    assert not isolated["production_weight_written"] and isolated["rank"] == 3
    assert isolated["heldout_activation_rmse_after"] < isolated["heldout_activation_rmse_before"]
    assert native["resident_processes_unchanged"] and native["latent_changed_cells_outside_support"] == 0
    assert digest(neutral_path) == native["decodes"]["original"]["output_sha256"]
    assert digest(raw) == native["decodes"][raw_id]["output_sha256"]
    assert digest(z) == native["decodes"][raw_id]["input_sha256"]
    assert digest(SIZED_MOTHER) == meta["sized_source_sha256"]
    assert digest(controls / "controls.npz") == meta["controls_sha256"]
    old_output = archive / "delivery/replacement.mp4"
    assert digest(old_output) == old_delivery["variant"]["file_sha256"]
    prior = high.read(old_output)
    base = high.read(SIZED_MOTHER)
    optical = high.read(neutral_path)
    reconstruction = high.read(raw)
    fields = np.load(controls / "controls.npz", allow_pickle=False)
    guide, matte = fields["guide"],fields["matte"]
    protect = {key.removeprefix("guard_"): fields[key].astype(bool) for key in fields.files if key.startswith("guard_")}
    assert all(not np.any(mask & (matte>0)) for mask in protect.values())
    assert np.array_equal(guide[matte == 0],base[matte == 0])
    repro = output / "whole-person.mp4"
    baseline_export = output / "reference-architecture"
    revised = np.empty_like(base)
    edit_w = []
    eye_positions = track_eyes(guide,cfg.eye_anchors)
    yy, xx = np.mgrid[:base.shape[1], :base.shape[2]]
    for i, (orig, null, new, ref, weight) in enumerate(zip(base,optical,reconstruction,guide,matte,strict=True)):
        o,n,r,g = (x.astype(np.float32) for x in (orig,null,new,ref))
        eye = eye_positions[i].mean(axis=0)
        x,y = xx-eye[0], yy-eye[1]
        face_roi = ((x/48)**2+((y-8)/62)**2 <= 1.)
        support = weight > .91
        inner_distance = cv2.distanceTransform(np.uint8(support),cv2.DIST_L2,3)
        visible_person = smoothstep(1., 9., inner_distance)
        donor_details = np.clip(hd(g)-hd(r), -24,24)
        primary = .32 * donor_details
        # When the passenger is opaque, the native decoded foreground should
        # fully occlude the original seat. Keep the source-VAE cancellation
        # confined to the soft transitions, where it protects untouched trim.
        conventional = o + (r-n)
        recovered = conventional + visible_person[...,None] * (n-o)
        corrected = o + weight[...,None] * (recovered + visible_person[...,None]*primary - o)
        picture = np.rint(corrected.clip(0.,255.)).astype(np.uint8)
        picture[weight == 0] = orig[weight == 0]
        revised[i] = picture
        edit_w.append(int(np.count_nonzero(visible_person > .95)))
    if stabilize:
        revised = stabilize_face_delta(revised, guide, matte, eye_positions, wide, guide_mix)
    assert np.array_equal(revised[matte == 0],base[matte == 0])
    assert all(np.array_equal(revised[guard],base[guard]) for guard in protect.values())
    high.output(repro, revised, 0)
    shutil.copyfile(archive / "native.json",output / "native.json")
    dump(output / "candidates.json", {repro.stem: {"sha256": digest(repro), "native_decode": raw_id,
        "method": "recover opaque full-passenger foreground from stock H3 pair; carry bounded reference high-frequency",
        "new_npu_calls": 0}})
    delivered = deliver(output, repro, baseline_export, master)
    final_path = baseline_export / "replacement.mp4"
    final = high.read(final_path)
    final_mother = high.read(baseline_export / "master.mp4")
    assert pcm_id(final_path) == pcm_id(source)
    encoded_error = np.abs(final.astype(np.int16) - final_mother.astype(np.int16)).mean(axis=-1)
    quality = {key:float(np.percentile([np.mean(p[m]) for p,m in zip(encoded_error,mask,strict=True)],95))
               for key,mask in protect.items()}
    reconstructed, baseline_final = [], []
    for i, (orig, null, ref, candidate, weight, old) in enumerate(zip(base,optical,guide,final,matte,prior,strict=True)):
        eye = eye_positions[i].mean(axis=0)
        face = ((xx-eye[0])/48)**2+((yy-eye[1]-8)/62)**2 <= 1.
        reconstructed.append(bandstats(orig.astype(np.float32),null.astype(np.float32),
                                        candidate.astype(np.float32),ref.astype(np.float32),weight,face))
        baseline_final.append(bandstats(orig.astype(np.float32),null.astype(np.float32),
                                        old.astype(np.float32),ref.astype(np.float32),weight,face))
    get_median = lambda values,key: float(np.median([row[key] for row in values]))
    before_values = {key:get_median(baseline_final,key) for key in reconstructed[0]}
    after_values = {key:get_median(reconstructed,key) for key in reconstructed[0]}
    marks = landmarks({"guide":guide,"previous":prior,"whole":final},output / "landmarks",choose_vision())
    checks = {tag: face_measures(mark,marks["guide"]) for tag,mark in marks.items()}
    shape = delivered["timeline"]
    portrait_after = checks["whole"]
    gates = {
        "full_144_frame_6_second_hypit": shape == {"width":576,"height":384,"fps":24,"frames":144,"duration_s":6.},
        "source_pcm_preserved": delivered["audio"]["pcm_identical_to_source"],
        "isolated_rank3_on_verified_archived_decode": isolated["rank"] == 3 and not isolated["production_weight_written"],
        "maximum_protected_frame_average_rgb_error_p95_at_most_2_5": max(quality.values()) <= 2.5,
        "one_robust_face_all_frames": portrait_after["one_valid_face_frames"] == 144,
        "tracked_eye_error_at_most_6px_p95": portrait_after["eye_center_to_guide_p95_px"] is not None
                                              and portrait_after["eye_center_to_guide_p95_px"] <= 6.,
        "lip_contour_distance_at_most_0_12": portrait_after["lip_aspect_to_guide_mae"] is not None
                                           and portrait_after["lip_aspect_to_guide_mae"] <= .12,
        "person_opaque_core_at_least_10000_pixels_all_frames": min(edit_w) >= 10_000,
    }
    proof = {"direction":"person","arm":label,"scope":"6s fixed cabin, one full native H3 donor upper body and head; scene/driver frozen",
             "donor_sha256":digest(donor),"original_h3_master_sha256":master[1],"old_output_sha256":digest(old_output),
             "source_control_sha256":meta["controls_sha256"],"decoded_input_latent_sha256": digest(z),
             "rank3_decode_sha256":digest(raw),"neutral_original_h3_decode_sha256":digest(neutral_path),
             "hypit_output_sha256":digest(final_path),"hypit_id":delivered["variant"]["hypit_build_id"],
             "same_pcm_sha256":pcm_id(final_path),"new_h3_video_or_vae_calls":0,
             "maximum_protected_frame_average_rgb_mae_p95":quality,
             "opaque_pixels_range":[min(edit_w),max(edit_w)],"face":checks,
             "before_face":before_values,"after_face":after_values,
             "temporal_residual_strategy":strategy, "pre_encode_outside_edit_changed_pixels":0,"gates":gates,"strict_technical_pass":all(gates.values()),
             "user_or_commercial_review":"pending; scope excludes arbitrary identity and cross-shot mouth synchronization"}
    dump(output / "proof.json", proof)
    board(output / "same-time.jpg", f"副驾 {label.upper()} · 原有成片与整段上身重建", {
        "空座原 H3 母版":base, "上一版同身份成片":prior, "匹配的上身引导":guide, "本轮 Hypit 成片":final,
    })
    print(json.dumps({"case":label,"gates":gates,"face":checks,"before":before_values,"after":after_values},ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=tuple(ARMS))
    treatment = cli.add_mutually_exclusive_group()
    treatment.add_argument("--no-face-stabilization", action="store_true", help="Run without temporal residual filtering.")
    treatment.add_argument("--wide-face-stabilization", action="store_true", help="Test an eight-neighbor residual filter without changing the donor motion.")
    treatment.add_argument("--guide-mix", type=float, choices=(.35, .65), default=0.,
                           help="Allow the matched original H3 guide to carry more of the lower-face detail.")
    args = cli.parse_args()
    cv2.setNumThreads(2)
    WORK.mkdir(exist_ok=True,parents=True)
    run(args.arm, not args.no_face_stabilization, args.wide_face_stabilization, args.guide_mix)
