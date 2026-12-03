"""Recover native background texture around the full-shot side-view wagon edit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import subprocess
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WAGON = ROOT / ".runtime/remaining-delivery/station-model/wagon-donor"
WORK = ROOT / ".runtime/quality-round/body-paint"
CONTROL = WAGON / "outputs-v3"
SELECTIVE = ("selective", "selective-detail", "selective-detail2", "selective-detail3", "selective-detail4")
TEXTURE_STRENGTH = {"selective-detail": 1.32, "selective-detail2": 1.55, "selective-detail3": 1.93, "selective-detail4": 2.68}
OLD = WAGON / "actual-residual-flare-final"
sys.path.insert(0, str(ROOT / "research/replacement-wheel"))
from run import deliver, digest, dump


def read_rgb(path):
    data = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
         "-map", "0:v:0", "-frames:v", "144", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        timeout=60,
    )
    return np.frombuffer(data, dtype=np.uint8).reshape(144, 384, 576, 3)


def lossless(path, pixels):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "2", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", "576x384", "-r", "24", "-i", "-", "-an",
         "-c:v", "libx264rgb", "-preset", "fast", "-crf", "0", "-frames:v", "144", str(path)],
        input=pixels.tobytes(), check=True, timeout=90,
    )


def ramp(value, low, high):
    beta = np.clip((value - low) / (high - low), 0, 1)
    return beta * beta * (3 - 2 * beta)


def luma(pixels):
    return pixels.astype(np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)


def restore(master, base, matte, enabled, strength=1.):
    old_luma = luma(master)
    cur_luma = luma(base)
    source_chroma = master.astype(np.float32) - old_luma[..., None]
    base_chroma = base.astype(np.float32) - cur_luma[..., None]
    source_low = cv2.GaussianBlur(old_luma, (0, 0), 3.8)
    base_low = cv2.GaussianBlur(cur_luma, (0, 0), 3.8)
    chroma_difference = np.linalg.norm(
        cv2.GaussianBlur(source_chroma - base_chroma, (0, 0), 4.2), axis=2)
    # Avoid restoring broad colored flares that the previous review intentionally
    # removed. The luminance check also keeps diffuse overexposure out.
    compatible = ((1-ramp(chroma_difference, 9, 29))
                  * (1-ramp(np.abs(source_low-base_low), 10, 36)))
    above = np.arange(master.shape[0])[:, None] < int(np.argwhere(matte > .50)[:, 0].min()) - 3
    distance = cv2.distanceTransform((matte == 0).astype(np.uint8), cv2.DIST_L2, 3)
    editable = (distance > 6) & above & enabled
    support = ramp(distance, 6, 22) * compatible * editable
    src_detail = old_luma - source_low
    base_detail = cur_luma - base_low
    src_energy = cv2.GaussianBlur(np.abs(src_detail), (0, 0), 5.2)
    base_energy = cv2.GaussianBlur(np.abs(base_detail), (0, 0), 5.2)
    # A missing layer of fine branch texture is the indication to act.
    detail_loss = ramp(src_energy - base_energy, .38, 2.8)
    same_scene_color = 1-ramp(chroma_difference, 4, 16)
    gate = np.minimum(1., strength * support * detail_loss)
    if not np.any(gate):
        return base.copy(), gate
    texture = np.clip(src_detail - base_detail, -24, 24) * gate
    local_tone = np.clip(source_low - base_low, -15, 15) * gate * (.52 * same_scene_color)
    correction = (texture + local_tone)[..., None]
    # Keep the existing foreground, wheel, ground and road shadow untouched.
    edited = np.rint(np.clip(base + correction, 0, 255)).astype(np.uint8)
    if np.any(edited[~editable] != base[~editable]):
        raise ValueError("Outside-boundary pixel change")
    return edited, gate



def register_background(master, before, matte, frame, gray, track_fit, careful):
    canvas_y, canvas_x = np.indices(matte.shape)
    if not 129 <= frame <= 138:
        return before.copy(), np.zeros_like(matte), None
    # The prior corrections tracked two adjacent light-leak events. Use
    # spatial support from the archived problem window and source pixels
    # before/after it, while leaving vehicle and unrelated scene edits intact.
    if careful and frame < 134:
        # The earlier cyan flare also shifts the silhouette of the tall tree.
        # Same-frame detail can be recovered, but a broad warped overlay
        # introduces a new straight edge. Keep the conservative repair there.
        return before.copy(), np.zeros_like(matte), None
    left_event = (canvas_x < 443) & (canvas_y < 188) & (frame <= 134)
    right_event = (canvas_x >= 395) & (canvas_y < 203) & (frame >= 135)
    domain = left_event | right_event
    distance = cv2.distanceTransform((matte == 0).astype(np.uint8), cv2.DIST_L2, 3)
    roof = int(np.argwhere(matte > .5)[:, 0].min())
    supported = (canvas_y < roof - 4) & (distance > 6) & domain
    if not supported.any():
        return before.copy(), np.zeros_like(matte), None
    target = master[frame]
    # The current H3 frame is the sharpest source where it has no flare.
    # Known clean neighbors provide material evidence to detect saturated
    # contamination, and are used when their independently tracked overlap
    # reaches the needed canopy.
    anchor = 127 if frame <= 132 else 140
    transform, inliers = track_fit(gray[anchor], gray[frame], domain, canvas_y < roof-22)
    if inliers < 12:
        return before.copy(), np.zeros_like(matte), {"frame":frame,"registration_inliers":inliers}
    registered = cv2.warpAffine(master[anchor], transform, (target.shape[1], target.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    raw_l = luma(target)
    known_l = luma(registered)
    raw_c = target.astype(np.float32) - raw_l[...,None]
    known_c = registered.astype(np.float32) - known_l[...,None]
    def blur(a):
        return cv2.GaussianBlur(a, (0,0), 6.)
    tint_diff = np.linalg.norm(blur(raw_c-known_c),axis=2)
    brightness_diff = blur(raw_l-known_l)
    flash = ramp(tint_diff, 14, 29) * ramp(brightness_diff, 6, 27)
    flash = np.maximum(flash, ramp(tint_diff,23,42))
    flash = cv2.GaussianBlur(flash, (0,0), 3.)
    # The left and right edge generated by the earlier local repair may
    # be bright even when the corresponding current H3 surface is clean.
    tile_distance = cv2.distanceTransform(domain.astype(np.uint8),cv2.DIST_L2,3)
    gate = ramp(distance, 6, 14) * ramp(tile_distance, 0, 19) * supported
    if careful:
        if frame in (134,138):
            # The aligned source frame returns to its neutral foliage at the
            # exposed edge. Use its exact current texture, not an extrapolated
            # trunk from another position.
            flash = np.zeros_like(flash)
            gate *= ramp(cv2.GaussianBlur(
                np.abs(raw_l - luma(before)), (0,0), 3.), 4, 15)
        else:
            # For the three frames with a strong warm flare, keep the temporal
            # source only in its detected footprint, and avoid a hard seam.
            gate *= ramp(flash,.14,.63)
    goal = target.astype(np.float32) * (1-flash[...,None]) + registered * flash[...,None]
    output = np.rint(before * (1-gate[...,None]) + goal * gate[...,None]).astype(np.uint8)
    supported_flash = (flash > .55) & (gate > .55)
    excess = None
    if supported_flash.any():
        a, b, c = [im.astype(np.float32)[supported_flash] for im in (before,output,registered)]
        excess = [float(np.mean(np.abs(im-c))) for im in (a,b)]
    return output, gate, {
        "frame":frame,"registration_inliers":inliers,"anchor_frame":anchor,
        "confidence_source_pixels":int(np.count_nonzero((flash < .1) & (gate > .7))),
        "prior_and_new_anchor_rgb_error":excess,
    }


def measures(src, prior, after, stages, motion_boxes):
    kept = stages > .18
    exact = stages <= 0
    if not np.any(kept):
        raise ValueError("No selected background pixels")
    detail_before, detail_after, spatial = [], [], []
    for f in range(144):
        take = kept[f]
        if take.sum() < 128:
            continue
        images = [luma(pix[f]) for pix in (src, prior, after)]
        first, old, new = [image - cv2.GaussianBlur(image, (0, 0), 3.8) for image in images]
        detail_before.append(float(np.abs(old[take] - first[take]).mean()))
        detail_after.append(float(np.abs(new[take] - first[take]).mean()))
        spatial.append((f,float(np.abs(old[take] - first[take]).mean()),
                        float(np.abs(new[take] - first[take]).mean()),int(take.sum())))
    unchanged_zones = {
        "outside_cpu_support_pixel_frames_changed": int(np.count_nonzero(np.any(prior[exact] != after[exact],axis=-1))),
        "original_ground_and_wheels_touched_before_encoding": int(np.count_nonzero(np.any(prior[motion_boxes] != after[motion_boxes],axis=-1))),
    }
    return {
        "scope": "scene-side texture and tone only; fixed vehicle geometry",
        "active_frames": len(spatial), "baseline_detail_mae": float(np.mean(detail_before)),
        "corrected_detail_mae": float(np.mean(detail_after)),
        "frames_detail_error_improved": sum(a > b for a,b in zip(detail_before,detail_after)),
        "all_protected_pixels_before_encoding": unchanged_zones,
        "selected_frames": [{"frame": f, "before": a, "after": b, "pixels": n}
                            for f,a,b,n in spatial if f in (20, 70, 113, 120, 125, 130, 134, 138, 142)],
    }


def verify_delivery(src, old, new, gate, matte, guard_ground, audit):
    def margin(ids, before, after):
        deltas = np.abs(after.astype(np.float32)-before)[ids]
        return float(deltas.mean()) if deltas.size else 0.0

    exact = gate <= 0
    guard_critical = (matte > .5) | guard_ground
    critical = margin(guard_critical, old, new)
    background_drift_pre = audit["all_protected_pixels_before_encoding"]
    # CRF1 frame decoding is allowed a small difference even when all
    # pre-Hypit bytes are unchanged. Mandatory high-gradient identity check
    # catches changed vehicle geometry independent of the restoration metric.
    vehicle_unchanged = []
    for f in range(144):
        area = matte[f] > .75
        car_before = luma(old[f])[area]
        car_now = luma(new[f])[area]
        vehicle_unchanged.append(float(np.corrcoef(car_before,car_now)[0,1]))
    checks = {
        "outside_cpu_support_exact": background_drift_pre["outside_cpu_support_pixel_frames_changed"] == 0,
        "ground_and_wheels_exact_before_encoding": background_drift_pre["original_ground_and_wheels_touched_before_encoding"] == 0,
        "real_delivery_has_all_frames": len(new) == 144,
        "released_body_and_road_rgb_mean_drift_le_1": critical < 1.0,
        "released_core_luma_correlation_min_ge_0_995": min(vehicle_unchanged) >= .995,
        "native_background_detail_quality_improves_ge_20pct": audit["corrected_detail_mae"] <= .8 * audit["baseline_detail_mae"],
    }
    return {"checks":checks, "released_protected_roi_rgb_mean_change":critical,
            "released_full_outside_rgb_mean_change":margin(exact,old,new),
            "released_vehicle_core_luma_correlation_min":min(vehicle_unchanged)}


def run(mode):
    work = WORK / f"wagon-{mode}"
    work.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    start = time.monotonic()
    reg = json.loads((CONTROL / "master-receipt.json").read_text())
    ctl = json.loads((CONTROL / "control.json").read_text())
    receipt_path = OLD / "delivery/delivery.json"
    original = json.loads(receipt_path.read_text())
    source = Path(reg["asset"])
    native = OLD / "native.json"
    before_clip = OLD / "delivery/replacement.mp4"
    mother = OLD / "delivery/master.mp4"
    controls = CONTROL / "controls.npz"
    assert original["native_receipt_sha256"] == digest(native)
    assert original["variant"]["file_sha256"] == digest(before_clip)
    assert original["master"]["file_sha256"] == digest(mother)
    assert reg["video_sha256"] == digest(source)
    assert ctl["controls_sha256"] == digest(controls)
    with np.load(controls, allow_pickle=False) as payload:
        matte, ground = payload["matte"], payload["guard_ground"] | payload["guard_contact_shadow"]
    master, before = read_rgb(mother), read_rgb(before_clip)
    output, accepted, registrations = [], [], []
    if mode == "registered" or mode in SELECTIVE:
        sys.path.insert(0, str(ROOT / "research/replacement-model-multiview"))
        from station_flare_recovery import feature_image, tracked_fit
        gray = [feature_image(frame) for frame in master]
    for frame, (mother_frame, before_frame, support) in enumerate(zip(master, before, matte, strict=True)):
        trial, weight = restore(
            mother_frame, before_frame, support,
            mode == "guarded" or mode in SELECTIVE or frame >= 120,
            TEXTURE_STRENGTH.get(mode, 1.0),
        )
        if mode == "registered" or mode in SELECTIVE:
            recovered, recovery, details = register_background(master, before_frame, support, frame, gray, tracked_fit, mode in SELECTIVE)
            # The registered pass supersedes the conservative high-pass arm
            # only inside the accepted local fixture.
            try_registered = recovery > 0
            trial[try_registered] = recovered[try_registered]
            weight = np.maximum(weight, recovery)
            if details:
                registrations.append(details)
        output.append(trial)
        accepted.append(weight)
    output, accepted = np.stack(output), np.stack(accepted)
    res = measures(master,before,output,accepted,ground | (matte > .5))
    res["local_registration"] = registrations
    target = work / "candidate.mp4"
    lossless(target, output)
    assert np.array_equal(read_rgb(target), output)
    np.savez_compressed(work / "background-mask.npz", weight=accepted.astype(np.float16))
    shutil.copyfile(native, work / "native.json")
    candidate = {"sha256":digest(target), "native_decode":original["candidate"]["native_decode"],
                 "highpass_guide_share":original["candidate"]["highpass_guide_share"],
                 "before_hypit_delivery_sha256":digest(receipt_path),
                 "mode":mode, "mask_sha256":digest(work/"background-mask.npz"),
                 "scope":"isolated archived candidate and source-aligned backdrop repair"}
    dump(work / "candidates.json", {target.stem:candidate})
    delivered = deliver(work,target,work/"delivery",(source,digest(source)))
    new = read_rgb(work / "delivery/replacement.mp4")
    assert all(ctl["grade"].values())
    assert delivered["audio"]["pcm_identical_to_source"]
    assert delivered["timeline"] == original["timeline"]
    checks = verify_delivery(master,before,new,accepted,matte,ground,res)
    encoded = measures(master,before,new,accepted,ground | (matte > .5))
    checks["checks"]["encoded_background_detail_quality_improves_ge_20pct"] = (
        encoded["corrected_detail_mae"] <= .8 * encoded["baseline_detail_mae"]
    )
    proof = res | checks | {
        "actual_encoded_detail_mae_before_after": [encoded["baseline_detail_mae"],encoded["corrected_detail_mae"]],
        "actual_encoded_selected_frames": encoded["selected_frames"],
        "prior_control_all_pass": all(ctl["grade"].values()),
        "heldout_wheel_center_median_max_px": ctl["heldout_wheel_center_error_median_max_px"],
        "unchanged_original_pcm": delivered["variant"]["decoded_pcm_sha256"] == original["variant"]["decoded_pcm_sha256"],
        "delivery_sha256": digest(work / "delivery/delivery.json"), "new_output_sha256": digest(work / "delivery/replacement.mp4"),
        "before_output_sha256": digest(before_clip), "master_output_sha256":digest(mother),
        "isolated_native_decode":candidate["native_decode"], "new_modelarts_calls":0,
        "wall_s": round(time.monotonic()-start,3),
    }
    dump(work / "body-audit.json", proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("guarded", "late", "registered", *SELECTIVE), default="guarded")
    run(cli.parse_args().mode)
