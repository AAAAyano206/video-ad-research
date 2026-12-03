"""Register a verified car-free H3 tram-depot plate behind the master barrier."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
SIZED = ROOT / ".runtime/replacement-body/hypit/mother-7q_pkw8e/sized-master.mp4"
SIZED_SHA = "f73ae35b31a5aa4b7f05b34f11976231c9db8c95e434472ad3ee5b66dacf43a2"
TRACK = ROOT / ".runtime/fresh100/structure/structure-masks.npz"
COHORT = ROOT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
CASE = "overcast-tram-depot-23101"
DONOR_NUMBER = 110
DONOR_BOTTOM = 62
HEIGHT, WIDTH, FRAMES = 384, 576, 144
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")

# Five independent reads of the lower extent of the available distant view.
# In the opening, the left samples follow the cliff/road contact and preserve
# the road bend. Later samples trace the coast-side concrete barrier cap.
KEY_X = (0, 144, 287, 431, 575)
CAP = np.array(((0, 167, 172, 184, 194, 200), (12, 165, 167, 180, 188, 194),
                (24, 156, 165, 173, 179, 185), (36, 151, 161, 171, 175, 180),
                (48, 147, 154, 162, 172, 178), (60, 149, 154, 159, 167, 174),
                (72, 146, 151, 160, 170, 176), (84, 147, 151, 158, 171, 175),
                (96, 147, 150, 156, 166, 172), (108, 149, 154, 159, 166, 171),
                (120, 150, 154, 161, 170, 173), (132, 150, 156, 161, 172, 174),
                (143, 153, 156, 161, 171, 175)), dtype=np.float32)


def adapter():
    spec = importlib.util.spec_from_file_location("source_body", RESEARCH / "replacement-body/control.py")
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def ease(values):
    clean = np.clip(values, 0., 1.)
    return clean*clean*(3.-2.*clean)


def movie_frame(path, index):
    video = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                                     "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-an",
                                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=15)
    return np.frombuffer(video, np.uint8).reshape(256, 384, 3)


def donor_plate(body):
    source = COHORT / "source-only" / CASE / "source.mp4"
    capture = COHORT / "capture-audit/receipt.json"
    annotations = COHORT / "source-annotations" / f"{CASE}.json"
    history_file = COHORT / "results/runs" / f"{CASE}--base" / "history.json"
    audit, regions = map(lambda p: json.loads(p.read_text()), (capture, annotations))
    proof = next(r for r in audit["cases"] if r["scene"]=="overcast-tram-depot" and r["seed"]==23101)
    fingerprint = body.digest(source)
    history = json.loads(history_file.read_text())
    model = history["prompt"][2]["1"]["inputs"]["unet_name"]
    if (fingerprint != proof["video_sha256"] or fingerprint != regions["source_sha256"]
            or history["prompt"][1] != proof["h3_request"] or not history["status"]["completed"]
            or model != "minimax_h3_fl2va_int8_convrot.safetensors"):
        raise ValueError("The donor does not match its original H3 capture and foreground trace")
    polygon = next(poly for poly in regions["foreground"]
                   if poly["start_frame"] <= DONOR_NUMBER <= poly["end_frame"])
    safe_top = min(y*256 for name in ("polygon", "polygon_end") for _, y in polygon[name])
    if safe_top <= DONOR_BOTTOM+4:
        raise ValueError("The selected plate intersects the tracked red car or its buffer")
    picture = movie_frame(source, DONOR_NUMBER)
    return picture, proof | {"checkpoint": model, "capture_sha256": body.digest(capture),
                             "previous_execution_history_sha256": body.digest(history_file),
                             "foreground_trace_sha256": body.digest(annotations), "trimmed_max_y": DONOR_BOTTOM,
                             "safest_donor_foreground_top_y": safe_top}


def sky_track(frames):
    valid = np.zeros((HEIGHT, WIDTH), np.uint8)
    valid[10:109, 250:WIDTH-14] = 255
    gray = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in frames]
    x_steps, counts = [0.], [0]
    for before, after in zip(gray[:-1], gray[1:], strict=True):
        points = cv2.goodFeaturesToTrack(before, 64, .012, 8, mask=valid)
        displacement = 0.
        count = 0
        if points is not None:
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None,
                                                            winSize=(23, 23), maxLevel=2)
            if next_points is not None:
                round_trip, good, _ = cv2.calcOpticalFlowPyrLK(after, before, next_points, None,
                                                               winSize=(23, 23), maxLevel=2)
                b, n, rb = (x[:, 0] for x in (points, next_points, round_trip))
                delta = n-b
                support = (status[:, 0] > 0) & (good[:, 0] > 0) & (np.linalg.norm(rb-b, axis=1) < .68)
                support &= np.linalg.norm(delta, axis=1)<6.
                count = int(support.sum())
                if count >= 5:
                    displacement = float(np.median(delta[support, 0]))
        x_steps.append(displacement)
        counts.append(count)
    integrated = np.cumsum(x_steps).astype(np.float32)
    smoothed = cv2.GaussianBlur(integrated[:, None], (1, 0), 0, sigmaY=2.)[:, 0]
    # Partial yaw proxy permits much wider stable plate coverage and reduces
    # application of zoom induced motion to distant static overhead lines.
    normalized = (smoothed-smoothed.min())/max(float(np.ptp(smoothed)), 1.)
    registered = np.clip(58.*normalized-29., -29., 29.)
    return registered, integrated, counts


def horizon_row(frame, car, cap):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    strip = gray[:, 467:565]
    y_limit = int(cap[-1]-4)
    trial = np.arange(max(120, y_limit-55), y_limit-2)
    valid = (strip[trial-2]-strip[trial+3]) * (~car[trial, 467:565])
    confidence = np.median(valid, axis=1)
    best = int(np.argmax(confidence))
    return int(trial[best]), round(float(confidence[best]), 3)


def layer_frame(source, car, frame, donor, dx, cap, grid):
    xx, yy = grid
    seam = cap[None, :]-4.
    # Keep the donor row free of the second car even at bilinear edges. Let the
    # same scene's largely horizontal barrier carry the distal camera pitch.
    x_map = (xx-WIDTH/2-dx)/1.83+191.5
    # Map all of the visible sky with a smooth vertical curve. Keep the
    # derivative near the skyline close to the horizontal sampling scale;
    # the nearly uniform overhead sky can absorb the residual scale change.
    vertical = (DONOR_BOTTOM-1.) * np.power(np.clip(yy/seam, 0., 1.), 1.44)
    donor_sample = cv2.remap(donor, x_map.astype(np.float32), np.clip(vertical, 0., DONOR_BOTTOM).astype(np.float32),
                             cv2.INTER_LINEAR)
    donor_sample = np.clip(donor_sample + np.float32([3., -2., -10.]), 0., 255.)
    guard_vehicle = cv2.dilate(car.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    guard_road = yy >= seam+16.
    guard_barrier = yy >= seam
    lock = guard_vehicle | guard_barrier | guard_road
    alpha = ease((seam-yy)/4.)
    inside = (vertical>=0.) & (vertical<DONOR_BOTTOM) & (x_map>1.) & (x_map<382.)
    alpha *= inside
    alpha[lock] = 0.
    matte = np.where(alpha>.010, np.minimum(alpha*2.25, 1.), 0.).astype(np.float32)
    rgb = source.astype(np.float32)
    edited = np.rint(np.clip(rgb + (donor_sample-rgb)*alpha[..., None], 0., 255.)).astype(np.uint8)
    edited[matte==0] = source[matte==0]
    changed = np.any(edited!=source, axis=2)
    if np.any(changed & (lock | (matte==0))):
        raise AssertionError("The distant layer changed protected foreground")
    measured, contrast = horizon_row(source, car, cap)
    return {"guide": edited, "matte": matte, "guard_vehicle": guard_vehicle, "guard_road_shadow": guard_road,
            "guard_barrier": guard_barrier, "guard_outside": matte==0}, {
        "frame": frame, "changed_pixels": int(changed.sum()), "source_horizon_y": measured,
        "source_horizon_contrast": contrast, "registered_plate_x_shift_px": round(float(dx), 3),
        "conservative_crest_at_key_x": (cap[np.array(KEY_X)]-4).round(2).tolist(),
        "donor_coverage_px_in_frame": int((matte>.6).sum())}


def evidence(path, master, guide, donor):
    font = ImageFont.truetype(FONT, 19) if FONT.is_file() else ImageFont.load_default()
    canvas = Image.new("RGB", (1000, 1635), "#142734")
    d = ImageDraw.Draw(canvas)
    d.text((14, 10), "原 H3 远景候选 · 同母版逐帧护栏分层", font=font, fill="white")
    d.text((14, 44), "上方为归档供体，细线以上取样。下方逐行看母版和合成引导。", font=font, fill="#d4e2e9")
    img = Image.fromarray(donor)
    canvas.paste(img, (14, 80))
    d.line((14, 80+DONOR_BOTTOM, 14+383, 80+DONOR_BOTTOM), fill="#f8e394", width=2)
    d.text((418, 96), "原生 H3 有轨电车供体第 110 帧", font=font, fill="white")
    d.text((418, 134), "红车、原地面以及近处杂物均未进入引导。", font=font, fill="#d4e2e9")
    d.text((418, 173), "母版原车、护栏、轮毂、阴影和反射使用原像素。", font=font, fill="#d4e2e9")
    for row, index in enumerate((0, 36, 60, 96, 134)):
        y = 353+row*251
        for col, item in enumerate((master[index], guide[index])):
            x = 14+col*493
            name = "母版" if not col else "远景结构引导"
            d.text((x, y), f"{index/24:.2f} 秒   {name}", font=font, fill="white")
            img = Image.fromarray(item)
            img.thumbnail((479, 217), Image.Resampling.BICUBIC)
            canvas.paste(img, (x, y+26))
    canvas.save(path, quality=93, subsampling=0)


def run(source, out):
    cv2.setNumThreads(2)
    body = adapter()
    track = json.loads(body.MARKS.read_text())
    if body.digest(source) != SIZED_SHA or body.digest(TRACK) != track["mask_sha256"]:
        raise ValueError("Use the exact Hypit-sized master and its correlated car matte")
    source_rgb = body.read_source(source)
    with np.load(TRACK, allow_pickle=False) as fields:
        cars = np.stack([body.resize_mask(mask).astype(bool) for mask in fields["car"]])
    raw, provenance = donor_plate(body)
    donor = raw[:DONOR_BOTTOM+1].astype(np.float32)
    drift, unconstrained, tracked = sky_track(source_rgb)
    line_points = [np.interp(np.arange(FRAMES), CAP[:, 0], CAP[:, row]) for row in range(1, CAP.shape[1])]
    profiles = [np.interp(np.arange(WIDTH), KEY_X, col).astype(np.float32) for col in np.stack(line_points, 1)]
    grid = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    states = [layer_frame(rgb, car, i, donor, drift[i], profiles[i], grid)
              for i, (rgb, car) in enumerate(zip(source_rgb, cars, strict=True))]
    controls, rows = zip(*states, strict=True)
    arrays = {key: np.stack([frame[key] for frame in controls]) for key in controls[0]}
    out.mkdir(exist_ok=True, parents=True)
    product = out/"controls.npz"
    np.savez_compressed(product, **arrays)
    evidence(out/"same-time-guide.jpg", source_rgb, arrays["guide"], raw)
    Image.fromarray(raw).save(out/"donor-f110.png")
    report = {"source_sha256": body.MASTER_SHA256, "sized_source_sha256": SIZED_SHA,
              "structure_sha256": track["mask_sha256"], "controls_sha256": body.digest(product),
              "donor": provenance, "donor_frame": DONOR_NUMBER, "frame_count": FRAMES,
              "track_kind": "manual visible barrier and land/road keyframes with conservative 4px margin; median LK cloud flow",
              "track_frames_with_at_least_five_valid_features": int(np.count_nonzero(np.asarray(tracked)>=5)),
              "unscaled_cloud_shift_px_range": [float(unconstrained.min()), float(unconstrained.max())],
              "applied_scene_shift_px_range": [float(drift.min()), float(drift.max())],
              "scope": "far H3 skyline and sky only; lighting and reflections still from the mother",
              "guard_fields": [key for key in arrays if key.startswith("guard_")], "rows": rows}
    (out/"control.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SIZED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.out)
