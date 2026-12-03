"""Prepare temporally registered H3 background plate trials on the coastal master."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("environment_control", HERE.parent / "replacement-environment/control.py")
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
H, W, N = base.HEIGHT, base.WIDTH, base.FRAMES
DONORS = {
    "tram": ("overcast-tram-depot", 23101, 98, 143, 62, "有轨电车远景"),
    "arcade": ("sunlit-glass-arcade", 23104, 8, 62, 105, "玻璃廊柱远景"),
    "ferry": ("covered-ferry-exit", 23108, 8, 78, 59, "渡轮舷窗远景"),
}


def read_archive(body, scene, seed, start, end, bottom):
    case = f"{scene}-{seed}"
    archive = base.COHORT / "source-only" / case / "source.mp4"
    audit_file = base.COHORT / "capture-audit/receipt.json"
    regions_file = base.COHORT / "source-annotations" / f"{case}.json"
    history_file = base.COHORT / "results/runs" / f"{case}--base" / "history.json"
    audit, regions, history = [json.loads(path.read_text()) for path in (audit_file, regions_file, history_file)]
    receipt = next(row for row in audit["cases"] if row["scene"] == scene and row["seed"] == seed)
    checkpoint = history["prompt"][2]["1"]["inputs"]["unet_name"]
    if (body.digest(archive) != receipt["video_sha256"] or body.digest(archive) != regions["source_sha256"]
            or receipt["h3_request"] != history["prompt"][1] or not history["status"]["completed"]
            or checkpoint != "minimax_h3_fl2va_int8_convrot.safetensors"):
        raise ValueError(f"Source does not match original H3 archive: {case}")
    clearance = []
    for frame in range(start, end + 1):
        masks = [key for key in regions["foreground"] if key["start_frame"] <= frame <= key["end_frame"]]
        top = min(y * 256 for key in masks for poly in ("polygon", "polygon_end") for _, y in key.get(poly, ()))
        clearance.append(top - bottom)
    if min(clearance) <= 4:
        raise ValueError("The original donor car may cross the registered plate")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(archive), "-map", "0:v:0", "-an",
        "-frames:v", str(end + 1), "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-"
    ], timeout=40)
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 256, 384, 3)[start:end + 1, :bottom + 1]
    if len(frames) != end + 1 - start:
        raise ValueError(f"Original archive did not decode through {end}")
    return frames, receipt | {"checkpoint": checkpoint, "capture_sha256": body.digest(audit_file),
                              "history_sha256": body.digest(history_file), "trace_sha256": body.digest(regions_file),
                              "frame_range": [start, end], "highest_donor_row_used": bottom,
                              "minimum_clearance_px": min(clearance)}


def track_plate(planes):
    gray = [cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY) for plate in planes]
    mask = np.zeros_like(gray[0])
    mask[5:-5, 36:-36] = 255
    accepted, offsets = [0], [np.zeros(2, np.float32)]
    for before, after in zip(gray[:-1], gray[1:], strict=True):
        points = cv2.goodFeaturesToTrack(before, 65, .015, 6, mask=mask)
        accepted.append(0)
        step = np.zeros(2, np.float32)
        if points is not None:
            new, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(19, 19), maxLevel=2)
            back, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, new, None, winSize=(19, 19), maxLevel=2)
            motion = new[:, 0] - points[:, 0]
            consistent = (forward[:, 0] == 1) & (backward[:, 0] == 1)
            consistent &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < .75
            consistent &= np.linalg.norm(motion, axis=1) < 8.
            consensus = motion[consistent]
            if len(consensus) >= 5:
                keep = np.linalg.norm(consensus - np.median(consensus, axis=0), axis=1) < 2.
                if keep.sum() >= 5:
                    accepted[-1] = int(keep.sum())
                    step = np.median(consensus[keep], axis=0)
        offsets.append(offsets[-1] + step)
    drift = np.array(offsets)
    drift -= drift[len(drift) // 2]
    smoothed = cv2.GaussianBlur(drift, (1, 0), sigmaX=0, sigmaY=1.25)
    return smoothed, accepted


def master_controls(body):
    marks = json.loads(body.MARKS.read_text())
    if body.digest(base.SIZED) != base.SIZED_SHA or body.digest(base.TRACK) != marks["mask_sha256"]:
        raise ValueError("Expected the frozen coastal master and its correlated vehicle trace")
    rgb = body.read_source(base.SIZED)
    with np.load(base.TRACK, allow_pickle=False) as fields:
        cars = np.stack([body.resize_mask(mask).astype(bool) for mask in fields["car"]])
    drift, _, support = base.sky_track(rgb)
    rows = [np.interp(np.arange(N), base.CAP[:, 0], anchor) for anchor in base.CAP[:, 1:].T]
    cap = np.stack([np.interp(np.arange(W), base.KEY_X, values) for values in np.array(rows).T]).astype(np.float32)
    trace = np.stack([cv2.dilate(car.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for car in cars])
    return rgb, trace, drift, cap, support, marks["mask_sha256"]


def visible_barrier(rgb, vehicle, prior):
    height, width = vehicle.shape
    xx = np.arange(width)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Concrete gets darker and markedly less blue than the water immediately
    # above. Average evidence across neighbouring unoccluded columns first.
    blue = rgb[:, :, 2].astype(np.float32) - rgb[:, :, 0]
    score = (np.roll(luma, 3, axis=0) - np.roll(luma, -3, axis=0))
    score += 0.9 * (np.roll(blue, 3, axis=0) - np.roll(blue, -3, axis=0))
    allowed = ~cv2.dilate(vehicle.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    blur_allowed = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), 6, sigmaY=.8)
    score = cv2.GaussianBlur(score * allowed, (0, 0), 6, sigmaY=.8) / np.maximum(blur_allowed, .01)
    center = np.rint(prior).astype(int)
    possible = np.clip(center[None, :] + np.arange(-2, 19)[:, None], 3, height - 4)
    votes = score[possible, xx] - .18 * np.abs(possible - center[None, :] - 7)
    votes[blur_allowed[possible, xx] < .55] = 0
    selected = votes.argmax(axis=0)
    positions = possible[selected, xx]
    verified = (votes[selected, xx] >= 11) & ((positions - center) >= 0)
    if verified.sum() < width // 6:
        return prior - 4, int(verified.sum())
    correction = np.interp(xx, xx[verified], (positions - prior)[verified]).astype(np.float32)
    correction = cv2.GaussianBlur(correction[None, :], (0, 0), 10)[0]
    # Keep a small margin and cap the add-on so isolated textures cannot move
    # the cut into the concrete.
    return prior + np.clip(correction - 2.25, -4, 15), int(verified.sum())


def donor_frames_on_timeline(frames, interpolate):
    timeline = np.linspace(0, len(frames) - 1, N)
    nearest = frames[np.rint(timeline).astype(int)]
    if not interpolate:
        return timeline, nearest, nearest
    height, width = frames.shape[1:3]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    grid = np.stack((x, y), axis=-1)
    luma = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    flow = []
    for first, second in zip(luma[:-1], luma[1:], strict=True):
        forward = cv2.calcOpticalFlowFarneback(first, second, None, .5, 3, 19, 3, 5, 1.2, 0)
        reverse = cv2.calcOpticalFlowFarneback(second, first, None, .5, 3, 19, 3, 5, 1.2, 0)
        # Moving objects may have one-way occlusion at an edge. Clip the
        # interpolation displacement; a near frame remains the safe source.
        flow.append((np.clip(forward, -7., 7.), np.clip(reverse, -7., 7.)))
    matched = []
    for time in timeline:
        lower = int(time)
        share = float(time - lower)
        if share <= 1e-5:
            matched.append(frames[lower])
            continue
        forward, reverse = flow[lower]
        maps = (grid - share * forward, grid - (1. - share) * reverse)
        before, after = [cv2.remap(frame, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                         for frame, coords in zip(frames[lower:lower+2], maps, strict=True)]
        matched.append(cv2.addWeighted(before, 1. - share, after, share, 0))
    return timeline, np.stack(matched), nearest


def donor_continuity(sequence):
    difference = np.abs(np.diff(sequence.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    return {"neighbor_pairs": len(difference), "duplicate_neighbor_pairs": int(np.count_nonzero(difference == 0)),
            "raw_plate_rgb_mean_abs_step_p95": round(float(np.percentile(difference, 95)), 4)}


def prepare(out, key, body, source, refined, motion_interpolation):
    scene, seed, start, end, depth, label = DONORS[key]
    frames, donor = read_archive(body, scene, seed, start, end, depth)
    offsets, points = track_plate(frames)
    rgb, vehicle, master_shift, cap, tracked, track_sha = source
    # Restrict the source to a car-free strip and compensate a measured part
    # of the donor's native camera travel before applying the master's yaw.
    timeline, retimed, nearest = donor_frames_on_timeline(frames, motion_interpolation)
    offset_times = timeline if motion_interpolation else np.rint(timeline)
    offsets_on_timeline = np.interp(offset_times, np.arange(len(frames)), offsets[:, 0])
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    crests = cap - 4.
    crest_agreement = [0] * N
    if refined:
        trace = [visible_barrier(rgb[i], vehicle[i], cap[i]) for i in range(N)]
        traces, crest_agreement = zip(*trace, strict=True)
        smooth = cv2.GaussianBlur(np.stack(traces), (1, 0), 0, sigmaY=1.6)
        # Before the full barrier appears, the source line still traces the
        # cliff and road. Retain most of that manually verified opening edge.
        weight = base.ease((np.arange(N, dtype=np.float32) - 24) / 30)[:, None]
        crests += weight * (smooth - crests)
    bottom, temporal_notes, guides, mattes = [], [], [], []
    for i, (time, pixels, offset) in enumerate(zip(timeline, retimed, offsets_on_timeline, strict=True)):
        crest = crests[i][None]
        alpha = base.ease((crest - yy) / 5.)
        alpha[vehicle[i]] = 0
        height = np.clip(yy / crest, 0., 1.)
        x = (xx - W / 2 - master_shift[i]) / 2.25 + 191.5 + np.clip(offset, -38., 38.)
        y = (depth - 2.) * np.power(height, 1.25)
        pixel = cv2.remap(pixels, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        guide = np.rint(rgb[i].astype(np.float32) + alpha[..., None] * (pixel.astype(np.float32) - rgb[i])).astype(np.uint8)
        if np.any(guide[alpha == 0] != rgb[i][alpha == 0]):
            raise AssertionError("Candidate drifted into the protected road or vehicle")
        if not (x.min() > 0 and x.max() < 383):
            raise AssertionError("Projected content exceeded the verified plate")
        matte = np.minimum(alpha * 2.25, 1.).astype(np.float32)
        temporal_notes.append({"master_frame": i, "donor_time_on_original_frame_grid": round(float(time)+start, 3),
                               "measured_horizontal_donor_px": round(float(offset), 3),
                               "applied_donor_shift_px": round(float(np.clip(offset, -38., 38.)), 3),
                               "master_shift_px": round(float(master_shift[i]), 3),
                               "edited_pixels": int(np.any(guide != rgb[i], axis=-1).sum())})
        guides.append(guide)
        mattes.append(matte)
        bottom.append(np.broadcast_to(yy >= crest, (H, W)))
    guide, matte = np.array(guides), np.array(mattes)
    out.mkdir(parents=True, exist_ok=True)
    fields = out / "controls.npz"
    np.savez_compressed(fields, guide=guide, matte=matte, guard_vehicle=vehicle,
                        guard_road_barrier=np.array(bottom), guard_outside=matte == 0)
    comparison(out / "guide-comparison.jpg", rgb, guide, label)
    report = {"source_sha256": body.MASTER_SHA256, "sized_source_sha256": base.SIZED_SHA,
              "controls_sha256": body.digest(fields), "structure_sha256": track_sha,
              "stage": "RGB control before H3 VAE and Hypit", "donor": donor, "frames": N,
              "refined_barrier_from_matched_source_gradient": refined,
              "source_columns_with_barrier_evidence": list(crest_agreement),
              "mean_barrier_crest_extension_px": float((crests - cap + 4).mean()),
              "distinct_archive_frames_sampled": len(frames),
              "donor_motion_interpolation": motion_interpolation,
              "donor_retime_continuity": {"nearest_frame_control": donor_continuity(nearest),
                                         "selected_retime": donor_continuity(retimed)},
              "donor_steps_with_valid_motion_consensus": sum(n >= 5 for n in points),
              "master_steps_with_valid_motion_consensus": sum(n >= 5 for n in tracked),
              "vertical_donor_shift_px_diagnostic": [float(offsets[:, 1].min()), float(offsets[:, 1].max())],
              "changed_outside_edit_pixels": 0, "guide_rows": temporal_notes}
    (out / "control.json").write_text(json.dumps(report, indent=2) + "\n")
    print(key, {k: report[k] for k in ("frames", "distinct_archive_frames_sampled",
                                        "donor_steps_with_valid_motion_consensus", "changed_outside_edit_pixels")})


def comparison(path, source, guide, label):
    canvas = Image.new("RGB", (1020, 1220), "#172631")
    font = ImageFont.truetype(base.FONT, 23)
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 15), f"{label} · 原 H3 多帧供体 · 编解码前引导", fill="#ffffff", font=font)
    for row, frame in enumerate((8, 36, 72, 104, 134)):
        for col, (clip, title) in enumerate(((source, "原 H3 母版"), (guide, "配准引导"))):
            x, y = 20 + 500 * col, 61 + 225 * row
            draw.text((x, y), f"{frame / 24:.2f} 秒 · {title}", fill="#eef4f7", font=font)
            img = Image.fromarray(clip[frame])
            img.thumbnail((474, 190), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, y + 32))
    canvas.save(path, quality=91, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scene", nargs="+", default=tuple(DONORS), choices=tuple(DONORS))
    parser.add_argument("--refine-barrier", action="store_true")
    parser.add_argument("--interpolate-donor-motion", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    body = base.adapter()
    controls = master_controls(body)
    for name in args.scene:
        prepare(args.out / name, name, body, controls, args.refine_barrier, args.interpolate_donor_motion)
