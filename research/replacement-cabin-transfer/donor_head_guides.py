"""Register two archived H3 head silhouettes to one stable passenger seat."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from identity_probes import B_EYES, track_eyes
from prepare import ARCHIVE, FRAMES, HERE, HEIGHT, ROOT, RUNTIME, SIZED_MOTHER, WIDTH, decode, digest, evidence_inputs


STORY = ROOT / "h3-auto-ad-vector-edit/storyboard/story-base-60s.mp4"
CABIN = ARCHIVE.parent.parent / "cabin-passenger-pilot/results"
STORY_REGISTRY = ROOT / "h3-ad-template-extraction/cut-validation/manifest.json"
STORY_METHOD = ROOT / "h3-auto-ad-vector-edit/storyboard-evaluation.json"
REFERENCE_KEYS = ("25201-empty", "25201-occupied", "25202-empty", "25202-occupied")
SHOW = (12, 48, 84, 120)
DIRECT_KEYFRAMES = ((0, 0, 0), (24, 0, -1), (48, -4, -5), (72, -8, -3),
                    (96, -7, -3), (120, -7, -4), (143, -7, -2))
PROFILE_KEYFRAMES = ((0, 0, 0), (48, 0, 0), (96, -1, 0), (143, 0, 0))
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
HEAD_C = np.float32([
    (377, 65), (390, 53), (408, 53), (422, 60), (433, 74), (438, 92),
    (438, 113), (444, 116), (442, 131), (431, 138), (425, 150),
    (419, 159), (418, 169), (384, 170), (383, 151), (374, 141),
    (366, 127), (363, 115), (368, 107), (366, 91), (370, 77),
])
HEAD_D = np.float32([
    (117, 124), (116, 111), (129, 97), (150, 84), (172, 81),
    (198, 88), (211, 100), (221, 118), (224, 134), (233, 145),
    (234, 153), (225, 160), (226, 169), (221, 181), (215, 191),
    (198, 199), (196, 213), (148, 200), (137, 189), (133, 167),
    (125, 153), (120, 139),
])
B_OLD_HEAD = np.float32([
    (-37, -5), (-42, -27), (-33, -43), (-17, -49), (0, -55),
    (15, -51), (27, -42), (38, -34), (40, -18), (43, -4),
    (42, 18), (33, 29), (25, 39), (22, 50), (16, 57),
    (-17, 57), (-23, 51), (-24, 39), (-31, 33), (-36, 20),
])


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def inventory():
    conditioned, conditioned_receipt = evidence_inputs()
    raw = CABIN / "remote-summary.json"
    runs = read(raw)
    if not runs["same_service_pids"]:
        raise ValueError("Original H3 cabin archive is missing its unchanged-service record.")
    direct = {f"{item['seed']}-{item['arm']}": item for item in runs["runs"]}
    records = []
    for folder, summaries, receipt in ((ARCHIVE, conditioned, conditioned_receipt), (CABIN, direct, raw)):
        for tag in REFERENCE_KEYS:
            item = summaries[tag]
            source = folder / tag / "video.mp4"
            source_hash = digest(source)
            if (item.get("video_sha256", item.get("sha256")) != source_hash
                    or item["checkpoint"] != "minimax_h3_fl2va_int8_convrot.safetensors"):
                raise ValueError(f"Unexpected cabin archive lineage: {source}")
            records.append({"path": str(source.relative_to(ROOT)), "file_sha256": source_hash,
                            "receipt_path": str(receipt.relative_to(ROOT)), "receipt_sha256": digest(receipt),
                            "job_id": item.get("request_id", item.get("prompt_id")),
                            "source_cabin": f"{folder.parent.name}/{tag}",
                            "reuse": "internal synthetic H3 research input; external use clearance unrecorded"})
    theatrical = next(item for item in read(STORY_REGISTRY)["cases"] if item["id"] == "M04")
    if theatrical["sha256"] != digest(STORY) or theatrical["frames"] != 1440 or theatrical["fps"] != "24/1":
        raise ValueError("The registered original H3 storyboard or clock changed.")
    records.append({"path": str(STORY.relative_to(ROOT)), "file_sha256": theatrical["sha256"],
                    "registry_path": str(STORY_REGISTRY.relative_to(ROOT)), "registry_sha256": digest(STORY_REGISTRY),
                    "story_lineage_report": str(STORY_METHOD.relative_to(ROOT)), "story_lineage_sha256": digest(STORY_METHOD),
                    "whole_video_graph_receipt_available": False,
                    "reuse": "internal synthetic H3 research input; external use clearance unrecorded"})
    return conditioned["25201-empty"], records


def story_window():
    result = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(STORY), "-an", "-vf",
        "trim=start_frame=480:end_frame=624,scale=576:384:flags=lanczos", "-fps_mode", "passthrough",
        "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(result, np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def shifts(frames, box, anchors, radius):
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames])
    x0, y0, x1, y1 = box
    keyframes = np.array(anchors, dtype=int)
    detected, scores = [], []
    for i, frame in enumerate(gray):
        nearest, shift_x, shift_y = keyframes[np.argmin(abs(keyframes[:, 0] - i))]
        model = gray[nearest, y0+shift_y:y1+shift_y, x0+shift_x:x1+shift_x]
        area = frame[y0+shift_y-radius:y1+shift_y+radius, x0+shift_x-radius:x1+shift_x+radius]
        _, quality, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, model, cv2.TM_CCOEFF_NORMED))
        scores.append(float(quality))
        detected.append((x+shift_x-radius, y+shift_y-radius))
    moves = np.asarray(detected, np.float32)
    good = np.asarray(scores) > .55
    if np.count_nonzero(good) < .9 * FRAMES:
        raise ValueError("The source head needs an additional registered view or anchor.")
    for axis in range(2):
        moves[:, axis] = np.interp(np.arange(FRAMES), np.flatnonzero(good), moves[good, axis])
    return cv2.GaussianBlur(moves, (1, 0), 0., sigmaY=1.25), scores


def approved_head_support(contour, shift, profile):
    matte = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(matte, [np.rint(contour + shift).astype(np.int32)], 1)
    y = np.arange(HEIGHT, dtype=np.float32)[:, None]
    start, width = (201, 12) if profile else (158, 12)
    return cv2.GaussianBlur(matte.astype(np.float32), (0, 0), 1.1) * np.clip((start + width + shift[1] - y)/width, 0., 1.)


def local_person_masks(binary, frames, cache):
    source = frames.tobytes()
    expected = {"source_RGB_sha256": sha256(source).hexdigest(), "binary_sha256": digest(binary)}
    manifest = cache.with_suffix(".json")
    if manifest.is_file() and cache.is_file() and read(manifest) == expected | {"mask_sha256": digest(cache)}:
        raw = cache.read_bytes()
    else:
        raw = subprocess.run([str(binary.resolve())], input=source, capture_output=True, check=True, timeout=120).stdout
        cache.write_bytes(raw)
        write(manifest, expected | {"mask_sha256": sha256(raw).hexdigest()})
    data = np.frombuffer(raw, np.uint8)
    if data.size != FRAMES * 384 * 512:
        raise ValueError("The local foreground segmenter did not return one full mask per frame.")
    return data.reshape(FRAMES, 384, 512)


def stabilize_profile_mask(semantic, movements, outline):
    x, y, width, height = cv2.boundingRect(np.rint(outline).astype(np.int32))
    left, top, right, bottom = x-13, y-13, x+width+13, y+height+13
    size = (right-left, bottom-top)
    local_masks, aligned = [], []
    for mask, (dx, dy) in zip(semantic, movements, strict=True):
        local = cv2.resize(mask, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)[top:bottom, left:right]
        local_masks.append(local)
        aligned.append(cv2.warpAffine(local, np.float32([[1, 0, -dx], [0, 1, -dy]]), size))
    # One person-segmentation frame can lose the hair inside a dark cabin.
    # Use a common visible silhouette only where most registered source
    # frames agree, and limit the result by the independent head contour.
    consensus = np.quantile(aligned, .40, axis=0).astype(np.float32)
    stabilized = []
    for local, (dx, dy) in zip(local_masks, movements, strict=True):
        prior = cv2.warpAffine(consensus, np.float32([[1, 0, dx], [0, 1, dy]]), size)
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[top:bottom, left:right] = np.rint(np.maximum(local, prior)).astype(np.uint8)
        stabilized.append(mask)
    return stabilized


def render(base, retained, torso, motion, donor, semantic, contour, box, anchor, factors, guards, profile):
    moves, correlation = shifts(donor, box, PROFILE_KEYFRAMES if profile else DIRECT_KEYFRAMES, 7)
    silhouettes = stabilize_profile_mask(semantic, moves, contour) if profile else [
        cv2.resize(mask, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) for mask in semantic
    ]
    out = base.copy()
    all_alpha = np.empty(torso.shape, np.float32)
    failures = []
    max_source_trim_fraction = 0.
    area, head_area, protected, skin_shifts = [], [], [], []
    locked = np.logical_or.reduce(tuple(guards.values()))
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    scale_x, scale_y = factors
    for i, (original, old, person, current, receiving, segment) in enumerate(zip(base, retained, torso, donor, motion, silhouettes, strict=True)):
        target_eye = receiving.mean(axis=0)
        head_x, head_y = target_eye
        # Eliminate the old hair/face cleanly. Below the jaw only the narrow
        # collar passage is blended so the posed jacket shoulders stay put.
        body = person.copy()
        shape = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.fillPoly(shape, [np.rint(B_OLD_HEAD + target_eye).astype(np.int32)], 1)
        old_head = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 1.2)
        old_head *= np.clip((head_y+59-y) / 9, 0., 1.)
        body[locked[i]] = 0
        body *= 1. - old_head
        hard = cv2.erode(segment, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        reliable_silhouette = np.clip((hard.astype(np.float32)-120.) / 106., 0., 1.)
        source_mask = reliable_silhouette * approved_head_support(contour, moves[i], profile)
        centre = np.asarray(anchor, dtype=np.float32) + moves[i]
        # The reference head motion survives at 25% amplitude, in addition
        # to the original seat track. No unrelated steering-hand motion is carried over.
        goal = target_eye + ([1, 52] if profile else [0, 51]) + .25*moves[i]
        warp = np.float32([[scale_x, 0, goal[0]-scale_x*centre[0]],
                           [0, scale_y, goal[1]-scale_y*centre[1]]])
        head = cv2.warpAffine(source_mask, warp, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        untrimmed = np.count_nonzero(head > .8)
        forbidden_fraction = np.count_nonzero((head > .8) & locked[i]) / max(untrimmed, 1)
        max_source_trim_fraction = max(forbidden_fraction, max_source_trim_fraction)
        head[locked[i] | (head < .008)] = 0
        picture = cv2.warpAffine(current, warp, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC).astype(np.float32)
        # White balance an interior cheek region, excluding hair/background.
        # Apply the movement gradually in the near edge of transferred skin.
        levels = (head > .92) & (y > head_y+4) & (y < head_y+31)
        if profile:
            levels &= x > head_x+9
        else:
            levels &= abs(x-head_x) < 23
        reference = (person > .95) & (y > head_y+4) & (y < head_y+31) & (abs(x-head_x) < 23)
        if min(np.count_nonzero(levels), np.count_nonzero(reference)) < 120:
            failures.append(i)
            tone = np.zeros(3)
        else:
            tone = .7*np.clip(np.median(old[reference], axis=0)-np.median(picture[levels], axis=0), -23., 23.)
        skin_shifts.append(np.rint(tone).astype(int).tolist())
        colour = np.clip(old.astype(np.float32), 0, 255)
        # The source B guide already has one compositing pass, so preserve
        # its RGB exactly where the old head's removal mask is fully zero.
        body_colour = original + (colour-original) * (1. - old_head[..., None])
        base_colours = body_colour + head[..., None]*(np.clip(picture + tone, 0, 255) - body_colour)
        combined = np.maximum(body, head)
        untouched = (combined <= .008) | locked[i]
        out[i] = np.rint(np.clip(base_colours, 0, 255)).astype(np.uint8)
        out[i][untouched] = original[untouched]
        combined[untouched] = 0
        all_alpha[i] = combined
        area.append(int(np.count_nonzero(combined > .6)))
        head_area.append(int(np.count_nonzero(head > .8)))
        protected.append(int(np.count_nonzero(np.any(out[i][locked[i]] != original[locked[i]], axis=-1))))
    retained_guards = dict(guards, guard_outside=all_alpha == 0)
    if max(protected):
        raise ValueError("The preliminary guide wrote through a protected part of the mother.")
    return out, all_alpha, retained_guards, {
        "registered_body_pixels_gt_0_6_range": [min(area), max(area)],
        "head_pixels_gt_0_8_range": [min(head_area), max(head_area)],
        "head_guard_clipped_fraction_max": max_source_trim_fraction,
        "technical_mask_gate": bool(not failures and min(area) >= 18_000 and min(head_area) >= 3_800
                                    and max_source_trim_fraction <= .20),
        "colour_match_pixel_gate_failure_frames": failures,
        "registered_temporal_mask_consensus": profile,
        "source_head_patch_correlation_min": min(correlation),
        "tracked_donor_head_displacement_px": moves.round(2).tolist(), "cheek_RGB_shifts": skin_shifts,
        "protected_pixels_changed": {name: int(np.count_nonzero(np.any(out != base, axis=-1) & mask))
                                     for name, mask in retained_guards.items()},
    }


def presentation(path, columns):
    label = ImageFont.truetype(FONT, 17)
    title = ImageFont.truetype(FONT, 24)
    canvas = Image.new("RGB", (12+len(columns)*262, 62+len(SHOW)*184), "#192e3c")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 6), "同一空座母版的完整头颈对照 · 新两列均为编解码前引导", font=title, fill="white")
    for col, (caption, images, region) in enumerate(columns):
        x = 9 + col*262
        draw.text((x, 41), caption, font=label, fill="#def2fa")
        for row, f in enumerate(SHOW):
            patch = Image.fromarray(images[f]).crop(region)
            patch.thumbnail((252, 170), Image.Resampling.LANCZOS)
            y = 70+row*184
            canvas.paste(patch, (x, y))
            if col == 0:
                draw.text((x+5,y+3), f"{f/24:.2f} 秒", font=label, fill="white", stroke_width=2, stroke_fill="#192e3c")
    canvas.save(path, quality=93, subsampling=0)


def same_audio_preview(output, master, picture):
    command = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", "-", "-i", str(master), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(output)],
        input=picture.tobytes(), capture_output=True)
    if command.returncode:
        raise RuntimeError(command.stderr.decode())
    source_pcm, preview_pcm = [subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                               "-c:a", "pcm_s16le", "-f", "s16le", "-"]) for path in (master, output)]
    if not source_pcm or source_pcm != preview_pcm:
        raise ValueError("The local head-control preview shifted or replaced source audio.")


def main(work, evidence, mask_runner):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(5801)
    master, archive = inventory()
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    source = decode(SIZED_MOTHER, resize=False)
    with np.load(RUNTIME / "controls.npz", allow_pickle=False) as data:
        body = data["guide"]
        matte = data["matte"]
        guards = {name: data[name].astype(bool) for name in ("guard_driver", "guard_dashboard", "guard_glass_trim")}
    if digest(RUNTIME / "controls.npz") != read(RUNTIME / "control.json")["controls_sha256"]:
        raise ValueError("The registered B torso guide was modified.")
    eyes = track_eyes(body, B_EYES)
    c_source = CABIN / "25202-occupied/video.mp4"
    c = decode(c_source, resize=True)
    d = story_window()
    specs = (("head-c-frontal", c, c_source, 0, HEAD_C, (380, 89, 425, 124), (402, 162), (.96, .98), False),
             ("head-d-profile", d, STORY, 480, HEAD_D, (148, 135, 209, 181), (170, 193), (.81, .89), True))
    outputs, results = {}, []
    for tag, frames, path, offset, polygon, box, anchor, scale, profile in specs:
        folder = work / tag
        folder.mkdir(exist_ok=True)
        semantic = local_person_masks(mask_runner, frames, folder / "person-masks.raw")
        picture, alpha, hard_guards, metrics = render(source, body, matte, eyes, frames, semantic, polygon, box, anchor, scale,
                                                     guards, profile)
        controls = folder / "controls.npz"
        np.savez_compressed(controls, guide=picture, matte=alpha, **hard_guards)
        preview = folder / "control-preview.mp4"
        same_audio_preview(preview, SIZED_MOTHER, picture)
        record = {"id": tag, "source_sha256": master["video_sha256"], "sized_source_sha256": digest(SIZED_MOTHER),
                  "controls_sha256": digest(controls), "preview_sha256": digest(preview), "frames": FRAMES,
                  "source": next(item for item in archive if item["path"] == str(path.relative_to(ROOT))),
                  "donor_first_and_last_frame": [offset, offset+FRAMES-1], "preview_pcm_identical": True,
                  "pose_scope": "right-facing side profile" if profile else "near-frontal seated head",
                  "hair_ears_face_and_neck": True, "target_torso": "same B passenger posture, shoulders and costume",
                  "local_person_mask_executable_sha256": digest(mask_runner),
                  "new_H3_jobs": 0, "new_Hypit_builds": 0, "new_delivery_clips": 0} | metrics
        write(folder / "control.json", record)
        results.append(record)
        outputs[tag] = picture
    full = (59, 37, 301, 204)
    presentation(evidence / "head-retarget.jpg", [
        ("原 H3 空座母版", source, full), ("副驾 B · 原引导", body, full),
        ("原 H3 供体 C · 近正面", c, (322, 30, 508, 213)),
        ("头颈 C · 配准引导", outputs["head-c-frontal"], full),
        ("原 H3 供体 D · 侧脸", d, (80, 64, 270, 236)),
        ("头颈 D · 配准引导", outputs["head-d-profile"], full),
    ])
    write(evidence / "head-retarget.json", {"stage": "internal CPU controls, no VAE or Hypit delivery",
        "original_H3_clip_count_verified": len(archive), "verified_source_registry": archive,
        "motions": results, "visual_approval_recorded": False, "new_H3_jobs": 0, "new_Hypit_builds": 0})
    print(json.dumps([{key: row[key] for key in ("id", "registered_body_pixels_gt_0_6_range", "head_pixels_gt_0_8_range",
                     "head_guard_clipped_fraction_max", "source_head_patch_correlation_min", "protected_pixels_changed")}
                     for row in results], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=RUNTIME / "head-retarget")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--mask-runner", type=Path, required=True)
    args = parser.parse_args()
    main(args.work, args.evidence, args.mask_runner)
