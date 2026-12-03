"""Prepare two low-cost cabin identity probes from the existing H3 archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare import ARCHIVE, HERE, PRIOR, ROOT, RUNTIME, SIZED_MOTHER, decode, digest, evidence_inputs, write_guide


CHECK_FRAMES = (12, 48, 84, 120)
# Eye centers read independently on the same-time review frames, working grid 576×384.
A_EYES = np.float32([[(159, 92), (193, 91)], [(160, 92), (196, 91)],
                     [(159, 92), (194, 92)], [(161, 93), (196, 91)]])
B_EYES = np.float32([[(168, 105), (202, 106)], [(169, 105), (204, 105)],
                     [(169, 105), (208, 105)], [(169, 103), (206, 102)]])
C_EYES = np.float32([[(377, 96), (410, 98)], [(374, 97), (407, 97)],
                     [(387, 98), (421, 100)], [(377, 96), (410, 98)]])
FONTPATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
ANCHORS = np.array(CHECK_FRAMES)
A_NATIVE = ROOT / ".runtime/replacement-cabin-v2/native"
B_NATIVE = RUNTIME / "h3-hypit/native"


def track_eyes(frames, anchors):
    """Estimate small motion around known eye locations, with a hard error bound."""
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    deltas = []
    for i, frame in enumerate(gray):
        before = max(0, int(ANCHORS.searchsorted(i, side="right") - 1))
        after = min(before + 1, len(ANCHORS) - 1)
        span = max(int(ANCHORS[after] - ANCHORS[before]), 1)
        part = np.clip((i - ANCHORS[before]) / span, 0., 1.)
        predicted = (1. - part) * anchors[before] + part * anchors[after]
        nearest = before if part < .5 else after
        source = gray[ANCHORS[nearest]]
        points = anchors[nearest].reshape(-1, 1, 2)
        found, status, _ = cv2.calcOpticalFlowPyrLK(source, frame, points, None,
                                                   winSize=(13, 13), maxLevel=1)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(frame, source, found, None,
                                                   winSize=(13, 13), maxLevel=1)
        positions = found[:, 0]
        accurate = ((status[:, 0] == 1) & (reverse[:, 0] == 1)
                    & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.2)
                    & (np.linalg.norm(positions - predicted, axis=1) < 5.))
        deltas.append(np.where(accurate[:, None], positions, predicted))
    tracked = np.stack(deltas).reshape(-1, 4)
    return cv2.GaussianBlur(tracked, (1, 0), 0., sigmaY=1.35).reshape(-1, 2, 2)


def eye_pose(eyes):
    center = eyes.mean(axis=0)
    across = eyes[1] - eyes[0]
    down = across[::-1] * [-1., 1.]
    return np.column_stack((across, down, center)).astype(np.float32)


def map_face(donor, target_eyes, donor_eyes, base, support):
    donor_pose = eye_pose(donor_eyes)
    target_pose = eye_pose(target_eyes)
    forward = np.vstack((target_pose, [0, 0, 1])) @ np.linalg.inv(np.vstack((donor_pose, [0, 0, 1])))

    # Restrict this face-only trial to the donor's observable forehead,
    # cheeks, jaw and chin. Hair above the source mirror is unavailable.
    unit_poly = np.float32([(-.90, -.48), (-.67, -.62), (0., -.58), (.67, -.68), (.91, -.39),
                            (1.04, .13), (1.06, .62), (.91, 1.14), (.59, 1.65),
                            (.22, 1.86), (-.23, 1.87), (-.61, 1.61), (-.90, 1.13),
                            (-1.00, .67), (-1.03, .07)])
    contour = np.rint(unit_poly @ target_pose[:, :2].T + target_pose[:, 2]).astype(np.int32)
    mask = np.zeros(base.shape[:2], np.uint8)
    cv2.fillPoly(mask, [contour], 1)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.1) * support
    # The source mirror shadows the donor's forehead. In this feasibility
    # arm we keep the recipient's hair and gradually introduce the visible
    # donor texture from the brow down.
    xx, yy = np.meshgrid(np.arange(base.shape[1], dtype=np.float32),
                         np.arange(base.shape[0], dtype=np.float32))
    direction = target_pose[:, 1]
    relative_height = ((xx - target_pose[0, 2]) * direction[0]
                       + (yy - target_pose[1, 2]) * direction[1]) / (direction @ direction)
    alpha *= np.clip((relative_height + .37) / .44, 0., 1.)
    alpha[alpha < .012] = 0
    face = cv2.warpAffine(donor, forward[:2].astype(np.float32), (base.shape[1], base.shape[0]),
                          flags=cv2.INTER_CUBIC)
    # Match the broad face exposure, retaining donor texture and preserving
    # the B shot's light level. Keep shading corrections within eight codes.
    eye_y = int(round(float(target_pose[1, 2])))
    eye_x = int(round(float(target_pose[0, 2])))
    cheek = np.s_[eye_y + 10:eye_y + 17, eye_x - 21:eye_x + 20]
    tone_shift = np.clip(np.median(base[cheek].astype(np.float32) - face[cheek], axis=(0, 1)), -8., 8.)
    picture = np.clip(np.rint(base + alpha[..., None] *
                             (face.astype(np.float32) + tone_shift - base)), 0, 255).astype(np.uint8)
    return picture, alpha


def sheet(path, title, columns, crop):
    font = ImageFont.truetype(FONTPATH, 22)
    small = ImageFont.truetype(FONTPATH, 16)
    image = Image.new("RGB", (315 * len(columns) + 12, 870), "#172b3b")
    draw = ImageDraw.Draw(image)
    draw.text((10, 8), title, font=font, fill="white")
    for c, (caption, frames) in enumerate(columns.items()):
        x = 9 + c * 315
        draw.text((x, 48), caption, font=small, fill="#dbecf8")
        for row, i in enumerate(CHECK_FRAMES):
            y = 76 + row * 197
            patch = Image.fromarray(frames[i]).crop(crop[c] if isinstance(crop, list) else crop)
            patch.thumbnail((300, 186), Image.Resampling.LANCZOS)
            patch = patch.resize((round(patch.width * 186 / patch.height), 186), Image.Resampling.BICUBIC)
            image.paste(patch, (x, y))
            if c == 0:
                draw.text((x + 4, y + 5), f"{i / 24:.2f} 秒", font=small, fill="white", stroke_width=2,
                          stroke_fill="#172b3b")
    image.save(path, quality=93, subsampling=0)


def face_probe(work, evidence, receipts, clean, a_picture, b_picture):
    donor = decode(ARCHIVE / "25202-occupied/video.mp4", resize=True)
    with np.load(RUNTIME / "controls.npz", allow_pickle=False) as fields:
        b_reference = fields["guide"]
        b_matte = fields["matte"]
        guards = {k: fields[k] for k in fields.files if k.startswith("guard_")}
    c_eyes = track_eyes(donor, C_EYES)
    b_eyes = track_eyes(b_reference, B_EYES)
    face_frames, face_alpha = [], []
    for i, (donor_face, now, alpha) in enumerate(zip(donor, b_reference, b_matte, strict=True)):
        result, change = map_face(donor_face, b_eyes[i], c_eyes[i], now, alpha)
        face_frames.append(result)
        face_alpha.append(change)
    face_frames, face_alpha = np.stack(face_frames), np.stack(face_alpha)
    changed_pixels = np.any(face_frames != b_reference, axis=3)
    support = face_alpha > .8
    ma = np.mean(cv2.absdiff(face_frames.reshape(-1, 576, 3), b_reference.reshape(-1, 576, 3))
                 .reshape(face_frames.shape), axis=-1)
    coverage = np.count_nonzero(support, axis=(1, 2))
    protected = {k: int(np.count_nonzero(np.any(face_frames != clean, axis=3) & value)) for k, value in guards.items()}
    if (any(protected.values()) or np.any(changed_pixels & (face_alpha == 0)) or np.min(coverage) < 2_000):
        raise ValueError("Face probe lost its face or exceeded the frozen seat geometry")
    lane = work / "face-probe"
    lane.mkdir(exist_ok=True)
    control = lane / "controls.npz"
    np.savez_compressed(control, guide=face_frames, matte=b_matte, **guards)
    facts = {
        "stage": "CPU geometric face-only guide; not a full identity or new H3 result",
        "source_sha256": receipts["25201-empty"]["video_sha256"], "sized_source_sha256": digest(SIZED_MOTHER),
        "controls_sha256": digest(control), "donor_face_original_H3_receipt": receipts["25202-occupied"],
        "source_window_protected_pixel_changes": protected, "strong_face_area_range": [int(min(coverage)), int(max(coverage))],
        "frame_median_face_RGB_mae_to_B": float(np.median([np.mean(d[m]) for d, m in zip(ma, support, strict=True)])),
        "face_only_edit": True, "new_H3_reference_calls": 0, "new_full_video_samples": 0,
        "donor_is_source_clip_driver": True, "selected_frames": list(CHECK_FRAMES),
        "limit": "the donor driver's hair and visor intersect; local transfer tests visible face only",
    }
    (lane / "control.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
    (evidence / "face-probe.json").write_text((lane / "control.json").read_text())
    write_guide(lane / "face-check.mp4", face_frames)
    sheet(evidence / "face-probe.jpg", "同一座椅换面部 · 复用一条归档 H3 的另一角色",
          {"副驾 A · 原 H3/Hypit 实片": a_picture, "副驾 B · 原 H3/Hypit 实片": b_picture,
           "角色 C · 原 H3 供体面部": donor, "角色 C · 编解码前引导": face_frames},
          [(68, 39, 315, 236), (68, 39, 315, 236), (298, 26, 547, 222), (68, 39, 315, 236)])
    return facts


def blend_probe(work, evidence, a_picture, b_picture):
    sys.path.insert(0, str(HERE.parent / "replacement-wheel"))
    from run import latent, save_latent

    a_receipt = json.loads((A_NATIVE / "cabin-passenger-v2/isolated/decode.json").read_text())
    b_receipt = json.loads((B_NATIVE / "passenger-b/isolated/decode.json").read_text())
    a_actual = A_NATIVE / "cabin-passenger-v2/isolated.latent"
    b_actual = B_NATIVE / "passenger-b/isolated.latent"
    ab_master = A_NATIVE / "original/code.latent"
    if (digest(a_actual) != a_receipt["input_sha256"] or digest(b_actual) != b_receipt["input_sha256"]
            or digest(ab_master) != digest(B_NATIVE / "original/code.latent")):
        raise ValueError("Latent probe must use the real A/B decoders and shared reference")
    base, a, b = (latent(path) for path in (ab_master, a_actual, b_actual))
    a_pixel = np.any(a != base, axis=1)
    b_pixel = np.any(b != base, axis=1)
    union = a_pixel | b_pixel
    c = base.copy()
    np.copyto(c, (a + b) * np.float32(.5), where=union[:, None])
    if np.any(c[~np.broadcast_to(union[:, None], base.shape)] != base[~np.broadcast_to(union[:, None], base.shape)]):
        raise AssertionError("A/B interpolation escaped union latent support")
    lane = work / "blend-probe"
    lane.mkdir(exist_ok=True)
    code = lane / "midpoint.latent"
    save_latent(code, c)
    distances = np.round(np.linalg.norm(A_EYES - B_EYES, axis=2), 2)
    crossfade = np.rint((a_picture.astype(np.float32) + b_picture) * .5).astype(np.uint8)
    aligned_demo = {}
    for row, frame in enumerate(CHECK_FRAMES):
        # Image-space positive alignment control: remove eye displacement
        # before the same 50/50 average. The latent payload is unaffected.
        shared_eyes = np.vstack((eye_pose((A_EYES[row] + B_EYES[row]) / 2.), [0, 0, 1]))
        pictures = []
        for clip, eyes in ((a_picture, A_EYES[row]), (b_picture, B_EYES[row])):
            transform = shared_eyes @ np.linalg.inv(np.vstack((eye_pose(eyes), [0, 0, 1])))
            warped = cv2.warpAffine(clip[frame], transform[:2].astype(np.float32),
                                    (clip.shape[2], clip.shape[1]), flags=cv2.INTER_CUBIC)
            pictures.append(warped)
        aligned_demo[frame] = cv2.addWeighted(pictures[0], .5, pictures[1], .5, 0)
    x, y, w, h = 134, 44, 120, 139
    sheet(evidence / "blend-probe.jpg", "A/B 位置差异与像素混合基线 · 潜变量中点尚未解码",
          {"副驾 A · 实际交付": a_picture, "图像中点 · 可见重影": crossfade,
           "眼位先对齐 · 图像中点": aligned_demo,
           "副驾 B · 实际交付": b_picture}, (x, y, x + w, y + h))
    facts = {"stage": "registered latent payload and decoded-image crossfade diagnosis; no new VAE decode",
             "a_actual_isolated_decode_input_sha256": digest(a_actual), "b_actual_isolated_decode_input_sha256": digest(b_actual),
             "shared_base_latent_sha256": digest(ab_master), "midpoint_latent_sha256": digest(code),
             "latent_shape": list(base.shape), "changed_positions_within_union": int(union.sum()),
             "support_iou": float(np.count_nonzero(a_pixel & b_pixel) / union.sum()),
             "frame_eyes_displacement_px": dict(zip(map(str, CHECK_FRAMES), distances.tolist(), strict=True)),
             "eye_distance_px_mean": float(distances.mean()),
             "pose_aligned_pixel_control": "similarity alignment to average eye centers, then pixel average at four frames",
             "new_reference_calls": 0, "new_videos": 0}
    (evidence / "blend-probe.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
    return facts


def main(work, evidence):
    cv2.setNumThreads(2)
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    receipts, _ = evidence_inputs()
    clean = decode(SIZED_MOTHER, resize=False)
    a_picture = decode(PRIOR / "cabin-variant.mp4", resize=False)
    b_clip = HERE / "evidence/passenger-b.mp4"
    b_delivery = json.loads((HERE / "evidence/actual-delivery.json").read_text())
    if b_delivery["hypit"]["variant"]["file_sha256"] != digest(b_clip):
        raise ValueError("B picture must match the registered Hypit delivery")
    b_picture = decode(b_clip, resize=False)
    faces = face_probe(work, evidence, receipts, clean, a_picture, b_picture)
    blend = blend_probe(work, evidence, a_picture, b_picture)
    print(json.dumps({"face_probe": faces, "blend_probe": blend}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "identity")
    cli.add_argument("--evidence", type=Path, default=HERE / "evidence")
    args = cli.parse_args()
    main(args.work, args.evidence)
