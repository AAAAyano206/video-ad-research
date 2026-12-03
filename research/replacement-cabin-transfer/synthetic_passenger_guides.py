"""Place a fictional portrait on a verified H3 passenger track without touching the cabin."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from donor_head_guides import B_OLD_HEAD, FONT, same_audio_preview
from identity_probes import B_EYES, CHECK_FRAMES, track_eyes
from prepare import FRAMES, HEIGHT, ROOT, RUNTIME, SIZED_MOTHER, SIZED_SHA256, WIDTH, decode, digest, evidence_inputs


WORK = ROOT / ".runtime/remaining-delivery/person-synthetic"


@dataclass(frozen=True)
class Plate:
    sha256: str
    eye_midpoint: tuple[int, int]
    scale: float
    exposure: float


PLATES = {
    "passenger-e": Plate("8ffca5e55460ba32877cc82b7c7192a89b9af7e79dcb5db75da017657c3ecba7", (320, 260), .206, .85),
    "passenger-f": Plate("831784b219809f35f0f2434d04f93c6c03ee3ddeeeb19ad3e84ac556cfac9d69", (322, 253), .216, .91),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def green_key(panel: np.ndarray, screen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    red, green, blue = np.moveaxis(panel, -1, 0)
    excess = green - np.maximum(red, blue)
    screen_excess = screen[1] - max(screen[0], screen[2])
    if screen_excess < 35:
        raise ValueError("The portrait requires a reliably separated green-screen sample.")
    alpha = np.clip((.90 * screen_excess - excess) / (.90 * screen_excess - 8.), 0., 1.)
    alpha[alpha < .06] = 0.
    # Premultiply before interpolation so subpixel edges cannot carry the green screen.
    ink = panel - (1. - alpha[..., None])*screen
    ink = np.clip(ink, 0., 255.*alpha[..., None])
    ink[..., 1] = np.minimum(ink[..., 1], np.maximum(ink[..., 0], ink[..., 2]) + 4.*alpha)
    return ink.astype(np.float32), alpha.astype(np.float32)


def portrait(path: Path, plate: Plate) -> tuple[np.ndarray, np.ndarray, dict]:
    if digest(path) != plate.sha256:
        raise ValueError(f"The approved fictional reference plate changed: {path.name}")
    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32)
    height, width = image.shape[:2]
    # The protected shot only shows a mild frontal pose. Use one authentic
    # source view rather than dissolving two different visible sets of eyes.
    panel = image[:height//2, :width//2].copy()
    border = np.concatenate((panel[:60, :70].reshape(-1, 3), panel[:60, -70:].reshape(-1, 3)))
    screen = np.median(border, axis=0)
    ink, alpha = green_key(panel, screen)
    return ink, alpha, {
        "plate_resolution": [width, height], "used_cell": "upper-left", "nominal_view_yaw_degrees": 0,
        "available_reference_yaw_degrees": [0, 20, 40, 60], "screen_rgb": screen.astype(int).tolist(),
        "despill": "sampled screen subtraction and edge-safe premultiplied resampling",
    }


def warp_portrait(ink, alpha, plate, centre, roll, motion_scale):
    transform = cv2.getRotationMatrix2D(plate.eye_midpoint, -roll, plate.scale*motion_scale).astype(np.float32)
    transform[:, 2] += centre - np.asarray(plate.eye_midpoint, dtype=np.float32)
    sized_ink = cv2.warpAffine(ink, transform, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    sized_alpha = cv2.warpAffine(alpha, transform, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    return sized_ink, sized_alpha


def render(base, retained, matte, guards, ink, alpha, plate, eyes=None):
    if eyes is None:
        eyes = track_eyes(retained, B_EYES)
    centres = eyes.mean(axis=1)
    vectors = eyes[:, 1] - eyes[:, 0]
    roll = np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0]))
    span = np.linalg.norm(vectors, axis=1)
    motion_scale = 1. + np.clip(.38*(span / np.median(span) - 1.), -.045, .045)
    locked = np.logical_or.reduce(tuple(guards.values()))
    rows = np.arange(HEIGHT, dtype=np.float32)[:, None]
    head_counts, neck_trims, exposure_samples = [], [], []
    target_mattes = np.empty_like(matte)
    output = np.empty_like(base)
    expansion = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for frame, (centre, angle, scale) in enumerate(zip(centres, roll, motion_scale, strict=True)):
        mother = base[frame]
        posed = retained[frame].astype(np.float32)
        polygon = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.fillPoly(polygon, [np.rint(B_OLD_HEAD + centre).astype(np.int32)], 1)
        polygon = cv2.dilate(polygon, expansion)
        erase = cv2.GaussianBlur(polygon.astype(np.float32), (0, 0), 1.15)
        # Under the chin, preserve the original posed hood and shoulders.
        erase *= np.clip((centre[1]+63. - rows)/10., 0., 1.)
        body = mother + (posed-mother) * (1.-erase[..., None])
        premultiplied, weight = warp_portrait(ink, alpha, plate, centre, float(angle), float(scale))
        # The original B hoodie is the foreground occluder at the collar.
        neck_fade = np.clip((centre[1]+66. - rows)/11., 0., 1.)
        focus = (weight > .8) & (rows < centre[1]+50.)
        neck_trims.append(int(np.count_nonzero(focus & locked[frame])) / max(1, int(np.count_nonzero(focus))))
        weight *= neck_fade
        weight[locked[frame] | (weight < .022)] = 0
        premultiplied *= neck_fade[..., None]
        # A small exposure fluctuation from the real B cheek remains in the
        # synthetic reference, while keeping the new identity's skin tone.
        cx, cy = np.rint(centre).astype(int)
        exposure_samples.append(float(np.median(retained[frame, cy+8:cy+23, cx-21:cx+20])))
        temporal_exposure = float(np.clip((exposure_samples[-1]-125.) / 280., -.06, .055))
        exposure = (plate.exposure + temporal_exposure) * np.array([1.015, .98, .947], np.float32)
        foreground = np.clip(premultiplied * exposure, 0., 255.*weight[..., None])
        combined = np.maximum(matte[frame]*(1.-erase), weight)
        untouched = locked[frame] | (combined < .007)
        output[frame] = np.rint(body*(1.-weight[..., None]) + foreground).astype(np.uint8)
        output[frame][untouched] = mother[untouched]
        combined[untouched] = 0
        target_mattes[frame] = combined
        head_counts.append(int(np.count_nonzero((weight > .8) & (rows < centre[1]+54.))))
    all_guards = dict(guards, guard_outside=target_mattes == 0)
    distinct = np.any(output != base, axis=-1)
    protected_changed = {name: int(np.count_nonzero(distinct & field)) for name, field in all_guards.items()}
    if any(protected_changed.values()) or min(head_counts) < 3_800:
        raise ValueError(f"The synthetic candidate did not preserve the cabin or cover the entire timeline: {protected_changed}, {min(head_counts)}")
    return output, target_mattes, all_guards, {
        "protected_pixels_changed": protected_changed, "head_pixels_gt_0_8_range": [min(head_counts), max(head_counts)],
        "head_guard_clip_fraction_max": max(neck_trims),
        "head_track_nonzero_motion_frames": int(np.count_nonzero(np.linalg.norm(np.diff(centres, axis=0), axis=1) > .02)),
        "head_track_extent_px": np.ptp(centres, axis=0).round(3).tolist(),
        "maximum_per_frame_head_motion_px": float(np.linalg.norm(np.diff(centres, axis=0), axis=1).max()),
        "tracked_eye_midpoints_xy": centres.round(3).tolist(),
        "pose_method": "reference frontal appearance; actual archived optical eye-track translation, scale and roll on 144 frames",
        "view_changes_generated": False,
    }


def comparison(path: Path, base, retained, output, tag: str):
    main = ImageFont.truetype(FONT, 25)
    small = ImageFont.truetype(FONT, 17)
    image = Image.new("RGB", (1128, 826), "#192e3c")
    draw = ImageDraw.Draw(image)
    identifier = tag.removeprefix("passenger-").upper()
    draw.text((14, 7), f"副驾 {identifier} · 原空座、姿态载体与新身份引导", font=main, fill="white")
    for col, (label, sequence) in enumerate(zip(("原 H3 空座", "原 H3 姿态和衣服", "合成参考 · 本地引导"),
                                                (base, retained, output), strict=True)):
        x = 12 + col*372
        draw.text((x, 45), label, font=small, fill="#d8eff8")
        for row, frame in enumerate(CHECK_FRAMES):
            y = 73 + row*185
            tile = Image.fromarray(sequence[frame]).crop((70, 35, 302, 217)).resize((232, 182))
            image.paste(tile, (x, y))
            if not col:
                draw.text((x+7, y+4), f"{frame/24:.2f} 秒", font=small, fill="white", stroke_width=2, stroke_fill="#172c3b")
            if row == len(CHECK_FRAMES)-1:
                snippet = Image.fromarray(sequence[frame]); snippet.thumbnail((126, 90))
                image.paste(snippet, (x+236, y))
    image.save(path, quality=93, subsampling=0)


def run(work: Path, tags: list[str]) -> None:
    cv2.setNumThreads(2)
    sources, _ = evidence_inputs()
    mother_sha = sources["25201-empty"]["video_sha256"]
    if digest(SIZED_MOTHER) != SIZED_SHA256:
        raise ValueError("The original H3 sized cabin changed.")
    b_path = RUNTIME / "controls.npz"
    b_sha = digest(b_path)
    if b_sha != read_json(RUNTIME / "control.json")["controls_sha256"]:
        raise ValueError("The real H3 posture carrier changed.")
    base = decode(SIZED_MOTHER, resize=False)
    with np.load(b_path, allow_pickle=False) as archive:
        retained, matte = archive["guide"], archive["matte"]
        guards = {key: archive[key].astype(bool) for key in ("guard_driver", "guard_dashboard", "guard_glass_trim")}
    for tag in tags:
        plate = PLATES[tag]
        image_path = work / "sources" / f"{tag}.png"
        ink, alpha, reference = portrait(image_path, plate)
        rgb, edited, locks, audit = render(base, retained, matte, guards, ink, alpha, plate)
        destination = work / tag
        destination.mkdir(parents=True, exist_ok=True)
        controls = destination / "controls.npz"
        np.savez_compressed(controls, guide=rgb, matte=edited, **locks)
        preview = destination / "control-preview.mp4"
        same_audio_preview(preview, SIZED_MOTHER, rgb)
        comparison(destination / "comparison.jpg", base, retained, rgb, tag)
        receipt = {"id": tag, "frames": FRAMES, "source_sha256": mother_sha, "sized_source_sha256": SIZED_SHA256,
                   "controls_sha256": digest(controls), "preview_sha256": digest(preview), "preview_pcm_identical": True,
                   "source": {"generator": "built-in ImageGen", "image_id": tag, "sha256": plate.sha256,
                              "entirely_fictional": True, "original_h3_source": False, **reference},
                   "h3_posture_controls_sha256": b_sha, "new_H3_jobs": 0, "new_Hypit_builds": 0,
                   "new_delivery_clips": 0, "stage": "CPU preview, still portrait tracking feasibility", **audit}
        (destination / "control.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"id": tag, "head_range": audit["head_pixels_gt_0_8_range"],
                          "protected": audit["protected_pixels_changed"], "control": str(controls)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--identity", nargs="+", choices=PLATES, default=list(PLATES))
    args = parser.parse_args()
    run(args.work, args.identity)
