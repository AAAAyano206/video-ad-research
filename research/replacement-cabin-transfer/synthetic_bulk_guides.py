"""Screen 5×5 fictional-portrait sheets, then render eligible H3 cabin guides."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from donor_head_guides import FONT, same_audio_preview, write
from identity_probes import B_EYES, track_eyes
from prepare import FRAMES, RUNTIME, SIZED_MOTHER, SIZED_SHA256, decode, digest, evidence_inputs
from synthetic_passenger_guides import Plate, WORK, comparison, green_key, read_json, render


@dataclass
class Candidate:
    id: str
    crop: Path
    source: dict
    screening: dict
    plate: Plate
    print: np.ndarray


def extract(sheets, work):
    crops = work / "bulk-crops"
    crops.mkdir(parents=True, exist_ok=True)
    rows = []
    keys = set()
    for sheet in sheets:
        key = digest(sheet)
        if key in keys:
            raise ValueError(f"The contact sheet is duplicated: {sheet.name}")
        keys.add(key)
        with Image.open(sheet) as source:
            grid = source.convert("RGB")
        if min(grid.size) < 900:
            raise ValueError(f"Each cell needs enough source pixels for independent landmark and matte inspection: {sheet.name}")
        x = np.rint(np.linspace(0, grid.width, 6)).astype(int)
        y = np.rint(np.linspace(0, grid.height, 6)).astype(int)
        for row in range(5):
            for col in range(5):
                bounds = [int(x[col]), int(y[row]), int(x[col+1]), int(y[row+1])]
                name = f"p-{key[:10]}-{row+1}{col+1}"
                crop = crops / f"{name}.png"
                grid.crop(tuple(bounds)).save(crop)
                rows.append((name, crop.resolve(), {"sheet_file": sheet.name, "sheet_sha256": key, "crop_xyxy": bounds,
                                                     "sheet_dimensions": list(grid.size), "row": row+1, "column": col+1}))
    return rows


def get_faces(crops, runner):
    command = [str(runner.resolve()), *(str(path) for path in crops)]
    escaped = subprocess.run(command, capture_output=True, check=True, timeout=max(45, 2*len(crops)))
    results = {Path(row["path"]): row for row in json.loads(escaped.stdout)}
    if set(results) != set(crops):
        raise ValueError("The local face detector failed to report every cropped input.")
    return results


def crop_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32)


def enclosed_mask(rgb, screen, eyes):
    ink, alpha = green_key(rgb, screen)
    count, regions, stats, _ = cv2.connectedComponentsWithStats(np.uint8(alpha > .58))
    midpoint = np.rint(eyes.mean(axis=0)).astype(int)
    label = regions[midpoint[1], midpoint[0]]
    if not 0 < label < count:
        raise ValueError("frontal face is not connected within the green matte")
    main = regions == label
    # Include feather edges from the centred figure only. Adjacent cells do
    # not become part of the same cutout when clothing reaches a border.
    extent = cv2.dilate(np.asarray(main, np.uint8), np.ones((3, 3), np.uint8)) > 0
    other = stats[1:, cv2.CC_STAT_AREA].copy()
    total = other[label-1]
    other[label-1] = 0
    largest_other = int(other.max(initial=0))
    if largest_other > max(100, .08*total):
        raise ValueError("second foreground component, adjacent crop bleed or image mark")
    return ink * extent[..., None], alpha * extent, int(total)


def screen_crop(name, crop, source, detection):
    if detection.get("error"):
        raise ValueError(f"local detector error: {detection['error']}")
    records = [face for face in detection["faces"] if face["confidence"] >= .50]
    if len(records) != 1 or records[0]["confidence"] < .72:
        raise ValueError(f"expected one high-confidence face, found {len(records)}")
    record = records[0]
    norm_eyes = np.asarray(record["eyes"], dtype=np.float32)
    norm_jaw = np.asarray(record["jaw"], dtype=np.float32)
    if norm_eyes.shape != (2, 2) or len(norm_jaw) < 8 or len(record["lips"]) < 8 or len(record["nose"]) < 4:
        raise ValueError("eyes, nose, jaw and lips must have valid independent landmarks")
    yaw, roll = record.get("yaw"), record.get("roll")
    if yaw is None or roll is None or abs(yaw) > np.deg2rad(15) or abs(roll) > np.deg2rad(11):
        raise ValueError("portrait angle is incompatible with the frontal cabin track")
    midpoint = norm_eyes.mean(axis=0)
    eye_span = float(np.linalg.norm(norm_eyes[1] - norm_eyes[0]))
    if not (.30 <= midpoint[0] <= .70 and .22 <= midpoint[1] <= .58 and .13 <= eye_span <= .39):
        raise ValueError("eye placement, spacing or portrait crop is outside the support window")
    rgb = crop_rgb(crop)
    height, width = rgb.shape[:2]
    eyes = norm_eyes * [width, height]
    sample_y, sample_x = max(7, height//12), max(7, width//10)
    upper = rgb[:sample_y]
    screen_edges = np.concatenate((upper[:, :sample_x].reshape(-1, 3), upper[:, -sample_x:].reshape(-1, 3)))
    green = screen_edges[:, 1] - np.maximum(screen_edges[:, 0], screen_edges[:, 2])
    if np.mean(green > 29) < .84:
        raise ValueError("top edges do not show a uniform green background")
    screen = np.median(screen_edges[green > 29], axis=0)
    _, alpha, main_pixels = enclosed_mask(rgb, screen, eyes)
    eye_y = float(eyes.mean(axis=0)[1])
    jaw_y = float(norm_jaw[:, 1].max()*height)
    if jaw_y-eye_y < .19*height:
        raise ValueError("insufficient cheek and chin depth below the eyes")
    subject = alpha > .7
    face_only = subject & (np.arange(height)[:, None] < jaw_y)
    ys, xs = np.where(face_only)
    if not len(xs) or min(xs.min(), width-1-xs.max(), ys.min()) < 2:
        raise ValueError("the visible head is cut off at the cell boundary")
    dimensions = np.array([np.ptp(xs)+1, np.ptp(ys)+1, jaw_y-eye_y], dtype=np.float32)
    nominal_scale = 47./dimensions[2]
    minimum = np.max(np.array([67., 78., 43.]) / dimensions)
    maximum = np.min(np.array([114., 119., 51.]) / dimensions)
    if minimum > maximum:
        size = np.round(dimensions * nominal_scale, 1).tolist()
        raise ValueError(f"the full face cannot fit the permitted seat bounds using a single uniform scale: {size}")
    # Keep the eyes on the same tracked seat landmark while allowing real
    # differences in the width-to-jaw relationship. Never squeeze the face.
    scale = float(np.clip(nominal_scale, minimum, maximum))
    head_dimensions = dimensions * scale
    left, top, box_w, box_h = record["bounds"]
    x0, y0 = np.floor(np.array([left, top]) * [width, height]).astype(int)
    x1, y1 = np.ceil(np.array([left+box_w, top+box_h]) * [width, height]).astype(int)
    face_print = cv2.resize(rgb[max(0,y0):min(height,y1), max(0,x0):min(width,x1)], (48, 48),
                            interpolation=cv2.INTER_AREA)
    luma = float(cv2.cvtColor(face_print[22:36, 10:38], cv2.COLOR_RGB2GRAY).mean())
    exposure = float(np.clip(.90 + (128. - luma)*.0014, .74, .98))
    plate = Plate(digest(crop), tuple(int(v) for v in np.rint(eyes.mean(axis=0))), scale, exposure)
    return Candidate(name, crop, source, {
        "detector": "Apple Vision frontal face landmarks, revision 3", "confidence": record["confidence"],
        "face_landmarks": record, "verified_eye_span_fraction_of_crop": eye_span,
        "screen_rgb": screen.round(2).tolist(), "foreground_pixels": main_pixels,
        "estimated_registered_head_width_height_px": head_dimensions[:2].round(2).tolist(),
        "eye_to_chin_depth_px": round(float(head_dimensions[2]), 2),
        "uniform_scale_relative_to_fixed_chin_depth": round(float(scale/nominal_scale), 4),
        "permitted_uniform_scale_range": [float(minimum), float(maximum)],
        "plate_sha256": plate.sha256, "crop_resolution": [width, height], "eye_midpoint_px": list(plate.eye_midpoint),
        "scale": scale, "exposure": exposure,
    }, plate, face_print)


def remove_duplicates(candidates):
    """Reject near-identical crops; a pixel fingerprint is not an identity certification."""
    accepted, rejected = [], {}
    for item in candidates:
        comparable = [(float(np.mean(np.abs(item.print - other.print))), other.id) for other in accepted]
        difference, other = min(comparable, default=(float("inf"), None))
        if difference < 5.:
            rejected[item.id] = f"near-duplicate of {other}; aligned reference RGB MAE {difference:.2f}/255"
        else:
            item.screening["nearest_other_approved_crop"] = {"id": other, "aligned_mae": round(difference, 2) if other else None}
            accepted.append(item)
    return accepted, rejected


def survey_book(rows, accepted, output):
    cols = 10
    thumb_w, thumb_h = 132, 161
    image = Image.new("RGB", (cols*thumb_w, 52+int(np.ceil(len(rows)/cols))*thumb_h), "#172b39")
    draw = ImageDraw.Draw(image)
    head = ImageFont.truetype(FONT, 22)
    label = ImageFont.truetype(FONT, 12)
    draw.text((9, 8), f"虚构副驾驶参考筛查    通过 {len(accepted)} / {len(rows)}    本地输入", font=head, fill="white")
    ids = {item.id for item in accepted}
    for i, (name, crop, _) in enumerate(rows):
        x,y = (i % cols)*thumb_w+4, (i//cols)*thumb_h+50
        with Image.open(crop) as graphic:
            resized = graphic.convert("RGB")
            resized.thumbnail((124, 129))
        image.paste(resized, (x, y))
        caption = f"{i+1:03d} {name[-2:]}  {'通过' if name in ids else '退回'}"
        draw.text((x, y+133), caption, font=label, fill="#7be6b3" if name in ids else "#f1a9a9")
    image.save(output, quality=94, subsampling=0)


def build(item, base, body, matte, guards, eyes, master_sha, donor_sha, directory, preview):
    target = directory / item.id
    control = target / "control.json"
    destination = target / "controls.npz"
    if control.is_file() and destination.is_file():
        cached = read_json(control)
        if (cached["source"]["crop_sha256"] == item.plate.sha256 and cached["controls_sha256"] == digest(destination)
                and cached["h3_posture_controls_sha256"] == donor_sha and cached["source_sha256"] == master_sha):
            return cached
        raise ValueError("cached blind guide no longer matches the protected source registry")
    rgb = crop_rgb(item.crop)
    ink, alpha, _ = enclosed_mask(rgb, np.asarray(item.screening["screen_rgb"]), np.array(item.plate.eye_midpoint)[None,:])
    minimum = item.screening["permitted_uniform_scale_range"][0]
    attempts = []
    scales = dict.fromkeys(max(minimum, item.plate.scale * gain) for gain in (1., .98, .95, .92))
    for scale in scales:
        plate = replace(item.plate, scale=scale)
        composed, edit, lock, audit = render(base, body, matte, guards, ink, alpha, plate, eyes=eyes)
        attempts.append({"scale": scale, "head_guard_clip_fraction_max": audit["head_guard_clip_fraction_max"]})
        if audit["head_guard_clip_fraction_max"] <= .03:
            break
    else:
        raise ValueError(f"source silhouette clips against a protected pillar or mirror: {attempts}")
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, guide=composed, matte=edit, **lock)
    artifact = target / "control-preview.mp4"
    if preview:
        comparison(target / "comparison.jpg", base, body, composed, item.id)
        same_audio_preview(artifact, SIZED_MOTHER, composed)
    receipt = {"id": item.id, "frames": FRAMES, "source_sha256": master_sha, "sized_source_sha256": SIZED_SHA256,
               "controls_sha256": digest(destination), "source": item.source | {"source_medium": "fictional ImageGen portrait grid",
               "crop_sha256": item.plate.sha256, "original_h3_source": False},
               "h3_posture_controls_sha256": donor_sha, "stage": "CPU tracked identity guide pending actual VAE and Hypit",
               "preview_sha256": digest(artifact) if preview else None, "preview_pcm_identical": True if preview else None,
               "screening": item.screening, "uniform_seat_fit_attempts": attempts, "new_delivery_clips": 0, **audit}
    write(control, receipt)
    print(f"READY {item.id} {destination}", flush=True)
    return receipt


def run(work, sheets, runner, limit, previews, jobs, include, controls_dir):
    cv2.setNumThreads(1)
    rows = extract(sheets, work)
    found = get_faces([crop for _, crop, _ in rows], runner)
    qualified, rejected = [], {}
    for name, crop, source in rows:
        try:
            qualified.append(screen_crop(name, crop, source, found[crop]))
        except ValueError as issue:
            rejected[name] = {"stage": "source screening", "reason": str(issue), "source": source}
    accepted, duplicate = remove_duplicates(qualified)
    sources = {name: source for name, _, source in rows}
    rejected.update({name: {"stage": "duplicate screening", "reason": issue, "source": sources[name]}
                     for name, issue in duplicate.items()})
    work.mkdir(parents=True, exist_ok=True)
    survey_book(rows, accepted, work/"bulk-source-review.jpg")
    report = {"stage": "synthetic portrait screening and CPU guides only", "source_sheet_count": len(sheets),
              "total_source_crops": len(rows), "screen_passed": len(accepted), "source_rejections": rejected,
              "eligible": [{"id": item.id, "source": item.source, "screening": item.screening} for item in accepted],
              "cpu_controls_written": [], "new_completed_media_count": 0}
    write(work / "bulk-index.json", report)
    print(f"SOURCE SCREEN {len(accepted)}/{len(rows)}; {len(rejected)} rejected", flush=True)
    if limit == 0:
        return
    selected = [item for item in accepted if not include or item.id in include]
    if include - {item.id for item in selected}:
        raise ValueError(f"Requested identity did not pass source screening: {sorted(include - {item.id for item in selected})}")

    original, _ = evidence_inputs()
    b_file = RUNTIME / "controls.npz"
    donor_sha = digest(b_file)
    if digest(SIZED_MOTHER) != SIZED_SHA256 or donor_sha != read_json(RUNTIME / "control.json")["controls_sha256"]:
        raise ValueError("H3 original cabin or archived optical track changed")
    base = decode(SIZED_MOTHER, resize=False)
    with np.load(b_file, allow_pickle=False) as archive:
        body, matte = archive["guide"], archive["matte"]
        guards = {name: archive[name].astype(bool) for name in ("guard_driver", "guard_dashboard", "guard_glass_trim")}
    eyes = track_eyes(body, B_EYES)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = [(item, pool.submit(build, item, base, body, matte, guards, eyes, original["25201-empty"]["video_sha256"],
                    donor_sha, controls_dir, index < previews)) for index, item in enumerate(selected[:limit])]
        for item, result in pending:
            try:
                receipt = result.result()
                report["cpu_controls_written"].append({key: receipt[key] for key in ("id", "controls_sha256",
                                                       "head_pixels_gt_0_8_range", "protected_pixels_changed", "preview_pcm_identical")})
            except ValueError as issue:
                rejected[item.id] = {"stage": "full frame guard screening", "reason": str(issue), "source": item.source}
    write(work / "bulk-index.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--sheets", type=Path, nargs="+")
    parser.add_argument("--runner", type=Path, default=WORK / "tools/face-landmarks")
    parser.add_argument("--limit", type=int, default=0, help="Maximum eligible identities to render; zero screens only")
    parser.add_argument("--previews", type=int, default=6)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--include", nargs="+", default=[], metavar="ID", help="Render only these source-qualified identities")
    parser.add_argument("--controls-dir", type=Path, help="Write controls into an existing session without modifying its screening ledger")
    opt = parser.parse_args()
    supplied = opt.sheets or sorted((opt.work/"bulk-sheets").glob("*.png"))
    if not supplied or min(opt.limit, opt.previews) < 0:
        parser.error("Supply one or more 5×5 PNG portrait sheets and non-negative counts")
    run(opt.work.resolve(), [path.resolve() for path in supplied], opt.runner, opt.limit, opt.previews, opt.jobs,
        set(opt.include), (opt.controls_dir or opt.work/"bulk-controls").resolve())
