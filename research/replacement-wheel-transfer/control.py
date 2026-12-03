"""Fit and replace the visible rear rim on a second archived original H3 mother."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
WHEEL = ROOT / "research/replacement-wheel"
COHORT = ROOT / "lienyu-h3-ad-workbench/paint-qualification/r3-run/cohort"
CASE = "overcast-tram-depot-23101"
ARCHIVE = COHORT / "source-only" / CASE / "source.mp4"
ANNOTATIONS = COHORT / "source-annotations" / f"{CASE}.json"
SOURCE_SHA = "b745cbe2f9051159fd8ac7c5234a49e6b2d59a5e379848d6eee4c55b25d0ef48"
FRAMES, HEIGHT, WIDTH = 144, 384, 576
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
POINTS = np.arange(96, dtype=np.float32) * (np.pi/48)
U, V = np.cos(POINTS), np.sin(POINTS)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(name):
    spec = importlib.util.spec_from_file_location(f"prior_wheel_{name}", WHEEL/f"{name}.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def read(path, normalize=False):
    resize = ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos"] if normalize else []
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-an", *resize,
                                   "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=25)
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def provenance():
    regions = json.loads(ANNOTATIONS.read_text())
    capture = json.loads((COHORT/"capture-audit/receipt.json").read_text())
    shot = next(i for i in capture["cases"] if i["seed"]==23101 and i["scene"]=="overcast-tram-depot")
    archive = json.loads((COHORT/"results/runs"/f"{CASE}--base"/"history.json").read_text())
    model = archive["prompt"][2]["1"]["inputs"]["unet_name"]
    if (sha(ARCHIVE) != SOURCE_SHA or regions["source_sha256"] != SOURCE_SHA or shot["video_sha256"] != SOURCE_SHA
            or shot["h3_request"] != archive["prompt"][1] or not archive["status"]["completed"]
            or model != "minimax_h3_fl2va_int8_convrot.safetensors"):
        raise ValueError("The second source or original ModelArts checkpoint proof changed")
    return regions, shot | {"checkpoint": model, "source_annotations_sha256": sha(ANNOTATIONS)}


def polygon(record, frame):
    mix = (frame-record["start_frame"])/max(record["end_frame"]-record["start_frame"], 1)
    start = np.asarray(record["polygon"], np.float32)
    end = np.asarray(record.get("polygon_end", record["polygon"]), np.float32)
    return (start+(end-start)*mix)*np.float32((WIDTH, HEIGHT))


def three_wheels(annotations, frame):
    wheels = [polygon(item, frame) for item in annotations["exclude"]
              if item["kind"]=="wheels" and item["start_frame"]<=frame<=item["end_frame"]]
    if len(wheels) != 3:
        raise ValueError("Missing a verified far, rear-near or front-near tire outline")
    return sorted(wheels, key=lambda p: p[:, 0].mean())


def initial(outline, rear=True):
    x0, y0 = outline.min(axis=0)
    x1, y1 = outline.max(axis=0)
    width, height = x1-x0, y1-y0
    return np.array(((x0+x1)*.5 + (.065 if rear else .055)*width,
                     (y0+y1)*.5+.018*height, width*(.305 if rear else .34),
                     height*.358, -.065), np.float32)


def rim_score(img, candidate):
    cx, cy, rx, ry, skew = candidate.T
    radii = np.float32((.88, .967, 1.055, 1.12))
    u, v = U[None, None]*radii[None, :, None], V[None, None]*radii[None, :, None]
    x = cx[:, None, None] + rx[:, None, None]*u + skew[:, None, None]*ry[:, None, None]*v
    y = cy[:, None, None] + ry[:, None, None]*v + np.zeros_like(u)
    ring = cv2.remap(img, x.reshape(-1, len(U)), y.reshape(-1, len(V)), cv2.INTER_LINEAR)
    ring = ring.reshape(len(cx), len(radii), len(U))
    signal = .62*ring[:, 1] + .38*ring[:, 0] - .58*ring[:, 2] - .42*ring[:, 3]
    # Bright outer alloy provides a persistent contour even when spokes blur.
    return np.percentile(signal, 44, axis=1)*.55 + np.median(signal, axis=1)*.45


def fit_rim(img, prior):
    v = prior.copy()
    grid = np.array((-2, -1, 0, 1, 2), np.float32)
    for radius in (1., .65, .38):
        for dim, mag in enumerate((1.2, 1.35, 1.18, 1.55, .028)):
            candidates = np.broadcast_to(v, (len(grid), len(v))).copy()
            candidates[:, dim] += grid*mag*radius
            zero = np.float32((5., 6., 4., 5., .125))
            scaled = (candidates-prior)/zero
            penalized = rim_score(img, candidates) - np.square(scaled).sum(axis=1)*1.85
            v = candidates[np.argmax(penalized)]
    return v


def rows_for(image, annotation):
    contours = [three_wheels(annotation, i) for i in range(FRAMES)]
    seed = [initial(c[1]) for c in contours]
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) for frame in image]
    measured = np.stack([fit_rim(a, b) for a, b in zip(gray, seed, strict=True)])
    smooth = cv2.GaussianBlur(measured, (1, 7), 0, sigmaY=1.28, borderType=cv2.BORDER_REPLICATE)
    rows = []
    for i, (prior, contour) in enumerate(zip(smooth, contours, strict=True)):
        row = {"frame": i}
        for role, fit, outline in (("rear", prior, contour[1]), ("front", initial(contour[2], False), contour[2])):
            cx, cy, rx, ry, lean = map(float, fit)
            contact_y = float(outline[:, 1].max())
            contact_x = float(outline[outline[:, 1]>=contact_y-2.2, 0].mean())
            confidence = float(rim_score(gray[i], fit[None])[0])
            row[role] = {"center": [cx, cy], "axes": [rx, ry], "lean": lean,
                         "rim_to_image": [[rx, lean*ry, cx], [0, ry, cy], [0, 0, 1]],
                         "tire_contact": [contact_x, contact_y], "rim_lip_contrast": round(confidence, 3),
                         "rim_to_contact_y_px": round(contact_y-cy-ry, 3),
                         "visible": bool(role=="rear" and confidence>9. and rx>=14. and contact_y-cy-ry>4.)}
        rows.append(row)
    return rows, contours


def summarize_motion(images, rows, motion):
    gray = np.stack([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in images])
    incident = motion.rolling_samples(gray, rows)
    rear = np.array([row["wheel_step_rad"][1] for row in incident], np.float64)
    raw_valid = np.isfinite(rear)
    checked = motion.original_spoke_check(gray, rows)["rear"]
    polar = np.array([p["best_step_rad"] for p in checked["observations"] if p["resolvable"]])
    report = {"road_transform_frames": int(raw_valid.sum()),
              "road_positive_windows": int((rear>.035).sum()), "road_negative_windows": int((rear<-.035).sum()),
              "road_rear_step_rad_p10_p50_p90": np.percentile(rear[raw_valid], (10, 50, 90)).round(6).tolist(),
              "original_spokes_resolved_pairs": len(polar), "original_spokes_positive_or_negative_resolved":
              [int((polar>.045).sum()), int((polar<-.045).sum())],
              "resolution_deadbands_rad": {"road": .035, "spokes": .045}}
    # An inconsistent sign around zero is an unobservable phase, not proof
    # that the photographed vehicle was reversing or actually stopped.
    valid_moves = rear[np.isfinite(rear) & (np.abs(rear)>.035)]
    adequate = len(valid_moves)>=20 and max((valid_moves>0).mean(), (valid_moves<0).mean())>=.8
    if adequate:
        timeline = np.arange(FRAMES)
        k = np.flatnonzero(np.isfinite(rear) & (np.sign(rear)==np.sign(np.median(valid_moves))))
        rate = cv2.GaussianBlur(np.interp(timeline, k, rear[k])[None], (11,1), 2.3)[0]
        rate = np.sign(rate)*np.maximum(np.abs(rate)-.035, 0.)
        label = "signed road motion resolved; provisional direction"
    else:
        rate = np.zeros(FRAMES, dtype=np.float32)
        label = "road and original spokes do not establish reliable direction; retain neutral phase"
    phase = .15+np.r_[0., np.cumsum((rate[1:]+rate[:-1])*.5)]
    report.update(status=label, phase_is_neutral=not adequate, phase_rad=phase.round(6).tolist())
    return phase, rate, report, incident, checked


def smooth(value):
    v = np.clip(value, 0., 1.)
    return v*v*(3.-2.*v)


def raster(contour):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    return mask > 0


def make_guide(images, rows, contours, phase, rate, guide):
    material = guide.WheelMaterial()
    count = len(images)
    target = images.copy()
    matte = np.zeros((count, HEIGHT, WIDTH), np.float32)
    guard = {name: np.zeros((count, HEIGHT, WIDTH), bool)
             for name in ("arch", "tire", "road_contact", "front_held", "outside")}
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    luma = np.float32((.2126,.7152,.0722))
    for i, (row, outlines) in enumerate(zip(rows, contours, strict=True)):
        rear, image = row["rear"], images[i]
        cx, cy = rear["center"]
        rx, ry = rear["axes"]
        x_floor, y_floor = rear["tire_contact"]
        u = (xx-cx-rear["lean"]*(yy-cy))/rx
        v = (yy-cy)/ry
        radius = np.hypot(u, v)
        limit = .985 - .027*smooth((-v-.54)/.46)
        maybe = raster(outlines[1])
        front = cv2.dilate(raster(outlines[2]).astype(np.uint8), np.ones((9,9), np.uint8)) > 0
        contact = (yy>=y_floor-3) | ((abs(xx-x_floor)<.54*rx) & (yy>=y_floor-5.))
        arch = (v<-.18) & (radius>=limit) & (radius<1.41)
        tire = maybe & (radius>=limit)
        guard["front_held"][i], guard["arch"][i], guard["tire"][i], guard["road_contact"][i] = front, arch, tire, contact
        if not rear["visible"]:
            continue
        alpha = smooth((limit-radius)/max(.105, 2.1/rx))
        alpha *= maybe & ~front & ~arch & ~contact
        matte[i] = np.where(alpha>.006, np.minimum(alpha*1.76, 1.), 0.)
        positions = np.argwhere(matte[i]>0)
        if not len(positions):
            raise ValueError("Supported rim face has no usable coverage")
        lower = positions.min(axis=0); upper = positions.max(axis=0)+1
        y0, x0 = map(int, lower); y1, x1 = map(int, upper)
        exact = image[y0:y1, x0:x1].astype(np.float32)
        chosen = alpha[y0:y1, x0:x1, None]
        source_luma = image @ luma
        measure = (radius>.24) & (radius<.90)
        exposure = np.clip(.91 + (np.percentile(source_luma[measure], 82.)-135.)/520., .80, 1.12)
        motion = {"phase_rad": float(phase[i]), "angular_blur_rad": float(.075 + min(.36, abs(rate[i])*.55))}
        rgb = guide.sample_rim(material, rear, motion, exposure, (x0,y0,x1,y1))
        softened = cv2.GaussianBlur(rgb, (0,0), sigmaX=.53)
        target[i,y0:y1,x0:x1] = np.rint(np.clip(exact+(softened-exact)*chosen, 0, 255)).astype(np.uint8)
    guard["outside"] = matte==0
    target[guard["outside"]] = images[guard["outside"]]
    difference = np.any(target!=images, axis=3)
    if any(np.any(difference & field) or np.any((matte>0) & field) for field in guard.values()):
        raise AssertionError("Guide modified a protected original wheel/arch/contact/road pixel")
    return target, matte, guard, difference


def evidence(path, images, candidate, rows, matter, report):
    width, height = 1168, 1332
    canvas = Image.new("RGB", (width, height), "#142937")
    panel = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 29) if FONT.is_file() else ImageFont.load_default()
    small = ImageFont.truetype(FONT, 19) if FONT.is_file() else ImageFont.load_default()
    panel.text((19, 15), "第二 H3 母版 · 同款五组分叉轮辐迁移", font=title, fill="white")
    panel.text((19, 52), "左为母版，右为近侧后轮引导。前轮、轮胎、轮拱和接地取母版像素。",
               font=small, fill="#c2d6df")
    note = "原画面转向证据较弱，本轮用中性固定相位。" if report["phase_is_neutral"] else "相位方向参考实测原路面配准。"
    panel.text((19, 82), note, font=small, fill="#c2d6df")
    for j, f in enumerate((0, 36, 72, 108, 134)):
        x,y = rows[f]["rear"]["center"]
        inset = (max(0, round(x)-64), max(0, round(y)-71), min(WIDTH, round(x)+70), min(HEIGHT, round(y)+75))
        for col, items in enumerate((images, candidate)):
            at = 16 + col*578
            row = 118+241*j
            frame = Image.fromarray(items[f])
            whole = frame.resize((302,201), Image.Resampling.LANCZOS)
            detail = frame.crop(inset)
            detail.thumbnail((190,200))
            detail = detail.resize((176,191), Image.Resampling.LANCZOS)
            panel.text((at, row), f"{f/24:.2f} 秒 · {'第二母版' if not col else '后轮引导'}", font=small, fill="white")
            canvas.paste(whole, (at,row+30))
            canvas.paste(detail, (at+321,row+35))
    canvas.save(path, quality=94, subsampling=0)


def run(source, normalized_receipt, output):
    cv2.setNumThreads(2)
    annotations, lineage = provenance()
    source_record = json.loads(normalized_receipt.read_text())["outputs"][0]
    source_sha = sha(source)
    if (source_record["source_sha256"] != source_sha or source_record["original_input_sha256"] != SOURCE_SHA
            or source_record["decoded_frames"] != FRAMES):
        raise ValueError("The actual Hypit sizing basis does not match this second frozen H3 mother")
    images = read(source)
    rows, outlines = rows_for(images, annotations)
    motion = load("motion")
    sys.path.insert(0, str(WHEEL))
    wheel_guide = load("guide")
    phase, rate, dynamics, road, polar = summarize_motion(images, rows, motion)
    edited, matte, guards, diff = make_guide(images, rows, outlines, phase, rate, wheel_guide)
    if not np.any(matte>.6):
        raise RuntimeError("No supported rim is visible in the second source")
    output.mkdir(parents=True, exist_ok=True)
    product = output/"controls.npz"
    np.savez_compressed(product, guide=edited, matte=matte, **{f"guard_{key}": value for key,value in guards.items()})
    np.savez_compressed(output/"wheel-masks.npz", rear=matte, front=np.zeros_like(matte),
                        arch=guards["arch"], contact=guards["road_contact"])
    recipe = [{"frame": i, "rear": {"phase_rad": float(value), "angular_blur_rad": float(.075+min(.36,abs(rate[i])*.55))},
               "front": {"phase_rad": 0., "angular_blur_rad": 0.}} for i,value in enumerate(phase)]
    report = {"source_sha256": SOURCE_SHA, "sized_source_sha256": source_sha, "original_h3": lineage,
              "source_normalization_receipt_sha256": sha(normalized_receipt), "controls_sha256": sha(product),
              "guide_kind": "same original five-group split-spoke rim as the coastal first mother, rear near-side only",
              "core_frames": int(np.count_nonzero((matte>.6).any(axis=(1,2)))),
              "visible_rear_frames": [row["frame"] for row in rows if row["rear"]["visible"]],
              "unsupported_rear_frames": [row["frame"] for row in rows if not row["rear"]["visible"]],
              "front_frames_edited": 0, "guard_pixels_changed": {key: int((diff & field).sum()) for key,field in guards.items()},
              "guard_pixels_with_matte_overlap": {key: int(((matte>0) & field).sum()) for key,field in guards.items()},
              "changed_pixel_count_at_key_frames": {str(i): int(diff[i].sum()) for i in (0,36,72,108,134,143)},
              "rear_minimum_guide_to_tire_contact_px": float(np.min([row["rear"]["rim_to_contact_y_px"] for row in rows
                                                                     if row["rear"]["visible"]])),
              "motion": dynamics}
    for file, data in (("control.json", report), ("wheel-poses.json", {"width": WIDTH, "height": HEIGHT, "frames": rows}),
                       ("wheel-motion.json", {"frames": recipe}), ("source-motion-review.json", {"road": road, "original_rear": polar})):
        (output/file).write_text(json.dumps(data, indent=2)+"\n")
    evidence(output/"same-time-guide.jpg", images, edited, rows, matte, dynamics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--sizing-receipt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    run(options.source, options.sizing_receipt, options.out)
