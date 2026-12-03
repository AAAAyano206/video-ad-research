"""Reproject an actual H3 sedan still onto a bounded part of the original H3 shot."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "replacement-model-geometry"))
from fit_camera import projection as project_white, target_geometry

RUNTIME = ROOT / ".runtime"
SIZED = RUNTIME / "replacement-body/hypit/mother-7q_pkw8e/sized-master.mp4"
MASTER = RUNTIME / "fresh100/sources/master.mp4"
TRACK = RUNTIME / "replacement-wheel/geometry/poses.json"
SOURCE_SHAPE = RUNTIME / "fresh100/structure/structure-masks.npz"
WHEEL_MATTES = TRACK.with_name("rim-mattes.npz")
WHITE_FIT = HERE.parent / "replacement-model-geometry/evidence/fit.json"
REF_DIR = RUNTIME / "replacement-model-geometry/h3-early-sedan"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
ANCHOR = 31
WIDTH, HEIGHT, FPS = 576, 384, 24
MASTER_SHA = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
SIZED_SHA = "f73ae35b31a5aa4b7f05b34f11976231c9db8c95e434472ad3ee5b66dacf43a2"
REF_SIZE = 384, 256
MAX_PROXY_VIEW_DEGREES = 5.0
# Rear and front visible rim centers, then rear and front bottom contacts.
# The contacts were independently read from visible rubber in the PNG at 6x.
REF_RIMS = np.float32(((30.0, 164.0), (111.0, 178.5)))
REF_GROUND = np.float32(((29.7, 178.8), (110.7, 199.5)))
REF_SILHOUETTE = np.float32((
    (14, 135), (18, 131), (27, 128), (35, 126), (48, 117), (56, 113),
    (71, 109), (91, 106.4), (111, 106.4), (124, 107.5), (137, 111.5),
    (149, 118.5), (159, 126.2), (161, 124.8), (164, 124.9), (165, 127.2),
    (165, 130.7), (174, 132.5), (190, 138), (204, 145), (209, 150.5),
    (212, 158.6), (214, 166), (213.5, 177.8), (212, 182.4), (209, 185),
    (191, 190), (165, 193), (133, 194), (122, 192), (116, 197), (110, 199.5),
    (104, 198), (100, 193), (96, 187), (57, 179.5), (40, 174.8),
    (34, 177.6), (28.5, 177.8), (24.7, 174), (22, 165.5), (22.2, 152),
    (17.5, 148.5), (15.2, 144),
))


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_source():
    command = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", str(SIZED),
               "-an", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(command, timeout=35)
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if len(rgb) != 144:
        raise ValueError("Expected 144 decoded source frames")
    return rgb


def projection(state, rim, ground, adapt_ground=True):
    direction = rim[1] - rim[0]
    below = ground - rim
    typical = below.mean(axis=0)
    s, t = state
    base = rim[0] + s[..., None] * direction + t[..., None] * typical
    if not adapt_ground:
        return base
    correction = below[0] + (below[1] - below[0]) * np.clip(s, 0, 1)[..., None] - typical
    return base + np.maximum(0, t)[..., None] * correction


def inverse_projection(coordinates, rims, ground, adapt_ground=True):
    typical = (ground-rims).mean(axis=0)
    direction = rims[1]-rims[0]
    inverse = np.linalg.inv(np.stack((direction, typical), axis=1))
    source = np.asarray((coordinates-rims[0]) @ inverse.T, np.float32)
    for _ in range(5 if adapt_ground else 0):
        defect = coordinates - projection(source.transpose(2, 0, 1), rims, ground)
        source += defect @ inverse.T
    return source.transpose(2, 0, 1)


def matching_outer_shape(state, target_profile, reference_profile):
    """Adapt the body past the wheels and above the axle without altering the feet."""
    along, height = state
    target_min, target_max = target_profile
    ref_min, ref_max = reference_profile
    behind = np.minimum(along, 0) * ref_min[0] / target_min[0]
    ahead = np.maximum(along-1, 0) * (ref_max[0]-1) / (target_max[0]-1)
    along = np.clip(along, 0, 1) + behind + ahead
    above = np.minimum(height, 0) * ref_min[1] / target_min[1]
    return np.stack((along, np.maximum(height, 0) + above))


def profile(coordinates, rims, feet):
    state = inverse_projection(coordinates[None], rims, feet)[:, 0]
    return state.min(axis=1), state.max(axis=1)


def deform_reference(premultiplied, alpha, grid, target_rims, target_ground, mode,
                     target_profile=None, reference_profile=None):
    coordinate = np.ascontiguousarray(grid)
    if mode == "similarity":
        src = REF_RIMS[1] - REF_RIMS[0]
        dest = target_rims[1] - target_rims[0]
        src_side = src[::-1] * (-1, 1)
        dest_side = dest[::-1] * (-1, 1)
        to_donor = np.stack((src, src_side), axis=1) @ np.linalg.inv(np.stack((dest, dest_side), axis=1))
        field = (coordinate - target_rims[0]) @ to_donor.T + REF_RIMS[0]
        contact_error = np.linalg.norm((target_ground-target_rims[0]) @ to_donor.T + REF_RIMS[0] - REF_GROUND,
                                       axis=1) * np.linalg.norm(dest) / np.linalg.norm(src)
    else:
        normalized = inverse_projection(coordinate, target_rims, target_ground)
        if mode == "body":
            normalized = matching_outer_shape(normalized, target_profile, reference_profile)
        field = projection(normalized, REF_RIMS, REF_GROUND)
        state = inverse_projection(target_ground[None], target_rims, target_ground)
        actual = projection(state, REF_RIMS, REF_GROUND)[0]
        contact_error = np.linalg.norm(actual - REF_GROUND, axis=1) * np.linalg.norm(target_rims[1] - target_rims[0]) / np.linalg.norm(REF_RIMS[1] - REF_RIMS[0])
    xmap, ymap = (np.ascontiguousarray(field[..., i], dtype=np.float32) for i in range(2))
    bgr = cv2.remap(premultiplied, xmap, ymap, cv2.INTER_CUBIC)
    opacity = np.clip(cv2.remap(alpha, xmap, ymap, cv2.INTER_LINEAR), 0, 1)
    rgb = np.clip(bgr / np.maximum(opacity[..., None], 1e-4), 0, 255)
    return rgb, opacity, contact_error


def small_gray(frames):
    means = []
    for item in frames:
        gray = cv2.cvtColor(item, cv2.COLOR_RGB2GRAY)
        means.append(cv2.resize(gray, REF_SIZE, interpolation=cv2.INTER_AREA))
    return means


def dilation(binary, size):
    return cv2.dilate(binary.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0


def motion_map(gray, masks, frame, donor, points):
    now, other = gray[frame], gray[donor]
    kwargs = dict(winSize=(23, 23), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .03))
    found, status, _ = cv2.calcOpticalFlowPyrLK(now, other, points, None, **kwargs)
    if found is None:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(other, now, found, None, **kwargs)
    if back is None:
        return None
    positions = found[:, 0]
    ix = np.clip(np.rint(positions[:, 0]).astype(int), 0, REF_SIZE[0]-1)
    iy = np.clip(np.rint(positions[:, 1]).astype(int), 0, REF_SIZE[1]-1)
    eligible = status[:, 0].astype(bool) & returned[:, 0].astype(bool)
    eligible &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 1.05
    eligible &= ~masks[donor][iy, ix]
    if np.count_nonzero(eligible) < 12:
        return None
    origins = points[eligible, 0]
    positions = positions[eligible]
    matrix, inliers = cv2.estimateAffine2D(origins, positions, method=cv2.RANSAC,
                                          ransacReprojThreshold=1.6, maxIters=900)
    if matrix is None:
        return None
    count = int(inliers.sum())
    if count < 10 or not .62 < np.linalg.det(matrix[:, :2]) < 1.65:
        return None
    valid = inliers[:, 0].astype(bool)
    error = np.linalg.norm(origins[valid] @ matrix[:, :2].T + matrix[:, 2] - positions[valid], axis=1)
    matrix[:, 2] *= WIDTH / REF_SIZE[0]
    return matrix, count, float(np.percentile(error, 80))


def linear_edge(prior, scan, columns, ideal_slope, low, high):
    candidates = np.rint(prior[columns])[None] + np.arange(-6, 7)[:, None]
    candidates = np.clip(candidates.astype(int), 3, HEIGHT-4)
    scores = scan[candidates, columns] - .5*np.abs(candidates-prior[columns])
    positions = scores.argmax(axis=0)
    valid = scores[positions, np.arange(len(columns))] > low
    if valid.sum() < 35:
        return prior.copy()
    y_values = candidates[positions, np.arange(len(columns))]
    change = np.clip(y_values[valid] - prior[columns[valid]], -high, high)
    correction = np.polyfit(columns[valid], change, deg=1)
    slope = np.clip(ideal_slope + correction[0], ideal_slope-.018, ideal_slope+.018)
    at_middle = float(np.median(columns[valid]))
    return np.interp(at_middle, np.arange(WIDTH), prior) + float(np.median(change)) + (np.arange(WIDTH)-at_middle)*slope


def extrapolate_planes(frame, hole, grid, index):
    """Continue the visible wall/road edges from the same frame's empty right side."""
    full_x = np.arange(WIDTH, dtype=np.float32)
    top_right = 1.5*np.interp(index, (24, 31, 42, 48), (128, 125, 122, 122))
    bottom_right = 1.5*np.interp(index, (24, 31, 42, 48), (186, 185, 176, 176))
    top_prior = top_right + (full_x-(WIDTH-1))*.031
    bottom_prior = bottom_right + (full_x-(WIDTH-1))*.113
    y_channel = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blue = frame[..., 2].astype(np.float32)-frame[..., 0]
    right_edge = int(np.flatnonzero(hole.any(axis=0))[-1])
    columns = np.arange(right_edge+11, WIDTH-10, dtype=int)
    blue_grad = (np.roll(blue, 2, 0)-np.roll(blue, -2, 0))
    luma_grad = np.roll(y_channel, 3, 0)-np.roll(y_channel, -3, 0)
    top = linear_edge(top_prior, .7*luma_grad+1.2*blue_grad, columns, .031, 8., 4.5)
    floor = linear_edge(bottom_prior, luma_grad, columns, .113, 9., 4.5)
    if float(np.min(floor-top)) < 34:
        floor = bottom_prior
    xx, yy = grid.transpose(2, 0, 1)
    sample_x = np.clip(right_edge + 10 + np.maximum(0, right_edge-xx)*.31, 0, WIDTH-3)
    sample_top = np.interp(sample_x, full_x, top)
    sample_floor = np.interp(sample_x, full_x, floor)
    fraction = (yy-top[None])/(floor-top)[None]
    y_in_wall = sample_top + fraction*(sample_floor-sample_top)
    y_on_road = sample_floor + (yy-floor[None])
    sample_y = np.clip(np.where(fraction < 0, yy + sample_top-top[None],
                                np.where(fraction < 1, y_in_wall, y_on_road)), 0, HEIGHT-1)
    maps = (np.ascontiguousarray(sample_x, dtype=np.float32), np.ascontiguousarray(sample_y, dtype=np.float32))
    estimate = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
    return estimate, {"wall_height_over_car_median_px": float(np.median((floor-top)[hole.any(axis=0)])),
                      "same_frame_source_start_x": int(right_edge+10)}


def clean_background(frames, gray, masks, index, hole, grid):
    frame = frames[index]
    if not np.any(hole):
        return frame.copy(), np.zeros(hole.shape, bool), []
    stencil = (~masks[index]).astype(np.uint8) * 255
    stencil[:68] = 0
    stencil[233:] = 0
    features = cv2.goodFeaturesToTrack(gray[index], 220, .007, 4., mask=stencil)
    predicted, plane_facts = extrapolate_planes(frame, hole, grid, index)
    if features is None:
        return predicted, np.zeros(hole.shape, bool), [], plane_facts
    candidates = []
    hits = np.zeros(hole.shape, np.int16)
    total = np.zeros_like(frame, np.float32)
    weight = np.zeros(hole.shape, np.float32)
    for shift in (-8, 8, -15, 15, -23, 23, -31, 31, -38, 38):
        donor = index + shift
        if not 0 <= donor < len(frames):
            continue
        measurement = motion_map(gray, masks, index, donor, features)
        if measurement is None:
            continue
        matrix, count, residual = measurement
        field = grid @ matrix[:, :2].T + matrix[:, 2]
        xmap, ymap = (np.ascontiguousarray(field[..., i], dtype=np.float32) for i in range(2))
        clean = cv2.resize((~masks[donor]).astype(np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        valid = cv2.remap(clean, xmap, ymap, cv2.INTER_NEAREST) > 0
        valid &= hole
        if not np.any(valid):
            continue
        image = cv2.remap(frames[donor], xmap, ymap, cv2.INTER_LINEAR)
        # The background is non-rigid in this H3 shot. Do not borrow sea
        # pixels into concrete or asphalt even if a sparse fit found inliers
        # elsewhere. The same frame's visible strata remain the fallback.
        difference = np.abs(image.astype(np.int16)-predicted).mean(axis=2)
        valid &= difference <= 19.
        if not np.any(valid):
            continue
        score = float(1/(1 + abs(shift)*.11 + residual))
        weight[valid] += score
        total[valid] += score*image[valid]
        hits[valid] += 1
        candidates.append({"source_frame": int(donor), "inliers": count, "p80_native_px": round(residual, 3),
                           "disocclusion_pixels_covered": int(valid.sum())})
    supplied = hits > 0
    blended = total[supplied] / weight[supplied, None]
    predicted[supplied] = np.rint(.56*blended + .44*predicted[supplied]).astype(np.uint8)
    return predicted, supplied, candidates, plane_facts


def load_geometry():
    track = json.loads(TRACK.read_text())
    match = json.loads(WHITE_FIT.read_text())
    meta = json.loads((HERE.parent / "fresh100/structure-evidence/master-structure.json").read_text())
    if (digest(MASTER) != MASTER_SHA or digest(SIZED) != SIZED_SHA or digest(SOURCE_SHAPE) != meta["mask_sha256"]
            or digest(TRACK) != match["wheel_trace_sha256"] or digest(WHEEL_MATTES) != track["mattes_sha256"]
            or {track["source_sha256"], match["mother_sha256"], meta["h3_master_sha256"]} != {MASTER_SHA}):
        raise ValueError("Moved or mismatched source materials")
    camera = match["targets"]["sedan"]["road_first"]["tracks"]
    rotations = Rotation.from_rotvec(np.array([r["pose"][:3] for r in camera]))
    angle = np.degrees((rotations[ANCHOR].inv() * rotations).magnitude())
    ready = [d <= MAX_PROXY_VIEW_DEGREES and all(r["gates"].values()) for d, r in zip(angle, camera, strict=True)]
    start = ANCHOR
    while start and ready[start-1]:
        start -= 1
    stop = ANCHOR
    while stop+1 < len(ready) and ready[stop+1]:
        stop += 1
    with np.load(SOURCE_SHAPE, allow_pickle=False) as src:
        masks_native = src["car"].astype(bool)
    with np.load(WHEEL_MATTES, allow_pickle=False) as masks:
        rim_alpha = masks["alpha"][start:stop+1]
        contact = masks["contact"][start:stop+1].astype(bool)
    return track["frames"], angle, range(start, stop+1), masks_native, rim_alpha, contact


def load_reference():
    f = REF_DIR / "reference.png"
    receipt = json.loads((REF_DIR / "receipt.json").read_text())
    if (receipt["master_sha256"] != MASTER_SHA or not receipt["completed"] or receipt["provider"] != "ModelArts"
            or receipt["anchor_frame"] != ANCHOR or digest(f) != receipt["reference_png_sha256"]):
        raise ValueError("Expected the frozen genuine H3 sedan reference")
    raw = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
    if raw.shape != (REF_SIZE[1], REF_SIZE[0], 3):
        raise ValueError("Reference size mismatch")
    large = np.zeros((REF_SIZE[1]*4, REF_SIZE[0]*4), np.uint8)
    cv2.fillPoly(large, [np.rint(REF_SILHOUETTE*4).astype(np.int32)], 255)
    shape = cv2.resize(large, REF_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)/255
    opacity = cv2.GaussianBlur(shape, (0, 0), .55)
    return raw, opacity, receipt


def composite(frame, rgb, opacity, old_car, rim, contacts, background):
    # Only change the pixels needed to erase the old shell and lay the new one.
    # These masks are kept outside the core rim and contact/shadow guards.
    body = dilation(old_car, 5)
    hole = body & (opacity < .96) & ~contacts
    feather = cv2.GaussianBlur(body.astype(np.float32), (0, 0), .8) * body
    plate = frame + feather[..., None] * (background.astype(np.float32) - frame)
    candidate = plate + (rgb-plate)*opacity[..., None]
    wheel_blend = np.clip(rim*1.43, 0, 1)
    guard = (wheel_blend >= .999) | contacts
    weight = np.where(contacts, 1., wheel_blend)
    candidate = candidate + (frame-candidate)*weight[..., None]
    candidate = np.rint(np.clip(candidate, 0, 255)).astype(np.uint8)
    outside = ~(body | (opacity > 0))
    if np.any(candidate[guard] != frame[guard]) or np.any(candidate[outside] != frame[outside]):
        raise AssertionError("Changed a protected source pixel")
    return candidate, hole, guard, outside


def write_clip(folder, name, rgb):
    file = folder / name
    command = ["ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "3", "-crf", "16", "-pix_fmt", "yuv420p", str(file)]
    subprocess.run(command, input=np.stack(rgb).tobytes(), check=True, timeout=30)
    return file


def bbox(mask):
    r, c = np.where(mask)
    return int(c.min()), int(r.min()), int(c.max()+1), int(r.max()+1)


def iou(left, right):
    return float(np.count_nonzero(left & right) / max(np.count_nonzero(left | right), 1))


def evidence(path, source, similarity, ground, candidate, indices, rows, ref, cutout, white):
    canvas = Image.new("RGB", (1518, 1092), "#142837")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(FONT, 27)
    small = ImageFont.truetype(FONT, 17)
    draw.text((14, 10), "四门轿车早段跟踪 · 原 H3 参考的局部条件试跑", fill="white", font=heading)
    opened = Image.fromarray(ref.astype(np.uint8))
    clean = Image.fromarray(np.rint(ref*cutout[..., None] + 30*(1-cutout[..., None])).astype(np.uint8))
    for j, (item, text) in enumerate(((opened, "真实 H3 参考 · 未配准"), (clean, "轮廓提取 · 沿用同一参考"),
                                     (white, "同秒白模 · 车身边界对照"))):
        x = 14 + 493*j
        draw.text((x, 48), text, fill="#d5e2eb", font=small)
        canvas.paste(item.resize((310, 207)), (x, 76))
    for i, frame in enumerate((indices[0], ANCHOR, indices[len(indices)//2+6], indices[-1])):
        k = indices.index(frame)
        record = rows[k]
        bounds = (max(0, min(record["original_shell_box"][0], record["ground_variant_box"][0])-14),
                  max(0, min(record["original_shell_box"][1], record["ground_variant_box"][1])-17),
                  min(WIDTH, max(record["original_shell_box"][2], record["ground_variant_box"][2])+21),
                  min(HEIGHT, max(record["original_shell_box"][3], record["ground_variant_box"][3])+24))
        for j, (item, label) in enumerate(((source[k], "原 H3 母版"), (similarity[k], "双轮心等比"),
                                           (ground[k], "双轮接地"), (candidate[k], "接地加白模外形"))):
            x = 14 + 377*j
            y = 306 + i*187
            crop = Image.fromarray(item).crop(bounds)
            crop.thumbnail((361, 151), Image.Resampling.LANCZOS)
            draw.text((x, y), f"{frame/FPS:.2f} 秒 · {label}", fill="white", font=small)
            canvas.paste(crop, (x, y+26))
    canvas.save(path, quality=94, subsampling=0)


def latent_controls(out, frames, interval, composited, locks, receipt):
    guide = frames.copy()
    matte = np.zeros(guide.shape[:-1], np.float32)
    lock = np.zeros(matte.shape, np.uint8)
    for j, f in enumerate(interval):
        weight = min(1., (j+1)/4., (len(interval)-j)/4.)
        before = frames[f].astype(np.float32)
        guide[f] = np.rint(before + (composited[j].astype(np.float32)-before)*weight).astype(np.uint8)
        matte[f] = np.any(guide[f] != frames[f], axis=2)*weight
        lock[f] = locks[j]
    if np.any(lock & (matte>0)) or not np.array_equal(guide[matte == 0], frames[matte == 0]):
        raise AssertionError("Staged VAE controls escaped the intended scope")
    package = out/"controls.npz"
    np.savez_compressed(package, guide=guide, matte=matte, guard_rims_and_contacts=lock,
                        guard_outside=matte == 0)
    facts = {"scope": "Full time base, shot f24–48 only, four-frame transition weights. This file is an input for VAE testing.",
             "source_sha256": MASTER_SHA, "sized_source_sha256": SIZED_SHA,
             "controls_sha256": digest(package), "reference_png_sha256": receipt["reference_png_sha256"],
             "supported_frame_ids": [interval.start, interval.stop-1], "format": "RGB24, 576×384, 144 frames",
             "vae_and_hypit_were_never_run_for_this_artifact": True}
    (out/"control.json").write_text(json.dumps(facts, indent=2)+"\n")


def run(out, artifacts, stage_controls):
    cv2.setNumThreads(3)
    poses, angles, interval, native_masks, rims, shadow = load_geometry()
    frames = read_source()
    ref, texture_alpha, receipt = load_reference()
    opacity_premultiplied = ref*texture_alpha[..., None]
    gray = small_gray(frames)
    search_masks = [dilation(m, 13) for m in native_masks]
    xx, yy = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    grid = np.stack((xx, yy), axis=-1)
    original, scaled, grounded, matched, rows, masks, locks = [], [], [], [], [], [], []
    registered_poses = json.loads(WHITE_FIT.read_text())["targets"]["sedan"]["road_first"]["tracks"]
    cloud, _, _, _ = target_geometry("sedan")
    reference_profile = profile(REF_SILHOUETTE, REF_RIMS, REF_GROUND)
    white_fit = RUNTIME / "replacement-model-geometry/early-sedan"
    white_alpha = cv2.resize(np.asarray(Image.open(white_fit / "white-matte.png").convert("L")),
                             (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST) > 127
    white_image = Image.open(white_fit / "white-anchor.png").convert("RGB")
    for j, f in enumerate(interval):
        frame = frames[f]
        old = cv2.resize(native_masks[f].astype(np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST) > 0
        rims_xy = np.float32([poses[f][w]["center"] for w in ("rear", "front")])
        feet_xy = np.float32([poses[f][w]["tire_contact"] for w in ("rear", "front")])
        camera = np.array(registered_poses[f]["pose"])
        white_cloud = project_white(cloud, camera, 490).astype(np.float32)
        target_profile = profile(white_cloud, rims_xy, feet_xy)
        for range_min, range_max in (target_profile, reference_profile):
            if not range_min[0] < -.10 or not range_max[0] > 1.10 or not range_min[1] < -.50:
                raise ValueError("The registered car no longer extends over both wheels or to the roof")
        raw_scaled, alpha_scaled, miss_scaled = deform_reference(opacity_premultiplied, texture_alpha, grid, rims_xy, feet_xy, "similarity")
        raw_ground, alpha_ground, miss_ground = deform_reference(opacity_premultiplied, texture_alpha, grid, rims_xy, feet_xy, "ground")
        raw_matched, alpha_matched, miss_matched = deform_reference(
            opacity_premultiplied, texture_alpha, grid, rims_xy, feet_xy, "body", target_profile, reference_profile
        )
        # A common plate removes the old shell, even underneath the proposed
        # new car. A small hole around an edge leaks the adjacent old shell.
        base, source_backing, used, plane_facts = clean_background(frames, gray, search_masks, f, dilation(old, 15), grid)
        scaled_frame, _scaled_holes, _, _ = composite(frame, raw_scaled, alpha_scaled, old, rims[j], shadow[j], base)
        ground_frame, _ground_holes, _, _ = composite(frame, raw_ground, alpha_ground, old, rims[j], shadow[j], base)
        matched_frame, holes_now, guards, outside = composite(frame, raw_matched, alpha_matched, old, rims[j], shadow[j], base)
        shape = alpha_matched > .5
        body_only = holes_now & ~shape
        y, x = np.nonzero(shape)
        if not len(y):
            raise RuntimeError("Edited reference went entirely beyond the viewport")
        visible_rims = (rims[j] > .29)
        rows.append({
            "frame": f, "seconds": round(f/FPS, 6), "same_white_camera_angle_relative_to_f31_degrees": round(float(angles[f]), 3),
            "original_shell_box": bbox(old), "ground_variant_box": bbox(shape),
            "ground_variant_min_distance_to_frame_edge_px": int(min(x.min(), WIDTH-x.max()-1, y.min(), HEIGHT-y.max()-1)),
            "original_core_rim_area_covered_by_new_silhouette_fraction": round(float((visible_rims & shape).sum()/max(visible_rims.sum(), 1)), 5),
            "both_center_constraints_fit_by_design": True,
            "contact_registration_error_similarity_in_fit_px": miss_scaled.round(3).tolist(),
            "contact_registration_error_ground_in_fit_px": miss_ground.round(3).tolist(),
            "contact_registration_error_body_in_fit_px": miss_matched.round(3).tolist(),
            "uncovered_original_shell_and_soft_edge_pixels": int(body_only.sum()),
            "covered_by_registered_original_scene_pixels": int((source_backing & body_only).sum()),
            "background_only_frames_used": used,
            "depth_stratified_background_current_frame": plane_facts,
            "unmodified_protected_rim_and_road_contact_pixels": int(guards.sum()),
            "changed_outside_body_union_pixels": int(np.count_nonzero(np.any(matched_frame != frame, axis=2) & outside)),
            **({"white_silhouette_iou_similarity": round(iou(white_alpha, alpha_scaled > .5), 4),
                "white_silhouette_iou_ground": round(iou(white_alpha, alpha_ground > .5), 4),
                "white_silhouette_iou_body": round(iou(white_alpha, shape), 4)} if f == ANCHOR else {}),
        })
        original.append(frame)
        scaled.append(scaled_frame)
        grounded.append(ground_frame)
        matched.append(matched_frame)
        masks.append(shape)
        locks.append(guards)
    out.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    photos = artifacts / "same-time-registration.jpg"
    evidence(photos, original, scaled, grounded, matched, list(interval), rows, ref, texture_alpha, white_image)
    videos = {}
    for name, rgb in (("master-early", original), ("similarity-early", scaled), ("ground-early", grounded),
                      ("registered-guide-early", matched)):
        file = write_clip(out, name+".mp4", rgb)
        videos[name] = {"file": file.name, "sha256": digest(file)}
    if stage_controls:
        latent_controls(out, frames, interval, matched, locks, receipt)
    shifts = []
    for before, after in zip(masks[:-1], masks[1:], strict=True):
        a = cv2.moments(before.astype(np.uint8))
        b = cv2.moments(after.astype(np.uint8))
        prev = np.array([a["m10"]/a["m00"], a["m01"]/a["m00"]])
        nxt = np.array([b["m10"]/b["m00"], b["m01"]/b["m00"]])
        shifts.append(nxt-prev)
    temporal = np.linalg.norm(np.diff(np.stack(shifts), axis=0), axis=1)
    total_hole = sum(item["uncovered_original_shell_and_soft_edge_pixels"] for item in rows)
    source_hole = sum(item["covered_by_registered_original_scene_pixels"] for item in rows)
    min_rim = min(item["original_core_rim_area_covered_by_new_silhouette_fraction"] for item in rows)
    proof = {
        "scope": "CPU-only short geometrical guide from one real original-H3 still; no new VAE or Hypit output",
        "render_grid": [WIDTH, HEIGHT, FPS], "frames_inclusive": [interval.start, interval.stop-1],
        "duration_s": round(len(interval)/FPS, 6), "guide_frames": len(interval), "original_master_sha256": MASTER_SHA,
        "sized_master_sha256": SIZED_SHA, "modelarts_reference_prompt_id": receipt["prompt_id"],
        "reference_png_sha256": receipt["reference_png_sha256"], "reference_frame": ANCHOR,
        "native_reference_rim_xy": REF_RIMS.tolist(), "native_reference_ground_xy": REF_GROUND.tolist(),
        "reference_annotation_uncertainty_native_px_estimate": 2.5,
        "proxy_angle_limit_degrees": MAX_PROXY_VIEW_DEGREES, "max_actual_used_proxy_angle_deg": max(r["same_white_camera_angle_relative_to_f31_degrees"] for r in rows),
        "contact_and_center_points_are_fitting_inputs": True,
        "maximum_contact_residual_similarity_workgrid_px": max(max(r["contact_registration_error_similarity_in_fit_px"]) for r in rows),
        "maximum_contact_residual_ground_workgrid_px": max(max(r["contact_registration_error_ground_in_fit_px"]) for r in rows),
        "maximum_contact_residual_body_workgrid_px": max(max(r["contact_registration_error_body_in_fit_px"]) for r in rows),
        "body_profile_fit_uses_only_min_and_max_extent_in_wheel_coordinates": True,
        "body_mask_centroid_step_change_p95_workgrid_px": round(float(np.percentile(temporal, 95)), 4),
        "lowest_rim_overlap_with_new_silhouette_fraction": min_rim,
        "revealed_body_pixels_with_temporal_original_scene_source_fraction": round(source_hole/max(total_hole, 1), 5),
        "outside_body_union_modified_px": sum(r["changed_outside_body_union_pixels"] for r in rows),
        "all_original_core_rim_and_contact_guards_exact_before_video_compression": True,
        "modelarts_new_calls": 0, "hypit_new_calls": 0, "videos": videos, "rows": rows,
    }
    (artifacts/"early-registration.json").write_text(json.dumps(proof, indent=2)+"\n")
    print(json.dumps({k: v for k, v in proof.items() if k not in ("rows", "videos")}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=RUNTIME / "replacement-model-multiview")
    cli.add_argument("--artifacts", type=Path, default=HERE / "evidence")
    cli.add_argument("--stage-controls", action="store_true")
    run(**vars(cli.parse_args()))
