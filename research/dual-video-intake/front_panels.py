"""Retake the visible painted front assembly on the frozen external MP4."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RETAKE = runpy.run_path(str(HERE / "retake.py"))
CASE = RETAKE["CASE"]
FOREST, PAINT, DELIVERY = (CASE[k] for k in ("forest", "paint", "delivery"))
ROOT = CASE["ROOT"]
WORK = ROOT / ".runtime/dual-intake-panels"
BEFORE = HERE / "media/external-retake-latent.mp4"
SOURCE = CASE["MASTER"]["external"]
ANCHORS = HERE / "external-panel-landmarks.json"
WIDTH, HEIGHT, FRAMES = 768, 512, 144
SCALE = 2
LUMA = FOREST.LUMA

# The two outer front bumper cheeks are painted. The continuous dark intake
# aperture and lower splitter are kept from the plate.
EXTERIOR = np.array([
    (.016, .45), (.033, .26), (.094, .117), (.166, -.105), (.220, -.11),
    (.308, -.047), (.400, .019), (.560, .022), (.680, -.02), (.771, -.114),
    (.839, -.099), (.894, .053), (.957, .205), (.981, .33), (.992, .62),
    (.988, 1.22), (.982, 1.60), (.966, 1.85), (.930, 2.02), (.842, 2.02),
    (.784, 1.94), (.738, 1.83), (.29, 1.83), (.22, 1.99), (.127, 2.03),
    (.073, 1.92), (.042, 1.79), (.027, 1.55), (.018, 1.28), (.013, .82),
], np.float32)
INTAKE = np.array([
    (.112, .98), (.176, 1.08), (.275, 1.126), (.408, 1.14), (.58, 1.14),
    (.710, 1.10), (.844, .995), (.898, .91), (.921, 1.09), (.951, 1.54),
    (.963, 1.73), (.936, 1.91), (.889, 2.04), (.827, 2.055),
    (.752, 1.86), (.676, 1.76), (.316, 1.76), (.25, 1.92), (.197, 2.08),
    (.108, 2.05), (.065, 1.90), (.052, 1.77), (.072, 1.48), (.092, 1.15),
], np.float32)
LENS = np.array([
    (-.82, -.91), (-.48, -.86), (.01, -.62), (.58, -.25), (.73, .04),
    (.46, .45), (.03, .65), (-.31, .53), (-.65, .20), (-.82, -.35),
], np.float32)


def read(path, width=WIDTH, height=HEIGHT, scale=False):
    options = ("-vf", f"scale={width}:{height}:flags=lanczos") if scale else ()
    raw = CASE["call"](CASE["FFMPEG"], "-nostdin", "-v", "error", "-i", path, "-an",
                        *options, "-frames:v", FRAMES, "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    return np.frombuffer(raw, np.uint8).reshape(FRAMES, height, width, 3)


def polygon(shape, vertices):
    binary = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(binary, [np.rint(vertices * SCALE).astype(np.int32)], 1)
    return binary


def fresher_lamp(frame, cx, cy):
    """Recover the emitter center around the marking using local bright pixels."""
    x, y = round(cx * SCALE), round(cy * SCALE)
    rad_x, rad_y = 19, 12
    tile = frame[y-rad_y:y+rad_y+1, x-rad_x:x+rad_x+1].astype(np.float32) @ LUMA
    yy, xx = np.mgrid[-rad_y:rad_y+1, -rad_x:rad_x+1]
    threshold = max(154., float(np.percentile(tile, 93)) - 12.)
    support = np.maximum(tile - threshold, 0.) * np.exp(-.5 * ((xx / 10.)**2 + (yy / 7.)**2))
    mass = float(support.sum())
    if mass < 40.:
        return np.array([cx, cy], np.float32)
    return np.array([(x + (support * xx).sum() / mass) / SCALE,
                     (y + (support * yy).sum() / mass) / SCALE], np.float32)


def landmark_tracks(source):
    anchors = PAINT.load(ANCHORS)["anchors"]
    t = np.asarray(list(anchors), dtype=int)
    a = np.asarray(list(anchors.values()), dtype=np.float32)
    base = np.stack([np.interp(np.arange(FRAMES), t, col) for col in a.T], axis=1)
    for frame, row in zip(source, base, strict=True):
        left, right = [fresher_lamp(frame, *row[i:i+2]) for i in (6, 8)]
        observed = (left + right) * .5
        expected = (row[6:8] + row[8:10]) * .5
        # Constrain silhouette motion so changes in lamp glare cannot move the car mask.
        dx, dy = np.clip(observed - expected, (-3., -3.), (3., 3.))
        row[:2] += dx
        row[2:6] += dy
        row[6:10] = np.concatenate((left, right))
        row[10:12] += (dx, dy)
    preview = np.stack([cv2.resize(frame, (384, 256), interpolation=cv2.INTER_AREA) for frame in source])
    base[:, 10:12] = RETAKE["tracked_badges"](preview, base[:, 10:12])
    return base


def masks(source):
    track = landmark_tracks(source)
    bounds = source.shape[1:3]
    alphas, lamps, badges, intakes, parts = [], [], [], [], []
    for row in track:
        left, right, top, front, lower, skirt, lx, ly, rx, ry, bx, by = row
        width = right - left

        def triangles(coords):
            points = coords.copy()
            points[:, 0] = left + points[:, 0] * width
            points[:, 1] = np.interp(points[:, 1], [-.5, 0., 1., 2., 2.2],
                                     [top - .5 * (front-top), top, front, lower, skirt - 1.])
            return polygon(bounds, points)

        shell = triangles(EXTERIOR)
        intake = triangles(INTAKE)
        left_lens = polygon(bounds, LENS * [10.25, 9.0] + [lx, ly])
        right_lens = polygon(bounds, LENS * [-10.25, 9.0] + [rx, ry])
        optics = cv2.dilate(left_lens | right_lens, np.ones((3, 3), np.uint8))
        emblem = np.zeros(bounds, dtype=np.uint8)
        cv2.ellipse(emblem, (round(bx*SCALE), round(by*SCALE)), (5, 4), 0, 0, 360, 1, -1)
        visible = shell & ~(intake | optics | emblem)
        border = cv2.distanceTransform(visible, cv2.DIST_L2, 5)
        alpha = FOREST.smooth(border, 1.15, 4.0)
        part_areas = (
            triangles(np.array([[.20,.08],[.80,.08],[.74,.90],[.26,.90]], np.float32)),
            triangles(np.array([[.035,.22],[.245,.16],[.27,1.15],[.055,1.16]], np.float32)),
            triangles(np.array([[.75,.16],[.964,.21],[.95,1.17],[.73,1.17]], np.float32)),
            triangles(np.array([[.014,.96],[.15,.96],[.10,1.90],[.021,1.90]], np.float32)),
            triangles(np.array([[.85,.89],[.993,.87],[.982,1.89],[.90,1.90]], np.float32)),
        )
        parts.append(np.stack([(area > 0) & (alpha >= .83) for area in part_areas]))
        alphas.append(alpha)
        lamps.append(optics > 0)
        badges.append(emblem > 0)
        intakes.append(intake > 0)
    return tuple(np.stack(v) for v in (alphas, lamps, badges, intakes, parts))


def material(source, alpha):
    """Build a dark red pigmented base with the photographed highlights above it."""
    levels = np.arange(256, dtype=np.float32) / 255.
    lut = np.where(levels <= .04045, levels / 12.92, ((levels + .055) / 1.055) ** 2.4)
    pigment = np.array([.98, .058, .093], np.float32)
    target = np.empty_like(source)
    for i, (frame, matte) in enumerate(zip(source, alpha, strict=True)):
        linear = lut[frame]
        y = linear @ LUMA
        weight = cv2.GaussianBlur(matte, (0, 0), 5.4)
        ambient = np.divide(cv2.GaussianBlur(y * matte, (0, 0), 5.4), weight,
                            out=y.copy(), where=weight > .06)
        ridge = FOREST.smooth((y - ambient) / (.012 + .37 * ambient), .14, .96)
        clear = .09 + .31 * FOREST.smooth(y, .087, .35) + .43 * ridge
        clear = np.minimum(clear, .83)
        shade = 1.48 * y ** .92
        # The source provides the intensity and tint of real local glints.
        red_material = shade[..., None] * pigment
        combined = (1. - clear[..., None]) * red_material + clear[..., None] * linear
        rgb = np.where(combined <= .0031308, combined * 12.92,
                       1.055 * np.maximum(combined, 0.) ** (1. / 2.4) - .055)
        target[i] = np.rint(np.clip(frame + matte[..., None] * (255. * rgb - frame), 0, 255))
    return target


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    source_clip = WORK / "source.mp4"
    old_normalized = RETAKE["EXTERNAL"] / "source.mp4"
    CASE["call"](
        CASE["FFMPEG"], "-nostdin", "-v", "error", "-y", "-ss", 12, "-i", SOURCE,
        "-i", old_normalized, "-t", "6", "-map", "0:v:0", "-map", "1:a:0",
        "-vf", "fps=24,scale=768:432:flags=lanczos,pad=768:512:0:40",
        "-c:v", "libx264", "-qp", 0, "-threads", 2, "-pix_fmt", "yuv420p", "-c:a", "copy", source_clip)
    for folder in ("neutral-encode", "neutral-decode"):
        shutil.copytree(RETAKE["EXTERNAL"] / folder, WORK / folder, dirs_exist_ok=True)
    source = read(source_clip)
    alpha, lamps, badges, intakes, parts = masks(source)
    guide = material(source, alpha)
    if not np.array_equal(source[alpha == 0], guide[alpha == 0]):
        raise ValueError("Material reference escaped the visible painted envelope.")
    np.savez_compressed(WORK / "scope.npz", alpha=alpha.astype(np.float16), lamps=lamps,
                        badges=badges, intakes=intakes, parts=parts)
    rgb_smaller = np.stack([cv2.resize(frame, (384, 256), interpolation=cv2.INTER_AREA) for frame in guide])
    FOREST.cropped_input(WORK / "guide.mp4", rgb_smaller)
    preview(source, guide, alpha)


def preview(source, guide, alpha):
    frames = (0, 32, 72, 92, 108, 116, 124, 141)
    zoom = (196, 155, 572, 342)
    w, h = 376, 187
    canvas = Image.new("RGB", (w*3, (h+23)*len(frames)), "#102531")
    draw = ImageDraw.Draw(canvas)
    for i, index in enumerate(frames):
        image = source[index].astype(np.float32)
        overlay = np.rint(image + alpha[index, ..., None] * .40 *
                          (np.array([0, 220, 90], np.float32) - image)).astype(np.uint8)
        for j, (label, item) in enumerate(zip(("Original", "Paint envelope", "Material reference"),
                                               (source[index], overlay, guide[index]), strict=True)):
            y = i * (h+23)
            canvas.paste(Image.fromarray(item).crop(zoom), (w*j, y+23))
            draw.text((w*j+6, y+4), f"{label}  {index / 24:.2f} s", fill="white")
    canvas.save(WORK / "preview.jpg", quality=93)


def native(work=WORK):
    n, n_receipt = CASE["job"](work, "neutral-encode", "encode", RETAKE["EXTERNAL"] / "neutral.mp4")
    t, _ = CASE["job"](work, "guide-encode", "encode", work / "guide.mp4")
    FOREST.OUT = work
    if n_receipt["latent_shape"] != [1, 24, 47, 8, 12]:
        raise ValueError("Unexpected neutral original H3 latent.")
    with np.load(work / "scope.npz", allow_pickle=False) as archive:
        smaller = np.stack([cv2.resize(row.astype(np.float32), (384, 256), interpolation=cv2.INTER_AREA)
                            for row in archive["alpha"]])
    edited, rank = FOREST.fit_code(n, t, FOREST.cut(smaller, pad=True))
    PAINT.save(work / "rank3.json", rank)
    CASE["job"](work, "edited-decode", "decode", edited)


def chroma(values):
    return values - (values @ LUMA)[..., None]


def native_color(delta):
    up = cv2.resize(delta, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    return chroma(up)


def compose(source, guide, alpha, differences, light_reference=None):
    strengths = []
    for frame, target, matte, delta in zip(source, guide, alpha, differences, strict=True):
        expected = chroma(target.astype(np.float32) - frame)
        denominator = np.sum(expected ** 2, axis=-1)
        reliable = (matte > .9) & (denominator > 24 ** 2)
        direction = np.sum(native_color(delta) * expected, axis=-1)
        strengths.append(float(np.median((direction / np.maximum(denominator, 1.))[reliable])))
    gain = float(np.clip(.82 / max(float(np.median(strengths)), .35), .80, 1.7))
    out = np.empty_like(source)
    ablation = np.empty_like(source)
    for i, (frame, target, matte, delta) in enumerate(zip(source, guide, alpha, differences, strict=True)):
        base = frame.astype(np.float32)
        edit = target.astype(np.float32) - base
        target_color = chroma(edit)
        proposed = native_color(delta)
        wanted = np.linalg.norm(target_color, axis=-1)
        dot = np.sum(proposed * target_color, axis=-1)
        parallel = np.clip(dot / np.maximum(wanted ** 2, 1.), 0., 1.55)
        aligned = parallel[..., None] * target_color
        orthogonal = proposed - aligned
        orthogonal *= np.minimum(1., .20 * wanted / np.maximum(np.linalg.norm(orthogonal, axis=-1), 1.))[..., None]
        measured = .55 * gain * (aligned + orthogonal) * matte[..., None]
        light_delta = edit if light_reference is None else light_reference[i].astype(np.float32) - base
        luma_delta = light_delta @ LUMA
        residual = .62 * target_color
        color = measured + residual
        amplitude = np.linalg.norm(color, axis=-1)
        color *= np.minimum(1., (1.11 * wanted + 1.) / np.maximum(amplitude, 1.))[..., None]
        out[i] = np.rint(np.clip(base + luma_delta[..., None] + color, 0, 255))
        ablation[i] = np.rint(np.clip(base + luma_delta[..., None] + residual, 0, 255))
    if not np.array_equal(out[alpha == 0], source[alpha == 0]):
        raise ValueError("Applied latent chroma outside the approved paint envelope.")
    return out, ablation, gain


def deliver(images, work=WORK, filename="external-front-panels-latent.mp4", before=BEFORE):
    folder = work / "hypit-panel-delivery"
    folder.mkdir()
    env, _ = FOREST.present.encoder(folder, 0)
    ffmpeg = shutil.which("ffmpeg", path=env["PATH"])
    ffprobe = CASE["FFPROBE"]
    interchange = folder / "painted-rgb.mp4"
    CASE["call"](CASE["FFMPEG"], "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-", "-an",
                 "-c:v", "libx264rgb", "-crf", "0", "-threads", "2", "-preset", "fast", interchange,
                 data=images.tobytes())
    project = folder / "project"
    DELIVERY.write_project(project, ffmpeg, ffprobe, 1)
    DELIVERY.stage(project, "variant", interchange)
    try:
        build, artifacts = DELIVERY.build(project, "front-panels", ["variant"], 24, FRAMES)
    finally:
        CASE["call"](DELIVERY.HYPIT, "runtime", "down", project / "runtime.json", "--project", project)
    audio, audio_proof = DELIVERY.prepare_audio(CASE["FFMPEG"], ffprobe, folder, work / "source.mp4",
                                                FRAMES * 2000)
    path = work / filename
    encoded, _ = DELIVERY.delivery_file(CASE["FFMPEG"], ffprobe, artifacts["variant"], audio,
                                          path, WIDTH, HEIGHT, 24, FRAMES, audio_proof)
    if DELIVERY.pcm(CASE["FFMPEG"], path) != DELIVERY.pcm(CASE["FFMPEG"], before):
        raise ValueError("Final protected audio differs from the preceding version.")
    return path, build | encoded | {"audio": audio_proof}


def p(values, percentile):
    return round(float(np.percentile(values, percentile)), 5)


def audit(source, before, after, no_latent, alpha, lamps, badges, intakes, parts):
    keys = ("hood", "left_fender", "right_fender", "left_bumper", "right_bumper")
    roi = {k: {"before": [], "after": [], "no_latent": [], "area": []} for k in keys}
    secure = {k: [] for k in ("lamps", "badges", "intakes")}
    y_values = {"source": [], "before": [], "after": []}
    highpass, shadow_texture = [], []
    panel_y = {key: {"source": [], "after": []} for key in keys}
    for i in range(FRAMES):
        original, old, current, ablated = (values[i].astype(np.float32)
                                           for values in (source, before, after, no_latent))
        original_y, before_y, current_y = (pixels @ LUMA for pixels in (original, old, current))
        core = alpha[i] >= .85
        for k, matte in zip(keys, parts[i], strict=True):
            record = roi[k]
            record["area"].append(int(matte.sum()))
            for name, pixels in (("before", old), ("after", current), ("no_latent", ablated)):
                color = (pixels - original)[matte]
                red = color[:, 0] - .5 * (color[:, 1] + color[:, 2])
                record[name].append(float(np.median(red)) if len(red) else 0.)
            panel_y[k]["source"].append(float(np.median(original_y[matte])) if matte.any() else 0.)
            panel_y[k]["after"].append(float(np.median(current_y[matte])) if matte.any() else 0.)
        for k, locked in zip(secure, (lamps[i], badges[i], intakes[i]), strict=True):
            secure[k].append(float(np.abs(current - original)[locked].mean()))
        for k, level in zip(y_values, (original_y, before_y, current_y), strict=True):
            y_values[k].append(round(float(np.median(level[core])), 4))
        a, b = (level - cv2.GaussianBlur(level, (0, 0), 2.5) for level in (original_y, current_y))
        match = float(np.corrcoef(a[core], b[core])[0, 1])
        highpass.append(match)
        if i >= 112:
            shadow_texture.append(match)
    by_panel = {
        key: {name + "_p50": p(values, 50) for name, values in record.items()}
        | {"after_p10": p(record["after"], 10),
           "colored_frames": sum(x >= 15. for x in record["after"]),
           "luma_trend_r": round(float(np.corrcoef(panel_y[key]["source"], panel_y[key]["after"])[0, 1]), 5)}
        for key, record in roi.items()
    }
    delta = np.diff(y_values["source"])
    shot = {
        "source_luma_p50_by_frame": y_values["source"],
        "before_luma_p50_by_frame": y_values["before"],
        "after_luma_p50_by_frame": y_values["after"],
        "largest_luma_drop_frame": int(np.argmin(delta)) + 1,
        "luma_trend_r": round(float(np.corrcoef(y_values["source"], y_values["after"])[0, 1]), 5),
        "luma_texture_r_p50": p(highpass, 50),
        "shadow_luma_texture_r_p50": p(shadow_texture, 50),
    }
    return {"panels": by_panel, "protected_rgb_mae_p95": {k: p(v, 95) for k, v in secure.items()},
            "lighting": shot}


def comparison(source, before, after, light):
    zoom = (197, 153, 570, 355)
    w, h = 373, 202
    stamps = (18, 72, 106, 116, 124, 141)
    board = Image.new("RGB", (w * 3, (h + 26) * len(stamps)), "#102531")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=15)
    for i, index in enumerate(stamps):
        for j, (name, sequence) in enumerate(zip(("Original", "Before", "Panel retake"),
                                                 (source, before, after), strict=True)):
            y = i * (h + 26)
            tile = Image.fromarray(sequence[index]).crop(zoom)
            board.paste(tile, (j * w, y + 26))
            draw.text((j * w + 7, y + 5), f"{name}  {index / 24:.2f} s", fill="white", font=font)
    board.save(WORK / "external-panel-detail.jpg", quality=95)

    # The frame-wise source and retake luma traces share one scale.
    panel = Image.new("RGB", (1120, 290), "#102531")
    draw = ImageDraw.Draw(panel)
    top, bottom = 55, 234
    left, right = 62, 1070
    before_line = light["before_luma_p50_by_frame"]
    curves = (("Source", light["source_luma_p50_by_frame"], "#89c9f9"),
              ("Before", before_line, "#ffbb67"),
              ("Panel retake", light["after_luma_p50_by_frame"], "#fa5a7a"))
    span = max(max(trace) for _, trace, _ in curves)
    for j, (title, trace, color) in enumerate(curves):
        points = [(left + i * (right-left) / (FRAMES-1), bottom - y * (bottom-top) / span)
                  for i, y in enumerate(trace)]
        draw.line(points, fill=color, width=3)
        draw.text((left + 153*j, 13), title, fill=color, font=font)
    draw.line((left, bottom, right, bottom), fill="#afc3cc", width=2)
    for sec in range(7):
        x = left + sec * (right-left) / 6
        draw.line((x, bottom, x, bottom+5), fill="#afc3cc")
        draw.text((x - 8, bottom+12), f"{sec}s", fill="white", font=font)
    draw.text((left, 266), "Median luma inside the reviewed paint envelope, common scale", fill="white", font=font)
    panel.save(WORK / "external-shadow-trace.jpg", quality=94)


def finish():
    source = read(WORK / "source.mp4")
    before = read(BEFORE, scale=True)
    with np.load(WORK / "scope.npz", allow_pickle=False) as masks_archive:
        alpha = masks_archive["alpha"].astype(np.float32)
        lamps, badges, intakes, parts = (masks_archive[k] for k in ("lamps", "badges", "intakes", "parts"))
    guide = material(source, alpha)
    neutral = FOREST.from_cpu(WORK / "neutral-decode/hero.mp4").astype(np.float32)
    decoded = FOREST.from_cpu(WORK / "edited-decode/hero.mp4").astype(np.float32)
    native_tone = decoded - neutral
    painted, no_latent, gain = compose(source, guide, alpha, native_tone)
    path, delivery = deliver(painted)
    output = read(path)
    report = audit(source, before, output, no_latent, alpha, lamps, badges, intakes, parts)
    frames = DELIVERY.picture_frames(CASE["FFMPEG"], path, 24, FRAMES)
    comparison(source, before, output, report["lighting"])
    checks = {
        "complete_144_frame_clock": len(frames) == FRAMES,
        "five_painted_areas_in_at_least_140_frames": all(
            panel["colored_frames"] >= 140 for panel in report["panels"].values()),
        "protected_neighborhood_mae_p95_under_2_7": max(report["protected_rgb_mae_p95"].values()) <= 2.7,
        "luma_trend_r_above_0_9": report["lighting"]["luma_trend_r"] >= .9,
        "fine_shadow_texture_r_above_0_84": report["lighting"]["shadow_luma_texture_r_p50"] >= .84,
    }
    PAINT.save(WORK / "front-panels-results.json", report | {
        "checks": checks,
        "resolution": [WIDTH, HEIGHT], "fps": 24, "frames": len(frames),
        "before_sha256": FOREST.digest(BEFORE),
        "source_visual_sha256": FOREST.digest(WORK / "source.mp4"),
        "landmark_sha256": FOREST.digest(ANCHORS),
        "native_strength": gain,
        "proof": {"rank3": PAINT.load(WORK / "rank3.json"),
                  "new_vae_jobs": {k: PAINT.load(WORK / k / "receipt.json")
                                   for k in ("guide-encode", "edited-decode")},
                  "neutral_vae_reused": True, "production_denoiser_calls": 0, "new_text_tokens": 0,
                  "before_after_audio_identical": True},
        "delivery": delivery,
    })
    if not all(checks.values()):
        raise ValueError(f"Front assembly checks failed: {checks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "native", "finish"))
    {"prepare": prepare, "native": native, "finish": finish}[parser.parse_args().step]()
