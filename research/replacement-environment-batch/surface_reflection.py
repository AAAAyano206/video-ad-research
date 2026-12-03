"""Test whether a background-driven tint can reach glass and paint without losing source detail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import prepare

CHECK_FRAMES = (36, 72, 104, 134)
SENSOR = (slice(35, 125), slice(150, 530))


def lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)


def pointset(source, background, pick=None):
    if pick is None:
        left, right = source[SENSOR], background[SENSOR]
    else:
        left, right = source[pick][None], background[pick][None]
    own, new = lab(left), lab(right)
    # Both samples represent the broad upper environment. Trim the extremes
    # to exclude white light sources and black window holes in the new plate.
    samples = []
    for value in (own, new):
        region = value[(value[..., 0] > 25.) & (value[..., 0] < 88.)]
        if len(region) < 500:
            raise ValueError("A given H3 scene has too little reliable broad light in the calibrated region")
        samples.append(np.median(region[:, 1:], axis=0))
    return np.clip(samples[1] - samples[0], -22., 22.)


def semantics(frames, vehicles, body, parts, component_references, people):
    glass, coating, human, lamp_guard = [], [], [], []
    yy, xx = np.ogrid[:prepare.H, :prepare.W]
    for i, (rgb, visible) in enumerate(zip(frames, vehicles, strict=True)):
        bounds = np.array(component_references[i]["track_box"], np.float32) * 1.5
        x0, y0, x1, y1 = bounds
        u, v = (xx-x0)/(x1-x0), (yy-y0)/(y1-y0)
        cabin = parts.raster_poly(parts.component(parts.ANCHORS, 0, i), visible.shape, bounds)
        cabin &= visible
        # Retain the driver-side angular band, source pose mask and any warm
        # transmitted skin. The edit is confined to reflected blue and cyan
        # regions estimated from the mother pixels.
        keep = ((u >= .30) & (u <= .51) & (v >= .105) & (v <= .35) & cabin)
        image = rgb.astype(np.int16)
        skin = ((image[..., 0] - image[..., 2]) > 17) & ((image[..., 0] - image[..., 1]) > 8) & cabin
        driver = cv2.dilate((keep | skin | people[i]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        grid = (u, v)
        lamps = parts.raster_ellipse(parts.component(parts.ANCHORS, 3, i), grid)
        lamps |= parts.raster_ellipse(parts.component(parts.ANCHORS, 4, i), grid)
        lamps = cv2.dilate(lamps.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        inside = cv2.distanceTransform(cabin.astype(np.uint8), cv2.DIST_L2, 5)
        rgb_lab = lab(rgb)
        blue = prepare.base.ease((5. - rgb_lab[..., 2]) / 24.)
        transmission = prepare.base.ease((rgb_lab[..., 0] - 18)/24.)
        glass_scope = prepare.base.ease((inside - 1.5)/4.5) * blue * transmission
        glass_scope[driver | lamps] = 0
        curve = parts.component(parts.ANCHORS, 6, i)
        height = np.interp(u.ravel(), curve[:, 0], curve[:, 1]).reshape(u.shape)
        shoulder = prepare.base.ease((.095-np.abs(v-height-.06))/.08)
        shoulder *= (u > curve[0, 0]) & (u < curve[-1, 0]) & visible & ~cabin
        x_guard = body.tracked_guard(i, bounds, component_references[i]["wheels"], parts, xx, yy)
        shoulder[x_guard[2] | x_guard[3] | driver | lamps] = 0
        edge = cv2.distanceTransform(visible.astype(np.uint8), cv2.DIST_L2, 5)
        coat_scope = shoulder * blue * prepare.base.ease((edge - 2.) / 6.)
        glass.append(glass_scope.astype(np.float32))
        coating.append(coat_scope.astype(np.float32))
        human.append(driver)
        lamp_guard.append(lamps)
    return list(map(np.stack, (glass, coating, human, lamp_guard)))


def write_sheet(path, plain, tinted, sky):
    board = Image.new("RGB", (1240, 974), "#172835")
    text = ImageDraw.Draw(board)
    font = ImageFont.truetype(prepare.base.FONT, 25)
    small = ImageFont.truetype(prepare.base.FONT, 19)
    text.text((12, 8), "环境换了，玻璃与车漆反光是否一起变化", font=font, fill="white")
    text.text((12, 45), "RGB 引导对照，后续需用原 H3 VAE 验证。亮暗和驾驶员区域继续来自母版。", font=small, fill="#cfe6eb")
    for row, frame in enumerate(CHECK_FRAMES):
        y = 81 + row * 218
        for col, (clip, label) in enumerate(((sky, "渡轮环境结构引导"), (plain, "只换远景 · 玻璃沿用原色"),
                                           (tinted, "远景引导加表面色响应"))):
            x = 12 + col * 408
            text.text((x, y), f"{frame / 24:.2f}秒　{label}", font=small, fill="white")
            img = Image.fromarray(clip[frame])
            if col:
                img = img.crop((30, 115, 440, 295))
            img.thumbnail((393,177), Image.Resampling.LANCZOS)
            board.paste(img, (x,y+28))
    board.save(path, quality=92, subsampling=0)


def run(baseline, out, lower_field):
    cv2.setNumThreads(2)
    body = prepare.base.adapter()
    parts = body.load_module("tracked_optics", body.PARTS)
    source, _, _, caps, _, tracks_sha = prepare.master_controls(body)
    runtime = prepare.base.ROOT / ".runtime"
    with np.load(baseline / "controls.npz", allow_pickle=False) as file:
        remote_sky = file["guide"]
        backdrop = file["matte"]
        pavement = file["guard_road_barrier"]
    evidence=json.loads((baseline / "control.json").read_text())
    if (evidence["source_sha256"] != body.MASTER_SHA256
            or evidence["controls_sha256"] != body.digest(baseline / "controls.npz")):
        raise ValueError("Use the ferry guide with the exact original H3 mother.")
    optics = json.loads(body.MARKS.read_text())
    if "frame_observations" not in optics or optics["h3_master_sha256"] != body.MASTER_SHA256:
        raise ValueError("Use the existing window and body tracking on the same original H3 plate.")
    wheels = json.loads((runtime / "replacement-wheel/geometry/poses.json").read_text())
    if wheels["source_sha256"] != body.MASTER_SHA256:
        raise ValueError("Expected the same original H3 wheel trace.")
    references = [{**observation, "wheels": wheel} for observation,wheel in zip(optics["frame_observations"],wheels["frames"],strict=True)]
    with np.load(prepare.base.TRACK, allow_pickle=False) as file:
        person = np.stack([body.resize_mask(x) > 0 for x in file["person"]])
        vehicles = np.stack([body.resize_mask(x) > 0 for x in file["car"]])
    pavement &= ~vehicles
    glass, coat, driver, lamps = semantics(source, vehicles, body, parts, references, person)
    driver &= vehicles
    lamps &= vehicles
    yy, xx = np.ogrid[:prepare.H, :prepare.W]
    temperatures = []
    for i, (src, sky) in enumerate(zip(source, remote_sky, strict=True)):
        sample = None
        if lower_field:
            candidate_band = (xx >= 402) & (xx <= 566) & (yy >= caps[i][None] - 28) & (yy < caps[i][None] - 9)
            sample = candidate_band & (backdrop[i] > .9)
        try:
            value = pointset(src, sky, sample)
        except ValueError:
            value = pointset(src, sky)
        temperatures.append(value)
    temperatures = np.array(temperatures)
    temperatures = cv2.GaussianBlur(temperatures.astype(np.float32),(1,0),0,sigmaY=2.8)
    candidate, rows = np.copy(remote_sky), []
    for i, (native, shift) in enumerate(zip(source, temperatures, strict=True)):
        original_lab = lab(native)
        image = original_lab.copy()
        gain = (.48*glass[i] + .25*coat[i])
        active = gain > .02
        image[..., 1:] += shift * gain[..., None]
        rgb = np.rint(cv2.cvtColor(image, cv2.COLOR_LAB2RGB).clip(0., 1.) * 255.).astype(np.uint8)
        candidate[i][active] = rgb[active]
        hits = np.any(candidate[i] != remote_sky[i],axis=-1)
        if np.any(hits & (driver[i] | lamps[i] | pavement[i] | ~vehicles[i])):
            raise AssertionError("Surface response escaped its verified glass and paint masks.")
        pixel_delta = np.abs(rgb.astype(np.int16)-native).mean(axis=-1)
        rows.append({"frame":i, "actual_ferry_minus_source_lab_ab":shift.round(3).tolist(),
                     "changed_surface_pixels":int(hits.sum()),
                     "glass_rgb_mean_delta_on_core": round(float(pixel_delta[glass[i]>.40].mean()),3)
                     if np.any(glass[i]>.40) else None,
                     "paint_rgb_mean_delta_on_core": round(float(pixel_delta[coat[i]>.30].mean()),3)
                     if np.any(coat[i]>.30) else None})
    out.mkdir(parents=True, exist_ok=True)
    surface = np.maximum(glass, coat)
    surface[(.48*glass + .25*coat)<=.02] = 0.
    editing = np.maximum(backdrop, surface)
    wheel_and_intact_body = vehicles & (editing == 0)
    fields = out / "controls.npz"
    np.savez_compressed(fields, guide=candidate, matte=editing, guard_vehicle=wheel_and_intact_body, guard_driver=driver,
                        guard_lamps=lamps, guard_road_barrier=pavement, guard_outside=editing==0)
    fact = {"stage":"VAE input guide only; approximate material-specific response to genuine H3 archive far plate",
            "source_sha256":body.MASTER_SHA256,"sized_source_sha256":prepare.base.SIZED_SHA,
            "controls_sha256":body.digest(fields),"source_scene_structure_sha256":tracks_sha,
            "lower_far_field_color_measurement": lower_field,
            "donor":evidence["donor"],"translated_donor_json_sha256":body.digest(baseline/"control.json"),
            "zero_driver_lamp_road_or_outside_pixels_changed_by_surface_addition":True,
            "surface_pixels_median":float(np.median([row['changed_surface_pixels'] for row in rows])), "frames":rows}
    (out/"control.json").write_text(json.dumps(fact,indent=2)+"\n")
    write_sheet(out/"comparison.jpg",remote_sky,candidate,remote_sky)
    print(fact['surface_pixels_median'], [rows[i] for i in CHECK_FRAMES], flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--baseline',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--lower-field',action='store_true')
    run(**vars(cli.parse_args()))
