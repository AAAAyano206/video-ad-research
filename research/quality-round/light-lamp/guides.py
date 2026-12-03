"""Coherent light reference fields on existing H3 mothers."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research"
sys.path.insert(0, str(RESEARCH / "replacement-light-batch"))
sys.path.insert(0, str(RESEARCH / "replacement-wheel"))

from prepare import create_geometry, geometry_source, high, light_response, REF, SOURCE_SHA
from render import resize, tracking
from run import FROZEN_MASTER, digest

DUSK_ID = "dusk-service-bay-12104"
DUSK = ROOT / "lienyu-h3-ad-workbench/r2"
DUSK_RUN = DUSK / "results" / "runs" / f"{DUSK_ID}--base"
DUSK_MASTER = DUSK_RUN / "video.mp4"
DUSK_RECEIPT = DUSK_RUN / "receipt.json"
DUSK_ANNOTATIONS = DUSK / "annotations" / f"{DUSK_ID}.json"
DUSK_SHA = "856c28efe6018b5155e1c290461103c047dabf48d1216b3425110dd8c8d53b35"
COAST_REFERENCE = ROOT / ".runtime/replacement-light/reference"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
H, W = high.H, high.W
YY, XX = np.mgrid[:H, :W].astype(np.float32)


def read(path):
    return json.loads(path.read_bytes())


def ramp(value, low, high):
    return REF.smoothstep(value, low, high)


def make_rgb(image):
    return np.rint(255 * REF.to_rgb(np.clip(image, 0, 1))).astype(np.uint8)


def polygon_tracks(spec, index):
    """Read the verified legacy piecewise-linear normalized annotations."""
    result = np.zeros((H, W), dtype=np.uint8)
    for item in spec:
        start, end = item["start_frame"], item["end_frame"]
        if start <= index <= end:
            begin = np.array(item["polygon"], np.float32)
            finish = np.array(item.get("polygon_end", item["polygon"]), np.float32)
            value = begin + (finish - begin) * ((index - start) / max(1, end - start))
            vertices = np.rint(value * [W - 1, H - 1]).astype(np.int32)
            cv2.fillPoly(result, [vertices], 1)
    return result.astype(bool)


def gaussian(cx, cy, sx, sy):
    return np.exp(-.5 * (((XX - cx) / sx) ** 2 + ((YY - cy) / sy) ** 2))


def lamp_bounds(mask):
    y, x = np.where(mask)
    if not len(x):
        return None
    return (float(x.mean()), float(y.mean()), max(4., float(np.ptp(x))), max(4., float(np.ptp(y))))


def lamp_guides(original, revision):
    anchor = read(DUSK_RECEIPT)
    source = read(DUSK_ANNOTATIONS)
    if anchor["video_sha256"] != DUSK_SHA or digest(DUSK_MASTER) != DUSK_SHA or source["source_sha256"] != DUSK_SHA:
        raise ValueError("Dusk H3 render or soft tracking annotations changed")
    trailing = [record for record in source["exclude"] if "taillamp lens" in record["annotation"]]
    groups = [[p for p in trailing if p["annotation"] == key] for key in
              ("near main taillamp lens", "near inner taillamp lens",
               "far inner taillamp lens", "far outer taillamp lens")]
    controls = [np.stack([polygon_tracks(group, i) for i in range(high.N)]) for group in groups]
    groups_guard = [record for record in source["exclude"] if "taillamp lens" not in record["annotation"]]
    automatic = DUSK_RUN.with_name(f"{DUSK_ID}--automatic")
    auto_receipt = read(automatic / "receipt.json")
    auto_masks = automatic / "masks.npz"
    if auto_receipt["source_sha256"] != DUSK_SHA or auto_receipt["mask_sha256"] != digest(auto_masks):
        raise ValueError("The preserved H3 car matte does not match the dusk case")
    with np.load(auto_masks, allow_pickle=False) as saved:
        if revision == 1:
            car_mask = np.stack([polygon_tracks(source["include"], i) for i in range(high.N)])
            paint_mask = car_mask
        else:
            car_mask = resize(saved["foreground"].astype(np.float32)) > .5
            paint_mask = resize(saved["paint"].astype(np.float32)) > .35
    # Smooth pedal input, held from 1.75 to 3.8 seconds before release.
    clock = np.arange(high.N, dtype=np.float32) / 24.
    power = ramp(clock, 1.16, 1.78) * (1. - ramp(clock, 3.92, 4.51))
    lens_frames, body_frames, road_frames, mattes, protected = [], [], [], [], []
    guides, lens_only = [], []
    for i, image in enumerate(original):
        rgb = REF.to_linear(image.astype(np.float32) / 255.)
        luma = rgb @ REF.LUMA
        core = np.zeros((H, W), np.float32)
        body = core.copy()
        road = core.copy()
        foreground = car_mask[i]
        guard = polygon_tracks(groups_guard, i)
        all_lenses = np.logical_or.reduce([group[i] for group in controls])
        guard = cv2.dilate(guard.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # The visible pad is treated as a matte floor, with a narrow reflected
        # streak and no image-space halo toward the roof or distant wall.
        low_surface = ((YY > .66 * H) & ~foreground & ~guard)
        for group, loudness in zip(controls, (1., .83, .66, .62), strict=True):
            area = group[i]
            bounds = lamp_bounds(area)
            if bounds is None:
                continue
            cx, cy, width, height = bounds
            distance = cv2.distanceTransform(area.astype(np.uint8), cv2.DIST_L2, 5)
            source_optics = .15 + .85 * ramp(luma, .015, .26)
            texture = .53 + .47 * ramp(luma, .10, .55)
            emitter = (texture * source_optics * ramp(distance, .85, 4.8) if revision >= 2
                       else (.70 + .30 * ramp(luma, .18, .78)) * ramp(distance, .8, 2.7))
            core = np.maximum(core, loudness * emitter)
            body_field = gaussian(cx, cy + .56 * height, max(4., width * .94), height * .54)
            body = np.maximum(body, loudness * body_field * paint_mask[i] * foreground * ~all_lenses)
            # Approximate the projected floor reflection of the mounted lamp.
            # A dim source dark-enouragement avoids painting the original bright
            # concrete as a colored graphic. Only genuine source texture passes.
            car_ground = min(H - 10., max(.70 * H, cy + 2.54 * height))
            yfactor = ramp(YY, car_ground - 9., car_ground + 5.)
            floor_field = (.73 * gaussian(cx + .10 * width, car_ground + .61 * height,
                         max(6., width * .68), max(10., height * .84))
                         + .27 * gaussian(cx + .30 * width, car_ground + height * 1.22,
                         max(8., width * 1.2), max(12., height * 1.5)))
            road = np.maximum(road, loudness * floor_field * yfactor * low_surface)
        core[guard] = 0.
        body[guard] = 0.
        road[all_lenses | guard] = 0.
        if revision >= 3:
            border_distance = cv2.distanceTransform(paint_mask[i].astype(np.uint8), cv2.DIST_L2, 5)
            body *= ramp(border_distance, 0., 5.)
        active = power[i]
        # Use the red-orange spectrum in the original H3 emitter. The RGB
        # dose is linear-light. Keep red-channel clipping localized to cores.
        lens_dose = active * core[..., None] * np.array((.33, .106, .019) if revision >= 2 else (.48, .157, .025), np.float32)
        body_dose = active * body[..., None] * np.array((.044, .011, .0043) if revision >= 3 else (.083, .014, .0045), np.float32)
        road_dose = active * road[..., None] * np.array((.061, .012, .0035) if revision >= 2 else (.103, .020, .006), np.float32) * (.92 - .58 * luma[..., None])
        changed = make_rgb(rgb + lens_dose + body_dose + road_dose)
        baseline = make_rgb(rgb + lens_dose)
        zone = np.maximum.reduce((core, .7 * body, .78 * road))
        present = (zone > .022) & (active > .001)
        changed[~present] = image[~present]
        baseline[(core < .022) | (active <= .001)] = image[(core < .022) | (active <= .001)]
        guides.append(changed)
        lens_only.append(baseline)
        lens_frames.append(core)
        body_frames.append(body)
        road_frames.append(road)
        mattes.append((zone * (active > .001)).astype(np.float16))
        protected.append(guard)
    evidence = {
        "calibration_revision": revision,
        "source_receipt_sha256": digest(DUSK_RECEIPT),
        "annotations_sha256": digest(DUSK_ANNOTATIONS),
        "source_car_matte_sha256": digest(auto_masks),
        "source_h3_family": "original H3 dusk service bay R2 base",
        "timing_seconds": {"start_ramp": 1.16, "full_on": 1.78, "start_release": 3.92, "release": 4.51},
        "scope": "same lamp housing; original H3 emitted-lens texture with an added brake illumination state, local return on bumper, and reflected falloff on the satin ground",
        "ground_and_bumper": "procedural photometric reference constrained by tracked lens/source surface, no direct H3 still pasted",
    }
    return {
        "guide": np.stack(guides), "ab_guide": np.stack(lens_only),
        "scope": np.stack(mattes), "lens": np.stack(lens_frames).astype(np.float16),
        "body": np.stack(body_frames).astype(np.float16), "road": np.stack(road_frames).astype(np.float16),
        "guard": np.stack(protected), "power": power
    }, evidence


def tracking_masks():
    _, _, _, _, _, car, core, parts, _ = tracking.source_state()
    return resize(car.astype(np.float32)), resize(core.astype(np.float32))


def ground_shadow(shape_mask, row, sky_floor):
    """Project a soft underside shadow from the tracked near tire contacts."""
    rear = np.asarray(row["rear"]["tire_contact"], dtype=np.float32)
    front = np.asarray(row["front"]["tire_contact"], dtype=np.float32)
    forward = front - rear
    span = float(np.linalg.norm(forward))
    if span < 12:
        raise ValueError("Insufficient contact baseline")
    axis = forward / span
    normal = np.array((-axis[1], axis[0]), dtype=np.float32)
    baseline = rear + .08 * forward
    # Pixel projections are tied to observed contacts and source-car scale.
    # Vehicle in front blocks the shadow. Contact is connected to new broad
    # shadow, after keeping the innermost real ambient-occlusion shadows.
    offset = span * np.array([-.05, .18], np.float32)
    u = (XX - baseline[0]) * axis[0] + (YY - baseline[1]) * axis[1]
    v = (XX - baseline[0]) * normal[0] + (YY - baseline[1]) * normal[1]
    shadow_u = u - float(offset @ axis)
    shadow_v = v - float(offset @ normal)
    across = np.exp(-.5 * (shadow_v / max(4., .085 * span)) ** 2)
    along = ramp(shadow_u, -.22 * span, .1 * span) * (1. - ramp(shadow_u, .78 * span, 1.14 * span))
    contact_near = ramp(v, -1.5, max(3., .032 * span))
    road = (1. - ramp(shape_mask, .07, .88)) * ramp(YY, sky_floor + 35., sky_floor + 70.)
    shade = across * along * contact_near * road
    return np.clip(shade, 0, 1), road, [rear.tolist(), front.tolist()], offset.tolist()


def scene_guides(original, revision):
    dose, expected, observations, wheels, source_evidence = geometry_source()
    if not np.array_equal(expected, original):
        raise ValueError("This scene reuses the exact coast H3 plate and wheel paths")
    geometry, _, _, guards = create_geometry(original, observations, wheels,
                                          source_evidence["door_curve_parameters_from_original"])
    car, core = tracking_masks()
    rig = ("warm-side", 57, 18, .94, 1.48, "soft", "薄暮暖色低位主光")
    outputs, color_only, shadows, skies, glass, paints, scope, guard_cells = [], [], [], [], [], [], [], []
    anchors = []
    for i, frame in enumerate(original):
        rgb = REF.to_linear(frame.astype(np.float32) / 255.)
        luma = rgb @ REF.LUMA
        # Grade the ambient layer, using location only to modulate the sky
        # gradient, never remove clouds or replace the road.
        sky_color = ramp((frame[..., 2].astype(np.float32) - frame[..., 0]), 0., 32.)
        skyline = ramp(YY, 105, 188)
        sky = (1. - skyline) * (1. - ramp(car[i], .04, .48))
        sky_warmth = sky * (.64 + .36 * (1. - sky_color))
        warm_v = np.array([1.14, .94, .71], dtype=np.float32)
        ambient_v = np.array([.91, .82, .80], dtype=np.float32)
        background = rgb * (ambient_v + (warm_v - ambient_v) * sky_warmth[..., None])
        light_profile = light_response(geometry[i], rig, dose)
        paint = light_profile / max(.033, float(np.max(light_profile)))
        # Derive glass support from the observed optical/vehicle track, then
        # limit it to the upper window region above the paint/wheel core.
        xxx, yyy, x1, y1 = observations[i]["track_box"]
        # track_box uses the 384×256 original camera pixel grid.
        t, b = float(yyy) * 1.5, float(y1) * 1.5
        upper = 1. - ramp(YY, t + .36 * (b - t), t + .53 * (b - t))
        optics = ramp(core[i], .21, .68) * ramp(car[i], .1, .73) * upper
        spec = optics * ramp(luma, .055, .45)
        side_angle = np.clip((XX - (xxx * 1.5)) / max(40., (x1 - xxx) * 1.5), 0, 1)
        seal = 1. - np.asarray(guards["guard_tire_contact_and_rims"][i], dtype=np.float32)
        spec *= .48 + .52 * side_angle
        spec *= seal
        # Do not erase white headlamp texturing or change dash identity.
        lamp_wheel = (guards["guard_tire_contact_and_rims"][i]
                      | ((core[i] > .64) & (upper < .15) & (luma > .36)))
        shade, road, points, offset = ground_shadow(car[i], wheels[i], 174)
        road = (road > .65) & ~lamp_wheel
        shade = shade * road * seal
        # Deeper new side shadow and continuous warm glints. Shadow is a
        # transmittance on the same linear road texture, not an opaque layer.
        full = background.copy() if revision >= 2 else background * (1. - .28 * shade[..., None])
        warm_light = np.array([1.0, .68, .33], dtype=np.float32)
        full += .98 * light_profile[..., None] * warm_light
        full += .045 * spec[..., None] * warm_light
        full = np.where(lamp_wheel[..., None], background, full)
        ambient_picture = make_rgb(background)
        rgb_out = make_rgb(full)
        if revision >= 2:
            attenuated = make_rgb(background * (1. - .32 * shade[..., None]))
            shadow_delta = attenuated.astype(np.float32) - ambient_picture
            shadow_delta = cv2.GaussianBlur(shadow_delta, (0, 0), 1.7) * road[..., None] * seal[..., None]
            rgb_out = np.rint(np.clip(rgb_out + shadow_delta, 0., 255.)).astype(np.uint8)
        guard_cells.append(lamp_wheel)
        shadows.append(shade)
        skies.append(sky)
        glass.append(optics)
        paints.append(paint)
        outputs.append(rgb_out)
        color_only.append(ambient_picture)
        scope.append(np.ones((H,W), np.float16))
        if i in (20, 65, 110, 134):
            anchors.append({"frame": i, "tire_contacts": points, "projected_shadow_offset": offset})
    evidence = {
        **source_evidence, "light_rig": list(rig), "calibration_revision": revision,
        "same_frame_tire_ground_anchors": anchors,
        "scope": "same driver, camera and textures, whole-shot twilight ambient grade plus a linked directional car response, upper-window reflection shift and soft contact-based ground projection",
        "shadow_limit": "the original ambient contact component is retained; screen-space side shadow driven by original near tire contacts, no reconstruction of hidden surfaces or meter scale",
        "reference_role": "archived original H3 Ref2VA still calibrates visible exterior radiance; scene projection/adaptation is calculated, no reference pixels pasted",
    }
    return {"guide": np.stack(outputs), "ab_guide": np.stack(color_only),
            "scope": np.stack(scope), "shadow": np.stack(shadows).astype(np.float16),
            "sky": np.stack(skies).astype(np.float16), "glass": np.stack(glass).astype(np.float16),
            "paint": np.stack(paints).astype(np.float16), "guard": np.stack(guard_cells)}, evidence
