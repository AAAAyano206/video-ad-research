"""Build registered HDR response and wet-asphalt controls for the frozen coastal H3 clip."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESEARCH = ROOT / "research"
RUNTIME = ROOT / ".runtime"
PANO = RUNTIME / "replacement-environment-library/panoramas"
ASSET = PANO / "flower_road"
ROAD = RUNTIME / "replacement-weather-batch"
WR = RUNTIME / "replacement-wheel/geometry"
N, H, W = 144, 384, 576
LUMA = np.array((.2126, .7152, .0722), dtype=np.float32)
X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


ENV = load_module("coastal_registration", RESEARCH / "replacement-environment-batch/prepare.py")
BODY = ENV.base.adapter()
PARTS = BODY.load_module("quality_scene_tracked_parts", BODY.PARTS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ease(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def linear(rgb):
    value = rgb.astype(np.float32) / 255.
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055)**2.4)


def encode(value):
    value = np.clip(value, 0., 1.)
    return np.rint(255. * np.where(value <= .0031308, value * 12.92,
                                  1.055 * value**(1. / 2.4) - .055)).astype(np.uint8)


def floating_luma(image):
    return image @ LUMA


def grade_map(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)


def calibrated_inputs():
    master, _, phase, caps, _, masks_sha = ENV.master_controls(BODY)
    marks = read(BODY.MARKS)
    poses = read(WR / "poses.json")
    if poses["source_sha256"] != BODY.MASTER_SHA256 or poses["mattes_sha256"] != BODY.digest(WR / "rim-mattes.npz"):
        raise ValueError("Wheel and contact traces no longer match the real original H3 master")
    with np.load(ENV.base.TRACK, allow_pickle=False) as masks:
        car = np.stack([BODY.resize_mask(x).astype(bool) for x in masks["car"]])
        person = np.stack([BODY.resize_mask(x).astype(bool) for x in masks["person"]])
    with np.load(WR / "rim-mattes.npz", allow_pickle=False) as masks:
        contact = masks["contact"] > 0
    return master, phase, caps, marks["frame_observations"], poses["frames"], car, person, contact, masks_sha


def tracked_reflectors(index, rgb, body, observation, pose, person):
    bounds = np.array(observation["track_box"], dtype=np.float32) * 1.5
    x0, y0, x1, y1 = bounds
    u = (X - x0) / (x1 - x0)
    v = (Y - y0) / (y1 - y0)
    raw = rgb.astype(np.int16)
    lab = grade_map(rgb)
    cabin = PARTS.raster_poly(PARTS.component(PARTS.ANCHORS, 0, index), body.shape, bounds) & body
    # Original skin and transparent driver-window sector remain outside the
    # reflected-light pass even when new foreground brightness changes.
    face = ((u >= .30) & (u <= .51) & (v >= .105) & (v <= .35) & cabin)
    face |= ((raw[..., 0] - raw[..., 2]) > 17) & ((raw[..., 0] - raw[..., 1]) > 8) & cabin
    face |= person
    person_keep = cv2.dilate(face.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    lamp = np.zeros_like(body)
    for part_id in (3, 4):
        lamp |= PARTS.raster_ellipse(PARTS.component(PARTS.ANCHORS, part_id, index), (u, v))
    lamp = cv2.dilate(lamp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    _, _, side_mirror, wheel = BODY.tracked_guard(index, bounds, pose, PARTS, X, Y)
    protected = person_keep | lamp | side_mirror | wheel
    cabin_distance = cv2.distanceTransform(cabin.astype(np.uint8), cv2.DIST_L2, 5)
    reflected_blue = ease((10. - lab[..., 2]) / 23.)
    glass = ease((cabin_distance - 1.5) / 4.5) * reflected_blue * ease((lab[..., 0] - 19.) / 24.)
    curve = PARTS.component(PARTS.ANCHORS, 6, index)
    shoulder_height = np.interp(u.ravel(), curve[:, 0], curve[:, 1]).reshape(u.shape)
    shoulder = ease((.15 - np.abs(v - shoulder_height - .09)) / .115)
    shoulder *= (u > curve[0, 0]) & (u < curve[-1, 0])
    edge = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
    coat = shoulder * ease((edge - 2.) / 5.) * ease((lab[..., 0] - 24) / 33.)
    coat[~body | cabin] = 0.
    glass[protected] = 0.
    coat[protected] = 0.
    return glass.astype(np.float32), coat.astype(np.float32), protected & body, u, v


def reflection_sample(hdr, yaw, shift, horizon, focal, u, v, mode):
    # This is a low-frequency approximation. The video has image-space tracks,
    # so panel normals come from a smoothly curved panel proxy, not a measured mesh.
    if mode == "glass":
        outward_x = .28 + .29 * np.clip(u, 0., 1.)
        outward_y = .68 + .10 * ease((.37 - v) / .24)
        outward_z = -.75 + .10 * np.clip(u, 0., 1.)
    else:
        outward_x = -.16 + .73 * np.clip(u, 0., 1.)
        outward_y = .12 + .53 * ease((.73 - v) / .42)
        outward_z = -.97 + .40 * ease((u - .47) / .38)
    normal = np.stack((outward_x, outward_y, outward_z), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    incidence = np.stack(((X-(W-1)/2-shift)/focal, (horizon-Y)/focal, np.ones_like(X)), axis=-1)
    incidence /= np.linalg.norm(incidence, axis=-1, keepdims=True)
    outgoing = incidence - 2. * np.sum(incidence*normal, axis=-1, keepdims=True) * normal
    longitude = np.arctan2(outgoing[...,0], outgoing[...,2]) + np.deg2rad(yaw)
    latitude = np.arcsin(np.clip(outgoing[...,1], -1., 1.))
    i = np.mod((longitude / (2*np.pi) + .5) * hdr.shape[1] - .5, hdr.shape[1]).astype(np.float32)
    j = np.clip((.5 - latitude / np.pi) * hdr.shape[0] - .5, 0, hdr.shape[0]-1).astype(np.float32)
    return cv2.remap(hdr, i, j, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def glass_response(original, reflected, glass):
    raw = linear(original)
    # Use a stable luminance-relative reflected tint, retain existing glazing
    # transparency and prevent a bright HDR sample painting out dark cabin detail.
    incoming = reflected / np.maximum(floating_luma(reflected)[...,None], .06)
    weight = glass * ease((floating_luma(raw) - .038) / .26)
    color = raw * (1. + .53 * weight[...,None] * np.clip(incoming - 1., -.40, .66))
    more_neutral = floating_luma(raw)[..., None] + .80 * (raw - floating_luma(raw)[...,None])
    color += .50 * glass[...,None] * (more_neutral - raw)
    return encode(color)


def paint_response(original, reflected, field, coat):
    raw = linear(original)
    incident = .63 * reflected + .37 * field
    incoming = incident / np.maximum(floating_luma(incident)[...,None], .075)
    source_y = floating_luma(raw)
    highlights = .25 + .75 * ease((source_y - .037) / .27)
    color = raw * (1. + .76 * coat[...,None] * highlights[...,None] * np.clip(incoming - 1., -.50, .62))
    # Raw high-frequency paint structure is preserved by modulating incident
    # colour in linear light; narrow edges never come from the landscape donor.
    return encode(color)


def road_scatter(original, cap, wheels, contact, car, target_sky, field):
    raw = linear(original)
    sky = np.percentile(target_sky[18:73, 110:465], 55., axis=(0,1))
    road_y = Y - cap[None, :]
    paintline_luma = floating_luma(raw)
    local = cv2.medianBlur(np.rint(paintline_luma*255).astype(np.uint8), 15).astype(np.float32) / 255.
    line = (paintline_luma - local > .059) | (paintline_luma > .33)
    line = cv2.dilate(line.astype(np.uint8), np.ones((3,3), np.uint8)) > 0
    front_x, front_y = wheels["front"]["tire_contact"]
    rear_x, rear_y = wheels["rear"]["tire_contact"]
    under = pavement_shadow(front_x, front_y, rear_x, rear_y)
    # Gentle diffuse bounce beside the attached source shadow. Its position and
    # deepest contact core remain fixed because new obstacle geometry is unknown.
    mask = ease((road_y - 82.) / 35.) * (.26 + .74 * under)
    mask *= (1. - .93 * ease((.038 - local) / .020))
    mask[car | contact | line] = 0.
    tone = .68 * sky + .32 * field
    tone /= max(float(tone @ LUMA), .08)
    # The old coast grade gave this area a cool dark cast. The new flower
    # field and sky add a diffuse radiance term around the preserved shadow.
    bounce = .018 + .038 * ease((local - .024)/.135)
    RGB = encode(raw * (1. + .44 * mask[...,None] * np.clip(tone-1., -.45, .70))
                 + bounce[...,None] * mask[...,None] * np.clip(tone, .60, 1.55))
    return RGB, mask.astype(np.float32), line


def pavement_shadow(front_x, front_y, rear_x, rear_y):
    baseline = rear_y + (front_y-rear_y) / max(front_x-rear_x, 2.) * (X-rear_x)
    ground = Y - baseline
    envelope = ease((X-rear_x+12)/32) * ease((front_x-X+31)/36)
    return envelope * ease((ground-4.) / 23.) * (1. - ease((ground-45.) / 53.))


def projected_hdr(hdr, yaw, shift, horizon, focal):
    sx = (X - (W-1)/2 - shift) / focal
    sy = (horizon - Y) / focal
    lon = np.arctan2(sx, 1.) + np.deg2rad(yaw)
    lat = np.arctan2(sy, np.sqrt(1. + sx*sx))
    u = np.mod((lon/(2*np.pi)+.5)*hdr.shape[1]-.5, hdr.shape[1]).astype(np.float32)
    v = ((.5-lat/np.pi)*hdr.shape[0]-.5).astype(np.float32)
    return cv2.remap(hdr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def stable_surface(scene, support):
    # Remove weak tails beneath a 0.5% absolute weight. Keep the same exact
    # zero-support invariant used by the preexisting part reconstruction.
    result = np.where(support >= .005, support, 0.).astype(np.float32)
    return result, np.where(result[...,None] > 0, scene, 0).astype(np.uint8)


def environment(data):
    original, phase, caps, observations, poses, cars, people, contacts, track_sha = data
    info = read(ASSET / "control.json")
    ctrl = ASSET / "controls.npz"
    raw_hdr = PANO / "raw/flower_road.hdr"
    if (BODY.digest(ctrl) != info["controls_sha256"] or BODY.digest(raw_hdr) != info["donor"]["raw_sha256"]
            or info["sized_source_sha256"] != ENV.base.SIZED_SHA or info["structure_sha256"] != track_sha):
        raise ValueError("Panorama or source guide hash mismatch")
    hdr = cv2.imread(str(raw_hdr), cv2.IMREAD_UNCHANGED)[...,::-1].copy()
    # The reflection lobe is blurred in environment space before projection,
    # so a distant lamp or flower band can never replace individual paint pixels.
    coarse = cv2.resize(hdr, (384,192), interpolation=cv2.INTER_AREA)
    hdr_glass = cv2.GaussianBlur(coarse, (0,0), 5.)
    hdr_paint = cv2.GaussianBlur(coarse, (0,0), 11.)
    gain = np.asarray(info["constant_rgb_gain"], dtype=np.float32)
    yaw, horizon, focal = (info[key] for key in ("yaw_degrees", "horizon_row_px", "focal_length_px"))
    with np.load(ctrl, allow_pickle=False) as fields:
        target = fields["guide"]
        backdrop = fields["matte"]
        hard_rail = fields["guard_road_barrier"]
    result = target.copy()
    masks = {key: np.empty_like(backdrop) for key in ("glass", "coat", "road")}
    keep = np.empty_like(cars)
    field_readings = []
    for i, source in enumerate(original):
        reflect_glass, reflect_coat, lock, u, v = tracked_reflectors(i, source, cars[i], observations[i], poses[i], people[i])
        rgb = projected_hdr(hdr_paint, yaw, phase[i], horizon, focal) * gain
        below = np.median(rgb[max(3, round(horizon-5)):min(H,round(horizon+20)), 120:458].reshape(-1,3), axis=0)
        neighborhood = np.clip(below, .005, 1.0)
        shifted_glass = reflection_sample(hdr_glass, yaw, phase[i], horizon, focal, u, v, "glass") * gain
        shifted_paint = reflection_sample(hdr_paint, yaw, phase[i], horizon, focal, u, v, "paint") * gain
        road_rgb, ground, lines = road_scatter(source, caps[i], poses[i], contacts[i], cars[i], rgb, neighborhood)
        # Keep the concrete barrier separate from a demonstrably road-only response.
        ground[(Y < caps[i][None,:] + 77.) | (backdrop[i] > 0)] = 0.
        keep[i] = lock | contacts[i] | (lines & (Y > caps[i][None,:] + 77.))
        for active_scope in (reflect_glass, reflect_coat, ground):
            active_scope[keep[i]] = 0.
        rows = (("glass", glass_response(source, shifted_glass, reflect_glass), reflect_glass),
                ("coat", paint_response(source, shifted_paint, neighborhood, reflect_coat), reflect_coat),
                ("road", road_rgb, ground))
        for label, picture, weight in rows:
            masks[label][i], rgba = stable_surface(picture, weight)
            active = masks[label][i] > 0
            result[i, active] = rgba[active]
        field_readings.append(neighborhood.tolist())
    added = np.maximum.reduce(tuple(masks.values()))
    edit = np.maximum(backdrop, added)
    if np.any(added[keep]) or not np.array_equal(result[edit == 0], original[edit == 0]):
        raise AssertionError("New environment response touches hard protection")
    guard = {"guard_vehicle_hard": keep & (edit == 0),
             "guard_rail": hard_rail & (edit == 0),
             "guard_outside": edit == 0.}
    proof = {"source_sha256": BODY.MASTER_SHA256, "sized_source_sha256": ENV.base.SIZED_SHA,
             "donor": info["donor"], "stage": "new CPU control for true original H3 VAE if available",
             "original_far_control_sha256": info["controls_sha256"],
             "field_radiance_samples_frame_8_72_134": [field_readings[i] for i in (8,72,134)],
             "scope": "Same road and camera; flower panorama and low-frequency glass, paint and asphalt response. Car shapes, contact shadows, original barriers and audio remain."}
    return result, edit, guard, masks | {"far": backdrop}, proof


def weighted_blur(image, valid, x, y):
    numer = cv2.GaussianBlur(image * valid[...,None], (0,0), x, sigmaY=y)
    denom = cv2.GaussianBlur(valid, (0,0), x, sigmaY=y)
    return numer / np.maximum(denom[...,None], .0001), denom


def wet_road(data):
    original, phase, caps, _, poses, cars, _, contacts, track_sha = data
    audit = read(ROAD / "guide-audit.json")
    donors = audit["wet_road_donor_audit"]
    for donor in donors:
        path = ROOT / donor["member"]
        if (BODY.digest(path) != donor["video_sha256"]
                or BODY.digest(path.with_name("receipt.json")) != donor["receipt_sha256"]):
            raise ValueError("Rain reference fails its previously recorded H3 provenance")
    donor_light = linear(np.median([row["road_rgb_median"] for row in donors], axis=0))
    result = original.copy()
    support = np.zeros((N,H,W), dtype=np.float32)
    reflection = np.zeros_like(support)
    highlight = np.zeros_like(support)
    line_mask = np.empty_like(cars)
    close = np.empty_like(cars)
    line_boundary = np.empty_like(cars)
    undercar_boundary = np.empty_like(cars)
    for i, picture in enumerate(original):
        raw = linear(picture)
        y = floating_luma(raw)
        ground_distance = Y - caps[i][None,:]
        road = ease((ground_distance - 78.) / 25.)
        median_road = cv2.medianBlur(np.rint(y*255.).astype(np.uint8), 15).astype(np.float32)/255.
        line = ((y - median_road) > .056) & (y > .128)
        line = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        line_mask[i] = line & (road > 0.)
        distance_line = cv2.distanceTransform((~line_mask[i]).astype(np.uint8), cv2.DIST_L2, 5)
        car_distance = cv2.distanceTransform((~cars[i]).astype(np.uint8), cv2.DIST_L2, 5)
        front_x, front_y = poses[i]["front"]["tire_contact"]
        rear_x, rear_y = poses[i]["rear"]["tire_contact"]
        slope = (front_y - rear_y) / max(front_x-rear_x, 1.)
        line_y = rear_y + slope * (X - rear_x)
        below = Y - line_y
        # Reflect only the registered source vehicle on the estimated road plane.
        # Increasing roughness pools adjacent source pixels, never another scene's car.
        map_x = X + .11 * below * slope
        map_y = line_y - below/.95
        rgba = cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR)
        silhouette = cv2.remap(cars[i].astype(np.float32), map_x, map_y, cv2.INTER_LINEAR)
        silhouette *= ease(below / 10.) * np.exp(-np.maximum(0., below) / 78.)
        gloss_car, opaque = weighted_blur(rgba, silhouette, 3.4, 4.7)
        # Reflect the actual cloud gradients with glancing geometry and tie small
        # texture variation to the asphalt, not to a floating screen-space texture.
        sky_x = np.clip(X + .10*(ground_distance - 80.)*slope, 0., W-1)
        sky_y = np.clip(80. - 67.*ease((ground_distance-80.)/162.), 8., 82.)
        sky_sample = cv2.remap(cv2.GaussianBlur(raw, (0,0), 9.5), sky_x, sky_y, cv2.INTER_LINEAR)
        sky_response = .79 * sky_sample + .21 * donor_light
        contact_front = ((X-front_x)/21.)**2 + ((Y-front_y-1.)/10.)**2 < 1.
        contact_rear = ((X-rear_x)/17.)**2 + ((Y-rear_y-1.)/9.)**2 < 1.
        close[i] = contacts[i] | contact_front | contact_rear
        distance_contact = cv2.distanceTransform((~close[i]).astype(np.uint8), cv2.DIST_L2, 5)
        line_boundary[i] = (distance_line <= 7.) & (ground_distance > 88.) & ~cars[i] & ~close[i]
        undercar_boundary[i] = (car_distance <= 12.) & (ground_distance > 88.) & (below > -7.) & ~cars[i]
        road *= ease(distance_contact / 18.)
        road *= ease(distance_line / 18.) * ease((car_distance - 1.8) / 20.)
        road[cars[i] | close[i] | line_mask[i]] = 0.
        shadow = .18 + .82 * ease((median_road-.015)/.105)
        below_body = ease((X-rear_x)/17.) * ease((front_x-X)/17.) * np.exp(-(below/16.)**2)
        road *= 1 - .92*below_body
        gleam = shadow * (.38 + .62 * (1.-ease((ground_distance-107.)/185.)))
        wet = raw * (.51 + .18*shadow[...,None])
        sky_gloss = .40 * gleam * (1.-.87*opaque)
        wet += sky_gloss[...,None] * sky_response
        wet += (.58 * shadow * opaque)[...,None] * gloss_car
        wet = np.maximum(raw-.080, np.minimum(raw+.23, wet))
        guide = encode(raw + road[...,None] * (wet - raw))
        guide[road == 0] = picture[road == 0]
        result[i] = guide
        support[i] = road
        reflection[i] = opaque * road
        highlight[i] = gleam * road * (1.-opaque)
    guard = {"guard_vehicle": cars, "guard_contact": close,
             "guard_lane_markings": line_mask, "guard_walls_and_sky": Y[None] <= caps[:,None,:]+78.,
             "guard_outside": support == 0.}
    if any(np.any(support[mask]) for mask in guard.values()):
        raise AssertionError("Wet road support crossed a tracked pavement protection region")
    return result, support, guard, {"reflected_vehicle": reflection, "directional_sky": highlight,
                                    "line_boundary": line_boundary, "undercar_boundary": undercar_boundary}, {
        "source_sha256": BODY.MASTER_SHA256, "sized_source_sha256": ENV.base.SIZED_SHA,
        "wet_road_donors": donors, "structure_sha256": track_sha,
        "original_wet_control_sha256": BODY.digest(ROAD/"guides/wet-001/controls.npz"),
        "scope": "After-rain asphalt optics, source-cloud gradient and blurred directional vehicle reflection; not active rain or glass droplets."}


def save_guide(folder, bundle):
    result, support, guards, components, proof = bundle
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"controls.npz", guide=result, matte=support, **guards)
    np.savez_compressed(folder/"components.npz", **components)
    proof["controls_sha256"] = BODY.digest(folder/"controls.npz")
    proof["components_sha256"] = BODY.digest(folder/"components.npz")
    (folder/"control.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
