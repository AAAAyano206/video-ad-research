"""Test registered after-rain road appearance from genuine archived H3 donors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from prepare import FROZEN_MASTER, RUNTIME, SIZED, digest, dump, encode, high, linear, load_inputs
from scene import draw_comparison

POSES = RUNTIME / "replacement-wheel/geometry/poses.json"
MATTES = POSES.with_name("rim-mattes.npz")


def ease(value):
    unit = np.clip(value, 0., 1.)
    return unit*unit*(3. - 2.*unit)


def grain(luma):
    return luma - cv2.GaussianBlur(luma, (0, 0), 1.8)


def road_appearance(source, vehicle, tire, far, pose, donor, directional):
    height, width = vehicle.shape
    ax, by = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    far_border = np.max(np.where(far > .30, by, 0.), axis=0)
    # Recover the unseen far border behind the car from neighbouring x
    # coordinates. Use a conservative wall-height allowance in the edit.
    valid = far_border > np.median(far_border[far_border > 0]) - 24.
    far_border = np.interp(ax[0], ax[0, valid], far_border[valid]).astype(np.float32)
    start = far_border[None, :] + 66.
    above_road = by <= start
    alpha = ease((by - start) / 30.).astype(np.float32)
    rear_x, rear_y = pose["rear"]["tire_contact"]
    front_x, front_y = pose["front"]["tire_contact"]
    axle_slope = (front_y - rear_y) / max(front_x - rear_x, 1.)
    plane_tire_line = rear_y + (ax - rear_x)*axle_slope
    below = by - plane_tire_line
    normal_x = ax + .12*below*axle_slope
    normal_y = plane_tire_line - below/.84
    valid_reflection = ease(below / 8.) * np.exp(-np.maximum(below, 0.) / 98.)
    radiance = linear(source)
    image = cv2.remap(radiance, normal_x, normal_y, cv2.INTER_LINEAR)
    car = cv2.remap(vehicle.astype(np.float32), normal_x, normal_y, cv2.INTER_LINEAR)
    car = cv2.GaussianBlur(car * valid_reflection, (0, 0), 6.5)
    reflected = cv2.GaussianBlur(image, (0, 0), 4.0)
    # Low-frequency colour comes from the actual source sky, graded
    # toward the confirmed H3 wet-road illuminant. Small road textures
    # and painted lane lines continue to come from the original road.
    sky = np.median(radiance[25:54, 35:width-36].reshape(-1, 3), axis=0)
    ambient = .20*sky + .64*donor
    luminance = radiance @ np.array((.2126, .7152, .0722), dtype=np.float32)
    broad_luma = cv2.GaussianBlur(luminance, (0, 0), 4.0)
    shadow_gate = .17 + .83*ease((broad_luma - .027) / .10)
    shine = ambient * shadow_gate[..., None] * (1. - car[..., None]) + reflected * car[..., None] * .52
    preserved_grain = np.clip(grain(luminance), -.025, .025)
    grade = cv2.GaussianBlur(radiance, (0, 0), 1.02) * .82
    grade += preserved_grain[..., None] * .74
    gloss = (1. - .55*ease((by - start)/171.)) * .48
    if directional:
        # Reflection of the actual original sky. The road-parallel glancing
        # angle reads closer to the horizon than the foreground.
        map_y = np.clip(88. - 74.*ease((by-start)/155.), 5., 89.)
        map_x = np.clip(ax + .11*(by-start)*axle_slope, 0., width-1.)
        sky_reflection = cv2.remap(cv2.GaussianBlur(radiance, (0, 0), 7.5), map_x, map_y, cv2.INTER_LINEAR)
        asymmetry = .35 + .65*ease(ax/width)
        sky_response = sky_reflection * (.24 + .15*asymmetry[..., None])
        road_luma = cv2.medianBlur(np.rint(luminance*255.).astype(np.uint8), 15).astype(np.float32)/255.
        shadow_gate = .17 + .83*ease((road_luma - .027) / .10)
        line_core = (luminance - road_luma) > .060
        line_guard = cv2.dilate(line_core.astype(np.uint8), np.ones((3,3), dtype=np.uint8)) > 0
        alpha[line_guard] *= .42
        shine = (ambient*.47 + sky_response) * shadow_gate[..., None] * (1. - car[..., None])
        shine += reflected * car[..., None] * .58
        grade *= .84
        gloss *= 1.35
    # Keep the shadows. An isolated reflective plate that brightens the
    # few pixels holding the tires to the ground makes the car look airborne.
    contact_front = np.exp(-((ax-front_x)/15.)**2 - ((by-front_y-2.)/8.)**2)
    contact_rear = np.exp(-((ax-rear_x)/13.)**2 - ((by-rear_y-2.)/7.)**2)
    below_body = ease((ax-rear_x)/15.) * ease((front_x-ax)/15.) * np.exp(-(below/13.)**2)
    alpha *= 1. - np.maximum.reduce((contact_front, contact_rear, .86*below_body))
    alpha[vehicle | tire] = 0.
    edited = encode(radiance + alpha[..., None]*(grade + gloss[..., None]*shine - radiance))
    edited[alpha == 0.] = source[alpha == 0.]
    return edited, alpha, above_road, car


def run(work, directional):
    cv2.setNumThreads(2)
    far_meta, _, far, guards, *_ = load_inputs()
    poses = json.loads(POSES.read_text())
    if poses["source_sha256"] != FROZEN_MASTER[1] or poses["mattes_sha256"] != digest(MATTES):
        raise ValueError("The ground contact track is not bound to the coastal mother.")
    donor_rows = json.loads((work / "guide-audit.json").read_text())["wet_road_donor_audit"]
    donor = linear(np.median([row["road_rgb_median"] for row in donor_rows], axis=0).astype(np.float32))
    if not (donor.max() < .60 and donor.min() > 0):
        raise ValueError("The wet-road calibration must be from visible asphalt without clipping.")
    source = high.read(SIZED)
    with np.load(MATTES, allow_pickle=False) as track:
        contact = track["contact"] > 0
    edited = [road_appearance(image, car, tire, plate, pose, donor, directional)
              for image, car, tire, plate, pose
              in zip(source, guards["guard_vehicle"], contact, far, poses["frames"], strict=True)]
    guide, support, wall, reflection_areas = [np.stack(arm) for arm in zip(*edited, strict=True)]
    guard_wheel = guards["guard_vehicle"]
    if np.any(guide[guard_wheel | contact | wall] != source[guard_wheel | contact | wall]):
        raise ValueError("After-rain plate touched the tracked car, sky or barrier.")
    variant = "wet-002" if directional else "wet-001"
    output = work / "guides" / variant
    output.mkdir(exist_ok=True, parents=True)
    archive = output / "controls.npz"
    np.savez_compressed(archive, guide=guide, matte=support, guard_vehicle=guard_wheel, guard_contact=contact,
                        guard_walls_and_sky=wall, guard_outside=support==0.)
    dump(output / "control.json", {
        "source_sha256": FROZEN_MASTER[1], "sized_source_sha256": far_meta["sized_source_sha256"],
        "controls_sha256": digest(archive), "barrier_geometry_sha256": far_meta["controls_sha256"],
        "contact_track_sha256": digest(POSES), "wet_road_donors": donor_rows,
        "target_light_linear_rgb": donor.tolist(), "frames": len(guide),
        "directional_source_sky_probe": directional,
        "changed_pixels_min": int(np.any(guide!=source, axis=-1).sum(axis=(1, 2)).min()),
        "reflected_foreground_support_min": int((reflection_areas > .10).sum(axis=(1,2)).min()),
        "scope": "after-rain sheen in conservative asphalt region only; no falling rain, puddle dynamics, tire spray, or wet body claims",
    })
    comparison = "wet-directional-guide.jpg" if directional else "wet-guide-comparison.jpg"
    draw_comparison(work / comparison, {"原 H3 母版": source, "雨后路面引导 · 非成片": guide},
                    [0, 48, 96, 134], (0, 141, 576, 384))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    cli.add_argument("--directional", action="store_true")
    args = cli.parse_args()
    run(args.work.resolve(), args.directional)
