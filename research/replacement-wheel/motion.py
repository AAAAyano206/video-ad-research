"""Estimate wheel-plane rolling phase from the frozen master's road markings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


FPS = 24
WHEELS = ("front", "rear")


def decode_gray(source: Path, width: int, height: int) -> np.ndarray:
    data = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-an",
         "-vf", f"scale={width}:{height}:flags=lanczos,format=gray",
         "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        timeout=30,
    )
    return np.frombuffer(data, dtype=np.uint8).reshape(-1, height, width)


def road_mask(shape: tuple[int, int], row: dict) -> np.ndarray:
    """Select pavement below and around the car, clear of tire and underbody."""
    front, rear = (row[name] for name in WHEELS)
    front_x, front_y = front["tire_contact"]
    rear_x, rear_y = rear["tire_contact"]
    rows, columns = np.ogrid[:shape[0], :shape[1]]
    rim_height = max(front["axes"][1], rear["axes"][1])
    wheelbase = max(front_x - rear_x, 8.0)
    pavement = rows >= max(.53 * shape[0], min(front_y, rear_y) - 8.0)
    beside_car = (columns <= rear_x - .20 * rim_height) | (columns >= front_x + .60 * wheelbase)
    below_car = rows >= max(front_y, rear_y) + .42 * rim_height
    border = (rows < shape[0] - 6) & (columns > 6) & (columns < shape[1] - 6)
    return np.uint8(pavement & (beside_car | below_car) & border) * 255


def road_transform(
    a: np.ndarray, b: np.ndarray, ma: np.ndarray, mb: np.ndarray, pivots: np.ndarray,
) -> tuple:
    points = cv2.goodFeaturesToTrack(a, maxCorners=280, qualityLevel=.0018, minDistance=5, mask=ma,
                                    blockSize=5)
    if points is None or len(points) < 12:
        return None, 0, 0, None
    options = {"winSize": (17, 17), "maxLevel": 2,
               "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .015)}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    if moved is None:
        return None, 0, 0, None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **options)
    if returned is None:
        return None, 0, 0, None
    x, y = np.rint(moved[:, 0]).astype(int).T
    h, w = ma.shape
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    same_plane = inside & (mb[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)
    loop_error = np.linalg.norm((points - returned)[:, 0], axis=-1)
    tracked = found[:, 0].astype(bool) & backward[:, 0].astype(bool) & same_plane & (loop_error < .7)
    initial, final = points[tracked, 0], moved[tracked, 0]
    if len(initial) < 12 or np.ptp(initial[:, 0]) < 70.0 or np.ptp(initial[:, 1]) < 22.0:
        return None, len(initial), 0, None
    affine, affine_members = cv2.estimateAffine2D(
        initial, final, method=cv2.RANSAC, ransacReprojThreshold=1.15, maxIters=1400,
    )
    homography, members = cv2.findHomography(initial, final, cv2.RANSAC, 1.15, maxIters=1400)
    if affine is None or homography is None:
        return None, len(initial), 0, None
    affine = np.vstack((affine, (0., 0., 1.)))
    affine_prediction = cv2.perspectiveTransform(pivots[None], affine)[0]
    projective_prediction = cv2.perspectiveTransform(pivots[None], homography)[0]
    extrapolation = np.linalg.norm(affine_prediction - projective_prediction, axis=1)
    # Many road features lie on one ruled line. Permit projective curvature
    # only when independently supported near the actual tire contacts.
    projective_valid = (members.sum() >= 1.10 * affine_members.sum()
                        and extrapolation.max() < 3.2)
    transform = homography if projective_valid else affine
    passed = (members if projective_valid else affine_members)[:, 0].astype(bool)
    singular = np.linalg.svd(affine[:2, :2], compute_uv=False)
    if (np.count_nonzero(passed) < max(12, .38 * len(initial)) or
            not (.87 < singular[-1] <= singular[0] < 1.13)):
        return None, len(initial), int(passed.sum()), None
    error = np.linalg.norm(cv2.perspectiveTransform(initial[None], transform)[0] - final, axis=-1)
    return transform, len(initial), int(passed.sum()), float(np.median(error[passed]))


def tire_tangent_radius(pose: dict, direction: np.ndarray) -> float:
    # The first wheel-plane axis is the projected rolling tangent. Scale from
    # the edited rim to the untouched tire using the measured contact offset.
    axes = np.asarray(pose["axes"], dtype=np.float64)
    ratio = (pose["tire_contact"][1] - pose["center"][1]) / axes[1]
    effective_radius = axes[0] * abs(direction[0]) * np.clip(ratio, 1.04, 1.60)
    return float(max(3.0, effective_radius))


def rolling_samples(gray: np.ndarray, rows: list[dict]) -> list[dict]:
    evidence = []
    count = len(gray)
    masks = [road_mask(gray.shape[1:], row) for row in rows]
    for frame in range(count):
        left, right = max(0, frame - 1), min(count - 1, frame + 1)
        before = np.asarray([rows[left][name]["tire_contact"] for name in WHEELS], np.float64)
        after = np.asarray([rows[right][name]["tire_contact"] for name in WHEELS], np.float64)
        transform, tracks, inliers, error = road_transform(
            gray[left], gray[right], masks[left], masks[right], before,
        )
        direction = after[0] - after[1]
        direction /= max(1.e-8, np.linalg.norm(direction))
        relative = np.full(2, np.nan)
        steps = np.full(2, np.nan)
        if transform is not None:
            projected = cv2.perspectiveTransform(before[None], transform)[0]
            relative = (after - projected) @ direction
            radii = np.asarray([tire_tangent_radius(rows[frame][name], direction) for name in WHEELS])
            steps = relative / radii / (right - left)
        evidence.append({"frame": frame, "road_window": [left, right], "road_tracks": tracks,
                         "road_inliers": inliers, "road_inlier_error_px": error,
                         "signed_contact_motion_px": finite_list(relative), "wheel_step_rad": finite_list(steps)})
    return evidence


def finite_list(values: np.ndarray) -> list[float | None]:
    return [round(float(x), 6) if np.isfinite(x) else None for x in values]


def phase_from_road(estimates: list[dict], geometry: list[dict]) -> tuple[np.ndarray, dict]:
    data = np.array([row["wheel_step_rad"] for row in estimates], dtype=np.float64)
    index = np.arange(len(data))
    valid = np.isfinite(data).all(axis=1)
    if valid.sum() < 12:
        raise ValueError("Too few stable road transforms to infer a physically grounded rotation")
    # Both visible hubs belong to the same near-side car plane. The larger
    # face provides more reliable projected center and tangent.
    widths = np.array([[row[name]["axes"][0] for name in WHEELS] for row in geometry], dtype=np.float64)
    fused = np.average(data[valid], axis=1, weights=None)
    weighted = (data[valid] * widths[valid]).sum(axis=1) / widths[valid].sum(axis=1)
    error_units = np.abs(data[valid, 0] - data[valid, 1])
    central = np.median(weighted)
    spread = 1.4826 * np.median(np.abs(weighted - central))
    # A wheel can momentarily align with a generated shadow or lane edge.
    # Assign those disagreeing short windows interpolated phase velocity.
    support = error_units <= max(.11, 3.0 * np.median(error_units))
    support &= np.abs(weighted - central) <= max(.20, 3.5 * spread)
    if support.sum() < 12:
        support = np.ones_like(support, dtype=bool)
    valid_indices = index[valid][support]
    raw = np.interp(index, valid_indices, weighted[support])
    smoothed = cv2.GaussianBlur(raw[None], (13, 1), 2.5, borderType=cv2.BORDER_REPLICATE)[0]
    # A two-degree angular step is below the measurement's precision in the
    # more foreshortened original frames. Keep the phase fixed in that band.
    resolved = np.sign(smoothed) * np.maximum(np.abs(smoothed) - .035, 0.)
    summary = {
        "frames_with_road_transform": int(valid.sum()),
        "frames_used_for_phase_velocity": int(support.sum()),
        "interpolated_or_rejected_windows": int(len(data) - support.sum()),
        "between_wheel_raw_step_disagreement_rad_p50": round(float(np.median(error_units)), 5),
        "raw_consensus_step_rad_p10_p50_p90": finite_list(np.percentile(fused, (10, 50, 90))),
        "velocity_from_road_prior_only": True,
        "step_deadband_rad_per_frame": .035,
        "resolved_velocity_positive_frames": int(np.count_nonzero(resolved > 0)),
        "resolved_velocity_negative_frames": int(np.count_nonzero(resolved < 0)),
    }
    return resolved, summary


def original_spoke_check(gray: np.ndarray, geometry: list[dict]) -> dict:
    """An independent image check for stock-rim freezing or rotation aliasing."""
    samples = 144
    angles = np.arange(samples, dtype=np.float32)[None] * (2 * np.pi / samples)
    radius = np.linspace(.25, .89, 24, dtype=np.float32)[:, None]
    u, v = radius * np.cos(angles), radius * np.sin(angles)
    shifts = np.arange(-18, 19, dtype=int)
    result = {}
    for wheel in WHEELS:
        profiles = []
        for image, frame in zip(gray, geometry, strict=True):
            pose = frame[wheel]
            center_x, center_y = pose["center"]
            width, height = pose["axes"]
            x = width * u + pose["lean"] * height * v + center_x
            y = height * v + center_y
            polar = cv2.remap(np.float32(image), x, y, cv2.INTER_LINEAR)
            spectrum = np.fft.rfft(polar, axis=1)
            # Ignore broad illumination and unsupported high harmonics.
            spectrum[:, :3] = 0
            spectrum[:, 14:] = 0
            band = np.fft.irfft(spectrum, axis=1)
            profiles.append(band / max(np.linalg.norm(band), 1.e-5))
        observations = []
        for i, (a, b) in enumerate(zip(profiles[:-1], profiles[1:], strict=True)):
            scores = np.array([np.sum(np.roll(a, int(k), axis=1) * b) for k in shifts])
            peak = int(scores.argmax())
            observations.append({
                "start": i,
                "best_step_rad": round(float(shifts[peak] * 2 * np.pi / samples), 6),
                "best_score": round(float(scores[peak]), 6),
                "zero_offset_score": round(float(scores[18]), 6),
                "resolvable": bool(scores[peak] >= .8 and min(
                    geometry[i][wheel]["axes"][0], geometry[i + 1][wheel]["axes"][0],
                ) >= 8.),
            })
        resolved = [row for row in observations if row["resolvable"]]
        early = [row for row in resolved if row["start"] < 66]
        result[wheel] = {
            "adjacent_pairs": len(observations),
            "resolvable_pairs": len(resolved),
            "highest_correlation_within_one_angle_bin": sum(
                abs(row["best_step_rad"]) < .045 for row in resolved
            ),
            "early_resolvable_pairs": len(early),
            "early_highest_correlation_within_one_angle_bin": sum(
                abs(row["best_step_rad"]) < .045 for row in early
            ),
            "observations": observations,
        }
    return result


def road_sift_check(gray: np.ndarray, geometry: list[dict]) -> dict:
    """Cross-check road transfer independently from the adjacent-frame KLT fit."""
    detector = cv2.SIFT_create(1200, 3, .005, 12, 1.05)
    matching = cv2.BFMatcher()
    output = []
    for start in range(0, len(gray) - 4, 6):
        end = start + 4
        first, a = detector.detectAndCompute(gray[start], road_mask(gray.shape[1:], geometry[start]))
        second, b = detector.detectAndCompute(gray[end], road_mask(gray.shape[1:], geometry[end]))
        if a is None or b is None or min(len(a), len(b)) < 8:
            continue
        accepted = [pair[0] for pair in matching.knnMatch(a, b, k=2)
                    if len(pair) == 2 and pair[0].distance < .8 * pair[1].distance]
        if len(accepted) < 7:
            continue
        p = np.float64([first[m.queryIdx].pt for m in accepted])
        q = np.float64([second[m.trainIdx].pt for m in accepted])
        transform, inliers = cv2.estimateAffinePartial2D(
            p, q, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=2000,
        )
        if transform is None or inliers.sum() < 7:
            continue
        before = np.float64([geometry[start][name]["tire_contact"] for name in WHEELS])
        after = np.float64([geometry[end][name]["tire_contact"] for name in WHEELS])
        direction = after[0] - after[1]
        direction /= max(1.e-8, np.linalg.norm(direction))
        residual = (after - cv2.transform(before[None], transform)[0]) @ direction
        output.append({"window": [start, end], "sift_candidates": len(accepted),
                       "sift_inliers": int(inliers.sum()), "signed_residual_px": finite_list(residual)})
    return {"late_windows_below_three_px": sum(
        row["window"][0] >= 106 and max(map(abs, row["signed_residual_px"])) < 3 for row in output
    ), "evidence": output}


def braking_phase(registered: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit one explicit non-reversing approach and brake at the observed stop."""
    total = np.sum(.5 * (registered[1:] + registered[:-1]))
    sign = np.sign(total)
    forward = sign * registered
    active = np.flatnonzero(forward > .015)
    if not len(active) or abs(total) < .05:
        return registered, {"status": "insufficient signed road evidence for a braking model"}
    stop = min(int(active[-1]) + 2, len(registered) - 1)
    # Pool adjacent upward steps into one average using a least-squares
    # monotone rate fit. A small exit taper gives a smooth drop to rest.
    levels = []
    lengths = []
    for value in np.maximum(forward[:stop], 0.):
        levels.append(float(value))
        lengths.append(1)
        while len(levels) >= 2 and levels[-2] < levels[-1]:
            high, low = levels.pop(), levels.pop()
            right, left = lengths.pop(), lengths.pop()
            levels.append((low * left + high * right) / (left + right))
            lengths.append(left + right)
    fitted = np.zeros_like(registered)
    fitted[:stop] = np.repeat(levels, lengths)
    fitted = cv2.GaussianBlur(fitted[None], (13, 1), 2.3, borderType=cv2.BORDER_REPLICATE)[0]
    end_taper = np.clip((stop - np.arange(len(fitted))) / 10., 0., 1.)
    fitted *= end_taper * end_taper * (3. - 2. * end_taper)
    fitted *= total / np.sum(.5 * (fitted[1:] + fitted[:-1]))
    return fitted, {
        "status": "applied",
        "model": "non-reversing monotone approach-and-brake, preserving signed road-estimated total",
        "observed_rate_threshold_rad_per_frame": .015,
        "late_phase_locked_from_frame": stop,
        "late_phase_locked_from_seconds": round(stop / FPS, 6),
        "registered_net_revolutions": round(float(total / (2 * np.pi)), 6),
        "initial_angular_rate_rad_per_frame": round(float(fitted[0]), 6),
    }


def build(source: Path, poses: dict, phase_model: str = "registered") -> dict:
    cv2.setNumThreads(2)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if poses.get("source_sha256", digest) != digest or poses.get("fps", FPS) != FPS:
        raise ValueError("Wheel poses must describe the same 24 fps master")
    rows = poses["frames"]
    gray = decode_gray(source, poses["width"], poses["height"])
    if len(gray) < 3 or len(rows) != len(gray) or [p["frame"] for p in rows] != list(range(len(gray))):
        raise ValueError("Road frames and the ordered per-frame wheel poses must correspond one to one")
    evidence = rolling_samples(gray, rows)
    step, support = phase_from_road(evidence, rows)
    braking = None
    if phase_model == "approach-and-brake":
        step, braking = braking_phase(step)
    phase = np.r_[0., np.cumsum(.5 * (step[1:] + step[:-1]))]
    output = []
    for frame, (turn, velocity) in enumerate(zip(phase, step, strict=True)):
        row = {"frame": frame}
        for name, offset in zip(WHEELS, (0.12, .39), strict=True):
            row[name] = {"phase_rad": round(float(turn + offset), 6),
                         "step_rad": round(float(velocity), 6),
                         "angular_blur_rad": round(float(min(.38, .45 * abs(velocity))), 6)}
        output.append(row)
    return {
        "source_sha256": digest,
        "frame_count": len(rows),
        "frame_rate": FPS,
        "phase_model": phase_model,
        "braking_fit": braking,
        "coordinate_system": "wheel plane u right / v down, positive phase clockwise",
        "method": "KLT tracks on pavement, round-trip filtering, adaptive affine/projective registration, "
                  "tire-contact displacement along the wheelbase direction, projected tire radius, "
                  "symmetric velocity smoothing and integrated rolling phase",
        "limitations": "Image-relative motion on a generated master. The original spoke angle, "
                       "world velocity and shutter were not recovered. Both faces use one "
                       "rolling-rate estimate and independent design-phase offsets. Sparse, near-"
                       "collinear markings leave early drive rate uncertain. Original rim texture "
                       "often remains nearly fixed despite road-relative motion estimates. This "
                       "replacement phase is a continuity model, not measured stock wheel angle.",
        "shutter_fraction_assumption": .45,
        "net_revolutions": round(float(phase[-1] / (2 * np.pi)), 5),
        "absolute_revolutions": round(float(np.abs(np.diff(phase)).sum() / (2 * np.pi)), 5),
        "evidence": support,
        "per_frame_road_fit": evidence,
        "independent_source_rim_alignment": original_spoke_check(gray, rows),
        "independent_pavement_descriptor_check": road_sift_check(gray, rows),
        "frames": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase-model", choices=("registered", "approach-and-brake"), default="registered")
    args = parser.parse_args()
    geometry_data = args.poses.read_bytes()
    poses = json.loads(geometry_data)
    result = build(args.source, poses, phase_model=args.phase_model)
    result["poses_sha256"] = hashlib.sha256(geometry_data).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.out)
    print({key: result[key] for key in ("frame_count", "net_revolutions", "absolute_revolutions", "evidence")})


if __name__ == "__main__":
    main()
