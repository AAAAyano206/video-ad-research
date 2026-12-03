"""Test shared 3-D target geometry against the original H3 wheel and road track."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "h3-live-studio/engine/story_assets/visual/models"
MOTHER = ROOT / ".runtime/fresh100/sources/master.mp4"
TRACK = ROOT / ".runtime/replacement-wheel/geometry/poses.json"
W, H = 576, 384
FRAMES = (12, 31, 57, 92, 134)
MATERIALS = ("Glass", "Lens", "Mirror_Case", "Paint_", "Wood_Panel", "Grille_Frame", "Trim")
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
CHECKS = {"rim_mark_rmse_max_px": 3.5, "held_back_contact_error_max_px": 4.5}
CONTACT_CHECKS = {"contact_fit_max_px": 3., "wheel_line_angle_change_max_deg": 4.,
                  "minimum_outer_shell_clearance_px": 2.}


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def coordinates(points):
    # The GLB convention is nose +Z, up +Y. CV uses right +X and down +Y.
    return points[..., (2, 1, 0)] * np.array((1., -1., 1.))


def target_geometry(target):
    file = ASSETS / f"{target}.glb"
    blob = file.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", blob)
    if (magic, version, length) != (b"glTF", 2, len(blob)):
        raise ValueError(f"Unsupported GLB file: {file.name}")
    header_size, header_type = struct.unpack_from("<I4s", blob, 12)
    binary_size, binary_type = struct.unpack_from("<I4s", blob, 20 + header_size)
    if header_type != b"JSON" or binary_type != b"BIN\x00" or 28 + header_size + binary_size != length:
        raise ValueError(f"Missing mesh geometry: {file.name}")
    spec = json.loads(blob[20:20 + header_size])
    data_offset = 28 + header_size
    nodes = {value["name"]: value for value in spec["nodes"]}
    outer = []
    for row in spec["meshes"][nodes["Body"]["mesh"]]["primitives"]:
        if not spec["materials"][row["material"]]["name"].startswith(MATERIALS):
            continue
        accessor = spec["accessors"][row["attributes"]["POSITION"]]
        view = spec["bufferViews"][accessor["bufferView"]]
        if accessor["componentType"] != 5126 or accessor["type"] != "VEC3" or "sparse" in accessor:
            raise ValueError("This registered mesh expects original float positions")
        offset = data_offset + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        values = np.ndarray((accessor["count"], 3), dtype="<f4", buffer=blob, offset=offset,
                            strides=(view.get("byteStride", 12), 4))
        outer.append(coordinates(values))
    shell = np.unique(np.concatenate(outer), axis=0).astype(np.float64)
    model_circles, ground = [], []
    directions = np.array(((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)), np.float64)
    for lookup in ("Wheel_FR", "Wheel_RR"):
        wheel = nodes[lookup]
        prim = spec["meshes"][wheel["mesh"]]["primitives"]
        rims = [spec["accessors"][part["attributes"]["POSITION"]] for part in prim
                if spec["materials"][part["material"]]["name"].startswith(("Alloy", "Chrome"))]
        size = max(row["max"][1] for row in rims)
        center = coordinates(np.array(wheel["translation"]))
        center[2] -= .085
        model_circles.append(center + directions * size)
        ground.append(center * (1, 0, 1))
    return shell, np.concatenate(model_circles), np.stack(ground), digest(file)


def source_observations(track):
    rim, contact = [], []
    for side in ("front", "rear"):
        wheel = track[side]
        mid = np.array(wheel["center"])
        affine = np.array(wheel["rim_to_image"])
        dx, dy = affine[:2, 0], affine[:2, 1]
        rim.extend((mid, mid + dx, mid - dx, mid + dy, mid - dy))
        contact.append(wheel["tire_contact"])
    return np.array(rim), np.array(contact)


def projection(points, params, focal):
    camera_matrix = np.array(((focal, 0., W / 2), (0., focal, H / 2), (0., 0., 1.)))
    projected, _ = cv2.projectPoints(points, params[:3], params[3:], camera_matrix, None)
    return projected[:, 0]


def initialize_pose(observed, prototype, focal):
    center = observed[[0, 5]].mean(axis=0)
    observed_rim_radius = np.mean([np.linalg.norm(observed[a] - observed[b]) / 2 for a, b in ((3,4), (8,9))])
    rim_radius = np.linalg.norm(prototype[3] - prototype[4]) / 2
    distance = np.clip(focal * rim_radius / observed_rim_radius, 2., 45.)
    shift = (center - (W/2, H/2)) * distance / focal
    ray = np.clip(np.linalg.norm(observed[1] - observed[2]) / (2. * observed_rim_radius), .08, .97)
    return np.array((.16, np.arccos(ray), .03, shift[0], shift[1] + .31, distance))


def fit_pose(observed, prototype, focal, prior):
    seed = initialize_pose(observed, prototype, focal) if prior is None else prior
    weights = np.tile((1.75, 1., 1., 1., 1.), 2)

    def error(params):
        repro = (projection(prototype, params, focal) - observed) * weights[:, None]
        pose_prior = (params[:3] - seed[:3]) * np.array((1.8, 1.4, 1.2))
        return np.r_[repro.reshape(-1), pose_prior]

    fit = least_squares(error, seed, bounds=([-.85, -.15, -.8, -14, -12, 2.],
                                               [.85, 1.52, .8, 14, 12, 45.]),
                        loss="soft_l1", f_scale=2.5, max_nfev=70)
    return fit.x


def fit_ground(reserved, contacts, angles, focal):
    # After changing the model, contact and the inherited heading take
    # priority over matching the old wheel-diameter image. Keep the original
    # estimate of the camera angle, with only small corrections.
    max_move = np.array((.09, .15, .06, 20., 20., 40.))
    low = np.maximum(angles - max_move, [-.9, -.2, -.8, -14, -12, 2.])
    high = np.minimum(angles + max_move, [.9, 1.65, .8, 14, 12, 45.])

    def error(params):
        residual = projection(contacts, params, focal) - reserved
        change = (params[:3] - angles[:3]) * np.array((7., 5., 8.))
        return np.r_[residual.reshape(-1), change]

    return least_squares(error, np.clip(angles, low, high), bounds=(low, high),
                         loss="soft_l1", f_scale=1.75, max_nfev=65).x


def line_angle(points):
    slope = np.diff(points, axis=0)[0]
    return float(np.degrees(np.arctan2(slope[1], slope[0])))


def trajectory_fact(calibration):
    poses = np.array([entry[0] for entry in calibration])
    relative = np.diff(poses, axis=0)
    return {"pose_gen": "rotation vector in radians, then translation in mesh metres on the CV coordinate convention",
            "adjacent_rotation_vector_difference_p95_deg": round(
                float(np.percentile(np.degrees(np.linalg.norm(relative[:, :3], axis=1)), 95)), 4),
            "adjacent_translation_vector_difference_p95_m": round(
                float(np.percentile(np.linalg.norm(relative[:, 3:], axis=1), 95)), 4)}


def ground_track(rows, model, heritage, focal):
    cloud, rim_xyz, contact_xyz, _ = model
    facts, calibrations = [], []
    for track, inherited in zip(rows, heritage, strict=True):
        observed, measured_ground = source_observations(track)
        params = fit_ground(measured_ground, contact_xyz, inherited[0], focal)
        predicted_rim = projection(rim_xyz, params, focal)
        grounded = projection(contact_xyz, params, focal)
        rotated = line_angle(predicted_rim[[0, 5]]) - line_angle(observed[[0, 5]])
        errors = np.linalg.norm(grounded - measured_ground, axis=1)
        hull = projection(cloud, params, focal)
        edge = float(min(*hull.min(axis=0), *(np.array((W-1, H-1)) - hull.max(axis=0))))
        gates = {"contact": float(max(errors)) <= CONTACT_CHECKS["contact_fit_max_px"],
                 "held_back_wheel_line": abs(rotated) <= CONTACT_CHECKS["wheel_line_angle_change_max_deg"],
                 "no_outer_shell_crop": edge >= CONTACT_CHECKS["minimum_outer_shell_clearance_px"]}
        facts.append({"frame": track["frame"], "gates": gates, "rim_line_difference_degrees": round(rotated, 3),
                      "contact_fit_error_px": errors.round(3).tolist(), "shell_clearance_px": round(edge, 3),
                      "pose": params.round(8).tolist()})
        calibrations.append((params, observed, predicted_rim, measured_ground, grounded))
    return facts, calibrations


def fit_track(rows, model, focal):
    cloud, rim_xyz, contact_xyz, file_sha = model
    previous, facts, calibrations = None, [], []
    for track in rows:
        image, reserved = source_observations(track)
        previous = fit_pose(image, rim_xyz, focal, previous)
        rim_estimate = projection(rim_xyz, previous, focal)
        contact_estimate = projection(contact_xyz, previous, focal)
        residual = np.linalg.norm(rim_estimate - image, axis=1)
        ground_error = np.linalg.norm(contact_estimate - reserved, axis=1)
        rim_rmse = float(np.sqrt((residual**2).mean()))
        qualifies = rim_rmse <= CHECKS["rim_mark_rmse_max_px"] and max(ground_error) <= CHECKS["held_back_contact_error_max_px"]
        facts.append({"frame": track["frame"], "rim_landmark_rmse_px": round(rim_rmse, 3),
                      "held_back_contact_error_px": ground_error.round(3).tolist(),
                      "meets_geometry_screen": bool(qualifies), "pose": previous.round(8).tolist()})
        calibrations.append((previous.copy(), image, rim_estimate, reserved, contact_estimate))
    return facts, calibrations


def read_frame(frame):
    import subprocess

    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(MOTHER),
        "-vf", f"select=eq(n\\,{frame}),scale={W}:{H}:flags=lanczos",
        "-frames:v", "1", "-threads", "1", "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ], timeout=30)
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()


def overlay(master, cloud, calibration, focal):
    params, original_rim, estimated_rim, original_ground, estimated_ground = calibration
    shell = projection(cloud, params, focal).round().astype(np.int32)
    canvas = master.copy()
    hull = cv2.convexHull(shell)
    layer = canvas.copy()
    cv2.fillConvexPoly(layer, hull, (213, 216, 224))
    canvas = cv2.addWeighted(canvas, .74, layer, .26, 0.)
    cv2.polylines(canvas, [hull], True, (224, 219, 233), 2, cv2.LINE_AA)
    cv2.line(canvas, tuple(estimated_rim[0].round().astype(int)), tuple(estimated_rim[5].round().astype(int)),
             (37, 195, 230), 1, cv2.LINE_AA)
    for index in (0, 5):
        cv2.circle(canvas, tuple(original_rim[index].round().astype(int)), 4, (255, 208, 68), 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(estimated_rim[index].round().astype(int)), 2, (37, 195, 230), -1, cv2.LINE_AA)
    for actual, calculated in zip(original_ground, estimated_ground, strict=True):
        cv2.line(canvas, tuple(actual.round().astype(int)), tuple(calculated.round().astype(int)), (255, 92, 100), 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(actual.round().astype(int)), 3, (255, 208, 68), 1, cv2.LINE_AA)
    return Image.fromarray(canvas)


def run(out):
    trace = json.loads(TRACK.read_text())
    master_sha = digest(MOTHER)
    if trace["source_sha256"] != master_sha or len(trace["frames"]) != 144 or (trace["width"], trace["height"]) != (W, H):
        raise ValueError("The white-model targets require the frozen coastal H3 mother and wheel track.")
    rows = {}
    focal = 490.
    targets = {"coupe": "双门跑车", "sedan": "四门轿车", "suv": "SUV", "wagon": "旅行车", "pickup": "皮卡"}
    models = {name: target_geometry(name) for name in targets}
    key_facts = {}
    for name, model in models.items():
        facts, calibration = fit_track(trace["frames"], model, focal)
        rim = np.array([row["rim_landmark_rmse_px"] for row in facts])
        ground = np.array([row["held_back_contact_error_px"] for row in facts])
        key_facts[name] = (facts, calibration)
        rows[name] = {"mesh_sha256": model[-1], "frames": 144, "camera_geometry_screen_frames": sum(
            row["meets_geometry_screen"] for row in facts), "rim_rmse_median_px": round(float(np.median(rim)), 3),
            "rim_rmse_p95_px": round(float(np.percentile(rim, 95)), 3),
            "contact_max_per_frame_median_px": round(float(np.median(ground.max(axis=1))),3),
            "contact_max_per_frame_p95_px": round(float(np.percentile(ground.max(axis=1),95)),3),
                      "trajectory": trajectory_fact(calibration),
            "tracks": facts}
    out.mkdir(parents=True, exist_ok=True)
    report = {"stage": "3-D geometry only; no RGB replacement, no H3, no VAE, no Hypit",
              "mother_sha256": master_sha, "wheel_trace_sha256": digest(TRACK), "focal_estimate_px": focal,
              "focal_basis": "fixed nominal focal length for same-origin comparison, not recovered camera metadata",
              "fit_input": "both tracked rim centers and four ellipse extrema",
              "second_measurement": "road contact coordinates from same annotated wheel track, excluded from fitting",
              "check": CHECKS, "targets": rows}
    grounded = {}
    for name, model in models.items():
        records, calibration = ground_track(trace["frames"], model, key_facts["coupe"][1], focal)
        grounded[name] = (records, calibration)
        rows[name]["road_first"] = {
            "camera_geometry_screen_frames": sum(all(row["gates"].values()) for row in records),
            "screen_pass_counts": {gate: sum(row["gates"][gate] for row in records) for gate in records[0]["gates"]},
            "max_contact_fit_p95_px": round(float(np.percentile([max(row["contact_fit_error_px"]) for row in records], 95)), 3),
            "held_back_wheel_line_angle_difference_p95_deg": round(float(np.percentile(
                [abs(row["rim_line_difference_degrees"]) for row in records], 95)), 3),
            "trajectory": trajectory_fact(calibration),
            "tracks": records}
    report["road_first_check"] = CONTACT_CHECKS
    report["road_first_fit_input"] = "a short correction from the frozen coupe view to target tire contacts; "
    report["road_first_fit_input"] += "hold the image suspension axis and shell-out-of-frame checks separately"
    (out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    canvas = Image.new("RGB", (1696, 1113), "#142633")
    font = ImageFont.truetype(FONT, 25)
    small = ImageFont.truetype(FONT, 16)
    d = ImageDraw.Draw(canvas)
    d.text((15, 13), "真实 H3 母版的两轮配准 · 白模目标投影诊断", fill="#f7fbfc", font=font)
    d.text((16, 48), "黄色为母版轮心／接地点，青色为白模投影，红线为接地误差。图中轮廓仅用于核验几何。", fill="#c5dce5", font=small)
    for c, name in enumerate(targets):
        x = 15 + 334*c
        d.text((x, 80), f"{targets[name]} · {rows[name]['camera_geometry_screen_frames']}/144 帧", fill="#f7fbfc", font=small)
    for j, frame in enumerate(FRAMES):
        master = read_frame(frame)
        y = 109 + 200*j
        for c, name in enumerate(targets):
            x = 15 + 334*c
            facts, states = key_facts[name]
            img = overlay(master, models[name][0], states[frame], focal).crop((0, 95, W, 369))
            img.thumbnail((320, 167), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, y+20))
            d.text((x, y), f"{frame/24:.2f}s · 接地偏差 {max(facts[frame]['held_back_contact_error_px']):.1f} px", fill="#e8f0f3", font=small)
    canvas.save(out / "fit.jpg", quality=91, subsampling=0)
    cmp = Image.new("RGB", (1320, 895), "#142633")
    compare = ImageDraw.Draw(cmp)
    compare.text((14, 11), "先对齐旧轮面，还是先约束新车接地", fill="#f7fbfc", font=font)
    compare.text((14, 48), "下图仅对比白模拟合；红线是实测接地与白模接地的差。前后两个筛查口径分别报告。", fill="#c5dce5", font=small)
    for r, frame in enumerate((31, 92, 134)):
        master = read_frame(frame)
        y = 98 + 257 * r
        for c, name in enumerate(("wagon", "pickup")):
            for d, (states, label) in enumerate(((key_facts[name][1], "匹配旧轮面"), (grounded[name][1], "先匹配接地"))):
                x = 14 + 326 * (c*2 + d)
                img = overlay(master, models[name][0], states[frame], focal)
                img = img.crop((0, 80, W, H))
                img.thumbnail((313, 210), Image.Resampling.LANCZOS)
                cmp.paste(img, (x, y+24))
                compare.text((x, y), f"{frame/24:.2f}s · {targets[name]} · {label}", fill="#e8f0f3", font=small)
    cmp.save(out / "road-first.jpg", quality=91, subsampling=0)
    print(json.dumps({k: {"wheel_first": record["camera_geometry_screen_frames"],
                          **{name: value for name, value in record["road_first"].items() if name != "tracks"}}
                      for k, record in rows.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args().out)
