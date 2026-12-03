"""Check whether archive motion lost per frame becomes observable over disjoint windows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from screen import COHORT, FRAMES, WORK, motion, read, old, source_for, write, road_mask

WINDOW = 4
MIN_STOCK_RAD = .13
MIN_ROAD_RAD = .13
MIN_CORR = .75
MIN_SCORE_GAIN = .04
MIN_UNAMBIGUOUS_GAP = .018
GATES = {"minimum_road_windows": 10, "minimum_stock_windows": 10, "minimum_joint_windows": 8,
         "minimum_direction_agreement": .75}


def ring_profile(gray, pose):
    theta = np.arange(144, dtype=np.float32)[None] * (2*np.pi/144)
    radius = np.linspace(.28, .86, 22, dtype=np.float32)[:,None]
    u, v = np.cos(theta)*radius, np.sin(theta)*radius
    rx, ry = pose["axes"]
    cx, cy = pose["center"]
    polar = cv2.remap(gray.astype(np.float32), rx*u + pose["lean"]*ry*v + cx, ry*v + cy, cv2.INTER_LINEAR)
    spectrum = np.fft.rfft(polar, axis=1)
    spectrum[:, :3] = 0
    spectrum[:, 14:] = 0
    band = np.fft.irfft(spectrum, axis=1)
    return band / max(np.linalg.norm(band), 1.e-5)


def observe(case):
    rows = read(WORK/"screen"/case/"wheel-poses.json")["frames"]
    video = old.read(source_for(case), normalize=True)
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in video])
    masks = [road_mask(row) for row in rows]
    polar = [ring_profile(frame, row["rear"]) for frame,row in zip(gray, rows, strict=True)]
    shifts = np.arange(-27, 28)
    out = []
    for start in range(0, FRAMES-WINDOW, WINDOW):
        end = start+WINDOW
        p, q = rows[start], rows[end]
        if not all(r[wheel]["visible"] for r in (p,q) for wheel in ("rear","front")):
            continue
        a, b = np.asarray([r[key]["tire_contact"] for r in (p,q) for key in ("rear","front")], np.float64).reshape(2,2,2)
        transform, _, inliers, error = motion.road_transform(gray[start],gray[end],masks[start],masks[end],a)
        road = None
        if transform is not None and error is not None and error <= .60:
            direction = b[1]-b[0]
            direction /= max(1e-8, np.linalg.norm(direction))
            relative = (b-cv2.perspectiveTransform(a[None], transform)[0]) @ direction
            radii = [motion.tire_tangent_radius(p[key],direction) for key in ("rear","front")]
            rates = relative / radii * np.sign(direction[0])
            if min(abs(rates)) >= MIN_ROAD_RAD and np.sign(rates[0]) == np.sign(rates[1]) and abs(rates[0]-rates[1]) <= .22:
                road = float(rates[0])
        score = np.array([np.sum(np.roll(polar[start],int(s),axis=1)*polar[end]) for s in shifts])
        best = int(score.argmax())
        displacement = shifts[best]*2*np.pi/len(polar[start][0])
        other = max(score[abs(np.arange(len(shifts))-best)>3])
        stock = None
        if (MIN_STOCK_RAD <= abs(displacement) <= .99 and score[best]>=MIN_CORR
                and score[best]-score[27]>=MIN_SCORE_GAIN and score[best]-other>=MIN_UNAMBIGUOUS_GAP):
            stock = float(displacement)
        out.append({"frames":[start,end], "stock_rotation_rad":stock, "road_rotation_rad":road,
                    "maximum_polar_correlation":float(score[best]), "road_inliers":int(inliers)})
    a = sum(row["road_rotation_rad"] is not None for row in out)
    b = sum(row["stock_rotation_rad"] is not None for row in out)
    joint = [row for row in out if row["road_rotation_rad"] is not None and row["stock_rotation_rad"] is not None]
    match = sum(row["road_rotation_rad"]*row["stock_rotation_rad"]>0 for row in joint)
    gates = {"road_windows":a>=GATES["minimum_road_windows"],
             "stock_windows":b>=GATES["minimum_stock_windows"],
             "common_motion":len(joint)>=GATES["minimum_joint_windows"] and match/len(joint)>=GATES["minimum_direction_agreement"]}
    return {"case":case,"road_windows":a,"stock_windows":b,"joint_windows":len(joint),
            "matching_direction":match,"gates":gates,"pass":all(gates.values()),"measured":out}


if __name__ == "__main__":
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        cases = list(executor.map(observe, COHORT))
    for item in cases:
        print({k:v for k,v in item.items() if k not in ("measured","gates")})
    write(WORK/"four-frame-observability.json",
          {"method":"nonoverlapping four-frame windows, two-wheel pavement motion and independent visible rear spokes",
           "thresholds":GATES | {"window_frames":WINDOW,"road_step_rad":MIN_ROAD_RAD,"stock_step_rad":MIN_STOCK_RAD,
                                 "min_polar_correlation":MIN_CORR,"min_score_gain":MIN_SCORE_GAIN,
                                 "min_unambiguous_gap":MIN_UNAMBIGUOUS_GAP},
           "cases":cases})
