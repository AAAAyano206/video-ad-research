"""V2 cabin passenger guide: conform the torso to the real dashboard occlusion.

V1 protected the whole lower cabin with a horizontal rectangle, creating a
visibly severed jacket.  V2 measures the dashboard's top boundary per frame
and column from the approved empty source, then lets the target torso continue
down to (and feather behind) that *curved, moving* occlusion line.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from control import (EVIDENCE, EXPECTED_DONOR, EXPECTED_SOURCE, EXPECTED_TARGET,
                     FRAMES, FPS, HEIGHT, OUT as V1_OUT, PRIOR_DONOR, ROOT,
                     SIZED_MOTHER, SOURCE, TARGET, WIDTH, decode, digest,
                     make_sheet, write_guide)


OUT = ROOT / ".runtime/replacement-cabin-v2/control"
V2_EVIDENCE = ROOT / "research/replacement-cabin/evidence-v2"


def dashboard_boundary(source: np.ndarray) -> np.ndarray:
    """Track source dashboard top (x 28..320) without using target pixels.

    We prefer a vertical edge whose lower neighbour is dark; this distinguishes
    the source dashboard top from the bright empty leather seat. A wide median
    filter makes the result a physical occlusion contour rather than a row of
    noisy independent picks.
    """
    yy = np.arange(HEIGHT)
    lower, upper = 224, 316
    lines = np.full((FRAMES, WIDTH), 255, np.int16)
    for frame, rgb in enumerate(source):
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad = np.abs(np.diff(luma, axis=0))
        for x in range(28, 321):
            segment = grad[lower:upper, x]
            dark_below = luma[lower + 1:upper + 1, x] < 142
            candidates = segment * (1.0 + 1.8 * dark_below)
            y = lower + int(np.argmax(candidates))
            # A single high-contrast seam well below dashboard height is not
            # credible. Fall back to a bounded physical range near the dash.
            lines[frame, x] = int(np.clip(y, 242, 292))
        profile = lines[frame, 28:321].astype(np.float32)
        # cv2 medianBlur on a single-row signal has surprising border
        # behaviour on some builds; explicit edge padding keeps this physical
        # line inside its registered 242..292 px range.
        padded = np.pad(profile, (15, 15), mode="edge")
        profile = np.asarray([np.median(padded[i:i+31]) for i in range(profile.size)], np.float32)
        kernel = cv2.getGaussianKernel(31, 5.0)[:, 0]
        profile = np.convolve(np.pad(profile, (15, 15), mode="edge"), kernel, mode="valid")
        lines[frame, 28:321] = np.rint(np.clip(profile, 242, 292)).astype(np.int16)
    # Track the contour over time as well; it should not jitter frame to frame
    # while the camera remains fixed.
    active = lines[:, 28:321].astype(np.float32)
    active = cv2.GaussianBlur(active, (0, 0), sigmaX=1.3, sigmaY=1.0)
    lines[:, 28:321] = np.rint(np.clip(active, 242, 292)).astype(np.int16)
    return lines


def controls(source: np.ndarray, target: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    driver = xx >= 321  # exact 214/384 boundary carried to 576 grid
    glass = (yy < 76) & (xx < 321)
    door_trim = (xx < 45) & (yy > 170)
    # Wider lower ellipse deliberately reaches behind the dash. The actual
    # source-derived occlusion boundary below determines its visible end.
    seated = (((xx - 181) / 137) ** 2 + ((yy - 192) / 176) ** 2) <= 1
    head_shoulder = (((xx - 170) / 99) ** 2 + ((yy - 119) / 74) ** 2) <= 1
    line = dashboard_boundary(source)
    matte, dash_guards, support_count = [], [], []
    for base, occupied, boundary in zip(source, target, line, strict=True):
        # Keep only the source's actual region above the dashboard. Feather
        # the last 8px *toward* the occluder to avoid any artificial straight
        # jacket hem, while source dashboard pixels stay entirely frozen.
        visible = yy < (boundary[xx] - 1)
        feather = np.clip((boundary[xx] - yy) / 9.0, 0., 1.)
        allowed = (seated | head_shoulder) & visible & ~driver & ~glass & ~door_trim
        difference = np.mean(np.abs(occupied.astype(np.int16) - base.astype(np.int16)), axis=2)
        raw = ((difference >= 10.5) & allowed).astype(np.uint8)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        alpha = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.65) * feather
        alpha[~allowed] = 0.
        matte.append(np.clip(alpha, 0, 1))
        dash_guards.append((yy >= (boundary[xx] - 1)).astype(np.uint8))
        support_count.append(int(np.count_nonzero(alpha > .6)))
    matte = np.stack(matte).astype(np.float32)
    guards = {
        "guard_primary_driver": np.broadcast_to(driver, matte.shape).astype(np.uint8),
        "guard_glass": np.broadcast_to(glass, matte.shape).astype(np.uint8),
        "guard_door_trim": np.broadcast_to(door_trim, matte.shape).astype(np.uint8),
        "guard_dashboard": np.stack(dash_guards),
        "guard_outside": (matte == 0).astype(np.uint8),
        "dashboard_y": line,
    }
    return guards | {"matte": matte}, np.asarray(support_count, np.int32)


def main() -> None:
    if (digest(SOURCE), digest(TARGET), digest(PRIOR_DONOR)) != (EXPECTED_SOURCE, EXPECTED_TARGET, EXPECTED_DONOR):
        raise ValueError("Registered original H3 source, target or donor hash changed")
    OUT.mkdir(parents=True, exist_ok=True)
    V2_EVIDENCE.mkdir(parents=True, exist_ok=True)
    source = decode(SIZED_MOTHER, resize=False)
    target = decode(TARGET, resize=True)
    fields, support = controls(source, target)
    matte = fields.pop("matte")
    guide = np.rint(source * (1 - matte[..., None]) + target * matte[..., None]).astype(np.uint8)
    for key, guard in fields.items():
        if key.startswith("guard_") and np.any((matte > 0) & guard.astype(bool)):
            raise AssertionError(f"V2 support overlaps {key}")
    if not np.array_equal(guide[matte == 0], source[matte == 0]):
        raise AssertionError("V2 guide escapes semantic passenger support")
    package = OUT / "controls.npz"
    np.savez_compressed(package, guide=guide, matte=matte, **fields)
    selected = (12, 48, 84, 120)
    protected = {key: value.astype(bool) for key, value in fields.items() if key.startswith("guard_")}
    source_delta = np.mean(np.abs(guide.astype(np.int16) - source.astype(np.int16)), axis=3)
    proof = {
        "outside_matte_changed_pixels": int(np.count_nonzero(np.any(guide != source, axis=3) & (matte == 0))),
        "guard_overlap_pixels": {key: int(np.count_nonzero((matte > 0) & value)) for key, value in protected.items()},
        "guard_changed_pixels": {key: int(np.count_nonzero(np.any(guide != source, axis=3) & value)) for key, value in protected.items()},
        "keyframe_dashboard_y_min_max": {str(i): [int(fields["dashboard_y"][i, 28:321].min()),
                                                    int(fields["dashboard_y"][i, 28:321].max())] for i in selected},
        "keyframe_mean_source_delta_within_matte": {str(i): round(float(source_delta[i][matte[i] > .6].mean()), 4) for i in selected},
    }
    if proof["outside_matte_changed_pixels"] or any(proof["guard_overlap_pixels"].values()) or any(proof["guard_changed_pixels"].values()):
        raise AssertionError("V2 proof found a source-protection violation")
    facts = {
        "version": "v2-dashboard-conforming-passenger-matte",
        "source_sha256": EXPECTED_SOURCE,
        "source_path": str(SOURCE.relative_to(ROOT)),
        "sized_source_sha256": digest(SIZED_MOTHER),
        "sized_source_path": str(SIZED_MOTHER.relative_to(ROOT)),
        "target_h3_sha256": EXPECTED_TARGET,
        "target_h3_path": str(TARGET.relative_to(ROOT)),
        "textured_donor_sha256": EXPECTED_DONOR,
        "textured_donor_path": str(PRIOR_DONOR.relative_to(ROOT)),
        "controls_sha256": digest(package),
        "frames": FRAMES, "height": HEIGHT, "width": WIDTH, "fps": FPS,
        "guide_kind": "source-dashboard-conforming passenger silhouette; target H3 texture only above per-column source dashboard occlusion",
        "guard_fields": "guard_primary_driver, guard_glass, guard_door_trim, guard_dashboard, guard_outside",
        "dashboard_y_range": [int(fields["dashboard_y"].min()), int(fields["dashboard_y"].max())],
        "keyframe_support_pixels": {str(i): int(support[i]) for i in selected},
        "proof": proof,
        "v1_negative_control": str(V1_OUT.relative_to(ROOT)),
        "provenance": "Original H3 source/target pairing unchanged from V1; no new H3, Ref2VA or NPU job used to create V2 controls.",
        "limits": [
            "This fixes a source-dashboard occlusion error in the guide; it does not prove arbitrary identity replacement.",
            "V2 guide must still be consumed and checked by the frozen VAE/Hypit runner before being called a delivery.",
            "The dashboard line is estimated from source image gradients and should be checked at the four registered keyframes.",
        ],
    }
    (OUT / "control.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
    (OUT / "audit.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
    make_sheet(OUT / "keyframe-guide.jpg", source, guide, target, matte)
    make_sheet(V2_EVIDENCE / "keyframe-guide.jpg", source, guide, target, matte)
    write_guide(V2_EVIDENCE / "localized-guide.mp4", guide)
    print(json.dumps({"control": str(OUT / "control.json"), "support": facts["keyframe_support_pixels"],
                      "dashboard_y_range": facts["dashboard_y_range"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
