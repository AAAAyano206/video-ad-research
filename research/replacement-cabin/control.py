"""Build auditable passenger-state controls from two original H3 cabin clips.

This is a *guide construction* stage, not a new H3 inference or an identity
transfer claim.  The approved target is the original-H3, first-frame
conditioned ``25201-occupied`` clip.  It provides the seated pose, coat and
texture.  Only the semantic passenger-seat support is copied into the matching
``25201-empty`` H3 source; the primary driver and cockpit are hard guards.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4"
TARGET = ROOT / "lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-occupied/video.mp4"
PRIOR_DONOR = ROOT / "lienyu-h3-ad-workbench/cabin-passenger-pilot/results/25201-occupied/video.mp4"
OUT = ROOT / ".runtime/replacement-cabin/control"
SIZED_MOTHER = ROOT / ".runtime/replacement-cabin/hypit/mother-oy78htoj/sized-master.mp4"
EVIDENCE = ROOT / "research/replacement-cabin/evidence"
FRAMES, HEIGHT, WIDTH, FPS = 144, 384, 576, 24
EXPECTED_SOURCE = "1e07c15725dfc4a958a086fc33025a678b4f9b68ac15bc92cfa6bc4409ea3f13"
EXPECTED_TARGET = "30bc5dd7abe342cf78e7ebaee53a003eb47e4db934224818abd0346e50f2f593"
EXPECTED_DONOR = "66d982a820ffa5d519e03c526ce5b6ec907a56dc261105971f2cf20384d6c2c2"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(path: Path, *, resize: bool) -> np.ndarray:
    filters = ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos"] if resize else []
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-an", "-threads", "1",
        *filters, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    array = np.frombuffer(raw, np.uint8)
    expected = FRAMES * HEIGHT * WIDTH * 3
    if array.size != expected:
        raise ValueError(f"Unexpected decoded size for {path}: {array.size}, expected {expected}")
    return array.reshape(FRAMES, HEIGHT, WIDTH, 3)


def support_for(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Detect target-only passenger texture inside a fixed, registered seat volume."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    # The first-frame experiment protects x>=214 at 384px; scale that exact
    # driver-side boundary to the 576px working grid.  The remaining seat
    # volume is tightened to exclude left dashboard and window borders.
    primary_driver = xx >= 321
    cockpit = (yy >= 245) & (xx >= 52) & (xx < 321)
    glass = (yy < 76) & (xx < 321)
    seat_volume = (((xx - 190) / 135) ** 2 + ((yy - 192) / 139) ** 2) <= 1
    shoulder = (((xx - 170) / 98) ** 2 + ((yy - 116) / 72) ** 2) <= 1
    allowed = (seat_volume | shoulder) & ~cockpit & ~glass & ~primary_driver

    matte, target_diff = [], []
    for base, occupied in zip(source, target, strict=True):
        # Luma/chroma difference catches coat and face contours while the
        # semantic volume prevents unrelated H3 differences from leaking in.
        diff = np.mean(np.abs(occupied.astype(np.int16) - base.astype(np.int16)), axis=2).astype(np.float32)
        raw = ((diff >= 13.0) & allowed).astype(np.uint8)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        raw &= allowed.astype(np.uint8)
        # Feather after masking, then re-apply guards.  Float matte has no
        # overlap with any guard and cannot alter the fixed cockpit/driver.
        alpha = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 2.1)
        alpha *= allowed
        alpha[primary_driver | cockpit | glass] = 0
        matte.append(np.clip(alpha, 0, 1))
        target_diff.append(diff)
    return np.stack(matte).astype(np.float32), {
        "guard_primary_driver": np.broadcast_to(primary_driver, (FRAMES, HEIGHT, WIDTH)).astype(np.uint8),
        "guard_cockpit": np.broadcast_to(cockpit, (FRAMES, HEIGHT, WIDTH)).astype(np.uint8),
        "guard_glass": np.broadcast_to(glass, (FRAMES, HEIGHT, WIDTH)).astype(np.uint8),
        "guard_outside": np.stack([~allowed for _ in range(FRAMES)]).astype(np.uint8),
        "target_abs_diff": np.stack(target_diff).astype(np.float32),
    }


def make_sheet(path: Path, source: np.ndarray, guide: np.ndarray, target: np.ndarray, matte: np.ndarray) -> None:
    frames = (12, 48, 84, 120)
    canvas = np.full((932, 1182, 3), (247, 244, 237), dtype=np.uint8)
    # cv2's built-in ASCII text avoids relying on a machine-specific CJK font
    # in a run-time evidence image; details remain in control.json.
    cv2.putText(canvas, "Cabin state: empty passenger seat -> seated passenger guide", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, .66, (80, 59, 23), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Left H3 empty / centre local guide / right H3 seated-state target (not identity transfer)", (20, 64),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (104, 88, 60), 1, cv2.LINE_AA)
    labels = ("原 H3 空座", "局部写入引导", "原 H3 已坐稳参考")
    for col, label in enumerate(labels):
        cv2.putText(canvas, ("H3 EMPTY", "LOCAL GUIDE", "H3 SEATED TARGET")[col], (20 + 390 * col, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, .60, (80, 59, 23), 2, cv2.LINE_AA)
    for row, index in enumerate(frames):
        y = 112 + row * 203
        cv2.putText(canvas, f"{index / FPS:.2f} sec", (20, y + 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (80, 59, 23), 1, cv2.LINE_AA)
        for col, frame in enumerate((source[index], guide[index], target[index])):
            image = frame.copy()
            ratio = min(370 / image.shape[1], 175 / image.shape[0])
            image = cv2.resize(image, (round(image.shape[1]*ratio), round(image.shape[0]*ratio)), interpolation=cv2.INTER_LANCZOS4)
            top, left = y + 25, 20 + 390 * col
            canvas[top:top+image.shape[0], left:left+image.shape[1]] = image[:, :, ::-1]
    cv2.imwrite(str(path), canvas)


def write_guide(path: Path, frames: np.ndarray) -> None:
    """Encode visual evidence only; retain the exact source audio separately.

    This output is deliberately named ``localized-guide`` rather than a
    delivery. Hypit packaging is a separate, auditable stage.
    """
    process = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "16", str(path),
    ], stdin=subprocess.PIPE)
    assert process.stdin is not None
    process.stdin.write(frames.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("Could not encode local visual guide")


def main() -> None:
    if (digest(SOURCE), digest(TARGET), digest(PRIOR_DONOR)) != (EXPECTED_SOURCE, EXPECTED_TARGET, EXPECTED_DONOR):
        raise ValueError("Original H3 evidence media no longer matches its registered receipt hashes")
    OUT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    # This exact Hypit-prepared mother is the source grid which a later
    # delivery step will read.  Do not regenerate or resize it here: an
    # equivalent looking re-encode fails the byte-level source registration.
    source, target = decode(SIZED_MOTHER, resize=False), decode(TARGET, resize=True)
    matte, guards = support_for(source, target)
    if matte.shape != (FRAMES, HEIGHT, WIDTH) or matte.dtype != np.float32:
        raise ValueError("Control matte violates the registered 144×384×576 convention")
    if not (matte > .6).any() or np.any((matte > 0) & guards["guard_primary_driver"].astype(bool)):
        raise ValueError("No passenger support or support overlaps the primary driver guard")
    guide = np.rint(source.astype(np.float32) * (1 - matte[..., None]) + target * matte[..., None]).astype(np.uint8)
    if not np.array_equal(guide[matte == 0], source[matte == 0]):
        raise AssertionError("Guide escaped the local passenger support")
    for key, guard in guards.items():
        if key.startswith("guard_") and np.any((matte > 0) & guard.astype(bool)):
            raise AssertionError(f"Passenger support overlaps {key}")
    controls = OUT / "controls.npz"
    np.savez_compressed(controls, guide=guide, matte=matte,
                        guard_primary_driver=guards["guard_primary_driver"],
                        guard_cockpit=guards["guard_cockpit"], guard_glass=guards["guard_glass"],
                        guard_outside=guards["guard_outside"], target_abs_diff=guards["target_abs_diff"])
    facts = {
        "source_sha256": EXPECTED_SOURCE,
        "source_path": str(SOURCE.relative_to(ROOT)),
        "sized_source_sha256": digest(SIZED_MOTHER),
        "sized_source_kind": "exact approved Hypit sized-master.mp4 prepared from original H3 25201 empty",
        "sized_source_path": str(SIZED_MOTHER.relative_to(ROOT)),
        "target_h3_sha256": EXPECTED_TARGET,
        "target_h3_path": str(TARGET.relative_to(ROOT)),
        "textured_donor_sha256": EXPECTED_DONOR,
        "textured_donor_path": str(PRIOR_DONOR.relative_to(ROOT)),
        "controls_sha256": digest(controls),
        "frames": FRAMES, "height": HEIGHT, "width": WIDTH, "fps": FPS,
        "guide_kind": "semantic passenger-seat matte, target texture restricted to source-local left passenger volume",
        "provenance": {
            "source": "actual original H3 first-frame-conditioned 25201 empty; ModelArts receipt in cabin-reference-pilot/results/remote-receipt.json",
            "target": "actual original H3 first-frame-conditioned 25201 occupied; same receipt, separate H3 request",
            "pose_texture_donor": "actual original H3 25201 text occupied, frame 120 was the pose source used when building the conditioned target input",
        },
        "semantic_scope": "add an already seated mustard-yellow passenger state at image left; retain primary driver, glass, cockpit, source camera and scene",
        "guard_fields": "guard_primary_driver, guard_cockpit, guard_glass, guard_outside",
        "keyframe_support_pixels": {str(index): int(np.count_nonzero(matte[index] > .6)) for index in (12, 48, 84, 120)},
        "limits": [
            "This does not prove replacement with an arbitrary real person's identity.",
            "The source and target are separate H3 runs; guide locality protects source pixels but does not make the target an identity ground truth.",
            "No new H3/Ref2VA job or weight write was performed by this control builder.",
            "A final VAE/Hypit-delivered candidate requires the approved frozen-source runner to consume this package.",
        ],
    }
    (OUT / "control.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
    make_sheet(OUT / "keyframe-guide.jpg", source, guide, target, matte)
    make_sheet(EVIDENCE / "keyframe-guide.jpg", source, guide, target, matte)
    write_guide(EVIDENCE / "localized-guide.mp4", guide)
    print(json.dumps({"controls": str(controls), "control_json": str(OUT / "control.json"),
                      "support": facts["keyframe_support_pixels"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
