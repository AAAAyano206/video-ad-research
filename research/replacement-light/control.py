"""Transfer measured H3 side-fill intensity within the tracked door plane."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replacement-wheel"))
from scene import FROZEN_MASTER, draw_comparison, digest, dump, high
from render import REF, setup_source


def graded_fill(door, paint):
    fields = []
    for panel, support in zip(door, paint, strict=True):
        scale = float(np.clip(.11 * np.sqrt(np.count_nonzero(panel > .15)), 3.4, 14.))
        diffuse = cv2.GaussianBlur(panel, (0, 0), scale)
        diffuse /= max(float(np.max(diffuse)), .10)
        distance = cv2.distanceTransform((support > .12).astype(np.uint8), cv2.DIST_L2, 5)
        fields.append(diffuse * REF.smoothstep(distance, 1., 1.1 * scale))
    return np.stack(fields).astype(np.float32)


def prepare(source, work):
    ref = work / "reference"
    left, right = ref / "source-f134.png", ref / "reference.png"
    receipt = json.loads((ref / "receipt.json").read_text())
    if (receipt["master_sha256"] != FROZEN_MASTER[1] or digest(left) != receipt["anchor_sha256"]
            or digest(right) != receipt["reference_png_sha256"] or not receipt["production_processes_unchanged"]):
        raise ValueError("The lighting reference must match its real original H3 graph.")
    original, target = [np.asarray(Image.open(path).convert("RGB")) for path in (left, right)]
    # Read corresponding door materials, allowing for the keyframe's changed crop.
    patches = (original[132:153, 90:150], target[136:154, 47:101])
    medians = [float(np.median(patch.astype(np.float32) @ REF.LUMA)) for patch in patches]
    irradiance = float(np.diff(REF.to_linear(np.asarray(medians, np.float32) / 255.)).item())
    if irradiance <= 0:
        raise ValueError("The H3 reference did not brighten the selected door material.")
    _rgb, paint, _hood, _shoulder, door, protection = setup_source()
    field = graded_fill(door, paint)
    matte = (paint * REF.smoothstep(field, .01, .36)).astype(np.float32)
    images = high.read(source)
    scene = REF.to_linear(images.astype(np.float32) / 255.)
    # Add neutral light to the dark door. Reduce the gain on existing bright
    # streaks to retain their width, surface grain and clear-coat rolloff.
    rolloff = 1. - .86 * REF.smoothstep(scene @ REF.LUMA, .36, .75)
    dose = .30 * field * matte * rolloff * irradiance
    guide = np.rint(REF.to_rgb((scene + dose[..., None]).clip(0., 1.)) * 255.).astype(np.uint8)
    guide[matte == 0] = images[matte == 0]
    output = work / "control"
    output.mkdir(parents=True, exist_ok=True)
    controls = output / "controls.npz"
    np.savez_compressed(controls, guide=guide, matte=matte, guard_optics=(protection > .65) & (matte == 0),
                        guard_outside=matte == 0)
    dump(output / "control.json", {"source_sha256": FROZEN_MASTER[1], "sized_source_sha256": digest(source),
         "controls_sha256": digest(controls), "reference_sha256": digest(right), "reference_receipt_sha256": digest(ref / "receipt.json"),
         "door_reference_medians_8bit_luma": medians, "linear_difference": irradiance, "fill_fraction": .30,
         "fill_profile": "image-scale softened door field and distance-to-protected-paint-edge taper",
         "reference_wall_s": receipt["local_transfer_wall_seconds"],
         "scope": "Soft side fill on the tracked driver's door, with existing road shadow, environment, glass, and paint hue retained. The off-camera reflector visible in the H3 still was used only for photometric estimation; its pixels were never placed in the output."})
    draw_comparison(output / "guide.jpg", {"原 H3 母版": images, "车门局部补光引导": guide}, [24, 83, 134], (37, 127, 367, 302))


def review(work):
    with np.load(work / "control/controls.npz", allow_pickle=False) as data:
        gate = data["matte"] > .60
    clips = [high.read(work / "delivery" / f"{key}.mp4").astype(np.float32) @ REF.LUMA
             for key in ("master", "replacement")]
    levels = [[float(np.median(frame[mask])) for frame, mask in zip(clip, gate, strict=True) if mask.any()]
              for clip in clips]
    if not levels[0] or len(levels[0]) != len(levels[1]):
        raise ValueError("No registered door readings in delivery.")
    dump(work / "light-review.json", {"delivery_sha256": digest(work / "delivery/replacement.mp4"),
         "door_supported_frames": len(levels[0]), "door_luma_median_before_after": [float(np.median(s)) for s in levels],
         "scope": "Per-frame median 8-bit luminance in the high-weight part of the tracked door; no new shadow geometry."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sized-master", type=Path)
    cli.add_argument("--work", type=Path, default=Path(".runtime/replacement-light"))
    cli.add_argument("--review", action="store_true")
    args = cli.parse_args()
    if args.review:
        review(args.work)
    elif args.sized_master:
        prepare(args.sized_master, args.work)
    else:
        cli.error("Pass the exact normalized mother.")
