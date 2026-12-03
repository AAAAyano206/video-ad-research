"""Translate a real H3 coastal fog still into registered atmosphere controls."""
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

LUMA = np.array((.2126, .7152, .0722), np.float32)


def linear(rgb):
    value = rgb.astype(np.float32) / 255.
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def encode(value):
    value = np.clip(value, 0., 1.)
    srgb = np.where(value <= .0031308, 12.92 * value, 1.055 * value ** (1. / 2.4) - .055)
    return np.rint(255. * srgb).astype(np.uint8)


def texture(image):
    y = image.astype(np.float32) @ LUMA
    return y - cv2.GaussianBlur(y, (0, 0), 2.)


def prepare(source, geometry, reference, output):
    expected = json.loads(geometry.with_name("control.json").read_text())
    record = json.loads((reference / "receipt.json").read_text())
    anchor, still = reference / "source-f134.png", reference / "reference.png"
    if (expected["source_sha256"] != FROZEN_MASTER[1] or expected["sized_source_sha256"] != digest(source)
            or expected["controls_sha256"] != digest(geometry) or record["master_sha256"] != FROZEN_MASTER[1]
            or record["anchor_sha256"] != digest(anchor) or record["reference_png_sha256"] != digest(still)
            or not record["production_processes_unchanged"]):
        raise ValueError("The barrier geometry and original H3 reference must bind to the same mother.")
    with np.load(geometry, allow_pickle=False) as data:
        far = data["matte"]
        guards = {key: data[key] for key in data.files if key.startswith("guard_")}
    images = high.read(source)
    source_still, target_still = [np.asarray(Image.open(path).convert("RGB")) for path in (anchor, still)]
    # Read separate visible free-water bands in the mother and the H3 fog still.
    # These are scene-matched reference bands, not pixel correspondences.
    cloud = target_still[105:113, 348:384]
    clear_detail = float(np.std(texture(source_still)[96:102, 339:384]))
    fog_detail = float(np.std(texture(target_still)[105:113, 348:384]))
    if clear_detail <= fog_detail:
        raise ValueError("The selected H3 still has no supported local visibility loss.")
    ambient = np.median(cloud.reshape(-1, 3), axis=0).astype(np.float32)
    peak = float(np.clip(1. - fog_detail / clear_detail, .30, .66))
    height = np.arange(high.H, dtype=np.float32)[:, None]
    # Place the fog bank just behind the tracked barrier at each column.
    boundary = np.max(np.where(far > .5, height[None, :, :], 0.), axis=1)
    bank = np.exp(-((height[None, :, :] - boundary[:, None, :] + 6.) / 44.) ** 2)
    drift = np.linspace(.62, 1., high.W, dtype=np.float32)[None, None, :]
    amount = far * bank * drift * peak
    guide = encode(linear(images) * (1. - amount[..., None]) + linear(ambient) * amount[..., None])
    guide[far == 0] = images[far == 0]
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "controls.npz"
    np.savez_compressed(archive, guide=guide, matte=far, fog_band=amount >= .18, **guards)
    dump(output / "control.json", {
        "source_sha256": FROZEN_MASTER[1], "sized_source_sha256": digest(source),
        "controls_sha256": digest(archive), "barrier_geometry_sha256": digest(geometry),
        "reference_sha256": digest(still), "reference_receipt_sha256": digest(reference / "receipt.json"),
        "reference_model": record["model"], "reference_wall_s": record["local_transfer_wall_seconds"],
        "reference_roi_clear_luma_detail_std": clear_detail, "reference_roi_fog_luma_detail_std": fog_detail,
        "ambient_rgb": ambient.tolist(), "peak_atmosphere_weight": peak,
        "scope": "Thin coastal fog behind the original road barrier; vehicle, near asphalt, original geometry and sound locked.",
    })
    draw_comparison(output / "guide.jpg", {"原 H3 母版": images, "参考透射衰减": guide}, [18, 70, 134], (0, 65, 576, 210))


def review(work, controls):
    images = [high.read(work / "delivery" / f"{key}.mp4").astype(np.float32) for key in ("master", "replacement")]
    with np.load(controls, allow_pickle=False) as data:
        fog = data["fog_band"]
    spans = [[float(np.std(texture(frame)[area])) for frame, area in zip(scene, fog, strict=True) if area.any()]
             for scene in images]
    if not spans[0] or len(spans[0]) != len(spans[1]):
        raise ValueError("No corresponding fog region found in actual delivery.")
    dump(work / "visibility-review.json", {"delivery_sha256": digest(work / "delivery/replacement.mp4"),
         "scoped_frames": len(spans[0]), "luma_detail_std_median": [float(np.median(arm)) for arm in spans],
         "scope": "Within the fixed high-density band, spatial per-frame luminance highpass standard deviation; not a meteorological visibility distance."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sized-master", type=Path)
    cli.add_argument("--geometry", type=Path, default=Path(".runtime/replacement-environment/control/controls.npz"))
    cli.add_argument("--work", type=Path, default=Path(".runtime/replacement-weather"))
    cli.add_argument("--review", action="store_true")
    args = cli.parse_args()
    if args.review:
        review(args.work, args.work / "control/controls.npz")
    elif args.sized_master:
        prepare(args.sized_master, args.geometry, args.work / "reference", args.work / "control")
    else:
        cli.error("Pass the exact normalized mother used to trace the barrier.")
