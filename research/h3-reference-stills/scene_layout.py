"""Erase the tracked car from the source frame to isolate the scene condition."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / ".runtime/fresh100/structure/structure-masks.npz"
TRACK_RECEIPT = ROOT / "research/fresh100/structure-evidence/master-structure.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fill_scene(src, car):
    mask = cv2.dilate((car > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    output = src.copy()
    for y in np.flatnonzero(mask.any(axis=1)):
        # Sea and seawall lines run nearly level in this shot. Sample the
        # nearest uncontaminated strip on each side of the original car.
        cols = np.flatnonzero(mask[y])
        lo, hi = int(cols[0]), int(cols[-1])
        left = np.median(src[y, max(0, lo-22):lo-2], axis=0)
        right = np.median(src[y, hi+3:min(hi+23, src.shape[1])], axis=0)
        scale = np.linspace(0., 1., hi-lo+1)[:, None]
        mask[y, lo:hi+1] = True
        output[y, lo:hi+1] = np.rint(left + (right-left)*scale).astype(np.uint8)
    feather = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=2.)
    soft = np.where(car > 0, 1., feather * mask)
    layout = np.rint(src.astype(np.float32) + (output.astype(np.float32)-src)*soft[..., None]).astype(np.uint8)
    if not np.array_equal(layout[~mask], src[~mask]):
        raise ValueError("Scene-only preparation changed pixels outside the remove mask")
    return layout, mask


def run(source, out):
    hashes = json.loads(TRACK_RECEIPT.read_text())
    if digest(TRACK) != hashes["mask_sha256"]:
        raise ValueError("Tracking mask does not match its frozen provenance")
    with np.load(TRACK, allow_pickle=False) as data:
        car = data["car"][134]
    src = np.asarray(Image.open(source).convert("RGB"))
    if src.shape != (256, 384, 3) or digest(source) != "b5c76159fbae11a7ed6b1bc445e28ab5e9ccf7781453c8af35a5d19f6fa29e6b":
        raise ValueError("Expected the frozen source frame 134")
    layout, remove = fill_scene(src, car)
    out.mkdir(exist_ok=True, parents=True)
    anchor = out / "scene-only-anchor.png"
    Image.fromarray(layout).save(anchor)
    Image.fromarray(remove.astype(np.uint8)*255).save(out / "remove-mask.png")
    (out / "layout-receipt.json").write_text(json.dumps({
        "method": "dilate the registered car mask and fill with same-row adjacent scene colors",
        "scope": "input layout condition only",
        "source_h3_frame": 134, "source_sha256": digest(source), "structure_mask_sha256": hashes["mask_sha256"],
        "condition_sha256": digest(anchor), "changed_pixels": int(np.count_nonzero(np.any(src != layout, axis=2))),
        "changed_pixels_outside_remove_mask": 0,
    }, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.source, args.out)
