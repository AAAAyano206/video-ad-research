"""Carry paint hue along the source motion without changing luma or glass."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from finish import apply_chromatic_shift, opponent
from render import MASTER, REF, digest, dump, grade, high, setup_source
from quality import PROTOCOL, frame_boxes, read


def carry_paint(pictures, master, gate, guard, motion, paint, light):
    native = pictures.astype(np.float32)
    matched = np.stack([grade(rgb, light, g) for rgb, g in zip(master, guard, strict=True)])
    direction, _ = opponent(paint)
    chromatic = direction - direction @ REF.LUMA
    projected = (native - matched) @ direction
    # Use the same surface points in neighboring frames. Blur the signed
    # pigment response only so the detailed illumination stays untouched.
    moving = np.repeat(projected[..., None], 3, axis=-1)
    stable = REF.stabilize_difference(moving, gate, motion)[..., 0]
    delta = gate * np.clip(1.12 * (stable - projected), -9., 9.)
    rgb = apply_chromatic_shift(native, delta, chromatic)
    return np.rint(rgb.clip(0., 255.)).astype(np.uint8)


def median_trace(component, boxes):
    samples = [np.asarray(Image.fromarray(frame[y0:y1, x0:x1]).resize((24, 12), Image.Resampling.BILINEAR))
               for frame, (x0, y0, x1, y1) in zip(component, boxes, strict=True)]
    return np.median(np.stack(samples), axis=(1, 2))


def stabilize_panel_trace(pictures, matched, gate, boxes, paint):
    pixels = pictures.astype(np.float32)
    reference = matched.astype(np.float32)
    direction, _ = opponent(paint)
    chromatic = direction - direction @ REF.LUMA
    carrier = np.clip(1.45 * gate, 0., 1.)
    correction_support = np.clip(median_trace(carrier, boxes), .31, 1.)
    original = median_trace((pixels-reference) @ direction, boxes)
    identity = np.eye(high.N, dtype=np.float32)
    acceleration = np.diff(identity, n=2, axis=0)
    target = np.linalg.solve(identity + 2.8 * acceleration.T @ acceleration, original)
    for _ in range(2):
        trace = median_trace((pixels-reference) @ direction, boxes)
        dose = np.clip(.96 * (target-trace)/correction_support, -7., 7.)
        pixels = apply_chromatic_shift(pixels, carrier*dose[:, None, None], chromatic)
    return np.rint(pixels.clip(0., 255.)).astype(np.uint8)


def run(base, work, selected, trace_only):
    cv2.setNumThreads(2)
    receipt = base / "decoded/receipts.json"
    proof = json.loads(receipt.read_text())
    rows = {row["id"]: row for row in proof["orders"]}
    if not set(selected) <= set(rows) or len(selected) != len(set(selected)):
        raise ValueError("Selected IDs must bind to verified native paint orders")
    work.mkdir(parents=True, exist_ok=True)
    for name in ("basis.json", "orders.json"):
        shutil.copyfile(base / name, work / name)
    for path in (base / "basis").glob("*/reference.mp4"):
        target = work / path.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    output = work / "decoded"
    output.mkdir(exist_ok=True)
    method = hashlib.sha256((digest(receipt) + digest(Path(__file__)) + str(trace_only)).encode()).hexdigest()
    master, alpha, _, _, _, guard = setup_source()
    motion = None if trace_only else high.ResizedFlow(REF.flow_maps(REF.read_rgb(MASTER)))
    protocol = read(PROTOCOL)
    door = np.rint(frame_boxes(protocol)["door"] * high.W / protocol["width"]).astype(int)

    def carry(key):
        row = rows[key]
        source = base / "decoded" / f"{key}.mp4"
        if digest(source) != row["source_sha256"]:
            raise ValueError("Verified H3 picture identity does not match the temporal input")
        pictures = high.read(source)
        light = row["light_id"]
        if trace_only:
            name = "neutral" if light == "neutral" else f"light-{light}"
            reference = base / "basis" / name / "reference.mp4"
            wanted = json.loads((base / "basis.json").read_text())["encodes"][name]["input_sha256"]
            if digest(reference) != wanted:
                raise ValueError("The exact same-light reference changed")
            edited = stabilize_panel_trace(pictures, high.read(reference), alpha, door, row["paint_id"])
        else:
            edited = carry_paint(pictures, master, alpha, guard, motion, row["paint_id"], light)
        if not np.array_equal(pictures[alpha == 0], edited[alpha == 0]):
            raise ValueError("Temporal chroma spilled onto the original scene or optics")
        path = output / f"{key}.mp4"
        high.output(path, edited, 8)
        return row | {"source_sha256": digest(path), "method_sha256": method,
                      "before_chroma_flow_sha256": row["source_sha256"]}

    with ThreadPoolExecutor(max_workers=2) as pool:
        candidates = list(pool.map(carry, selected))
    dump(output / "receipts.json", proof | {"orders": candidates, "optical_chroma_predecessor_sha256": digest(receipt),
                                            "panel_trace_adjustment": trace_only})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ids", nargs="+", required=True)
    cli.add_argument("--panel-trace", action="store_true")
    args = cli.parse_args()
    run(args.input.resolve(), args.out.resolve(), args.ids, args.panel_trace)
