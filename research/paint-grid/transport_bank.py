"""Share each native paint's photographed response across the light profiles."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import shutil

import cv2
import numpy as np

from render import MASTER_SHA256, PALETTE, digest, dump, grade, high, setup_source


def run(input_run, bank_run, output, ids, workers):
    cv2.setNumThreads(2)
    main_receipt = input_run / "decoded/receipts.json"
    bank_receipt = bank_run / "decoded/receipts.json"
    base = json.loads(main_receipt.read_text())
    bank = json.loads(bank_receipt.read_text())
    if (base["master_sha256"] != MASTER_SHA256 or bank["master_sha256"] != MASTER_SHA256
            or base["text_to_video_calls"] or bank["text_to_video_calls"]
            or base["basis_receipt_sha256"] != bank["basis_receipt_sha256"]):
        raise ValueError("Require the same original H3 model, master and native basis")
    rows = {row["id"]: row for row in base["orders"]}
    neutral = {row["paint_id"]: row for row in bank["orders"] if row["light_id"] == "neutral"}
    if set(neutral) != set(PALETTE) or len(bank["orders"]) != len(PALETTE):
        raise ValueError("The neutral bank must contain exactly one genuine edited video per pigment")
    select = ids or list(rows)
    if len(set(select)) != len(select) or not set(select) <= set(rows):
        raise ValueError("Some orders are missing from the original H3 delivery")
    if output in (input_run, bank_run):
        raise ValueError("The native responses and their transport must have separate audit directories")
    output.mkdir(parents=True, exist_ok=True)
    decoded = output / "decoded"
    decoded.mkdir(exist_ok=True)
    for filename in ("basis.json", "orders.json"):
        shutil.copyfile(input_run / filename, output / filename)
    for path in (input_run / "basis").glob("*/reference.mp4"):
        target = output / path.relative_to(input_run)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    method_versions = {row["method_sha256"] for row in base["orders"] + bank["orders"]}
    method = hashlib.sha256("".join(sorted(method_versions) + [digest(Path(__file__))]).encode()).hexdigest()
    _, alpha, _, _, _, guard = setup_source()
    matte = alpha[..., None]

    @lru_cache(maxsize=len(PALETTE))
    def photographed_material(paint):
        row = neutral[paint]
        path = bank_run / "decoded" / (row["id"] + ".mp4")
        if digest(path) != row["source_sha256"]:
            raise ValueError("The verified neutral native paint clip changed")
        return high.read(path)

    def transfer(key):
        row = rows[key]
        paint, light = row["paint_id"], row["light_id"]
        native = input_run / "decoded" / f"{key}.mp4"
        if digest(native) != row["source_sha256"]:
            raise ValueError("The original order's native-derived picture changed")
        target = decoded / f"{key}.mp4"
        anchor = photographed_material(paint)
        if light == "neutral":
            shutil.copyfile(bank_run / "decoded" / f"{key}.mp4", target)
        else:
            original = high.read(native)
            predicted = np.stack([grade(rgb, light, protected) for rgb, protected in zip(anchor, guard, strict=True)])
            # Mix each order's actual H3 residual with the repeatable optical
            # response of its own pigment. The plate and optics are unchanged.
            transported = original + (.75 * matte) * (predicted - original)
            peak = transported.max(axis=-1)
            excess = np.maximum(peak - 226., 0.)
            roll = np.maximum(excess - 23. * (1. - np.exp(-excess / 23.)), 0.)
            transported *= (1. - alpha * roll / np.maximum(peak, 1.))[..., None]
            pixels = np.rint(transported.clip(0, 255)).astype(np.uint8)
            if not np.array_equal(pixels[alpha == 0], original[alpha == 0]):
                raise ArithmeticError("A bank transport changed nonpaint pixels before coding")
            high.output(target, pixels, 8)
        print(f"{key}: projected its neutral material under {light}", flush=True)
        return row | {"source_sha256": digest(target), "method_sha256": method,
                      "native_before_transport_sha256": row["source_sha256"],
                      "neutral_material_sha256": neutral[paint]["source_sha256"]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(transfer, select))
    dump(decoded / "receipts.json", base | {
        "orders": results,
        "native_before_transport_receipt_sha256": digest(main_receipt),
        "native_material_bank_receipt_sha256": digest(bank_receipt),
        "common_transport": "75 percent grade-predicted native pigment response at matte core; independent native order residual retained",
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--bank", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ids", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("Worker count must be positive")
    run(args.input.resolve(), args.bank.resolve(), args.out.resolve(), args.ids, args.workers)
