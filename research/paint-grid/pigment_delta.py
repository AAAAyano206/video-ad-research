"""Test a separate same-shot native H3 direction for stronger diffuse pigment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from finish import apply_chromatic_shift, finish, opponent
from quality import PROTOCOL, frame_boxes, read
from render import (COAT_CALIBRATION, FRESH, MASTER, PALETTE, REF, apply_projection, digest, dump,
                    fit_projection, high, latent, model_run, projected, projection, reconstruct,
                    save_latent, setup_source)
from native_vae_budget import bounded_vae, state, stock_budget


def pigment_reference(native, master, alpha, direction):
    base = native.astype(np.float32)
    color = direction - direction @ REF.LUMA
    original_luma = master.astype(np.float32) @ REF.LUMA
    diffuse = REF.smoothstep(original_luma, 12., 52.) * (1. - .67 * REF.smoothstep(original_luma, 124., 204.))
    increment = 23. * diffuse * alpha
    # The pigment needs headroom in the darkest stable diffuse areas.
    headroom = 3.1 * alpha * (1. - REF.smoothstep(base @ REF.LUMA, 27., 68.))
    refined = apply_chromatic_shift(base + headroom[..., None], increment, color)
    return np.rint(refined.clip(0, 255)).astype(np.uint8)


def run(parent, work, ids):
    cv2.setNumThreads(2)
    source_receipt = parent / "decoded/receipts.json"
    proof = json.loads(source_receipt.read_text())
    rows = {row["id"]: row for row in proof["orders"]}
    selects = [rows[key] for key in ids]
    master, alpha, _, _, _, guard = setup_source()
    bank_path = parent / "basis"
    code = {key: latent(bank_path / key / "code.latent") for key in ["neutral", *PALETTE]}
    neutral = code["neutral"]
    paint_gate = projected(alpha, 15)
    guard_gate = projected(guard, 7)
    layer, weight = fit_projection(neutral, [code[key] - neutral for key in PALETTE],
                                   paint_gate, guard_gate, projection(FRESH))
    bounds = stock_budget()
    observed = {worker: state(worker) for worker in (2, 4)}
    workers = [worker for worker, value in observed.items() if not value["busy"]
               and len(value["free"]) == 2 and min(value["free"]) >= bounds["encode_required_free_bytes"]]
    if not workers:
        raise RuntimeError("No isolated ModelArts research worker fits the original H3 VAE")
    pids = observed[workers[0]]["pids"]
    if any(observed[worker]["pids"] != pids for worker in observed):
        raise ValueError("The original H3 resident processes changed")

    def invoke(op, path, out, worker):
        return bounded_vae(op, path, out, worker, pids, bounds)

    for name in ("basis.json", "orders.json"):
        work.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, work / name)
    for source in bank_path.glob("*/reference.mp4"):
        destination = work / source.relative_to(parent)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    references = []
    for paint in sorted({row["paint_id"] for row in selects}):
        folder = work / "pigment" / paint
        folder.mkdir(parents=True, exist_ok=True)
        reference = folder / "reference.mp4"
        response = pigment_reference(high.read(bank_path / paint / "reference.mp4"), master, alpha,
                                     opponent(paint)[0])
        high.output(reference, response, 0, tail=14)
        references.append((paint, reference, folder))
    encodes = model_run(workers, "encode", references, invoke)
    directions = {paint: latent(path) - code[paint] for paint, (path, _) in encodes.items()}
    latent_jobs, errors = [], {}
    for row in selects:
        key, paint = row["id"], row["paint_id"]
        input_path = parent / "model" / key / "edited.latent"
        if digest(input_path) != row["edited_latent_sha256"]:
            raise ValueError("The original light-specific native latent changed")
        camera_locked = latent(input_path)
        modified, errors[key] = apply_projection(camera_locked, .87 * paint_gate * directions[paint], layer)
        folder = work / "model" / key
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "edited.latent"
        save_latent(output, modified)
        latent_jobs.append((key, output, folder))
    raws = model_run(workers, "decode", latent_jobs, invoke)

    motion = high.ResizedFlow(REF.flow_maps(REF.read_rgb(MASTER)))
    raw_neutral = high.read(bank_path / "neutral-decode" / "hero.mp4").astype(np.float32)
    red_source = high.read(COAT_CALIBRATION / "red.mp4").astype(np.float32)
    red_field = (red_source - master) @ opponent("ruby")[0]
    protocol = read(PROTOCOL)
    tracked = np.rint(frame_boxes(protocol)["door"] * high.W / protocol["width"]).astype(int)
    output = work / "decoded"
    output.mkdir(exist_ok=True)
    finished = []
    method = digest(Path(__file__))
    for row in selects:
        key, light, paint = row["id"], row["light_id"], row["paint_id"]
        model_path, receipt = raws[key]
        picture = reconstruct(model_path, raw_neutral, master, alpha, motion, guard, light)
        result = finish(picture, master, alpha, tracked, guard, red_field, paint, light, adaptive=True)
        target = output / f"{key}.mp4"
        high.output(target, result, 8)
        finished.append(row | {
            "source_sha256": digest(target), "edited_latent_sha256": receipt["input_sha256"],
            "vae_decode": receipt, "projection_equivalent_abs_max": errors[key], "method_sha256": method,
            "extra_pigment_basis_sha256": encodes[paint][1]["output_sha256"],
        })
    dump(output / "receipts.json", proof | {
        "orders": finished, "weight_guard": weight, "pigment_basis": {key: v for key, (_, v) in encodes.items()},
        "resident_processes_unchanged": state(workers[0])["pids"] == pids,
        "parent_receipt_sha256": digest(source_receipt),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ids", nargs="+", required=True)
    args = cli.parse_args()
    run(args.input.resolve(), args.out.resolve(), args.ids)
