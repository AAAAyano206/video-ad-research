"""Use the private original H3 VAE path to build and measure the macro badge grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from guide_grid import ART, PALETTE, ANCHOR, DETAIL_SHARE, REFERENCE_STRENGTH, Guides, control, order_rows

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "replacement-wheel"))
from run import (
    FRESH, SHAPE, bounded_vae, delivery, digest, dump, high, latent,
    locked_projection, model_run, part_picture, prepare_master, projected,
    projection, save_latent, state, stock_budget,
)

WORK = HERE.parents[1] / ".runtime/replacement-badge-batch"
PILOT_IDS = [1, 14, 39, 67, 100]
ORIGINAL = (control.SOURCE, control.MASTER_SHA)


def elapsed(start):
    return round(time.monotonic() - start, 3)


def recipe(work):
    path = work / "recipe.json"
    value = {
        "original_master_sha256": control.MASTER_SHA, "guide_implementation_sha256": digest(HERE / "guide_grid.py"),
        "guide_strength": REFERENCE_STRENGTH, "highpass_guide_share": DETAIL_SHARE,
        "basis_motif_anchor_color": ANCHOR,
        "colors": {key: [label, list(rgb), lightness] for key, (label, rgb, lightness) in PALETTE.items()},
        "motifs": [*ART], "orders": order_rows(),
    }
    if path.is_file() and json.loads(path.read_text()) != value:
        raise ValueError("This directory already contains a different badge recipe.")
    dump(path, value)


def research_workers(candidates):
    budget = stock_budget()
    observed = {worker: state(worker) for worker in candidates}
    eligible = [worker for worker, status in observed.items() if not status["busy"] and len(status["free"]) == 2
                and min(status["free"]) >= budget["encode_required_free_bytes"]]
    if not eligible:
        raise RuntimeError("No research worker meets the verified stock H3 VAE memory minimum.")
    pids = observed[eligible[0]]["pids"]
    if any(status["pids"] != pids for status in observed.values()):
        raise RuntimeError("Original H3 resident process IDs changed during preflight.")
    print(f"Eligible original H3 VAE research workers: {eligible}", flush=True)

    def invoke(operation, source, folder, worker):
        result = folder / ("code.latent" if operation == "encode" else "hero.mp4")
        if result.is_file() and (folder / f"{operation}.json").is_file():
            path, receipt = high.ref.vae_job(operation, source, folder, worker)
            return path, receipt | {"reused_confirmed_receipt": True}
        for delay in (0, 2, 5):
            time.sleep(delay)
            try:
                return bounded_vae(operation, source, folder, worker, pids, budget)
            except RuntimeError as error:
                if "preflight" not in str(error):
                    raise
        raise RuntimeError(f"Research worker {worker} stopped meeting the VAE window.")

    return eligible, pids, invoke


def encode_basis(work, guides, lanes, invoke):
    original = work / "basis/original"
    original.mkdir(parents=True, exist_ok=True)
    reuse = control.WORK / "native/original"
    sources = {"original": (original / "reference.mp4", original)}
    if not sources["original"][0].is_file():
        high.output(sources["original"][0], guides.original, 0, tail=14)
    prior_files = [reuse / name for name in ("reference.mp4", "encode.json", "code.latent")]
    if all(path.is_file() for path in prior_files) and digest(sources["original"][0]) == digest(prior_files[0]):
        for file in prior_files[1:]:
            candidate = original / file.name
            if not candidate.exists():
                shutil.copyfile(file, candidate)
        baseline = reuse / "decode"
        if not (original / "decode").exists() and all((baseline / name).is_file() for name in ("decode.json", "hero.mp4")):
            shutil.copytree(baseline, original / "decode")
    specs = [(f"color-{color}", color, None) for color in PALETTE]
    specs += [(f"motif-{motif}", ANCHOR, motif) for motif in ART]

    def stage(item):
        key, color, motif = item
        stage_path = work / "basis" / key
        stage_path.mkdir(exist_ok=True)
        video = stage_path / "reference.mp4"
        if not video.is_file():
            high.output(video, guides.video(color, motif), 0, tail=14)
        return key, video, stage_path

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [(key, *value) for key, value in sources.items()] + list(pool.map(stage, specs))
    began = time.monotonic()
    encoded = model_run(lanes, "encode", jobs, invoke)
    decoded = model_run(lanes, "decode", [("original", encoded["original"][0], original / "decode")], invoke)
    ledger = work / "basis.json"
    proof = {"source": guides.lineage, "encodes": {key: record for key, (_, record) in encoded.items()},
             "neutral_decode": decoded["original"][1], "basis_execution_wall_s": elapsed(began)}
    if ledger.exists():
        old = json.loads(ledger.read_text())
        stable_fields = ("model", "operation", "input_sha256", "output_sha256", "prompt_id", "graph")

        def fingerprint(entry):
            return tuple(entry[name] for name in stable_fields)

        if (old["source"] != proof["source"]
                or {key: fingerprint(row) for key, row in old["encodes"].items()}
                != {key: fingerprint(row) for key, row in proof["encodes"].items()}
                or fingerprint(old["neutral_decode"]) != fingerprint(proof["neutral_decode"])):
            raise ValueError("The resumed originals differ from the existing basis lineage.")
    else:
        dump(ledger, proof)
    return {key: latent(path) for key, (path, _record) in encoded.items()}, decoded["original"][0]


def latent_orders(work, guides, codes, orders):
    base = codes["original"]
    scope = projected(guides.matte, 25)
    core = projected(guides.matte, 3)
    border = np.clip(1.22 * scope - 1.20 * core, 0., .93).astype(np.float32)
    layer = projection(FRESH)
    proof = {}
    jobs = []
    outside = np.broadcast_to(scope == 0., SHAPE)
    for order in orders:
        key, color, style = (order[field] for field in ("id", "color", "motif"))
        # The motif basis is relative to the same enamel anchor. Interactions
        # remain likely and are measured against full combination guides.
        combination = (codes[f"color-{color}"] - base) + (codes[f"motif-{style}"] - codes[f"color-{ANCHOR}"])
        edited, record = locked_projection(base, REFERENCE_STRENGTH * combination, scope, border, layer)
        if not np.array_equal(edited[outside], base[outside]):
            raise ValueError(f"{key}: latent changes escaped the tracked scope.")
        folder = work / "model" / key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "edited.latent"
        save_latent(path, edited)
        record["latent_changes_outside_support"] = 0
        jobs.append((key, path, folder))
        proof[key] = record
    return jobs, proof


def finish_order(work, guides, base, order, native, weight):
    key = order["id"]
    color, motif = order["color"], order["motif"]
    raw, record = native
    decoded = high.read(raw).astype(np.float32) - base
    picture = part_picture(guides.original, guides.matte, decoded, guides.video(color, motif), DETAIL_SHARE)
    out = work / "sources" / f"{key}.mp4"
    high.output(out, picture, 0)
    candidate = order | {"candidate_sha256": digest(out), "edited_latent_sha256": record["input_sha256"],
                         "native_h3_vae_decode": record, "isolated_weight_intervention": weight,
                         "preencode_pixels_changed_outside_matte": 0}
    dump(out.with_suffix(".json"), candidate)
    return key, out, candidate


def run(work, ids, workers, basis_only):
    start = time.monotonic()
    cv2.setNumThreads(2)
    work.mkdir(exist_ok=True, parents=True)
    recipe(work)
    selected = [row for row in order_rows() if int(row["id"][-3:]) in ids]
    print(f"Badge batch: {len(selected)} active designs", flush=True)
    sized, mother, audio = prepare_master(work, ORIGINAL)
    guides = Guides(sized)
    lanes, pids, invoke = research_workers(workers)
    codes, original_decode = encode_basis(work, guides, lanes, invoke)
    if basis_only:
        return
    base = high.read(original_decode).astype(np.float32)
    jobs, weights = latent_orders(work, guides, codes, selected)
    products = work / "sources"
    products.mkdir(exist_ok=True)

    def finish(order, native):
        return finish_order(work, guides, base, order, native, weights[order["id"]])

    from badge_delivery import export_group, finalize

    all_records = []
    profiles = []
    by_id = {row["id"]: row for row in selected}
    # Small resumable groups limit in-flight local memory and expose actual
    # validated video artifacts before a full batch has finished.
    pilot = len(jobs) != 100

    def deliver_group(offset, group, decoded):
        with ThreadPoolExecutor(max_workers=2) as pool:
            variants = list(pool.map(lambda row: finish(by_id[row[0]], decoded[row[0]]), group))
        label = f"{'pilot' if pilot else 'batch'}-{offset//10+1:02d}"
        out, profile = export_group(work, label, variants, mother, audio, guides)
        all_records.extend(out)
        profiles.append(profile)
        print(f"Badge videos exported this run: {len(all_records)}/{len(jobs)}", flush=True)
        dump(work / "progress.json", {"selected": len(jobs), "exported": len(all_records),
                                       "automated_pass": sum(all(r["quality"]["gates"].values()) for r in all_records),
                                       "elapsed_wall_s": elapsed(start)})

    with ThreadPoolExecutor(max_workers=1) as local_delivery:
        pending = None
        for offset in range(0, len(jobs), 10):
            group = jobs[offset:offset+10]
            decoded = model_run(lanes, "decode", group, invoke)
            if pending is not None:
                pending.result()
            pending = local_delivery.submit(deliver_group, offset, group, decoded)
        pending.result()
    if not all(state(worker)["pids"] == pids for worker in lanes):
        raise RuntimeError("An original H3 resident process changed after dispatch.")
    finalize(work, all_records, profiles, mother, guides, elapsed(start), pilot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--workers", type=int, nargs="+", choices=(2, 3, 4), default=[2, 4])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--basis-only", action="store_true")
    opts = ap.parse_args()
    work = opts.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error("A badge batch already owns this work directory.")
        run(work, range(1, 101) if opts.full else PILOT_IDS, tuple(dict.fromkeys(opts.workers)), opts.basis_only)
