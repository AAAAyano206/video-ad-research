"""Measure whether a smaller positive light basis preserves distinct guide images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import nnls

import full_timeline as audit
from batch_guides import packed_index
from prepare import REF, SOURCE, SOURCE_SHA, WORK, digest, dump, high


BASIS_SIZES = (16, 24, 32)
HOLDOUT_SPAN = 5
MIN_P95_ACCEPTANCE = 2.
RIDGE = 1e-5


def load_guides(work):
    report_path = work / "batch-manifest.json"
    report = json.loads(report_path.read_text())
    rows = report["rows"]
    proof = work / "pair-proof.npz"
    support = work / "support.npz"
    if (len(rows) != 100 or digest(SOURCE) != SOURCE_SHA or digest(proof) != report["pair_proof_sha256"]
            or digest(support) != report["support_sha256"]):
        raise ValueError("Require a complete checked set from the same H3 mother")
    with np.load(proof, allow_pickle=False) as fields:
        raster = fields["sampled_indices"]
    with np.load(support, allow_pickle=False) as fields:
        packed = fields["pixel_indices"]
    choose = packed_index(packed, raster, len(packed))
    if np.any(choose == len(packed)):
        raise ValueError("Brightness probe must stay on the approved paint support")
    original = high.read(SOURCE).reshape(-1, 3)[raster]
    linear = REF.to_linear(original.astype(np.float32) / 255.)
    values = []
    for row in rows:
        path = work / "guides" / (row["id"] + ".npz")
        if digest(path) != row["packed_sha256"]:
            raise ValueError(f"Guide/receipt hash mismatch {row['id']}")
        with np.load(path, allow_pickle=False) as fields:
            values.append(fields["rgb"][choose])
    targets = np.array(values)
    target_linear = REF.to_linear(targets.astype(np.float32) / 255.)
    dose = np.maximum(0., (target_linear - linear) @ REF.LUMA)
    return rows, original, linear, targets, dose


def pivot_order(full, training, size):
    train_data = full[training].copy()
    norm = np.linalg.norm(train_data, axis=-1)
    directions = train_data / np.maximum(norm[:, None], 1e-6)
    residual = directions.copy()
    order = []
    for _ in range(size):
        norms = np.linalg.norm(residual, axis=-1)
        winner = int(np.argmax(norms))
        if norms[winner] < 1.e-5:
            break
        v = residual[winner] / norms[winner]
        residual -= (residual @ v)[:, None] * v
        order.append(training[winner])
    return order


def nonnegative_weights(train, subset):
    dictionary = train[subset]
    gram = dictionary @ dictionary.T
    gram = gram.astype(np.float64)
    gram += np.eye(len(dictionary)) * np.trace(gram) * (RIDGE / len(dictionary))
    chol = np.linalg.cholesky(gram)
    cross = dictionary @ train.T
    projected = np.linalg.solve(chol, cross.astype(np.float64)).T
    weights = np.stack([nnls(chol.T, row)[0] for row in projected]).astype(np.float32)
    weights[subset] = np.eye(len(subset), dtype=np.float32)
    return weights


def assess(rows, original, linear, target, dose, train_mask, training, held, subset, fitted=None):
    ids = [r["id"] for r in rows]
    learned_cross_fixture_basis = fitted is None
    if fitted is None:
        fitted = nonnegative_weights(dose[:, train_mask].reshape(len(rows), -1), subset)
    guessed = (fitted @ dose[subset].reshape(len(subset), -1)).reshape(dose.shape)
    restored = np.rint(255. * REF.to_rgb((linear + guessed[..., None]).clip(0., 1.))).astype(np.uint8)
    restored[subset] = target[subset]
    shift = np.rint((restored.astype(np.float32) - original) @ REF.LUMA).astype(np.int16)
    gates, _, _ = audit.separation(shift, 0)
    _, _, visible = audit.coverage((shift >= 6).mean(axis=-1) >= audit.VISIBILITY_SHARE, 0)
    faults = []
    for i in range(len(rows) - 1):
        for j in range(i+1, len(rows)):
            if not gates[i, j]:
                faults.append([ids[i], ids[j]])
    held_err = (restored[held].astype(np.float32) - target[held]) @ REF.LUMA
    held_err = np.abs(held_err[:, ~train_mask])
    quality = np.percentile(held_err.reshape((len(held), -1)), 95, axis=1)
    worst = sorted(((ids[i], round(float(value), 3)) for i, value in zip(held, quality, strict=True)),
                   key=lambda row: -row[1])
    threshold_pass = len(faults) == 0 and bool(np.all(visible)) and bool(np.all(quality <= MIN_P95_ACCEPTANCE))
    return {
        "basis_count": len(subset), "training_order_count": len(training), "held_out_order_ids": [ids[i] for i in held],
        "method": "positive fitted mixture between fixtures" if learned_cross_fixture_basis else "measured power ratio at identical fixture",
        "basis_orders_included": [ids[i] for i in subset], "cpu_only_qualifies_for_future_vae_ablation": threshold_pass,
        "hypothetical_guide_encodes_avoided_after_native_validation": len(rows) - len(subset),
        "surviving_pixels_distinct_pairs_of_4950": int(np.count_nonzero(np.triu(gates, 1))),
        "orders_still_visible": int(visible.sum()), "holdout_order_and_frame_p95_luma_error": worst,
        "pairs_that_lost_visibility": faults,
        "combination": {ids[i]: {ids[b]: float(a) for b, a in zip(subset, mix, strict=True) if a > 1.e-5}
                        for i, mix in enumerate(fitted)},
    }


def power_only(rows):
    partners = {}
    for i, row in enumerate(rows):
        rig = row["fixture"]
        partners.setdefault(audit.family_key(rig), []).append(i)
    roots = [max(indices, key=lambda i: rows[i]["fixture"][3]) for indices in partners.values()]
    fitted = np.zeros((len(rows), len(roots)), np.float32)
    for column, (indices, anchor) in enumerate(zip(partners.values(), roots, strict=True)):
        intensity = rows[anchor]["fixture"][3]
        for i in indices:
            fitted[i, column] = rows[i]["fixture"][3] / intensity
    held = sorted(set(range(len(rows))) - set(roots))
    return roots, fitted, held


def run(work):
    started = time.monotonic()
    rows, original, linear, target, dose = load_guides(work)
    holdout = np.arange(3, len(rows), HOLDOUT_SPAN)
    train = sorted(set(range(len(rows))) - set(map(int, holdout)))
    # Hold out contiguous portions of each 1.5 s camera phase, so a
    # missing view is harder to hide than pointwise interpolation.
    train_mask = (np.arange(dose.shape[1]) % 36) >= 9
    candidates = pivot_order(dose[:, train_mask].reshape(len(rows), -1), train, max(BASIS_SIZES))
    trials = [assess(rows, original, linear, target, dose, train_mask, train, holdout, candidates[:size])
              for size in BASIS_SIZES]
    power_anchors, power_coefficients, power_held = power_only(rows)
    trials.append(assess(rows, original, linear, target, dose, train_mask, power_anchors, power_held, power_anchors,
                         fitted=power_coefficients))
    summary = {
        "stage": "local linear-light basis ablation on real full-timeline model input guides",
        "physical_batch_manifest_sha256": digest(work / "batch-manifest.json"),
        "held_out_frame_indices": np.flatnonzero(~train_mask).tolist(),
        "held_out_luma_error_max_p95": MIN_P95_ACCEPTANCE,
        "new_H3_ModelArts_calls": 0, "new_Hypit_deliveries": 0,
        "scope": "Only tested RGB guide approximation; any latent saving requires a separate actual ModelArts and Hypit comparison",
        "cpu_wall_seconds": round(time.monotonic() - started, 3),
        "trials": trials,
    }
    dump(work / "basis-cpu-benchmark.json", summary)
    for entry in trials:
        print({k: entry[k] for k in ("method", "basis_count", "cpu_only_qualifies_for_future_vae_ablation",
                                     "surviving_pixels_distinct_pairs_of_4950", "orders_still_visible")},
              f"worst holdout 8-bit luma P95 = {entry['holdout_order_and_frame_p95_luma_error'][0][1]}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=WORK / "full-guides")
    args = cli.parse_args()
    run(args.work)
