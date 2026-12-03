"""Measure lossless shared-base transport on the actual registered latent inputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zlib

import numpy as np

from run_batch import WORK, dump, latent, order_rows, save_latent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    work = args.work
    canonical = work / "canonical-transport-base.latent"
    save_latent(canonical, latent(work / "basis/original/code.latent"))
    base = canonical.read_bytes()
    base_array = np.frombuffer(base, dtype=np.uint8)
    rows = []
    for order in order_rows():
        key = order["id"]
        target = (work / "model" / key / "edited.latent").read_bytes()
        if len(target) != len(base):
            raise ValueError(f"{key} does not share the canonical original H3 latent layout.")
        delta = (np.frombuffer(target, dtype=np.uint8) ^ base_array).tobytes()
        packed = zlib.compress(delta, level=6)
        restored = (np.frombuffer(zlib.decompress(packed), dtype=np.uint8) ^ base_array).tobytes()
        if hashlib.sha256(target).digest() != hashlib.sha256(restored).digest():
            raise ValueError(f"{key} did not reconstruct to the identical input.")
        rows.append({"id": key, "raw": len(target), "compressed": len(zlib.compress(target, level=6)),
                     "compressed_xor": len(packed)})
    raw = sum(row["raw"] for row in rows)
    packed = len(base) + sum(row["compressed_xor"] for row in rows)
    proof = {
        "scope": "100 actual registered latent inputs, measured locally; no remote latency estimate",
        "restored_and_verified_by_sha256": len(rows),
        "raw_float32_latent_upload_total_bytes_excluding_base64": raw,
        "base_plus_zlib_xor_total_bytes_excluding_base64": packed,
        "compressed_full_files_total_bytes_excluding_base64": sum(row["compressed"] for row in rows),
        "median_zlib_xor_bytes": int(np.median([row["compressed_xor"] for row in rows])),
        "compressed_xor_plus_base_reduction_fraction": round(1. - packed/raw, 4),
        "rows": rows,
    }
    dump(work / "local-transport-measurement.json", proof)
    print(f"{len(rows)} latent inputs matched. {raw:,} raw bytes; {packed:,} with a shared base and packed deltas.")
