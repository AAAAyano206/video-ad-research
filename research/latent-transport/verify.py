"""Measure direct versus reversible shared-mother latent transport to ModelArts."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "h3-live-studio"))
from engine.modelarts import ssh_argv


REMOTE = """import base64,hashlib,json,sys,time,zlib
from pathlib import Path
start=time.perf_counter()
payload=json.load(sys.stdin.buffer)
decode=base64.b64decode
fingerprint=lambda value:hashlib.sha256(value).hexdigest()
shared=None
if payload["arm"]=="delta":
    original=decode(payload["base"],validate=True)
    if fingerprint(original)!=payload["base_sha256"]:
        raise ValueError("Shared ModelArts source differs")
    shared=int.from_bytes(original,"little")
    length=len(original)
proof=[]
for row in payload["rows"]:
    bits=decode(row["payload"],validate=True)
    if payload["arm"]=="compressed":
        bits=zlib.decompress(bits)
    if shared is not None:
        delta=zlib.decompress(bits)
        if len(delta)!=length:
            raise ValueError("Different latent length")
        bits=(shared^int.from_bytes(delta,"little")).to_bytes(length,"little")
    checksum=fingerprint(bits)
    if checksum!=row["sha256"]:
        raise ValueError("ModelArts rebuilt a different latent")
    entry={"order":row["id"],"sha256":checksum,"exact_bytes":len(bits)}
    if payload.get("return_frozen_cached_decode",False):
        cache=Path.home()/"work/lienyu/h3-vae-latent-ad"/("latent-ad-decode-"+checksum)
        metadata=json.loads((cache/"receipt.json").read_text())
        cached=(cache/"result.mp4").read_bytes()
        if (metadata["input_sha256"]!=checksum or fingerprint(cached)!=metadata["output_sha256"]
                or metadata["model"]!="minimax_h3_video_vae_int8_convrot.safetensors"):
            raise ValueError("Existing native H3 output failed provenance check")
        entry.update(prior_job=metadata["prompt_id"],result=base64.b64encode(cached).decode("ascii"))
    proof.append(entry)
print(json.dumps({"proof":proof,"server_read_and_rebuild_s":round(time.perf_counter()-start,6)}))
"""


def payload(arm, base, group, return_cached=False):
    start = time.perf_counter()
    length = len(base)
    code = int.from_bytes(base, "little")
    pack = lambda data: base64.b64encode(data).decode("ascii")
    fields, expected = [], []
    for name, bits in group:
        checksum = hashlib.sha256(bits).hexdigest()
        expected.append({"order": name, "sha256": checksum, "exact_bytes": len(bits)})
        if arm == "delta":
            bits = zlib.compress((code ^ int.from_bytes(bits, "little")).to_bytes(length, "little"), 6)
        if arm == "compressed":
            bits = zlib.compress(bits, 6)
        fields.append({"id": name, "sha256": checksum, "payload": pack(bits)})
    envelope = {"arm": arm, "rows": fields}
    if return_cached:
        envelope["return_frozen_cached_decode"] = True
    if arm == "delta":
        envelope.update(base=pack(base), base_sha256=hashlib.sha256(base).hexdigest())
    encoded = json.dumps(envelope, separators=(",", ":")).encode()
    return encoded, expected, time.perf_counter() - start


def run(cache, out, roundtrip_cache):
    base = (cache / "canonical-transport-base.latent").read_bytes()
    selection = (
        (1, 14, 39, 67, 100),
        (7, 23, 55, 78, 93),
        (11, 31, 47, 62, 89),
    )
    command = [*ssh_argv(), shlex.join(("python3", "-B", "-c", REMOTE))]
    arms = ("full", "compressed", "delta")
    experiments = []
    for group_index, ids in enumerate(selection):
        group = []
        for index in ids:
            name = f"variant-{index:03d}"
            group.append((name, (cache / "model" / name / "edited.latent").read_bytes()))
        if any(len(bits) != len(base) for _, bits in group):
            raise ValueError("This transport requires the original and edited safetensors to have equal lengths.")
        order = arms[group_index:] + arms[:group_index]
        results = {}
        for arm in order:
            message, expected, preparing = payload(arm, base, group, roundtrip_cache)
            tic = time.perf_counter()
            process = subprocess.run(command, input=message, capture_output=True, check=True, timeout=60)
            took = time.perf_counter() - tic
            response = json.loads(process.stdout)
            if roundtrip_cache:
                for row in response["proof"]:
                    metadata = json.loads((cache / "model" / row["order"] / "decode.json").read_text())
                    video = base64.b64decode(row.pop("result"), validate=True)
                    if (metadata["prompt_id"] != row.pop("prior_job")
                            or metadata["output_sha256"] != hashlib.sha256(video).hexdigest()):
                        raise ValueError("Cached ModelArts response differs from the actual original decode.")
            if response["proof"] != expected:
                raise ValueError("The sent orders differ from remote receipts.")
            results[arm] = response | {"json_payload_bytes": len(message),
                                      "json_return_bytes": len(process.stdout),
                                      "local_wall_s": round(took, 4), "local_pack_s": round(preparing, 4)}
        experiments.append({"variant_ids": list(ids), "arm_order": list(order), "results": results})
        print(group_index + 1, {key: row["local_wall_s"] for key, row in results.items()}, flush=True)
    totals = {
        arm: {"bytes": sum(row["results"][arm]["json_payload_bytes"] for row in experiments),
              "ssh_wall_p50_s": statistics.median(row["results"][arm]["local_wall_s"] for row in experiments),
              "pack_plus_ssh_p50_s": statistics.median(row["results"][arm]["local_wall_s"] + row["results"][arm]["local_pack_s"]
                                                     for row in experiments)}
        for arm in arms
    }
    out.mkdir(exist_ok=True, parents=True)
    stage = "actual local-to-ModelArts SSH CPU transfer and SHA check, no NPU or file writes on remote"
    if roundtrip_cache:
        stage = "actual local-to-ModelArts SSH CPU round trip retrieving checksum-bound preexisting native H3 MP4; no new NPU or file writes"
    facts = {"stage": stage,
             "sets": 3, "variants_per_paired_set": 5, "shared_base_included_once_in_every_delta_transfer": True,
             "base_sha256": hashlib.sha256(base).hexdigest(), "transport": totals,
             "verified_unique_edited_latents_on_modelarts": sum(len(row["variant_ids"]) for row in experiments),
             "experiments": experiments}
    report = "cache-roundtrip.json" if roundtrip_cache else "transport.json"
    (out / report).write_text(json.dumps(facts, indent=2) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / ".runtime/replacement-badge-batch")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--roundtrip-cache", action="store_true")
    run(**vars(cli.parse_args()))
