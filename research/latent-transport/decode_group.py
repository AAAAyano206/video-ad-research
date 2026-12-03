"""Run a small shared-mother decode group through the installed original H3 VAE."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from verify import ROOT, payload, ssh_argv

sys.path.insert(0, str(ROOT / "research/paint-showcase"))
from native_vae_budget import stock_budget, state


STOCK = ROOT / "h3-live-studio/engine/latent_vae_remote.py"
REMOTE = """import base64,hashlib,json,sys,zlib
from pathlib import Path
from urllib import request

envelope=json.load(sys.stdin.buffer)
namespace={"__name__":"native_vae_group_remote"}
exec(compile(envelope["stock"],"latent_vae_remote.py","exec"),namespace)
worker=envelope["worker"]
limits=envelope["limits"]
process_root=Path.home()/"work/minimax-h3-deployment"/"runtime"
base_url=f"http://127.0.0.1:{8187+worker}"
decode=base64.b64decode

def verify_processes():
    pids=[(process_root/f"worker-{i}.pid").read_text().strip() for i in range(1,5)]
    if pids!=envelope["before_pids"]:
        raise RuntimeError("The original H3 resident processes changed.")

def status():
    verify_processes()
    with request.urlopen(base_url+"/queue",timeout=8) as response:
        queue=json.load(response)
    with request.urlopen(base_url+"/system_stats",timeout=8) as response:
        status=json.load(response)
    field=[a["vram_free"] for a in status["devices"]]
    if queue["queue_running"] or queue["queue_pending"] or len(field)!=2 or min(field)<limits["decode_required_free_bytes"]:
        raise RuntimeError("Worker does not meet the current isolated VAE decode preflight")
    return field

group=envelope["transport"]
base=decode(group["base"],validate=True)
if hashlib.sha256(base).hexdigest()!=group["base_sha256"]:
    raise ValueError("Unexpected shared base file")
length=len(base)
fixed=int.from_bytes(base,"little")
out=[]
for item in group["rows"]:
    delta=zlib.decompress(decode(item["payload"],validate=True))
    if len(delta)!=length:
        raise ValueError("Invalid reversible difference")
    latent=(fixed^int.from_bytes(delta,"little")).to_bytes(length,"little")
    if hashlib.sha256(latent).hexdigest()!=item["sha256"]:
        raise ValueError("Rebuilt H3 input latent differs")
    free=status()
    receipt, video=namespace["run"]("decode",worker,latent)
    if receipt["input_sha256"]!=item["sha256"] or hashlib.sha256(video).hexdigest()!=receipt["output_sha256"]:
        raise ValueError("Original H3 VAE returned a different object")
    out.append({"order":item["id"],"receipt":receipt,"free_bytes_before":free,
                "video":base64.b64encode(video).decode("ascii")})
verify_processes()
print(json.dumps({"results":out,"resident_h3_processes_unchanged":True}))
"""


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(path, value):
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(value)
    temporary.replace(path)


def run(shared, latents, worker, out):
    if any(out == source.parent or out in source.parents for source in latents):
        raise ValueError("Use a separate output directory for the transport experiment.")
    standard_tensor_names = {"edited", "isolated", "code"}
    codes = [(file.parent.name if file.stem in standard_tensor_names else file.stem, file.read_bytes())
             for file in latents]
    expected = {order: digest(bits) for order, bits in codes}
    if len(expected) != len(codes):
        raise ValueError("Pass results from different order directories with distinct names.")
    base = shared.read_bytes()
    if any(len(value) != len(base) for _, value in codes):
        raise ValueError("The shared original H3 latent and edits must use the same serialization.")
    transport, _checks, pack_s = payload("delta", base, codes)
    limits = stock_budget()
    ready = state(worker)
    if ready["busy"] or len(ready["free"]) != 2 or min(ready["free"]) < limits["decode_required_free_bytes"]:
        raise RuntimeError("The assigned research worker is not eligible for the original H3 VAE decode.")
    request = {
        "worker": worker, "stock": STOCK.read_text(), "limits": limits, "before_pids": ready["pids"],
        "transport": json.loads(transport),
    }
    command = [*ssh_argv(), shlex.join(("python3", "-B", "-c", REMOTE))]
    began = time.perf_counter()
    response = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True, timeout=370)
    took = time.perf_counter() - began
    if response.returncode:
        errors = response.stderr.strip().splitlines()
        detail = errors[-1] if errors else f"SSH return code {response.returncode}"
        raise RuntimeError("Original ModelArts grouped decode stopped: " + detail)
    returned = json.loads(response.stdout)
    outputs = returned["results"]
    if len(outputs) != len(expected) or not returned["resident_h3_processes_unchanged"]:
        raise ValueError("The grouped original H3 response is incomplete.")
    out.mkdir(parents=True, exist_ok=True)
    audited = []
    for item in outputs:
        order = item["order"]
        clip = base64.b64decode(item.pop("video"), validate=True)
        record = item["receipt"]
        if (expected.pop(order) != record["input_sha256"] or digest(clip) != record["output_sha256"]
                or record["model"] != "minimax_h3_video_vae_int8_convrot.safetensors"):
            raise ValueError(f"The original H3 VAE timeline failed verification: {order}")
        folder = out / order
        folder.mkdir(exist_ok=True)
        save(folder / "hero.mp4", clip)
        save(folder / "decode.json", (json.dumps(record, indent=2) + "\n").encode())
        audited.append(item)
    summary = {"shared_sha256": digest(base), "worker": worker, "remote_group_ssh_wall_s": round(took, 3),
               "local_envelope_pack_s": round(pack_s, 3), "transport_upload_json_bytes": len(transport),
               "original_h3_vae_jobs": len(audited),
               "new_jobs": sum(not row["receipt"]["cache_hit"] for row in audited),
               "resident_h3_processes_unchanged": True, "results": audited}
    save(out / "manifest.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps({key:value for key,value in summary.items() if key!="results"}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shared", required=True, type=Path)
    cli.add_argument("--latents", required=True, type=Path, nargs="+")
    cli.add_argument("--worker", required=True, type=int, choices=(2, 3, 4))
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if not 1 <= len(args.latents) <= 8:
        cli.error("Use groups of 1–8 research decode jobs.")
    run(args.shared.resolve(), [path.resolve() for path in args.latents], args.worker, args.out.resolve())
