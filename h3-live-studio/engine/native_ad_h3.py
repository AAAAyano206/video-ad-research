"""Local job binding and ModelArts transfer for the middle shot of a native ad."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shlex
import subprocess
import uuid
from pathlib import Path

from .modelarts import save, ssh_argv
from .realcar_h3 import probe

REMOTE = Path(__file__).with_name("native_ad_remote.py")
BOOTSTRAP = (
    "import json,sys;e=json.load(sys.stdin);ns={};"
    "exec(compile(e['code'],'native_ad_remote.py','exec'),ns);"
    "print(json.dumps(ns['remote'](e['request'])))"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def edit(source, work, prompt, worker, *, seed=32021, anchor=None):
    work.mkdir(exist_ok=True, parents=True)
    reference = source.read_bytes()
    anchor_data = anchor.read_bytes() if anchor is not None else b""
    expected = {
        "worker": worker, "seed": seed, "prompt": prompt, "reference_sha256": sha(reference),
        "anchor_sha256": sha(anchor_data) if anchor_data else None,
    }
    task = str(uuid.uuid5(uuid.NAMESPACE_URL, "native-ad/v1/" + json.dumps(expected, sort_keys=True)))
    binding = work / "request.json"
    if binding.is_file() and json.loads(binding.read_text()) != {**expected, "task": task}:
        raise ValueError("Local edit folder is bound to another variant")
    save(binding, {**expected, "task": task})
    receipt, target = work / "receipt.json", work / "hero.mp4"
    if receipt.is_file() and target.is_file():
        result = json.loads(receipt.read_text())
        if (all(result.get(key) == value for key, value in expected.items())
                and result["video_sha256"] == sha(target.read_bytes())):
            return result
        raise ValueError("Cached H3 reference edit differs from local binding")
    envelope = {"code": REMOTE.read_text(), "request": {
        **expected, "task": task, "reference": base64.b64encode(reference).decode(),
        "anchor": base64.b64encode(anchor_data).decode(),
    }}
    command = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -c ' + shlex.quote(BOOTSTRAP)
    response = subprocess.run(
        [*ssh_argv(), command], input=json.dumps(envelope).encode(), capture_output=True, timeout=395,
    )
    if response.returncode:
        raise RuntimeError(response.stderr.decode(errors="replace")[-2200:])
    result = json.loads(response.stdout)
    video = base64.b64decode(result.pop("video"), validate=True)
    if (not all(result.get(key) == value for key, value in expected.items()) or result["graph_count"] != 1
            or result["video_sha256"] != sha(video)):
        raise ValueError("ModelArts edit receipt differs from the bound request")
    temporary = work / "hero.part.mp4"
    save(temporary, video)
    info = probe(temporary)
    if info["decoded_frames"] != 144 or not 5.999 <= info["seconds"] <= 6.001 or info["fps"] != "24":
        raise RuntimeError(f"Native H3 output was not the requested 144-frame shot: {info}")
    temporary.replace(target)
    result["output_probe"] = info
    save(receipt, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--anchor", type=Path)
    args = parser.parse_args()
    print(json.dumps(edit(args.source, args.work, args.prompt, args.worker, anchor=args.anchor), ensure_ascii=False))
