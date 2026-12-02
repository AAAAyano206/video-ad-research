"""Inspect the public Union safetensors header without downloading checkpoint tensors."""
import argparse
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

REVISION = "7d2c95de2e351ed6a0b360af45f62daa04c26f88"
REPOSITORY = "alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0"
BLOB = "MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors"
LIMIT = 65536
PROJECTIONS = (
    "control_proj_in.weight", "control_blocks.0.before_proj.weight",
    "control_blocks.0.after_proj.weight", "control_blocks.0.adaln_proj.linear.weight",
    "control_blocks.0.attn.to_q.weight",
)


def read_range(url, start, end):
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "video-ad-research/1.0"})
    with urlopen(request, timeout=15) as stream:
        content_range = stream.headers.get("Content-Range", "")
        match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", content_range)
        if stream.status != 206 or not match:
            raise RuntimeError("Server did not return the requested safetensors header range.")
        data = stream.read(end - start + 1)
        if len(data) != end - start + 1:
            raise RuntimeError("Received an incomplete safetensors header range.")
        return data, int(match[1])


def inspect():
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{BLOB}"
    prefix, file_size = read_range(url, 0, 7)
    header_size = struct.unpack("<Q", prefix)[0]
    if not 0 < header_size <= LIMIT - 8:
        raise RuntimeError("Public safetensors header exceeds the validated upper bound.")
    header_bytes, second_file_size = read_range(url, 8, 7 + header_size)
    if file_size != second_file_size:
        raise RuntimeError("Public safetensors object changed between range reads.")
    header = json.loads(header_bytes)

    def block_index(name):
        return int(name.split(".")[1])

    return {
        "scope": "Public checkpoint metadata only. No tensor payload was read and no model was loaded or run.",
        "repository": REPOSITORY,
        "revision": REVISION,
        "accessed_url": url,
        "checkpoint_size_bytes": file_size,
        "header_size_bytes": header_size,
        "tensor_payload_read_bytes": 0,
        "tensor_count": len(header) - int("__metadata__" in header),
        "control_block_indices": sorted({block_index(key) for key in header if key.startswith("control_blocks.")}),
        "compatibility_probe_tensors": {
            key: {field: header[key][field] for field in ("dtype", "shape")} for key in PROJECTIONS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("public-union-header.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(inspect(), indent=2) + "\n")


if __name__ == "__main__":
    main()
