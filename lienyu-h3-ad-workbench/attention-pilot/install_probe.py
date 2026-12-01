#!/usr/bin/env python3
"""Install the read-only token probe into an isolated MiniMax-H3 source copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
PROBE = HERE / "probe.py"
PRIVATE_ROOT_NAME = "h3-token-probe-v1"
SOURCE_SHA256 = "6e80371361f6c2fc14c01fa01c0bbe28057a4ac5e3d69ec1f6f730843f85bad9"
IMPORT_ANCHOR = "from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention\n"
IMPORT_PATCH = IMPORT_ANCHOR + "\nfrom . import _h3_token_probe\n"
CAPTURE_ANCHOR = """        v = v.transpose(0, 1).unsqueeze(0)\n        if bounded_npu:\n"""
CAPTURE_PATCH = """        v = v.transpose(0, 1).unsqueeze(0)\n        _h3_token_probe.capture(q, k, transformer_options)\n        if bounded_npu:\n"""
CONTEXT_ANCHOR = """        # blocks\n        patches_replace = transformer_options.get("patches_replace", {})\n"""
CONTEXT_PATCH = """        audit_rank = sp_context["rank"] if sp_context is not None else 0
        audit_world = sp_context["world_size"] if sp_context is not None else 1
        audit_start = start if sp_context is not None else 0
        audit_stop = stop if sp_context is not None else layout.seq_len
        token_audit = _h3_token_probe.make_context(
            layout=layout, t_v=t_v, latent_t=latent_t, latent_h=lat_h, latent_w=lat_w,
            rank=audit_rank, world_size=audit_world, shard_start=audit_start, shard_stop=audit_stop,
        )
        if token_audit is not None:
            transformer_options = {**transformer_options, "_h3_token_audit": token_audit}

        # blocks
        patches_replace = transformer_options.get("patches_replace", {})
"""
BLOCK_ANCHOR = """        for i, block in enumerate(self.blocks):\n            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)\n"""
BLOCK_PATCH = """        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)
            if token_audit is not None:
                token_audit["block"] = i
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patched(source: str) -> str:
    for original, replacement in (
        (IMPORT_ANCHOR, IMPORT_PATCH),
        (CAPTURE_ANCHOR, CAPTURE_PATCH),
        (CONTEXT_ANCHOR, CONTEXT_PATCH),
        (BLOCK_ANCHOR, BLOCK_PATCH),
    ):
        if source.count(original) != 1:
            raise ValueError("private model source lacks the expected unique injection point")
        source = source.replace(original, replacement)
    return source


def private_paths(root_arg: str) -> tuple[Path, Path, Path, Path, Path]:
    root = Path(root_arg).expanduser().resolve(strict=True)
    if root.name != PRIVATE_ROOT_NAME:
        raise ValueError(f"private root must be named {PRIVATE_ROOT_NAME}")
    nominal = root / "ComfyUI" / "comfy" / "ldm" / "minimax" / "model.py"
    if nominal.is_symlink() or not nominal.is_file():
        raise ValueError("private model.py must be a regular, non-symlink file")
    model = nominal.resolve(strict=True)
    if not model.is_relative_to(root):
        raise ValueError("ComfyUI resolves outside the private experiment root")
    if any(token in str(model) for token in ("/lienyu-h3-ad-workbench/r2/", "/minimax-h3-deployment/")):
        raise ValueError("refusing a production or archived source tree")
    return (
        root,
        model,
        model.parent / "_h3_token_probe.py",
        root / "token-probe-install.json",
        root / "state" / "source" / "model.py",
    )


def atomic_write(path: Path, payload: bytes, mode: int) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".probe-install-", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.chmod(staged, mode)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(root_arg: str, check_only: bool) -> dict[str, object]:
    root, model, probe_target, record, source_snapshot = private_paths(root_arg)
    source_bytes = model.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    source = source_bytes.decode()
    if source_hash == SOURCE_SHA256:
        expected_model = patched(source).encode()
        if source_snapshot.exists():
            if source_snapshot.is_symlink() or sha256(source_snapshot) != SOURCE_SHA256:
                raise ValueError("private pristine model snapshot differs")
        elif not check_only:
            source_snapshot.parent.mkdir(parents=True, exist_ok=True)
            if source_snapshot.parent.is_symlink():
                raise ValueError("refusing a symlinked source snapshot directory")
            atomic_write(source_snapshot, source_bytes, 0o600)
    elif "from . import _h3_token_probe" in source:
        if source_snapshot.is_symlink() or not source_snapshot.is_file() or sha256(source_snapshot) != SOURCE_SHA256:
            raise ValueError("cannot verify the patched model without its private pristine snapshot")
        expected_model = patched(source_snapshot.read_text()).encode()
        if source_bytes != expected_model:
            raise ValueError("private model differs from the exact audited probe patch")
    else:
        raise ValueError(f"model.py hash is not the audited source: {source_hash}")

    probe_payload = PROBE.read_bytes()
    expected = {
        "schema": "h3-token-probe-install.v1",
        "private_root": str(root),
        "source_model_sha256": SOURCE_SHA256,
        "patched_model_sha256": hashlib.sha256(expected_model).hexdigest(),
        "probe_sha256": hashlib.sha256(probe_payload).hexdigest(),
        "model": str(model),
        "probe": str(probe_target),
    }
    if check_only:
        expected["installed"] = (
            source_bytes == expected_model
            and probe_target.is_file()
            and not probe_target.is_symlink()
            and sha256(probe_target) == expected["probe_sha256"]
            and record.is_file()
            and json.loads(record.read_text()) == expected
        )
        return expected

    if source_bytes != expected_model:
        atomic_write(model, expected_model, model.stat().st_mode & 0o777)
    if probe_target.exists() and (probe_target.is_symlink() or sha256(probe_target) != expected["probe_sha256"]):
        raise ValueError("existing private probe differs; inspect instead of overwriting it")
    if not probe_target.exists():
        atomic_write(probe_target, probe_payload, 0o644)
    record_payload = (json.dumps(expected, ensure_ascii=False, indent=2) + "\n").encode()
    if record.exists() and record.read_bytes() != record_payload:
        raise ValueError("existing installation record differs")
    if not record.exists():
        atomic_write(record, record_payload, 0o644)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(install(args.private_root, args.check), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
