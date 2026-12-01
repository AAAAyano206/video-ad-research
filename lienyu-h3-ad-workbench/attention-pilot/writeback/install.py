#!/usr/bin/env python3
"""Install the sparse Q/K writeback into a private MiniMax-H3 source copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVERRIDE = HERE / "override.py"
PRIVATE_ROOT_NAME = "h3-token-write-v1"
SOURCE_SHA256 = "6e80371361f6c2fc14c01fa01c0bbe28057a4ac5e3d69ec1f6f730843f85bad9"
IMPORT_ANCHOR = "from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention\n"
IMPORT_PATCH = IMPORT_ANCHOR + "\nfrom . import _h3_token_override\n"
APPLY_ANCHOR = (
    """        v = v.transpose(0, 1).unsqueeze(0)\n        if bounded_npu:\n"""
)
APPLY_PATCH = """        v = v.transpose(0, 1).unsqueeze(0)
        q, k = _h3_token_override.apply(q, k, transformer_options)
        if bounded_npu:
"""
CONTEXT_ANCHOR = """        # blocks\n        patches_replace = transformer_options.get("patches_replace", {})\n"""
CONTEXT_PATCH = """        writeback_rank = sp_context["rank"] if sp_context is not None else 0
        writeback_world = sp_context["world_size"] if sp_context is not None else 1
        writeback_start = start if sp_context is not None else 0
        writeback_stop = stop if sp_context is not None else layout.seq_len
        token_writeback = _h3_token_override.make_context(
            layout=layout, t_v=t_v, latent_t=latent_t, latent_h=lat_h, latent_w=lat_w,
            rank=writeback_rank, world_size=writeback_world,
            shard_start=writeback_start, shard_stop=writeback_stop,
        )
        if token_writeback is not None:
            transformer_options = {**transformer_options, "_h3_token_writeback": token_writeback}

        # blocks
        patches_replace = transformer_options.get("patches_replace", {})
"""
BLOCK_ANCHOR = """        for i, block in enumerate(self.blocks):\n            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)\n"""
BLOCK_PATCH = """        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)
            if token_writeback is not None:
                token_writeback["block"] = i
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
        (APPLY_ANCHOR, APPLY_PATCH),
        (CONTEXT_ANCHOR, CONTEXT_PATCH),
        (BLOCK_ANCHOR, BLOCK_PATCH),
    ):
        if source.count(original) != 1:
            raise ValueError(
                "private model source lacks the expected unique injection point"
            )
        source = source.replace(original, replacement)
    return source


def paths(root_arg: str) -> tuple[Path, Path, Path, Path, Path]:
    root = Path(root_arg).expanduser().resolve(strict=True)
    if root.name != PRIVATE_ROOT_NAME:
        raise ValueError(f"private root must be named {PRIVATE_ROOT_NAME}")
    nominal = root / "ComfyUI" / "comfy" / "ldm" / "minimax" / "model.py"
    if nominal.is_symlink() or not nominal.is_file():
        raise ValueError("private model.py must be a regular, non-symlink file")
    model = nominal.resolve(strict=True)
    if not model.is_relative_to(root):
        raise ValueError("private ComfyUI resolves outside the experiment root")
    if any(
        value in str(model)
        for value in ("/lienyu-h3-ad-workbench/r2/", "/minimax-h3-deployment/")
    ):
        raise ValueError("refusing a production or archived source tree")
    return (
        root,
        model,
        model.parent / "_h3_token_override.py",
        root / "token-write-install.json",
        root / "state" / "source" / "model.py",
    )


def atomic_write(path: Path, payload: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError("refusing a symlinked installation directory")
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".write-install-", delete=False
    ) as stream:
        staged = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.chmod(staged, mode)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(root_arg: str, check: bool) -> dict[str, object]:
    root, model, target, record, pristine = paths(root_arg)
    actual = model.read_bytes()
    if hashlib.sha256(actual).hexdigest() == SOURCE_SHA256:
        source = actual
        if pristine.exists():
            if pristine.is_symlink() or sha256(pristine) != SOURCE_SHA256:
                raise ValueError("private pristine model snapshot differs")
        elif not check:
            atomic_write(pristine, source, 0o600)
    elif "from . import _h3_token_override" in actual.decode():
        if (
            pristine.is_symlink()
            or not pristine.is_file()
            or sha256(pristine) != SOURCE_SHA256
        ):
            raise ValueError(
                "cannot verify patched model without its private pristine source"
            )
        source = pristine.read_bytes()
    else:
        raise ValueError(
            "model.py is not the audited pristine or writeback-patched source"
        )
    expected_model = patched(source.decode()).encode()
    if actual != source and actual != expected_model:
        raise ValueError("private model differs from the exact audited writeback patch")
    override = OVERRIDE.read_bytes()
    expected = {
        "schema": "h3-token-write-install.v1",
        "private_root": str(root),
        "source_model_sha256": SOURCE_SHA256,
        "patched_model_sha256": hashlib.sha256(expected_model).hexdigest(),
        "override_sha256": hashlib.sha256(override).hexdigest(),
        "model": str(model),
        "override": str(target),
    }
    if check:
        expected["installed"] = (
            actual == expected_model
            and target.is_file()
            and not target.is_symlink()
            and sha256(target) == expected["override_sha256"]
            and record.is_file()
            and json.loads(record.read_text(encoding="utf-8")) == expected
        )
        return expected
    if actual != expected_model:
        atomic_write(model, expected_model, model.stat().st_mode & 0o777)
    if target.exists() and (
        target.is_symlink() or sha256(target) != expected["override_sha256"]
    ):
        raise ValueError(
            "existing private override differs; inspect instead of overwriting"
        )
    if not target.exists():
        atomic_write(target, override, 0o644)
    payload = (json.dumps(expected, ensure_ascii=False, indent=2) + "\n").encode()
    if record.exists() and record.read_bytes() != payload:
        raise ValueError("existing writeback installation record differs")
    if not record.exists():
        atomic_write(record, payload, 0o644)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(install(args.private_root, args.check), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
