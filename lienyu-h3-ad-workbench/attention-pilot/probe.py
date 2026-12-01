"""Read-only Q/K sampler for the private MiniMax-H3 attention experiment."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import torch


AUDIT_ENV = "H3_TOKEN_AUDIT_ROOT"
PRIVATE_ROOT_NAME = "h3-token-probe-v1"
SOURCE_MODEL_SHA256 = "6e80371361f6c2fc14c01fa01c0bbe28057a4ac5e3d69ec1f6f730843f85bad9"
CAPTURE_BLOCKS = frozenset((0, 25, 49))
RELATIONS = ("self", "time+1", "y+1", "x+1")
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_active() -> tuple[Path, dict[str, Any]] | None:
    raw_root = os.environ.get(AUDIT_ENV)
    if not raw_root:
        return None
    root = Path(raw_root).expanduser().resolve(strict=True)
    if root.name != PRIVATE_ROOT_NAME:
        raise ValueError(f"{AUDIT_ENV} must name the private {PRIVATE_ROOT_NAME} root")
    active_path = root / "state" / "active.json"
    if not active_path.is_file() or active_path.is_symlink():
        raise ValueError(f"missing regular audit activation file: {active_path}")
    active = json.loads(active_path.read_text(encoding="utf-8"))
    if set(active) != {"id", "enabled"} or type(active["enabled"]) is not bool:
        raise ValueError("active.json must contain exactly string id and boolean enabled")
    request_id = active["id"]
    if not isinstance(request_id, str) or not ID_PATTERN.fullmatch(request_id) or "--" not in request_id:
        raise ValueError("active audit id must be a case--role identifier")
    if not active["enabled"]:
        return None
    return root, {**active, "active_sha256": _sha256(active_path)}


def _axis_centers(size: int, count: int) -> list[int]:
    if size < 2:
        return [0]
    usable = list(range(size - 1))
    if len(usable) <= count:
        return usable
    return sorted({usable[round(i * (len(usable) - 1) / (count - 1))] for i in range(count)})


def _selection(layout: Any, latent_t: int, latent_h: int, latent_w: int) -> dict[str, Any]:
    grid_h, grid_w = latent_h // 2, latent_w // 2
    if latent_t < 1 or grid_h < 1 or grid_w < 1:
        raise ValueError("invalid target video grid")
    rows_per_frame = grid_h * grid_w
    video_segments = [(int(a), int(b)) for a, b, kind in layout.segments if kind == "video"]
    if not video_segments:
        raise ValueError("packed layout has no target video segment")

    flat_to_global: list[int] = []
    flat_to_coord: list[tuple[int, int, int, int]] = []
    t_offset = 0
    for segment, (start, stop) in enumerate(video_segments):
        length = stop - start
        if length <= 0 or length % rows_per_frame:
            raise ValueError("target video segment does not match its spatial grid")
        segment_t = length // rows_per_frame
        for local_flat in range(length):
            t, spatial = divmod(local_flat, rows_per_frame)
            y, x = divmod(spatial, grid_w)
            flat_to_global.append(start + local_flat)
            flat_to_coord.append((segment, t_offset + t, y, x))
        t_offset += segment_t
    if t_offset != latent_t:
        raise ValueError(f"layout video time {t_offset} differs from latent time {latent_t}")

    coord_to_flat = {coord[1:]: flat for flat, coord in enumerate(flat_to_coord)}
    anchors: list[tuple[int, int, int, int]] = []
    planned_pairs: list[tuple[int, int, int, int]] = []
    selected: set[int] = set()
    anchor_id = 0
    for t in _axis_centers(latent_t, 3):
        for y in _axis_centers(grid_h, 4):
            for x in _axis_centers(grid_w, 4):
                query = coord_to_flat[(t, y, x)]
                neighbors = (
                    query,
                    coord_to_flat.get((t + 1, y, x), query),
                    coord_to_flat.get((t, y + 1, x), query),
                    coord_to_flat.get((t, y, x + 1), query),
                )
                anchors.append((anchor_id, t, y, x))
                selected.add(query)
                for relation, key in enumerate(neighbors):
                    selected.add(key)
                    planned_pairs.append((anchor_id, relation, query, key))
                anchor_id += 1

    return {
        "grid": (latent_t, grid_h, grid_w),
        "video_segments": video_segments,
        "flat_to_global": flat_to_global,
        "flat_to_coord": flat_to_coord,
        "selected_flat": sorted(selected),
        "anchors": anchors,
        "planned_pairs": planned_pairs,
    }


def make_context(
    *,
    layout: Any,
    t_v: float,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    rank: int,
    world_size: int,
    shard_start: int,
    shard_stop: int,
) -> dict[str, Any] | None:
    activation = _read_active()
    if activation is None:
        return None
    root, active = activation
    if not (0 <= rank < world_size and 0 <= shard_start < shard_stop <= int(layout.seq_len)):
        raise ValueError("invalid sequence-parallel shard bounds")
    return {
        "root": root,
        "request_id": active["id"],
        "active_sha256": active["active_sha256"],
        "t_v": float(t_v),
        "rank": int(rank),
        "world_size": int(world_size),
        "shard_start": int(shard_start),
        "shard_stop": int(shard_stop),
        "layout_seq_len": int(layout.seq_len),
        "selection": _selection(layout, latent_t, latent_h, latent_w),
        "block": None,
    }


def _bits(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    contiguous = tensor.contiguous()
    if contiguous.dtype in (torch.bfloat16, torch.float16):
        return contiguous.view(torch.uint16).numpy(), "uint16"
    if contiguous.dtype == torch.float32:
        return contiguous.view(torch.uint32).numpy(), "uint32"
    if contiguous.dtype == torch.float64:
        return contiguous.view(torch.uint64).numpy(), "uint64"
    raise ValueError(f"unsupported Q/K dtype for exact capture: {contiguous.dtype}")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError(f"refusing symlinked sample directory: {path.parent}")
    if path.exists():
        if _sha256(path) != hashlib.sha256(payload).hexdigest():
            raise ValueError(f"existing audit sample differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".sample-", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _encode_npz(arrays: dict[str, np.ndarray]) -> bytes:
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    return output.getvalue()


def capture(q: torch.Tensor, k: torch.Tensor, transformer_options: dict[str, Any]) -> None:
    """Save selected local-shard Q/K values without modifying the tensors."""
    context = transformer_options.get("_h3_token_audit")
    if context is None or context.get("block") not in CAPTURE_BLOCKS:
        return
    if q.ndim != 4 or k.shape != q.shape or q.shape[0] != 1:
        raise ValueError("expected equal [1, heads, local_sequence, head_dim] Q/K")
    local_length = context["shard_stop"] - context["shard_start"]
    if q.shape[2] != local_length:
        raise ValueError("captured Q/K sequence differs from registered shard")
    heads = (0, q.shape[1] // 2)
    if heads[0] == heads[1]:
        raise ValueError("two distinct attention heads are required")

    selection = context["selection"]
    rows: list[tuple[int, int, int, int, int, int]] = []
    local_indices: list[int] = []
    for flat in selection["selected_flat"]:
        global_index = selection["flat_to_global"][flat]
        if context["shard_start"] <= global_index < context["shard_stop"]:
            segment, t, y, x = selection["flat_to_coord"][flat]
            rows.append((flat, global_index, segment, t, y, x))
            local_indices.append(global_index - context["shard_start"])
    if not rows:
        return

    index = torch.tensor(local_indices, dtype=torch.long, device=q.device)
    chunks = []
    row_heads = []
    for head in heads:
        q_part = torch.index_select(q[0, head], 0, index)
        k_part = torch.index_select(k[0, head], 0, index)
        chunks.append(torch.stack((q_part, k_part), dim=1).detach().to("cpu"))
        row_heads.extend([head] * len(rows))
    exact = torch.cat(chunks, dim=0)
    bits, bits_dtype = _bits(exact)
    expanded_rows = rows * len(heads)

    block = int(context["block"])
    step_bits = np.asarray([context["t_v"]], dtype=np.float64).view(np.uint64)[0]
    stem = f"block-{block:02d}-step-{int(step_bits):016x}-rank-{context['rank']:02d}"
    sample_dir = (context["root"] / "state" / "samples" / context["request_id"]).resolve()
    allowed = (context["root"] / "state" / "samples").resolve()
    if sample_dir.parent != allowed:
        raise ValueError("sample destination escaped the registered audit root")
    npz_path = sample_dir / f"{stem}.npz"
    json_path = sample_dir / f"{stem}.json"

    arrays = {
        "qk": exact.float().numpy(),
        "qk_bits": bits,
        "head": np.asarray(row_heads, dtype=np.int16),
        "target_flat_index": np.asarray([r[0] for r in expanded_rows], dtype=np.int64),
        "global_sequence_index": np.asarray([r[1] for r in expanded_rows], dtype=np.int64),
        "segment": np.asarray([r[2] for r in expanded_rows], dtype=np.int16),
        "t_y_x": np.asarray([r[3:] for r in expanded_rows], dtype=np.int32),
        "pair_flat": np.asarray(selection["planned_pairs"], dtype=np.int64),
        "anchors": np.asarray(selection["anchors"], dtype=np.int32),
    }
    payload = _encode_npz(arrays)
    metadata = {
        "schema": "h3-token-qk-shadow.v1",
        "request_id": context["request_id"],
        "source_model_sha256": SOURCE_MODEL_SHA256,
        "active_sha256": context["active_sha256"],
        "block": block,
        "t_v": context["t_v"],
        "rank": context["rank"],
        "world_size": context["world_size"],
        "shard": [context["shard_start"], context["shard_stop"]],
        "layout_seq_len": context["layout_seq_len"],
        "video_grid_t_y_x": list(selection["grid"]),
        "video_segments": [list(value) for value in selection["video_segments"]],
        "heads": list(heads),
        "head_dim": int(q.shape[-1]),
        "source_dtype": str(q.dtype).removeprefix("torch."),
        "stored_numeric_dtype": "float32",
        "stored_exact_bits_dtype": bits_dtype,
        "qk_axes": ["selected_location_and_head", "q_or_k", "head_dimension"],
        "relations": list(RELATIONS),
        "local_selected_locations": len(rows),
        "npz_sha256": hashlib.sha256(payload).hexdigest(),
    }
    json_payload = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode()
    _atomic_bytes(npz_path, payload)
    _atomic_bytes(json_path, json_payload)

